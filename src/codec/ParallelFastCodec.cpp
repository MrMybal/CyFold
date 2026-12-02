#include "core/Trace.h"

#include "cyfold/codec/ParallelFastCodec.h"

#include <algorithm>
#include <cstring>

#include "cyfold/shared/GpuFrameDesc.h"
#include "LzCopy.h"

namespace cyfold {

namespace {

inline uint32_t readLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline void writeLe32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline uint32_t hash4(uint32_t val, uint32_t bits) noexcept {
    return (val * 2654435761u) >> (32u - bits);
}

inline size_t alignUp4(size_t n) noexcept {
    return (n + 3u) & ~size_t{3u};
}

constexpr uint32_t kHeaderBytes = static_cast<uint32_t>(sizeof(gpu::ParallelFastBlockHeader));
constexpr uint32_t kMaxParallelOffset = (1u << 24u) - 1u;

struct ParallelFastStreams {
    std::vector<uint8_t> tokens;
    std::vector<uint8_t> literals;
    std::vector<uint32_t> offsets;
    std::vector<uint8_t> ext8;
    std::vector<uint16_t> ext16;
    uint32_t maxOffset = 0u;

    // Appends the extension of a 15 nibble whose length beyond the nibble base is `extra`
    // (extra <= 255 + 65535).
    void appendExt(uint32_t extra) {
        if (extra < 255u) {
            ext8.push_back(static_cast<uint8_t>(extra));
        } else {
            ext8.push_back(255u);
            ext16.push_back(static_cast<uint16_t>(extra - 255u));
        }
    }

    // One token: litLen <= kParallelFastMaxLiteralRun, matchLen == 0 or in [4, kParallelFastMaxMatchLen].
    void emitToken(const uint8_t* lits, uint32_t litLen, uint32_t matchLen, uint32_t offset) {
        const uint32_t litCode = std::min<uint32_t>(litLen, 15u);
        const uint32_t matchCode = matchLen == 0u ? 0u : std::min<uint32_t>(matchLen - 3u, 15u);
        tokens.push_back(static_cast<uint8_t>((litCode << 4u) | matchCode));
        if (litCode == 15u) {
            appendExt(litLen - 15u);
        }
        if (matchCode == 15u) {
            appendExt(matchLen - 18u);
        }
        if (litLen > 0u) {
            literals.insert(literals.end(), lits, lits + litLen);
        }
        if (matchLen > 0u) {
            offsets.push_back(offset);
            maxOffset = std::max(maxOffset, offset);
        }
    }

    // Literal run [lits, lits + litLen) followed by a match (matchLen may be 0 = literals only);
    // splits runs longer than one token can describe.
    void emitSequence(const uint8_t* lits, uint32_t litLen, uint32_t matchLen, uint32_t offset) {
        while (litLen > kParallelFastMaxLiteralRun) {
            emitToken(lits, kParallelFastMaxLiteralRun, 0u, 0u);
            lits += kParallelFastMaxLiteralRun;
            litLen -= kParallelFastMaxLiteralRun;
        }
        uint32_t first = std::min(matchLen, kParallelFastMaxMatchLen);
        // Keep every continuation chunk >= 4 bytes (a match code needs matchLen >= 4).
        if (matchLen > first && matchLen - first < 4u) {
            first -= 4u;
        }
        emitToken(lits, litLen, first, offset);
        matchLen -= first;
        while (matchLen > 0u) {
            uint32_t chunk = std::min(matchLen, kParallelFastMaxMatchLen);
            if (matchLen > chunk && matchLen - chunk < 4u) {
                chunk -= 4u;
            }
            emitToken(nullptr, 0u, chunk, offset);
            matchLen -= chunk;
        }
    }
};

// Greedy hash-chain-free LZ parse (same heuristics as the v1 Fast encoder) with a configurable
// window and hash size.
void parseParallelFast(std::span<const uint8_t> input, uint8_t level, uint32_t maxOffset, uint32_t hashBits,
                 ParallelFastStreams& s) {
    const uint32_t n = static_cast<uint32_t>(input.size());
    const uint8_t* const src = input.data();
    const uint32_t hashSize = 1u << hashBits;
    constexpr uint32_t kInvalid = 0xFFFFFFFFu;

    std::vector<uint32_t> hashPrimary(hashSize, kInvalid);
    const bool useTwoWay = (level >= 4u);
    std::vector<uint32_t> hashSecondary(useTwoWay ? hashSize : 0u, kInvalid);

    s.tokens.reserve(n / 8u + 16u);
    s.literals.reserve(n / 2u + 32u);
    s.offsets.reserve(n / 8u + 16u);

    uint32_t anchor = 0u;
    uint32_t pos = 0u;
    const uint32_t matchLimit = (n >= 8u) ? (n - 4u) : 0u;
    const uint32_t missShift = (level <= 2u) ? 5u : 8u;

    while (pos < matchLimit) {
        const uint32_t cur4 = readLe32(src + pos);
        const uint32_t h = hash4(cur4, hashBits);
        const uint32_t cand1 = hashPrimary[h];
        const uint32_t cand2 = useTwoWay ? hashSecondary[h] : kInvalid;
        if (useTwoWay) {
            hashSecondary[h] = cand1;
        }
        hashPrimary[h] = pos;

        uint32_t bestLen = 0u;
        uint32_t bestOff = 0u;
        auto evaluateCandidate = [&](uint32_t cand) {
            if (cand == kInvalid || cand >= pos) {
                return;
            }
            const uint32_t off = pos - cand;
            if (off > maxOffset || readLe32(src + cand) != cur4) {
                return;
            }
            uint32_t len = 4u;
            const uint32_t maxLen = n - pos;
            while (len + 4u <= maxLen && readLe32(src + cand + len) == readLe32(src + pos + len)) {
                len += 4u;
            }
            while (len < maxLen && src[cand + len] == src[pos + len]) {
                ++len;
            }
            if (len > bestLen) {
                bestLen = len;
                bestOff = off;
            }
        };
        evaluateCandidate(cand1);
        if (useTwoWay && cand2 != cand1) {
            evaluateCandidate(cand2);
        }

        if (bestLen < 4u) {
            pos += 1u + ((pos - anchor) >> missShift);
            continue;
        }

        s.emitSequence(src + anchor, pos - anchor, bestLen, bestOff);

        const uint32_t nextPos = pos + bestLen;
        if (level >= 3u && nextPos < matchLimit) {
            const uint32_t updateEnd = std::min<uint32_t>(nextPos, matchLimit);
            const uint32_t stride = (level >= 6u) ? 1u : 2u;
            for (uint32_t u = pos + 1u; u < updateEnd; u += stride) {
                const uint32_t uh = hash4(readLe32(src + u), hashBits);
                if (useTwoWay) {
                    hashSecondary[uh] = hashPrimary[uh];
                }
                hashPrimary[uh] = u;
            }
        }
        pos = nextPos;
        anchor = pos;
    }

    if (anchor < n) {
        s.emitSequence(src + anchor, n - anchor, 0u, 0u);
    }
}

void serializeParallelFast(const ParallelFastStreams& s, std::vector<uint8_t>& out) {
    const uint32_t offsetWidth = s.maxOffset > 0xFFFFu ? 3u : 2u;
    const size_t offsetBytes = alignUp4(s.offsets.size() * offsetWidth);
    const size_t ext16Bytes = alignUp4(s.ext16.size() * 2u);
    const size_t total = kHeaderBytes + offsetBytes + ext16Bytes + s.tokens.size() + s.ext8.size() + s.literals.size();

    out.assign(total, 0u);
    uint8_t* dst = out.data();
    writeLe32(dst + 0u, static_cast<uint32_t>(s.tokens.size()));
    writeLe32(dst + 4u, static_cast<uint32_t>(s.literals.size()));
    writeLe32(dst + 8u, static_cast<uint32_t>(s.offsets.size()));
    writeLe32(dst + 12u, static_cast<uint32_t>(s.ext8.size()));
    writeLe32(dst + 16u, static_cast<uint32_t>(s.ext16.size()));
    writeLe32(dst + 20u, offsetWidth);

    size_t cur = kHeaderBytes;
    for (size_t i = 0u; i < s.offsets.size(); ++i) {
        const uint32_t o = s.offsets[i];
        uint8_t* p = dst + cur + i * offsetWidth;
        p[0] = static_cast<uint8_t>(o & 0xFFu);
        p[1] = static_cast<uint8_t>((o >> 8u) & 0xFFu);
        if (offsetWidth == 3u) {
            p[2] = static_cast<uint8_t>((o >> 16u) & 0xFFu);
        }
    }
    cur += offsetBytes;
    for (size_t i = 0u; i < s.ext16.size(); ++i) {
        dst[cur + i * 2u] = static_cast<uint8_t>(s.ext16[i] & 0xFFu);
        dst[cur + i * 2u + 1u] = static_cast<uint8_t>(s.ext16[i] >> 8u);
    }
    cur += ext16Bytes;
    if (!s.tokens.empty()) {
        std::memcpy(dst + cur, s.tokens.data(), s.tokens.size());
        cur += s.tokens.size();
    }
    if (!s.ext8.empty()) {
        std::memcpy(dst + cur, s.ext8.data(), s.ext8.size());
        cur += s.ext8.size();
    }
    if (!s.literals.empty()) {
        std::memcpy(dst + cur, s.literals.data(), s.literals.size());
    }
}

} // namespace

Status encodeParallelFastBlock(
    std::span<const uint8_t> input,
    uint8_t level,
    std::vector<uint8_t>& outPayload) {
    CYFOLD_TRACE_SCOPE("CyFold.ParallelFast.Encode");
    if (input.empty() || input.size() > gpu::kParallelLayoutMaxBlockBytes) {
        return Status::error(ErrorCode::InvalidArgument, "Parallel Fast block input must be 1..262144 bytes");
    }
    // Same hash size as v1 for <= 64 KiB blocks (identical parse), larger for larger windows.
    const uint32_t hashBits = input.size() > 65536u ? 14u : 12u;

    ParallelFastStreams wide;
    parseParallelFast(input, level, std::min<uint32_t>(kMaxParallelOffset, static_cast<uint32_t>(input.size())), hashBits, wide);
    serializeParallelFast(wide, outPayload);
    if (wide.maxOffset > 0xFFFFu) {
        // 3-byte offsets cost one byte per match: keep them only if the far matches pay for it.
        ParallelFastStreams narrow;
        parseParallelFast(input, level, 0xFFFFu, hashBits, narrow);
        std::vector<uint8_t> narrowPayload;
        serializeParallelFast(narrow, narrowPayload);
        if (narrowPayload.size() <= outPayload.size()) {
            outPayload = std::move(narrowPayload);
        }
    }
    return Status::ok();
}

Status decodeParallelFastBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output) {
    CYFOLD_TRACE_SCOPE("CyFold.ParallelFast.Decode");
    if (payload.size() < kHeaderBytes) {
        return Status::error(ErrorCode::TruncatedInput, "Parallel Fast block shorter than header");
    }
    const uint8_t* const base = payload.data();
    const uint32_t tokenCount = readLe32(base + 0u);
    const uint32_t literalCount = readLe32(base + 4u);
    const uint32_t matchCount = readLe32(base + 8u);
    const uint32_t ext8Count = readLe32(base + 12u);
    const uint32_t ext16Count = readLe32(base + 16u);
    const uint32_t offsetWidth = readLe32(base + 20u);
    if (readLe32(base + 24u) != 0u || readLe32(base + 28u) != 0u) {
        return Status::error(ErrorCode::CorruptedStream, "Parallel Fast reserved header fields must be 0");
    }
    if (offsetWidth != 2u && offsetWidth != 3u) {
        return Status::error(ErrorCode::CorruptedStream, "Parallel Fast offsetWidth must be 2 or 3");
    }
    const size_t outCap = output.size();
    if (tokenCount == 0u || tokenCount > outCap || matchCount > tokenCount || ext8Count > 2ULL * tokenCount ||
        ext16Count > ext8Count || literalCount > outCap) {
        return Status::error(ErrorCode::CorruptedStream, "Parallel Fast stream counts inconsistent");
    }
    // 64-bit sums: no truncation on 32-bit targets. The payload must end exactly after the literals.
    const uint64_t offsetBytes = (static_cast<uint64_t>(matchCount) * offsetWidth + 3ULL) & ~3ULL;
    const uint64_t ext16Bytes = (static_cast<uint64_t>(ext16Count) * 2ULL + 3ULL) & ~3ULL;
    const uint64_t total = kHeaderBytes + offsetBytes + ext16Bytes + tokenCount + static_cast<uint64_t>(ext8Count) +
                           literalCount;
    if (total != payload.size()) {
        return Status::error(ErrorCode::TruncatedInput, "Parallel Fast sub-streams do not match payload size");
    }

    const uint8_t* const offsetsPtr = base + kHeaderBytes;
    const uint8_t* const ext16Ptr = offsetsPtr + offsetBytes;
    const uint8_t* const tokensPtr = ext16Ptr + ext16Bytes;
    const uint8_t* const ext8Ptr = tokensPtr + tokenCount;
    const uint8_t* const litPtr = ext8Ptr + ext8Count;
    const uint8_t* const payloadEnd = base + payload.size();

    uint8_t* const out = output.data();
    size_t outPos = 0u;
    uint32_t litCursor = 0u;
    uint32_t matchCursor = 0u;
    uint32_t ext8Cursor = 0u;
    uint32_t ext16Cursor = 0u;

    auto readExt = [&](uint32_t& len) -> bool {
        if (ext8Cursor >= ext8Count) {
            return false;
        }
        const uint32_t e = ext8Ptr[ext8Cursor++];
        if (e < 255u) {
            len += e;
            return true;
        }
        if (ext16Cursor >= ext16Count) {
            return false;
        }
        const uint8_t* p = ext16Ptr + static_cast<size_t>(ext16Cursor++) * 2u;
        len += 255u + (static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u));
        return true;
    };

    for (uint32_t t = 0u; t < tokenCount; ++t) {
        const uint32_t token = tokensPtr[t];
        uint32_t litLen = token >> 4u;
        const uint32_t matchCode = token & 0x0Fu;
        if (litLen == 15u && !readExt(litLen)) {
            return Status::error(ErrorCode::CorruptedStream, "Parallel Fast literal extension out of bounds");
        }
        uint32_t matchLen = 0u;
        if (matchCode != 0u) {
            matchLen = matchCode + 3u;
            if (matchCode == 15u && !readExt(matchLen)) {
                return Status::error(ErrorCode::CorruptedStream, "Parallel Fast match extension out of bounds");
            }
        }
        if (litLen + matchLen == 0u) {
            return Status::error(ErrorCode::CorruptedStream, "Parallel Fast empty token");
        }
        // litLen, matchLen <= 65808: sums below cannot overflow.
        if (litLen > literalCount - litCursor || litLen > outCap - outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Parallel Fast literal run out of bounds");
        }
        if (litLen > 0u) {
            const uint8_t* const litSrc = litPtr + litCursor;
            detail::lz::copyLiterals(out + outPos, litSrc, litLen, outCap - outPos,
                                     static_cast<size_t>(payloadEnd - litSrc));
            litCursor += litLen;
            outPos += litLen;
        }
        if (matchLen == 0u) {
            continue;
        }
        if (matchCursor >= matchCount) {
            return Status::error(ErrorCode::CorruptedStream, "Parallel Fast more matches than matchCount");
        }
        const uint8_t* const op = offsetsPtr + static_cast<size_t>(matchCursor) * offsetWidth;
        uint32_t offset = static_cast<uint32_t>(op[0]) | (static_cast<uint32_t>(op[1]) << 8u);
        if (offsetWidth == 3u) {
            offset |= static_cast<uint32_t>(op[2]) << 16u;
        }
        ++matchCursor;
        if (offset == 0u || offset > outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Parallel Fast match offset out of bounds");
        }
        if (matchLen > outCap - outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Parallel Fast match length out of bounds");
        }
        detail::lz::copyMatch(out + outPos, offset, matchLen, outCap - outPos);
        outPos += matchLen;
    }

    if (outPos != outCap || litCursor != literalCount || matchCursor != matchCount || ext8Cursor != ext8Count ||
        ext16Cursor != ext16Count) {
        return Status::error(ErrorCode::CorruptedStream, "Parallel Fast block streams not fully consumed");
    }
    return Status::ok();
}

} // namespace cyfold
