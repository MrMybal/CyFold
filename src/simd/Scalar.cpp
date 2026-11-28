#include "cyfold/core/Cpu.h"
#include "cyfold/codec/FastCodec.h"
#include "cyfold/codec/Rans32.h"
#include "cyfold/codec/StructuredCodec.h"
#include "cyfold/shared/GpuFrameDesc.h"
#include "../codec/LzCopy.h"

#include <cstring>

namespace cyfold {

namespace {

inline uint16_t readLe16Scalar(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t readLe32Scalar(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

// Exact, branchy reference decoder (used when the stream holds no renormalisation word at all).
Status decodeRans32ScalarChecked(const Rans32ParsedHeader& parsed, std::span<uint8_t> output) {
    uint32_t states[32];
    uint32_t cursors[32];
    uint32_t ends[32];
    for (uint32_t l = 0u; l < 32u; ++l) {
        states[l] = parsed.initialStates[l];
        cursors[l] = parsed.laneWordOffsets[l];
        ends[l] = parsed.laneWordOffsets[l] + parsed.laneWordCounts[l];
    }
    const size_t n = output.size();
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t l = static_cast<uint32_t>(i & 31u);
        uint32_t s = states[l];
        const uint32_t slot = s & (gpu::kRansProbScale - 1u);
        const uint32_t info = parsed.slotInfo[slot];
        output[i] = static_cast<uint8_t>(info & 0xFFu);
        s = ((info >> 8u) & 0xFFFu) * (s >> gpu::kRansProbBits) + (slot - (info >> 20u));
        if (s < gpu::kRansStateLowerBound) {
            if (cursors[l] >= ends[l]) {
                return Status::error(ErrorCode::CorruptedStream, "Rans32 lane word underflow");
            }
            s = (s << 16u) | readLe16Scalar(parsed.wordsBase + static_cast<size_t>(cursors[l]) * 2u);
            ++cursors[l];
        }
        states[l] = s;
    }
    for (uint32_t l = 0u; l < 32u; ++l) {
        if (cursors[l] != ends[l] || states[l] != gpu::kRansStateLowerBound) {
            return Status::error(ErrorCode::CorruptedStream, "Rans32 final lane state/cursor mismatch");
        }
    }
    return Status::ok();
}

} // namespace

void bulkCopyBytesScalar(void* dst, const void* src, size_t bytes) noexcept {
    if (bytes == 0u || dst == src) {
        return;
    }
    std::memcpy(dst, src, bytes);
}

void matchCopyBytesScalar(uint8_t* dst, size_t offset, size_t length) noexcept {
    if (length == 0u) {
        return;
    }
    const uint8_t* src = dst - offset;
    if (offset >= length) {
        std::memcpy(dst, src, length);
        return;
    }
    if (offset == 1u) {
        std::memset(dst, src[0], length);
        return;
    }
    for (size_t i = 0u; i < length; ++i) {
        dst[i] = src[i];
    }
}

// Canonical Fast-profile decoder. LZ reconstruction is not ISA-specific, so every backend entry point
// (decodeFastBlockAvx2/Avx512/Neon) forwards here; speed comes from the wild-copy primitives in
// LzCopy.h (16-byte chunk copies with in-bounds overrun, pattern expansion for short offsets).
Status decodeFastBlockScalar(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output) {
    if (payload.size() < sizeof(gpu::FastBlockHeader)) {
        return Status::error(ErrorCode::TruncatedInput, "Fast block shorter than header");
    }

    const uint8_t* const base = payload.data();
    const uint32_t tokenCount = readLe32Scalar(base + 0u);
    const uint32_t literalCount = readLe32Scalar(base + 4u);
    const uint32_t matchCount = readLe32Scalar(base + 8u);
    const uint32_t extraLenBytes = readLe32Scalar(base + 12u);

    // 64-bit arithmetic throughout: no truncation on 32-bit targets.
    const uint64_t offsetBytes = (static_cast<uint64_t>(matchCount) * 2ULL + 3ULL) & ~uint64_t{3u};
    const uint64_t totalNeeded = static_cast<uint64_t>(sizeof(gpu::FastBlockHeader)) +
                                 offsetBytes +
                                 static_cast<uint64_t>(tokenCount) +
                                 static_cast<uint64_t>(extraLenBytes) +
                                 static_cast<uint64_t>(literalCount);
    if (totalNeeded > payload.size()) {
        return Status::error(ErrorCode::TruncatedInput, "Fast block sub-streams exceed payload size");
    }
    if (matchCount > tokenCount) {
        return Status::error(ErrorCode::CorruptedStream, "Fast block matchCount exceeds tokenCount");
    }

    const uint8_t* const offsetsPtr = base + sizeof(gpu::FastBlockHeader);
    const uint8_t* const tokensPtr = offsetsPtr + offsetBytes;
    const uint8_t* const extraPtr = tokensPtr + tokenCount;
    const uint8_t* const litPtr = extraPtr + extraLenBytes;
    const uint8_t* const payloadEnd = base + payload.size();

    uint8_t* const out = output.data();
    const size_t outCap = output.size();

    size_t outPos = 0u;
    size_t litCursor = 0u;
    size_t matchCursor = 0u;
    size_t extraCursor = 0u;

    auto readExtra = [&](uint32_t& acc) -> bool {
        for (;;) {
            if (extraCursor >= extraLenBytes) {
                return false;
            }
            const uint8_t b = extraPtr[extraCursor++];
            acc += b;
            if (acc > outCap) {
                return false;
            }
            if (b < 255u) {
                return true;
            }
        }
    };

    for (uint32_t t = 0u; t < tokenCount; ++t) {
        const uint8_t token = tokensPtr[t];
        uint32_t litLen = static_cast<uint32_t>(token >> 4u);
        const uint32_t matchCode = static_cast<uint32_t>(token & 0x0Fu);

        if (litLen == 15u) {
            if (!readExtra(litLen)) {
                return Status::error(ErrorCode::CorruptedStream, "Fast block truncated/overflow literal extraLen");
            }
        }
        if (litLen > literalCount - litCursor || litLen > outCap - outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Fast block literal run out of bounds");
        }
        if (litLen > 0u) {
            const uint8_t* const litSrc = litPtr + litCursor;
            detail::lz::copyLiterals(out + outPos, litSrc, litLen, outCap - outPos,
                                     static_cast<size_t>(payloadEnd - litSrc));
            litCursor += litLen;
            outPos += litLen;
        }

        if (matchCode == 0u) {
            continue;
        }

        uint32_t matchLen = matchCode + 3u;
        if (matchCode == 15u) {
            if (!readExtra(matchLen)) {
                return Status::error(ErrorCode::CorruptedStream, "Fast block truncated/overflow match extraLen");
            }
        }
        if (matchCursor >= matchCount) {
            return Status::error(ErrorCode::CorruptedStream, "Fast block match count underflow");
        }
        const uint32_t offset = readLe16Scalar(offsetsPtr + matchCursor * 2u);
        ++matchCursor;

        if (offset == 0u || offset > outPos) {
            return Status::error(ErrorCode::InvalidLzOffset, "Fast block invalid LZ match offset");
        }
        if (matchLen > outCap - outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Fast block match exceeds output bounds");
        }
        detail::lz::copyMatch(out + outPos, offset, matchLen, outCap - outPos);
        outPos += matchLen;
    }

    if (outPos != outCap || litCursor != literalCount || matchCursor != matchCount ||
        extraCursor != extraLenBytes) {
        return Status::error(ErrorCode::OutputSizeMismatch, "Fast block decoded size/stream count mismatch");
    }

    return Status::ok();
}

Status decodeRans32Scalar(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output) {
    Rans32ParsedHeader parsed;
    Status st = parseRans32HeaderAndTable(encoded, output.size(), parsed);
    if (!st.isOk()) {
        return st;
    }

    const size_t n = output.size();
    if (n == 0u) {
        return Status::ok();
    }
    if ((parsed.flags & gpu::kRansFlagRaw) != 0u) {
        std::memcpy(output.data(), parsed.wordsBase, n);
        return Status::ok();
    }
    if ((parsed.flags & gpu::kRansFlagSingleSymbol) != 0u) {
        std::memset(output.data(), parsed.singleSymbol, n);
        return Status::ok();
    }
    if (parsed.streamBytes < 2u) {
        // No renormalisation word at all: a valid stream never renormalises here, so use the exact
        // checked path (keeps the branch-free loop below free of a "no readable word" special case).
        return decodeRans32ScalarChecked(parsed, output);
    }

    uint32_t states[32];
    uint32_t cursors[32];
    uint32_t ends[32];
    for (uint32_t l = 0u; l < 32u; ++l) {
        states[l] = parsed.initialStates[l];
        cursors[l] = parsed.laneWordOffsets[l];
        ends[l] = parsed.laneWordOffsets[l] + parsed.laneWordCounts[l];
    }

    uint8_t* const out = output.data();
    const uint8_t* const wordsBase = parsed.wordsBase;
    const uint32_t* const slotInfo = parsed.slotInfo;

    // Branch-free renormalisation: whether a lane needs a word is data-dependent and close to
    // random, so a branch mispredicts constantly (dominant cost on ARM cores). The word is always
    // loaded (from index 0 when the lane is exhausted, which is in bounds since streamBytes >= 2)
    // and selected; an underflow is recorded and reported after the loop.
    uint32_t underflow = 0u;
    auto step = [&](uint32_t l, uint8_t* dst) {
        const uint32_t s = states[l];
        const uint32_t slot = s & (gpu::kRansProbScale - 1u);
        const uint32_t info = slotInfo[slot];
        *dst = static_cast<uint8_t>(info);
        const uint32_t x = ((info >> 8u) & 0xFFFu) * (s >> gpu::kRansProbBits) + (slot - (info >> 20u));
        const uint32_t need = x < gpu::kRansStateLowerBound ? 1u : 0u;
        const uint32_t cur = cursors[l];
        const uint32_t inRange = cur < ends[l] ? 1u : 0u;
        underflow |= need & (inRange ^ 1u);
        const uint32_t idx = inRange != 0u ? cur : 0u;
        const uint32_t w = readLe16Scalar(wordsBase + static_cast<size_t>(idx) * 2u);
        states[l] = need != 0u ? ((x << 16u) | w) : x;
        cursors[l] = cur + need;
    };

    const size_t fullRounds = n / 32u;
    for (size_t r = 0u; r < fullRounds; ++r) {
        uint8_t* const dst = out + r * 32u;
        for (uint32_t l = 0u; l < 32u; ++l) {
            step(l, dst + l);
        }
    }
    const size_t rem = n & 31u;
    uint8_t* const tailDst = out + fullRounds * 32u;
    for (size_t l = 0u; l < rem; ++l) {
        step(static_cast<uint32_t>(l), tailDst + l);
    }

    if (underflow != 0u) {
        return Status::error(ErrorCode::CorruptedStream, "Rans32 lane word underflow");
    }
    for (uint32_t l = 0u; l < 32u; ++l) {
        if (cursors[l] != ends[l] || states[l] != gpu::kRansStateLowerBound) {
            return Status::error(ErrorCode::CorruptedStream, "Rans32 final lane state/cursor mismatch");
        }
    }

    return Status::ok();
}

void byteShuffleScalar(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept {
    const size_t count = size / stride;
    const size_t aligned = count * stride;
    for (size_t i = 0u; i < count; ++i) {
        for (size_t p = 0u; p < stride; ++p) {
            dst[p * count + i] = src[i * stride + p];
        }
    }
    if (aligned < size) {
        std::memcpy(dst + aligned, src + aligned, size - aligned);
    }
}

void byteUnshuffleScalar(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept {
    const size_t count = size / stride;
    const size_t aligned = count * stride;
    for (size_t i = 0u; i < count; ++i) {
        for (size_t p = 0u; p < stride; ++p) {
            dst[i * stride + p] = src[p * count + i];
        }
    }
    if (aligned < size) {
        std::memcpy(dst + aligned, src + aligned, size - aligned);
    }
}

} // namespace cyfold
