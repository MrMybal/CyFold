#include "core/Trace.h"

#include "cyfold/codec/FastCodec.h"

#include <algorithm>
#include <array>
#include <cstring>

#include "cyfold/core/Cpu.h"
#include "cyfold/core/Types.h"
#include "cyfold/shared/GpuFrameDesc.h"

namespace cyfold {

namespace {

inline uint32_t readLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline void writeLe16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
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

void appendExtraLen(std::vector<uint8_t>& extraLens, uint32_t extra) {
    while (extra >= 255u) {
        extraLens.push_back(255u);
        extra -= 255u;
    }
    extraLens.push_back(static_cast<uint8_t>(extra));
}

} // namespace

Status encodeFastBlock(
    std::span<const uint8_t> input,
    uint8_t level,
    std::vector<uint8_t>& outPayload) {
    CYFOLD_TRACE_SCOPE("CyFold.Fast.Encode");
    if (input.size() > kMaxBlockSize) {
        return Status::error(ErrorCode::InvalidArgument, "Fast block input exceeds 64 KB");
    }

    const uint32_t n = static_cast<uint32_t>(input.size());
    const uint8_t* const src = input.data();

    // Compact L1-resident hash table (4096 entries x 2 bytes = 8 KB, zero heap allocation).
    constexpr uint32_t kHashBits = 12u;
    constexpr uint32_t kHashSize = 1u << kHashBits;
    constexpr uint16_t kInvalidPos = 0xFFFFu;

    std::array<uint16_t, kHashSize> hashPrimary{};
    hashPrimary.fill(kInvalidPos);
    std::array<uint16_t, kHashSize> hashSecondary{};
    const bool useTwoWay = (level >= 4u);
    if (useTwoWay) {
        hashSecondary.fill(kInvalidPos);
    }

    std::vector<uint8_t> tokens;
    std::vector<uint8_t> literals;
    std::vector<uint16_t> offsets;
    std::vector<uint8_t> extraLens;

    tokens.reserve(n / 8u + 16u);
    literals.reserve(n / 2u + 32u);
    offsets.reserve(n / 8u + 16u);
    extraLens.reserve(64u);

    uint32_t anchor = 0u;
    uint32_t pos = 0u;
    const uint32_t matchLimit = (n >= 8u) ? (n - 4u) : 0u;
    uint32_t missShift = (level <= 2u) ? 5u : 8u;

    while (pos < matchLimit) {
        const uint32_t cur4 = readLe32(src + pos);
        const uint32_t h = hash4(cur4, kHashBits);

        const uint16_t cand1 = hashPrimary[h];
        const uint16_t cand2 = useTwoWay ? hashSecondary[h] : kInvalidPos;

        if (useTwoWay) {
            hashSecondary[h] = cand1;
        }
        hashPrimary[h] = static_cast<uint16_t>(pos);

        uint32_t bestLen = 0u;
        uint32_t bestOff = 0u;

        auto evaluateCandidate = [&](uint16_t cand) {
            if (cand == kInvalidPos || cand >= pos) {
                return;
            }
            const uint32_t off = pos - static_cast<uint32_t>(cand);
            if (off == 0u || off > 65535u) {
                return;
            }
            if (readLe32(src + cand) != cur4) {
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
            const uint32_t step = 1u + ((pos - anchor) >> missShift);
            pos += step;
            continue;
        }

        // Emit literal run [anchor, pos) + match (bestOff, bestLen).
        const uint32_t litLen = pos - anchor;
        const uint8_t litCode = static_cast<uint8_t>(std::min<uint32_t>(litLen, 15u));
        const uint8_t matchCode = static_cast<uint8_t>(std::min<uint32_t>(bestLen - 3u, 15u));
        tokens.push_back(static_cast<uint8_t>((litCode << 4u) | matchCode));

        if (litCode == 15u) {
            appendExtraLen(extraLens, litLen - 15u);
        }
        if (matchCode == 15u) {
            appendExtraLen(extraLens, bestLen - 18u);
        }

        if (litLen > 0u) {
            literals.insert(literals.end(), src + anchor, src + pos);
        }
        offsets.push_back(static_cast<uint16_t>(bestOff));

        // Update hash table at interior positions for higher levels.
        const uint32_t nextPos = pos + bestLen;
        if (level >= 3u && nextPos < matchLimit) {
            const uint32_t updateStart = pos + 1u;
            const uint32_t updateEnd = std::min<uint32_t>(nextPos, matchLimit);
            const uint32_t stride = (level >= 6u) ? 1u : 2u;
            for (uint32_t u = updateStart; u < updateEnd; u += stride) {
                const uint32_t uh = hash4(readLe32(src + u), kHashBits);
                if (useTwoWay) {
                    hashSecondary[uh] = hashPrimary[uh];
                }
                hashPrimary[uh] = static_cast<uint16_t>(u);
            }
        }

        pos = nextPos;
        anchor = pos;
    }

    // Trailing literals token (matchCode == 0).
    const uint32_t trailingLits = n - anchor;
    if (trailingLits > 0u || tokens.empty()) {
        const uint8_t litCode = static_cast<uint8_t>(std::min<uint32_t>(trailingLits, 15u));
        tokens.push_back(static_cast<uint8_t>(litCode << 4u));
        if (litCode == 15u) {
            appendExtraLen(extraLens, trailingLits - 15u);
        }
        if (trailingLits > 0u) {
            literals.insert(literals.end(), src + anchor, src + n);
        }
    }

    const size_t offsetBytes = alignUp4(offsets.size() * sizeof(uint16_t));
    const size_t totalBytes =
        sizeof(gpu::FastBlockHeader) + offsetBytes + tokens.size() + extraLens.size() + literals.size();

    outPayload.assign(totalBytes, 0u);
    uint8_t* dst = outPayload.data();
    writeLe32(dst + 0u, static_cast<uint32_t>(tokens.size()));
    writeLe32(dst + 4u, static_cast<uint32_t>(literals.size()));
    writeLe32(dst + 8u, static_cast<uint32_t>(offsets.size()));
    writeLe32(dst + 12u, static_cast<uint32_t>(extraLens.size()));

    size_t cursor = sizeof(gpu::FastBlockHeader);
    for (size_t i = 0u; i < offsets.size(); ++i) {
        writeLe16(dst + cursor + i * 2u, offsets[i]);
    }
    cursor += offsetBytes;

    if (!tokens.empty()) {
        std::memcpy(dst + cursor, tokens.data(), tokens.size());
        cursor += tokens.size();
    }
    if (!extraLens.empty()) {
        std::memcpy(dst + cursor, extraLens.data(), extraLens.size());
        cursor += extraLens.size();
    }
    if (!literals.empty()) {
        std::memcpy(dst + cursor, literals.data(), literals.size());
    }

    return Status::ok();
}

Status decodeFastBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output) {
    CYFOLD_TRACE_SCOPE("CyFold.Fast.Decode");
    switch (activeSimdBackend()) {
#if defined(CYFOLD_HAS_AVX512_TU)
        case SimdBackend::Avx512:
            return decodeFastBlockAvx512(payload, output);
#endif
#if defined(CYFOLD_HAS_AVX2_TU)
        case SimdBackend::Avx2:
            return decodeFastBlockAvx2(payload, output);
#endif
#if defined(CYFOLD_HAS_NEON_TU)
        case SimdBackend::Neon:
            return decodeFastBlockNeon(payload, output);
#endif
        default:
            return decodeFastBlockScalar(payload, output);
    }
}

} // namespace cyfold
