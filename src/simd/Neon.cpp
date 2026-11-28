#include "cyfold/core/SimdConfig.h"

#if defined(CYFOLD_HAS_NEON_TU)

#include "cyfold/core/Cpu.h"
#include "cyfold/codec/FastCodec.h"
#include "cyfold/codec/Rans32.h"
#include "cyfold/codec/StructuredCodec.h"
#include "cyfold/shared/GpuFrameDesc.h"

#include <arm_neon.h>
#include <cstring>

namespace cyfold {

namespace {

inline uint16_t readLe16Neon(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

} // namespace

void bulkCopyBytesNeon(void* dst, const void* src, size_t bytes) noexcept {
    if (bytes == 0u || dst == src) {
        return;
    }
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);

    size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const uint8x16_t v0 = vld1q_u8(s + i);
        const uint8x16_t v1 = vld1q_u8(s + i + 16u);
        vst1q_u8(d + i, v0);
        vst1q_u8(d + i + 16u, v1);
    }
    for (; i + 16u <= bytes; i += 16u) {
        const uint8x16_t v = vld1q_u8(s + i);
        vst1q_u8(d + i, v);
    }
    if (i < bytes) {
        std::memcpy(d + i, s + i, bytes - i);
    }
}

void matchCopyBytesNeon(uint8_t* dst, size_t offset, size_t length) noexcept {
    if (length == 0u) {
        return;
    }
    const uint8_t* src = dst - offset;
    if (offset == 1u) {
        const uint8x16_t fill = vdupq_n_u8(src[0]);
        size_t i = 0u;
        for (; i + 16u <= length; i += 16u) {
            vst1q_u8(dst + i, fill);
        }
        if (i < length) {
            std::memset(dst + i, src[0], length - i);
        }
        return;
    }
    if (offset >= 16u) {
        size_t i = 0u;
        for (; i + 16u <= length; i += 16u) {
            const uint8x16_t v = vld1q_u8(src + i);
            vst1q_u8(dst + i, v);
        }
        for (; i < length; ++i) {
            dst[i] = src[i];
        }
        return;
    }
    for (size_t i = 0u; i < length; ++i) {
        dst[i] = src[i];
    }
}

Status decodeFastBlockNeon(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output) {
    // LZ reconstruction is ISA-independent: share the single optimised implementation.
    return decodeFastBlockScalar(payload, output);
}

Status decodeRans32Neon(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output) {
    Rans32ParsedHeader parsed;
    Status st = parseRans32HeaderAndTable(encoded, output.size(), parsed);
    if (!st.isOk()) {
        return st;
    }

    const size_t n = output.size();
    if (n == 0u || (parsed.flags & (gpu::kRansFlagRaw | gpu::kRansFlagSingleSymbol)) != 0u ||
        parsed.streamBytes < 2u) {
        return decodeRans32Scalar(encoded, output); // trivial / degenerate streams
    }

    uint8_t* const out = output.data();
    const uint8_t* const wordsBase = parsed.wordsBase;
    const uint32_t* const slotInfo = parsed.slotInfo;

    // 8 groups of 4 lanes; state / cursor / end vectors stay in registers. NEON has no gather, so the
    // four table lookups and word loads are scalar, but every select is branch-free (renormalisation
    // is unpredictable, and mispredictions dominate on ARM cores).
    uint32x4_t vS[8];
    uint32x4_t vC[8];
    uint32x4_t vE[8];
    for (uint32_t g = 0u; g < 8u; ++g) {
        vS[g] = vld1q_u32(parsed.initialStates + g * 4u);
        vC[g] = vld1q_u32(parsed.laneWordOffsets + g * 4u);
        vE[g] = vaddq_u32(vC[g], vld1q_u32(parsed.laneWordCounts + g * 4u));
    }
    const uint32x4_t vMask12 = vdupq_n_u32(gpu::kRansProbScale - 1u);
    const uint32x4_t vMaskFreq = vdupq_n_u32(0xFFFu);
    const uint32x4_t vL = vdupq_n_u32(gpu::kRansStateLowerBound);
    uint32x4_t vUnder = vdupq_n_u32(0u);

    const size_t fullRounds = n / 32u;
    for (size_t r = 0u; r < fullRounds; ++r) {
        uint8_t* const dst = out + r * 32u;
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32x4_t vSlot = vandq_u32(vS[g], vMask12);
            uint32_t info[4];
            info[0] = slotInfo[vgetq_lane_u32(vSlot, 0)];
            info[1] = slotInfo[vgetq_lane_u32(vSlot, 1)];
            info[2] = slotInfo[vgetq_lane_u32(vSlot, 2)];
            info[3] = slotInfo[vgetq_lane_u32(vSlot, 3)];
            const uint32x4_t vInfo = vld1q_u32(info);
            dst[g * 4u + 0u] = static_cast<uint8_t>(info[0]);
            dst[g * 4u + 1u] = static_cast<uint8_t>(info[1]);
            dst[g * 4u + 2u] = static_cast<uint8_t>(info[2]);
            dst[g * 4u + 3u] = static_cast<uint8_t>(info[3]);

            const uint32x4_t vFreq = vandq_u32(vshrq_n_u32(vInfo, 8), vMaskFreq);
            const uint32x4_t vCdf = vshrq_n_u32(vInfo, 20);
            const uint32x4_t vX = vmlaq_u32(vsubq_u32(vSlot, vCdf), vFreq, vshrq_n_u32(vS[g], 12));

            const uint32x4_t vNeed = vcltq_u32(vX, vL);           // all-ones where renormalisation is needed
            const uint32x4_t vInRange = vcltq_u32(vC[g], vE[g]);
            vUnder = vorrq_u32(vUnder, vbicq_u32(vNeed, vInRange)); // need && !inRange
            const uint32x4_t vIdx = vandq_u32(vC[g], vInRange);     // exhausted lanes read word 0 (in bounds)
            uint32_t w[4];
            w[0] = readLe16Neon(wordsBase + static_cast<size_t>(vgetq_lane_u32(vIdx, 0)) * 2u);
            w[1] = readLe16Neon(wordsBase + static_cast<size_t>(vgetq_lane_u32(vIdx, 1)) * 2u);
            w[2] = readLe16Neon(wordsBase + static_cast<size_t>(vgetq_lane_u32(vIdx, 2)) * 2u);
            w[3] = readLe16Neon(wordsBase + static_cast<size_t>(vgetq_lane_u32(vIdx, 3)) * 2u);
            const uint32x4_t vRenormed = vorrq_u32(vshlq_n_u32(vX, 16), vld1q_u32(w));
            vS[g] = vbslq_u32(vNeed, vRenormed, vX);
            vC[g] = vsubq_u32(vC[g], vNeed); // need lanes are all-ones (-1) -> cursor + 1
        }
    }
    if (vmaxvq_u32(vUnder) != 0u) {
        return Status::error(ErrorCode::CorruptedStream, "Rans32 NEON lane word underflow");
    }

    alignas(16) uint32_t states[32];
    alignas(16) uint32_t cursors[32];
    alignas(16) uint32_t ends[32];
    for (uint32_t g = 0u; g < 8u; ++g) {
        vst1q_u32(states + g * 4u, vS[g]);
        vst1q_u32(cursors + g * 4u, vC[g]);
        vst1q_u32(ends + g * 4u, vE[g]);
    }

    const size_t rem = n & 31u;
    uint8_t* const tailDst = out + fullRounds * 32u;
    for (size_t l = 0u; l < rem; ++l) {
        uint32_t s = states[l];
        const uint32_t slot = s & (gpu::kRansProbScale - 1u);
        const uint32_t inf = slotInfo[slot];
        tailDst[l] = static_cast<uint8_t>(inf & 0xFFu);
        s = ((inf >> 8u) & 0xFFFu) * (s >> gpu::kRansProbBits) + (slot - (inf >> 20u));
        if (s < gpu::kRansStateLowerBound) {
            if (cursors[l] >= ends[l]) {
                return Status::error(ErrorCode::CorruptedStream, "Rans32 NEON tail word underflow");
            }
            s = (s << 16u) | readLe16Neon(wordsBase + static_cast<size_t>(cursors[l]) * 2u);
            ++cursors[l];
        }
        states[l] = s;
    }

    for (uint32_t l = 0u; l < 32u; ++l) {
        if (cursors[l] != ends[l] || states[l] != gpu::kRansStateLowerBound) {
            return Status::error(ErrorCode::CorruptedStream, "Rans32 NEON final lane state/cursor mismatch");
        }
    }
    return Status::ok();
}

void byteShuffleNeon(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept {
    const size_t count = size / stride;
    const size_t aligned = count * stride;

    if (stride == 4u) {
        uint8_t* p0 = dst;
        uint8_t* p1 = dst + count;
        uint8_t* p2 = dst + count * 2u;
        uint8_t* p3 = dst + count * 3u;
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const uint8x16x4_t v = vld4q_u8(src + i * 4u);
            vst1q_u8(p0 + i, v.val[0]);
            vst1q_u8(p1 + i, v.val[1]);
            vst1q_u8(p2 + i, v.val[2]);
            vst1q_u8(p3 + i, v.val[3]);
        }
        for (; i < count; ++i) {
            p0[i] = src[i * 4u + 0u];
            p1[i] = src[i * 4u + 1u];
            p2[i] = src[i * 4u + 2u];
            p3[i] = src[i * 4u + 3u];
        }
        if (aligned < size) {
            std::memcpy(dst + aligned, src + aligned, size - aligned);
        }
        return;
    }

    if (stride == 2u) {
        uint8_t* p0 = dst;
        uint8_t* p1 = dst + count;
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            const uint8x16x2_t v = vld2q_u8(src + i * 2u);
            vst1q_u8(p0 + i, v.val[0]);
            vst1q_u8(p1 + i, v.val[1]);
        }
        for (; i < count; ++i) {
            p0[i] = src[i * 2u + 0u];
            p1[i] = src[i * 2u + 1u];
        }
        if (aligned < size) {
            std::memcpy(dst + aligned, src + aligned, size - aligned);
        }
        return;
    }

    byteShuffleScalar(src, dst, size, stride);
}

void byteUnshuffleNeon(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept {
    const size_t count = size / stride;
    const size_t aligned = count * stride;

    if (stride == 4u) {
        const uint8_t* p0 = src;
        const uint8_t* p1 = src + count;
        const uint8_t* p2 = src + count * 2u;
        const uint8_t* p3 = src + count * 3u;
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            uint8x16x4_t v;
            v.val[0] = vld1q_u8(p0 + i);
            v.val[1] = vld1q_u8(p1 + i);
            v.val[2] = vld1q_u8(p2 + i);
            v.val[3] = vld1q_u8(p3 + i);
            vst4q_u8(dst + i * 4u, v);
        }
        for (; i < count; ++i) {
            dst[i * 4u + 0u] = p0[i];
            dst[i * 4u + 1u] = p1[i];
            dst[i * 4u + 2u] = p2[i];
            dst[i * 4u + 3u] = p3[i];
        }
        if (aligned < size) {
            std::memcpy(dst + aligned, src + aligned, size - aligned);
        }
        return;
    }

    if (stride == 2u) {
        const uint8_t* p0 = src;
        const uint8_t* p1 = src + count;
        size_t i = 0u;
        for (; i + 16u <= count; i += 16u) {
            uint8x16x2_t v;
            v.val[0] = vld1q_u8(p0 + i);
            v.val[1] = vld1q_u8(p1 + i);
            vst2q_u8(dst + i * 2u, v);
        }
        for (; i < count; ++i) {
            dst[i * 2u + 0u] = p0[i];
            dst[i * 2u + 1u] = p1[i];
        }
        if (aligned < size) {
            std::memcpy(dst + aligned, src + aligned, size - aligned);
        }
        return;
    }

    byteUnshuffleScalar(src, dst, size, stride);
}

} // namespace cyfold

#endif // CYFOLD_HAS_NEON_TU
