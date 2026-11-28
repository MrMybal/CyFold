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

inline uint32_t readLe32Neon(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline size_t alignUp4Neon(size_t n) noexcept {
    return (n + 3u) & ~size_t{3u};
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
    if (payload.size() < sizeof(gpu::FastBlockHeader)) {
        return Status::error(ErrorCode::TruncatedInput, "Fast block shorter than header");
    }

    const uint8_t* const base = payload.data();
    const uint32_t tokenCount = readLe32Neon(base + 0u);
    const uint32_t literalCount = readLe32Neon(base + 4u);
    const uint32_t matchCount = readLe32Neon(base + 8u);
    const uint32_t extraLenBytes = readLe32Neon(base + 12u);

    const uint64_t offsetBytes = alignUp4Neon(static_cast<uint64_t>(matchCount) * 2ULL);
    const uint64_t totalNeeded = static_cast<uint64_t>(sizeof(gpu::FastBlockHeader)) +
                                 offsetBytes +
                                 static_cast<uint64_t>(tokenCount) +
                                 static_cast<uint64_t>(extraLenBytes) +
                                 static_cast<uint64_t>(literalCount);
    if (totalNeeded > payload.size()) {
        return Status::error(ErrorCode::TruncatedInput, "Fast block sub-streams exceed payload size");
    }

    const uint8_t* const offsetsPtr = base + sizeof(gpu::FastBlockHeader);
    const uint8_t* const tokensPtr = offsetsPtr + offsetBytes;
    const uint8_t* const extraPtr = tokensPtr + tokenCount;
    const uint8_t* const litPtr = extraPtr + extraLenBytes;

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
            bulkCopyBytesNeon(out + outPos, litPtr + litCursor, litLen);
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
        const uint32_t offset = readLe16Neon(offsetsPtr + matchCursor * 2u);
        ++matchCursor;

        if (offset == 0u || offset > outPos) {
            return Status::error(ErrorCode::InvalidLzOffset, "Fast block invalid LZ match offset");
        }
        if (matchLen > outCap - outPos) {
            return Status::error(ErrorCode::CorruptedStream, "Fast block match exceeds output bounds");
        }
        matchCopyBytesNeon(out + outPos, offset, matchLen);
        outPos += matchLen;
    }

    if (outPos != outCap || litCursor != literalCount || matchCursor != matchCount ||
        extraCursor != extraLenBytes) {
        return Status::error(ErrorCode::OutputSizeMismatch, "Fast block decoded size/stream count mismatch");
    }

    return Status::ok();
}

Status decodeRans32Neon(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output) {
    Rans32ParsedHeader parsed{};
    Status st = parseRans32HeaderAndTable(encoded, output.size(), parsed);
    if (!st.isOk()) {
        return st;
    }

    const size_t n = output.size();
    if (n == 0u) {
        return Status::ok();
    }
    if ((parsed.flags & gpu::kRansFlagRaw) != 0u) {
        bulkCopyBytesNeon(output.data(), parsed.wordsBase, n);
        return Status::ok();
    }
    if ((parsed.flags & gpu::kRansFlagSingleSymbol) != 0u) {
        std::memset(output.data(), parsed.singleSymbol, n);
        return Status::ok();
    }

    alignas(16) uint32_t states[32];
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

    const uint32x4_t vMask12 = vdupq_n_u32(gpu::kRansProbScale - 1u);
    const size_t fullRounds = n / 32u;
    const size_t rem = n & 31u;

    for (size_t r = 0u; r < fullRounds; ++r) {
        uint8_t* const dst = out + r * 32u;
        for (uint32_t g = 0u; g < 32u; g += 4u) {
            uint32x4_t vState = vld1q_u32(states + g);
            const uint32x4_t vSlot = vandq_u32(vState, vMask12);
            alignas(16) uint32_t slots[4];
            vst1q_u32(slots, vSlot);

            const uint32_t i0 = slotInfo[slots[0]];
            const uint32_t i1 = slotInfo[slots[1]];
            const uint32_t i2 = slotInfo[slots[2]];
            const uint32_t i3 = slotInfo[slots[3]];

            dst[g + 0u] = static_cast<uint8_t>(i0 & 0xFFu);
            dst[g + 1u] = static_cast<uint8_t>(i1 & 0xFFu);
            dst[g + 2u] = static_cast<uint8_t>(i2 & 0xFFu);
            dst[g + 3u] = static_cast<uint8_t>(i3 & 0xFFu);

            const uint32_t infoArr[4] = {i0, i1, i2, i3};
            const uint32x4_t vInfo = vld1q_u32(infoArr);
            const uint32x4_t vFreq = vandq_u32(vshrq_n_u32(vInfo, 8), vMask12);
            const uint32x4_t vCdf = vshrq_n_u32(vInfo, 20);
            const uint32x4_t vHigh = vshrq_n_u32(vState, 12);
            vState = vmlaq_u32(vsubq_u32(vSlot, vCdf), vFreq, vHigh);
            vst1q_u32(states + g, vState);

            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t l = g + k;
                if (states[l] < gpu::kRansStateLowerBound) {
                    if (cursors[l] >= ends[l]) {
                        return Status::error(ErrorCode::CorruptedStream, "Rans32 NEON lane word underflow");
                    }
                    const uint32_t w = readLe16Neon(wordsBase + static_cast<size_t>(cursors[l]) * 2u);
                    ++cursors[l];
                    states[l] = (states[l] << 16u) | w;
                }
            }
        }
    }

    if (rem > 0u) {
        uint8_t* const dst = out + fullRounds * 32u;
        for (size_t l = 0u; l < rem; ++l) {
            uint32_t s = states[l];
            const uint32_t slot = s & (gpu::kRansProbScale - 1u);
            const uint32_t info = slotInfo[slot];
            dst[l] = static_cast<uint8_t>(info & 0xFFu);
            const uint32_t freq = (info >> 8u) & 0xFFFu;
            const uint32_t cdf = info >> 20u;
            s = freq * (s >> gpu::kRansProbBits) + (slot - cdf);
            if (s < gpu::kRansStateLowerBound) {
                if (cursors[l] >= ends[l]) {
                    return Status::error(ErrorCode::CorruptedStream, "Rans32 NEON tail word underflow");
                }
                const uint32_t w = readLe16Neon(wordsBase + static_cast<size_t>(cursors[l]) * 2u);
                ++cursors[l];
                s = (s << 16u) | w;
            }
            states[l] = s;
        }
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
