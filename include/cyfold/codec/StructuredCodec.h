#pragma once

#include "cyfold/core/SimdConfig.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "cyfold/core/Status.h"
#include "cyfold/core/Types.h"

namespace cyfold {

[[nodiscard]] constexpr bool isValidStructuredStride(uint32_t stride) noexcept {
    return stride == 2u || stride == 4u || stride == 8u || stride == 16u;
}

// Runtime SIMD-dispatched ByteShuffle / ByteUnshuffle (stride in {2, 4, 8, 16}).
void byteShuffle(std::span<const uint8_t> src, std::span<uint8_t> dst, uint32_t stride) noexcept;
void byteUnshuffle(std::span<const uint8_t> src, std::span<uint8_t> dst, uint32_t stride) noexcept;

// Explicit SIMD backend entrypoints for parity verification.
void byteShuffleScalar(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept;
void byteUnshuffleScalar(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept;

#if defined(CYFOLD_HAS_AVX2_TU)
void byteShuffleAvx2(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept;
void byteUnshuffleAvx2(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept;
#endif

#if defined(CYFOLD_HAS_AVX512_TU)
void byteShuffleAvx512(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept;
void byteUnshuffleAvx512(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept;
#endif

#if defined(CYFOLD_HAS_NEON_TU)
void byteShuffleNeon(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept;
void byteUnshuffleNeon(const uint8_t* src, uint8_t* dst, size_t size, uint32_t stride) noexcept;
#endif

// Reversible Delta + ZigZag transform (stride in {2, 4, 8, 16}).
void deltaZigZagEncode(std::span<const uint8_t> src, std::span<uint8_t> dst, uint32_t stride) noexcept;
void deltaZigZagDecode(std::span<const uint8_t> src, std::span<uint8_t> dst, uint32_t stride) noexcept;

// Reversible BitPack + RLE transform on 32-element groups (stride in {2, 4}).
void bitPackRleEncode(std::span<const uint8_t> src, uint32_t stride, std::vector<uint8_t>& out);
[[nodiscard]] Status bitPackRleDecode(
    std::span<const uint8_t> src,
    uint32_t stride,
    std::span<uint8_t> dst);

// Encodes/decodes a complete Structured block (pre-filters + inner Fast/Balanced codec).
// Picks the element stride (2, 4 or 8) whose best automatic filter candidate has the smallest
// estimated compressed size, without running the inner codec (O(n), deterministic). Used by
// Profile::Auto at levels 2..5, which then encodes a single Structured candidate.
[[nodiscard]] uint8_t estimateBestStructuredStride(std::span<const uint8_t> input);

[[nodiscard]] Status encodeStructuredBlock(
    std::span<const uint8_t> input,
    const CompressOptions& options,
    std::vector<uint8_t>& outPayload,
    uint8_t& outFilterMask,
    uint8_t& outStride);

// The inner Fast / Balanced payload follows `layout` (the frame's layout); options.frameLayout on encode.
[[nodiscard]] Status decodeStructuredBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output,
    FrameLayout layout = FrameLayout::Classic);

} // namespace cyfold
