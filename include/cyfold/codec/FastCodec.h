#pragma once

#include "cyfold/core/SimdConfig.h"

#include <cstdint>
#include <span>
#include <vector>

#include "cyfold/core/Status.h"

namespace cyfold {

// Encodes a single independent block (<= 64 KB) using the Split-Stream LZ Fast profile.
[[nodiscard]] Status encodeFastBlock(
    std::span<const uint8_t> input,
    uint8_t level,
    std::vector<uint8_t>& outPayload);

// Decodes a Split-Stream LZ Fast block payload into output (runtime SIMD dispatched).
[[nodiscard]] Status decodeFastBlock(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output);

// Explicit backend entrypoints for SIMD parity verification.
[[nodiscard]] Status decodeFastBlockScalar(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output);

#if defined(CYFOLD_HAS_AVX2_TU)
[[nodiscard]] Status decodeFastBlockAvx2(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output);
#endif

#if defined(CYFOLD_HAS_AVX512_TU)
[[nodiscard]] Status decodeFastBlockAvx512(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output);
#endif

#if defined(CYFOLD_HAS_NEON_TU)
[[nodiscard]] Status decodeFastBlockNeon(
    std::span<const uint8_t> payload,
    std::span<uint8_t> output);
#endif

} // namespace cyfold
