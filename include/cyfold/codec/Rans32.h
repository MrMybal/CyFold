#pragma once

#include "cyfold/core/SimdConfig.h"

#include <cstdint>
#include <span>
#include <vector>

#include "cyfold/core/Status.h"

namespace cyfold {

// Encodes an arbitrary byte stream (<= 64 KB) using 32-way interleaved rANS (12-bit probabilities).
// Falls back to SingleSymbol or Raw automatically when smaller; 100% deterministic.
[[nodiscard]] Status encodeRans32(
    std::span<const uint8_t> symbols,
    std::vector<uint8_t>& outStream);

// Decodes a 32-way interleaved rANS stream into output (exact expected symbol count).
// Runtime SIMD dispatched (AVX-512 16-way, AVX2 8-way, NEON 4-way, Scalar).
[[nodiscard]] Status decodeRans32(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output);

// Explicit backend entrypoints for SIMD parity testing.
[[nodiscard]] Status decodeRans32Scalar(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output);

#if defined(CYFOLD_HAS_AVX2_TU)
[[nodiscard]] Status decodeRans32Avx2(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output);
#endif

#if defined(CYFOLD_HAS_AVX512_TU)
[[nodiscard]] Status decodeRans32Avx512(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output);
#endif

#if defined(CYFOLD_HAS_NEON_TU)
[[nodiscard]] Status decodeRans32Neon(
    std::span<const uint8_t> encoded,
    std::span<uint8_t> output);
#endif

// Internal parsed representation shared across SIMD TUs for zero-duplication validation.
struct Rans32ParsedHeader {
    uint32_t symbolCount = 0u;
    uint32_t streamBytes = 0u;
    uint32_t activeSymbolCount = 0u;
    uint32_t flags = 0u;
    uint8_t singleSymbol = 0u;
    uint32_t initialStates[32]{};
    uint32_t laneWordOffsets[32]{};
    uint32_t laneWordCounts[32]{};
    const uint8_t* wordsBase = nullptr;
    // packed: sym[0..7] | freq[8..19] | cdf[20..31]. Intentionally not value-initialised (16 KiB):
    // parseRans32HeaderAndTable writes all 4096 slots of every valid table.
    uint32_t slotInfo[4096];
};

[[nodiscard]] Status parseRans32HeaderAndTable(
    std::span<const uint8_t> encoded,
    size_t expectedSymbolCount,
    Rans32ParsedHeader& outParsed);

} // namespace cyfold
