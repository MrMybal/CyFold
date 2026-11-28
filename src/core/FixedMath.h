#pragma once

// Internal deterministic integer math helpers (not installed).
//
// Encoder heuristics (cost models, filter ranking) must produce bit-identical decisions on every
// compiler / libm / CPU, otherwise the same input would compress to different .cyfold bytes on
// different platforms. std::log2 is not required to be correctly rounded, and floating-point
// contraction (FMA) differs between targets, so these helpers use integer arithmetic only.

#include <bit>
#include <cstdint>

namespace cyfold::detail {

// Returns round-down(log2(x) * 256) for x >= 1 (Q8 fixed point), 0 for x == 0.
// Exact bit-by-bit algorithm (repeated squaring of the normalised mantissa); fully deterministic.
[[nodiscard]] inline uint32_t log2Q8(uint64_t x) noexcept {
    if (x == 0u) {
        return 0u;
    }
    const uint32_t msb = 63u - static_cast<uint32_t>(std::countl_zero(x));
    // Normalise mantissa to Q31 in [1, 2): m = x / 2^msb.
    uint64_t m = (msb >= 31u) ? (x >> (msb - 31u)) : (x << (31u - msb));
    uint32_t frac = 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        m = (m * m) >> 31u; // m^2 in Q31, range [1, 4)
        frac <<= 1u;
        if (m >= (uint64_t{1} << 32u)) {
            m >>= 1u;
            frac |= 1u;
        }
    }
    return (msb << 8u) | frac;
}

} // namespace cyfold::detail
