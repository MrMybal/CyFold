#pragma once

// Internal LZ copy primitives shared by the Fast and Balanced decoders (not installed).
//
// Hot-loop design (same idea as LZ4 / zstd "wild copies"):
//  * Literal runs and matches are copied in fixed 16-byte chunks whenever the destination has at
//    least 16 bytes of slack past the logical end of the copy. The bytes written past the end are
//    always inside the caller's output span and are overwritten by the following sequences (the
//    decoders fill the block strictly front-to-back and verify outPos == outCap at the end).
//  * Overlapping matches (offset < 16) are expanded from a periodic 16-byte pattern instead of a
//    byte-by-byte loop.
//  * Near the end of the output span everything falls back to exact-length copies, so no byte
//    outside [out, out + outCap) is ever touched.
//
// All functions have internal linkage so the SIMD translation units can include this header
// without creating ODR-merged inline copies compiled for different instruction sets.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cyfold::detail::lz {
namespace {

inline constexpr size_t kWildSlack = 16u;

inline void copy16(uint8_t* dst, const uint8_t* src) noexcept {
    std::memcpy(dst, src, 16u);
}

// Copies `len` bytes of non-overlapping data. `dstSlack` = bytes writable at and after dst
// (>= len); `srcAvail` = bytes readable at and after src (>= len).
inline void copyLiterals(uint8_t* dst, const uint8_t* src, size_t len, size_t dstSlack, size_t srcAvail) noexcept {
    if (len <= 16u && dstSlack >= 16u && srcAvail >= 16u) {
        copy16(dst, src);
        return;
    }
    const size_t rounded = (len + 15u) & ~size_t{15u};
    if (dstSlack >= rounded && srcAvail >= rounded) {
        for (size_t i = 0u; i < rounded; i += 16u) {
            copy16(dst + i, src + i);
        }
        return;
    }
    std::memcpy(dst, src, len);
}

// Copies an LZ match of `len` bytes at distance `offset` (1 <= offset, src = dst - offset already
// decoded). `dstSlack` = bytes writable at and after dst (>= len).
inline void copyMatch(uint8_t* dst, size_t offset, size_t len, size_t dstSlack) noexcept {
    const uint8_t* src = dst - offset;
    // Every fast path below writes at most len + 15 bytes.
    if (dstSlack >= len + kWildSlack) {
        const size_t rounded = (len + 15u) & ~size_t{15u};
        if (offset >= 16u) {
            // Each 16-byte chunk reads bytes at least 16 positions behind its own write, i.e. data
            // that is already final.
            for (size_t i = 0u; i < rounded; i += 16u) {
                copy16(dst + i, src + i);
            }
            return;
        }
        if (offset == 1u) {
            std::memset(dst, src[0], rounded);
            return;
        }
        // offset in [2, 15]: build one period-aligned 16-byte pattern, then stamp it with a step that
        // is a multiple of the period.
        // Largest multiple of the period that fits in 16 bytes (no division in the hot loop).
        static constexpr uint8_t kStep[16] = {0, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15};
        uint8_t pattern[16];
        std::memcpy(pattern, src, offset); // one period of already-decoded bytes
        for (size_t i = offset; i < 16u; ++i) {
            pattern[i] = pattern[i - offset];
        }
        const size_t step = kStep[offset];
        for (size_t i = 0u; i < len; i += step) {
            std::memcpy(dst + i, pattern, 16u);
        }
        return;
    }
    // Exact tail path (end of block): byte copy keeps overlapping semantics.
    if (offset >= len) {
        std::memcpy(dst, src, len);
        return;
    }
    for (size_t i = 0u; i < len; ++i) {
        dst[i] = src[i];
    }
}

} // namespace
} // namespace cyfold::detail::lz
