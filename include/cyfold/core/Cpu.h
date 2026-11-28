#pragma once

#include "cyfold/core/SimdConfig.h"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace cyfold {

struct CpuFeatures {
    bool sse2 = false;
    bool avx2 = false;
    bool avx512 = false;
    bool neon = false;
    bool sve = false;
    // True when 512-bit gathers are slower than two 256-bit gathers (AMD Zen 4 executes them
    // double-pumped). The AVX-512 backend then routes gather-bound kernels (rANS) to AVX2 code.
    bool slowGather512 = false;
};

enum class SimdBackend : uint8_t {
    Automatic = 0,
    Scalar = 1,
    Sse2 = 2,
    Avx2 = 3,
    Avx512 = 4,
    Neon = 5,
    Sve = 6
};

[[nodiscard]] constexpr std::string_view simdBackendName(SimdBackend backend) noexcept {
    switch (backend) {
        case SimdBackend::Automatic: return "Automatic";
        case SimdBackend::Scalar: return "Scalar";
        case SimdBackend::Sse2: return "SSE2";
        case SimdBackend::Avx2: return "AVX2";
        case SimdBackend::Avx512: return "AVX-512";
        case SimdBackend::Neon: return "NEON";
        case SimdBackend::Sve: return "SVE";
    }
    return "Unknown";
}

[[nodiscard]] CpuFeatures detectCpuFeatures() noexcept;
[[nodiscard]] bool isSimdBackendSupported(SimdBackend backend) noexcept;

// Runtime SIMD backend selector (Automatic picks the highest supported backend).
// Explicit overrides are used by tests and scripts/verify_simd.py for parity verification.
void setSimdBackendOverride(SimdBackend backend) noexcept;
[[nodiscard]] SimdBackend simdBackendOverride() noexcept;
[[nodiscard]] SimdBackend activeSimdBackend() noexcept;

// Dispatched SIMD kernels (guaranteed bit-exact across all backends).
void bulkCopyBytes(void* dst, const void* src, size_t bytes) noexcept;
void matchCopyBytes(uint8_t* dst, size_t offset, size_t length) noexcept;

// Explicit backend entrypoints for parity testing.
void bulkCopyBytesScalar(void* dst, const void* src, size_t bytes) noexcept;
void matchCopyBytesScalar(uint8_t* dst, size_t offset, size_t length) noexcept;

#if defined(CYFOLD_HAS_AVX2_TU)
void bulkCopyBytesAvx2(void* dst, const void* src, size_t bytes) noexcept;
void matchCopyBytesAvx2(uint8_t* dst, size_t offset, size_t length) noexcept;
#endif

#if defined(CYFOLD_HAS_AVX512_TU)
void bulkCopyBytesAvx512(void* dst, const void* src, size_t bytes) noexcept;
void matchCopyBytesAvx512(uint8_t* dst, size_t offset, size_t length) noexcept;
#endif

#if defined(CYFOLD_HAS_NEON_TU)
void bulkCopyBytesNeon(void* dst, const void* src, size_t bytes) noexcept;
void matchCopyBytesNeon(uint8_t* dst, size_t offset, size_t length) noexcept;
#endif

} // namespace cyfold
