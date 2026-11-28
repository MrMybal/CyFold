#pragma once

// Compile-time description of the SIMD backends built into CyFold::Core.
//
// Detected from the target architecture of each translation unit (not from CMake definitions),
// so multi-architecture builds (e.g. macOS universal binaries, CMAKE_OSX_ARCHITECTURES
// "x86_64;arm64") stay consistent: every SIMD source is always compiled and guards itself.

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#define CYFOLD_HAS_SSE2_TU 1
#define CYFOLD_HAS_AVX2_TU 1
#define CYFOLD_HAS_AVX512_TU 1
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define CYFOLD_HAS_NEON_TU 1
#endif
