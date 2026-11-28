#pragma once

// Internal per-function ISA targeting for the x86 SIMD translation units (not installed).
//
// The SIMD TUs are compiled with the *baseline* flags of the project. Only the functions that use
// AVX2 / AVX-512 intrinsics are marked with these attributes. Compiling a whole TU with /arch:AVX512
// or -mavx512f is unsafe: inline functions from shared headers (Status, std::string, std::span,
// memcpy expansions...) are emitted there with EVEX/VEX encodings and the linker may keep that copy
// for the entire program, crashing CPUs without AVX-512 inside "scalar" code paths.
//
// MSVC accepts every intrinsic without /arch, so the macros are empty there.

#if defined(_MSC_VER) && !defined(__clang__)
#define CYFOLD_TARGET_AVX2
#define CYFOLD_TARGET_AVX512
#else
#define CYFOLD_TARGET_AVX2 __attribute__((target("avx2")))
#define CYFOLD_TARGET_AVX512 __attribute__((target("avx2,avx512f,avx512bw,avx512vl,avx512dq")))
#endif
