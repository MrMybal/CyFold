# Per-TU SIMD source list for CyFold.
# Never applies -march=native globally and never enables -ffast-math / /fp:fast.
#
# Every SIMD translation unit is compiled with the project's baseline flags and guards itself on the
# target architecture (include/cyfold/core/SimdConfig.h). AVX2 / AVX-512 code is enabled per function
# with __attribute__((target(...))) on GCC/Clang (MSVC accepts the intrinsics without /arch). No TU is
# compiled with -mavx512f / /arch:AVX512: inline functions from shared headers emitted in such a TU
# could be picked by the linker for the whole program and crash CPUs without AVX-512.

function(cyfold_configure_simd_sources TARGET_NAME)
    target_sources(${TARGET_NAME} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Scalar.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Avx2.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Avx512.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Neon.cpp"
    )
endfunction()
