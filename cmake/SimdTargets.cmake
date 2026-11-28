# Per-TU SIMD compilation helper for CyFold.
# Never applies -march=native globally and never enables -ffast-math / /fp:fast.

function(cyfold_configure_simd_sources TARGET_NAME)
    set(CYFOLD_SIMD_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Scalar.cpp"
    )

    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
        list(APPEND CYFOLD_SIMD_SOURCES
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Avx2.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Avx512.cpp"
        )
        if(MSVC)
            set_source_files_properties(
                "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Avx2.cpp"
                PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
            )
            set_source_files_properties(
                "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Avx512.cpp"
                PROPERTIES COMPILE_OPTIONS "/arch:AVX512"
            )
        else()
            set_source_files_properties(
                "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Avx2.cpp"
                PROPERTIES COMPILE_OPTIONS "-mavx2"
            )
            set_source_files_properties(
                "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Avx512.cpp"
                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq"
            )
        endif()
        target_compile_definitions(${TARGET_NAME} PUBLIC
            CYFOLD_HAS_SSE2_TU=1
            CYFOLD_HAS_AVX2_TU=1
            CYFOLD_HAS_AVX512_TU=1
        )
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|ARM64|arm64)$")
        list(APPEND CYFOLD_SIMD_SOURCES
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/Neon.cpp"
        )
        target_compile_definitions(${TARGET_NAME} PUBLIC
            CYFOLD_HAS_NEON_TU=1
        )
    endif()

    target_sources(${TARGET_NAME} PRIVATE ${CYFOLD_SIMD_SOURCES})
endfunction()
