cmake_minimum_required(VERSION 3.24)

project(CyFold
    VERSION 0.3.1
    DESCRIPTION "Standalone C++20 + Slang GPU-native high-performance compression library"
    LANGUAGES C CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/SimdTargets.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/SlangShaders.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/CyFoldTracing.cmake")

option(CYFOLD_BUILD_TESTS "Build CyFold unit and regression tests" OFF)
option(CYFOLD_BUILD_GPU_TESTS "Build CyFold Vulkan 1.3 headless GPU parity tests" OFF)
option(CYFOLD_BUILD_MEASUREMENTS "Build CyFold CPU/GPU throughput benchmark suite" OFF)
option(CYFOLD_BUILD_EXAMPLES "Build CyFold example programs" OFF)
option(CYFOLD_BUILD_CLI "Build cyfold_cli command-line tool" OFF)
option(CYFOLD_BUILD_CYKIVE_BRIDGE "Build optional CyFold::CyKiveCodec bridge if CyKive is found" ON)
option(CYFOLD_SANITIZE_ADDRESS "Enable AddressSanitizer (and UBSan where supported)" OFF)

function(cyfold_apply_compiler_flags TARGET_NAME)
    cyfold_instrument_target(${TARGET_NAME})
    target_compile_features(${TARGET_NAME} PUBLIC cxx_std_20)
    set_target_properties(${TARGET_NAME} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )

    if(MSVC)
        target_compile_options(${TARGET_NAME} PRIVATE
            /W4
            /permissive-
            /Zc:__cplusplus
            /utf-8
            /fp:precise
            /wd4100
        )
        if(CYFOLD_SANITIZE_ADDRESS)
            target_compile_options(${TARGET_NAME} PUBLIC /fsanitize=address)
        endif()
    else()
        target_compile_options(${TARGET_NAME} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
            -Wconversion
            -Wsign-conversion
            -fno-fast-math
            # GCC/Clang contract a*b+c into FMA by default on targets that have it (ARM64, x86 with
            # -mfma), which would make float-based encoder heuristics (texture RDO) platform-dependent.
            -ffp-contract=off
        )
        if(CYFOLD_COUNTER_WARNING_OFF)
            target_compile_options(${TARGET_NAME} PRIVATE ${CYFOLD_COUNTER_WARNING_OFF})
        endif()
        if(CYFOLD_SANITIZE_ADDRESS)
            target_compile_options(${TARGET_NAME} PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${TARGET_NAME} PUBLIC -fsanitize=address,undefined)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# CyFold::Core (zero external dependencies, pure C++20)
# ---------------------------------------------------------------------------
add_library(cyfold_core STATIC
    src/core/Cpu.cpp
    src/core/JobSystem.cpp
    src/core/Scratch.cpp
    src/codec/FrameCodec.cpp
    src/codec/FastCodec.cpp
    src/codec/ParallelFastCodec.cpp
    src/codec/Rans32.cpp
    src/codec/BalancedCodec.cpp
    src/codec/StructuredCodec.cpp
    src/codec/TextureCodec.cpp
    src/gpu/GpuDispatchDesc.cpp
)
add_library(CyFold::Core ALIAS cyfold_core)
set_target_properties(cyfold_core PROPERTIES EXPORT_NAME Core)
cyfold_configure_simd_sources(cyfold_core)
cyfold_apply_compiler_flags(cyfold_core)
target_include_directories(cyfold_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

# ---------------------------------------------------------------------------
# CyFold::GpuShaders (Slang shaders + shared C++20 <-> Slang descriptors)
# ---------------------------------------------------------------------------
add_library(cyfold_gpu_shaders INTERFACE)
add_library(CyFold::GpuShaders ALIAS cyfold_gpu_shaders)
set_target_properties(cyfold_gpu_shaders PROPERTIES EXPORT_NAME GpuShaders)
target_link_libraries(cyfold_gpu_shaders INTERFACE cyfold_core)

# ---------------------------------------------------------------------------
# CyFold::CyFold (umbrella target)
# ---------------------------------------------------------------------------
add_library(cyfold INTERFACE)
add_library(CyFold::CyFold ALIAS cyfold)
set_target_properties(cyfold PROPERTIES EXPORT_NAME CyFold)
target_link_libraries(cyfold INTERFACE cyfold_core cyfold_gpu_shaders)

set(CYFOLD_EXPORT_TARGETS cyfold_core cyfold_gpu_shaders cyfold cyfold_trace)
set(CYFOLD_HAS_CYKIVE_BRIDGE FALSE)

# ---------------------------------------------------------------------------
# CyFold::CyKiveCodec (opt-in bridge implementing cykive::ICompressionCodec)
# ---------------------------------------------------------------------------
if(CYFOLD_BUILD_CYKIVE_BRIDGE)
    # Official prefixes of the sibling checkouts. The CyKive package is installed with its
    # CySkalyr adapter, so it also needs the CySkalyr and CySokl prefixes it was built against.
    # They come after the caller's CMAKE_PREFIX_PATH, which keeps precedence.
    set(_cyfold_sibling_prefix "")
    if(WIN32)
        set(_cyfold_sibling_prefix install)
    elseif(ANDROID AND ANDROID_ABI)
        set(_cyfold_sibling_prefix install-android-${ANDROID_ABI})
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(_cyfold_sibling_prefix install-linux)
    endif()
    set(_cyfold_saved_prefix_path "${CMAKE_PREFIX_PATH}")
    if(_cyfold_sibling_prefix)
        foreach(_cyfold_sibling IN ITEMS CyKive CySkalyr CySokl)
            set(_cyfold_dir "${CMAKE_CURRENT_SOURCE_DIR}/../${_cyfold_sibling}/build/${_cyfold_sibling_prefix}")
            if(EXISTS "${_cyfold_dir}/lib/cmake/${_cyfold_sibling}")
                list(APPEND CMAKE_PREFIX_PATH "${_cyfold_dir}")
            endif()
        endforeach()
    endif()
    find_package(CyKive CONFIG QUIET)
    set(CMAKE_PREFIX_PATH "${_cyfold_saved_prefix_path}")
    if(TARGET CyKive::Core)
        add_library(cyfold_cykive_codec STATIC
            src/bridge/CyKiveCodec.cpp
        )
        add_library(CyFold::CyKiveCodec ALIAS cyfold_cykive_codec)
        set_target_properties(cyfold_cykive_codec PROPERTIES EXPORT_NAME CyKiveCodec)
        cyfold_apply_compiler_flags(cyfold_cykive_codec)
        target_link_libraries(cyfold_cykive_codec PUBLIC CyFold::Core CyKive::Core)
        list(APPEND CYFOLD_EXPORT_TARGETS cyfold_cykive_codec)
        set(CYFOLD_HAS_CYKIVE_BRIDGE TRUE)
        message(STATUS "CyFold: Enabled CyFold::CyKiveCodec bridge (found CyKive::Core)")
    else()
        message(STATUS "CyFold: CyKive not found; CyFold::CyKiveCodec bridge skipped (pass CMAKE_PREFIX_PATH to enable)")
    endif()
endif()

# ---------------------------------------------------------------------------
# Offline Slang -> SPIR-V Shader Compilation (used by GPU tests, benchmarks, CLI)
# ---------------------------------------------------------------------------
set(_cyfold_shader_out_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
set(CYFOLD_PREBUILT_SHADER_DIR "" CACHE PATH
    "Directory holding prebuilt Decode*.cs.spv, used when slangc is unavailable (e.g. SPIR-V built on another host)")
set(_cyfold_shader_includes
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/cyfold/shared"
)
set(_cyfold_shader_deps
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/CyFoldShared.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/cyfold/shared/GpuCommon.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/cyfold/shared/GpuFrameDesc.h"
)

if(CYFOLD_HAS_SLANGC AND (CYFOLD_BUILD_GPU_TESTS OR CYFOLD_BUILD_MEASUREMENTS OR CYFOLD_BUILD_CLI))
    set(_spv_fast "${_cyfold_shader_out_dir}/DecodeFast.cs.spv")
    set(_spv_rans "${_cyfold_shader_out_dir}/DecodeRans32.cs.spv")
    set(_spv_struct "${_cyfold_shader_out_dir}/DecodeStructured.cs.spv")
    set(_spv_tex "${_cyfold_shader_out_dir}/DecodeTexture.cs.spv")
    set(_spv_parallel_fast "${_cyfold_shader_out_dir}/DecodeParallelFast.cs.spv")
    set(_spv_parallel_balanced "${_cyfold_shader_out_dir}/DecodeParallelBalanced.cs.spv")
    set(_spv_parallel_struct "${_cyfold_shader_out_dir}/DecodeParallelStructured.cs.spv")
    set(_spv_parallel_tex "${_cyfold_shader_out_dir}/DecodeParallelTexture.cs.spv")
    set(_cyfold_parallel_deps ${_cyfold_shader_deps}
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/ParallelLzEngine.slang")

    cyfold_compile_slang_shader(
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeFast.slang"
        ENTRY csDecodeFast STAGE compute OUTPUT "${_spv_fast}"
        INCLUDE_DIRS ${_cyfold_shader_includes} DEPENDS ${_cyfold_shader_deps}
    )
    cyfold_compile_slang_shader(
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeRans32.slang"
        ENTRY csDecodeRans32 STAGE compute OUTPUT "${_spv_rans}"
        INCLUDE_DIRS ${_cyfold_shader_includes} DEPENDS ${_cyfold_shader_deps}
    )
    cyfold_compile_slang_shader(
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeStructured.slang"
        ENTRY csDecodeStructured STAGE compute OUTPUT "${_spv_struct}"
        INCLUDE_DIRS ${_cyfold_shader_includes} DEPENDS ${_cyfold_shader_deps}
    )
    cyfold_compile_slang_shader(
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeTexture.slang"
        ENTRY csDecodeTexture STAGE compute OUTPUT "${_spv_tex}"
        INCLUDE_DIRS ${_cyfold_shader_includes} DEPENDS ${_cyfold_shader_deps}
    )
    cyfold_compile_slang_shader(
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeParallelFast.slang"
        ENTRY csDecodeParallelFast STAGE compute OUTPUT "${_spv_parallel_fast}"
        INCLUDE_DIRS ${_cyfold_shader_includes} DEPENDS ${_cyfold_parallel_deps}
    )
    cyfold_compile_slang_shader(
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeParallelBalanced.slang"
        ENTRY csDecodeParallelBalanced STAGE compute OUTPUT "${_spv_parallel_balanced}"
        INCLUDE_DIRS ${_cyfold_shader_includes} DEPENDS ${_cyfold_parallel_deps}
    )
    cyfold_compile_slang_shader(
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeParallelStructured.slang"
        ENTRY csDecodeParallelStructured STAGE compute OUTPUT "${_spv_parallel_struct}"
        INCLUDE_DIRS ${_cyfold_shader_includes}
        DEPENDS ${_cyfold_parallel_deps} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeStructured.slang"
    )
    cyfold_compile_slang_shader(
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeParallelTexture.slang"
        ENTRY csDecodeParallelTexture STAGE compute OUTPUT "${_spv_parallel_tex}"
        INCLUDE_DIRS ${_cyfold_shader_includes}
        DEPENDS ${_cyfold_parallel_deps} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeTexture.slang"
    )

    # 256-thread variants of the parallel-layout shaders (picked at run time when the device allows).
    set(_spv_parallel_256)
    foreach(_name ParallelFast ParallelBalanced ParallelStructured ParallelTexture)
        set(_out "${_cyfold_shader_out_dir}/Decode${_name}256.cs.spv")
        cyfold_compile_slang_shader(
            SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/Decode${_name}.slang"
            ENTRY csDecode${_name} STAGE compute OUTPUT "${_out}"
            INCLUDE_DIRS ${_cyfold_shader_includes} DEFINES CYFOLD_PARALLEL_THREADS=256
            DEPENDS ${_cyfold_parallel_deps} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeStructured.slang"
                    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cyfold/DecodeTexture.slang"
        )
        list(APPEND _spv_parallel_256 "${_out}")
    endforeach()

    add_custom_target(cyfold_compiled_shaders ALL
        DEPENDS "${_spv_fast}" "${_spv_rans}" "${_spv_struct}" "${_spv_tex}" "${_spv_parallel_fast}"
                "${_spv_parallel_balanced}" "${_spv_parallel_struct}" "${_spv_parallel_tex}" ${_spv_parallel_256}
    )
elseif(CYFOLD_PREBUILT_SHADER_DIR AND (CYFOLD_BUILD_GPU_TESTS OR CYFOLD_BUILD_MEASUREMENTS OR CYFOLD_BUILD_CLI))
    # SPIR-V is target independent: reuse shaders compiled by slangc elsewhere.
    set(_cyfold_shader_out_dir "${CYFOLD_PREBUILT_SHADER_DIR}")
    message(STATUS "CyFold: using prebuilt shaders from ${CYFOLD_PREBUILT_SHADER_DIR}")
    add_custom_target(cyfold_compiled_shaders)
endif()

# ---------------------------------------------------------------------------
# CyFold::VulkanRunner (opt-in headless Vulkan 1.3 runner; vendored volk only)
# ---------------------------------------------------------------------------
if(CYFOLD_BUILD_GPU_TESTS OR CYFOLD_BUILD_MEASUREMENTS OR CYFOLD_BUILD_CLI)
    if(MSVC)
        set_source_files_properties(third_party/volk/volk.c PROPERTIES COMPILE_OPTIONS "/W0")
    else()
        set_source_files_properties(third_party/volk/volk.c PROPERTIES COMPILE_OPTIONS "-w")
    endif()

    add_library(cyfold_vulkan_runner STATIC
        third_party/volk/volk.c
        src/gpu/VulkanRunner.cpp
    )
    add_library(CyFold::VulkanRunner ALIAS cyfold_vulkan_runner)
    cyfold_apply_compiler_flags(cyfold_vulkan_runner)
    if(NOT MSVC)
        # `VkXxxInfo info{VK_STRUCTURE_TYPE_...}` is the idiomatic Vulkan initialisation (the remaining
        # members are value-initialised); -Wextra would flag every one of them.
        target_compile_options(cyfold_vulkan_runner PRIVATE -Wno-missing-field-initializers)
    endif()
    target_link_libraries(cyfold_vulkan_runner PUBLIC CyFold::GpuShaders)
    target_include_directories(cyfold_vulkan_runner
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/volk
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include
    )
    target_compile_definitions(cyfold_vulkan_runner
        PRIVATE
            VK_NO_PROTOTYPES
            $<$<PLATFORM_ID:Windows>:VK_USE_PLATFORM_WIN32_KHR>
            $<$<PLATFORM_ID:Android>:VK_USE_PLATFORM_ANDROID_KHR>
    )
    if(UNIX AND NOT APPLE AND NOT ANDROID)
        target_link_libraries(cyfold_vulkan_runner PRIVATE dl)
    endif()
    if(TARGET cyfold_compiled_shaders)
        add_dependencies(cyfold_vulkan_runner cyfold_compiled_shaders)
    endif()
endif()

# ---------------------------------------------------------------------------
# Tests (opt-in)
# ---------------------------------------------------------------------------
if(CYFOLD_BUILD_TESTS OR CYFOLD_BUILD_GPU_TESTS)
    enable_testing()

    function(cyfold_add_test TEST_NAME SOURCE_FILE)
        add_executable(${TEST_NAME} ${SOURCE_FILE})
        cyfold_apply_compiler_flags(${TEST_NAME})
        target_link_libraries(${TEST_NAME} PRIVATE CyFold::CyFold ${ARGN})
        add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
    endfunction()

    if(CYFOLD_BUILD_TESTS)
        # This executable deliberately links neither CyFold nor CyInsightLib.
        # OFF macros must compile out even nonexistent symbols and side effects.
        add_executable(cyfold_trace_disabled tests/TraceDisabled.cpp)
        target_compile_features(cyfold_trace_disabled PRIVATE cxx_std_20)
        target_include_directories(cyfold_trace_disabled PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_compile_definitions(cyfold_trace_disabled PRIVATE CYFOLD_TRACE_ENABLED=0)
        add_test(NAME cyfold_trace_disabled COMMAND cyfold_trace_disabled)
        if(CYFOLD_TRACE)
            cyfold_add_test(cyfold_trace_regression tests/TraceRegression.cpp CyInsightLib::Trace)
            if(CYFOLD_BUILD_GPU_TESTS AND TARGET cyfold_compiled_shaders)
                target_link_libraries(cyfold_trace_regression PRIVATE CyFold::VulkanRunner)
                target_compile_definitions(cyfold_trace_regression PRIVATE
                    CYFOLD_TRACE_TEST_GPU=1 CYFOLD_SHADER_BINARY_DIR="${_cyfold_shader_out_dir}")
                add_dependencies(cyfold_trace_regression cyfold_compiled_shaders)
            endif()
        endif()
        cyfold_add_test(cyfold_contracts tests/Contracts.cpp)
        cyfold_add_test(cyfold_fast_regression tests/FastRegression.cpp)
        cyfold_add_test(cyfold_balanced_rans_regression tests/BalancedRansRegression.cpp)
        cyfold_add_test(cyfold_domain_regression tests/DomainRegression.cpp)
        cyfold_add_test(cyfold_security_fuzz_regression tests/SecurityFuzzRegression.cpp)
        cyfold_add_test(cyfold_runtime_regression tests/RuntimeRegression.cpp)
        cyfold_add_test(cyfold_parallel_layout_regression tests/ParallelLayoutRegression.cpp)
        if(TARGET CyFold::CyKiveCodec)
            cyfold_add_test(cyfold_cykive_bridge_regression tests/CyKiveBridgeRegression.cpp CyFold::CyKiveCodec)
        endif()
    endif()

    if(CYFOLD_BUILD_GPU_TESTS)
        cyfold_add_test(cyfold_gpu_parity_regression tests/GpuParityRegression.cpp CyFold::VulkanRunner)
        target_compile_definitions(cyfold_gpu_parity_regression PRIVATE
            CYFOLD_SHADER_BINARY_DIR="${_cyfold_shader_out_dir}"
        )
        if(TARGET cyfold_compiled_shaders)
            add_dependencies(cyfold_gpu_parity_regression cyfold_compiled_shaders)
        endif()
        cyfold_add_test(cyfold_gpu_parallel_layout_regression tests/GpuParallelLayoutRegression.cpp CyFold::VulkanRunner)
        target_compile_definitions(cyfold_gpu_parallel_layout_regression PRIVATE
            CYFOLD_SHADER_BINARY_DIR="${_cyfold_shader_out_dir}"
        )
        if(TARGET cyfold_compiled_shaders)
            add_dependencies(cyfold_gpu_parallel_layout_regression cyfold_compiled_shaders)
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# Measurements Benchmark Suite (opt-in)
# ---------------------------------------------------------------------------
if(CYFOLD_BUILD_MEASUREMENTS)
    add_executable(cyfold_parallel_layout_bench tests/ParallelLayoutBench.cpp)
    cyfold_apply_compiler_flags(cyfold_parallel_layout_bench)
    target_link_libraries(cyfold_parallel_layout_bench PRIVATE CyFold::CyFold)
    if(TARGET CyFold::VulkanRunner AND TARGET cyfold_compiled_shaders)
        target_link_libraries(cyfold_parallel_layout_bench PRIVATE CyFold::VulkanRunner)
        target_compile_definitions(cyfold_parallel_layout_bench PRIVATE
            CYFOLD_HAS_VULKAN_RUNNER=1
            CYFOLD_SHADER_BINARY_DIR="${_cyfold_shader_out_dir}"
        )
        add_dependencies(cyfold_parallel_layout_bench cyfold_compiled_shaders)
    endif()

    add_executable(cyfold_measurements tests/Measurements.cpp)
    cyfold_apply_compiler_flags(cyfold_measurements)
    target_link_libraries(cyfold_measurements PRIVATE CyFold::CyFold)
    if(TARGET CyFold::VulkanRunner AND TARGET cyfold_compiled_shaders)
        target_link_libraries(cyfold_measurements PRIVATE CyFold::VulkanRunner)
        target_compile_definitions(cyfold_measurements PRIVATE
            CYFOLD_HAS_VULKAN_RUNNER=1
            CYFOLD_SHADER_BINARY_DIR="${_cyfold_shader_out_dir}"
        )
        add_dependencies(cyfold_measurements cyfold_compiled_shaders)
    else()
        target_compile_definitions(cyfold_measurements PRIVATE CYFOLD_HAS_VULKAN_RUNNER=0)
    endif()
endif()

# ---------------------------------------------------------------------------
# CLI Tool (opt-in)
# ---------------------------------------------------------------------------
if(CYFOLD_BUILD_CLI)
    add_executable(cyfold_cli cli/main.cpp)
    cyfold_apply_compiler_flags(cyfold_cli)
    target_link_libraries(cyfold_cli PRIVATE CyFold::CyFold)
    if(TARGET CyFold::VulkanRunner AND TARGET cyfold_compiled_shaders)
        target_link_libraries(cyfold_cli PRIVATE CyFold::VulkanRunner)
        target_compile_definitions(cyfold_cli PRIVATE
            CYFOLD_HAS_VULKAN_RUNNER=1
            CYFOLD_SHADER_BINARY_DIR="${_cyfold_shader_out_dir}"
        )
        add_dependencies(cyfold_cli cyfold_compiled_shaders)
    else()
        target_compile_definitions(cyfold_cli PRIVATE CYFOLD_HAS_VULKAN_RUNNER=0)
    endif()
    if(CYFOLD_BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING)
        add_test(NAME cyfold_trace_cli COMMAND ${CMAKE_COMMAND}
            "-DCLI=$<TARGET_FILE:cyfold_cli>"
            "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/trace-cli-$<CONFIG>"
            "-DTRACE_ENABLED=${CYFOLD_TRACE}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/TraceCli.cmake")
    endif()
endif()

# ---------------------------------------------------------------------------
# Examples (opt-in)
# ---------------------------------------------------------------------------
if(CYFOLD_BUILD_EXAMPLES)
    foreach(EXAMPLE_NAME
        CompressAndStreamBlocks
        StructuredSoaCompression
        TextureBc7RdoCompression
        CyveylGpuDecompressHook)
        add_executable(cyfold_example_${EXAMPLE_NAME} examples/${EXAMPLE_NAME}.cpp)
        cyfold_apply_compiler_flags(cyfold_example_${EXAMPLE_NAME})
        target_link_libraries(cyfold_example_${EXAMPLE_NAME} PRIVATE CyFold::CyFold)
    endforeach()
endif()

# ---------------------------------------------------------------------------
# Install & Package Export
# ---------------------------------------------------------------------------
install(TARGETS ${CYFOLD_EXPORT_TARGETS}
    EXPORT CyFoldTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(DIRECTORY include/cyfold
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(DIRECTORY shaders/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/CyFold/shaders
)

install(DIRECTORY Documentation/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/CyFold/Documentation
)

install(FILES LICENSE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/CyFold
)

install(EXPORT CyFoldTargets
    FILE CyFoldTargets.cmake
    NAMESPACE CyFold::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CyFold
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CyFoldConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/CyFoldConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CyFold
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/CyFoldConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/CyFoldConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/CyFoldConfigVersion.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SlangShaders.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CyFold
)
