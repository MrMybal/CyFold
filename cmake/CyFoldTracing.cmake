option(CYFOLD_TRACE "Instrument CyFold with the application's shared CyInsightLib runtime" OFF)

# Only CyFold's targets consume this policy. No options or instrumentation are
# propagated into CyKive, volk, Vulkan-Headers or other dependency builds.
add_library(cyfold_trace INTERFACE)
add_library(CyFold::Trace ALIAS cyfold_trace)
set_target_properties(cyfold_trace PROPERTIES EXPORT_NAME Trace)
target_compile_definitions(cyfold_trace INTERFACE CYFOLD_TRACE_ENABLED=$<BOOL:${CYFOLD_TRACE}>)

if(CYFOLD_TRACE)
    # A parent application may already provide the one process-wide runtime.
    if(NOT TARGET CyInsightLib::CyInsightLib)
        find_package(CyInsightLib 0.1.1 CONFIG QUIET)
    endif()
    if(NOT TARGET CyInsightLib::CyInsightLib)
        include(FetchContent)
        FetchContent_Declare(CyInsightLib
            GIT_REPOSITORY https://github.com/MrMybal/CyInsightLib.git
            GIT_TAG bc844721f2c1be0d037cc506be4f7d0d921329a4 # v0.1.1
            GIT_SUBMODULES ""
        )
        function(cyfold_provide_trace_runtime)
            # Keep these choices local to the dependency, including BUILD_SHARED_LIBS.
            set(BUILD_SHARED_LIBS ON)
            set(CYINSIGHTLIB_ENABLED ON)
            set(CYINSIGHTLIB_BUILD_TESTS OFF)
            set(CYINSIGHTLIB_BUILD_EXAMPLE OFF)
            set(CYINSIGHTLIB_BUILD_BENCHMARK OFF)
            set(CYINSIGHTLIB_INSTALL OFF)
            FetchContent_MakeAvailable(CyInsightLib)
        endfunction()
        cyfold_provide_trace_runtime()
    endif()
    # The installed CyFold package consumes an independently installed common
    # runtime. It does not install a private copy of a fetched dependency.
    target_link_libraries(cyfold_trace INTERFACE
        $<BUILD_INTERFACE:CyInsightLib::CyInsightLib>
    )

    # CyInsightLib's macros (CYI_SCOPE, CYI_LOG...) use __COUNTER__, which Clang 23 reports
    # under -Wpedantic as a C2y extension. Only traced builds expand them; the option is added
    # after -Wpedantic in cyfold_apply_compiler_flags, which would otherwise turn it back on.
    set(CYFOLD_COUNTER_WARNING_OFF "")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT MSVC)
        include(CheckCXXCompilerFlag)
        # Test the positive form: compilers accept any unknown -Wno-... silently.
        check_cxx_compiler_flag(-Wc2y-extensions CYFOLD_HAS_WC2Y_EXTENSIONS)
        if(CYFOLD_HAS_WC2Y_EXTENSIONS)
            set(CYFOLD_COUNTER_WARNING_OFF -Wno-c2y-extensions)
        endif()
    endif()
endif()

# Copies the shared trace runtime beside CyFold's executables (Windows has no run path). One copy
# for all of them: a POST_BUILD copy per executable lets parallel links write the same DLL at the
# same time ("Permission denied"). Every CyFold executable shares one output directory: the
# directory of the first one registered.
function(cyfold_deploy_trace_runtime target)
    if(WIN32 AND CYFOLD_TRACE)
        get_target_property(runtime_kind CyInsightLib::CyInsightLib TYPE)
        if(runtime_kind STREQUAL "SHARED_LIBRARY")
            if(NOT TARGET cyfold_deploy_trace_runtime)
                # $<TARGET_FILE:...> makes the copy wait for the runtime; $<TARGET_FILE_DIR:...>
                # adds no dependency on the executable (CMP0112), so there is no cycle.
                add_custom_target(cyfold_deploy_trace_runtime
                    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:${target}>
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:CyInsightLib::CyInsightLib>
                        $<TARGET_FILE_DIR:${target}>
                    VERBATIM
                )
            endif()
            add_dependencies(${target} cyfold_deploy_trace_runtime)
        endif()
    endif()
endfunction()

function(cyfold_instrument_target target)
    target_link_libraries(${target} PRIVATE cyfold_trace)
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src")
    get_target_property(kind ${target} TYPE)
    if(kind STREQUAL "EXECUTABLE")
        cyfold_deploy_trace_runtime(${target})
    endif()
endfunction()
