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
        find_package(CyInsightLib 0.1.0 CONFIG QUIET)
    endif()
    if(NOT TARGET CyInsightLib::CyInsightLib)
        include(FetchContent)
        FetchContent_Declare(CyInsightLib
            GIT_REPOSITORY https://github.com/MrMybal/CyInsightLib.git
            GIT_TAG fc67532b4e4d4a848820e537b594ccb003ef3895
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
endif()

function(cyfold_instrument_target target)
    target_link_libraries(${target} PRIVATE cyfold_trace)
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src")
    get_target_property(kind ${target} TYPE)
    if(CYFOLD_TRACE AND WIN32 AND kind STREQUAL "EXECUTABLE")
        get_target_property(runtime_kind CyInsightLib::CyInsightLib TYPE)
        if(runtime_kind STREQUAL "SHARED_LIBRARY")
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:CyInsightLib::CyInsightLib>
                    $<TARGET_FILE_DIR:${target}>
                VERBATIM
            )
        endif()
    endif()
endfunction()
