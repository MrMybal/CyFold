# CyFold Slang shader compilation toolchain (offline .slang -> .spv, zero network fetches)

set(CYFOLD_SLANG_DIR "" CACHE PATH "Optional path to Slang SDK root directory (containing bin/slangc)")

set(_cyfold_slang_search_hints)
if(CYFOLD_SLANG_DIR)
    list(APPEND _cyfold_slang_search_hints
        "${CYFOLD_SLANG_DIR}/bin"
        "${CYFOLD_SLANG_DIR}"
    )
endif()
if(DEFINED ENV{SLANG_DIR} AND NOT "$ENV{SLANG_DIR}" STREQUAL "")
    list(APPEND _cyfold_slang_search_hints
        "$ENV{SLANG_DIR}/bin"
        "$ENV{SLANG_DIR}"
    )
endif()
if(DEFINED ENV{VULKAN_SDK} AND NOT "$ENV{VULKAN_SDK}" STREQUAL "")
    list(APPEND _cyfold_slang_search_hints
        "$ENV{VULKAN_SDK}/Bin"
        "$ENV{VULKAN_SDK}/bin"
    )
endif()

find_program(CYFOLD_SLANGC_EXECUTABLE
    NAMES slangc slangc.exe
    HINTS ${_cyfold_slang_search_hints}
)

if(CYFOLD_SLANGC_EXECUTABLE)
    set(CYFOLD_HAS_SLANGC TRUE)
    message(STATUS "CyFold: Found Slang compiler: ${CYFOLD_SLANGC_EXECUTABLE}")
else()
    set(CYFOLD_HAS_SLANGC FALSE)
    message(STATUS "CyFold: slangc not found (offline .slang compilation disabled; set CYFOLD_SLANG_DIR or SLANG_DIR to enable)")
endif()

function(cyfold_compile_slang_shader)
    cmake_parse_arguments(ARG
        ""
        "SOURCE;ENTRY;STAGE;OUTPUT"
        "INCLUDE_DIRS;DEFINES;DEPENDS"
        ${ARGN}
    )

    if(NOT CYFOLD_HAS_SLANGC)
        message(WARNING "cyfold_compile_slang_shader: slangc unavailable, skipping ${ARG_SOURCE}")
        return()
    endif()

    if(NOT ARG_SOURCE OR NOT ARG_ENTRY OR NOT ARG_STAGE OR NOT ARG_OUTPUT)
        message(FATAL_ERROR "cyfold_compile_slang_shader requires SOURCE, ENTRY, STAGE, and OUTPUT")
    endif()

    get_filename_component(_out_dir "${ARG_OUTPUT}" DIRECTORY)
    set(_slang_args
        "${ARG_SOURCE}"
        -target spirv
        -profile spirv_1_6
        -emit-spirv-directly
        -Wno-41012
        -Wno-39001
        -entry "${ARG_ENTRY}"
        -stage "${ARG_STAGE}"
        -fvk-use-entrypoint-name
        -fvk-use-scalar-layout
    )

    foreach(_inc IN LISTS ARG_INCLUDE_DIRS)
        list(APPEND _slang_args -I "${_inc}")
    endforeach()
    foreach(_def IN LISTS ARG_DEFINES)
        list(APPEND _slang_args -D "${_def}")
    endforeach()

    set(_depfile_args)
    if(CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
        set(_depfile_path "${ARG_OUTPUT}.d")
        list(APPEND _slang_args -depfile "${_depfile_path}")
        set(_depfile_args DEPFILE "${_depfile_path}")
    endif()

    list(APPEND _slang_args -o "${ARG_OUTPUT}")

    add_custom_command(
        OUTPUT "${ARG_OUTPUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_out_dir}"
        COMMAND "${CYFOLD_SLANGC_EXECUTABLE}" ${_slang_args}
        DEPENDS "${ARG_SOURCE}" ${ARG_DEPENDS}
        ${_depfile_args}
        COMMENT "Compiling Slang shader ${ARG_SOURCE} [${ARG_ENTRY}:${ARG_STAGE}] -> ${ARG_OUTPUT}"
        VERBATIM
    )
endfunction()
