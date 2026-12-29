# Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: MIT

############################################################
# Dependency discovery helpers
############################################################

function(_hypredrv_set_common_output_directories)
    # Keep all generated artifacts in predictable top-level output paths.
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib CACHE PATH
        "Single output directory for all libraries" FORCE)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib CACHE PATH
        "Single output directory for all static libraries" FORCE)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR} CACHE PATH
        "Single output directory for all executables" FORCE)
endfunction()

function(_hypredrv_set_cache_bool_default var_name value doc)
    get_property(_hypredrv_cache_var_exists CACHE "${var_name}" PROPERTY TYPE SET)
    if(NOT _hypredrv_cache_var_exists)
        set("${var_name}" "${value}" CACHE BOOL "${doc}")
    endif()
endfunction()

# Report the exact commit of a fetched dependency. A branch such as master is a moving
# ref: two configures of the same hypredrive commit can fetch different sources, so
# print what was fetched and how to pin it.
function(_hypredrv_report_fetched_ref name version_var source_dir)
    find_package(Git QUIET)
    set(_commit "unknown")
    if(GIT_FOUND AND EXISTS "${source_dir}/.git")
        execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
            WORKING_DIRECTORY "${source_dir}" OUTPUT_VARIABLE _commit
            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    endif()
    if(NOT _commit)
        set(_commit "unknown")
    endif()
    message(STATUS "${name} fetched from '${${version_var}}' at commit ${_commit}")
    string(LENGTH "${${version_var}}" _ver_len)
    if(NOT "${${version_var}}" MATCHES "^v?[0-9]+\\.[0-9]+\\.[0-9]+"
       AND NOT ("${${version_var}}" MATCHES "^[0-9a-fA-F]+$"
                AND _ver_len GREATER_EQUAL 7 AND _ver_len LESS_EQUAL 40))
        message(STATUS "  '${${version_var}}' is a moving ref; for a reproducible build "
                       "pass -D${version_var}=<release tag or commit>")
    endif()
endfunction()

# Preserve pkg-config's private dependencies when a package provides a static archive.
function(_hypredrv_pkg_static_link_libraries out_var prefix)
    set(_links "")
    foreach(_lib IN LISTS ${prefix}_STATIC_LIBRARIES)
        unset(_pkg_library CACHE)
        find_library(_pkg_library NAMES "${_lib}" HINTS ${${prefix}_STATIC_LIBRARY_DIRS})
        if(_pkg_library)
            list(APPEND _links "${_pkg_library}")
        else()
            list(APPEND _links "${_lib}")
        endif()
    endforeach()
    unset(_pkg_library CACHE)
    if(NOT _links)
        set(_links ${${prefix}_LINK_LIBRARIES})
    endif()
    set(${out_var} ${_links} ${${prefix}_STATIC_LDFLAGS_OTHER} PARENT_SCOPE)
endfunction()

function(_hypredrv_seed_msmpi_library)
    if(NOT WIN32 OR NOT DEFINED ENV{MSMPI_LIB64} OR MPI_msmpi_LIBRARY)
        return()
    endif()

    file(TO_CMAKE_PATH "$ENV{MSMPI_LIB64}" _hypredrv_msmpi_lib_dir)
    find_file(_hypredrv_msmpi_library
        NAMES msmpi64.lib msmpi.lib
        HINTS "${_hypredrv_msmpi_lib_dir}"
        NO_DEFAULT_PATH)
    if(_hypredrv_msmpi_library)
        set(MPI_msmpi_LIBRARY "${_hypredrv_msmpi_library}" CACHE FILEPATH
            "Location of the Microsoft MPI library" FORCE)
        if(NOT DEFINED MPI_GUESS_LIBRARY_NAME)
            set(MPI_GUESS_LIBRARY_NAME MSMPI CACHE STRING
                "MPI implementation to prefer when locating MPI" FORCE)
        endif()
    endif()
endfunction()

include(${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_DepsPatches.cmake)

# hypre links Umpire privately, so an installed hypre built with Umpire leaves
# Umpire's own dependencies (camp, fmt) unresolved on consumers' link lines.
# Link the Umpire target explicitly when it is available.
function(hypredrv_link_hypre_umpire target_name)
    set(_umpire_target "")
    foreach(_candidate IN ITEMS umpire::umpire umpire)
        if(TARGET ${_candidate})
            set(_umpire_target ${_candidate})
            break()
        endif()
    endforeach()

    if(NOT _umpire_target AND HYPRE_INCLUDE_DIRS)
        find_file(_hypre_config_header HYPRE_config.h
                  HINTS ${HYPRE_INCLUDE_DIRS} NO_DEFAULT_PATH)
        if(_hypre_config_header)
            file(STRINGS "${_hypre_config_header}" _hypre_using_umpire
                 REGEX "^#define HYPRE_USING_UMPIRE( |$)")
            if(_hypre_using_umpire)
                find_package(umpire CONFIG QUIET)
                if(TARGET umpire::umpire)
                    set(_umpire_target umpire::umpire)
                else()
                    message(WARNING "hypre was built with Umpire, but the umpire "
                        "package was not found; set umpire_DIR or CMAKE_PREFIX_PATH")
                endif()
            endif()
        endif()
    endif()

    if(_umpire_target)
        message(STATUS "Linking Umpire for hypre: ${_umpire_target}")
        target_link_libraries(${target_name} PUBLIC
            $<BUILD_INTERFACE:${_umpire_target}>)
    endif()
endfunction()

function(_hypredrv_link_mpi_interface target_name)
    if(TARGET MPI::MPI_C)
        target_link_libraries(${target_name} INTERFACE MPI::MPI_C)
    else()
        if(MPI_C_LIBRARIES)
            target_link_libraries(${target_name} INTERFACE ${MPI_C_LIBRARIES})
        endif()
        if(MPI_C_INCLUDE_DIRS)
            target_include_directories(${target_name} INTERFACE ${MPI_C_INCLUDE_DIRS})
        endif()
    endif()
endfunction()

function(_hypredrv_collect_plain_include_dirs_for_deps out_var)
    set(_plain_include_dirs "")
    foreach(_inc_dir IN LISTS ARGN)
        if(NOT _inc_dir)
            continue()
        endif()
        if(_inc_dir MATCHES "^\\$<BUILD_INTERFACE:([^>]+)>$")
            list(APPEND _plain_include_dirs "${CMAKE_MATCH_1}")
            continue()
        endif()
        if(_inc_dir MATCHES "^\\$<INSTALL_INTERFACE:")
            continue()
        endif()
        if(_inc_dir MATCHES "^\\$<TARGET_PROPERTY:")
            continue()
        endif()
        list(APPEND _plain_include_dirs "${_inc_dir}")
    endforeach()
    list(REMOVE_DUPLICATES _plain_include_dirs)
    set(${out_var} "${_plain_include_dirs}" PARENT_SCOPE)
endfunction()

function(hypredrv_collect_hypre_include_dirs out_var)
    set(options INCLUDE_SOURCE_SUBDIRS)
    cmake_parse_arguments(PARSE_ARGV 1 _hypredrv_hypre_includes
                          "${options}" "" "")

    set(_hypredrv_hypre_collected ${HYPRE_INCLUDE_DIRS})
    if(NOT _hypredrv_hypre_collected AND TARGET HYPRE::HYPRE)
        get_target_property(_hypredrv_hypre_collected
                            HYPRE::HYPRE INTERFACE_INCLUDE_DIRECTORIES)
    endif()
    if(_hypredrv_hypre_collected)
        list(FILTER _hypredrv_hypre_collected EXCLUDE REGEX "^\\$<")
    endif()

    foreach(_hypredrv_hypre_dir IN ITEMS
            "${HYPRE_SOURCE_DIR}"
            "${HYPRE_BINARY_DIR}"
            "${CMAKE_BINARY_DIR}/_deps/hypre-src/src"
            "${CMAKE_BINARY_DIR}/_deps/hypre-build")
        if(_hypredrv_hypre_dir AND EXISTS "${_hypredrv_hypre_dir}")
            list(APPEND _hypredrv_hypre_collected "${_hypredrv_hypre_dir}")
        endif()
    endforeach()

    if(_hypredrv_hypre_includes_INCLUDE_SOURCE_SUBDIRS)
        set(_hypredrv_hypre_subdirs
            blas
            distributed_ls
            distributed_matrix
            IJ_mv
            krylov
            lapack
            matrix_matrix
            multivector
            parcsr_block_mv
            parcsr_ls
            parcsr_mv
            seq_block_mv
            seq_mv
            sstruct_ls
            sstruct_mv
            struct_ls
            struct_mv
            utilities)
        foreach(_hypredrv_hypre_root IN ITEMS
                "${HYPRE_SOURCE_DIR}"
                "${CMAKE_BINARY_DIR}/_deps/hypre-src/src")
            foreach(_hypredrv_hypre_subdir IN LISTS _hypredrv_hypre_subdirs)
                if(_hypredrv_hypre_root AND
                   EXISTS "${_hypredrv_hypre_root}/${_hypredrv_hypre_subdir}")
                    list(APPEND _hypredrv_hypre_collected
                         "${_hypredrv_hypre_root}/${_hypredrv_hypre_subdir}")
                endif()
            endforeach()
        endforeach()
    endif()

    list(REMOVE_DUPLICATES _hypredrv_hypre_collected)
    set(${out_var} ${_hypredrv_hypre_collected} PARENT_SCOPE)
endfunction()

function(_hypredrv_detect_hypre_sycl_usage)
    set(HYPREDRV_HYPRE_USES_SYCL FALSE PARENT_SCOPE)

    if(NOT TARGET HYPRE::HYPRE)
        return()
    endif()

    get_target_property(_hypre_compile_defs HYPRE::HYPRE INTERFACE_COMPILE_DEFINITIONS)
    if(_hypre_compile_defs)
        foreach(_def IN LISTS _hypre_compile_defs)
            if(_def MATCHES "(^|[^A-Za-z0-9_])HYPRE_USING_SYCL([^A-Za-z0-9_]|$)")
                set(HYPREDRV_HYPRE_USES_SYCL TRUE PARENT_SCOPE)
                return()
            endif()
        endforeach()
    endif()

    get_target_property(_hypre_include_dirs HYPRE::HYPRE INTERFACE_INCLUDE_DIRECTORIES)
    _hypredrv_collect_plain_include_dirs_for_deps(_hypre_plain_include_dirs ${_hypre_include_dirs})
    foreach(_inc_dir IN LISTS _hypre_plain_include_dirs)
        if(EXISTS "${_inc_dir}/HYPRE_config.h")
            file(READ "${_inc_dir}/HYPRE_config.h" _hypre_config_content)
            if(_hypre_config_content MATCHES "#define[ \t]+HYPRE_USING_SYCL([ \t]+1)?")
                set(HYPREDRV_HYPRE_USES_SYCL TRUE PARENT_SCOPE)
                return()
            endif()
        endif()
    endforeach()
endfunction()

function(_hypredrv_detect_hypre_openmp_usage)
    # A superbuild may provide this integration hint explicitly. Otherwise
    # infer it from HYPRE's CMake option, target definitions, or config header.
    if(DEFINED HYPREDRV_HYPRE_USE_OPENMP)
        return()
    endif()

    set(HYPREDRV_HYPRE_USE_OPENMP FALSE PARENT_SCOPE)

    if(HYPRE_ENABLE_OPENMP)
        set(HYPREDRV_HYPRE_USE_OPENMP TRUE PARENT_SCOPE)
        return()
    endif()

    if(NOT TARGET HYPRE::HYPRE)
        return()
    endif()

    get_target_property(_hypre_compile_defs HYPRE::HYPRE INTERFACE_COMPILE_DEFINITIONS)
    if(_hypre_compile_defs)
        foreach(_def IN LISTS _hypre_compile_defs)
            if(_def MATCHES "(^|[^A-Za-z0-9_])HYPRE_USING_OPENMP([^A-Za-z0-9_]|$)")
                set(HYPREDRV_HYPRE_USE_OPENMP TRUE PARENT_SCOPE)
                return()
            endif()
        endforeach()
    endif()

    get_target_property(_hypre_include_dirs HYPRE::HYPRE INTERFACE_INCLUDE_DIRECTORIES)
    _hypredrv_collect_plain_include_dirs_for_deps(_hypre_plain_include_dirs ${_hypre_include_dirs})
    foreach(_inc_dir IN LISTS _hypre_plain_include_dirs)
        if(EXISTS "${_inc_dir}/HYPRE_config.h")
            file(READ "${_inc_dir}/HYPRE_config.h" _hypre_config_content)
            if(_hypre_config_content MATCHES "#define[ \t]+HYPRE_USING_OPENMP([ \t]+1)?")
                set(HYPREDRV_HYPRE_USE_OPENMP TRUE PARENT_SCOPE)
                return()
            endif()
        endif()
    endforeach()
endfunction()

function(_hypredrv_hypre_needs_cuda_nvjitlink result_var)
    set(_needs_nvjitlink FALSE)

    if(HYPRE_ENABLE_CUDA AND (HYPRE_ENABLE_CUSPARSE OR HYPRE_ENABLE_CUSOLVER))
        set(_needs_nvjitlink TRUE)
    endif()

    if(TARGET HYPRE::HYPRE)
        get_target_property(_hypre_link_libs HYPRE::HYPRE INTERFACE_LINK_LIBRARIES)
        if(_hypre_link_libs)
            foreach(_hypre_link_lib IN LISTS _hypre_link_libs)
                if(_hypre_link_lib MATCHES "(^|[:>/])CUDA::(cusparse|cusolver|nvrtc)($|[>,])" OR
                   _hypre_link_lib MATCHES "libcu(sparse|solver)\\.(so|dylib|dll|a)" OR
                   _hypre_link_lib MATCHES "(^|[/-])cu(sparse|solver)$")
                    set(_needs_nvjitlink TRUE)
                    break()
                endif()
            endforeach()
        endif()
    endif()

    set(${result_var} ${_needs_nvjitlink} PARENT_SCOPE)
endfunction()

function(_hypredrv_find_cuda_nvjitlink out_var)
    if(TARGET CUDA::nvJitLink)
        set(${out_var} CUDA::nvJitLink PARENT_SCOPE)
        return()
    endif()

    find_package(CUDAToolkit QUIET)
    if(TARGET CUDA::nvJitLink)
        set(${out_var} CUDA::nvJitLink PARENT_SCOPE)
        return()
    endif()

    set(_cuda_roots "")
    foreach(_cuda_root IN ITEMS
            "${CUDAToolkit_ROOT}"
            "${CUDA_TOOLKIT_ROOT_DIR}"
            "${CUDA_ROOT}")
        if(_cuda_root)
            list(APPEND _cuda_roots "${_cuda_root}")
        endif()
    endforeach()

    if(CUDAToolkit_BIN_DIR)
        get_filename_component(_cuda_root_from_bin "${CUDAToolkit_BIN_DIR}" DIRECTORY)
        list(APPEND _cuda_roots "${_cuda_root_from_bin}")
    endif()

    set(_cuda_lib_hints "")
    foreach(_cuda_lib IN ITEMS
            "${CUDA_nvJitLink_LIBRARY}"
            "${CUDA_cudart_LIBRARY}"
            "${CUDA_CUDART}")
        if(_cuda_lib)
            get_filename_component(_cuda_lib_dir "${_cuda_lib}" DIRECTORY)
            list(APPEND _cuda_lib_hints "${_cuda_lib_dir}")
        endif()
    endforeach()

    foreach(_cuda_root IN LISTS _cuda_roots)
        list(APPEND _cuda_lib_hints
             "${_cuda_root}/lib64"
             "${_cuda_root}/lib"
             "${_cuda_root}/targets/x86_64-linux/lib")
    endforeach()
    if(CUDAToolkit_LIBRARY_DIR)
        list(APPEND _cuda_lib_hints "${CUDAToolkit_LIBRARY_DIR}")
    endif()

    list(REMOVE_DUPLICATES _cuda_lib_hints)
    find_library(HYPREDRV_CUDA_NVJITLINK_LIBRARY
                 NAMES nvJitLink libnvJitLink.so
                 HINTS ${_cuda_lib_hints}
                 PATH_SUFFIXES lib64 lib targets/x86_64-linux/lib)

    if(HYPREDRV_CUDA_NVJITLINK_LIBRARY)
        set(${out_var} "${HYPREDRV_CUDA_NVJITLINK_LIBRARY}" PARENT_SCOPE)
    else()
        set(${out_var} "" PARENT_SCOPE)
    endif()
endfunction()

function(_hypredrv_ensure_hypre_cuda_nvjitlink)
    if(NOT TARGET HYPRE::HYPRE)
        return()
    endif()

    set(_hypre_link_target HYPRE::HYPRE)
    get_target_property(_hypre_aliased_target HYPRE::HYPRE ALIASED_TARGET)
    if(_hypre_aliased_target)
        set(_hypre_link_target "${_hypre_aliased_target}")
    endif()

    _hypredrv_hypre_needs_cuda_nvjitlink(_needs_nvjitlink)
    if(NOT _needs_nvjitlink)
        return()
    endif()

    get_target_property(_hypre_link_libs ${_hypre_link_target} INTERFACE_LINK_LIBRARIES)
    if(_hypre_link_libs)
        foreach(_hypre_link_lib IN LISTS _hypre_link_libs)
            if(_hypre_link_lib MATCHES "(^|[:>/])CUDA::nvJitLink($|[>,])" OR
               _hypre_link_lib MATCHES "libnvJitLink\\.(so|dylib|dll|a)")
                return()
            endif()
        endforeach()
    endif()

    _hypredrv_find_cuda_nvjitlink(_nvjitlink_lib)
    if(_nvjitlink_lib)
        set_property(TARGET ${_hypre_link_target} APPEND PROPERTY
                     INTERFACE_LINK_LIBRARIES "${_nvjitlink_lib}")
        message(STATUS "  Added CUDA nvJitLink dependency for HYPRE: ${_nvjitlink_lib}")
    else()
        message(WARNING
            "HYPRE links CUDA libraries that may require nvJitLink, but "
            "libnvJitLink was not found. Runtime may require LD_LIBRARY_PATH "
            "to include the CUDA toolkit lib directory.")
    endif()
endfunction()

function(_hypredrv_set_using_caliper enabled)
    if(enabled)
        set(HYPREDRV_USING_CALIPER 1 PARENT_SCOPE)
        set(HYPREDRV_USING_CALIPER 1 CACHE INTERNAL "Using Caliper")
    else()
        set(HYPREDRV_USING_CALIPER 0 PARENT_SCOPE)
        set(HYPREDRV_USING_CALIPER 0 CACHE INTERNAL "Not using Caliper")
    endif()
endfunction()

function(_hypredrv_collect_dsuperlu_pkg_config_hints out_var)
    set(_hint_dirs "")
    foreach(_var IN ITEMS
            DSUPERLU_DIR
            DSUPERLU_ROOT
            SUPERLU_DIST_DIR
            SUPERLU_DIST_ROOT
            superlu_dist_DIR
            superlu_dist_ROOT
            TPL_DSUPERLU_DIR
            TPL_DSUPERLU_ROOT)
        if(NOT DEFINED ${_var})
            continue()
        endif()

        set(_root "${${_var}}")
        if(NOT EXISTS "${_root}")
            continue()
        endif()

        list(APPEND _hint_dirs
            "${_root}"
            "${_root}/lib/pkgconfig"
            "${_root}/lib64/pkgconfig"
            "${_root}/share/pkgconfig")

        get_filename_component(_root_parent "${_root}" DIRECTORY)
        if(_root_parent AND EXISTS "${_root_parent}")
            list(APPEND _hint_dirs
                "${_root_parent}/lib/pkgconfig"
                "${_root_parent}/lib64/pkgconfig"
                "${_root_parent}/share/pkgconfig")
        endif()
    endforeach()

    list(REMOVE_DUPLICATES _hint_dirs)
    set(${out_var} "${_hint_dirs}" PARENT_SCOPE)
endfunction()

function(_hypredrv_append_runtime_dirs_from_dependency_roots target_name)
    if(NOT TARGET ${target_name})
        return()
    endif()

    set(_runtime_dirs "")
    foreach(_dep_dir IN LISTS ARGN)
        if(NOT IS_DIRECTORY "${_dep_dir}")
            continue()
        endif()

        if(_dep_dir MATCHES "(/|^)lib64?$")
            list(APPEND _runtime_dirs "${_dep_dir}")
        endif()
        if(IS_DIRECTORY "${_dep_dir}/lib")
            list(APPEND _runtime_dirs "${_dep_dir}/lib")
        endif()
        if(IS_DIRECTORY "${_dep_dir}/lib64")
            list(APPEND _runtime_dirs "${_dep_dir}/lib64")
        endif()
    endforeach()

    list(REMOVE_DUPLICATES _runtime_dirs)
    if(_runtime_dirs)
        set_property(TARGET ${target_name} APPEND PROPERTY BUILD_RPATH ${_runtime_dirs})
        set_property(TARGET ${target_name} APPEND PROPERTY INSTALL_RPATH ${_runtime_dirs})
    endif()
endfunction()

function(_hypredrv_matches_pattern var_name pattern_list_var result_var)
    set(_matched FALSE)
    foreach(pattern IN LISTS ${pattern_list_var})
        if(var_name MATCHES "${pattern}")
            set(_matched TRUE)
            break()
        endif()
    endforeach()
    set(${result_var} ${_matched} PARENT_SCOPE)
endfunction()

function(_hypredrv_forward_hypre_cache_vars forwarded_count_var)
    # Variables to exclude from inheritance (project-specific)
    set(_exclude_patterns
        "^HYPREDRV_"               # Our project variables
        "^CMAKE_TOOLCHAIN_FILE$"   # Toolchain files shouldn't be inherited
        "^CMAKE_GENERATOR$"        # Generator is already set
        "^CMAKE_SOURCE_DIR$"       # Source directories
        "^CMAKE_BINARY_DIR$"       # Binary directories
        "^CMAKE_PROJECT_NAME$"     # Project name
        "^CMAKE_CURRENT_LIST_DIR$" # Current list directory
        "^CMAKE_CURRENT_SOURCE_DIR$"
        "^CMAKE_CURRENT_BINARY_DIR$"
    )

    # Patterns for variables to include
    set(_include_patterns
        "^HYPRE_ENABLE"        # HYPRE enable options (HYPRE_ENABLE_*, etc.)
        "^TPL_"                # TPL variables (TPL_CALIPER_*, etc.)
        "^.*_ROOT$"            # TPL root variables (MAGMA_ROOT, CUDA_ROOT, etc.)
        "^.*_DIR$"             # TPL directory variables
        "^CMAKE_"              # CMake configuration variables
        "^BUILD_SHARED_LIBS$"  # Library type
    )

    get_cmake_property(_cache_vars CACHE_VARIABLES)
    set(_forwarded_count 0)
    foreach(_var IN LISTS _cache_vars)
        _hypredrv_matches_pattern("${_var}" _exclude_patterns _should_exclude)
        if(_should_exclude)
            continue()
        endif()

        _hypredrv_matches_pattern("${_var}" _include_patterns _should_include)
        if(NOT _should_include)
            continue()
        endif()

        get_property(_var_type CACHE "${_var}" PROPERTY TYPE)
        get_property(_var_value CACHE "${_var}" PROPERTY VALUE)
        set("${_var}" "${_var_value}" CACHE "${_var_type}" "" FORCE)
        math(EXPR _forwarded_count "${_forwarded_count} + 1")
    endforeach()

    set(${forwarded_count_var} ${_forwarded_count} PARENT_SCOPE)
endfunction()

############################################################
# Propagate HYPREDRV dependency options
############################################################
# Keep accelerator selection at the HYPREDRV level and propagate it to every
# bundled dependency that supports the selected backend. HYPRE forwards these
# options to its own nested dependencies (for example, Umpire).
set(_hypredrv_enabled_accelerators "")
foreach(_hypredrv_accelerator IN ITEMS CUDA HIP SYCL)
    if(HYPREDRV_ENABLE_${_hypredrv_accelerator})
        list(APPEND _hypredrv_enabled_accelerators
             "${_hypredrv_accelerator}")
        set(HYPRE_ENABLE_${_hypredrv_accelerator} ON CACHE BOOL
            "Enabled by HYPREDRV_ENABLE_${_hypredrv_accelerator}" FORCE)
        message(STATUS
            "HYPREDRV_ENABLE_${_hypredrv_accelerator}=ON: enabling "
            "HYPRE_ENABLE_${_hypredrv_accelerator}")
    endif()
endforeach()
list(LENGTH _hypredrv_enabled_accelerators
     _hypredrv_enabled_accelerator_count)
if(_hypredrv_enabled_accelerator_count GREATER 1)
    list(JOIN _hypredrv_enabled_accelerators ", "
         _hypredrv_enabled_accelerators_text)
    message(FATAL_ERROR
        "HYPREDRV accelerator backends are mutually exclusive; enabled: "
        "${_hypredrv_enabled_accelerators_text}")
endif()

# HYPREDRV_BUILD_DSUPERLU turns hypre's own SuperLU_DIST integration on unless
# the user chose a value. hypre's option() caches its OFF default on the first
# configure, so the cache value alone cannot tell a default from a choice.
# A value given with -D has no type yet, or still carries the command-line help
# text. A value changed in a cache editor differs from the one forced here.
get_property(_hypredrv_hypre_dsuperlu_set CACHE HYPRE_ENABLE_DSUPERLU PROPERTY TYPE SET)
if(NOT _hypredrv_hypre_dsuperlu_set)
    set(HYPREDRV_HYPRE_DSUPERLU_USER_SET OFF CACHE INTERNAL
        "HYPRE_ENABLE_DSUPERLU was chosen by the user")
else()
    get_property(_hypredrv_hypre_dsuperlu_type CACHE HYPRE_ENABLE_DSUPERLU PROPERTY TYPE)
    get_property(_hypredrv_hypre_dsuperlu_help CACHE HYPRE_ENABLE_DSUPERLU
                 PROPERTY HELPSTRING)
    if(_hypredrv_hypre_dsuperlu_type STREQUAL "UNINITIALIZED" OR
       _hypredrv_hypre_dsuperlu_help MATCHES "specified on the command line" OR
       (HYPREDRV_HYPRE_DSUPERLU_FORCED AND NOT HYPRE_ENABLE_DSUPERLU))
        set(HYPREDRV_HYPRE_DSUPERLU_USER_SET ON CACHE INTERNAL
            "HYPRE_ENABLE_DSUPERLU was chosen by the user")
    endif()
endif()
if(HYPREDRV_BUILD_DSUPERLU AND NOT HYPREDRV_HYPRE_DSUPERLU_USER_SET)
    set(HYPRE_ENABLE_DSUPERLU ON CACHE BOOL "Use TPL SuperLU_DIST" FORCE)
    set(HYPREDRV_HYPRE_DSUPERLU_FORCED ON CACHE INTERNAL
        "HYPREDRV_BUILD_DSUPERLU enabled HYPRE_ENABLE_DSUPERLU")
else()
    # Withdraw the value that an earlier HYPREDRV_BUILD_DSUPERLU=ON forced, as
    # a first configure without that option would leave hypre's default.
    if(HYPREDRV_HYPRE_DSUPERLU_FORCED AND NOT HYPREDRV_HYPRE_DSUPERLU_USER_SET)
        set(HYPRE_ENABLE_DSUPERLU OFF CACHE BOOL "Use TPL SuperLU_DIST" FORCE)
    endif()
    set(HYPREDRV_HYPRE_DSUPERLU_FORCED OFF CACHE INTERNAL
        "HYPREDRV_BUILD_DSUPERLU enabled HYPRE_ENABLE_DSUPERLU")
endif()

############################################################
# Sync Caliper options between HYPREDRV and HYPRE
############################################################
# Bidirectional sync: HYPREDRV_ENABLE_CALIPER <-> HYPRE_ENABLE_CALIPER
# Priority: HYPREDRV_ENABLE_CALIPER takes precedence if both are defined
# Note: We need to handle both cache variables and command-line -D flags
# First, ensure both variables exist as cache variables with defaults
if(NOT DEFINED HYPREDRV_ENABLE_CALIPER)
    set(HYPREDRV_ENABLE_CALIPER OFF CACHE BOOL "Enable Caliper instrumentation support")
endif()
if(NOT DEFINED HYPRE_ENABLE_CALIPER)
    set(HYPRE_ENABLE_CALIPER OFF CACHE BOOL "Use TPL Caliper")
endif()

# Now do the sync - check actual values
if(HYPREDRV_ENABLE_CALIPER)
    # HYPREDRV_ENABLE_CALIPER is ON - sync to HYPRE_ENABLE_CALIPER
    set(HYPRE_ENABLE_CALIPER ON CACHE BOOL "Use TPL Caliper" FORCE)
elseif(HYPRE_ENABLE_CALIPER)
    # HYPRE_ENABLE_CALIPER is ON but HYPREDRV_ENABLE_CALIPER is OFF - sync to HYPREDRV_ENABLE_CALIPER
    # This handles the case where user passes -DHYPRE_ENABLE_CALIPER=ON when building HYPRE automatically
    set(HYPREDRV_ENABLE_CALIPER ON CACHE BOOL "Enable Caliper instrumentation support" FORCE)
    message(STATUS "HYPRE_ENABLE_CALIPER=ON detected - enabling HYPREDRV_ENABLE_CALIPER")
endif()
# Note: For find_package case, additional detection from HYPRE target properties
# is done after HYPRE is found (see below)

############################################################
# Find and configure Caliper (must be before HYPRE)
############################################################
# Option to specify Caliper version/branch/tag for FetchContent
set(CALIPER_VERSION "master" CACHE STRING "Caliper version/branch/tag to fetch (e.g., master, v2.12.0)")

if(HYPREDRV_ENABLE_CALIPER)
    # First, try to find Caliper via find_package
    find_package(caliper CONFIG QUIET)

    if(NOT caliper_FOUND)
        # Caliper not found via find_package - automatically fetch and build
        # Check if Ninja generator is being used - Caliper auto-build requires Makefiles
        if(CMAKE_GENERATOR STREQUAL "Ninja" OR CMAKE_GENERATOR MATCHES "^Ninja")
            message(FATAL_ERROR
                "Caliper auto-fetch/build is not supported with Ninja generator.\n"
                "Please either:\n"
                "  1. Use the default Makefile generator (remove -G Ninja), or\n"
                "  2. Build Caliper separately and point to it via find_package or CALIPER_DIR"
            )
        endif()

        message(STATUS "Caliper not found. Fetching and building Caliper from source (version: ${CALIPER_VERSION})...")

        include(FetchContent)

        FetchContent_Declare(
            caliper
            GIT_REPOSITORY https://github.com/LLNL/Caliper.git
            GIT_TAG        ${CALIPER_VERSION}
            GIT_SHALLOW    TRUE
            GIT_PROGRESS   TRUE
            GIT_SUBMODULES ""  # Skip submodules (scripts/radiuss-spack-configs, scripts/uberenv)
            #PATCH_COMMAND patch -p1 < ${CMAKE_CURRENT_SOURCE_DIR}/cmake/caliper.patch
        )

        # Enable verbose output for FetchContent to show progress
        set(FETCHCONTENT_QUIET OFF)

        # Disable features we don't need to speed up build
        # Note: Caliper uses WITH_* prefix (not CALIPER_WITH_*)
        set(WITH_MPI ON CACHE BOOL "Build Caliper with MPI support" FORCE)
        set(WITH_KOKKOS OFF CACHE BOOL "Build Caliper with Kokkos support" FORCE)
        set(WITH_GOTCHA OFF CACHE BOOL "Build Caliper with GOTCHA support" FORCE)
        set(WITH_PAPI OFF CACHE BOOL "Build Caliper with PAPI support" FORCE)
        set(WITH_SAMPLER OFF CACHE BOOL "Build Caliper with sampler support" FORCE)
        set(WITH_NVTX OFF CACHE BOOL "Build Caliper with NVTX support" FORCE)
        set(WITH_CUPTI OFF CACHE BOOL "Build Caliper with CUPTI support" FORCE)
        set(WITH_LIBUNWIND OFF CACHE BOOL "Build Caliper with libunwind support" FORCE)
        set(WITH_TOOLS OFF CACHE BOOL "Build Caliper tools" FORCE)

        # Configure Caliper to output libraries and headers in the same directories as main project
        _hypredrv_set_common_output_directories()

        # Explicitly propagate BUILD_SHARED_LIBS to Caliper build
        # FetchContent subdirectories need cache variables to inherit values
        # Get the current value from cache (it's defined as an option in main CMakeLists.txt)
        get_property(BUILD_SHARED_LIBS_VALUE CACHE BUILD_SHARED_LIBS PROPERTY VALUE)
        if(BUILD_SHARED_LIBS_VALUE)
            set(BUILD_SHARED_LIBS ON CACHE BOOL "Build shared libraries" FORCE)
        else()
            set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)
        endif()
        message(STATUS "  Propagating BUILD_SHARED_LIBS=${BUILD_SHARED_LIBS} to Caliper build")

        # Fetch and configure Caliper using FetchContent_MakeAvailable
        message(STATUS "Fetching Caliper from GitHub (branch/tag: ${CALIPER_VERSION})...")
        message(STATUS "  Repository: https://github.com/LLNL/Caliper.git")

        FetchContent_MakeAvailable(caliper)
        _hypredrv_report_fetched_ref(Caliper CALIPER_VERSION "${caliper_SOURCE_DIR}")

        # Ensure Caliper target exists and is built before HYPRE
        if(TARGET caliper)
            # Make sure Caliper builds early
            set_target_properties(caliper PROPERTIES EXCLUDE_FROM_ALL FALSE)
        endif()

        # Construct the library path based on BUILD_SHARED_LIBS
        # This must match what Caliper will actually build
        if(BUILD_SHARED_LIBS)
            set(CALIPER_LIBRARY_FILE "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${CMAKE_SHARED_LIBRARY_PREFIX}caliper${CMAKE_SHARED_LIBRARY_SUFFIX}")
        else()
            set(CALIPER_LIBRARY_FILE "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${CMAKE_STATIC_LIBRARY_PREFIX}caliper${CMAKE_STATIC_LIBRARY_SUFFIX}")
        endif()

        set(TPL_CALIPER_LIBRARIES ${CALIPER_LIBRARY_FILE} CACHE FILEPATH "Caliper library for HYPRE" FORCE)

        # Set TPL_CALIPER_INCLUDE_DIRS to a dummy value to satisfy HYPRE's setup_tpl check
        # We'll override it manually after HYPRE is configured to use BUILD_INTERFACE
        # This prevents CMake errors about _deps paths in INTERFACE_INCLUDE_DIRECTORIES
        set(TPL_CALIPER_INCLUDE_DIRS "${caliper_SOURCE_DIR}/include" CACHE PATH "Caliper include directories for HYPRE" FORCE)

        # Mark that Caliper is being built as part of this project
        set(HYPRE_BUILD_CALIPER ON CACHE INTERNAL "Caliper is being built as part of this project" FORCE)
        set(CALIPER_INCLUDE_DIR_FOR_HYPRE "${caliper_SOURCE_DIR}/include" CACHE INTERNAL "Caliper include directory for manual addition to HYPRE" FORCE)

        message(STATUS "  Setting TPL_CALIPER_LIBRARIES: ${TPL_CALIPER_LIBRARIES}")
        message(STATUS "  Note: TPL_CALIPER_INCLUDE_DIRS not set to avoid CMake export issues")
        message(STATUS "  Caliper headers will be added to HYPRE manually with BUILD_INTERFACE")

        # Mark that we're building Caliper via FetchContent
        set(CALIPER_FOUND TRUE)
        message(STATUS "Caliper configured and ready (built via FetchContent)")
    endif()

    # Check if Caliper target is available (either from find_package or FetchContent)
    if(NOT CALIPER_FOUND)
        if(TARGET caliper::caliper)
            set(CALIPER_FOUND TRUE)
            message(STATUS "Found Caliper (via find_package):")
            get_target_property(CALIPER_INCLUDE_DIRS caliper::caliper INTERFACE_INCLUDE_DIRECTORIES)
            if(CALIPER_INCLUDE_DIRS)
                # Extract the first include directory that's not a generator expression
                list(GET CALIPER_INCLUDE_DIRS 0 FIRST_INCLUDE_DIR)
                if(NOT TPL_CALIPER_INCLUDE_DIRS)
                    set(TPL_CALIPER_INCLUDE_DIRS ${FIRST_INCLUDE_DIR} CACHE PATH "Caliper include directories for HYPRE" FORCE)
                endif()
            endif()
            message(STATUS "  include directories: ${TPL_CALIPER_INCLUDE_DIRS}")
        elseif(TARGET caliper)
            # Caliper was built via FetchContent - target is just 'caliper', not 'caliper::caliper'
            set(CALIPER_FOUND TRUE)
            message(STATUS "Found Caliper (built via FetchContent):")
            message(STATUS "  include directories: ${TPL_CALIPER_INCLUDE_DIRS}")
        else()
            # Try alternative find methods as fallback
            find_path(CALIPER_INCLUDE_DIR caliper/cali.h
                PATHS /usr/include /usr/local/include
                      ENV CALIPER_DIR
                      ENV CALIPER_ROOT
            )
            find_library(CALIPER_LIBRARY caliper
                PATHS /usr/lib /usr/local/lib
                      ENV CALIPER_DIR
                      ENV CALIPER_ROOT
            )
            if(CALIPER_INCLUDE_DIR AND CALIPER_LIBRARY)
                set(CALIPER_FOUND TRUE)
                message(STATUS "Found Caliper (via find_path/find_library):")
                message(STATUS "  include directories: ${CALIPER_INCLUDE_DIR}")
                message(STATUS "  libraries: ${CALIPER_LIBRARY}")
            else()
                set(CALIPER_FOUND FALSE)
                message(WARNING "HYPREDRV_ENABLE_CALIPER is ON but Caliper was not found. Disabling Caliper support.")
            endif()
        endif()
    endif()

    if(CALIPER_FOUND)
        _hypredrv_set_using_caliper(TRUE)
    else()
        _hypredrv_set_using_caliper(FALSE)
    endif()
else()
    message(STATUS "Caliper support disabled (HYPREDRV_ENABLE_CALIPER=OFF)")
    set(CALIPER_FOUND FALSE)
    _hypredrv_set_using_caliper(FALSE)
endif()

############################################################
# Find and configure SuperLU_DIST (must be before HYPRE)
############################################################

set(SUPERLU_DIST_VERSION "v9.2.1" CACHE STRING
    "SuperLU_DIST version/branch/tag to fetch (e.g., v9.2.1)")

# Resolve one BLAS/LAPACK stack before either direct dependency is configured.
if(HYPREDRV_ENABLE_MUMPS)
    find_package(BLAS REQUIRED)
    find_package(LAPACK REQUIRED)
    if(HYPREDRV_BUILD_DSUPERLU)
        if(TPL_ENABLE_INTERNAL_BLASLIB)
            message(FATAL_ERROR "MUMPS requires external BLAS. Set TPL_ENABLE_INTERNAL_BLASLIB=OFF for the shared dependency stack.")
        endif()
        set(TPL_BLAS_LIBRARIES "${BLAS_LIBRARIES}" CACHE STRING "BLAS shared by direct solvers" FORCE)
        set(TPL_ENABLE_INTERNAL_BLASLIB OFF CACHE BOOL "Build SuperLU_DIST internal BLAS" FORCE)
    endif()
endif()

# Turning HYPREDRV_BUILD_DSUPERLU off drops the bundled SuperLU_DIST of an
# earlier configure, including the TPL_DSUPERLU_* values forced to it, so that
# the external search runs again. Values given for this configure stay.
if(NOT HYPREDRV_BUILD_DSUPERLU AND HYPREDRV_DSUPERLU_BUNDLED)
    message(STATUS "HYPREDRV_BUILD_DSUPERLU=OFF: no longer using the bundled SuperLU_DIST")
    if(TPL_DSUPERLU_INCLUDE_DIRS STREQUAL DSUPERLU_INCLUDE_DIR_FOR_HYPRE)
        unset(TPL_DSUPERLU_INCLUDE_DIRS CACHE)
        unset(TPL_DSUPERLU_INCLUDE_DIRS)
    endif()
    # The bundled library lives in this build's library output directory.
    if(TPL_DSUPERLU_LIBRARIES)
        list(GET TPL_DSUPERLU_LIBRARIES 0 _hypredrv_dsuperlu_first)
        get_filename_component(_hypredrv_dsuperlu_first "${_hypredrv_dsuperlu_first}"
                               DIRECTORY)
        cmake_path(COMPARE "${_hypredrv_dsuperlu_first}" EQUAL "${CMAKE_BINARY_DIR}/lib"
                   _hypredrv_dsuperlu_bundled)
        if(_hypredrv_dsuperlu_bundled)
            unset(TPL_DSUPERLU_LIBRARIES CACHE)
            unset(TPL_DSUPERLU_LIBRARIES)
        endif()
        unset(_hypredrv_dsuperlu_first)
        unset(_hypredrv_dsuperlu_bundled)
    endif()
    unset(HYPREDRV_DSUPERLU_BUNDLED CACHE)
    unset(DSUPERLU_INCLUDE_DIR_FOR_HYPRE CACHE)
endif()

if(HYPRE_ENABLE_DSUPERLU OR HYPREDRV_ENABLE_DSUPERLU)
    set(SUPERLU_DIST_FOUND FALSE)

    if(HYPREDRV_DSUPERLU_BUNDLED)
        message(STATUS "Reconfiguring auto-built SuperLU_DIST dependency")
    elseif(HYPREDRV_BUILD_DSUPERLU)
        message(STATUS
            "HYPREDRV_BUILD_DSUPERLU=ON: SuperLU_DIST will be fetched "
            "and built")
    elseif(TPL_DSUPERLU_INCLUDE_DIRS AND TPL_DSUPERLU_LIBRARIES)
        set(SUPERLU_DIST_FOUND TRUE)
        message(STATUS "Using user-provided SuperLU_DIST include/lib paths for HYPRE")
    elseif(TARGET superlu_dist)
        set(SUPERLU_DIST_FOUND TRUE)
        message(STATUS "Found existing SuperLU_DIST target: superlu_dist")
    else()
        find_package(PkgConfig QUIET)
        if(PKG_CONFIG_FOUND)
            _hypredrv_collect_dsuperlu_pkg_config_hints(_dsuperlu_pkg_hints)
            set(_dsuperlu_old_pkg_config_path "$ENV{PKG_CONFIG_PATH}")
            if(_dsuperlu_pkg_hints)
                string(JOIN ":" _dsuperlu_pkg_hint_path ${_dsuperlu_pkg_hints})
                if(_dsuperlu_old_pkg_config_path)
                    set(ENV{PKG_CONFIG_PATH}
                        "${_dsuperlu_pkg_hint_path}:$ENV{PKG_CONFIG_PATH}")
                else()
                    set(ENV{PKG_CONFIG_PATH} "${_dsuperlu_pkg_hint_path}")
                endif()
                message(STATUS
                    "Augmented PKG_CONFIG_PATH with hints for SuperLU_DIST: ${_dsuperlu_pkg_hint_path}")
            endif()

            pkg_check_modules(PC_DSUPERLU QUIET IMPORTED_TARGET superlu_dist)
            set(ENV{PKG_CONFIG_PATH} "${_dsuperlu_old_pkg_config_path}")

            if(PC_DSUPERLU_FOUND)
                set(SUPERLU_DIST_FOUND TRUE)
                if(PC_DSUPERLU_INCLUDE_DIRS AND NOT TPL_DSUPERLU_INCLUDE_DIRS)
                    set(TPL_DSUPERLU_INCLUDE_DIRS ${PC_DSUPERLU_INCLUDE_DIRS}
                        CACHE PATH "SuperLU_DIST include directories for HYPRE" FORCE)
                endif()
                if(NOT TPL_DSUPERLU_LIBRARIES)
                    if(HYPREDRV_ENABLE_DSUPERLU)
                        # Replace a generic BLAS entry by the provider resolved
                        # below, and keep that provider in the cache. v9.2.1
                        # writes a bare "blas" in Libs.private. Other packages
                        # write -lblas, which must go before find_library
                        # turns it into the path of a reference library.
                        list(REMOVE_ITEM PC_DSUPERLU_STATIC_LIBRARIES blas)
                        _hypredrv_pkg_static_link_libraries(_links PC_DSUPERLU)
                        list(REMOVE_ITEM _links blas)
                        find_package(BLAS REQUIRED)
                        list(APPEND _links ${BLAS_LIBRARIES})
                        if(NOT WIN32)
                            list(APPEND _links m)
                        endif()
                        set(TPL_DSUPERLU_LIBRARIES "${_links}" CACHE STRING
                            "SuperLU_DIST libraries for HYPRE" FORCE)
                    elseif(PC_DSUPERLU_LINK_LIBRARIES)
                        set(TPL_DSUPERLU_LIBRARIES ${PC_DSUPERLU_LINK_LIBRARIES}
                            CACHE STRING "SuperLU_DIST libraries for HYPRE" FORCE)
                    elseif(PC_DSUPERLU_LDFLAGS)
                        set(TPL_DSUPERLU_LIBRARIES ${PC_DSUPERLU_LDFLAGS}
                            CACHE STRING "SuperLU_DIST libraries for HYPRE" FORCE)
                    endif()
                endif()
                if(PC_DSUPERLU_LIBRARY_DIRS)
                    foreach(_dsuperlu_lib_dir IN LISTS PC_DSUPERLU_LIBRARY_DIRS)
                        list(APPEND HYPRE_DEPENDENCY_DIRS "${_dsuperlu_lib_dir}")
                        get_filename_component(_dsuperlu_prefix "${_dsuperlu_lib_dir}" DIRECTORY)
                        list(APPEND HYPRE_DEPENDENCY_DIRS "${_dsuperlu_prefix}")
                    endforeach()
                    list(REMOVE_DUPLICATES HYPRE_DEPENDENCY_DIRS)
                    set(HYPRE_DEPENDENCY_DIRS "${HYPRE_DEPENDENCY_DIRS}" CACHE INTERNAL "" FORCE)
                endif()
                message(STATUS "Found SuperLU_DIST via pkg-config:")
                message(STATUS "  include directories: ${TPL_DSUPERLU_INCLUDE_DIRS}")
                message(STATUS "  libraries: ${TPL_DSUPERLU_LIBRARIES}")
            endif()
        endif()
    endif()

    # The adapter needs an installed library unless this project builds one,
    # and its link check covers a bare library found here. HYPRE_ENABLE_DSUPERLU
    # on its own keeps its fallback to the automatic build below.
    if(HYPREDRV_ENABLE_DSUPERLU AND NOT SUPERLU_DIST_FOUND AND
       NOT HYPREDRV_BUILD_DSUPERLU AND NOT HYPREDRV_DSUPERLU_BUNDLED)
        find_path(TPL_DSUPERLU_INCLUDE_DIRS superlu_ddefs.h
            HINTS ${DSUPERLU_ROOT} ${SUPERLU_DIST_ROOT} ${DSUPERLU_DIR} ${SUPERLU_DIST_DIR}
            PATH_SUFFIXES include include/superlu_dist include/superlu-dist SRC/include)
        find_library(_hypredrv_external_superlu_dist NAMES superlu_dist
            HINTS ${DSUPERLU_ROOT} ${SUPERLU_DIST_ROOT} ${DSUPERLU_DIR} ${SUPERLU_DIST_DIR}
            PATH_SUFFIXES lib lib64)
        if(TPL_DSUPERLU_INCLUDE_DIRS AND _hypredrv_external_superlu_dist)
            set(TPL_DSUPERLU_LIBRARIES "${_hypredrv_external_superlu_dist}")
            find_package(BLAS REQUIRED)
            list(APPEND TPL_DSUPERLU_LIBRARIES ${BLAS_LIBRARIES})
            set(SUPERLU_DIST_FOUND TRUE)
        else()
            message(FATAL_ERROR "SuperLU_DIST was requested but was not found. Set TPL_DSUPERLU_INCLUDE_DIRS and TPL_DSUPERLU_LIBRARIES, provide a superlu_dist pkg-config package, or enable HYPREDRV_BUILD_DSUPERLU.")
        endif()
    endif()

    if(NOT SUPERLU_DIST_FOUND)
        message(STATUS
            "SuperLU_DIST not found. Fetching and building SuperLU_DIST from source (version: ${SUPERLU_DIST_VERSION})...")

        include(FetchContent)

        _hypredrv_seed_msmpi_library()
        find_package(MPI REQUIRED COMPONENTS C CXX)

        FetchContent_Declare(
            superlu_dist
            GIT_REPOSITORY https://github.com/xiaoyeli/superlu_dist.git
            GIT_TAG        ${SUPERLU_DIST_VERSION}
            GIT_SHALLOW    TRUE
            GIT_PROGRESS   TRUE
        )

        set(FETCHCONTENT_QUIET OFF)

        # Default to the small CPU-only build HYPRE's DSUPERLU path needs, while
        # preserving explicit user cache values such as -DTPL_ENABLE_PARMETISLIB=ON.
        _hypredrv_set_cache_bool_default(enable_doc OFF
            "Build SuperLU_DIST documentation")
        _hypredrv_set_cache_bool_default(enable_single OFF
            "Build SuperLU_DIST single precision library")
        _hypredrv_set_cache_bool_default(enable_double ON
            "Build SuperLU_DIST double precision library")
        _hypredrv_set_cache_bool_default(enable_complex16 OFF
            "Build SuperLU_DIST complex16 precision library")
        _hypredrv_set_cache_bool_default(enable_tests OFF
            "Build SuperLU_DIST tests")
        _hypredrv_set_cache_bool_default(enable_examples OFF
            "Build SuperLU_DIST examples")
        _hypredrv_set_cache_bool_default(enable_python OFF
            "Build SuperLU_DIST Python interface")
        _hypredrv_set_cache_bool_default(enable_openmp OFF
            "Build SuperLU_DIST with OpenMP support")
        _hypredrv_set_cache_bool_default(XSDK_ENABLE_Fortran OFF
            "Build SuperLU_DIST Fortran interface")
        _hypredrv_set_cache_bool_default(TPL_ENABLE_PARMETISLIB OFF
            "Enable SuperLU_DIST ParMETIS support")
        _hypredrv_set_cache_bool_default(TPL_ENABLE_COMBBLASLIB OFF
            "Enable SuperLU_DIST CombBLAS support")
        _hypredrv_set_cache_bool_default(TPL_ENABLE_COLAMDLIB OFF
            "Enable SuperLU_DIST COLAMD support")
        _hypredrv_set_cache_bool_default(TPL_ENABLE_LAPACKLIB OFF
            "Enable SuperLU_DIST LAPACK support")
        if(HYPREDRV_ENABLE_CUDA)
            set(TPL_ENABLE_CUDALIB ON CACHE BOOL
                "Enable SuperLU_DIST CUDA support" FORCE)
        else()
            _hypredrv_set_cache_bool_default(TPL_ENABLE_CUDALIB OFF
                "Enable SuperLU_DIST CUDA support")
        endif()
        if(HYPREDRV_ENABLE_HIP)
            set(TPL_ENABLE_HIPLIB ON CACHE BOOL
                "Enable SuperLU_DIST HIP support" FORCE)
        else()
            _hypredrv_set_cache_bool_default(TPL_ENABLE_HIPLIB OFF
                "Enable SuperLU_DIST HIP support")
        endif()
        if(HYPREDRV_ENABLE_SYCL)
            message(STATUS
                "SuperLU_DIST ${SUPERLU_DIST_VERSION} has no SYCL backend; "
                "building its CPU implementation for SYCL-enabled HYPRE")
        endif()
        _hypredrv_set_cache_bool_default(TPL_ENABLE_NVSHMEM OFF
            "Enable SuperLU_DIST NVSHMEM support")
        _hypredrv_set_cache_bool_default(TPL_ENABLE_ROCSHMEM OFF
            "Enable SuperLU_DIST ROCSHMEM support")
        _hypredrv_set_cache_bool_default(TPL_ENABLE_MAGMALIB OFF
            "Enable SuperLU_DIST MAGMA support")
        if(TPL_BLAS_LIBRARIES)
            _hypredrv_set_cache_bool_default(TPL_ENABLE_INTERNAL_BLASLIB OFF
                "Build SuperLU_DIST internal BLAS")
        else()
            _hypredrv_set_cache_bool_default(TPL_ENABLE_INTERNAL_BLASLIB ON
                "Build SuperLU_DIST internal BLAS")
        endif()
        if(NOT enable_double)
            message(WARNING
                "HYPRE_ENABLE_DSUPERLU=ON needs SuperLU_DIST double-precision "
                "support, but enable_double=OFF is set in the CMake cache")
        endif()

        _hypredrv_set_common_output_directories()

        set(_hypredrv_superlu_dist_static_build OFF)
        if(NOT BUILD_SHARED_LIBS)
            set(_hypredrv_superlu_dist_static_build ON)
        endif()
        message(STATUS
            "  Using inherited BUILD_SHARED_LIBS=${BUILD_SHARED_LIBS} for SuperLU_DIST build")

        message(STATUS "Fetching SuperLU_DIST from GitHub (branch/tag: ${SUPERLU_DIST_VERSION})...")
        message(STATUS "  Repository: https://github.com/xiaoyeli/superlu_dist.git")

        FetchContent_MakeAvailable(superlu_dist)

        if(TARGET superlu_dist)
            set_target_properties(superlu_dist PROPERTIES EXCLUDE_FROM_ALL FALSE)
            target_include_directories(superlu_dist PUBLIC
                $<BUILD_INTERFACE:${superlu_dist_SOURCE_DIR}/SRC/include>
                $<BUILD_INTERFACE:${superlu_dist_SOURCE_DIR}/SRC>
                $<BUILD_INTERFACE:${superlu_dist_SOURCE_DIR}/SRC/cuda>
                $<BUILD_INTERFACE:${superlu_dist_SOURCE_DIR}/SRC/hip>
                $<BUILD_INTERFACE:${superlu_dist_BINARY_DIR}/SRC>)
        endif()
        if(TARGET superlu_dist-static)
            target_include_directories(superlu_dist-static PUBLIC
                $<BUILD_INTERFACE:${superlu_dist_SOURCE_DIR}/SRC/include>
                $<BUILD_INTERFACE:${superlu_dist_SOURCE_DIR}/SRC>
                $<BUILD_INTERFACE:${superlu_dist_SOURCE_DIR}/SRC/cuda>
                $<BUILD_INTERFACE:${superlu_dist_SOURCE_DIR}/SRC/hip>
                $<BUILD_INTERFACE:${superlu_dist_BINARY_DIR}/SRC>)
        endif()

        if(_hypredrv_superlu_dist_static_build AND TARGET superlu_dist)
            get_target_property(_hypredrv_superlu_dist_target_type
                                superlu_dist TYPE)
            if(NOT _hypredrv_superlu_dist_target_type STREQUAL
                   "STATIC_LIBRARY")
                message(FATAL_ERROR
                    "The bundled HYPRE build is static, but SuperLU_DIST "
                    "target superlu_dist is ${_hypredrv_superlu_dist_target_type}")
            endif()
            message(STATUS
                "  Verified bundled SuperLU_DIST target is static")
        endif()

        # HYPRE needs concrete library paths in TPL_DSUPERLU_LIBRARIES. These paths
        # assume the project's single-config, unified output directories.
        if(NOT _hypredrv_superlu_dist_static_build)
            set(SUPERLU_DIST_LIBRARY_FILE
                "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${CMAKE_SHARED_LIBRARY_PREFIX}superlu_dist${CMAKE_SHARED_LIBRARY_SUFFIX}")
        else()
            set(SUPERLU_DIST_LIBRARY_FILE
                "${CMAKE_ARCHIVE_OUTPUT_DIRECTORY}/${CMAKE_STATIC_LIBRARY_PREFIX}superlu_dist${CMAKE_STATIC_LIBRARY_SUFFIX}")
        endif()

        set(_hypredrv_dsuperlu_libraries ${SUPERLU_DIST_LIBRARY_FILE})
        if(TPL_ENABLE_INTERNAL_BLASLIB)
            if(NOT _hypredrv_superlu_dist_static_build)
                list(APPEND _hypredrv_dsuperlu_libraries
                    "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${CMAKE_SHARED_LIBRARY_PREFIX}blas${CMAKE_SHARED_LIBRARY_SUFFIX}")
            else()
                list(APPEND _hypredrv_dsuperlu_libraries
                    "${CMAKE_ARCHIVE_OUTPUT_DIRECTORY}/${CMAKE_STATIC_LIBRARY_PREFIX}blas${CMAKE_STATIC_LIBRARY_SUFFIX}")
            endif()
        endif()
        if(MPI_CXX_LIBRARIES)
            list(APPEND _hypredrv_dsuperlu_libraries ${MPI_CXX_LIBRARIES})
        endif()
        if(TARGET OpenMP::OpenMP_C)
            list(APPEND _hypredrv_dsuperlu_libraries OpenMP::OpenMP_C)
        endif()

        set(TPL_DSUPERLU_LIBRARIES ${_hypredrv_dsuperlu_libraries}
            CACHE STRING "SuperLU_DIST libraries for HYPRE" FORCE)
        set(TPL_DSUPERLU_INCLUDE_DIRS "${superlu_dist_SOURCE_DIR}/SRC/include"
            CACHE PATH "SuperLU_DIST include directories for HYPRE" FORCE)

        set(HYPREDRV_DSUPERLU_BUNDLED ON CACHE INTERNAL
            "SuperLU_DIST is being built as part of this project" FORCE)
        # HYPRE's own HYPRE_BUILD_DSUPERLU downloads and links a second
        # SuperLU_DIST release; this project supplies it through TPL_DSUPERLU_*.
        set(HYPRE_BUILD_DSUPERLU OFF CACHE BOOL
            "Automatically download, build, and install SuperLU_DIST before hypre" FORCE)
        set(DSUPERLU_INCLUDE_DIR_FOR_HYPRE "${superlu_dist_SOURCE_DIR}/SRC/include"
            CACHE INTERNAL "SuperLU_DIST include directory for manual addition to HYPRE" FORCE)
        set(SUPERLU_DIST_FOUND TRUE)

        message(STATUS "  Setting TPL_DSUPERLU_INCLUDE_DIRS: ${TPL_DSUPERLU_INCLUDE_DIRS}")
        message(STATUS "  Setting TPL_DSUPERLU_LIBRARIES: ${TPL_DSUPERLU_LIBRARIES}")
        message(STATUS "SuperLU_DIST configured and ready (built via FetchContent)")
        unset(_hypredrv_dsuperlu_libraries)
        unset(_hypredrv_superlu_dist_static_build)
        unset(_hypredrv_superlu_dist_target_type)
    endif()
endif()

include(${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_DirectDeps.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_MUMPS.cmake)

############################################################
# Find and configure HYPRE
############################################################
# Intentionally default to master for development-only HYPRE APIs and MGR options.
# Keep master as the default; callers can pin a release with -DHYPRE_VERSION=<tag>.
set(HYPRE_VERSION "master" CACHE STRING "HYPRE version/branch/tag to fetch (e.g., master, v3.2.0)")

if(HYPRE_ENABLE_MIXEDINT AND HYPRE_ENABLE_BIGINT)
    message(FATAL_ERROR "HYPRE_ENABLE_MIXEDINT and HYPRE_ENABLE_BIGINT are mutually exclusive")
endif()

# Allow users to point to an autotools build by providing include/lib paths.
# This bypasses find_package(CONFIG) which only works with CMake installs.
if(NOT TARGET HYPRE::HYPRE AND DEFINED HYPRE_INCLUDE_DIRS AND
   (DEFINED HYPRE_LIBRARIES OR DEFINED HYPRE_LIBRARY))
    if(DEFINED HYPRE_LIBRARIES)
        set(_hypre_libs "${HYPRE_LIBRARIES}")
    else()
        set(_hypre_libs "${HYPRE_LIBRARY}")
    endif()

    message(STATUS "Using user-provided HYPRE include/lib paths (autotools or custom install)")
    add_library(HYPRE::HYPRE INTERFACE IMPORTED)
    set_target_properties(HYPRE::HYPRE PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${HYPRE_INCLUDE_DIRS}"
        INTERFACE_LINK_LIBRARIES "${_hypre_libs}"
    )
    set(HYPREDRV_HYPRE_USER_PROVIDED TRUE)
    set(HYPRE_FOUND TRUE)
endif()

# First, try to find HYPRE via find_package
if(NOT HYPRE_FOUND)
    # On reconfigure, a bundled HYPRE may now exist in our install prefix.
    # Keep using its build target unless the caller selects a package explicitly.
    set(_hypredrv_saved_ignore_prefixes "${CMAKE_IGNORE_PREFIX_PATH}")
    if(HYPRE_BINARY_DIR AND NOT HYPRE_DIR AND NOT CMAKE_INSTALL_PREFIX IN_LIST CMAKE_PREFIX_PATH)
        list(APPEND CMAKE_IGNORE_PREFIX_PATH "${CMAKE_INSTALL_PREFIX}")
    endif()
    find_package(HYPRE CONFIG QUIET)
    set(CMAKE_IGNORE_PREFIX_PATH "${_hypredrv_saved_ignore_prefixes}")
    unset(_hypredrv_saved_ignore_prefixes)
endif()

# hypredrive uses MPI communicators and collectives directly, including in its
# public C API. A sequential HYPRE supplies a different communicator ABI.
if(NOT HYPREDRV_HYPRE_USER_PROVIDED AND DEFINED HYPRE_ENABLE_MPI AND NOT HYPRE_ENABLE_MPI)
    message(FATAL_ERROR "hypredrive requires an MPI-enabled HYPRE; configure HYPRE with MPI support")
endif()

if(NOT HYPRE_FOUND)
    if(HYPRE_VERSION MATCHES "^v?([0-9]+)\\.([0-9]+)\\.([0-9]+)")
        math(EXPR _requested_release
            "${CMAKE_MATCH_1} * 10000 + ${CMAKE_MATCH_2} * 100 + ${CMAKE_MATCH_3}")
        if(_requested_release LESS 22000)
            message(FATAL_ERROR "hypredrive requires hypre >= 2.20.0")
        endif()
    endif()
    # HYPRE not found via find_package - automatically fetch and build
    message(STATUS "HYPRE not found. Fetching and building HYPRE from source (version: ${HYPRE_VERSION})...")

    include(FetchContent)

    # Check for MPI (required by HYPRE)
    _hypredrv_seed_msmpi_library()
    find_package(MPI REQUIRED COMPONENTS C)

    # Decide whether to use autotools (hypre < 3.0.0) or CMake build
    set(_hypre_use_autotools FALSE)
    if(HYPRE_VERSION MATCHES "^v?([0-9]+)\\.([0-9]+)\\.([0-9]+)")
        set(_hypre_major "${CMAKE_MATCH_1}")
        if(_hypre_major LESS 3)
            set(_hypre_use_autotools TRUE)
        endif()
    endif()

    # Auto-fetched GPU builds use Umpire by default unless the user points to
    # an external Umpire or explicitly disables Umpire. Preserve explicit
    # HYPRE_BUILD_UMPIRE settings.
    if(NOT _hypre_use_autotools AND (HYPRE_ENABLE_CUDA OR HYPRE_ENABLE_HIP) AND
       NOT umpire_ROOT AND NOT umpire_DIR AND
       NOT (DEFINED CACHE{HYPRE_ENABLE_UMPIRE} AND NOT HYPRE_ENABLE_UMPIRE))
        _hypredrv_set_cache_bool_default(HYPRE_BUILD_UMPIRE ON
            "Automatically download and build Umpire for HYPRE")
    endif()

    set(_hypre_git_shallow TRUE)
    if(NOT HYPRE_VERSION MATCHES "^v?([0-9]+)\\.([0-9]+)\\.([0-9]+)$")
        # HYPRE's CMake computes HYPRE_DEVELOP_NUMBER from git tag distance. A shallow
        # clone on moving refs (master/main/develop or arbitrary branches/commits) may
        # not have enough history/tags for `git describe`, which drops DEVELOP_NUMBER
        # from generated HYPRE_config.h and breaks hypredrive feature/version probes.
        set(_hypre_git_shallow FALSE)
    endif()

    FetchContent_Declare(
        hypre
        GIT_REPOSITORY https://github.com/hypre-space/hypre.git
        GIT_TAG        ${HYPRE_VERSION}
        GIT_SHALLOW    ${_hypre_git_shallow}
        GIT_PROGRESS   TRUE
        # SOURCE_SUBDIR removed - we'll add it manually after patching
    )

    # Enable verbose output for FetchContent to show progress
    set(FETCHCONTENT_QUIET OFF)

    if(_hypre_use_autotools)
        message(STATUS "HYPRE version < 3.0.0 detected - building with autotools.")

        if(HYPRE_VERSION MATCHES "^v?([0-9]+)\\.([0-9]+)\\.([0-9]+)")
            math(EXPR _hypre_release_number
                 "${CMAKE_MATCH_1}*10000 + ${CMAKE_MATCH_2}*100 + ${CMAKE_MATCH_3}")
            if(NOT HYPREDRV_HYPRE_RELEASE_NUMBER)
                set(HYPREDRV_HYPRE_RELEASE_NUMBER "${_hypre_release_number}")
                add_compile_definitions(HYPREDRV_HYPRE_RELEASE_NUMBER=${HYPREDRV_HYPRE_RELEASE_NUMBER})
            endif()
            if(NOT HYPREDRV_HYPRE_DEVELOP_NUMBER)
                set(HYPREDRV_HYPRE_DEVELOP_NUMBER 0)
                add_compile_definitions(HYPREDRV_HYPRE_DEVELOP_NUMBER=0)
            endif()
            if(NOT HYPREDRV_HYPRE_RELEASE_VERSION)
                set(HYPREDRV_HYPRE_RELEASE_VERSION
                    "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")
                add_compile_definitions(
                    HYPREDRV_HYPRE_RELEASE_VERSION=\"${HYPREDRV_HYPRE_RELEASE_VERSION}\")
            endif()
        endif()

        FetchContent_GetProperties(hypre)
        if(NOT hypre_POPULATED)
            FetchContent_Populate(hypre)
        endif()
        _hypredrv_report_fetched_ref(HYPRE HYPRE_VERSION "${hypre_SOURCE_DIR}")
        _hypredrv_patch_hypre_mgr_col_lumped_bcf_leak("${hypre_SOURCE_DIR}")

        include(ExternalProject)

        string(REPLACE "/" "_" _hypre_version_tag "${HYPRE_VERSION}")
        set(_hypre_autotools_prefix "${CMAKE_BINARY_DIR}/hypre-autotools-${_hypre_version_tag}")
        set(_hypre_autotools_src "${hypre_SOURCE_DIR}/src")
        # Match typical CMake build-type flags for autotools builds.
        set(_hypre_autotools_cflags "${CMAKE_C_FLAGS}")
        set(_hypre_autotools_ldflags "${CMAKE_EXE_LINKER_FLAGS}")
        if(CMAKE_BUILD_TYPE STREQUAL "Debug")
            set(_hypre_autotools_cflags "${_hypre_autotools_cflags} -O0 -g")
        elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
            set(_hypre_autotools_cflags "${_hypre_autotools_cflags} -O2 -g")
        else()
            set(_hypre_autotools_cflags "${_hypre_autotools_cflags} -O3 -DNDEBUG")
        endif()
        if((BUILD_SHARED_LIBS OR HYPREDRV_ENABLE_PYTHON OR HYPREDRV_ENABLE_MATLAB OR
            HYPREDRV_ENABLE_FORTRAN OR HYPREDRV_ENABLE_JULIA) AND
           NOT _hypre_autotools_cflags MATCHES "(^| )-fPIC($| )")
            set(_hypre_autotools_cflags "${_hypre_autotools_cflags} -fPIC")
            message(STATUS "Building auto-fetched HYPRE autotools static library with -fPIC for shared consumers")
        endif()
        if(HYPREDRV_INSTRUMENTATION_COMPILE_FLAGS)
            string(JOIN " " _hypre_instrumentation_cflags ${HYPREDRV_INSTRUMENTATION_COMPILE_FLAGS})
            set(_hypre_autotools_cflags "${_hypre_autotools_cflags} ${_hypre_instrumentation_cflags}")
        endif()
        if(HYPREDRV_INSTRUMENTATION_LINK_FLAGS)
            string(JOIN " " _hypre_instrumentation_ldflags ${HYPREDRV_INSTRUMENTATION_LINK_FLAGS})
            set(_hypre_autotools_ldflags "${_hypre_autotools_ldflags} ${_hypre_instrumentation_ldflags}")
        endif()

        set(_hypre_autotools_configure_extra "")
        if(CMAKE_C17_EXTENSION_COMPILE_OPTION MATCHES "^-std=")
            # Legacy HYPRE uses pre-C23 declarations with unspecified parameters.
            list(APPEND _hypre_autotools_configure_extra
                "--with-extra-CFLAGS=${CMAKE_C17_EXTENSION_COMPILE_OPTION}")
        endif()
        if(HYPRE_ENABLE_SINGLE AND HYPRE_ENABLE_LONG_DOUBLE)
            message(FATAL_ERROR "Select only one fixed precision for HYPRE")
        elseif(HYPRE_ENABLE_SINGLE)
            list(APPEND _hypre_autotools_configure_extra --enable-single)
        elseif(HYPRE_ENABLE_LONG_DOUBLE)
            list(APPEND _hypre_autotools_configure_extra --enable-longdouble)
        endif()
        if(HYPRE_ENABLE_BIGINT)
            list(APPEND _hypre_autotools_configure_extra --enable-bigint)
        elseif(HYPRE_ENABLE_MIXEDINT)
            if(DEFINED _hypre_release_number AND _hypre_release_number GREATER_EQUAL 22000)
                list(APPEND _hypre_autotools_configure_extra --enable-mixedint)
            else()
                list(APPEND _hypre_autotools_configure_extra --disable-mixedint)
                message(WARNING "HYPRE_ENABLE_MIXEDINT=ON but ${HYPRE_VERSION} does not support mixedint; forcing --disable-mixedint.")
            endif()
        endif()
        if(HYPREDRV_ENABLE_CALIPER)
            if(TPL_CALIPER_INCLUDE_DIRS AND TPL_CALIPER_LIBRARIES)
                list(APPEND _hypre_autotools_configure_extra
                    --with-caliper
                    --with-caliper-include=${TPL_CALIPER_INCLUDE_DIRS}
                    --with-caliper-lib=${TPL_CALIPER_LIBRARIES}
                )
            elseif(CALIPER_INCLUDE_DIR AND CALIPER_LIBRARY)
                list(APPEND _hypre_autotools_configure_extra
                    --with-caliper
                    --with-caliper-include=${CALIPER_INCLUDE_DIR}
                    --with-caliper-lib=${CALIPER_LIBRARY}
                )
            else()
                message(WARNING "HYPREDRV_ENABLE_CALIPER=ON but Caliper include/lib not found for hypre autotools build.")
            endif()
        endif()

        if(HYPRE_ENABLE_CUDA OR CMAKE_CUDA_ARCHITECTURES OR CUDA_ROOT OR CUDA_TOOLKIT_ROOT_DIR OR CUDAToolkit_ROOT)
            list(APPEND _hypre_autotools_configure_extra --with-cuda)
            if(CUDA_ROOT)
                list(APPEND _hypre_autotools_configure_extra --with-cuda-home=${CUDA_ROOT})
            elseif(CUDA_TOOLKIT_ROOT_DIR)
                list(APPEND _hypre_autotools_configure_extra --with-cuda-home=${CUDA_TOOLKIT_ROOT_DIR})
            elseif(CUDAToolkit_ROOT)
                list(APPEND _hypre_autotools_configure_extra --with-cuda-home=${CUDAToolkit_ROOT})
            endif()
            if(CMAKE_CUDA_ARCHITECTURES)
                string(REPLACE ";" "," _hypre_cuda_arch "${CMAKE_CUDA_ARCHITECTURES}")
                list(APPEND _hypre_autotools_configure_extra --with-gpu-arch=${_hypre_cuda_arch})
            endif()
        endif()

        if(HYPRE_ENABLE_HIP OR CMAKE_HIP_ARCHITECTURES OR HIP_ROOT OR ROCM_ROOT OR ROCM_PATH)
            list(APPEND _hypre_autotools_configure_extra --with-hip)
            list(APPEND _hypre_autotools_configure_extra --with-MPI-include=${MPI_C_INCLUDE_DIRS})
            if(HIP_ROOT)
                list(APPEND _hypre_autotools_configure_extra ROCM_PATH=${HIP_ROOT})
            elseif(ROCM_ROOT)
                list(APPEND _hypre_autotools_configure_extra ROCM_PATH=${ROCM_ROOT})
            elseif(ROCM_PATH)
                list(APPEND _hypre_autotools_configure_extra ROCM_PATH=${ROCM_PATH})
            endif()
            if(CMAKE_HIP_ARCHITECTURES)
                string(REPLACE ";" "," _hypre_hip_arch "${CMAKE_HIP_ARCHITECTURES}")
                list(APPEND _hypre_autotools_configure_extra --with-gpu-arch=${_hypre_hip_arch})
            endif()
        endif()

        find_program(_hypre_autotools_make_program NAMES gmake make REQUIRED)

        # hypre's configure archives with `ar -rcu` from PATH unless AR is set.
        # On Apple, pass the archiver hypredrv_check_toolchain() validated so a
        # GNU ar ahead on PATH cannot write an archive Apple's linker rejects.
        set(_hypre_autotools_tool_env "")
        if(APPLE AND CMAKE_AR)
            list(APPEND _hypre_autotools_tool_env "AR=${CMAKE_AR} -rcu")
            if(CMAKE_RANLIB)
                list(APPEND _hypre_autotools_tool_env "RANLIB=${CMAKE_RANLIB}")
            endif()
        endif()

        ExternalProject_Add(hypre_autotools
            SOURCE_DIR ${_hypre_autotools_src}
            CONFIGURE_COMMAND ${CMAKE_COMMAND} -E env
                CC=${MPI_C_COMPILER}
                CFLAGS=${_hypre_autotools_cflags}
                LDFLAGS=${_hypre_autotools_ldflags}
                ${_hypre_autotools_tool_env}
                ${_hypre_autotools_src}/configure --prefix=${_hypre_autotools_prefix}
                ${_hypre_autotools_configure_extra}
            BUILD_COMMAND ${CMAKE_COMMAND} -E chdir ${_hypre_autotools_src} ${_hypre_autotools_make_program}
            BUILD_BYPRODUCTS "${_hypre_autotools_prefix}/lib/libHYPRE.a"
            INSTALL_COMMAND ${CMAKE_COMMAND} -E chdir ${_hypre_autotools_src} ${_hypre_autotools_make_program} install
            BUILD_IN_SOURCE 1
        )

        # Ensure the install prefix directories exist at configure time for imported targets.
        file(MAKE_DIRECTORY "${_hypre_autotools_prefix}/include")
        file(MAKE_DIRECTORY "${_hypre_autotools_prefix}/lib")

        set(HYPRE_INCLUDE_DIRS "${_hypre_autotools_prefix}/include")
        set(HYPRE_LIBRARIES "${_hypre_autotools_prefix}/lib/libHYPRE.a")

        add_library(HYPRE::HYPRE INTERFACE IMPORTED)
        set_target_properties(HYPRE::HYPRE PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${HYPRE_INCLUDE_DIRS}"
            INTERFACE_LINK_LIBRARIES "${HYPRE_LIBRARIES}"
        )
        _hypredrv_link_mpi_interface(HYPRE::HYPRE)
        add_dependencies(HYPRE::HYPRE hypre_autotools)
        set(HYPREDRV_HYPRE_BUILD_DEPENDENCY hypre_autotools)

        set(HYPREDRV_HYPRE_USER_PROVIDED TRUE)
        set(HYPREDRV_HYPRE_AUTOTOOLS TRUE)
        set(HYPRE_FOUND TRUE)

        unset(_hypre_version_tag)
        unset(_hypre_autotools_tool_env)
        unset(_hypre_autotools_prefix)
        unset(_hypre_autotools_src)
        unset(_hypre_autotools_cflags)
        unset(_hypre_autotools_ldflags)
        unset(_hypre_autotools_configure_extra)
        unset(_hypre_autotools_make_program)
        unset(_hypre_instrumentation_cflags)
        unset(_hypre_instrumentation_ldflags)
        unset(_hypre_cuda_arch)
        unset(_hypre_hip_arch)
    else()
    # Generic CMake argument inheritance
    # Forward all relevant cache variables to HYPRE build, including TPLs (MAGMA, CUDA, etc.)
    message(STATUS "Inheriting CMake arguments to HYPRE build...")

    # Forward relevant cache variables for hypre sub-builds.
    _hypredrv_forward_hypre_cache_vars(_forwarded_count)

    # Ensure MPI compiler is used if CMAKE_C_COMPILER not explicitly set in cache
    get_property(_c_compiler_set CACHE CMAKE_C_COMPILER PROPERTY VALUE SET)
    if(NOT _c_compiler_set AND MPI_C_COMPILER)
        set(CMAKE_C_COMPILER ${MPI_C_COMPILER} CACHE FILEPATH "C compiler" FORCE)
    endif()

    # HYPRE's test drivers are not needed by default, but preserve an explicit
    # HYPRE_BUILD_TESTS setting so consumers can add native drivers such as
    # struct to the same FetchContent build tree.
    if(NOT DEFINED HYPRE_BUILD_TESTS)
        set(HYPRE_BUILD_TESTS OFF CACHE BOOL "Build HYPRE tests")
    else()
        message(STATUS
            "Preserving caller-provided HYPRE_BUILD_TESTS=${HYPRE_BUILD_TESTS}")
    endif()
    set(HYPRE_BUILD_EXAMPLES OFF CACHE BOOL "Build HYPRE examples" FORCE)
    if(HYPREDRV_ENABLE_PYTHON OR HYPREDRV_ENABLE_MATLAB OR HYPREDRV_ENABLE_FORTRAN OR HYPREDRV_ENABLE_JULIA)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON CACHE BOOL
            "Build position independent code for shared-library consumers" FORCE)
        message(STATUS "Language interface enabled: building auto-fetched HYPRE CMake target with position-independent code")
    endif()

    # Configure HYPRE to output libraries and headers in the same directories as main project
    # This ensures all libraries are in the same lib/ folder and headers in the same include/ folder
    _hypredrv_set_common_output_directories()

    if(_forwarded_count GREATER 0)
        message(STATUS "Forwarded ${_forwarded_count} CMake variables to HYPRE build")
    endif()

    # Fetch and configure HYPRE
    # We need to patch HYPRE's CMakeLists.txt before configuration, so we use
    # FetchContent_MakeAvailable to populate, then patch, then manually add subdirectory
    message(STATUS "Fetching HYPRE from GitHub (branch/tag: ${HYPRE_VERSION})...")
    message(STATUS "  Repository: https://github.com/hypre-space/hypre.git")

    # Use FetchContent_MakeAvailable to populate the source
    # Since SOURCE_SUBDIR was removed from FetchContent_Declare, it won't automatically
    # add the subdirectory, allowing us to patch first
    FetchContent_MakeAvailable(hypre)

    message(STATUS "HYPRE source fetched successfully")
    message(STATUS "  Source directory: ${hypre_SOURCE_DIR}")
    _hypredrv_report_fetched_ref(HYPRE HYPRE_VERSION "${hypre_SOURCE_DIR}")
    _hypredrv_patch_hypre_before_configuration("${hypre_SOURCE_DIR}")

    # Add HYPRE subdirectory manually (pointing to src subdirectory)
    # This is done after MakeAvailable and patching to allow patching before configuration
    if(NOT TARGET HYPRE::HYPRE)
        message(STATUS "Configuring HYPRE build...")
        message(STATUS "  Libraries will be built to: ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")

        # HYPRE's automatic Umpire path adds Umpire, CAMP, and fmt as nested
        # subprojects. Keep every library from that dependency stack static
        # unless the top-level build explicitly requests shared libraries.
        #
        # Set both the directory-scope and cache values: BLT-based subprojects
        # consult BUILD_SHARED_LIBS at several nesting levels, and a cache-only
        # update can be shadowed by a normal variable in a parent scope.
        set(_hypredrv_force_static_auto_umpire OFF)
        if(HYPRE_BUILD_UMPIRE AND NOT BUILD_SHARED_LIBS)
            set(_hypredrv_force_static_auto_umpire ON)
            set(BUILD_SHARED_LIBS OFF)
            set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)
            message(STATUS
                "  Automatic Umpire build: forcing Umpire, CAMP, and fmt libraries static")
        elseif(HYPRE_BUILD_UMPIRE)
            message(STATUS
                "  Automatic Umpire build: honoring explicit BUILD_SHARED_LIBS=ON")
        endif()

        set(_hypredrv_saved_install_prefix "${CMAKE_INSTALL_PREFIX}")
        add_subdirectory(${hypre_SOURCE_DIR}/src ${hypre_BINARY_DIR})
        if(HYPRE_ENABLE_SYCL AND TARGET HYPRE)
            foreach(_property IN ITEMS LINK_OPTIONS INTERFACE_LINK_OPTIONS)
                get_target_property(_options HYPRE ${_property})
                if(_options)
                    list(TRANSFORM _options REPLACE "^-fsycl-device-code-split=per_(source|kernel)$"
                         "-fsycl-device-code-split=${HYPREDRV_SYCL_DEVICE_CODE_SPLIT}")
                    set_property(TARGET HYPRE PROPERTY ${_property} "${_options}")
                endif()
            endforeach()
        endif()
        if(WIN32 AND BUILD_SHARED_LIBS AND TARGET HYPRE)
            set_target_properties(HYPRE PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
        elseif(APPLE AND BUILD_SHARED_LIBS AND TARGET HYPRE)
            set_target_properties(HYPRE PROPERTIES INSTALL_RPATH "@loader_path")
        endif()
        set(CMAKE_INSTALL_PREFIX "${_hypredrv_saved_install_prefix}" CACHE PATH
            "Install path prefix, prepended onto install directories." FORCE)
        unset(_hypredrv_saved_install_prefix)

        if(_hypredrv_force_static_auto_umpire)
            set(_hypredrv_umpire_library_types)
            foreach(_umpire_target IN ITEMS
                    umpire
                    umpire_resource
                    umpire_strategy
                    umpire_op
                    umpire_event
                    umpire_util
                    umpire_interface
                    camp
                    fmt)
                if(TARGET ${_umpire_target})
                    get_target_property(_umpire_target_type
                        ${_umpire_target} TYPE)
                    list(APPEND _hypredrv_umpire_library_types
                        "${_umpire_target}=${_umpire_target_type}")
                    if(_umpire_target_type STREQUAL "SHARED_LIBRARY" OR
                       _umpire_target_type STREQUAL "MODULE_LIBRARY")
                        message(FATAL_ERROR
                            "Automatic Umpire target ${_umpire_target} was "
                            "created as ${_umpire_target_type} even though "
                            "BUILD_SHARED_LIBS is not ON")
                    endif()
                endif()
            endforeach()
            if(_hypredrv_umpire_library_types)
                list(JOIN _hypredrv_umpire_library_types ", "
                    _hypredrv_umpire_library_types_text)
                message(STATUS
                    "  Automatic Umpire target types: "
                    "${_hypredrv_umpire_library_types_text}")
            endif()
            unset(_hypredrv_umpire_library_types)
            unset(_hypredrv_umpire_library_types_text)
            unset(_umpire_target_type)
        endif()
        unset(_hypredrv_force_static_auto_umpire)

        # Umpire's filesystem probe correctly falls back to POSIX when the
        # compiler lacks <filesystem>, but its bundled nlohmann JSON header
        # still enables std::filesystem whenever C++17 is selected. Tell that
        # header to use its C++14-compatible path in this configuration.
        if(TARGET umpire_tpl_json AND DEFINED UMPIRE_ENABLE_FILESYSTEM AND
           NOT UMPIRE_ENABLE_FILESYSTEM)
            target_compile_definitions(umpire_tpl_json INTERFACE JSON_HAS_CPP_14=1)
            # BLT copies dependency usage requirements when it creates object
            # libraries, so changing umpire_tpl_json afterward does not update
            # the already-created target that compiles Umpire's JSON users.
            if(TARGET umpire_event)
                target_compile_definitions(umpire_event PRIVATE JSON_HAS_CPP_14=1)
            endif()
            message(STATUS
                "  Umpire std::filesystem is unavailable; disabled JSON filesystem conversions")
        endif()

        if(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
            foreach(_umpire_target IN ITEMS
                    umpire
                    umpire_resource
                    umpire_strategy
                    umpire_op
                    umpire_event
                    umpire_util
                    umpire_interface)
                if(TARGET ${_umpire_target})
                    target_compile_options(${_umpire_target} PRIVATE
                        "$<$<COMPILE_LANGUAGE:CXX>:SHELL:--diag_suppress code_is_unreachable>")
                endif()
            endforeach()
            unset(_umpire_target)
            message(STATUS
                "  Suppressed NVHPC code_is_unreachable diagnostics for Umpire")
        endif()
    endif()

    # Remove Caliper include directory from HYPRE's INTERFACE_INCLUDE_DIRECTORIES and re-add with BUILD_INTERFACE
    # This avoids CMake errors about _deps paths in INTERFACE_INCLUDE_DIRECTORIES
    if(HYPRE_BUILD_CALIPER AND TARGET HYPRE AND CALIPER_INCLUDE_DIR_FOR_HYPRE)
        # Get current include directories
        get_target_property(HYPRE_INCLUDE_DIRS HYPRE INTERFACE_INCLUDE_DIRECTORIES)
        if(HYPRE_INCLUDE_DIRS)
            # Remove the _deps path if present
            list(REMOVE_ITEM HYPRE_INCLUDE_DIRS "${CALIPER_INCLUDE_DIR_FOR_HYPRE}")
            # Set the cleaned list
            set_target_properties(HYPRE PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${HYPRE_INCLUDE_DIRS}")
            # Re-add with BUILD_INTERFACE
            target_include_directories(HYPRE PUBLIC $<BUILD_INTERFACE:${CALIPER_INCLUDE_DIR_FOR_HYPRE}>)
            message(STATUS "  Fixed Caliper include directory in HYPRE target using BUILD_INTERFACE")
        endif()

        # Ensure HYPRE depends on Caliper target so it builds after Caliper
        # This is critical because HYPRE links against the Caliper library file
        if(TARGET caliper)
            add_dependencies(HYPRE caliper)
            message(STATUS "  Added dependency: HYPRE -> caliper")
        endif()
    endif()

    if(HYPREDRV_DSUPERLU_BUNDLED AND TARGET HYPRE)
        if(DSUPERLU_INCLUDE_DIR_FOR_HYPRE)
            get_target_property(HYPRE_INCLUDE_DIRS HYPRE INTERFACE_INCLUDE_DIRECTORIES)
            if(HYPRE_INCLUDE_DIRS)
                list(REMOVE_ITEM HYPRE_INCLUDE_DIRS "${DSUPERLU_INCLUDE_DIR_FOR_HYPRE}")
                set_target_properties(HYPRE PROPERTIES
                    INTERFACE_INCLUDE_DIRECTORIES "${HYPRE_INCLUDE_DIRS}")
                target_include_directories(HYPRE PUBLIC
                    $<BUILD_INTERFACE:${DSUPERLU_INCLUDE_DIR_FOR_HYPRE}>)
                message(STATUS "  Fixed SuperLU_DIST include directory in HYPRE target using BUILD_INTERFACE")
            endif()
        endif()

        if(TARGET superlu_dist)
            add_dependencies(HYPRE superlu_dist)
            message(STATUS "  Added dependency: HYPRE -> superlu_dist")
        endif()

        if(TPL_ENABLE_INTERNAL_BLASLIB AND TARGET blas)
            add_dependencies(HYPRE blas)
            message(STATUS "  Added dependency: HYPRE -> blas")
        endif()
    endif()

    # HYPRE records dependency roots/libdirs in HYPRE_DEPENDENCY_DIRS, but when
    # a TPL comes from an imported CMake package (for example Caliper via
    # find_package(CONFIG)), upstream HYPRE only exports the root hint and does
    # not automatically append the corresponding libdir to libHYPRE's install
    # RPATH. Recover those libdirs here so installed shared libraries continue
    # to resolve external TPLs from their original locations.
    if(BUILD_SHARED_LIBS AND TARGET HYPRE AND DEFINED HYPRE_DEPENDENCY_DIRS AND HYPRE_DEPENDENCY_DIRS)
        _hypredrv_append_runtime_dirs_from_dependency_roots(HYPRE ${HYPRE_DEPENDENCY_DIRS})
    endif()

    message(STATUS "HYPRE configured and ready")
    endif()
endif()

# Get HYPRE properties
if(TARGET HYPRE::HYPRE)
    _hypredrv_detect_hypre_sycl_usage()
    _hypredrv_detect_hypre_openmp_usage()
    _hypredrv_ensure_hypre_cuda_nvjitlink()
    get_target_property(HYPRE_INCLUDE_DIRS HYPRE::HYPRE INTERFACE_INCLUDE_DIRECTORIES)

    # HYPRE headers are external to this project. Preserve strict diagnostics
    # for our sources without promoting warnings in dependency inlines to errors.
    get_target_property(_hypredrv_hypre_target HYPRE::HYPRE ALIASED_TARGET)
    if(NOT _hypredrv_hypre_target)
        set(_hypredrv_hypre_target HYPRE::HYPRE)
    endif()
    if(HYPRE_INCLUDE_DIRS)
        set_property(TARGET ${_hypredrv_hypre_target} APPEND PROPERTY
            INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${HYPRE_INCLUDE_DIRS}")
    endif()
    unset(_hypredrv_hypre_target)

    # Try to get library location - handle both Release and Debug configurations.
    # For autotools/custom installs we only have INTERFACE_LINK_LIBRARIES, so
    # fall back to the user-provided variables for a clearer message.
    get_target_property(HYPRE_LIBRARY_FILE HYPRE::HYPRE IMPORTED_LOCATION)
    if(NOT HYPRE_LIBRARY_FILE)
        get_target_property(HYPRE_LIBRARY_FILE HYPRE::HYPRE IMPORTED_LOCATION_RELEASE)
    endif()
    if(NOT HYPRE_LIBRARY_FILE)
        get_target_property(HYPRE_LIBRARY_FILE HYPRE::HYPRE IMPORTED_LOCATION_RELWITHDEBINFO)
    endif()
    if(NOT HYPRE_LIBRARY_FILE)
        get_target_property(HYPRE_LIBRARY_FILE HYPRE::HYPRE IMPORTED_LOCATION_DEBUG)
    endif()
    if(NOT HYPRE_LIBRARY_FILE)
        if(DEFINED HYPRE_LIBRARIES)
            set(HYPRE_LIBRARY_FILE "${HYPRE_LIBRARIES}")
        elseif(DEFINED HYPRE_LIBRARY)
            set(HYPRE_LIBRARY_FILE "${HYPRE_LIBRARY}")
        else()
            set(HYPRE_LIBRARY_FILE "not found (using target)")
        endif()
    endif()

    # Check if HYPRE was built with Caliper support (for find_package case)
    # This is needed because HYPRE_ENABLE_CALIPER might not be set when HYPRE is found via find_package
    # Only check if HYPREDRV_ENABLE_CALIPER is not already explicitly set
    if(NOT DEFINED HYPREDRV_ENABLE_CALIPER)
        # Check if HYPRE links to Caliper
        get_target_property(HYPRE_LINK_LIBS HYPRE::HYPRE INTERFACE_LINK_LIBRARIES)
        set(HYPRE_HAS_CALIPER FALSE)

        if(HYPRE_LINK_LIBS)
            # Check if caliper is in the link libraries (could be caliper::caliper, caliper, or libcaliper)
            foreach(lib ${HYPRE_LINK_LIBS})
                if(lib MATCHES "caliper" OR lib STREQUAL "caliper::caliper" OR lib STREQUAL "caliper")
                    set(HYPRE_HAS_CALIPER TRUE)
                    break()
                endif()
            endforeach()
        endif()

        # Also check compile definitions for Caliper-related defines
        if(NOT HYPRE_HAS_CALIPER)
            get_target_property(HYPRE_COMPILE_DEFS HYPRE::HYPRE INTERFACE_COMPILE_DEFINITIONS)
            if(HYPRE_COMPILE_DEFS)
                foreach(def ${HYPRE_COMPILE_DEFS})
                    if(def MATCHES "HYPRE_USING_CALIPER" OR def MATCHES "CALIPER")
                        set(HYPRE_HAS_CALIPER TRUE)
                        break()
                    endif()
                endforeach()
            endif()
        endif()

        # If we detected Caliper support, enable HYPREDRV_ENABLE_CALIPER
        if(HYPRE_HAS_CALIPER)
            set(HYPREDRV_ENABLE_CALIPER ON CACHE BOOL "Enable Caliper instrumentation support" FORCE)
            message(STATUS "  Detected HYPRE was built with Caliper support - enabling HYPREDRV_ENABLE_CALIPER")
        endif()
    endif()

    message(STATUS "Found HYPRE:")
    message(STATUS "  include directories: ${HYPRE_INCLUDE_DIRS}")
    message(STATUS "  libraries: ${HYPRE_LIBRARY_FILE}")
    message(STATUS "  uses SYCL: ${HYPREDRV_HYPRE_USES_SYCL}")
    message(STATUS "  uses OpenMP: ${HYPREDRV_HYPRE_USE_OPENMP}")

    # Build a runtime library search path for CTest so executables can launch
    # when HYPRE's transitive shared-library dependencies (e.g., Caliper) are
    # not resolved through executable RUNPATH.
    # Prefer libraries produced by this build over same-named libraries in a
    # dependency/install prefix. This matters for coverage builds in particular:
    # loading a stale installed libHYPREDRV writes incompatible counters into
    # the active build tree and causes gcovr to discard entire source files.
    set(_hypredrv_test_runtime_lib_dirs "${CMAKE_BINARY_DIR}/lib")

    function(_hypredrv_collect_lib_dirs_from_items out_var)
        set(_dirs "")
        foreach(_item IN LISTS ARGN)
            if(NOT _item)
                continue()
            endif()

            if(TARGET "${_item}")
                get_target_property(_item_lib "${_item}" IMPORTED_LOCATION)
                if(NOT _item_lib)
                    get_target_property(_item_lib "${_item}" IMPORTED_LOCATION_RELEASE)
                endif()
                if(NOT _item_lib)
                    get_target_property(_item_lib "${_item}" IMPORTED_LOCATION_RELWITHDEBINFO)
                endif()
                if(NOT _item_lib)
                    get_target_property(_item_lib "${_item}" IMPORTED_LOCATION_DEBUG)
                endif()
                if(_item_lib AND EXISTS "${_item_lib}")
                    get_filename_component(_item_dir "${_item_lib}" DIRECTORY)
                    list(APPEND _dirs "${_item_dir}")
                endif()
                continue()
            endif()

            # Ignore generator expressions and plain library names.
            if(_item MATCHES "^\\$<" OR _item MATCHES "^[A-Za-z0-9_:+.-]+$")
                continue()
            endif()

            # Extract -L<dir> entries from interface link options/libraries.
            if(_item MATCHES "^-L(.+)$")
                set(_candidate_dir "${CMAKE_MATCH_1}")
                if(IS_DIRECTORY "${_candidate_dir}")
                    list(APPEND _dirs "${_candidate_dir}")
                endif()
                continue()
            endif()

            if(IS_ABSOLUTE "${_item}" AND EXISTS "${_item}")
                get_filename_component(_item_dir "${_item}" DIRECTORY)
                list(APPEND _dirs "${_item_dir}")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _dirs)
        set(${out_var} "${_dirs}" PARENT_SCOPE)
    endfunction()

    _hypredrv_collect_lib_dirs_from_items(_hypredrv_hypre_lib_dirs ${HYPRE_LIBRARY_FILE})
    list(APPEND _hypredrv_test_runtime_lib_dirs ${_hypredrv_hypre_lib_dirs})
    if(IS_DIRECTORY "${CMAKE_BINARY_DIR}/_deps/hypre-build/lib")
        list(APPEND _hypredrv_test_runtime_lib_dirs
            "${CMAKE_BINARY_DIR}/_deps/hypre-build/lib")
    endif()
    get_target_property(_hypredrv_hypre_link_libs HYPRE::HYPRE INTERFACE_LINK_LIBRARIES)
    if(_hypredrv_hypre_link_libs)
        _hypredrv_collect_lib_dirs_from_items(_hypredrv_hypre_link_dirs ${_hypredrv_hypre_link_libs})
        list(APPEND _hypredrv_test_runtime_lib_dirs ${_hypredrv_hypre_link_dirs})
    endif()

    # HYPREConfig.cmake exports dependency roots (and sometimes lib dirs). When
    # pkg-config synthesized interface targets hide full library paths (e.g.,
    # "caliper"), use these hints to recover <prefix>/lib.
    if(DEFINED HYPRE_DEPENDENCY_DIRS AND HYPRE_DEPENDENCY_DIRS)
        foreach(_dep_dir IN LISTS HYPRE_DEPENDENCY_DIRS)
            if(NOT IS_DIRECTORY "${_dep_dir}")
                continue()
            endif()
            if(_dep_dir MATCHES "(/|^)lib64?$")
                list(APPEND _hypredrv_test_runtime_lib_dirs "${_dep_dir}")
            endif()
            if(IS_DIRECTORY "${_dep_dir}/lib")
                list(APPEND _hypredrv_test_runtime_lib_dirs "${_dep_dir}/lib")
            endif()
            if(IS_DIRECTORY "${_dep_dir}/lib64")
                list(APPEND _hypredrv_test_runtime_lib_dirs "${_dep_dir}/lib64")
            endif()
        endforeach()
    endif()

    if(DEFINED MPI_C_LIBRARIES AND MPI_C_LIBRARIES)
        _hypredrv_collect_lib_dirs_from_items(_hypredrv_mpi_link_dirs ${MPI_C_LIBRARIES})
        list(APPEND _hypredrv_test_runtime_lib_dirs ${_hypredrv_mpi_link_dirs})
    endif()

    list(REMOVE_DUPLICATES _hypredrv_test_runtime_lib_dirs)

    if(UNIX AND NOT APPLE AND _hypredrv_test_runtime_lib_dirs)
        string(JOIN ":" _hypredrv_ld_path ${_hypredrv_test_runtime_lib_dirs})
        set(HYPREDRV_TEST_RUNTIME_ENV_ASSIGNMENT
            "LD_LIBRARY_PATH=${_hypredrv_ld_path}:$ENV{LD_LIBRARY_PATH}"
            CACHE INTERNAL "CTest runtime library path environment assignment")
        message(STATUS "  test runtime env: ${HYPREDRV_TEST_RUNTIME_ENV_ASSIGNMENT}")
    elseif(APPLE AND _hypredrv_test_runtime_lib_dirs)
        string(JOIN ":" _hypredrv_dyld_path ${_hypredrv_test_runtime_lib_dirs})
        set(HYPREDRV_TEST_RUNTIME_ENV_ASSIGNMENT
            "DYLD_LIBRARY_PATH=${_hypredrv_dyld_path}:$ENV{DYLD_LIBRARY_PATH}"
            CACHE INTERNAL "CTest runtime library path environment assignment")
        message(STATUS "  test runtime env: ${HYPREDRV_TEST_RUNTIME_ENV_ASSIGNMENT}")
    else()
        set(HYPREDRV_TEST_RUNTIME_ENV_ASSIGNMENT "" CACHE INTERNAL
            "CTest runtime library path environment assignment")
    endif()

    # For autotools/custom HYPRE, read HYPRE_config.h to derive version info and MPI mode.
    if(HYPREDRV_HYPRE_USER_PROVIDED AND HYPRE_INCLUDE_DIRS AND NOT HYPREDRV_HYPRE_AUTOTOOLS)
        set(_hypre_config_found FALSE)
        foreach(_inc_dir IN LISTS HYPRE_INCLUDE_DIRS)
            if(EXISTS "${_inc_dir}/HYPRE_config.h")
                set(_hypre_config_found TRUE)
                file(READ "${_inc_dir}/HYPRE_config.h" _hypre_cfg)

                # Extract release number if available (2.21+), otherwise compute from release version.
                set(_hypre_rel_num "")
                set(_hypre_rel_ver "")
                set(_hypre_dev_num "")

                string(REGEX MATCH "#define[ \t]+HYPRE_RELEASE_NUMBER[ \t]+([0-9]+)" _hypre_rel_num_match "${_hypre_cfg}")
                if(_hypre_rel_num_match)
                    set(_hypre_rel_num "${CMAKE_MATCH_1}")
                endif()

                string(REGEX REPLACE ".*#define[ \t]+HYPRE_RELEASE_VERSION[ \t]+\"([0-9]+)\\.([0-9]+)\\.([0-9]+)\".*" "\\1;\\2;\\3" _hypre_rel_parts "${_hypre_cfg}")
                if(_hypre_rel_parts MATCHES ";")
                    list(GET _hypre_rel_parts 0 _hypre_rel_major)
                    list(GET _hypre_rel_parts 1 _hypre_rel_minor)
                    list(GET _hypre_rel_parts 2 _hypre_rel_patch)
                    set(_hypre_rel_ver "${_hypre_rel_major}.${_hypre_rel_minor}.${_hypre_rel_patch}")
                    if(NOT _hypre_rel_num)
                        math(EXPR _hypre_rel_num
                             "${_hypre_rel_major}*10000 + ${_hypre_rel_minor}*100 + ${_hypre_rel_patch}")
                    endif()
                endif()

                string(REGEX MATCH "#define[ \t]+HYPRE_DEVELOP_NUMBER[ \t]+([0-9]+)" _hypre_dev_num_match "${_hypre_cfg}")
                if(_hypre_dev_num_match)
                    set(_hypre_dev_num "${CMAKE_MATCH_1}")
                endif()

                if(_hypre_rel_num)
                    set(HYPREDRV_HYPRE_RELEASE_NUMBER "${_hypre_rel_num}")
                endif()
                if(_hypre_rel_ver)
                    set(HYPREDRV_HYPRE_RELEASE_VERSION "${_hypre_rel_ver}")
                endif()
                if(_hypre_dev_num)
                    set(HYPREDRV_HYPRE_DEVELOP_NUMBER "${_hypre_dev_num}")
                endif()

                if(HYPREDRV_HYPRE_RELEASE_NUMBER)
                    add_compile_definitions(HYPREDRV_HYPRE_RELEASE_NUMBER=${HYPREDRV_HYPRE_RELEASE_NUMBER})
                endif()
                if(HYPREDRV_HYPRE_DEVELOP_NUMBER)
                    add_compile_definitions(HYPREDRV_HYPRE_DEVELOP_NUMBER=${HYPREDRV_HYPRE_DEVELOP_NUMBER})
                endif()
                if(HYPREDRV_HYPRE_RELEASE_VERSION)
                    add_compile_definitions(HYPREDRV_HYPRE_RELEASE_VERSION=\"${HYPREDRV_HYPRE_RELEASE_VERSION}\")
                endif()

                string(REGEX MATCH "#define[ \t]+HYPRE_SEQUENTIAL" _hypre_seq "${_hypre_cfg}")
                if(_hypre_seq)
                    message(FATAL_ERROR "hypredrive requires an MPI-enabled HYPRE; configure HYPRE with MPI support")
                endif()
                find_package(MPI REQUIRED COMPONENTS C)
                _hypredrv_link_mpi_interface(HYPRE::HYPRE)
                break()
            endif()
        endforeach()
        if(NOT _hypre_config_found)
            message(WARNING "HYPRE_config.h not found in HYPRE_INCLUDE_DIRS; cannot determine MPI requirement or version")
        endif()
    endif()
else()
    message(FATAL_ERROR "HYPRE::HYPRE target not available")
endif()

############################################################
# Find and configure hwloc
############################################################
if(HYPREDRV_ENABLE_HWLOC)
    find_package(PkgConfig QUIET)
    if(PKG_CONFIG_FOUND AND PKG_CONFIG_HWLOC_FOUND) # Check if pkg-config found hwloc
        set(HWLOC_INCLUDE_DIR ${PKG_CONFIG_HWLOC_INCLUDE_DIRS})
        set(HWLOC_LIBRARY ${PKG_CONFIG_HWLOC_LIBRARIES})
        set(HWLOC_FOUND TRUE)
    else()
        find_path(HWLOC_INCLUDE_DIR hwloc.h
            PATHS /usr/include /usr/local/include
        )
        find_library(HWLOC_LIBRARY hwloc
            PATHS /usr/lib /usr/local/lib
        )
        if(HWLOC_INCLUDE_DIR AND HWLOC_LIBRARY)
            set(HWLOC_FOUND TRUE)
        else()
            set(HWLOC_FOUND FALSE)
        endif()
    endif()

    if(HWLOC_FOUND)
        set(HYPREDRV_HAVE_HWLOC 1 CACHE INTERNAL "Have hwloc")
        message(STATUS "Found hwloc:")
        message(STATUS "  include directories: ${HWLOC_INCLUDE_DIR}")
        message(STATUS "  libraries: ${HWLOC_LIBRARY}")
    else()
        message(WARNING "HYPREDRV_ENABLE_HWLOC is ON but hwloc was not found. Disabling hwloc support.")
        message(STATUS "hwloc not found, using basic system information.")
        set(HWLOC_FOUND FALSE)
    endif()
else()
    message(STATUS "hwloc support disabled (HYPREDRV_ENABLE_HWLOC=OFF)")
    set(HWLOC_FOUND FALSE)
endif()

############################################################
# Find and configure optional compression backends
############################################################
set(HYPREDRV_COMPRESSION_INCLUDE_DIRS "")
set(HYPREDRV_COMPRESSION_LIBRARIES "")
set(HYPREDRV_USING_ZLIB 0 CACHE INTERNAL "Compression backend zlib")
set(HYPREDRV_USING_ZSTD 0 CACHE INTERNAL "Compression backend zstd")
set(HYPREDRV_USING_LZ4 0 CACHE INTERNAL "Compression backend lz4")
set(HYPREDRV_USING_BLOSC 0 CACHE INTERNAL "Compression backend blosc")

if(HYPREDRV_ENABLE_COMPRESSION)
    message(STATUS "Compression support enabled: probing optional backends")

    # zlib via CMake package
    find_package(ZLIB QUIET)
    if(ZLIB_FOUND)
        list(APPEND HYPREDRV_COMPRESSION_LIBRARIES ZLIB::ZLIB)
        set(HYPREDRV_USING_ZLIB 1 CACHE INTERNAL "Compression backend zlib" FORCE)
        message(STATUS "  zlib: found")
    else()
        message(STATUS "  zlib: not found")
    endif()

    # zstd/lz4/blosc via pkg-config or fallback path/library lookup
    find_package(PkgConfig QUIET)

    # zstd
    set(_zstd_found FALSE)
    if(PKG_CONFIG_FOUND)
        pkg_check_modules(PC_ZSTD QUIET libzstd)
        if(PC_ZSTD_FOUND)
            set(_zstd_found TRUE)
            list(APPEND HYPREDRV_COMPRESSION_INCLUDE_DIRS ${PC_ZSTD_INCLUDE_DIRS})
            list(APPEND HYPREDRV_COMPRESSION_LIBRARIES ${PC_ZSTD_LINK_LIBRARIES})
        endif()
    endif()
    if(NOT _zstd_found)
        find_path(HYPREDRV_ZSTD_INCLUDE_DIR zstd.h)
        find_library(HYPREDRV_ZSTD_LIBRARY zstd)
        if(HYPREDRV_ZSTD_INCLUDE_DIR AND HYPREDRV_ZSTD_LIBRARY)
            set(_zstd_found TRUE)
            list(APPEND HYPREDRV_COMPRESSION_INCLUDE_DIRS ${HYPREDRV_ZSTD_INCLUDE_DIR})
            list(APPEND HYPREDRV_COMPRESSION_LIBRARIES ${HYPREDRV_ZSTD_LIBRARY})
        endif()
    endif()
    if(_zstd_found)
        set(HYPREDRV_USING_ZSTD 1 CACHE INTERNAL "Compression backend zstd" FORCE)
        message(STATUS "  zstd: found")
    else()
        message(STATUS "  zstd: not found")
    endif()

    # lz4
    set(_lz4_found FALSE)
    if(PKG_CONFIG_FOUND)
        pkg_check_modules(PC_LZ4 QUIET liblz4)
        if(PC_LZ4_FOUND)
            set(_lz4_found TRUE)
            list(APPEND HYPREDRV_COMPRESSION_INCLUDE_DIRS ${PC_LZ4_INCLUDE_DIRS})
            list(APPEND HYPREDRV_COMPRESSION_LIBRARIES ${PC_LZ4_LINK_LIBRARIES})
        endif()
    endif()
    if(NOT _lz4_found)
        find_path(HYPREDRV_LZ4_INCLUDE_DIR lz4.h)
        find_library(HYPREDRV_LZ4_LIBRARY lz4)
        if(HYPREDRV_LZ4_INCLUDE_DIR AND HYPREDRV_LZ4_LIBRARY)
            set(_lz4_found TRUE)
            list(APPEND HYPREDRV_COMPRESSION_INCLUDE_DIRS ${HYPREDRV_LZ4_INCLUDE_DIR})
            list(APPEND HYPREDRV_COMPRESSION_LIBRARIES ${HYPREDRV_LZ4_LIBRARY})
        endif()
    endif()
    if(_lz4_found)
        set(HYPREDRV_USING_LZ4 1 CACHE INTERNAL "Compression backend lz4" FORCE)
        message(STATUS "  lz4: found")
    else()
        message(STATUS "  lz4: not found")
    endif()

    # blosc
    set(_blosc_found FALSE)
    if(PKG_CONFIG_FOUND)
        pkg_check_modules(PC_BLOSC QUIET blosc)
        if(PC_BLOSC_FOUND)
            set(_blosc_found TRUE)
            list(APPEND HYPREDRV_COMPRESSION_INCLUDE_DIRS ${PC_BLOSC_INCLUDE_DIRS})
            list(APPEND HYPREDRV_COMPRESSION_LIBRARIES ${PC_BLOSC_LINK_LIBRARIES})
        endif()
    endif()
    if(NOT _blosc_found)
        find_path(HYPREDRV_BLOSC_INCLUDE_DIR blosc.h)
        find_library(HYPREDRV_BLOSC_LIBRARY NAMES blosc blosc2)
        if(HYPREDRV_BLOSC_INCLUDE_DIR AND HYPREDRV_BLOSC_LIBRARY)
            set(_blosc_found TRUE)
            list(APPEND HYPREDRV_COMPRESSION_INCLUDE_DIRS ${HYPREDRV_BLOSC_INCLUDE_DIR})
            list(APPEND HYPREDRV_COMPRESSION_LIBRARIES ${HYPREDRV_BLOSC_LIBRARY})
        endif()
    endif()
    if(_blosc_found)
        set(HYPREDRV_USING_BLOSC 1 CACHE INTERNAL "Compression backend blosc" FORCE)
        message(STATUS "  blosc: found")
    else()
        message(STATUS "  blosc: not found")
    endif()

    if(HYPREDRV_COMPRESSION_INCLUDE_DIRS)
        list(REMOVE_DUPLICATES HYPREDRV_COMPRESSION_INCLUDE_DIRS)
    endif()
    if(HYPREDRV_COMPRESSION_LIBRARIES)
        list(REMOVE_DUPLICATES HYPREDRV_COMPRESSION_LIBRARIES)
    endif()
else()
    message(STATUS "Compression support disabled (HYPREDRV_ENABLE_COMPRESSION=OFF)")
endif()

# MGR-PCD is in hypre since 3.2.1 (develop 12). Look for its declarations rather than
# the version, which shallow clones and earlier PCD branches do not report correctly.
set(HYPREDRV_HAVE_HYPRE_MGRPCD FALSE)
hypredrv_collect_hypre_include_dirs(_hypredrv_custom_api_includes INCLUDE_SOURCE_SUBDIRS)
foreach(_hypredrv_api_dir IN LISTS _hypredrv_custom_api_includes)
    if(EXISTS "${_hypredrv_api_dir}/HYPRE_parcsr_ls.h")
        if(NOT HYPREDRV_HAVE_HYPRE_MGRPCD)
            file(STRINGS "${_hypredrv_api_dir}/HYPRE_parcsr_ls.h"
                 _hypredrv_pcd_decl REGEX "HYPRE_MGRPCDSet[A-Za-z]+[ 	]*[(]")
            # PCD branches before the merge used an unsigned, additive correction.
            if(_hypredrv_pcd_decl MATCHES "HYPRE_MGRPCDSetOperators" AND
               _hypredrv_pcd_decl MATCHES "HYPRE_MGRPCDSetApSolver" AND
               _hypredrv_pcd_decl MATCHES "HYPRE_MGRPCDSetMpSolver" AND
               _hypredrv_pcd_decl MATCHES "HYPRE_MGRPCDSetApplyOrder" AND
               _hypredrv_pcd_decl MATCHES "HYPRE_MGRPCDSetMassInvType" AND
               _hypredrv_pcd_decl MATCHES "HYPRE_MGRPCDSetSchurSign")
                set(HYPREDRV_HAVE_HYPRE_MGRPCD TRUE)
            endif()
        endif()
        if(HYPREDRV_HAVE_HYPRE_MGRPCD)
            break()
        endif()
    endif()
endforeach()
message(STATUS "HYPRE MGR-PCD API available: ${HYPREDRV_HAVE_HYPRE_MGRPCD}")
