# Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: MIT

# Installation rules
include(${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_ExportHelpers.cmake)

install(FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
        "${CMAKE_CURRENT_SOURCE_DIR}/NOTICE"
        "${CMAKE_CURRENT_SOURCE_DIR}/COPYRIGHT"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/HYPREDRV)

function(_hypredrv_install_hypre_public_headers_from_target target)
    if(DEFINED hypre_SOURCE_DIR AND EXISTS "${hypre_SOURCE_DIR}/src/CMakeLists.txt")
        get_directory_property(_hypre_subproject_headers
                               DIRECTORY "${hypre_SOURCE_DIR}/src"
                               DEFINITION HYPRE_HEADERS)
        if(_hypre_subproject_headers)
            # HYPRE's own CMakeLists.txt installs HYPRE_HEADERS flat into
            # CMAKE_INSTALL_INCLUDEDIR; avoid walking the HYPRE source tree and
            # copying internal, test, or example directories.
            return()
        endif()
    endif()

    get_target_property(_hypre_include_dirs ${target} INTERFACE_INCLUDE_DIRECTORIES)
    if(NOT _hypre_include_dirs)
        return()
    endif()

    set(_hypre_installed_header_dirs "")
    foreach(_hypre_include_dir IN LISTS _hypre_include_dirs)
        if("${_hypre_include_dir}" MATCHES "^\\$<BUILD_INTERFACE:(.*)>$")
            set(_hypre_include_dir "${CMAKE_MATCH_1}")
        elseif("${_hypre_include_dir}" MATCHES "^\\$<")
            continue()
        endif()

        if(EXISTS "${_hypre_include_dir}/HYPRE.h")
            list(FIND _hypre_installed_header_dirs "${_hypre_include_dir}" _hypre_header_dir_index)
            if(_hypre_header_dir_index EQUAL -1)
                file(GLOB _hypre_top_headers
                     "${_hypre_include_dir}/*.h"
                     "${_hypre_include_dir}/*.hpp")
                if(_hypre_top_headers)
                    install(FILES ${_hypre_top_headers}
                            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
                endif()
                list(APPEND _hypre_installed_header_dirs "${_hypre_include_dir}")
            endif()
        endif()
    endforeach()
endfunction()

function(_hypredrv_target_links_mpi out_var target)
    set(_links_mpi FALSE)
    if(TARGET ${target})
        foreach(_link_property IN ITEMS LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
            get_target_property(_link_items ${target} ${_link_property})
            if(_link_items)
                foreach(_link_item IN LISTS _link_items)
                    if("${_link_item}" MATCHES "(^|[:>])MPI::MPI_C($|[>,])")
                        set(_links_mpi TRUE)
                    endif()
                endforeach()
            endif()
        endforeach()
    endif()
    set(${out_var} ${_links_mpi} PARENT_SCOPE)
endfunction()

# Optional lsseq pack/unpack driver (HYPREDRV_ENABLE_COMPRESSION)
set(_hypredrive_executables hypredrive-cli)
if(TARGET hypredrive-lsseq)
    list(APPEND _hypredrive_executables hypredrive-lsseq)
endif()

install(TARGETS ${_hypredrive_executables} HYPREDRV
        EXPORT HYPREDRVTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

if(TARGET HYPRE::HYPRE)
    get_target_property(_hypre_imported_for_install HYPRE::HYPRE IMPORTED)
    if(NOT _hypre_imported_for_install)
        get_target_property(_hypre_concrete_target HYPRE::HYPRE ALIASED_TARGET)
        if(NOT _hypre_concrete_target AND TARGET HYPRE)
            set(_hypre_concrete_target HYPRE)
        endif()
        if(_hypre_concrete_target)
            # FetchContent HYPRE may not install an export/config target into
            # the HYPREDRV prefix. HYPREDRVConfig.cmake therefore keeps captured
            # include/link metadata as the intentional fallback for consumers.
            install(TARGETS ${_hypre_concrete_target}
                    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
                    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
                    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
                    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
            _hypredrv_install_hypre_public_headers_from_target(${_hypre_concrete_target})
            if(DEFINED hypre_SOURCE_DIR AND EXISTS "${hypre_SOURCE_DIR}")
                set(_hypre_license_files "")
                foreach(_hypre_lic IN ITEMS LICENSE-MIT LICENSE-APACHE COPYRIGHT NOTICE)
                    if(EXISTS "${hypre_SOURCE_DIR}/${_hypre_lic}")
                        list(APPEND _hypre_license_files "${hypre_SOURCE_DIR}/${_hypre_lic}")
                    endif()
                endforeach()
                if(_hypre_license_files)
                    install(FILES ${_hypre_license_files}
                            DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/HYPRE)
                endif()
            endif()
        endif()
    endif()
endif()

# Create and install Config files
include(CMakePackageConfigHelpers)
include(${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_HypreABI.cmake)
configure_file("${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_HypreABI.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/HYPREDRV_HypreABI.cmake" COPYONLY)
hypredrv_get_mpi_abi(HYPREDRV_MPI_COMM_BYTES HYPREDRV_MPI_COMM_KIND HYPREDRV_MPI_FAMILY)

# The installed package must describe the ABI that produced libHYPREDRV,
# independently of the HYPRE package a later consumer discovers.
if(HYPREDRV_HYPRE_AUTOTOOLS)
    # Fetched Autotools HYPRE is configured at build time. Its scalar and index types are
    # fixed by the configure options in HYPREDRV_Deps.cmake.
    check_type_size("int" _hypredrv_sizeof_int LANGUAGE C)
    check_type_size("long long" _hypredrv_sizeof_long_long LANGUAGE C)
    if(HYPRE_ENABLE_SINGLE)
        check_type_size("float" _hypredrv_sizeof_float LANGUAGE C)
        set(HYPREDRV_HYPRE_REAL_BYTES "${_hypredrv_sizeof_float}")
    elseif(HYPRE_ENABLE_LONG_DOUBLE)
        check_type_size("long double" _hypredrv_sizeof_long_double LANGUAGE C)
        set(HYPREDRV_HYPRE_REAL_BYTES "${_hypredrv_sizeof_long_double}")
    else()
        check_type_size("double" _hypredrv_sizeof_double LANGUAGE C)
        set(HYPREDRV_HYPRE_REAL_BYTES "${_hypredrv_sizeof_double}")
    endif()
    set(HYPREDRV_HYPRE_INT_BYTES "${_hypredrv_sizeof_int}")
    set(HYPREDRV_HYPRE_BIGINT_BYTES "${_hypredrv_sizeof_int}")
    set(HYPREDRV_HYPRE_COMPLEX_BYTES "${HYPREDRV_HYPRE_REAL_BYTES}")
    if(HYPRE_ENABLE_BIGINT)
        set(HYPREDRV_HYPRE_INT_BYTES "${_hypredrv_sizeof_long_long}")
        set(HYPREDRV_HYPRE_BIGINT_BYTES "${_hypredrv_sizeof_long_long}")
    elseif(HYPRE_ENABLE_MIXEDINT AND HYPREDRV_HYPRE_RELEASE_NUMBER GREATER_EQUAL 22000)
        set(HYPREDRV_HYPRE_BIGINT_BYTES "${_hypredrv_sizeof_long_long}")
    endif()
    set(_hypredrv_abi_check "${CMAKE_CURRENT_BINARY_DIR}/HYPREDRV_hypre_abi_check.c")
    # Negative array sizes are the C99 spelling of a static assertion. The file is
    # only rewritten when its content changes, so a plain reconfigure does not
    # recompile libHYPREDRV.
    set(_hypredrv_abi_check_content "#include <HYPRE_utilities.h>\n")
    foreach(_hypredrv_abi_type IN ITEMS Int BigInt Real Complex)
        string(TOUPPER "${_hypredrv_abi_type}" _hypredrv_abi_upper)
        string(APPEND _hypredrv_abi_check_content
            "typedef char hypredrv_abi_hypre_${_hypredrv_abi_type}"
            "[sizeof(HYPRE_${_hypredrv_abi_type}) == ${HYPREDRV_HYPRE_${_hypredrv_abi_upper}_BYTES} ? 1 : -1];\n")
    endforeach()
    file(CONFIGURE OUTPUT "${_hypredrv_abi_check}"
        CONTENT "${_hypredrv_abi_check_content}" @ONLY NEWLINE_STYLE UNIX)
    target_sources(HYPREDRV PRIVATE "${_hypredrv_abi_check}")
else()
    hypredrv_get_hypre_abi_sizes(HYPREDRV_HYPRE_INT_BYTES HYPREDRV_HYPRE_BIGINT_BYTES
        HYPREDRV_HYPRE_REAL_BYTES HYPREDRV_HYPRE_COMPLEX_BYTES)
endif()
# Before 1.0, a minor release can change the public API and ABI.
if(PROJECT_VERSION_MAJOR EQUAL 0)
    set(_hypredrv_version_compatibility SameMinorVersion)
else()
    set(_hypredrv_version_compatibility SameMajorVersion)
endif()
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/HYPREDRVConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY ${_hypredrv_version_compatibility}
)

set(HYPREDRV_CONFIG_HYPRE_INCLUDE_DIRS "")
set(HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES "")
set(HYPREDRV_CONFIG_CALIPER_DIR "")
set(_hypredrv_build_hypre_include_dirs "")
set(_hypredrv_build_hypre_link_libraries "")
set(_hypredrv_build_caliper_dir "")
set(HYPREDRV_CONFIG_NEEDS_ZLIB OFF)
set(HYPREDRV_CONFIG_NEEDS_MPI OFF)
set(HYPREDRV_CONFIG_ENABLE_FORTRAN ${HYPREDRV_ENABLE_FORTRAN})
set(HYPREDRV_CONFIG_ENABLE_CXX ${HYPREDRV_ENABLE_CPP})
set(HYPREDRV_CONFIG_DSUPERLU_LIBRARIES "${HYPREDRV_DSUPERLU_INSTALL_LIBRARIES}")
set(HYPREDRV_CONFIG_MUMPS_LIBRARIES "${HYPREDRV_MUMPS_INSTALL_LIBRARIES}")

function(_hypredrv_make_package_relative_list out_var)
    set(_result "")
    foreach(_item IN LISTS ARGN)
        if("${_item}" MATCHES "^\\$<LINK_ONLY:(.*)>$")
            set(_inner "${CMAKE_MATCH_1}")
            _hypredrv_make_package_relative_list(_inner_result ${_inner})
            list(APPEND _result "$<LINK_ONLY:${_inner_result}>")
        elseif("${_item}" MATCHES "^\\$<.*>$")
            list(APPEND _result "${_item}")
        elseif(IS_ABSOLUTE "${_item}")
            file(RELATIVE_PATH _rel "${CMAKE_INSTALL_PREFIX}" "${_item}")
            if(NOT _rel MATCHES "^\\.\\.")
                list(APPEND _result "\${PACKAGE_PREFIX_DIR}/${_rel}")
            else()
                list(APPEND _result "${_item}")
            endif()
        else()
            list(APPEND _result "${_item}")
        endif()
    endforeach()
    set(${out_var} "${_result}" PARENT_SCOPE)
endfunction()

# Installed form of a link closure. Libraries that this project builds stay in
# its library output directories until installation, so such a path, as for a
# bundled library that HYPRE links by path, becomes the installed library under
# the package prefix. Other absolute paths belong to external installations and
# stay as they are, even under CMAKE_INSTALL_PREFIX, which `cmake --install
# --prefix` can change.
# Whether a path names a library in this project's library output directories.
function(_hypredrv_built_library out_var path)
    get_filename_component(_dir "${path}" DIRECTORY)
    set(_built FALSE)
    foreach(_output IN ITEMS "${CMAKE_ARCHIVE_OUTPUT_DIRECTORY}"
                             "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
        if(_output)
            cmake_path(COMPARE "${_dir}" EQUAL "${_output}" _same)
            if(_same)
                set(_built TRUE)
            endif()
        endif()
    endforeach()
    set(${out_var} ${_built} PARENT_SCOPE)
endfunction()

function(_hypredrv_make_installed_link_list out_var)
    set(_result "")
    foreach(_item IN LISTS ARGN)
        if("${_item}" MATCHES "^\\$<LINK_ONLY:(.*)>$")
            _hypredrv_make_installed_link_list(_inner_result "${CMAKE_MATCH_1}")
            list(APPEND _result "$<LINK_ONLY:${_inner_result}>")
        elseif(NOT "${_item}" MATCHES "^\\$<" AND IS_ABSOLUTE "${_item}")
            _hypredrv_built_library(_built "${_item}")
            if(_built)
                get_filename_component(_name "${_item}" NAME)
                list(APPEND _result "\${PACKAGE_PREFIX_DIR}/${CMAKE_INSTALL_LIBDIR}/${_name}")
            else()
                list(APPEND _result "${_item}")
            endif()
        else()
            list(APPEND _result "${_item}")
        endif()
    endforeach()
    set(${out_var} "${_result}" PARENT_SCOPE)
endfunction()

function(_hypredrv_get_imported_location out_var target)
    set(_location "")
    get_target_property(_imported ${target} IMPORTED)
    if(NOT _imported)
        set(${out_var} "" PARENT_SCOPE)
        return()
    endif()
    get_target_property(_target_type ${target} TYPE)
    if(_target_type STREQUAL "INTERFACE_LIBRARY")
        set(${out_var} "" PARENT_SCOPE)
        return()
    endif()
    foreach(_config IN ITEMS RELEASE RELWITHDEBINFO DEBUG MINSIZEREL "")
        if(_config STREQUAL "")
            get_target_property(_candidate ${target} IMPORTED_LOCATION)
        else()
            get_target_property(_candidate ${target} IMPORTED_LOCATION_${_config})
        endif()
        if(_candidate)
            set(_location "${_candidate}")
            break()
        endif()
    endforeach()
    set(${out_var} "${_location}" PARENT_SCOPE)
endfunction()

set(_hypredrv_config_hypre_imported FALSE)
if(TARGET HYPRE::HYPRE)
    get_target_property(_hypredrv_config_hypre_imported HYPRE::HYPRE IMPORTED)
endif()
if(TARGET HYPRE::HYPRE AND _hypredrv_config_hypre_imported)
    get_target_property(HYPREDRV_CONFIG_HYPRE_INCLUDE_DIRS
                        HYPRE::HYPRE INTERFACE_INCLUDE_DIRECTORIES)
    get_target_property(HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES
                        HYPRE::HYPRE INTERFACE_LINK_LIBRARIES)
    _hypredrv_get_imported_location(_hypredrv_config_hypre_location HYPRE::HYPRE)
    if(_hypredrv_config_hypre_location)
        if(HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES)
            list(PREPEND HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES
                 "${_hypredrv_config_hypre_location}")
        else()
            set(HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES
                "${_hypredrv_config_hypre_location}")
        endif()
    endif()
    if(NOT HYPREDRV_CONFIG_HYPRE_INCLUDE_DIRS)
        set(HYPREDRV_CONFIG_HYPRE_INCLUDE_DIRS "")
    endif()
    if(NOT HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES)
        set(HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES "")
    endif()
    # Build-directory consumers need the original dependency locations rather
    # than paths rewritten relative to the installation prefix.
    set(_hypredrv_build_hypre_include_dirs "${HYPREDRV_CONFIG_HYPRE_INCLUDE_DIRS}")
    set(_hypredrv_build_hypre_link_libraries "${HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES}")
    _hypredrv_make_package_relative_list(
        HYPREDRV_CONFIG_HYPRE_INCLUDE_DIRS
        ${HYPREDRV_CONFIG_HYPRE_INCLUDE_DIRS})
    _hypredrv_make_package_relative_list(
        HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES
        ${HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES})
endif()
if(TARGET ZLIB::ZLIB)
    set(HYPREDRV_CONFIG_NEEDS_ZLIB ON)
endif()
if(TARGET caliper AND caliper_DIR)
    set(_hypredrv_build_caliper_dir "${caliper_DIR}")
    _hypredrv_make_package_relative_list(
        HYPREDRV_CONFIG_CALIPER_DIR "${caliper_DIR}")
endif()
_hypredrv_target_links_mpi(_hypredrv_hypredrv_links_mpi HYPREDRV)
_hypredrv_target_links_mpi(_hypredrv_hypre_links_mpi HYPRE::HYPRE)
if(_hypredrv_hypredrv_links_mpi OR _hypredrv_hypre_links_mpi OR HYPREDRV_ENABLE_DSUPERLU OR HYPREDRV_ENABLE_MUMPS)
    set(HYPREDRV_CONFIG_NEEDS_MPI ON)
endif()

_hypredrv_make_installed_link_list(HYPREDRV_CONFIG_DSUPERLU_LIBRARIES ${HYPREDRV_CONFIG_DSUPERLU_LIBRARIES})
_hypredrv_make_installed_link_list(HYPREDRV_CONFIG_MUMPS_LIBRARIES ${HYPREDRV_CONFIG_MUMPS_LIBRARIES})

set(_hypredrv_install_config_file
    "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/install-config/HYPREDRVConfig.cmake")
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/HYPREDRVConfig.cmake.in"
    "${_hypredrv_install_config_file}"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/HYPREDRV
)

# Provide a complete static link line to non-CMake C consumers as well.
get_target_property(_hypredrv_pc_items HYPREDRV LINK_LIBRARIES)
set(_hypredrv_pc_targets "")
foreach(_item IN LISTS _hypredrv_pc_items)
    if(_item MATCHES "^\\$<BUILD_INTERFACE:(.*)>$")
        set(_item "${CMAKE_MATCH_1}")
    elseif(_item MATCHES "^\\$<INSTALL_INTERFACE:")
        continue()
    endif()
    if(_item STREQUAL "HYPREDRV::MUMPS")
        list(APPEND _hypredrv_pc_targets ${HYPREDRV_MUMPS_INSTALL_LIBRARIES})
    elseif(_item STREQUAL "HYPREDRV::DSuperLU")
        list(APPEND _hypredrv_pc_targets ${HYPREDRV_DSUPERLU_INSTALL_LIBRARIES})
    else()
        list(APPEND _hypredrv_pc_targets "${_item}")
    endif()
endforeach()
_hypredrv_direct_external_links(_hypredrv_pc_links ${_hypredrv_pc_targets})
_hypredrv_make_installed_link_list(_hypredrv_pc_links ${_hypredrv_pc_links})
set(HYPREDRV_PC_PRIVATE_LIBRARIES "")
foreach(_item IN LISTS _hypredrv_pc_links)
    if(_item STREQUAL "MPI::MPI_C")
        if(MPI_C_LIBRARIES)
            set(_pc_items ${MPI_C_LIBRARIES})
        else()
            # With mpicc as CMAKE_C_COMPILER, FindMPI reports an empty link
            # interface because MPI is already implicit in the compiler.
            set(_pc_items mpi)
        endif()
    else()
        set(_pc_items "${_item}")
    endif()
    foreach(_pc_item IN LISTS _pc_items)
        string(REPLACE "\${PACKAGE_PREFIX_DIR}" "\${prefix}" _pc_item "${_pc_item}")
        if(_pc_item MATCHES "^\\$<" OR _pc_item MATCHES "::")
            continue()
        elseif(IS_ABSOLUTE "${_pc_item}" OR _pc_item MATCHES "^\\$\\{prefix\\}/" OR _pc_item MATCHES "^-")
            string(APPEND HYPREDRV_PC_PRIVATE_LIBRARIES " ${_pc_item}")
        elseif(_pc_item)
            string(APPEND HYPREDRV_PC_PRIVATE_LIBRARIES " -l${_pc_item}")
        endif()
    endforeach()
endforeach()
if(NOT WIN32)
    string(APPEND HYPREDRV_PC_PRIVATE_LIBRARIES " -lm")
endif()
file(RELATIVE_PATH HYPREDRV_PC_PREFIX_RELATIVE
    "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "${CMAKE_INSTALL_PREFIX}")
set(HYPREDRV_PC_HYPRE_INCLUDES "")
# These directories belong to external installations; see the link closure.
set(_hypredrv_pc_include_dirs ${_hypredrv_build_hypre_include_dirs} ${MPI_C_INCLUDE_DIRS})
list(REMOVE_DUPLICATES _hypredrv_pc_include_dirs)
foreach(_include IN LISTS _hypredrv_pc_include_dirs)
    if(NOT _include MATCHES "^\\$<")
        string(APPEND HYPREDRV_PC_HYPRE_INCLUDES " -I${_include}")
    endif()
endforeach()
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/cmake/HYPREDRV.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/hypredrive.pc" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/hypredrive.pc"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

# Export the targets
install(EXPORT HYPREDRVTargets
        FILE HYPREDRVTargets.cmake
        NAMESPACE HYPREDRV::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/HYPREDRV)

# Install the Config files
install(FILES
    "${_hypredrv_install_config_file}"
    "${CMAKE_CURRENT_BINARY_DIR}/HYPREDRVConfigVersion.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/HYPREDRV_HypreABI.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/HYPREDRV
)

# The build-directory config lives next to HYPREDRVTargets.cmake, not under
# lib/cmake/HYPREDRV. Give it its own prefix calculation and dependency paths.
set(HYPREDRV_CONFIG_HYPRE_INCLUDE_DIRS "${_hypredrv_build_hypre_include_dirs}")
set(HYPREDRV_CONFIG_HYPRE_LINK_LIBRARIES "${_hypredrv_build_hypre_link_libraries}")
set(HYPREDRV_CONFIG_CALIPER_DIR "${_hypredrv_build_caliper_dir}")
set(HYPREDRV_CONFIG_DSUPERLU_LIBRARIES "${HYPREDRV_DSUPERLU_INSTALL_LIBRARIES}")
set(HYPREDRV_CONFIG_MUMPS_LIBRARIES "${HYPREDRV_MUMPS_INSTALL_LIBRARIES}")
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/HYPREDRVConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/HYPREDRVConfig.cmake"
    INSTALL_DESTINATION .
    INSTALL_PREFIX "${CMAKE_CURRENT_BINARY_DIR}"
)

# Export the targets for use in the build tree only when non-imported
# dependencies will not make CMake reject the build-tree export.
if(HYPREDRV_BUILD_TREE_EXPORT_AVAILABLE)
    export(EXPORT HYPREDRVTargets
           FILE "${CMAKE_CURRENT_BINARY_DIR}/HYPREDRVTargets.cmake"
           NAMESPACE HYPREDRV::)
else()
    message(STATUS "Skipping build-tree export (HYPRE/Caliper/SuperLU_DIST built via FetchContent)")
endif()

# Register package in user's package registry
export(PACKAGE HYPREDRV)
