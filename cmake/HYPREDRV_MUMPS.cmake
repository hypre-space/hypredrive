# Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: MIT

if(NOT HYPREDRV_ENABLE_MUMPS)
    return()
endif()

set(HYPREDRV_MUMPS_VERSION "5.9.2" CACHE STRING "MUMPS upstream release")
set(HYPREDRV_MUMPS_CMAKE_REVISION "bea5b2b03086d972e6246f654e58ca6412714ad8"
    CACHE STRING "Immutable mumps-superbuild revision")
set(HYPREDRV_MUMPS_SHA256 "652d28a91c7ff886b4a5ea122df4e5d014bdb2eba0545e581be4d8fa50c0ff19"
    CACHE STRING "SHA256 of the MUMPS upstream release archive")
find_package(MPI REQUIRED COMPONENTS C)
add_library(HYPREDRV::MUMPS INTERFACE IMPORTED GLOBAL)

# Runtime libraries of the enabled Fortran compiler, as paths where they
# resolve, for C link lines that include Fortran archives.
function(_hypredrv_mumps_fortran_runtime out_var)
    set(_runtime "")
    foreach(_lib IN LISTS CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES)
        unset(_mumps_runtime_library CACHE)
        find_library(_mumps_runtime_library NAMES "${_lib}"
            HINTS ${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES})
        if(_mumps_runtime_library)
            list(APPEND _runtime "${_mumps_runtime_library}")
        else()
            list(APPEND _runtime "${_lib}")
        endif()
    endforeach()
    unset(_mumps_runtime_library CACHE)
    set(${out_var} "${_runtime}" PARENT_SCOPE)
endfunction()

# Whether a C program that initializes MUMPS links with the given libraries.
function(_hypredrv_mumps_links out_var)
    include(CheckCSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES "${HYPREDRV_MUMPS_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_LIBRARIES ${ARGN} MPI::MPI_C)
    set(CMAKE_REQUIRED_QUIET ON)
    unset(_hypredrv_mumps_probe CACHE)
    check_c_source_compiles("#include <dmumps_c.h>\nint main(void) { DMUMPS_STRUC_C s; s.job = -1; dmumps_c(&s); return 0; }"
        _hypredrv_mumps_probe)
    set(${out_var} "${_hypredrv_mumps_probe}" PARENT_SCOPE)
    unset(_hypredrv_mumps_probe CACHE)
endfunction()

if(HYPREDRV_BUILD_MUMPS)
    if(CMAKE_VERSION VERSION_LESS 3.26)
        message(FATAL_ERROR "HYPREDRV_BUILD_MUMPS requires CMake 3.26 or newer")
    endif()
    enable_language(Fortran)
    find_package(MPI REQUIRED COMPONENTS C Fortran)
    include(FetchContent)
    # FetchContent's first declaration wins. Verify the archive here before
    # the wrapper can declare its own download of the same content.
    FetchContent_Declare(mumps_upstream
        URL "https://mumps-solver.org/MUMPS_${HYPREDRV_MUMPS_VERSION}.tar.gz"
        URL_HASH "SHA256=${HYPREDRV_MUMPS_SHA256}")
    FetchContent_GetProperties(mumps_upstream)
    if(NOT mumps_upstream_POPULATED)
        FetchContent_Populate(mumps_upstream)
    endif()
    set(FETCHCONTENT_SOURCE_DIR_MUMPS_UPSTREAM "${mumps_upstream_SOURCE_DIR}")
    set(MUMPS_UPSTREAM_VERSION "${HYPREDRV_MUMPS_VERSION}")
    set(LAPACK_DETERMINE_LIBRARY_VERSION OFF)
    # Preserve the BLAS provider already selected for both adapters, including
    # the wrapper's FindLAPACK module's singular variable spelling.
    set(BLAS_LIBRARY "${BLAS_LIBRARIES}")
    set(MUMPS_BUILD_SINGLE ON CACHE BOOL "Build MUMPS single precision dependency" FORCE)
    set(MUMPS_BUILD_DOUBLE ON CACHE BOOL "Build MUMPS double precision" FORCE)
    set(MUMPS_BUILD_COMPLEX OFF CACHE BOOL "Build MUMPS complex precision" FORCE)
    set(MUMPS_BUILD_COMPLEX16 OFF CACHE BOOL "Build MUMPS double complex precision" FORCE)
    set(MUMPS_BUILD_TESTING OFF CACHE BOOL "Build MUMPS tests" FORCE)
    set(MUMPS_parallel ON CACHE BOOL "Build parallel MUMPS" FORCE)
    set(MUMPS_scalapack "${HYPREDRV_MUMPS_SCALAPACK}" CACHE BOOL "Use ScaLAPACK in MUMPS" FORCE)
    set(MUMPS_intsize64 OFF CACHE BOOL "Use 64-bit MUMPS integer ABI" FORCE)
    set(MUMPS_matlab OFF CACHE BOOL "Build MUMPS Matlab interface" FORCE)
    # MUMPS offloads factorization BLAS-3 through cuBLASXt when built with
    # USE_GPU. Its AMD path needs XKBlas, which this build does not provide.
    if(HYPREDRV_ENABLE_CUDA)
        set(MUMPS_gpu ON CACHE BOOL "Build MUMPS GPU support" FORCE)
    else()
        set(MUMPS_gpu OFF CACHE BOOL "Build MUMPS GPU support" FORCE)
        if(HYPREDRV_ENABLE_HIP OR HYPREDRV_ENABLE_SYCL)
            message(STATUS "MUMPS GPU offload requires CUDA; building its CPU implementation")
        endif()
    endif()
    set(MUMPS_xkblas OFF CACHE BOOL "Build MUMPS xKBLAS" FORCE)
    if(MUMPS_gpu)
        # MUMPS 5.9.2 wraps the pthread init and join calls of its GPU pinning
        # thread in assert(). NDEBUG builds skip them, free the request queue
        # while the thread still runs and crash at exit. Keep these asserts.
        set(_mumps_register_c "${mumps_upstream_SOURCE_DIR}/src/mumps_register_thread.c")
        if(EXISTS "${_mumps_register_c}")
            file(READ "${_mumps_register_c}" _mumps_register_text)
            if(NOT _mumps_register_text MATCHES "hypredrive: keep pthread asserts")
                string(REPLACE "#include <assert.h>"
                    "#undef NDEBUG /* hypredrive: keep pthread asserts */\n#include <assert.h>"
                    _mumps_register_patched "${_mumps_register_text}")
                if(_mumps_register_patched STREQUAL _mumps_register_text)
                    message(FATAL_ERROR "Could not patch ${_mumps_register_c}")
                endif()
                file(WRITE "${_mumps_register_c}" "${_mumps_register_patched}")
            endif()
        endif()
    endif()
    _hypredrv_set_cache_bool_default(MUMPS_pord ON "Build bundled PORD ordering")
    _hypredrv_set_cache_bool_default(MUMPS_metis OFF "Enable externally installed METIS")
    _hypredrv_set_cache_bool_default(MUMPS_parmetis OFF "Enable externally installed ParMETIS")
    _hypredrv_set_cache_bool_default(MUMPS_scotch OFF "Enable externally installed Scotch")
    _hypredrv_set_cache_bool_default(MUMPS_ptscotch OFF "Enable externally installed PTScotch")
    FetchContent_Declare(hypredrv_mumps_cmake
        GIT_REPOSITORY https://github.com/scivision/mumps-superbuild.git
        GIT_TAG "${HYPREDRV_MUMPS_CMAKE_REVISION}")
    FetchContent_GetProperties(hypredrv_mumps_cmake)
    if(NOT hypredrv_mumps_cmake_POPULATED)
        FetchContent_Populate(hypredrv_mumps_cmake)
    endif()
    # Scope find-module and required-package changes to the vendor build.
    # REQUIRED stops FetchContent before its unhashed fallback downloads.
    block()
        # The installed link closure below reads the ordering, ScaLAPACK and
        # OpenMP targets that the vendor directory finds. Promote them so that
        # they are visible outside it.
        set(CMAKE_FIND_PACKAGE_TARGETS_GLOBAL ON)
        list(PREPEND CMAKE_MODULE_PATH "${hypredrv_mumps_cmake_SOURCE_DIR}/cmake")
        set(CMAKE_REQUIRE_FIND_PACKAGE_METIS ON)
        set(CMAKE_REQUIRE_FIND_PACKAGE_PARMETIS ON)
        set(CMAKE_REQUIRE_FIND_PACKAGE_SCOTCH ON)
        if(HYPREDRV_MUMPS_SCALAPACK)
            find_package(SCALAPACK QUIET)
            if(NOT SCALAPACK_FOUND)
                message(FATAL_ERROR "MUMPS ScaLAPACK was not found. Install ScaLAPACK, or set HYPREDRV_MUMPS_SCALAPACK=OFF for the no-ScaLAPACK profile.")
            endif()
        endif()
        set(CMAKE_REQUIRE_FIND_PACKAGE_SCALAPACK ON)
        add_subdirectory("${hypredrv_mumps_cmake_SOURCE_DIR}" "${hypredrv_mumps_cmake_BINARY_DIR}")
    endblock()
    if(NOT TARGET dmumps OR NOT TARGET smumps OR NOT TARGET MUMPS::MUMPS)
        message(FATAL_ERROR "The MUMPS wrapper did not define the required dmumps, smumps and MUMPS::MUMPS targets")
    endif()
    # MUMPS 5.9 double precision uses its single precision implementation.
    target_link_libraries(dmumps PUBLIC smumps)
    add_dependencies(dmumps smumps)
    # Correct the pinned wrapper's generated pkg-config closure for the
    # precision dependency and the explicit no-ScaLAPACK profile.
    set(_mumps_dmumps_pc "${hypredrv_mumps_cmake_BINARY_DIR}/pkgconfig/dmumps.pc")
    if(EXISTS "${_mumps_dmumps_pc}")
        file(READ "${_mumps_dmumps_pc}" _mumps_pc_text)
        string(REPLACE "-ldmumps -lmumps_common" "-ldmumps -lsmumps -lmumps_common"
            _mumps_pc_text "${_mumps_pc_text}")
        if(NOT HYPREDRV_MUMPS_SCALAPACK)
            string(REPLACE " -lscalapack" "" _mumps_pc_text "${_mumps_pc_text}")
        endif()
        file(WRITE "${_mumps_dmumps_pc}" "${_mumps_pc_text}")
    endif()
    target_link_libraries(HYPREDRV::MUMPS INTERFACE dmumps)
    if(MUMPS_openmp)
        find_package(OpenMP REQUIRED COMPONENTS C)
        target_link_libraries(HYPREDRV::MUMPS INTERFACE OpenMP::OpenMP_C)
    endif()
    target_include_directories(HYPREDRV::MUMPS SYSTEM INTERFACE "${mumps_upstream_SOURCE_DIR}/include")
    # Precision dependencies precede common and ordering libraries for static C
    # links. Native MPI Fortran and compiler runtime paths avoid requiring a
    # Fortran compiler in the installed package's consuming project.
    set(HYPREDRV_MUMPS_INSTALL_LIBRARIES "")
    foreach(_lib IN ITEMS dmumps smumps mumps_common)
        get_target_property(_type "${_lib}" TYPE)
        _hypredrv_direct_link_filename(_filename "${_lib}" "${_type}")
        list(APPEND HYPREDRV_MUMPS_INSTALL_LIBRARIES "\${PACKAGE_PREFIX_DIR}/${CMAKE_INSTALL_LIBDIR}/${_filename}")
    endforeach()
    # Handle requested external orderings through their native imported targets.
    foreach(_target IN ITEMS MUMPS::PORD METIS::METIS PARMETIS::PARMETIS
            SCOTCH::ptesmumps SCOTCH::ptscotch SCOTCH::ptscotcherr
            SCOTCH::esmumps SCOTCH::scotch SCOTCH::scotcherr SCALAPACK::SCALAPACK)
        if(TARGET "${_target}")
            _hypredrv_direct_external_links(_links "${_target}")
            list(APPEND HYPREDRV_MUMPS_INSTALL_LIBRARIES ${_links})
        endif()
    endforeach()
    _hypredrv_direct_external_links(_lapack_links LAPACK::LAPACK)
    _hypredrv_mumps_fortran_runtime(_mumps_fortran_runtime)
    list(APPEND HYPREDRV_MUMPS_INSTALL_LIBRARIES ${_lapack_links}
        ${MPI_Fortran_LIBRARIES} MPI::MPI_C ${_mumps_fortran_runtime})
    if(MUMPS_gpu)
        _hypredrv_direct_external_links(_cuda_links CUDA::cublas CUDA::cudart)
        list(APPEND HYPREDRV_MUMPS_INSTALL_LIBRARIES ${_cuda_links})
    endif()
    if(MUMPS_openmp)
        _hypredrv_direct_external_links(_openmp_links OpenMP::OpenMP_Fortran OpenMP::OpenMP_C)
        list(APPEND HYPREDRV_MUMPS_INSTALL_LIBRARIES ${_openmp_links})
    endif()
    set(HYPREDRV_MUMPS_INCLUDE_DIR "${mumps_upstream_SOURCE_DIR}/include")
else()
    # Prefer pkg-config's complete external closure. Direct path overrides also
    # support installations produced by the upstream Make build.
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        set(_mumps_old_pkg_path "$ENV{PKG_CONFIG_PATH}")
        set(_mumps_pkg_hints "")
        foreach(_hint IN ITEMS "${MUMPS_ROOT}" "${MUMPS_DIR}")
            if(NOT _hint)
                continue()
            endif()
            foreach(_suffix IN ITEMS lib/pkgconfig lib64/pkgconfig ../lib/pkgconfig ../../lib/pkgconfig)
                if(IS_DIRECTORY "${_hint}/${_suffix}")
                    string(APPEND _mumps_pkg_hints "${_hint}/${_suffix}:")
                endif()
            endforeach()
        endforeach()
        set(ENV{PKG_CONFIG_PATH} "${_mumps_pkg_hints}${_mumps_old_pkg_path}")
        pkg_search_module(PC_MUMPS QUIET IMPORTED_TARGET dmumps mumps mumps-dmumps)
        set(ENV{PKG_CONFIG_PATH} "${_mumps_old_pkg_path}")
    endif()
    find_path(HYPREDRV_MUMPS_INCLUDE_DIR dmumps_c.h
        HINTS ${MUMPS_ROOT} ${MUMPS_DIR} ${PC_MUMPS_INCLUDE_DIRS}
        PATH_SUFFIXES include include/mumps ../include ../../include)
    if(NOT MUMPS_LIBRARIES)
        if(TARGET PkgConfig::PC_MUMPS)
            _hypredrv_pkg_static_link_libraries(MUMPS_LIBRARIES PC_MUMPS)
        else()
            # No package metadata, as after the upstream Make build.
            find_library(HYPREDRV_DMUMPS_LIBRARY dmumps
                HINTS ${MUMPS_ROOT} ${MUMPS_DIR} PATH_SUFFIXES lib lib64 ../lib ../../lib)
            find_library(HYPREDRV_MUMPS_COMMON_LIBRARY mumps_common
                HINTS ${MUMPS_ROOT} ${MUMPS_DIR} PATH_SUFFIXES lib lib64 ../lib ../../lib)
            find_library(HYPREDRV_MUMPS_PORD_LIBRARY pord
                HINTS ${MUMPS_ROOT} ${MUMPS_DIR} PATH_SUFFIXES lib lib64 ../lib ../../lib)
            if(HYPREDRV_DMUMPS_LIBRARY AND HYPREDRV_MUMPS_COMMON_LIBRARY)
                set(MUMPS_LIBRARIES ${HYPREDRV_DMUMPS_LIBRARY} ${HYPREDRV_MUMPS_COMMON_LIBRARY})
                if(HYPREDRV_MUMPS_PORD_LIBRARY)
                    list(APPEND MUMPS_LIBRARIES ${HYPREDRV_MUMPS_PORD_LIBRARY})
                endif()
                list(APPEND MUMPS_LIBRARIES ${LAPACK_LIBRARIES})
                # Shared libraries record their own dependencies. Static archives
                # leave them to the final link, so assemble the closure of a
                # parallel MUMPS with its bundled ordering. External orderings
                # need MUMPS_LIBRARIES.
                if(HYPREDRV_DMUMPS_LIBRARY MATCHES "\\${CMAKE_STATIC_LIBRARY_SUFFIX}$")
                    set(_mumps_archives ${HYPREDRV_DMUMPS_LIBRARY})
                    # MUMPS 5.9 double precision uses the single precision library.
                    find_library(HYPREDRV_SMUMPS_LIBRARY smumps
                        HINTS ${MUMPS_ROOT} ${MUMPS_DIR} PATH_SUFFIXES lib lib64 ../lib ../../lib)
                    foreach(_library IN ITEMS HYPREDRV_SMUMPS_LIBRARY
                            HYPREDRV_MUMPS_COMMON_LIBRARY HYPREDRV_MUMPS_PORD_LIBRARY)
                        if(${_library})
                            list(APPEND _mumps_archives ${${_library}})
                        endif()
                    endforeach()
                    set(_mumps_runtime ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
                    # The archives need the runtime of the compiler that built
                    # them, which is usually the Fortran wrapper of this MPI.
                    if(NOT DEFINED CMAKE_Fortran_COMPILER AND NOT DEFINED ENV{FC} AND
                       MPI_C_COMPILER)
                        get_filename_component(_mumps_mpi_bin "${MPI_C_COMPILER}" DIRECTORY)
                        find_program(_mumps_mpi_fortran NAMES mpifort mpif90
                            HINTS "${_mumps_mpi_bin}" NO_DEFAULT_PATH NO_CACHE)
                        if(_mumps_mpi_fortran)
                            set(CMAKE_Fortran_COMPILER "${_mumps_mpi_fortran}" CACHE FILEPATH
                                "Fortran compiler for the MUMPS link closure")
                        endif()
                    endif()
                    include(CheckLanguage)
                    check_language(Fortran)
                    if(CMAKE_Fortran_COMPILER)
                        enable_language(Fortran)
                        find_package(MPI QUIET COMPONENTS Fortran)
                        _hypredrv_mumps_fortran_runtime(_mumps_fortran_runtime)
                        list(APPEND _mumps_runtime ${MPI_Fortran_LIBRARIES}
                            ${_mumps_fortran_runtime})
                    endif()
                    set(MUMPS_LIBRARIES ${_mumps_archives} ${_mumps_runtime})
                    # Add ScaLAPACK only when the link needs it. A library that
                    # MUMPS was not built with can belong to another MPI.
                    _hypredrv_mumps_links(_mumps_closed ${MUMPS_LIBRARIES})
                    if(NOT _mumps_closed)
                        find_library(HYPREDRV_MUMPS_SCALAPACK_LIBRARY scalapack
                            HINTS ${MUMPS_ROOT} ${MUMPS_DIR} ${SCALAPACK_ROOT}
                            PATH_SUFFIXES lib lib64 ../lib ../../lib)
                        if(HYPREDRV_MUMPS_SCALAPACK_LIBRARY)
                            set(MUMPS_LIBRARIES ${_mumps_archives}
                                ${HYPREDRV_MUMPS_SCALAPACK_LIBRARY} ${_mumps_runtime})
                        endif()
                    endif()
                endif()
            endif()
        endif()
    endif()
    if(NOT HYPREDRV_MUMPS_INCLUDE_DIR OR NOT MUMPS_LIBRARIES)
        message(FATAL_ERROR "MUMPS was requested but was not found. Set MUMPS_ROOT, MUMPS_DIR or HYPREDRV_MUMPS_INCLUDE_DIR and MUMPS_LIBRARIES, or enable HYPREDRV_BUILD_MUMPS.")
    endif()
    target_include_directories(HYPREDRV::MUMPS SYSTEM INTERFACE "${HYPREDRV_MUMPS_INCLUDE_DIR}")
    target_link_libraries(HYPREDRV::MUMPS INTERFACE ${MUMPS_LIBRARIES} MPI::MPI_C)
    _hypredrv_direct_external_links(HYPREDRV_MUMPS_INSTALL_LIBRARIES HYPREDRV::MUMPS)
    include(CheckCSourceCompiles)
    set(CMAKE_REQUIRED_LIBRARIES HYPREDRV::MUMPS)
    unset(HYPREDRV_MUMPS_LINKS CACHE)
    check_c_source_compiles("#include <dmumps_c.h>\nint main(void) { DMUMPS_STRUC_C s; s.job = -1; dmumps_c(&s); return 0; }"
        HYPREDRV_MUMPS_LINKS)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(NOT HYPREDRV_MUMPS_LINKS)
        message(FATAL_ERROR "MUMPS compile/link check failed. Provide the complete MPI, ordering, BLAS/LAPACK and Fortran runtime closure in MUMPS_LIBRARIES. For static libraries without package metadata, CMAKE_Fortran_COMPILER must be the compiler that built MUMPS.")
    endif()
endif()
file(STRINGS "${HYPREDRV_MUMPS_INCLUDE_DIR}/dmumps_c.h" _mumps_version_line REGEX "^#define MUMPS_VERSION[ \t]+\"")
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" HYPREDRV_MUMPS_FOUND_VERSION "${_mumps_version_line}")
if(NOT HYPREDRV_MUMPS_FOUND_VERSION OR HYPREDRV_MUMPS_FOUND_VERSION VERSION_LESS 5.3.0)
    message(FATAL_ERROR "The MUMPS adapter requires MUMPS 5.3.0 or newer (found ${HYPREDRV_MUMPS_FOUND_VERSION})")
endif()
message(STATUS "MUMPS adapter uses MUMPS ${HYPREDRV_MUMPS_FOUND_VERSION}")
