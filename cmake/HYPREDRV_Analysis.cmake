# Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: MIT

# The cppcheck target runs this module after writing its XML and optional HTML reports.
if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    file(STRINGS "${CPPCHECK_XML_OUTPUT}" diagnostic LIMIT_COUNT 1
         REGEX "<error[ \t][^>]*severity=\"(error|warning)\"")
    if(diagnostic)
        message(FATAL_ERROR "cppcheck reported errors or warnings. See ${CPPCHECK_XML_OUTPUT}")
    endif()
    return()
endif()

# Static code analysis and sanitizer support for hypredrive
if(HYPREDRV_ENABLE_ANALYSIS)
    message(STATUS "Static code analysis and sanitizers are enabled")

    # Make sure `ctest` can run analysis builds without requiring manual
    # LD_LIBRARY_PATH exports (common pain point when HYPRE pulls in DSUPERLU).
    #
    # Important: do NOT force BUILD_WITH_INSTALL_RPATH here; that breaks running
    # build-tree tests because it can drop the build-tree rpath to libHYPREDRV.
    set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

    # Always allow build-tree executables to find our build-tree shared libs.
    set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)
    list(APPEND CMAKE_BUILD_RPATH "$ORIGIN/lib")

    # Heuristic: derive potential external lib dirs from HYPRE's include dirs.
    # This typically finds prefixes like <superlu_prefix>/include -> <superlu_prefix>/lib.
    if(TARGET HYPRE::HYPRE)
        get_target_property(_hypre_inc_dirs HYPRE::HYPRE INTERFACE_INCLUDE_DIRECTORIES)
        if(_hypre_inc_dirs)
            foreach(_inc IN LISTS _hypre_inc_dirs)
                # Skip generator expressions
                if(_inc MATCHES "^\\$<")
                    continue()
                endif()
                get_filename_component(_prefix "${_inc}" DIRECTORY)
                set(_libdir "${_prefix}/lib")
                if(EXISTS "${_libdir}")
                    list(APPEND CMAKE_BUILD_RPATH "${_libdir}")
                endif()
            endforeach()
        endif()
    endif()
    list(REMOVE_DUPLICATES CMAKE_BUILD_RPATH)

    if(NOT CMAKE_BUILD_TYPE MATCHES "Debug|RelWithDebInfo")
        message(WARNING "HYPREDRV_ENABLE_ANALYSIS is ON, but CMAKE_BUILD_TYPE='${CMAKE_BUILD_TYPE}'. Consider using Debug for better analysis.")
    endif()

    # ============================================================================
    # Sanitizers: AddressSanitizer, UndefinedBehaviorSanitizer, MemorySanitizer
    # ============================================================================
    # Note: Sanitizers are disabled when coverage is enabled to avoid conflicts
    # Coverage and sanitizers both use compiler instrumentation and can conflict
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT HYPREDRV_ENABLE_COVERAGE)
        # Reuse the instrumentation flags configured before dependencies were
        # added.  For HIP, that configuration keeps UBSan on the host action;
        # passing it to the AMDGPU action is unsupported.
        set(_sanitizer_flags "${HYPREDRV_INSTRUMENTATION_COMPILE_FLAGS}")
        set(_sanitizer_link_flags "${HYPREDRV_SANITIZER_LINK_FLAGS}")

        # Apply sanitizer flags to existing primary targets
        foreach(tgt IN ITEMS HYPREDRV HYPREDRV_objects HYPREDRV_internal hypredrive-cli)
            if(TARGET ${tgt})
                target_compile_options(${tgt} PRIVATE ${_sanitizer_flags})
                target_link_options(${tgt} PRIVATE ${_sanitizer_link_flags})
                #message(STATUS "Applied sanitizers to target ${tgt}")
            endif()
        endforeach()

        # Note: We don't apply sanitizer flags specifically to test executables here because:
        # 1. The directory-wide options added below will apply to all targets including tests
        # 2. Accessing the tests directory requires it to have been processed by add_subdirectory(),
        #    which only happens if HYPREDRV_ENABLE_TESTING=ON, and we can't safely check if it's
        #    been processed without potentially causing an error if it hasn't been.
        # If you need test-specific sanitizer configuration, it should be done in tests/CMakeLists.txt

        # Also apply directory-wide defaults so future targets (e.g., examples) get flags
        add_compile_options(${_sanitizer_flags})
        add_link_options(${_sanitizer_link_flags})

        # Store sanitizer link flags in cache variables and global property so subdirectories can access them
        set(HYPREDRV_SANITIZER_LINK_FLAGS ${_sanitizer_link_flags} CACHE INTERNAL "Sanitizer link flags for executables")
        set(HYPREDRV_SANITIZER_ENABLED ON CACHE INTERNAL "Whether sanitizers are enabled")
        set_property(GLOBAL PROPERTY HYPREDRV_SANITIZER_LINK_FLAGS ${_sanitizer_link_flags})
        set_property(GLOBAL PROPERTY HYPREDRV_SANITIZER_ENABLED ON)

        message(STATUS "Sanitizer link options: ${_sanitizer_link_flags}")
        message(STATUS "CTest sanitizer runtime options are configured through HYPREDRV_ASAN_OPTIONS, HYPREDRV_UBSAN_OPTIONS, and HYPREDRV_LSAN_OPTIONS")
        message(STATUS "  Note: 'symbolize=1' requires 'llvm-symbolizer' or 'addr2line' to be available")
    elseif(HYPREDRV_ENABLE_COVERAGE)
        message(STATUS "Sanitizers disabled because coverage is enabled (they conflict)")
    else()
        message(WARNING "Sanitizers are only supported with GCC/Clang. Current compiler: ${CMAKE_C_COMPILER_ID}")
    endif()

    # ============================================================================
    # clang-tidy static analysis
    # ============================================================================
    # Build list of clang-tidy executable names to search
    set(_clang_tidy_names)
    # Try versioned clang-tidy first (e.g., clang-tidy-22), starting from current compiler version
    if(CMAKE_C_COMPILER_ID STREQUAL "Clang" AND CMAKE_C_COMPILER_VERSION_MAJOR)
        list(APPEND _clang_tidy_names clang-tidy-${CMAKE_C_COMPILER_VERSION_MAJOR})
    endif()
    # Also try common version numbers (15-23) as fallback
    foreach(ver RANGE 23 15 -1)
        list(APPEND _clang_tidy_names clang-tidy-${ver})
    endforeach()
    # Generic name as last resort
    list(APPEND _clang_tidy_names clang-tidy)
    
    find_program(CLANG_TIDY_EXECUTABLE NAMES ${_clang_tidy_names})
    if(CLANG_TIDY_EXECUTABLE)
        message(STATUS "Found clang-tidy at ${CLANG_TIDY_EXECUTABLE}")

        set(_clang_tidy_config "${CMAKE_CURRENT_SOURCE_DIR}/.clang-tidy")
        if(NOT EXISTS "${_clang_tidy_config}")
            set(_clang_tidy_config "${CMAKE_CURRENT_BINARY_DIR}/clang-tidy.yml")
            configure_file("${CMAKE_CURRENT_LIST_DIR}/clang-tidy.yml.in"
                           "${_clang_tidy_config}" @ONLY)
        endif()

        set(_src_files ${SOURCE_FILES} src/internal/main.c)
        list(REMOVE_ITEM _src_files src/internal/info.c)
        list(TRANSFORM _src_files PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

        # Prepare compile commands for clang-tidy
        # CMake generates compile_commands.json if CMAKE_EXPORT_COMPILE_COMMANDS is ON
        # Enable it automatically for static analysis (can be overridden by user)
        if(CMAKE_EXPORT_COMPILE_COMMANDS)
            message(STATUS "CMAKE_EXPORT_COMPILE_COMMANDS is already enabled")
        else()
            set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Export compile commands for clang-tidy" FORCE)
            message(STATUS "Enabling CMAKE_EXPORT_COMPILE_COMMANDS for clang-tidy")
        endif()

        # Output file for clang-tidy
        set(CLANG_TIDY_OUTPUT ${CMAKE_BINARY_DIR}/clang-tidy-output.txt)

        # Pass MPI (and HYPRE) include directories to clang-tidy via --extra-arg.
        #
        # The normal build resolves <mpi.h> implicitly: when CMAKE_C_COMPILER is an
        # MPI compiler wrapper (e.g. mpicc), the wrapper injects the MPI include path
        # for us, so FindMPI reports EMPTY include variables (MPI_C_INCLUDE_DIRS,
        # MPI_C_COMPILER_INCLUDE_DIRS, and the MPI::MPI_C interface includes are all
        # empty) and compile_commands.json carries no -I for MPI. clang-tidy invokes
        # the underlying real compiler (not the wrapper), so it then fails with
        # "'mpi.h' file not found". We therefore add the include dirs explicitly.
        set(_clang_tidy_inc_dirs "")

        # MPI includes from FindMPI variables and the imported target (populated when
        # the compiler is a plain compiler rather than an MPI wrapper).
        foreach(_mpi_inc_var MPI_C_INCLUDE_DIRS MPI_C_COMPILER_INCLUDE_DIRS
                             MPI_C_HEADER_DIR MPI_C_INCLUDE_PATH)
            if(${_mpi_inc_var})
                list(APPEND _clang_tidy_inc_dirs ${${_mpi_inc_var}})
            endif()
        endforeach()
        if(TARGET MPI::MPI_C)
            get_target_property(_mpi_iface_inc MPI::MPI_C INTERFACE_INCLUDE_DIRECTORIES)
            if(_mpi_iface_inc)
                list(APPEND _clang_tidy_inc_dirs ${_mpi_iface_inc})
            endif()
        endif()

        # Fallback: when the compiler is an MPI wrapper, the variables above are empty.
        # Recover the MPI include dir from the wrapper itself by parsing its show
        # output (-I flags), with <wrapper_dir>/../include as a last resort.
        if(NOT _clang_tidy_inc_dirs AND MPI_C_COMPILER)
            execute_process(
                COMMAND "${MPI_C_COMPILER}" -show
                OUTPUT_VARIABLE _mpi_show_out
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(_mpi_show_out)
                string(REGEX MATCHALL "-I *([^ ]+)" _mpi_show_incs "${_mpi_show_out}")
                foreach(_match IN LISTS _mpi_show_incs)
                    string(REGEX REPLACE "^-I *" "" _match "${_match}")
                    list(APPEND _clang_tidy_inc_dirs "${_match}")
                endforeach()
            endif()
            if(NOT _clang_tidy_inc_dirs)
                get_filename_component(_mpi_bin_dir "${MPI_C_COMPILER}" DIRECTORY)
                get_filename_component(_mpi_prefix "${_mpi_bin_dir}" DIRECTORY)
                if(EXISTS "${_mpi_prefix}/include/mpi.h")
                    list(APPEND _clang_tidy_inc_dirs "${_mpi_prefix}/include")
                endif()
            endif()
        endif()

        hypredrv_collect_hypre_include_dirs(_clang_tidy_hypre_includes INCLUDE_SOURCE_SUBDIRS)
        list(APPEND _clang_tidy_inc_dirs ${_clang_tidy_hypre_includes})

        # Turn the collected include dirs into clang-tidy --extra-arg flags, skipping
        # generator expressions and non-existent paths.
        set(_clang_tidy_extra_args "")
        foreach(_inc IN LISTS _clang_tidy_inc_dirs)
            if(_inc AND NOT _inc MATCHES "^\\$<" AND EXISTS "${_inc}")
                list(APPEND _clang_tidy_extra_args "--extra-arg=-I${_inc}")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _clang_tidy_extra_args)
        set(_clang_tidy_args
            "-p=${CMAKE_BINARY_DIR}" "--config-file=${_clang_tidy_config}" --quiet ${_clang_tidy_extra_args} ${_src_files})

        add_custom_target(clang-tidy
            COMMAND ${CMAKE_COMMAND}
                "-DCLANG_TIDY_COMMAND=${CLANG_TIDY_EXECUTABLE};${_clang_tidy_args}"
                "-DCLANG_TIDY_OUTPUT=${CLANG_TIDY_OUTPUT}"
                -P "${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_RunClangTidy.cmake"
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            COMMENT "Running clang-tidy static analysis"
            VERBATIM
        )

        message(STATUS "Output saved to ${CLANG_TIDY_OUTPUT}")

        # Create a target to run clang-tidy with fixes
        # Use --fix-errors to continue even if there are errors
        add_custom_target(clang-tidy-fix
            COMMAND ${CLANG_TIDY_EXECUTABLE} ${_clang_tidy_args} --fix --fix-errors
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            COMMENT "Running clang-tidy static analysis with automatic fixes"
            VERBATIM
        )

        message(STATUS "Clang-tidy targets 'clang-tidy' and 'clang-tidy-fix' are available")
        message(STATUS "Use 'cmake --build . --target clang-tidy' to run static analysis")
    else()
        message(WARNING "clang-tidy not found. Install it to enable static analysis. (e.g., apt-get install clang-tidy)")
        message(WARNING "The 'clang-tidy' and 'clang-tidy-fix' targets will not be available")
    endif()

    # ============================================================================
    # Optional: Additional static analysis tools
    # ============================================================================
    # cppcheck support (optional)
    find_program(CPPCHECK_EXECUTABLE NAMES cppcheck)
    if(CPPCHECK_EXECUTABLE)
        message(STATUS "Found cppcheck at ${CPPCHECK_EXECUTABLE}")

        # XML output file
        set(CPPCHECK_XML_OUTPUT ${CMAKE_BINARY_DIR}/cppcheck-report.xml)
        set(CPPCHECK_HTML_DIR ${CMAKE_BINARY_DIR}/cppcheck-html)
        # Build a robust include path set for cppcheck.
        set(CPPCHECK_HYPRE_INCLUDES "")
        hypredrv_collect_hypre_include_dirs(_cppcheck_hypre_include_candidates INCLUDE_SOURCE_SUBDIRS)
        list(APPEND _cppcheck_hypre_include_candidates "${CMAKE_INSTALL_PREFIX}/include"
            ${MPI_C_INCLUDE_DIRS} ${OpenMP_C_INCLUDE_DIRS})

        foreach(INCDIR IN LISTS _cppcheck_hypre_include_candidates)
            if(INCDIR AND NOT INCDIR MATCHES "^\\$<")
                # Only add -I for paths that exist (e.g. skip _deps when HYPRE_ROOT is used)
                if(EXISTS "${INCDIR}")
                    list(APPEND CPPCHECK_HYPRE_INCLUDES "-I${INCDIR}")
                endif()
            endif()
        endforeach()

        list(REMOVE_DUPLICATES CPPCHECK_HYPRE_INCLUDES)

        # Paths to ignore (only add _deps when it exists, e.g. when HYPRE was fetched)
        set(CPPCHECK_IGNORE_PATHS
            -i${CMAKE_INSTALL_PREFIX}/include
            -i${CMAKE_SOURCE_DIR}/src/internal/info.c
        )
        if(EXISTS "${CMAKE_BINARY_DIR}/_deps/hypre-src/src")
            list(APPEND CPPCHECK_IGNORE_PATHS -i${CMAKE_BINARY_DIR}/_deps/hypre-src/src)
        endif()

        # Determine parallelism for cppcheck
        if(CMAKE_BUILD_PARALLEL_LEVEL)
            set(CPPCHECK_JOBS_FLAG "-j${CMAKE_BUILD_PARALLEL_LEVEL}")
        else()
            include(ProcessorCount)
            ProcessorCount(N)
            if(N EQUAL 0)
                set(CPPCHECK_JOBS_FLAG "-j1")
            else()
                set(CPPCHECK_JOBS_FLAG "-j${N}")
            endif()
        endif()

        # Create suppressions file for known false positives in external headers.
        # Format: [error id]:[filename]
        set(CPPCHECK_SUPPRESSIONS_FILE ${CMAKE_BINARY_DIR}/cppcheck-suppressions.txt)
        file(WRITE ${CPPCHECK_SUPPRESSIONS_FILE}
            "unreachableCode:src/internal/error.c\n"
            "*:*HYPRE*.h\n"
            "*:*_hypre*.h\n"
            "*:*/hypre*/include/*\n"
            "constParameterPointer:*_hypre_utilities.h\n"
            "constVariablePointer:*_hypre_utilities.h\n"
            "missingInclude:*_hypre_utilities.h\n"
        )

        # Simple cppcheck target - analyze only src/ directory
        # Runs cppcheck, generates HTML report, then fails if errors were found
        find_program(CPPCHECK_HTMLREPORT_EXECUTABLE NAMES cppcheck-htmlreport)

        # Fast defaults keep cppcheck practical for local iteration.
        # Turn this OFF when you need a deep, slower scan.
        option(HYPREDRV_CPPCHECK_DEEP "Run exhaustive cppcheck analysis" OFF)

        set(_cppcheck_depth_flags "")
        if(HYPREDRV_CPPCHECK_DEEP)
            list(APPEND _cppcheck_depth_flags
                --inconclusive
                --force
                --check-level=exhaustive
            )
            message(STATUS "cppcheck depth: deep (exhaustive)")
        else()
            list(APPEND _cppcheck_depth_flags
                --check-level=normal
            )
            message(STATUS "cppcheck depth: fast (normal)")
        endif()

        # Build the command list - always generate XML first
        set(_cppcheck_commands
            COMMAND ${CPPCHECK_EXECUTABLE}
                --enable=all
                --std=c99
                --suppress=unusedFunction
                --suppress=missingIncludeSystem
                --suppress=checkersReport
                --suppress=checkLevelNormal
                --suppress=toomanyconfigs
                --suppress=unmatchedSuppression
                --suppressions-list=${CPPCHECK_SUPPRESSIONS_FILE}
                --inline-suppr
                ${_cppcheck_depth_flags}
                -UPETSC_AVAILABLE
                -UISIS_AVAILABLE
                -UHYPRE_USING_OPENMP
                -UHYPRE_USING_UMPIRE
                --xml
                --xml-version=2
                -I${CMAKE_SOURCE_DIR}/include
                -I${CMAKE_BINARY_DIR}
                ${CPPCHECK_JOBS_FLAG}
                ${CPPCHECK_HYPRE_INCLUDES}
                ${CPPCHECK_IGNORE_PATHS}
                ${CMAKE_SOURCE_DIR}/src
                "--output-file=${CPPCHECK_XML_OUTPUT}"
        )

        # Add HTML report generation if available
        if(CPPCHECK_HTMLREPORT_EXECUTABLE)
            list(APPEND _cppcheck_commands
                COMMAND ${CPPCHECK_HTMLREPORT_EXECUTABLE}
                    --file=${CPPCHECK_XML_OUTPUT}
                    --report-dir=${CPPCHECK_HTML_DIR}
            )
            message(STATUS "HTML report will be generated automatically at ${CPPCHECK_HTML_DIR}/index.html")
        else()
            message(STATUS "cppcheck-htmlreport not found. Install it to generate HTML reports (e.g., pip install cppcheck-htmlreport)")
        endif()

        add_custom_target(cppcheck
            ${_cppcheck_commands}
            COMMAND ${CMAKE_COMMAND} "-DCPPCHECK_XML_OUTPUT=${CPPCHECK_XML_OUTPUT}"
                    -P "${CMAKE_CURRENT_LIST_FILE}"
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            COMMENT "Running cppcheck static analysis on src/ directory"
            VERBATIM
        )

        message(STATUS "cppcheck target 'cppcheck' is available")
    endif()

    # ============================================================================
    # Environment variable hints
    # ============================================================================
    message(STATUS "")
    message(STATUS "Code analysis configuration:")
    message(STATUS "  Sanitizers: AddressSanitizer and UndefinedBehaviorSanitizer")
    message(STATUS "  CTest runtime options are configured by HYPREDRV_ASAN_OPTIONS, HYPREDRV_UBSAN_OPTIONS, and HYPREDRV_LSAN_OPTIONS")
    message(STATUS "  Note: 'symbolize=1' requires 'llvm-symbolizer' or 'addr2line' to be available")
    message(STATUS "")
endif()
