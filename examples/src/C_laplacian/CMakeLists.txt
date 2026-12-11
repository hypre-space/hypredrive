cmake_minimum_required(VERSION 3.12)
project(laplacian C)

# Disallow in-source builds
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
   message(FATAL_ERROR "In-source builds are not allowed. Please create a separate build directory and run CMake from there.")
endif()

set(CMAKE_C_STANDARD 99)

# Add the cmake folder to the module path
#list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../cmake")

# Check if we're building as part of the main project
if(NOT TARGET HYPREDRV::HYPREDRV)
    # Standalone build - try to find installed HYPREDRV
    find_package(HYPREDRV REQUIRED)
endif()

# Common build configuration
add_executable(laplacian laplacian.c)
target_link_libraries(laplacian PRIVATE HYPREDRV::HYPREDRV)
hypredrv_add_hypre_build_dependency(laplacian)
if(COMMAND hypredrv_set_relative_install_rpath)
    hypredrv_set_relative_install_rpath(laplacian)
endif()

# Add opt-in OpenMP support for parallel assembly
if(NOT COMMAND hypredrv_link_example_omp)
    include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/HYPREDRV_Platform.cmake")
endif()
hypredrv_link_example_omp(laplacian)

# Apply sanitizer link flags if sanitizers are enabled
get_property(_sanitizer_enabled GLOBAL PROPERTY HYPREDRV_SANITIZER_ENABLED)
get_property(_sanitizer_flags GLOBAL PROPERTY HYPREDRV_SANITIZER_LINK_FLAGS)
if(_sanitizer_enabled AND _sanitizer_flags)
    foreach(flag IN LISTS _sanitizer_flags)
        target_link_options(laplacian PRIVATE ${flag})
    endforeach()
endif()

# Add an RPATH to the lib directory for MacOS (libraries are in lib/)
if(APPLE)
    target_link_options(laplacian PRIVATE  "-Wl,-rpath,${CMAKE_BINARY_DIR}/lib")
endif()

# Add the laplacian driver to the test suite when testing is enabled
if(HYPREDRV_ENABLE_TESTING)
    include(${CMAKE_SOURCE_DIR}/cmake/HYPREDRV_Testing.cmake)

    # 7-point stencil tests (default)
    add_executable_test(laplacian_7pt_test_1proc laplacian 1
        ARGS -n 6 6 6 -s 7 -ns 1 -v 1
        RUN_SERIAL
    )
    add_executable_test(laplacian_7pt_test_4proc laplacian 4
        ARGS -n 6 6 6 -P 2 2 1 -s 7 -ns 1 -v 1
    )

    # 19-point stencil tests
    add_executable_test(laplacian_19pt_test_1proc laplacian 1
        ARGS -n 6 6 6 -s 19 -ns 1 -v 1
        RUN_SERIAL
    )
    add_executable_test(laplacian_19pt_test_4proc laplacian 4
        ARGS -n 6 6 6 -P 2 2 1 -s 19 -ns 1 -v 1
    )

    # 27-point stencil tests
    add_executable_test(laplacian_27pt_test_1proc laplacian 1
        ARGS -n 6 6 6 -s 27 -ns 1 -v 1
        RUN_SERIAL
    )
    add_executable_test(laplacian_27pt_test_4proc laplacian 4
        ARGS -n 6 6 6 -P 2 2 1 -s 27 -ns 1 -v 1
    )

    # 125-point stencil tests
    add_executable_test(laplacian_125pt_test_1proc laplacian 1
        ARGS -n 6 6 6 -s 125 -ns 1 -v 1
        RUN_SERIAL
    )
    add_executable_test(laplacian_125pt_test_4proc laplacian 4
        ARGS -n 6 6 6 -P 2 2 1 -s 125 -ns 1 -v 1
    )

    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND AND MPIEXEC_EXECUTABLE)
        add_test(NAME laplacian_boundary_values
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_laplacian_boundaries.py
                    ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                    $<TARGET_FILE:laplacian> ${MPIEXEC_POSTFLAGS})
        hypredrv_append_test_environment(laplacian_boundary_values)
        hypredrv_maybe_disable_gpu_test(laplacian_boundary_values)
        hypredrv_set_gpu_test_resources(laplacian_boundary_values 2)
    endif()

    # Hypredrive CLI override pass-through test (-a requires -i)
    set(_laplacian_args_yaml "${CMAKE_CURRENT_BINARY_DIR}/laplacian_args.yml")
    file(WRITE "${_laplacian_args_yaml}" "solver: pcg\npreconditioner: amg\n")
    add_executable_test(laplacian_hypredrive_args laplacian 1
        ARGS -n 6 6 6 -s 7 -ns 1 -v 0 -i "${_laplacian_args_yaml}"
             -a --general:statistics on --solver:pcg:print_level 1
        RUN_SERIAL
        REQUIRE_CONTAINS
            "STATISTICS SUMMARY"
    )

    # Struct/SStruct objects and solvers (hypre >= 3.0.0). The driver
    # pins linear_system.interface to match the objects it builds.
    hypredrv_check_hypre_version(30000 0)
    if(HYPREDRV_HAVE_HYPRE_30000_DEV0)
        # Struct system with standalone PFMG (the driver's default)
        add_executable_test(laplacian_struct_pfmg_1proc laplacian 1
            ARGS -n 12 12 12 -m struct -ns 2 -v 1
            RUN_SERIAL
            REQUIRE_CONTAINS "converged"
            FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}|NOT converged"
        )
        add_executable_test(laplacian_struct_pfmg_4proc laplacian 4
            ARGS -n 12 12 12 -P 2 2 1 -m struct -ns 1 -v 1
            REQUIRE_CONTAINS "converged"
            FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}|NOT converged"
        )

        # Struct system with SMG-preconditioned PCG from a YAML file
        set(_laplacian_struct_yaml "${CMAKE_SOURCE_DIR}/examples/laplacian-struct.yml")
        add_executable_test(laplacian_struct_pcg_smg_4proc laplacian 4
            ARGS -n 12 12 12 -P 2 2 1 -m struct -ns 1 -v 1 -i "${_laplacian_struct_yaml}"
            REQUIRE_CONTAINS "converged"
            FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}|NOT converged"
        )

        # Single-part SStruct system with standalone SSAMG
        add_executable_test(laplacian_sstruct_ssamg_1proc laplacian 1
            ARGS -n 12 12 12 -m sstruct -ns 1 -v 1
            RUN_SERIAL
            REQUIRE_CONTAINS "converged"
            FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}|NOT converged"
        )

        # Adaptive mesh refinement: one SStruct part per level, solved by SSAMG
        add_executable_test(laplacian_amr_ssamg_1proc laplacian 1
            ARGS -n 12 10 8 -m sstruct -amr 1 -ns 2 -v 1
            RUN_SERIAL
            REQUIRE_CONTAINS "2 parts" "converged"
            FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}|NOT converged"
        )
        # hypre 3.2.1 aborts in parallel SSAMG setup (hypre_SStructMatmultCommunicate)
        # when a process owns boxes of one part but not of another on some level,
        # on CPU and GPU alike. The grids below avoid that; the sizes that GPU
        # builds scale them to do not, so these two keep their grid size.
        add_executable_test(laplacian_amr_ssamg_4proc laplacian 4
            ARGS -n 16 16 16 -P 2 2 1 -m sstruct -amr 2 -ns 1 -v 1
            FIXED_SIZE
            REQUIRE_CONTAINS "3 parts" "converged"
            FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}|NOT converged"
        )
        set(_laplacian_amr_yaml "${CMAKE_SOURCE_DIR}/examples/laplacian-amr.yml")
        add_executable_test(laplacian_amr_pcg_ssamg_8proc laplacian 8
            ARGS -n 16 16 16 -P 2 2 2 -m sstruct -amr 2 -ns 1 -v 1 -i "${_laplacian_amr_yaml}"
            FIXED_SIZE
            REQUIRE_CONTAINS "3 parts" "converged"
            FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}|NOT converged"
        )
    endif()
endif()

# Install the laplacian example binary when examples are built
install(TARGETS laplacian
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
