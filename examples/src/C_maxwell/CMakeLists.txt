cmake_minimum_required(VERSION 3.12)
project(maxwell C)

# Disallow in-source builds
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
   message(FATAL_ERROR "In-source builds are not allowed. Please create a separate build directory and run CMake from there.")
endif()

set(CMAKE_C_STANDARD 99)

# Check if we're building as part of the main project
if(NOT TARGET HYPREDRV::HYPREDRV)
    # Standalone build - try to find installed HYPREDRV
    find_package(HYPREDRV REQUIRED)
endif()

# Common build configuration
add_executable(maxwell maxwell.c)
target_link_libraries(maxwell PRIVATE HYPREDRV::HYPREDRV)
hypredrv_add_hypre_build_dependency(maxwell)
if(COMMAND hypredrv_set_relative_install_rpath)
    hypredrv_set_relative_install_rpath(maxwell)
endif()

# Apply sanitizer link flags if sanitizers are enabled
get_property(_sanitizer_enabled GLOBAL PROPERTY HYPREDRV_SANITIZER_ENABLED)
get_property(_sanitizer_flags GLOBAL PROPERTY HYPREDRV_SANITIZER_LINK_FLAGS)
if(_sanitizer_enabled AND _sanitizer_flags)
    foreach(flag IN LISTS _sanitizer_flags)
        target_link_options(maxwell PRIVATE ${flag})
    endforeach()
endif()

# Add an RPATH to the lib directory for MacOS (libraries are in lib/)
if(APPLE)
    target_link_options(maxwell PRIVATE  "-Wl,-rpath,${CMAKE_BINARY_DIR}/lib")
endif()

# Add the maxwell driver to the test suite when testing is enabled
if(HYPREDRV_ENABLE_TESTING)
    include(${CMAKE_SOURCE_DIR}/cmake/HYPREDRV_Testing.cmake)
    add_executable_test(maxwell_test_1proc maxwell 1
        ARGS -n 9 9 9 -ns 1 -v 1
        RUN_SERIAL
    )
    add_executable_test(maxwell_test_4proc maxwell 4
        ARGS -n 9 9 9 -P 2 2 1 -ns 1 -v 1
    )
    if(HYPREDRV_HAVE_HYPRE_MIXED_PRECISION AND HYPREDRV_HAVE_HYPRE_30200_DEV0
       AND NOT HYPREDRV_HAVE_HYPRE_USING_GPU)
        # Regression for the AMS single-precision auxiliary-operator conversion
        # (discrete gradient + coordinate vectors are cloned to the solver
        # precision; see PreconAttachConvertedAuxOperators in
        # src/internal/precon.c). This exercises the mixed-precision
        # create/convert/free path that the default double AMS tests never
        # reach. Without the conversion PCG needs about 100 iterations instead
        # of fewer than 10, so the input caps max_iter at 30 and the driver's
        # non-convergence warning fails the test. Two solves (-ns 2) also cover
        # the repeated-solve path.
        add_executable_test(maxwell_test_mixed_precision maxwell 1
            ARGS -i examples/src/C_maxwell/pcg-ams-single.yml -n 9 9 9 -ns 2 -v 1
            REQUIRE_CONTAINS "STATISTICS SUMMARY"
            FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}|did not converge"
            RUN_SERIAL
        )
    endif()
    # AMS as the solver (no preconditioner section)
    add_executable_test(maxwell_ams_solver_1proc maxwell 1
        ARGS -n 9 9 9 -ns 1 -v 1 -i ${CMAKE_CURRENT_SOURCE_DIR}/ams-solver.yml
        RUN_SERIAL
    )
    add_executable_test(maxwell_ams_solver_4proc maxwell 4
        ARGS -n 9 9 9 -P 2 2 1 -ns 1 -v 1 -i ${CMAKE_CURRENT_SOURCE_DIR}/ams-solver.yml
    )
endif()

# Install the maxwell example binary when examples are built
install(TARGETS maxwell
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
