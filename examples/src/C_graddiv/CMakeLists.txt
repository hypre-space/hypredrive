cmake_minimum_required(VERSION 3.12)
project(graddiv C)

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
add_executable(graddiv graddiv.c)
target_link_libraries(graddiv PRIVATE HYPREDRV::HYPREDRV)
hypredrv_add_hypre_build_dependency(graddiv)
if(COMMAND hypredrv_set_relative_install_rpath)
    hypredrv_set_relative_install_rpath(graddiv)
endif()

# Apply sanitizer link flags if sanitizers are enabled
get_property(_sanitizer_enabled GLOBAL PROPERTY HYPREDRV_SANITIZER_ENABLED)
get_property(_sanitizer_flags GLOBAL PROPERTY HYPREDRV_SANITIZER_LINK_FLAGS)
if(_sanitizer_enabled AND _sanitizer_flags)
    foreach(flag IN LISTS _sanitizer_flags)
        target_link_options(graddiv PRIVATE ${flag})
    endforeach()
endif()

# Add an RPATH to the lib directory for MacOS (libraries are in lib/)
if(APPLE)
    target_link_options(graddiv PRIVATE  "-Wl,-rpath,${CMAKE_BINARY_DIR}/lib")
endif()

# Add the graddiv driver to the test suite when testing is enabled
if(HYPREDRV_ENABLE_TESTING)
    include(${CMAKE_SOURCE_DIR}/cmake/HYPREDRV_Testing.cmake)
    add_executable_test(graddiv_test_1proc graddiv 1
        ARGS -n 9 9 9 -ns 1 -v 1
        RUN_SERIAL
    )
    if(HYPREDRV_HAVE_HYPRE_30100_DEV50 AND NOT _hypredrv_gpu_enabled)
        add_executable_test(graddiv_test_ads_stokes_1proc graddiv 1
            ARGS -stokes -n 5 5 5 -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-ads-stokes.yml
        )
        # -stokes without -i uses the built-in MGR configuration
        add_executable_test(graddiv_test_stokes_default_1proc graddiv 1
            ARGS -stokes -n 5 5 5
        )
        foreach(_stokes_test IN ITEMS graddiv_test_ads_stokes_1proc
                graddiv_test_stokes_default_1proc)
            if(TEST ${_stokes_test})
                set_property(TEST ${_stokes_test} APPEND PROPERTY
                    FAIL_REGULAR_EXPRESSION "did not converge" "200 *[|]")
            endif()
        endforeach()
    endif()
    add_executable_test(graddiv_test_4proc graddiv 4
        ARGS -n 9 9 9 -P 2 2 1 -ns 1 -v 1
    )
    if(HYPREDRV_HAVE_HYPRE_MIXED_PRECISION AND HYPREDRV_HAVE_HYPRE_30200_DEV0
       AND NOT HYPREDRV_HAVE_HYPRE_USING_GPU)
        # Regression for the ADS single-precision auxiliary-operator conversion
        # (discrete gradient + discrete curl + coordinate vectors are cloned to
        # the solver precision; see PreconAttachConvertedAuxOperators in
        # src/internal/precon.c). Without the conversion PCG needs about 150
        # iterations instead of fewer than 10, so the input caps max_iter at 30
        # and the driver's non-convergence warning fails the test.
        add_executable_test(graddiv_test_mixed_precision graddiv 1
            ARGS -i examples/src/C_graddiv/pcg-ads-single.yml -n 9 9 9 -ns 2 -v 1
            REQUIRE_CONTAINS "STATISTICS SUMMARY"
            FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}|did not converge"
            RUN_SERIAL
        )
    endif()
    # ADS as the solver (no preconditioner section)
    add_executable_test(graddiv_ads_solver_1proc graddiv 1
        ARGS -n 9 9 9 -ns 1 -v 1 -i ${CMAKE_CURRENT_SOURCE_DIR}/ads-solver.yml
        RUN_SERIAL
    )
    add_executable_test(graddiv_ads_solver_4proc graddiv 4
        ARGS -n 9 9 9 -P 2 2 1 -ns 1 -v 1 -i ${CMAKE_CURRENT_SOURCE_DIR}/ads-solver.yml
    )
endif()

# Install the graddiv example binary when examples are built
install(TARGETS graddiv
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
