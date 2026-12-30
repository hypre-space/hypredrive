cmake_minimum_required(VERSION 3.21)
project(lidcavity C)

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
add_executable(lidcavity lidcavity.c)
target_link_libraries(lidcavity PRIVATE HYPREDRV::HYPREDRV m)
hypredrv_add_hypre_build_dependency(lidcavity)
if(COMMAND hypredrv_set_relative_install_rpath)
    hypredrv_set_relative_install_rpath(lidcavity)
endif()

# Apply sanitizer link flags if sanitizers are enabled
get_property(_sanitizer_enabled GLOBAL PROPERTY HYPREDRV_SANITIZER_ENABLED)
get_property(_sanitizer_flags GLOBAL PROPERTY HYPREDRV_SANITIZER_LINK_FLAGS)
if(_sanitizer_enabled AND _sanitizer_flags)
    foreach(flag IN LISTS _sanitizer_flags)
        target_link_options(lidcavity PRIVATE ${flag})
    endforeach()
endif()

# Add an RPATH to the lib directory for MacOS (libraries are in lib/)
if(APPLE)
    target_link_options(lidcavity PRIVATE  "-Wl,-rpath,${CMAKE_BINARY_DIR}/lib")
endif()

# Add the elasticity driver to the test suite when testing is enabled
if(HYPREDRV_ENABLE_TESTING)
    include(${CMAKE_SOURCE_DIR}/cmake/HYPREDRV_Testing.cmake)
    set(_lidcavity_print_system_test_dir
        ${CMAKE_CURRENT_BINARY_DIR}/print_system_threshold_test)
    set(_lidcavity_adaptive_reuse_test_dir
        ${CMAKE_CURRENT_BINARY_DIR}/adaptive_reuse_test)
    file(MAKE_DIRECTORY ${_lidcavity_print_system_test_dir})
    file(MAKE_DIRECTORY ${_lidcavity_adaptive_reuse_test_dir})
    if(HYPREDRV_HAVE_HYPRE_23000_DEV0)
        add_executable_test(lidcavity_test_1proc lidcavity 1
            ARGS -v 1 -n 12 12 -dt 0.1 -tf 0.3
            RUN_SERIAL
        )
        add_executable_test(lidcavity_test_4proc lidcavity 4
            ARGS -v 1 -n 12 12 -P 2 2 -dt 0.1 -tf 0.3
        )
        add_executable_test(lidcavity_stats_path_1proc lidcavity 1
            ARGS -v 1 -n 12 12 -dt 0.1 -tf 0.2
            RUN_SERIAL
            REQUIRE_CONTAINS
                "STATISTICS SUMMARY:"
                "Path"
                "1.1.1"
        )
        if(HYPREDRV_HAVE_HYPRE_30100_DEV55)
            add_executable_test(lidcavity_test_schwarz_ras_iluk_1proc lidcavity 1
                ARGS -v 1 -n 12 12 -dt 0.1 -tf 0.3
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-schwarz-ras-iluk.yml
                RUN_SERIAL
            )
            if(HYPREDRV_HAVE_HYPRE_USING_DSUPERLU)
                add_executable_test(lidcavity_test_schwarz_ras_spdirect_1proc lidcavity 1
                    ARGS -v 1 -n 12 12 -dt 0.1 -tf 0.3
                         -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-schwarz-ras-spdirect.yml
                    RUN_SERIAL
                )
            endif()
        endif()
    endif()
    if(HYPREDRV_HAVE_HYPRE_30100_DEV5)
        add_executable_test(lidcavity_test_mgr_1proc lidcavity 1
            ARGS -v 1 -n 12 12 -dt 0.1 -tf 0.3 -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr.yml
            RUN_SERIAL
        )
        # Q2-Q1 (Taylor-Hood): unpinned pressure handled by the null space
        # projection; uses the built-in two-level MGR default configuration
        add_executable_test(lidcavity_test_q2q1_mgr_1proc lidcavity 1
            ARGS -v 1 -disc q2q1 -n 12 12 -dt 0.1 -tf 0.3
            RUN_SERIAL
        )
        add_executable_test(lidcavity_test_print_1proc lidcavity 1
            ARGS -v 0 -n 12 12 -dt 0.1 -tf 0.3
                 -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-print-system.yml
            WORKING_DIRECTORY ${_lidcavity_print_system_test_dir}
            REQUIRE_PATHS
                print-trigger-dumps/lidcavity-print-system/systems_index.txt
                print-trigger-dumps/lidcavity-print-system/ls_00000/metadata.txt
            RUN_SERIAL
        )
        add_executable_test(lidcavity_test_adaptive_reuse_1proc lidcavity 1
            ARGS -v 0 -n 12 12 -dt 0.1 -tf 0.3
                 -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-adaptive-reuse.yml
            WORKING_DIRECTORY ${_lidcavity_adaptive_reuse_test_dir}
            REQUIRE_CONTAINS
                "adaptive reuse decision"
                "rebuild=0"
                "rebuild=1"
            RUN_SERIAL
        )
        hypredrv_append_test_environment(lidcavity_test_adaptive_reuse_1proc
            "HYPREDRV_LOG_LEVEL=2")
        if(HYPREDRV_HAVE_HYPRE_30201_DEV12)
            # The driver assembles the pressure operators for hypre's PCD solver.
            add_executable_test(lidcavity_test_mgr_pcd_1proc lidcavity 1
                ARGS -v 1 -n 12 12 -dt 0.1 -tf 0.3 -pcd
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-pcd.yml
                RUN_SERIAL
            )
            add_executable_test(lidcavity_test_mgr_pcd_4proc lidcavity 4
                ARGS -v 1 -n 12 12 -P 2 2 -dt 0.1 -tf 0.3 -pcd
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-pcd.yml
            )
            # PCD on the Q2-Q1 (Taylor-Hood) discretization, with a PCG(+AMG)
            # solver for the SPD pressure-Laplacian (Ap) block.
            add_executable_test(lidcavity_test_mgr_pcd_q2q1_1proc lidcavity 1
                ARGS -v 1 -disc q2q1 -n 12 12 -dt 0.1 -tf 0.3 -pcd
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-pcd-q2q1.yml
                RUN_SERIAL
            )
            add_executable_test(lidcavity_test_mgr_pcd_q2q1_4proc lidcavity 4
                ARGS -v 1 -disc q2q1 -n 12 12 -P 2 2 -dt 0.1 -tf 0.3 -pcd
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-pcd-q2q1.yml
            )
            # Convection-dominated velocity block: a velocity solver that is not
            # robust makes every linear solve after the first hit the iteration limit
            add_executable_test(lidcavity_test_mgr_pcd_q2q1_re1000_1proc lidcavity 1
                ARGS -v 1 -disc q2q1 -Re 1000 -n 17 17 -dt 3.125 -tf 3.125 -pcd
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-pcd-q2q1.yml
                RUN_SERIAL FIXED_SIZE
            )
            # The augmented Lagrangian solver takes about 10 iterations for each solve
            add_executable_test(lidcavity_test_mgr_al_q2q1_re1000_1proc lidcavity 1
                ARGS -v 1 -disc q2q1 -Re 1000 -n 17 17 -dt 3.125 -tf 3.125 -al 0.1
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-al-q2q1.yml
                RUN_SERIAL FIXED_SIZE
            )
            add_executable_test(lidcavity_test_mgr_al_q2q1_re1000_4proc lidcavity 4
                ARGS -v 1 -disc q2q1 -Re 1000 -n 17 17 -P 2 2 -dt 3.125 -tf 3.125 -al 0.1
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-al-q2q1.yml
                FIXED_SIZE
            )
            add_executable_test(lidcavity_test_mgr_al_q2q1_3d_1proc lidcavity 1
                ARGS -v 1 --dim 3 -disc q2q1 -Re 1000 -n 5 5 5 -dt 1 -tf 1 -al 0.1
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-al-q2q1-3d.yml
                RUN_SERIAL FIXED_SIZE
            )
            foreach(_al_test IN ITEMS lidcavity_test_mgr_al_q2q1_re1000_1proc
                    lidcavity_test_mgr_al_q2q1_re1000_4proc
                    lidcavity_test_mgr_al_q2q1_3d_1proc)
                if(TEST ${_al_test})
                    set_property(TEST ${_al_test} APPEND PROPERTY
                        FAIL_REGULAR_EXPRESSION "Lin:[ \t]*([2-9][0-9]|[0-9][0-9][0-9])")
                endif()
            endforeach()
            add_executable_test(lidcavity_test_mgr_pcd_3d_1proc lidcavity 1
                ARGS --dim 3 -n 6 6 6 -dt 0.1 -tf 0.1 -pcd
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-pcd-3d.yml
            )
            add_executable_test(lidcavity_test_mgr_pcd_q2q1_3d_1proc lidcavity 1
                ARGS -v 1 --dim 3 -disc q2q1 -Re 400 -n 5 5 5 -dt 1 -tf 1 -pcd
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-pcd-q2q1-3d.yml
                RUN_SERIAL FIXED_SIZE
            )
            if(HYPREDRV_HAVE_HYPRE_30100_DEV50 AND NOT _hypredrv_gpu_enabled)
                # The energy guards the viscous, convective and lid terms of the operator
                add_executable_test(lidcavity_test_rt0_1proc lidcavity 1
                    ARGS --dim 3 -disc rt0 -al 1 -n 7 7 7 -dt 0.1 -tf 0.2 -v 1
                    REQUIRE_CONTAINS "Final kinetic energy: 5.662"
                )
                add_executable_test(lidcavity_test_rt0_4proc lidcavity 4
                    ARGS --dim 3 -disc rt0 -al 1 -n 7 7 7 -P 2 2 1 -dt 0.1 -tf 0.2 -v 1
                    REQUIRE_CONTAINS "Final kinetic energy: 5.662"
                )
                foreach(_rt0_test IN ITEMS lidcavity_test_rt0_1proc lidcavity_test_rt0_4proc)
                    if(TEST ${_rt0_test})
                        set_property(TEST ${_rt0_test} APPEND PROPERTY
                            FAIL_REGULAR_EXPRESSION "Lin:[ \t]*300")
                    endif()
                endforeach()
                add_executable_test(lidcavity_test_rt0_ads_reuse_1proc lidcavity 1
                    ARGS --dim 3 -disc rt0 -al 1 -n 5 5 5 -dt 0.1 -tf 0.2
                         -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-rt0-ads-reuse.yml
                    REQUIRE_CONTAINS "sets the component up every time"
                )
                hypredrv_append_test_environment(lidcavity_test_rt0_ads_reuse_1proc
                    "HYPREDRV_LOG_LEVEL=2")
            endif()
            foreach(_pcd_test IN ITEMS lidcavity_test_mgr_pcd_1proc
                    lidcavity_test_mgr_pcd_3d_1proc
                    lidcavity_test_mgr_pcd_q2q1_3d_1proc
                    lidcavity_test_mgr_pcd_4proc lidcavity_test_mgr_pcd_q2q1_1proc
                    lidcavity_test_mgr_pcd_q2q1_4proc
                    lidcavity_test_mgr_pcd_q2q1_re1000_1proc)
                if(TEST ${_pcd_test})
                    set_property(TEST ${_pcd_test} APPEND PROPERTY
                        FAIL_REGULAR_EXPRESSION "Lin:[ \t]*200")
                endif()
            endforeach()
        endif()
        if(HYPREDRV_HAVE_HYPRE_30100_DEV55)
            add_executable_test(lidcavity_test_mgr_schwarz_frelax_iluk_1proc lidcavity 1
                ARGS -v 1 -n 12 12 -dt 0.1 -tf 0.3
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-schwarz-frelax-iluk.yml
                RUN_SERIAL
            )
            add_executable_test(lidcavity_test_mgr_schwarz_grelax_iluk_1proc lidcavity 1
                ARGS -v 1 -n 12 12 -dt 0.1 -tf 0.3
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-schwarz-grelax-iluk.yml
                RUN_SERIAL
            )
            add_executable_test(lidcavity_test_mgr_schwarz_coarsest_iluk_1proc lidcavity 1
                ARGS -v 1 -n 12 12 -dt 0.1 -tf 0.3
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-schwarz-coarsest-iluk.yml
                RUN_SERIAL
            )
            if(HYPREDRV_HAVE_HYPRE_DEVELOP_NUMBER)
                add_executable_test(lidcavity_test_mgr_schwarz_frelax_iluk_4proc lidcavity 4
                    ARGS -v 1 -n 12 12 -P 2 2 -dt 0.1 -tf 0.3
                         -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-schwarz-frelax-iluk.yml
                )
                add_executable_test(lidcavity_test_mgr_schwarz_grelax_iluk_4proc lidcavity 4
                    ARGS -v 1 -n 12 12 -P 2 2 -dt 0.1 -tf 0.3
                         -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-schwarz-grelax-iluk.yml
                )
                add_executable_test(lidcavity_test_mgr_schwarz_coarsest_iluk_4proc lidcavity 4
                    ARGS -v 1 -n 12 12 -P 2 2 -dt 0.1 -tf 0.3
                         -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-schwarz-coarsest-iluk.yml
                )
            endif()
            if(HYPREDRV_HAVE_HYPRE_USING_DSUPERLU)
                add_executable_test(lidcavity_test_mgr_schwarz_frelax_spdirect_1proc lidcavity 1
                    ARGS -v 1 -n 12 12 -dt 0.1 -tf 0.3
                         -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-schwarz-frelax-spdirect.yml
                    RUN_SERIAL
                )
                if(HYPREDRV_HAVE_HYPRE_DEVELOP_NUMBER)
                    add_executable_test(lidcavity_test_mgr_schwarz_frelax_spdirect_4proc lidcavity 4
                        ARGS -v 1 -n 12 12 -P 2 2 -dt 0.1 -tf 0.3
                             -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-schwarz-frelax-spdirect.yml
                    )
                endif()
            endif()
        endif()
        if(HYPREDRV_HAVE_HYPRE_DEVELOP_NUMBER)
            add_executable_test(lidcavity_test_mgr_4proc lidcavity 4
              ARGS -v 1 -n 12 12 -P 2 2 -dt 0.1 -tf 0.3 -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr.yml
            )
            add_executable_test(lidcavity_test_q2q1_mgr_4proc lidcavity 4
              ARGS -v 1 -disc q2q1 -n 12 12 -P 2 2 -dt 0.1 -tf 0.3
            )
        else()
            message(STATUS
                "Skipping lidcavity_test_mgr_4proc for exact Hypre v3.1.0 "
                "due to an upstream MPI MGR failure"
            )
        endif()
        if(HYPREDRV_HAVE_HYPRE_30201_DEV5)
            # MGR setup statistics combined with solver setup reuse
            add_executable_test(lidcavity_test_mgr_reuse_stats_4proc lidcavity 4
                ARGS -v 1 -n 12 12 -P 2 2 -dt 0.1 -tf 0.3
                     -i ${CMAKE_CURRENT_SOURCE_DIR}/fgmres-mgr-reuse-stats.yml
            )
        endif()
    endif()
endif()

# Install the elasticity example binary when examples are built
install(TARGETS lidcavity
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
