# Unit tests for hypredrive

# Internal headers must stand alone and must not acquire the public API, even
# through a transitive include. Generate one translation unit per header so
# include order cannot hide a missing dependency.
file(GLOB _hypredrv_private_headers CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/include/internal/*.h"
    "${CMAKE_SOURCE_DIR}/src/internal/*.h")
set(_hypredrv_header_checks "")
foreach(_header IN LISTS _hypredrv_private_headers)
    file(RELATIVE_PATH _header_relative "${CMAKE_SOURCE_DIR}" "${_header}")
    string(MAKE_C_IDENTIFIER "${_header_relative}" _header_id)
    set(_check_source "${CMAKE_CURRENT_BINARY_DIR}/header-checks/${_header_id}.c")
    file(GENERATE OUTPUT "${_check_source}" CONTENT
        "#include \"${_header}\"\n#ifdef HYPREDRV_HEADER\n#error Internal headers must not include HYPREDRV.h\n#endif\n")
    list(APPEND _hypredrv_header_checks "${_check_source}")
endforeach()
add_library(test_internal_headers OBJECT ${_hypredrv_header_checks})
target_include_directories(test_internal_headers PRIVATE "${CMAKE_SOURCE_DIR}/src/internal")
target_link_libraries(test_internal_headers PRIVATE ${HYPREDRV_INTERNAL_LINK_TARGET})
hypredrv_add_hypre_build_dependency(test_internal_headers)

# Helper function to set up test executable with proper RPATH
# Similar to hypredrive executable - link directly to both HYPREDRV and HYPRE
function(setup_test_executable target_name source_file)
    if(HYPREDRV_ENABLE_COVERAGE)
        add_executable(${target_name} ${source_file} "${CMAKE_SOURCE_DIR}/tests/test_coverage_init.c")
        target_compile_definitions(${target_name} PRIVATE HYPREDRV_COVERAGE_TESTS=1)
    else()
        add_executable(${target_name} ${source_file})
    endif()

    target_include_directories(${target_name}
        PRIVATE
            ${CMAKE_SOURCE_DIR}/src
            ${CMAKE_SOURCE_DIR}/src/internal
            ${CMAKE_SOURCE_DIR}/include/internal)

    # Provide an absolute source dir path to tests (avoids dependence on CTest
    # working directory and prevents relative-path flakiness across tests).
    target_compile_definitions(${target_name} PRIVATE HYPREDRIVE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

    # Link to both HYPREDRV and HYPRE, same as hypredrive executable does
    target_link_libraries(${target_name} PRIVATE ${HYPREDRV_INTERNAL_LINK_TARGET})
    hypredrv_add_hypre_build_dependency(${target_name})

    # Apply sanitizer link flags if sanitizers are enabled
    # This ensures the sanitizer runtime libraries are linked
    get_property(_sanitizer_enabled GLOBAL PROPERTY HYPREDRV_SANITIZER_ENABLED)
    get_property(_sanitizer_flags GLOBAL PROPERTY HYPREDRV_SANITIZER_LINK_FLAGS)
    if(_sanitizer_enabled AND _sanitizer_flags)
        foreach(flag IN LISTS _sanitizer_flags)
            target_link_options(${target_name} PRIVATE ${flag})
        endforeach()
    endif()

    # Add an RPATH to the lib directory for MacOS (libraries are in lib/)
    if(APPLE)
        target_link_options(${target_name} PRIVATE  "-Wl,-rpath,${CMAKE_BINARY_DIR}/lib")
    endif()
endfunction()

# Add a unit test with stable working directory and robust failure detection.
# Some MPI abort paths can (incorrectly) return exit code 0 depending on the MPI
# implementation; catch these via output regex as well.
function(add_unit_test test_name target_name)
    set(_work_dir "${CMAKE_CURRENT_BINARY_DIR}/work/${test_name}")
    file(MAKE_DIRECTORY "${_work_dir}")
    add_test(NAME ${test_name} COMMAND ${target_name})
    set_tests_properties(${test_name}
        PROPERTIES
            WORKING_DIRECTORY "${_work_dir}"
            FAIL_REGULAR_EXPRESSION "HYPREDRIVE Failure!!!|Abort\\("
            SKIP_RETURN_CODE 77
            LABELS "unit"
    )
    if(COMMAND hypredrv_maybe_disable_gpu_test)
        hypredrv_maybe_disable_gpu_test(${test_name})
    endif()
    if(COMMAND hypredrv_append_test_environment)
        hypredrv_append_test_environment(${test_name})
    endif()

    # When running with sanitizers, suppress known external leaks (MPI runtime, etc.)
    # so unit tests fail only on leaks in hypredrive itself.
    get_property(_sanitizer_enabled GLOBAL PROPERTY HYPREDRV_SANITIZER_ENABLED)
    if(_sanitizer_enabled AND EXISTS "${CMAKE_SOURCE_DIR}/.github/lsan.supp")
        if(COMMAND hypredrv_append_test_environment)
            hypredrv_append_test_environment(${test_name}
                "LSAN_OPTIONS=suppressions=${CMAKE_SOURCE_DIR}/.github/lsan.supp")
        else()
            set_tests_properties(${test_name}
                PROPERTIES
                    ENVIRONMENT "LSAN_OPTIONS=suppressions=${CMAKE_SOURCE_DIR}/.github/lsan.supp"
            )
        endif()
    endif()
endfunction()

function(register_unit_test_case target_name source_file)
    cmake_parse_arguments(UNIT_CASE "RUN_SERIAL" "" "" ${ARGN})

    setup_test_executable(${target_name} ${source_file})

    string(REGEX REPLACE "^test_" "" _unit_suffix "${target_name}")
    set(_unit_test_name "unit_test_${_unit_suffix}")
    add_unit_test(${_unit_test_name} ${target_name})

    if(UNIT_CASE_RUN_SERIAL)
        set_tests_properties(${_unit_test_name} PROPERTIES RUN_SERIAL TRUE)
    endif()
endfunction()

# Table-driven unit-test registration:
#   target|source|run_serial
set(_hypredrv_unit_test_cases
    "test_utils|test_utils.c|FALSE"
    "test_containers|test_containers.c|FALSE"
    "test_yaml|test_yaml.c|FALSE"
    "test_error|test_error.c|FALSE"
    "test_logging|test_logging.c|FALSE"
    "test_field|test_field.c|FALSE"
    "test_help|test_help.c|FALSE"
    "test_runtime|test_runtime.c|FALSE"
    "test_args|test_args.c|FALSE"
    "test_precon|test_precon.c|TRUE"
    "test_parser|test_parser.c|TRUE"
    "test_krylov|test_krylov.c|TRUE"
    "test_mgr_nested_yaml|test_mgr_nested_yaml.c|TRUE"
    "test_solver|test_solver.c|TRUE"
    "test_hypredrv|test_hypredrv.c|TRUE"
    "test_review|test_review.c|TRUE"
    "test_api_contract|test_api_contract.c|TRUE"
    "test_comp|test_comp.c|FALSE"
    "test_matrix|test_matrix.c|TRUE"
    "test_lsseq|test_lsseq.c|TRUE"
    "test_vector|test_vector.c|TRUE"
    "test_eigspec|test_eigspec.c|FALSE"
    "test_linsys|test_linsys.c|TRUE"
    "test_stats|test_stats.c|TRUE"
    "test_presets|test_presets.c|FALSE"
    "test_dof_labels|test_dof_labels.c|TRUE"
    "test_setmatrix_from_csr|test_setmatrix_from_csr.c|TRUE"
    "test_init_guess|test_init_guess.c|TRUE"
    "test_state_vectors|test_state_vectors.c|TRUE"
    "test_nullspace|test_nullspace.c|TRUE"
    "test_solution|test_solution.c|TRUE"
    "test_aux_operators|test_aux_operators.c|TRUE"
    "test_dofmap|test_dofmap.c|TRUE"
)

foreach(_case IN LISTS _hypredrv_unit_test_cases)
    string(REPLACE "|" ";" _parts "${_case}")
    list(GET _parts 0 _target)
    list(GET _parts 1 _source)
    list(GET _parts 2 _run_serial)

    if(_run_serial STREQUAL "TRUE")
        register_unit_test_case(${_target} ${_source} RUN_SERIAL)
    else()
        register_unit_test_case(${_target} ${_source})
    endif()
endforeach()

if(HYPREDRV_ENABLE_MUMPS)
    target_link_libraries(test_parser PRIVATE HYPREDRV::MUMPS)
endif()

find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    # Regenerate and compile the actual README code, including future edits.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/README.md" "${CMAKE_CURRENT_SOURCE_DIR}/generate_readme_example.py")
    execute_process(COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/generate_readme_example.py"
        "${CMAKE_SOURCE_DIR}/README.md" "${CMAKE_CURRENT_BINARY_DIR}/readme_example.c"
        COMMAND_ERROR_IS_FATAL ANY)
    setup_test_executable(test_readme_example "${CMAKE_CURRENT_BINARY_DIR}/readme_example.c")
    target_include_directories(test_readme_example PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    add_unit_test(unit_test_readme_example test_readme_example)
    add_test(
        NAME unit_test_parse_logs
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_parse_logs.py
    )
    set_tests_properties(unit_test_parse_logs PROPERTIES LABELS "unit")
endif()

setup_test_executable(test_linsys_print_mpi test_linsys_print_mpi.c)
add_executable_test(linsys_print_mpi_2proc test_linsys_print_mpi 2 RUN_SERIAL)

setup_test_executable(test_matrix_mpi test_matrix_mpi.c)
add_executable_test(matrix_mpi_2proc test_matrix_mpi 2 RUN_SERIAL)

setup_test_executable(test_vector_mpi test_vector_mpi.c)
add_executable_test(vector_mpi_2proc test_vector_mpi 2 RUN_SERIAL)

setup_test_executable(test_lsseq_mpi test_lsseq_mpi.c)
add_executable_test(lsseq_mpi_2proc test_lsseq_mpi 2 RUN_SERIAL)

setup_test_executable(test_args_mpi test_args_mpi.c)
add_executable_test(args_mpi_2proc test_args_mpi 2 RUN_SERIAL)
add_executable_test(args_mpi_4proc test_args_mpi 4 RUN_SERIAL)
set_tests_properties(args_mpi_2proc args_mpi_4proc PROPERTIES TIMEOUT 30)
set_property(TEST args_mpi_2proc args_mpi_4proc APPEND PROPERTY FAIL_REGULAR_EXPRESSION "FAIL:")

setup_test_executable(test_hypredrv_mpi test_hypredrv_mpi.c)
add_executable_test(hypredrv_mpi_2proc test_hypredrv_mpi 2 RUN_SERIAL)
add_executable_test(hypredrv_mpi_4proc test_hypredrv_mpi 4 RUN_SERIAL)
set_tests_properties(hypredrv_mpi_2proc PROPERTIES TIMEOUT 30)
# The full collective/error-recovery suite can oversubscribe small CI runners.
set_tests_properties(hypredrv_mpi_4proc PROPERTIES TIMEOUT 120)
set_property(TEST hypredrv_mpi_2proc hypredrv_mpi_4proc APPEND PROPERTY FAIL_REGULAR_EXPRESSION "FAIL:")

setup_test_executable(test_setmatrix_from_csr_mpi test_setmatrix_from_csr_mpi.c)
add_executable_test(setmatrix_from_csr_mpi_2proc test_setmatrix_from_csr_mpi 2 RUN_SERIAL)
add_executable_test(setmatrix_from_csr_mpi_4proc test_setmatrix_from_csr_mpi 4 RUN_SERIAL)
set_tests_properties(setmatrix_from_csr_mpi_2proc setmatrix_from_csr_mpi_4proc PROPERTIES TIMEOUT 30)

add_executable_test(state_vectors_mpi_2proc test_state_vectors 2 RUN_SERIAL)
add_executable_test(state_vectors_mpi_4proc test_state_vectors 4 RUN_SERIAL)
set_tests_properties(state_vectors_mpi_2proc state_vectors_mpi_4proc PROPERTIES TIMEOUT 30)

add_executable_test(nullspace_mpi_2proc test_nullspace 2 RUN_SERIAL)
add_executable_test(nullspace_mpi_4proc test_nullspace 4 RUN_SERIAL)
set_tests_properties(nullspace_mpi_2proc nullspace_mpi_4proc PROPERTIES TIMEOUT 30)

add_executable_test(solution_mpi_2proc test_solution 2 RUN_SERIAL)
add_executable_test(solution_mpi_4proc test_solution 4 RUN_SERIAL)
set_tests_properties(solution_mpi_2proc solution_mpi_4proc PROPERTIES TIMEOUT 30)
set_property(TEST solution_mpi_2proc solution_mpi_4proc APPEND PROPERTY FAIL_REGULAR_EXPRESSION "FAIL:")

add_executable_test(aux_operators_mpi_2proc test_aux_operators 2 RUN_SERIAL)
set_tests_properties(aux_operators_mpi_2proc PROPERTIES TIMEOUT 30)
set_property(TEST aux_operators_mpi_2proc APPEND PROPERTY FAIL_REGULAR_EXPRESSION "FAIL:")

add_executable_test(dofmap_mpi_2proc test_dofmap 2 RUN_SERIAL)
set_tests_properties(dofmap_mpi_2proc PROPERTIES TIMEOUT 30)
set_property(TEST dofmap_mpi_2proc APPEND PROPERTY FAIL_REGULAR_EXPRESSION "FAIL:")

add_executable_test(containers_mpi_2proc test_containers 2 RUN_SERIAL)
set_tests_properties(containers_mpi_2proc PROPERTIES LABELS "unit;mpi" TIMEOUT 30)

if(HYPREDRV_ENABLE_EIGSPEC)
    setup_test_executable(test_eigspec_mpi test_eigspec_mpi.c)
    add_executable_test(eigspec_mpi_2proc test_eigspec_mpi 2 RUN_SERIAL)
    add_executable_test(eigspec_mpi_4proc test_eigspec_mpi 4 RUN_SERIAL)
    set_tests_properties(eigspec_mpi_2proc eigspec_mpi_4proc PROPERTIES TIMEOUT 30)
endif()

if(HYPREDRV_ENABLE_DSUPERLU OR HYPREDRV_ENABLE_MUMPS)
    add_executable_test(mgr_direct_mpi_4proc test_krylov 4 RUN_SERIAL ARGS --direct)
    set_tests_properties(mgr_direct_mpi_4proc PROPERTIES TIMEOUT 90)
    setup_test_executable(test_direct_mpi test_direct_mpi.c)
    foreach(_ranks IN ITEMS 1 2 4)
        add_executable_test(direct_mpi_${_ranks}proc test_direct_mpi ${_ranks} RUN_SERIAL)
        set_tests_properties(direct_mpi_${_ranks}proc PROPERTIES TIMEOUT 90)
        set_property(TEST direct_mpi_${_ranks}proc APPEND PROPERTY FAIL_REGULAR_EXPRESSION "FAIL:")
        if(_hypredrv_gpu_enabled)
            add_executable_test(direct_device_mpi_${_ranks}proc test_direct_mpi ${_ranks}
                RUN_SERIAL ARGS --device)
            # Unlike the other unit-test drivers, this variant runs on the GPU.
            hypredrv_set_gpu_test_resources(direct_device_mpi_${_ranks}proc ${_ranks})
            set_tests_properties(direct_device_mpi_${_ranks}proc PROPERTIES TIMEOUT 90)
            set_property(TEST direct_device_mpi_${_ranks}proc APPEND PROPERTY
                FAIL_REGULAR_EXPRESSION "FAIL:")
        endif()
    endforeach()
endif()
