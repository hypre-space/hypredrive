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

function(register_mpi_unit_test_case test_name target_name num_procs)
    cmake_parse_arguments(MPI_UNIT "" "TIMEOUT" "" ${ARGN})

    add_executable_test(${test_name} ${target_name} ${num_procs} RUN_SERIAL)
    set_tests_properties(${test_name} PROPERTIES LABELS "unit;mpi")
    set_property(TEST ${test_name} APPEND PROPERTY FAIL_REGULAR_EXPRESSION "FAIL:")
    if(MPI_UNIT_TIMEOUT)
        set_tests_properties(${test_name} PROPERTIES TIMEOUT ${MPI_UNIT_TIMEOUT})
    endif()
endfunction()

# Table-driven serial unit-test registration:
#   target|source|run_serial
set(_hypredrv_unit_test_cases
    "test_utils|test_utils.c|FALSE"
    "test_yaml|test_yaml.c|FALSE"
    "test_error|test_error.c|FALSE"
    "test_logging|test_logging.c|FALSE"
    "test_field|test_field.c|FALSE"
    "test_help|test_help.c|FALSE"
    "test_precon|test_precon.c|TRUE"
    "test_parser|test_parser.c|TRUE"
    "test_solver|test_solver.c|TRUE"
    "test_direct_nested|test_direct_nested.c|TRUE"
    "test_hypredrv|test_hypredrv.c|TRUE"
    "test_api_contract|test_api_contract.c|TRUE"
    "test_comp|test_comp.c|FALSE"
    "test_eigspec|test_eigspec.c|FALSE"
    "test_linsys|test_linsys.c|TRUE"
    "test_stats|test_stats.c|TRUE"
    "test_presets|test_presets.c|FALSE"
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

setup_test_executable(test_matrix test_matrix.c)
register_mpi_unit_test_case(matrix_mpi_2proc test_matrix 2 TIMEOUT 30)

setup_test_executable(test_vector test_vector.c)
register_mpi_unit_test_case(vector_mpi_2proc test_vector 2 TIMEOUT 30)

setup_test_executable(test_lsseq test_lsseq.c)
register_mpi_unit_test_case(lsseq_mpi_2proc test_lsseq 2 TIMEOUT 30)

setup_test_executable(test_args test_args.c)
register_mpi_unit_test_case(args_mpi_2proc test_args 2 TIMEOUT 30)

setup_test_executable(test_hypredrv_mpi test_hypredrv_mpi.c)
register_mpi_unit_test_case(hypredrv_mpi_2proc test_hypredrv_mpi 2 TIMEOUT 30)

setup_test_executable(test_linsys_mpi test_linsys_mpi.c)
register_mpi_unit_test_case(linsys_mpi_2proc test_linsys_mpi 2 TIMEOUT 30)

setup_test_executable(test_containers test_containers.c)
register_mpi_unit_test_case(containers_mpi_2proc test_containers 2 TIMEOUT 30)

if(HYPREDRV_ENABLE_EIGSPEC)
    setup_test_executable(test_eigspec_mpi test_eigspec_mpi.c)
    register_mpi_unit_test_case(eigspec_mpi_2proc test_eigspec_mpi 2 TIMEOUT 30)
    register_mpi_unit_test_case(eigspec_mpi_4proc test_eigspec_mpi 4 TIMEOUT 30)
endif()

register_mpi_unit_test_case(mgr_direct_mpi_4proc test_direct_nested 4 TIMEOUT 90)

# Struct/SStruct interfaces on one and two ranks.
setup_test_executable(test_structured test_structured.c)
foreach(_ranks IN ITEMS 1 2)
    register_mpi_unit_test_case(structured_${_ranks}proc test_structured ${_ranks})
endforeach()

# ParCSR preconditioner methods used as standalone solvers.
setup_test_executable(test_precon_solver test_precon_solver.c)
foreach(_ranks IN ITEMS 1 2)
    register_mpi_unit_test_case(precon_solver_${_ranks}proc test_precon_solver ${_ranks})
endforeach()

if(HYPREDRV_ENABLE_DSUPERLU OR HYPREDRV_ENABLE_MUMPS)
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

# Single-fault injection redirects the calls named by the WRAP macros in
# test_faults.c. It needs GNU --wrap, and a shared hypre: a static one would have its
# own allocations redirected too.
include(CheckCSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state()
list(APPEND CMAKE_REQUIRED_LINK_OPTIONS "LINKER:--wrap=malloc")
check_c_source_compiles("
    #include <stdlib.h>
    void *__real_malloc(size_t size);
    void *__wrap_malloc(size_t size);
    void *__wrap_malloc(size_t size) { return __real_malloc(size); }
    int main(void) { free(malloc(1)); return 0; }
" HYPREDRV_HAVE_LINKER_WRAP)
cmake_pop_check_state()
get_property(_hypredrv_sanitized GLOBAL PROPERTY HYPREDRV_SANITIZER_ENABLED)
hypredrv_check_hypre_version(30000 0)
if(HYPREDRV_HAVE_LINKER_WRAP AND _hypredrv_hypre_type STREQUAL "SHARED_LIBRARY" AND
   HYPREDRV_HAVE_HYPRE_30000_DEV0 AND NOT _hypredrv_gpu_enabled AND NOT _hypredrv_sanitized)
    setup_test_executable(test_faults test_faults.c)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/test_faults.c")
    file(STRINGS test_faults.c _wrap_lines REGEX "^WRAP_(ALLOC|HYPRE)\\(")
    foreach(_line IN LISTS _wrap_lines)
        string(REGEX REPLACE "^WRAP_(ALLOC\\([^,]+, |HYPRE\\()([A-Za-z0-9_]+).*" "\\2"
            _symbol "${_line}")
        target_link_options(test_faults PRIVATE "LINKER:--wrap=${_symbol}")
    endforeach()
    add_unit_test(unit_test_faults test_faults)
    # Library diagnostics are expected here; only the test's own report counts.
    set_tests_properties(unit_test_faults PROPERTIES FAIL_REGULAR_EXPRESSION "FAIL: ")
endif()

# Nested MGR Krylov option allocation uses libc calloc, so this failure path can
# be injected with --wrap even when hypre is linked statically.
if(HYPREDRV_HAVE_LINKER_WRAP)
    setup_test_executable(test_alloc_fail test_alloc_fail.c)
    target_link_options(test_alloc_fail PRIVATE "LINKER:--wrap=calloc")
    add_unit_test(unit_test_alloc_fail test_alloc_fail)
endif()
