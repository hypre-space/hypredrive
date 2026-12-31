# Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: MIT

# Remember the directory that contains this helper so functions can reference scripts
set(HYPREDRV_TESTING_DIR "${CMAKE_CURRENT_LIST_DIR}")

# Some regression tests require newer Hypre APIs. We gate those tests at CMake
# configure time by probing Hypre version macros from headers.
include(CheckCSourceCompiles)

set(_hypredrv_asan_options_default
    "symbolize=1:print_stacktrace=1:abort_on_error=1:detect_leaks=1")
set(_hypredrv_ubsan_options_default
    "print_stacktrace=1:abort_on_error=1")
if(HYPRE_ENABLE_HIP)
    set(_hypredrv_asan_options_default
        "symbolize=1:print_stacktrace=1:abort_on_error=1:detect_leaks=0")
    set(_hypredrv_ubsan_options_default
        "print_stacktrace=1:halt_on_error=0:abort_on_error=0")
endif()

set(HYPREDRV_ASAN_OPTIONS "${_hypredrv_asan_options_default}" CACHE STRING
    "AddressSanitizer runtime options applied to CTest tests")
set(HYPREDRV_UBSAN_OPTIONS "${_hypredrv_ubsan_options_default}" CACHE STRING
    "UndefinedBehaviorSanitizer runtime options applied to CTest tests")
if(EXISTS "${CMAKE_SOURCE_DIR}/.github/lsan.supp")
    set(_hypredrv_lsan_options_default
        "suppressions=${CMAKE_SOURCE_DIR}/.github/lsan.supp")
else()
    set(_hypredrv_lsan_options_default "")
endif()
set(HYPREDRV_LSAN_OPTIONS "${_hypredrv_lsan_options_default}" CACHE STRING
    "LeakSanitizer runtime options applied to CTest tests")

set(_hypredrv_gpu_enabled FALSE)
if(HYPRE_ENABLE_CUDA OR HYPRE_ENABLE_HIP OR HYPRE_ENABLE_SYCL)
    set(_hypredrv_gpu_enabled TRUE)
endif()

# GPU regression tests explicitly exercise the lazy initialization path through
# the command-line override. CPU tests use the YAML default without adding a
# GPU-specific argument.
set(_hypredrv_gpu_device_lazy_init_target_args "")
set(_hypredrv_gpu_device_lazy_init_overrides "")
if(_hypredrv_gpu_enabled)
    set(_hypredrv_gpu_device_lazy_init_target_args
        "-a|--general:device_lazy_init|on")
    set(_hypredrv_gpu_device_lazy_init_overrides
        "--general:device_lazy_init;on")
endif()
set(_hypredrv_gpu_device_lazy_init_override_arg "")
if(_hypredrv_gpu_device_lazy_init_overrides)
    string(JOIN "|" _hypredrv_gpu_device_lazy_init_overrides_encoded
        ${_hypredrv_gpu_device_lazy_init_overrides})
    set(_hypredrv_gpu_device_lazy_init_override_arg
        "-DTARGET_ARGS:STRING=-a|${_hypredrv_gpu_device_lazy_init_overrides_encoded}")
endif()

set(_hypredrv_regression_batching_default OFF)
if(_hypredrv_gpu_enabled)
    set(_hypredrv_regression_batching_default ON)
endif()
option(HYPREDRV_ENABLE_REGRESSION_TEST_BATCHING
    "Batch compatible hypredrive regression tests to reduce per-test GPU/MPI launch overhead"
    ${_hypredrv_regression_batching_default})
option(HYPREDRV_USE_MPIEXEC_FOR_SINGLE_RANK_TESTS
    "Launch single-rank CTest tests through MPIEXEC instead of running directly"
    OFF)

set(_hypredrv_gpu_visible_devices_env_default "")
if(HYPRE_ENABLE_HIP)
    set(_hypredrv_gpu_visible_devices_env_default "ROCR_VISIBLE_DEVICES")
elseif(HYPRE_ENABLE_CUDA)
    set(_hypredrv_gpu_visible_devices_env_default "CUDA_VISIBLE_DEVICES")
elseif(HYPRE_ENABLE_SYCL)
    # Level Zero exposes a stable affinity mask that can be set per CTest
    # resource allocation.  Users of another SYCL backend can override this
    # with HYPREDRV_GPU_VISIBLE_DEVICES_ENV.
    set(_hypredrv_gpu_visible_devices_env_default "ZE_AFFINITY_MASK")
endif()
if(_hypredrv_gpu_visible_devices_env_default)
    set(HYPREDRV_GPU_VISIBLE_DEVICES_ENV
        "${_hypredrv_gpu_visible_devices_env_default}"
        CACHE STRING
        "GPU visibility environment variable used by CTest resource allocation")

    set(HYPREDRV_GPU_TEST_LAUNCHER "AUTO" CACHE STRING
        "GPU test launcher policy: AUTO, MPIEXEC, or FLUX")
    set_property(CACHE HYPREDRV_GPU_TEST_LAUNCHER PROPERTY STRINGS
        AUTO MPIEXEC FLUX)
    string(TOUPPER "${HYPREDRV_GPU_TEST_LAUNCHER}"
        HYPREDRV_GPU_TEST_LAUNCHER)
    if(NOT HYPREDRV_GPU_TEST_LAUNCHER MATCHES "^(AUTO|MPIEXEC|FLUX)$")
        message(FATAL_ERROR
            "HYPREDRV_GPU_TEST_LAUNCHER must be AUTO, MPIEXEC, or FLUX")
    endif()

    set(HYPREDRV_GPU_TEST_DEVICE_IDS "" CACHE STRING
        "Comma-separated GPU IDs used by CTest resource allocation")
    set(HYPREDRV_GPU_TEST_PARALLEL_LEVEL "" CACHE STRING
        "CTest parallel level for GPU tests (default: number of configured GPUs)")
    set(HYPREDRV_GPU_TEST_TIMEOUT 60 CACHE STRING
        "CTest timeout in seconds for tests that consume GPU resources")
    if(NOT HYPREDRV_GPU_TEST_TIMEOUT MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR
            "HYPREDRV_GPU_TEST_TIMEOUT must be a positive integer")
    endif()

    option(HYPREDRV_GPU_TEST_AUTODETECT_HIP_DEVICES
        "Use rocminfo to enumerate HIP devices when no scheduler list is available"
        OFF)

    set(_hypredrv_gpu_test_apply_visibility_default ON)
    if(HYPRE_ENABLE_SYCL AND
       HYPREDRV_GPU_VISIBLE_DEVICES_ENV STREQUAL "ZE_AFFINITY_MASK" AND
       (NOT DEFINED ENV{ZE_AFFINITY_MASK} OR
        "$ENV{ZE_AFFINITY_MASK}" STREQUAL ""))
        # An unqualified Level Zero affinity mask is not portable across
        # drivers.  Keep the CTest allocation for scheduling, but let the
        # configured ONEAPI_DEVICE_SELECTOR choose the device unless the
        # scheduler supplied a mask or the user explicitly enables it.
        set(_hypredrv_gpu_test_apply_visibility_default OFF)
    endif()
    option(HYPREDRV_GPU_TEST_APPLY_VISIBILITY
        "Apply CTest GPU allocations to the accelerator visibility environment"
        ${_hypredrv_gpu_test_apply_visibility_default})
endif()

# Make the generated CMake `test` target self-contained for GPU builds.  CTest
# only activates resource scheduling when given a resource specification file,
# so generate one in the build tree and append the corresponding arguments to
# CMAKE_CTEST_ARGUMENTS.  The device IDs are taken from the scheduler/runtime
# environment at configure time and can be overridden for unusual mappings.
if(HYPREDRV_ENABLE_TESTING AND _hypredrv_gpu_enabled)
    get_property(_hypredrv_ctest_gpu_resources_configured GLOBAL
        PROPERTY HYPREDRV_CTEST_GPU_RESOURCES_CONFIGURED)
    if(NOT _hypredrv_ctest_gpu_resources_configured)
        set(_hypredrv_gpu_device_ids_default "")
        if(HYPRE_ENABLE_HIP)
            foreach(_device_env IN ITEMS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES)
                if(DEFINED ENV{${_device_env}} AND
                   NOT "$ENV{${_device_env}}" STREQUAL "")
                    set(_hypredrv_gpu_device_ids_default "$ENV{${_device_env}}")
                    break()
                endif()
            endforeach()
        elseif(HYPRE_ENABLE_CUDA AND
               DEFINED ENV{CUDA_VISIBLE_DEVICES} AND
               NOT "$ENV{CUDA_VISIBLE_DEVICES}" STREQUAL "")
            set(_hypredrv_gpu_device_ids_default "$ENV{CUDA_VISIBLE_DEVICES}")
        elseif(HYPRE_ENABLE_SYCL)
            if(DEFINED ENV{ZE_AFFINITY_MASK} AND
               NOT "$ENV{ZE_AFFINITY_MASK}" STREQUAL "")
                set(_hypredrv_gpu_device_ids_default
                    "$ENV{ZE_AFFINITY_MASK}")
            else()
                # ONEAPI_DEVICE_SELECTOR may include an explicit device list,
                # for example level_zero:gpu:0,1.  A selector without indices
                # is intentionally handled by the one-device fallback below.
                foreach(_device_env IN ITEMS
                        ONEAPI_DEVICE_SELECTOR SYCL_DEVICE_FILTER)
                    if(DEFINED ENV{${_device_env}} AND
                       NOT "$ENV{${_device_env}}" STREQUAL "")
                        string(REGEX MATCH
                            "gpu:([0-9]+(,[0-9]+)*)$"
                            _hypredrv_sycl_selector_match
                            "$ENV{${_device_env}}")
                        if(_hypredrv_sycl_selector_match)
                            set(_hypredrv_gpu_device_ids_default
                                "${CMAKE_MATCH_1}")
                            break()
                        endif()
                    endif()
                endforeach()
            endif()
        endif()

        # A command-line/cache value is an explicit override.  Otherwise use
        # the current environment on every configure, which allows the same
        # build tree to be reused under a different scheduler allocation.
        if(DEFINED HYPREDRV_GPU_TEST_DEVICE_IDS AND
           NOT "${HYPREDRV_GPU_TEST_DEVICE_IDS}" STREQUAL "")
            set(_hypredrv_gpu_device_ids "${HYPREDRV_GPU_TEST_DEVICE_IDS}")
        else()
            set(_hypredrv_gpu_device_ids "${_hypredrv_gpu_device_ids_default}")
        endif()
        string(REPLACE "," ";" _hypredrv_gpu_device_ids
            "${_hypredrv_gpu_device_ids}")
        list(FILTER _hypredrv_gpu_device_ids EXCLUDE REGEX "^$")

        # If explicitly requested, use rocminfo to discover the number of HIP
        # GPU agents.  This is opt-in because heterogeneous AMD nodes can
        # expose integrated and discrete agents in the same list.  The
        # scheduler visibility list or HYPREDRV_GPU_TEST_DEVICE_IDS is the
        # preferred way to select the intended devices.
        if(NOT _hypredrv_gpu_device_ids AND HYPRE_ENABLE_HIP AND
           HYPREDRV_GPU_TEST_AUTODETECT_HIP_DEVICES)
            find_program(_hypredrv_rocminfo_executable rocminfo)
            if(_hypredrv_rocminfo_executable)
                execute_process(
                    COMMAND "${_hypredrv_rocminfo_executable}"
                    RESULT_VARIABLE _hypredrv_rocminfo_result
                    OUTPUT_VARIABLE _hypredrv_rocminfo_output
                    ERROR_QUIET
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                )
                if(_hypredrv_rocminfo_result EQUAL 0)
                    string(REGEX MATCHALL
                        "Name:[ \\t]+gfx[0-9A-Za-z_]+"
                        _hypredrv_gpu_agents "${_hypredrv_rocminfo_output}")
                    list(LENGTH _hypredrv_gpu_agents _hypredrv_gpu_agent_count)
                    if(_hypredrv_gpu_agent_count GREATER 0)
                        if(_hypredrv_gpu_agent_count GREATER 1)
                            message(WARNING
                                "rocminfo found ${_hypredrv_gpu_agent_count} HIP agents; "
                                "set HYPREDRV_GPU_TEST_DEVICE_IDS to exclude integrated "
                                "or otherwise unsuitable devices")
                        endif()
                        math(EXPR _hypredrv_gpu_last_id
                            "${_hypredrv_gpu_agent_count} - 1")
                        foreach(_device_id RANGE 0 ${_hypredrv_gpu_last_id})
                            list(APPEND _hypredrv_gpu_device_ids "${_device_id}")
                        endforeach()
                    endif()
                endif()
            endif()
        endif()

        if(NOT _hypredrv_gpu_device_ids)
            set(_hypredrv_gpu_device_ids "0")
            message(STATUS
                "GPU test resource detection found no device list; defaulting to GPU ID 0. "
                "Set HYPREDRV_GPU_TEST_DEVICE_IDS to override this.")
        endif()

        set(_hypredrv_normalized_gpu_device_ids "")
        foreach(_device_id IN LISTS _hypredrv_gpu_device_ids)
            string(STRIP "${_device_id}" _device_id)
            if(NOT _device_id MATCHES "^[A-Za-z0-9_.:/-]+$")
                message(FATAL_ERROR
                    "Invalid GPU resource ID '${_device_id}'. "
                    "GPU resource IDs may contain letters, digits, '.', ':', '/', '_', or '-'.")
            endif()
            list(APPEND _hypredrv_normalized_gpu_device_ids "${_device_id}")
        endforeach()
        list(REMOVE_DUPLICATES _hypredrv_normalized_gpu_device_ids)
        set(_hypredrv_gpu_device_ids "${_hypredrv_normalized_gpu_device_ids}")
        list(LENGTH _hypredrv_gpu_device_ids _hypredrv_gpu_device_count)

        # A four-rank dataset regression must be schedulable for any positive
        # number of visible GPUs.  Advertise enough slots for four total ranks,
        # distributing those slots across the visible devices.  With four or
        # more devices this is one slot per device; with fewer devices, MPI
        # ranks intentionally share a device.  An explicit cache value always
        # wins.
        math(EXPR _hypredrv_gpu_resource_slots_default
            "(4 + ${_hypredrv_gpu_device_count} - 1) / ${_hypredrv_gpu_device_count}")

        # Keep an automatically selected default in sync if a configured
        # build tree is reused under a different GPU allocation.  An explicit
        # cache value remains untouched.  The internal value marker also lets
        # us distinguish a previous automatic default from a user-provided
        # value on subsequent configure passes.
        set(_hypredrv_gpu_resource_slots_was_auto FALSE)
        if(DEFINED HYPREDRV_GPU_TEST_RESOURCE_SLOTS_AUTO AND
           HYPREDRV_GPU_TEST_RESOURCE_SLOTS_AUTO AND
           DEFINED HYPREDRV_GPU_TEST_RESOURCE_SLOTS_AUTO_VALUE AND
           DEFINED HYPREDRV_GPU_TEST_RESOURCE_SLOTS AND
           HYPREDRV_GPU_TEST_RESOURCE_SLOTS STREQUAL
           HYPREDRV_GPU_TEST_RESOURCE_SLOTS_AUTO_VALUE)
            set(_hypredrv_gpu_resource_slots_was_auto TRUE)
        endif()
        get_property(_hypredrv_gpu_resource_slots_is_set CACHE
            HYPREDRV_GPU_TEST_RESOURCE_SLOTS PROPERTY TYPE SET)
        set(HYPREDRV_GPU_TEST_RESOURCE_SLOTS
            "${_hypredrv_gpu_resource_slots_default}" CACHE STRING
            "CTest GPU slots advertised per physical GPU; increase to let MPI ranks share a GPU")
        if(NOT _hypredrv_gpu_resource_slots_is_set)
            set(HYPREDRV_GPU_TEST_RESOURCE_SLOTS_AUTO TRUE CACHE INTERNAL
                "Whether GPU resource slots were automatically selected" FORCE)
            set(HYPREDRV_GPU_TEST_RESOURCE_SLOTS_AUTO_VALUE
                "${_hypredrv_gpu_resource_slots_default}" CACHE INTERNAL
                "Last automatically selected GPU resource slot count" FORCE)
        elseif(_hypredrv_gpu_resource_slots_was_auto)
            set(HYPREDRV_GPU_TEST_RESOURCE_SLOTS
                "${_hypredrv_gpu_resource_slots_default}" CACHE STRING
                "CTest GPU slots advertised per physical GPU; increase to let MPI ranks share a GPU"
                FORCE)
            set(HYPREDRV_GPU_TEST_RESOURCE_SLOTS_AUTO_VALUE
                "${_hypredrv_gpu_resource_slots_default}" CACHE INTERNAL
                "Last automatically selected GPU resource slot count" FORCE)
        elseif(DEFINED HYPREDRV_GPU_TEST_RESOURCE_SLOTS_AUTO)
            set(HYPREDRV_GPU_TEST_RESOURCE_SLOTS_AUTO FALSE CACHE INTERNAL
                "Whether GPU resource slots were automatically selected" FORCE)
        endif()
        if(NOT HYPREDRV_GPU_TEST_RESOURCE_SLOTS MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR
                "HYPREDRV_GPU_TEST_RESOURCE_SLOTS must be a positive integer")
        endif()

        if(DEFINED HYPREDRV_GPU_TEST_PARALLEL_LEVEL AND
           NOT "${HYPREDRV_GPU_TEST_PARALLEL_LEVEL}" STREQUAL "")
            set(_hypredrv_gpu_parallel_level
                "${HYPREDRV_GPU_TEST_PARALLEL_LEVEL}")
        else()
            set(_hypredrv_gpu_parallel_level
                "${_hypredrv_gpu_device_count}")
        endif()
        if(NOT _hypredrv_gpu_parallel_level MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR
                "HYPREDRV_GPU_TEST_PARALLEL_LEVEL must be a positive integer")
        endif()
        set(HYPREDRV_GPU_TEST_PARALLEL_LEVEL_EFFECTIVE
            "${_hypredrv_gpu_parallel_level}" CACHE INTERNAL
            "Effective CTest parallel level for GPU tests" FORCE)

        set(HYPREDRV_GPU_TEST_RESOURCE_SPEC_FILE
            "${CMAKE_BINARY_DIR}/hypredrive-ctest-gpus.json"
            CACHE FILEPATH
            "Generated CTest GPU resource specification file")

        string(CONCAT _hypredrv_gpu_resource_spec
            "{\n"
            "  \"version\": { \"major\": 1, \"minor\": 0 },\n"
            "  \"local\": [\n"
            "    {\n"
            "      \"gpus\": [\n")
        set(_hypredrv_gpu_resource_index 0)
        foreach(_device_id IN LISTS _hypredrv_gpu_device_ids)
            if(_hypredrv_gpu_resource_index GREATER 0)
                string(APPEND _hypredrv_gpu_resource_spec ",\n")
            endif()
            string(APPEND _hypredrv_gpu_resource_spec
                "        { \"id\": \"${_device_id}\", \"slots\": ${HYPREDRV_GPU_TEST_RESOURCE_SLOTS} }")
            math(EXPR _hypredrv_gpu_resource_index
                "${_hypredrv_gpu_resource_index} + 1")
        endforeach()
        string(APPEND _hypredrv_gpu_resource_spec
            "\n      ]\n"
            "    }\n"
            "  ]\n"
            "}\n")
        file(GENERATE
            OUTPUT "${HYPREDRV_GPU_TEST_RESOURCE_SPEC_FILE}"
            CONTENT "${_hypredrv_gpu_resource_spec}")

        set(_hypredrv_ctest_arguments "${CMAKE_CTEST_ARGUMENTS}")
        list(FIND _hypredrv_ctest_arguments
            "--resource-spec-file" _hypredrv_resource_spec_arg_index)
        if(_hypredrv_resource_spec_arg_index EQUAL -1)
            list(APPEND _hypredrv_ctest_arguments
                "--resource-spec-file" "${HYPREDRV_GPU_TEST_RESOURCE_SPEC_FILE}")
        endif()

        set(_hypredrv_has_ctest_parallel_arg FALSE)
        foreach(_ctest_arg IN LISTS _hypredrv_ctest_arguments)
            if(_ctest_arg STREQUAL "-j" OR
               _ctest_arg MATCHES "^-j[0-9]+$" OR
               _ctest_arg STREQUAL "--parallel" OR
               _ctest_arg MATCHES "^--parallel=[0-9]+$")
                set(_hypredrv_has_ctest_parallel_arg TRUE)
            endif()
        endforeach()
        if(NOT _hypredrv_has_ctest_parallel_arg)
            list(APPEND _hypredrv_ctest_arguments
                "-j${_hypredrv_gpu_parallel_level}")
        endif()
        set(CMAKE_CTEST_ARGUMENTS "${_hypredrv_ctest_arguments}")

        message(STATUS
            "CTest GPU resources: IDs=${_hypredrv_gpu_device_ids}; "
            "slots per GPU=${HYPREDRV_GPU_TEST_RESOURCE_SLOTS}; "
            "parallel level=${_hypredrv_gpu_parallel_level}; "
            "spec=${HYPREDRV_GPU_TEST_RESOURCE_SPEC_FILE}")
        set_property(GLOBAL PROPERTY HYPREDRV_CTEST_GPU_RESOURCES_CONFIGURED TRUE)

        unset(_hypredrv_rocminfo_executable)
        unset(_hypredrv_rocminfo_result)
        unset(_hypredrv_rocminfo_output)
        unset(_hypredrv_gpu_agents)
        unset(_hypredrv_gpu_agent_count)
        unset(_hypredrv_gpu_last_id)
        unset(_hypredrv_gpu_resource_spec)
        unset(_hypredrv_gpu_resource_index)
        unset(_hypredrv_normalized_gpu_device_ids)
        unset(_hypredrv_ctest_arguments)
        unset(_hypredrv_resource_spec_arg_index)
        unset(_hypredrv_has_ctest_parallel_arg)
        unset(_hypredrv_gpu_parallel_level)
        unset(_hypredrv_gpu_resource_slots_default)
        unset(_hypredrv_gpu_resource_slots_was_auto)
        unset(_hypredrv_gpu_resource_slots_is_set)
        unset(_device_env)
        unset(_device_id)
    endif()
    unset(_hypredrv_ctest_gpu_resources_configured)
endif()
unset(_hypredrv_asan_options_default)
unset(_hypredrv_ubsan_options_default)
unset(_hypredrv_lsan_options_default)

function(_hypredrv_collect_plain_include_dirs out_var)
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

    if(EXISTS "${CMAKE_BINARY_DIR}/_deps/hypre-build/HYPRE_config.h")
        list(APPEND _plain_include_dirs "${CMAKE_BINARY_DIR}/_deps/hypre-build")
    endif()
    if(EXISTS "${CMAKE_BINARY_DIR}/_deps/hypre-src/src/HYPRE.h")
        list(APPEND _plain_include_dirs "${CMAKE_BINARY_DIR}/_deps/hypre-src/src")
    endif()

    list(REMOVE_DUPLICATES _plain_include_dirs)
    set(${out_var} "${_plain_include_dirs}" PARENT_SCOPE)
endfunction()

# Append shared runtime environment settings (and optional extras) to a CTest
# test without clobbering existing ENVIRONMENT properties.
function(hypredrv_append_test_environment test_name)
    set(_env_list "")
    get_test_property(${test_name} ENVIRONMENT _existing_env)
    if(_existing_env AND NOT _existing_env STREQUAL "NOTFOUND")
        list(APPEND _env_list ${_existing_env})
    endif()
    if(HYPREDRV_TEST_RUNTIME_ENV_ASSIGNMENT)
        list(APPEND _env_list "${HYPREDRV_TEST_RUNTIME_ENV_ASSIGNMENT}")
    endif()
    if(HYPREDRV_GPU_VISIBLE_DEVICES_ENV)
        list(APPEND _env_list
            "HYPREDRV_GPU_VISIBLE_DEVICES_ENV=${HYPREDRV_GPU_VISIBLE_DEVICES_ENV}")
    endif()
    if(HYPREDRV_GPU_TEST_LAUNCHER)
        list(APPEND _env_list
            "HYPREDRV_GPU_TEST_LAUNCHER=${HYPREDRV_GPU_TEST_LAUNCHER}")
    endif()
    if(DEFINED HYPREDRV_GPU_TEST_APPLY_VISIBILITY)
        list(APPEND _env_list
            "HYPREDRV_GPU_TEST_APPLY_VISIBILITY=${HYPREDRV_GPU_TEST_APPLY_VISIBILITY}")
    endif()
    if(HYPRE_ENABLE_SYCL AND HYPREDRV_SYCL_DEVICE_SELECTOR)
        list(APPEND _env_list
            "ONEAPI_DEVICE_SELECTOR=${HYPREDRV_SYCL_DEVICE_SELECTOR}")
    endif()
    list(APPEND _env_list
        "HYPREDRV_USE_MPIEXEC_FOR_SINGLE_RANK_TESTS=${HYPREDRV_USE_MPIEXEC_FOR_SINGLE_RANK_TESTS}")
    get_property(_sanitizer_enabled GLOBAL PROPERTY HYPREDRV_SANITIZER_ENABLED)
    if(_sanitizer_enabled AND HYPREDRV_ASAN_OPTIONS)
        list(APPEND _env_list
            "ASAN_OPTIONS=${HYPREDRV_ASAN_OPTIONS}")
    endif()
    if(_sanitizer_enabled AND HYPREDRV_UBSAN_OPTIONS)
        list(APPEND _env_list
            "UBSAN_OPTIONS=${HYPREDRV_UBSAN_OPTIONS}")
    endif()
    if(_sanitizer_enabled AND HYPREDRV_LSAN_OPTIONS)
        list(APPEND _env_list
            "LSAN_OPTIONS=${HYPREDRV_LSAN_OPTIONS}")
    endif()
    if(ARGN)
        list(APPEND _env_list ${ARGN})
    endif()
    if(_env_list)
        list(REMOVE_DUPLICATES _env_list)
        set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "${_env_list}")
    endif()
endfunction()

# Function for adding tests
# Options:
#   INFO - if set, pass -i to show full system info
string(CONCAT HYPREDRV_FAIL_REGEX_DEFAULT
    "HYPREDRIVE Failure!!!|BAD TERMINATION OF ONE OF YOUR APPLICATION PROCESSES|"
    "Segmentation fault|SIGSEGV|SIGABRT|Abort\\(|Aborted|"
    "MPI[_ ]?ABORT|CUDA[ \\t]+(ERROR|error)|HIP[ \\t]+(ERROR|error)|"
    "CUSPARSE[ \\t]+(ERROR|error)|out[_ ]of[_ ]memory|"
    "illegal[ \\t]+memory[ \\t]+access|invalid[ \\t]+device[ \\t]+ordinal|"
    "insufficient[ \\t]+resources|corrupted size vs\\.? prev_size|"
    "terminate called after throwing|AddressSanitizer:|UndefinedBehaviorSanitizer:"
)

set(HYPREDRV_GPU_PROBLEM_SIZE_MULTIPLIER 1)
if(_hypredrv_gpu_enabled)
    set(HYPREDRV_GPU_PROBLEM_SIZE_MULTIPLIER 5)
endif()

set(HYPREDRV_GPU_DISABLED_TESTS
    convdif_test_air_1proc
    convdif_test_swirl_1proc
    convdif_test_4proc
    convdif_test_swirl_4proc
    elasticity_test_4proc
    heatflow_test_4proc
    lidcavity_test_4proc
    lidcavity_test_mgr_1proc
    lidcavity_test_print_1proc
    lidcavity_test_adaptive_reuse_1proc
    lidcavity_test_mgr_schwarz_coarsest_iluk_4proc
    lidcavity_test_mgr_4proc
    lidcavity_test_q2q1_mgr_4proc
)

include("${HYPREDRV_TESTING_DIR}/HYPREDRV_GPUKnownFailures.cmake")

get_property(_hypredrv_gpu_test_policy_reported GLOBAL
    PROPERTY HYPREDRV_GPU_TEST_POLICY_REPORTED
)
if(_hypredrv_gpu_enabled AND NOT _hypredrv_gpu_test_policy_reported)
    if(HYPREDRV_ENABLE_ALL_TESTS)
        message(STATUS "GPU test policy: all tests enabled (GPU skip list overridden)")
    else()
        list(JOIN HYPREDRV_GPU_DISABLED_TESTS ", " _hypredrv_gpu_disabled_tests_msg)
        message(STATUS
            "GPU test policy: disabling selected tests by default: "
            "${_hypredrv_gpu_disabled_tests_msg}"
        )
        unset(_hypredrv_gpu_disabled_tests_msg)
    endif()
    set_property(GLOBAL PROPERTY HYPREDRV_GPU_TEST_POLICY_REPORTED TRUE)
endif()
unset(_hypredrv_gpu_test_policy_reported)

function(hypredrv_maybe_disable_gpu_test test_name)
    if(NOT HYPREDRV_ENABLE_ALL_TESTS AND
       _hypredrv_gpu_enabled AND
       test_name IN_LIST HYPREDRV_GPU_DISABLED_TESTS)
        set_tests_properties(${test_name} PROPERTIES DISABLED TRUE)
    endif()
endfunction()

# Declare the GPU resources consumed by a test.  The resource specification is
# intentionally supplied at test time because the number and IDs of devices
# vary by machine.  One CTest resource group is created per MPI rank.  A
# physical device may advertise multiple slots when MPI ranks are intentionally
# shared on the same GPU.
function(hypredrv_set_gpu_test_resources test_name num_procs)
    if(_hypredrv_gpu_enabled AND
       NOT "${num_procs}" STREQUAL "" AND num_procs GREATER 0)
        set_tests_properties(${test_name}
            PROPERTIES RESOURCE_GROUPS "${num_procs},gpus:1")
        if(HYPREDRV_GPU_TEST_TIMEOUT)
            set_tests_properties(${test_name}
                PROPERTIES TIMEOUT "${HYPREDRV_GPU_TEST_TIMEOUT}")
        endif()
    endif()
endfunction()

function(hypredrv_test_disabled_by_gpu_policy test_name out_var)
    if(NOT HYPREDRV_ENABLE_ALL_TESTS AND
       _hypredrv_gpu_enabled AND
       test_name IN_LIST HYPREDRV_GPU_DISABLED_TESTS)
        set(${out_var} TRUE PARENT_SCOPE)
    else()
        set(${out_var} FALSE PARENT_SCOPE)
    endif()
endfunction()

function(hypredrv_collect_batched_hypredrive_test test_name num_procs config_file encoded_target_args)
    if(encoded_target_args)
        string(MD5 _batch_args_hash "${encoded_target_args}")
    else()
        set(_batch_args_hash "none")
    endif()
    set(_batch_key "${num_procs}_${_batch_args_hash}")

    get_property(_batch_keys GLOBAL PROPERTY HYPREDRV_BATCH_KEYS)
    if(NOT _batch_keys)
        set(_batch_keys "")
    endif()
    list(FIND _batch_keys "${_batch_key}" _batch_key_index)
    if(_batch_key_index EQUAL -1)
        list(APPEND _batch_keys "${_batch_key}")
        set_property(GLOBAL PROPERTY HYPREDRV_BATCH_KEYS "${_batch_keys}")
        set_property(GLOBAL PROPERTY "HYPREDRV_BATCH_${_batch_key}_NUM_PROCS"
            "${num_procs}")
        set_property(GLOBAL PROPERTY "HYPREDRV_BATCH_${_batch_key}_TARGET_ARGS"
            "${encoded_target_args}")
    endif()

    set_property(GLOBAL APPEND PROPERTY "HYPREDRV_BATCH_${_batch_key}_CONFIGS"
        "${CMAKE_SOURCE_DIR}/examples/${config_file}")
    set_property(GLOBAL APPEND PROPERTY "HYPREDRV_BATCH_${_batch_key}_TEST_NAMES"
        "${test_name}")
endfunction()

function(hypredrv_flush_batched_hypredrive_tests)
    get_property(_batch_keys GLOBAL PROPERTY HYPREDRV_BATCH_KEYS)
    if(NOT _batch_keys)
        return()
    endif()

    set(_batch_index 0)
    foreach(_batch_key IN LISTS _batch_keys)
        math(EXPR _batch_index "${_batch_index} + 1")
        get_property(_num_procs GLOBAL PROPERTY
            "HYPREDRV_BATCH_${_batch_key}_NUM_PROCS")
        get_property(_encoded_target_args GLOBAL PROPERTY
            "HYPREDRV_BATCH_${_batch_key}_TARGET_ARGS")
        get_property(_configs GLOBAL PROPERTY
            "HYPREDRV_BATCH_${_batch_key}_CONFIGS")
        get_property(_test_names GLOBAL PROPERTY
            "HYPREDRV_BATCH_${_batch_key}_TEST_NAMES")
        if(NOT _configs)
            continue()
        endif()

        list(LENGTH _configs _config_count)
        string(JOIN "|" _encoded_configs ${_configs})
        string(JOIN ", " _batched_test_names ${_test_names})
        set(_batch_test_name
            "hypredrive_test_batch_${_num_procs}proc_${_batch_index}")

        set(_cmd_args
            -DLAUNCH_DIR=${CMAKE_SOURCE_DIR}
            -DTARGET_BIN=$<TARGET_FILE:hypredrive-cli>
            -DMPIEXEC=${MPIEXEC_EXECUTABLE}
            -DMPI_NUMPROCS=${_num_procs}
            -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
            -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
            -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
            "-DCONFIG_FILES:STRING=${_encoded_configs}"
        )
        if(_encoded_target_args)
            list(APPEND _cmd_args
                "-DTARGET_ARGS:STRING=${_encoded_target_args}")
        endif()

        add_test(NAME ${_batch_test_name}
            COMMAND ${CMAKE_COMMAND} ${_cmd_args}
                    -P ${HYPREDRV_TESTING_DIR}/HYPREDRV_RunScript.cmake
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        )
        set_tests_properties(${_batch_test_name}
            PROPERTIES
                FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}"
                SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
                LABELS "integration;hypredrive;batched"
        )
        hypredrv_set_gpu_test_resources(${_batch_test_name} ${_num_procs})
        hypredrv_append_test_environment(${_batch_test_name})

        message(STATUS
            "Batched ${_config_count} hypredrive regression tests into "
            "${_batch_test_name}: ${_batched_test_names}")
    endforeach()
endfunction()

function(hypredrv_scale_problem_size_args out_var)
    set(_scaled_args "")
    set(_scaling_n_dims FALSE)

    foreach(_arg IN LISTS ARGN)
        if(_arg STREQUAL "-n")
            set(_scaling_n_dims TRUE)
            list(APPEND _scaled_args "${_arg}")
        elseif(_scaling_n_dims)
            if(_arg MATCHES "^[0-9]+$")
                math(EXPR _scaled_dim
                    "${_arg} * ${HYPREDRV_GPU_PROBLEM_SIZE_MULTIPLIER}"
                )
                list(APPEND _scaled_args "${_scaled_dim}")
            else()
                set(_scaling_n_dims FALSE)
                list(APPEND _scaled_args "${_arg}")
            endif()
        else()
            list(APPEND _scaled_args "${_arg}")
        endif()
    endforeach()

    set(${out_var} "${_scaled_args}" PARENT_SCOPE)
endfunction()

function(add_hypredrive_test test_name num_procs config_file)
    cmake_parse_arguments(TEST_OPTS "INFO" "" "" ${ARGN})

    # Automatically prepend "hypredrive_test_" to the test name
    set(full_test_name "hypredrive_test_${test_name}")

    # Build command arguments
    set(_cmd_args
        -DLAUNCH_DIR=${CMAKE_SOURCE_DIR}
        -DTARGET_BIN=$<TARGET_FILE:hypredrive-cli>
        -DMPIEXEC=${MPIEXEC_EXECUTABLE}
        -DMPI_NUMPROCS=${num_procs}
        -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
        -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
        -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
        -DCONFIG_FILE=${CMAKE_SOURCE_DIR}/examples/${config_file}
    )

    # System info is quiet by default; opt in for coverage of the info path.
    set(_target_args "")
    if(_hypredrv_gpu_device_lazy_init_target_args)
        string(REPLACE "|" ";" _device_lazy_init_args
            "${_hypredrv_gpu_device_lazy_init_target_args}")
        list(APPEND _target_args ${_device_lazy_init_args})
    endif()
    if(TEST_OPTS_INFO)
        list(APPEND _target_args -i)
    endif()
    if(_target_args)
        string(JOIN "|" _encoded_target_args ${_target_args})
        list(APPEND _cmd_args "-DTARGET_ARGS:STRING=${_encoded_target_args}")
    else()
        set(_encoded_target_args "")
    endif()

    hypredrv_test_disabled_by_gpu_policy(${full_test_name} _disabled_by_gpu_policy)
    if(HYPREDRV_ENABLE_REGRESSION_TEST_BATCHING AND
       NOT TEST_OPTS_INFO AND
       NOT _disabled_by_gpu_policy)
        hypredrv_collect_batched_hypredrive_test(
            ${full_test_name} ${num_procs} ${config_file}
            "${_encoded_target_args}")
        return()
    endif()

    add_test(NAME ${full_test_name}
        COMMAND ${CMAKE_COMMAND} ${_cmd_args}
                -P ${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_RunScript.cmake
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    set_tests_properties(${full_test_name}
        PROPERTIES
        FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}"
        SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
        LABELS "integration;hypredrive"
    )
    hypredrv_maybe_disable_gpu_test(${full_test_name})
    hypredrv_set_gpu_test_resources(${full_test_name} ${num_procs})
    hypredrv_append_test_environment(${full_test_name})
endfunction()

# Function for adding an integration test that verifies CLI overrides (-a/--args)
function(add_hypredrive_cli_test test_name num_procs config_file)
    # Optional:
    #   OVERRIDES        : full list of override tokens to use after -a (replaces defaults)
    #   EXTRA_ARGS       : additional CLI override pairs to append after -a
    #   REQUIRE_CONTAINS : additional substrings that must appear in output
    cmake_parse_arguments(TEST_OPTS "" "" "OVERRIDES;EXTRA_ARGS;REQUIRE_CONTAINS" ${ARGN})

    # Automatically prepend "hypredrive_test_" to the test name
    set(full_test_name "hypredrive_test_${test_name}")

    # CLI overrides via -a
    set(_cli_args
        -a
    )
    if(TEST_OPTS_OVERRIDES)
        list(APPEND _cli_args ${TEST_OPTS_OVERRIDES})
    else()
        # Default overrides used by the generic CLI integration test (ex1.yml)
        list(APPEND _cli_args
            --solver:pcg:max_iter 5
            --preconditioner:amg:print_level 0
        )
    endif()
    if(TEST_OPTS_EXTRA_ARGS)
        list(APPEND _cli_args ${TEST_OPTS_EXTRA_ARGS})
    endif()
    if(_hypredrv_gpu_device_lazy_init_overrides)
        list(APPEND _cli_args ${_hypredrv_gpu_device_lazy_init_overrides})
    endif()

    # Encode args for the run script (uses '|' as separator)
    string(JOIN "|" _target_args ${_cli_args})

    # Substrings that must appear in output (prove -a reached InputArgsParse)
    set(_must_contain "")
    if(NOT TEST_OPTS_OVERRIDES)
        list(APPEND _must_contain
            "solver:"
            "pcg:"
            "max_iter: 5"
            "preconditioner:"
            "amg:"
            "print_level: 0"
        )
    endif()
    if(TEST_OPTS_REQUIRE_CONTAINS)
        list(APPEND _must_contain ${TEST_OPTS_REQUIRE_CONTAINS})
    endif()
    string(JOIN "|" _require_contains ${_must_contain})

    add_test(NAME ${full_test_name}
        COMMAND ${CMAKE_COMMAND}
                -DLAUNCH_DIR=${CMAKE_SOURCE_DIR}
                -DTARGET_BIN=$<TARGET_FILE:hypredrive-cli>
                -DMPIEXEC=${MPIEXEC_EXECUTABLE}
                -DMPI_NUMPROCS=${num_procs}
                -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
                -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
                -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
                -DCONFIG_FILE=${CMAKE_SOURCE_DIR}/examples/${config_file}
                -DTARGET_ARGS:STRING=${_target_args}
                -DREQUIRE_CONTAINS:STRING=${_require_contains}
                -P ${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_RunScript.cmake
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    set_tests_properties(${full_test_name}
        PROPERTIES
        FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}"
        SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
        LABELS "integration;hypredrive"
    )
    hypredrv_maybe_disable_gpu_test(${full_test_name})
    hypredrv_set_gpu_test_resources(${full_test_name} ${num_procs})
    hypredrv_append_test_environment(${full_test_name})
endfunction()

# Function for adding tests for standalone executable drivers
function(add_executable_test test_name target num_procs)
    # FIXED_SIZE keeps the -n arguments as written on GPU builds.
    cmake_parse_arguments(EXEC_TEST
        "RUN_SERIAL;FIXED_SIZE"
        "FAIL_REGULAR_EXPRESSION;WORKING_DIRECTORY;REQUIRE_DATASET"
        "ARGS;REQUIRE_CONTAINS;REQUIRE_PATHS"
        ${ARGN}
    )

    # Default values
    if(NOT DEFINED EXEC_TEST_FAIL_REGULAR_EXPRESSION)
        set(EXEC_TEST_FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}")
    endif()
    if(NOT DEFINED EXEC_TEST_WORKING_DIRECTORY)
        set(EXEC_TEST_WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    endif()

    set(_driver_command
        ${CMAKE_COMMAND}
            -DLAUNCH_DIR=${EXEC_TEST_WORKING_DIRECTORY}
            -DTARGET_BIN=$<TARGET_FILE:${target}>
            -DMPIEXEC=${MPIEXEC_EXECUTABLE}
            -DMPI_NUMPROCS=${num_procs}
            -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
            -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
            -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
    )
    if(EXEC_TEST_ARGS AND EXEC_TEST_FIXED_SIZE)
        string(JOIN "|" _driver_args ${EXEC_TEST_ARGS})
        list(APPEND _driver_command "-DTARGET_ARGS:STRING=${_driver_args}")
    elseif(EXEC_TEST_ARGS)
        hypredrv_scale_problem_size_args(_scaled_exec_test_args ${EXEC_TEST_ARGS})
        string(JOIN "|" _driver_args ${_scaled_exec_test_args})
        list(APPEND _driver_command "-DTARGET_ARGS:STRING=${_driver_args}")
    endif()
    if(EXEC_TEST_REQUIRE_DATASET)
        list(APPEND _driver_command "-DREQUIRE_DATASET:STRING=${EXEC_TEST_REQUIRE_DATASET}")
    endif()
    if(EXEC_TEST_REQUIRE_CONTAINS)
        string(JOIN "|" _require_contains ${EXEC_TEST_REQUIRE_CONTAINS})
        list(APPEND _driver_command "-DREQUIRE_CONTAINS:STRING=${_require_contains}")
    endif()
    if(EXEC_TEST_REQUIRE_PATHS)
        string(JOIN "|" _require_paths ${EXEC_TEST_REQUIRE_PATHS})
        list(APPEND _driver_command "-DREQUIRE_PATHS:STRING=${_require_paths}")
    endif()

    add_test(NAME ${test_name}
        COMMAND ${_driver_command} -P ${HYPREDRV_TESTING_DIR}/HYPREDRV_RunScript.cmake
    )

    set_tests_properties(${test_name}
        PROPERTIES
            FAIL_REGULAR_EXPRESSION "${EXEC_TEST_FAIL_REGULAR_EXPRESSION}"
    )
    if(EXEC_TEST_REQUIRE_DATASET)
        set_tests_properties(${test_name}
            PROPERTIES
                SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
        )
    endif()
    hypredrv_maybe_disable_gpu_test(${test_name})
    # The MPI example drivers use HYPRE's device binding.  The MPI unit-test
    # drivers are host-only and should not consume GPU resources.
    if(NOT target MATCHES "^test_")
        hypredrv_set_gpu_test_resources(${test_name} ${num_procs})
    endif()
    hypredrv_append_test_environment(${test_name})

    if(target STREQUAL "hypredrive-cli")
        set_tests_properties(${test_name}
            PROPERTIES
                LABELS "hypredrive"
        )
    endif()

    if(EXEC_TEST_RUN_SERIAL)
        set_tests_properties(${test_name}
            PROPERTIES
                RUN_SERIAL TRUE
        )
    endif()
endfunction()

# Function for adding tests with output verification
function(add_hypredrive_test_with_output test_name num_procs config_file example_id)
    # Create output file path (capturing via CTest output if needed)
    set(OUTPUT_FILE "${CMAKE_BINARY_DIR}/test_output_${test_name}.txt")
    set(REFERENCE_FILE "${CMAKE_SOURCE_DIR}/examples/refOutput/ex${example_id}.txt")

    set(_target_args "${_hypredrv_gpu_device_lazy_init_target_args}")

    add_test(NAME ${test_name}
        COMMAND ${CMAKE_COMMAND}
                -DLAUNCH_DIR=${CMAKE_SOURCE_DIR}
                -DTARGET_BIN=$<TARGET_FILE:hypredrive-cli>
                -DMPIEXEC=${MPIEXEC_EXECUTABLE}
                -DMPI_NUMPROCS=${num_procs}
                -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
                -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
                -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
                -DCONFIG_FILE=${CMAKE_SOURCE_DIR}/examples/${config_file}
                -DTARGET_ARGS:STRING=${_target_args}
                -P ${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_RunScript.cmake
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    set_tests_properties(${test_name}
        PROPERTIES
        FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}"
        SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
        LABELS "integration;hypredrive"
    )
    hypredrv_maybe_disable_gpu_test(${test_name})
    hypredrv_set_gpu_test_resources(${test_name} ${num_procs})
    hypredrv_append_test_environment(${test_name})

    # Optional output comparison if script and reference exist
    find_program(COMPARE_SCRIPT "${CMAKE_SOURCE_DIR}/scripts/compare_output.sh")
    if(COMPARE_SCRIPT AND EXISTS ${REFERENCE_FILE})
        add_test(NAME ${test_name}_output
            COMMAND ${COMPARE_SCRIPT} ${OUTPUT_FILE} ${REFERENCE_FILE}
        )
        set_tests_properties(${test_name}_output
            PROPERTIES
            DEPENDS ${test_name}
            SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
            LABELS "hypredrive"
        )
    endif()
endfunction()

function(hypredrv_check_hypre_symbol symbol)
    set(_hypredrv_out_var "HYPREDRV_HAVE_${symbol}")
    # check_c_source_compiles caches its result; the answer must follow the
    # HYPRE configuration of this configure run, not that of an earlier one.
    unset(${_hypredrv_out_var} CACHE)
    set(_hypredrv_saved_includes "${CMAKE_REQUIRED_INCLUDES}")
    _hypredrv_collect_plain_include_dirs(_hypredrv_required_includes
        ${HYPRE_INCLUDE_DIRS}
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_BINARY_DIR}
        ${MPI_C_INCLUDE_DIRS}
    )
    set(CMAKE_REQUIRED_INCLUDES
        ${_hypredrv_required_includes}
    )
    check_c_source_compiles("
      #include \"HYPRE_config.h\"
      #ifndef ${symbol}
      #error \"${symbol} not defined\"
      #endif
      int main(void) { return 0; }
    " ${_hypredrv_out_var})
    set(CMAKE_REQUIRED_INCLUDES "${_hypredrv_saved_includes}")
    unset(_hypredrv_saved_includes)
    unset(_hypredrv_required_includes)
    unset(_hypredrv_out_var)
endfunction()

function(hypredrv_check_hypre_version release develop)
    set(_hypredrv_out_var "HYPREDRV_HAVE_HYPRE_${release}_DEV${develop}")
    if(DEFINED HYPREDRV_HYPRE_RELEASE_NUMBER)
        if(HYPREDRV_HYPRE_RELEASE_NUMBER GREATER release OR
           (HYPREDRV_HYPRE_RELEASE_NUMBER EQUAL release AND
            HYPREDRV_HYPRE_DEVELOP_NUMBER GREATER_EQUAL develop))
            set(${_hypredrv_out_var} TRUE CACHE INTERNAL
                "HYPRE version satisfies ${release}+${develop}")
        else()
            set(${_hypredrv_out_var} FALSE CACHE INTERNAL
                "HYPRE version satisfies ${release}+${develop}")
        endif()
        return()
    endif()

    # Determine hypre version checks for selecting which tests to run.
    #set(CMAKE_MESSAGE_LOG_LEVEL DEBUG) # or TRACE for maximum noise
    # Include Hypre headers (from find_package) and HypreDrive headers (for utils.h)
    set(_hypredrv_saved_includes "${CMAKE_REQUIRED_INCLUDES}")
    set(_hypredrv_saved_definitions "${CMAKE_REQUIRED_DEFINITIONS}")
    _hypredrv_collect_plain_include_dirs(_hypredrv_required_includes
        ${HYPRE_INCLUDE_DIRS}
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_BINARY_DIR}
        ${MPI_C_INCLUDE_DIRS}
    )
    set(CMAKE_REQUIRED_INCLUDES
        ${_hypredrv_required_includes}
    )
    if(DEFINED HYPREDRV_HYPRE_RELEASE_NUMBER)
        list(APPEND CMAKE_REQUIRED_DEFINITIONS
            "-DHYPREDRV_HYPRE_RELEASE_NUMBER=${HYPREDRV_HYPRE_RELEASE_NUMBER}"
        )
    endif()
    if(DEFINED HYPREDRV_HYPRE_DEVELOP_NUMBER)
        list(APPEND CMAKE_REQUIRED_DEFINITIONS
            "-DHYPREDRV_HYPRE_DEVELOP_NUMBER=${HYPREDRV_HYPRE_DEVELOP_NUMBER}"
        )
    endif()
    check_c_source_compiles("
      #include \"HYPRE_config.h\"
      #ifndef HYPRE_DEVELOP_NUMBER
      #define HYPRE_DEVELOP_NUMBER 0
      #endif
      #if HYPRE_RELEASE_NUMBER < ${release} || (HYPRE_RELEASE_NUMBER == ${release} && HYPRE_DEVELOP_NUMBER < ${develop})
      #error \"need HYPRE >= ${release} + develop >= ${develop}\"
      #endif
      int main(void) { return 0; }
    " ${_hypredrv_out_var})
    set(CMAKE_REQUIRED_INCLUDES "${_hypredrv_saved_includes}")
    set(CMAKE_REQUIRED_DEFINITIONS "${_hypredrv_saved_definitions}")
    unset(_hypredrv_saved_includes)
    unset(_hypredrv_saved_definitions)
    unset(_hypredrv_required_includes)
    unset(_hypredrv_out_var)
endfunction()

# Only register tests when included from the main CMakeLists.txt
# (not when included from subdirectories like examples)
if(HYPREDRV_ENABLE_TESTING AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    # Define hypre version checks for selecting which tests to run.
    hypredrv_check_hypre_version(21900 0)
    hypredrv_check_hypre_version(22100 0)
    hypredrv_check_hypre_version(22500 0)
    hypredrv_check_hypre_version(22900 0)
    hypredrv_check_hypre_version(23000 0)
    hypredrv_check_hypre_version(23300 0)
    hypredrv_check_hypre_version(30000 0)
    hypredrv_check_hypre_version(30100 0)
    hypredrv_check_hypre_version(30200 0)
    hypredrv_check_hypre_version(30200 1)
    hypredrv_check_hypre_version(30201 5)
    hypredrv_check_hypre_version(30201 12)
    hypredrv_check_hypre_version(30100 5)
    hypredrv_check_hypre_version(30100 38)
    hypredrv_check_hypre_version(30100 50)
    hypredrv_check_hypre_version(30100 55)
    hypredrv_check_hypre_version(30100 77)

    # Check for optional hypre features used to gate tests.
    hypredrv_check_hypre_symbol(HYPRE_DEVELOP_NUMBER)
    hypredrv_check_hypre_symbol(HYPRE_USING_DSUPERLU)
    hypredrv_check_hypre_symbol(HYPRE_MIXED_PRECISION)
    hypredrv_check_hypre_symbol(HYPRE_USING_GPU)

    # Must be called before add_subdirectory(tests) so that add_test() calls work
    enable_testing()

    # Add tests subfolder (contains unit tests that use add_test())
    add_subdirectory(tests)

    # Regression: CLI override of num_repetitions should produce contiguous stats entries.
    set(_cli_reps5_require_contains
        "num_repetitions: 5"
        "|      0 |"
        "|      1 |"
        "|      2 |"
        "|      3 |"
        "|      4 |"
    )

    # Regression: exercise CLI overrides for ex7 (multiple linear systems + repetitions).
    set(_cli_ex7_reps4_ls4_require_contains
        "num_repetitions: 4"
        "last_suffix: 4"
        "Solving linear system #4"
    )

    if (HYPREDRV_HAVE_HYPRE_21900_DEV0)
        # Add tests (ex1_1proc shows full system info; others use the quiet default)
        add_hypredrive_test(ex1_1proc 1 ex1.yml INFO)
        set(_hypredrv_base_examples
            "ex1_jacobi|1|ex1-jacobi.yml"
            "ex1_gs|1|ex1-gs.yml"
            "ex1_amg_solver|1|ex1-amg-solver.yml"
            "ex1_ilu_solver|1|ex1-ilu-solver.yml"
            "ex1a_1proc|1|ex1a.yml"
            "ex1_preset|1|ex1-preset.yml"
            "ex2_4proc|4|ex2.yml"
        )
        foreach(_case IN LISTS _hypredrv_base_examples)
            string(REPLACE "|" ";" _parts "${_case}")
            list(GET _parts 0 _name)
            list(GET _parts 1 _nprocs)
            list(GET _parts 2 _config)
            add_hypredrive_test(${_name} ${_nprocs} ${_config})
        endforeach()
        unset(_hypredrv_base_examples)

        add_hypredrive_cli_test(ex1_cli 1 ex1.yml)
        add_hypredrive_cli_test(ex1_cli_reps5 1 ex1.yml
            EXTRA_ARGS --general:num_repetitions 5
            REQUIRE_CONTAINS ${_cli_reps5_require_contains}
        )
        if(HYPREDRV_ENABLE_COMPRESSION AND TARGET hypredrive-lsseq AND HYPREDRV_HAVE_HYPRE_30000_DEV0)
            add_test(NAME hypredrive_test_ex7_sequence_pack
                COMMAND ${CMAKE_COMMAND}
                        -DLAUNCH_DIR=${CMAKE_SOURCE_DIR}
                        -DTARGET_BIN=$<TARGET_FILE:hypredrive-cli>
                        -DPACKER_BIN=$<TARGET_FILE:hypredrive-lsseq>
                        -DSEQ_OUTPUT=${CMAKE_BINARY_DIR}/poromech2k_lsseq_test.bin
                        -DMPIEXEC=${MPIEXEC_EXECUTABLE}
                        -DMPI_NUMPROCS=1
                        -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
                        -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
                        -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
                        -DCONFIG_FILE=${CMAKE_SOURCE_DIR}/examples/ex7.yml
                        "-DTARGET_ARGS:STRING=${_hypredrv_gpu_device_lazy_init_overrides_encoded}"
                        "-DREQUIRE_CONTAINS:STRING=Solving linear system #2"
                        -P ${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_RunScript.cmake
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            )
            set_tests_properties(hypredrive_test_ex7_sequence_pack
                PROPERTIES
                FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}"
                SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
                LABELS "integration;hypredrive"
            )
            hypredrv_maybe_disable_gpu_test(hypredrive_test_ex7_sequence_pack)
            hypredrv_set_gpu_test_resources(hypredrive_test_ex7_sequence_pack 1)
            hypredrv_append_test_environment(hypredrive_test_ex7_sequence_pack)
        endif()
        if (HYPREDRV_HAVE_HYPRE_23000_DEV0)
            add_hypredrive_test(ex1b_1proc 1 ex1b.yml)
        endif()
        if (HYPREDRV_HAVE_HYPRE_22500_DEV0)
            add_hypredrive_test(ex1c_1proc 1 ex1c.yml)
            add_hypredrive_test(ex1d_1proc 1 ex1d.yml)
        endif()
        if (HYPREDRV_HAVE_HYPRE_23300_DEV0)
            add_hypredrive_test(ex3_1proc 1 ex3.yml)
            add_hypredrive_test(ex3_flow_1proc 1 ex3-flow.yml)
        endif()
        if (HYPREDRV_HAVE_HYPRE_30000_DEV0)
            if(_hypredrv_gpu_enabled)
                set(_ex7_tagres_require_contains
                    "Initial L2 norm of residual"
                    "Final L2 norm of residual"
                )
                set(_ex7_tagerr_require_contains
                    "Initial L2 norm of error"
                    "Final L2 norm of error"
                )
            else()
                set(_ex7_tagres_require_contains
                    "Initial L2 norm of r0"
                    "Initial L2 norm of r1"
                )
                set(_ex7_tagerr_require_contains
                    "Initial L2 norm of e0"
                    "Final L2 norm of e0"
                )
            endif()
            add_hypredrive_cli_test(ex7_cli_tagres 1 ex7-tagged-gmres.yml
                OVERRIDES
                    --solver:gmres:print_level 4
                REQUIRE_CONTAINS
                    ${_ex7_tagres_require_contains}
            )
            add_hypredrive_cli_test(ex7_cli_tagerr_randsol 1 ex7-tagged-gmres.yml
                OVERRIDES
                    --solver:gmres:print_level 8
                    --linear_system:rhs_mode randsol
                REQUIRE_CONTAINS
                    "rhs_mode: randsol"
                    ${_ex7_tagerr_require_contains}
            )
            add_hypredrive_cli_test(ex7_cli_tagerr_scale 1 ex7-tagged-gmres.yml
                OVERRIDES
                    --solver:gmres:print_level 8
                    --linear_system:rhs_mode randsol
                    --solver:scaling:enabled true
                    --solver:scaling:type dofmap_mag
                REQUIRE_CONTAINS
                    "rhs_mode: randsol"
                    "type: dofmap_mag"
                    ${_ex7_tagerr_require_contains}
            )
            unset(_ex7_tagres_require_contains)
            unset(_ex7_tagerr_require_contains)
            add_hypredrive_cli_test(ex7_cli_stats2 1 ex7.yml
                OVERRIDES
                    --general:statistics 2
                    --linear_system:last_suffix 4
                REQUIRE_CONTAINS
                    "statistics: 2"
                    "STATISTICS SUMMARY:"
                    "|   Min. |"
                    "|   Max. |"
                    "|   Avg. |"
                    "|   Std. |"
                    "|  Total |"
            )
        endif()
        if (HYPREDRV_HAVE_HYPRE_30100_DEV5)
            set(_hypredrv_mgr_examples
                "ex3_nested_1|1|ex3-mgr_Frelax_gmres.yml"
                "ex3_nested_2|1|ex3-mgr_coarse_gmres_amg.yml"
                "ex4_4proc|4|ex4.yml"
            )
            foreach(_case IN LISTS _hypredrv_mgr_examples)
                string(REPLACE "|" ";" _parts "${_case}")
                list(GET _parts 0 _name)
                list(GET _parts 1 _nprocs)
                list(GET _parts 2 _config)
                add_hypredrive_test(${_name} ${_nprocs} ${_config})
            endforeach()
            unset(_hypredrv_mgr_examples)
            # TODO: the following requires a hypre fix
            # add_hypredrive_cli_test(ex4_cli_mgr_print_level_4proc 4 ex4.yml
            #     OVERRIDES
            #         --preconditioner:mgr:print_level 1
            #     REQUIRE_CONTAINS
            #         "MGR SETUP PARAMETERS:"
            # )
            add_hypredrive_cli_test(ex4_cli_mgr_g_ilu 1 ex4.yml
                OVERRIDES
                    --preconditioner:mgr:print_level 1
                    --preconditioner:mgr:level:1:g_relaxation none
                    --preconditioner:mgr:level:0:g_relaxation ilu
                REQUIRE_CONTAINS
                    "g_relaxation: ilu"
                    "[0, 1]     Unknown         Jacobi"
            )
            # Managed global smoothers use hypre's generic callback protocol;
            # its native table labels that slot Unknown, irrespective of method.
            add_hypredrive_cli_test(ex4_cli_mgr_g_amg 1 ex4.yml
                OVERRIDES
                    --preconditioner:mgr:print_level 1
                    --preconditioner:mgr:level:1:g_relaxation none
                    --preconditioner:mgr:level:0:g_relaxation amg
                REQUIRE_CONTAINS
                    "g_relaxation: amg"
                    "[0, 1]     Unknown         Jacobi"
            )
            add_hypredrive_cli_test(ex4_cli_mgr_f_ilu 1 ex4.yml
                OVERRIDES
                    --preconditioner:mgr:print_level 1
                    --preconditioner:mgr:level:1:g_relaxation none
                    --preconditioner:mgr:level:0:f_relaxation ilu
                REQUIRE_CONTAINS
                    "f_relaxation: ilu"
                    "[0, 1]     Unknown        BJ-ILU0"
            )
            add_hypredrive_cli_test(ex4_cli_mgr_f_amg 1 ex4.yml
                OVERRIDES
                    --preconditioner:mgr:print_level 1
                    --preconditioner:mgr:level:1:g_relaxation none
                    --preconditioner:mgr:level:0:f_relaxation amg
                REQUIRE_CONTAINS
                    "f_relaxation: amg"
                    "User AMG"
                    "Strength Threshold = 0.250000"
                    "Coarsening type = "
            )
        endif()
        if (HYPREDRV_HAVE_HYPRE_23300_DEV0)
            add_hypredrive_test(ex5_1proc 1 ex5.yml)
            add_hypredrive_test(ex5_mgr_solver_1proc 1 ex5-solver.yml)
        endif()
        if (HYPREDRV_ENABLE_EIGSPEC)
            # Keep output in the wrapper's private work directory. data/ is an input link.
            add_hypredrive_cli_test(ex6_1proc 1 ex6.yml
                OVERRIDES --linear_system:eigspec:output_prefix eig
            )
            if(NOT _hypredrv_gpu_enabled)
                # The 5625-row dense solve can take several minutes with debug BLAS.
                set_tests_properties(hypredrive_test_ex6_1proc PROPERTIES TIMEOUT 360)
            endif()
        endif()
        if (HYPREDRV_HAVE_HYPRE_23300_DEV0)
            add_hypredrive_test(ex7_1proc 1 ex7.yml)
            add_hypredrive_cli_test(ex7_cli_reps4_ls4 1 ex7.yml
                OVERRIDES --general:num_repetitions 4 --linear_system:last_suffix 4
                REQUIRE_CONTAINS ${_cli_ex7_reps4_ls4_require_contains}
            )
        endif()
        if(HYPREDRV_HAVE_HYPRE_30100_DEV55)
            add_hypredrive_test(ex1_schwarz_1proc 1
                ex1-schwarz.yml)
            add_hypredrive_test(ex1_schwarz_4proc 4
                ex1-schwarz-4proc.yml)
            add_hypredrive_test(ex1_schwarz_ilut_1proc 1
                ex1-schwarz-ilut.yml)
            add_hypredrive_test(ex1_schwarz_ilut_4proc 4
                ex1-schwarz-ilut-4proc.yml)
            if(HYPREDRV_HAVE_HYPRE_USING_DSUPERLU)
                add_hypredrive_test(ex1_schwarz_spdirect_1proc 1
                    ex1-schwarz-spdirect.yml)
                add_hypredrive_test(ex1_schwarz_spdirect_4proc 4
                    ex1-schwarz-spdirect-4proc.yml)
            endif()
        endif()
        if(HYPREDRV_HAVE_HYPRE_USING_DSUPERLU)
            add_hypredrive_test(ex7_mgr_frelax_spdirect_1proc 1
                ex7-mgr-frelax-spdirect.yml)
            add_hypredrive_test(ex7_mgr_grelax_spdirect_1proc 1
                ex7-mgr-grelax-spdirect.yml)
            add_hypredrive_test(ex7_mgr_coarsest_spdirect_1proc 1
                ex7-mgr-coarsest-spdirect.yml)
        endif()
        if(HYPREDRV_HAVE_HYPRE_USING_DSUPERLU AND HYPREDRV_HAVE_HYPRE_30100_DEV0)
            set(_hypredrv_superlu_dist_examples
                "ex3_mgr_frelax_spdirect_1proc|1|ex3-mgr-frelax-spdirect.yml"
                "ex3_mgr_grelax_spdirect_1proc|1|ex3-mgr-grelax-spdirect.yml"
                "ex3_mgr_coarsest_spdirect_1proc|1|ex3-mgr-coarsest-spdirect.yml"
            )
            foreach(_case IN LISTS _hypredrv_superlu_dist_examples)
                string(REPLACE "|" ";" _parts "${_case}")
                list(GET _parts 0 _name)
                list(GET _parts 1 _nprocs)
                list(GET _parts 2 _config)
                add_hypredrive_test(${_name} ${_nprocs} ${_config})
            endforeach()
            unset(_hypredrv_superlu_dist_examples)
        endif()
        if (HYPREDRV_HAVE_HYPRE_30100_DEV5)
            add_hypredrive_test(ex7_nested_mgr_1proc 1 ex7-nested-mgr.yml)
            add_hypredrive_test(ex7_nested_krylov_mgr_1proc 1
                ex7-nested-krylov-mgr.yml)
        endif()
        if (HYPREDRV_HAVE_HYPRE_30000_DEV0)
            add_hypredrive_cli_test(ex7_cli_dofmap_scaling 1 ex7.yml
                OVERRIDES --solver:scaling:enabled true --solver:scaling:type dofmap_mag
                REQUIRE_CONTAINS "scaling:" "enabled:" "type: dofmap_mag"
            )
            add_hypredrive_test(ex7_custom_scaling 1 ex7-custom-scaling.yml)
        endif()
        if(HYPREDRV_HAVE_HYPRE_30100_DEV50)
            # MGR cycle type tests (5 linear systems each)
            foreach(_cycle_case IN ITEMS
                "v;ex7-mgr-cycle-v.yml"
                "v01;ex7-mgr-cycle-v01.yml"
                "v11;ex7-mgr-cycle-v11.yml"
                "w;ex7-mgr-cycle-w.yml"
                "w11;ex7-mgr-cycle-w11.yml"
            )
                list(GET _cycle_case 0 _suffix)
                list(GET _cycle_case 1 _cfg)
                set(_tname "hypredrive_test_ex7_mgr_cycle_${_suffix}_1proc")
                add_test(NAME ${_tname}
                    COMMAND ${CMAKE_COMMAND}
                            -DLAUNCH_DIR=${CMAKE_SOURCE_DIR}
                            -DTARGET_BIN=$<TARGET_FILE:hypredrive-cli>
                            -DMPIEXEC=${MPIEXEC_EXECUTABLE}
                            -DMPI_NUMPROCS=1
                            -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
                            -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
                            -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
                            -DCONFIG_FILE=${CMAKE_SOURCE_DIR}/examples/${_cfg}
                            ${_hypredrv_gpu_device_lazy_init_override_arg}
                            "-DREQUIRE_CONTAINS:STRING=Solving linear system #4"
                            -P ${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_RunScript.cmake
                    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                )
                set_tests_properties(${_tname}
                    PROPERTIES
                    FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}"
                    SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
                    LABELS "integration;hypredrive"
                )
                hypredrv_maybe_disable_gpu_test(${_tname})
                hypredrv_set_gpu_test_resources(${_tname} 1)
                hypredrv_append_test_environment(${_tname})
            endforeach()
            unset(_cycle_case)
            unset(_suffix)
            unset(_cfg)
            unset(_tname)
        endif()
        if (HYPREDRV_HAVE_HYPRE_23000_DEV0)
            set(_hypredrv_ex8_examples
                "ex8_1proc|1|ex8.yml"
                "ex8a_4proc|4|ex8-multi-1.yml"
                "ex8b_4proc|4|ex8-multi-2.yml"
            )
            foreach(_case IN LISTS _hypredrv_ex8_examples)
                string(REPLACE "|" ";" _parts "${_case}")
                list(GET _parts 0 _name)
                list(GET _parts 1 _nprocs)
                list(GET _parts 2 _config)
                add_hypredrive_test(${_name} ${_nprocs} ${_config})
            endforeach()
            unset(_hypredrv_ex8_examples)
        endif()
        if (HYPREDRV_HAVE_HYPRE_30100_DEV38)
            add_test(NAME hypredrive_test_ex7_mgr_frelax_reuse_1proc
                COMMAND ${CMAKE_COMMAND}
                        -DLAUNCH_DIR=${CMAKE_SOURCE_DIR}
                        -DTARGET_BIN=$<TARGET_FILE:hypredrive-cli>
                        -DMPIEXEC=${MPIEXEC_EXECUTABLE}
                        -DMPI_NUMPROCS=1
                        -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
                        -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
                        -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
                        -DCONFIG_FILE=${CMAKE_SOURCE_DIR}/examples/ex7-mgr-frelax-reuse.yml
                        ${_hypredrv_gpu_device_lazy_init_override_arg}
                        "-DREQUIRE_CONTAINS:STRING=preserving cached MGR handles across destroy|MGR F-relax setup reuse at level 0: reuse=1|Solving linear system #4"
                        -P ${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_RunScript.cmake
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            )
            set_tests_properties(hypredrive_test_ex7_mgr_frelax_reuse_1proc
                PROPERTIES
                FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}"
                SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
                LABELS "integration;hypredrive"
            )
            hypredrv_maybe_disable_gpu_test(hypredrive_test_ex7_mgr_frelax_reuse_1proc)
            hypredrv_set_gpu_test_resources(hypredrive_test_ex7_mgr_frelax_reuse_1proc 1)
            hypredrv_append_test_environment(hypredrive_test_ex7_mgr_frelax_reuse_1proc
                "HYPREDRV_LOG_LEVEL=4")

            add_test(NAME hypredrive_test_ex7_mgr_grelax_reuse_1proc
                COMMAND ${CMAKE_COMMAND}
                        -DLAUNCH_DIR=${CMAKE_SOURCE_DIR}
                        -DTARGET_BIN=$<TARGET_FILE:hypredrive-cli>
                        -DMPIEXEC=${MPIEXEC_EXECUTABLE}
                        -DMPI_NUMPROCS=1
                        -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
                        -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
                        -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
                        -DCONFIG_FILE=${CMAKE_SOURCE_DIR}/examples/ex7-mgr-grelax-reuse.yml
                        ${_hypredrv_gpu_device_lazy_init_override_arg}
                        "-DREQUIRE_CONTAINS:STRING=preserving cached MGR handles across destroy|grelax=1|MGR G-relax setup reuse at level 2: reuse=1|Solving linear system #4"
                        -P ${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_RunScript.cmake
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            )
            set_tests_properties(hypredrive_test_ex7_mgr_grelax_reuse_1proc
                PROPERTIES
                FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}"
                SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
                LABELS "integration;hypredrive"
            )
            hypredrv_maybe_disable_gpu_test(hypredrive_test_ex7_mgr_grelax_reuse_1proc)
            hypredrv_set_gpu_test_resources(hypredrive_test_ex7_mgr_grelax_reuse_1proc 1)
            hypredrv_append_test_environment(hypredrive_test_ex7_mgr_grelax_reuse_1proc
                "HYPREDRV_LOG_LEVEL=4")

            add_test(NAME hypredrive_test_ex7_mgr_coarse_reuse_1proc
                COMMAND ${CMAKE_COMMAND}
                        -DLAUNCH_DIR=${CMAKE_SOURCE_DIR}
                        -DTARGET_BIN=$<TARGET_FILE:hypredrive-cli>
                        -DMPIEXEC=${MPIEXEC_EXECUTABLE}
                        -DMPI_NUMPROCS=1
                        -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
                        -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
                        -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
                        -DCONFIG_FILE=${CMAKE_SOURCE_DIR}/examples/ex7-mgr-coarse-reuse.yml
                        ${_hypredrv_gpu_device_lazy_init_override_arg}
                        "-DREQUIRE_CONTAINS:STRING=preserving cached MGR handles across destroy|coarse=1|MGR coarsest setup reuse: reuse=1|Solving linear system #4"
                        -P ${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_RunScript.cmake
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            )
            set_tests_properties(hypredrive_test_ex7_mgr_coarse_reuse_1proc
                PROPERTIES
                FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}"
                SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
                LABELS "integration;hypredrive"
            )
            hypredrv_maybe_disable_gpu_test(hypredrive_test_ex7_mgr_coarse_reuse_1proc)
            hypredrv_set_gpu_test_resources(hypredrive_test_ex7_mgr_coarse_reuse_1proc 1)
            hypredrv_append_test_environment(hypredrive_test_ex7_mgr_coarse_reuse_1proc
                "HYPREDRV_LOG_LEVEL=4")

            # MGR setup statistics (print_level >= 1) combined with solver reuse
            foreach(_stats_case IN ITEMS
                "frelax_reuse|ex7-mgr-frelax-reuse.yml"
                "coarse_reuse|ex7-mgr-coarse-reuse.yml"
                "coarse_ilu_reuse|ex7-mgr-coarse-ilu-reuse.yml"
                "blk_jacobi_restriction|ex7-mgr-blk-jacobi-restriction.yml"
                "blk_jacobi_level1|ex7-mgr-blk-jacobi-level1.yml"
                "frelax_krylov_reuse|ex7-mgr-frelax-krylov-reuse.yml"
                "frelax_schwarz|ex7-mgr-frelax-schwarz.yml"
            )
                string(REPLACE "|" ";" _stats_parts "${_stats_case}")
                list(GET _stats_parts 0 _stats_name)
                list(GET _stats_parts 1 _stats_cfg)
                if (NOT HYPREDRV_HAVE_HYPRE_30201_DEV5 AND
                    _stats_name MATCHES "^(frelax_reuse|coarse_reuse|coarse_ilu_reuse|blk_jacobi_restriction|blk_jacobi_level1|frelax_schwarz)$")
                    continue()
                endif()
                add_hypredrive_cli_test(ex7_mgr_${_stats_name}_stats_cli 1 ${_stats_cfg}
                    OVERRIDES
                        --preconditioner:mgr:print_level 1
                    REQUIRE_CONTAINS
                        "MGR SETUP PARAMETERS"
                        "Solving linear system #4"
                )
            endforeach()
            unset(_stats_case)
            unset(_stats_parts)
            unset(_stats_name)
            unset(_stats_cfg)

            add_test(NAME hypredrive_test_ex7_mgr_frelax_ilu_reuse_1proc
                COMMAND ${CMAKE_COMMAND}
                        -DLAUNCH_DIR=${CMAKE_SOURCE_DIR}
                        -DTARGET_BIN=$<TARGET_FILE:hypredrive-cli>
                        -DMPIEXEC=${MPIEXEC_EXECUTABLE}
                        -DMPI_NUMPROCS=1
                        -DMPI_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
                        -DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}
                        -DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}
                        -DCONFIG_FILE=${CMAKE_SOURCE_DIR}/examples/ex7-mgr-frelax-ilu-reuse.yml
                        ${_hypredrv_gpu_device_lazy_init_override_arg}
                        "-DREQUIRE_CONTAINS:STRING=preserving cached MGR handles across destroy|frelax=1|MGR F-relax setup reuse at level 0: reuse=1|Solving linear system #4"
                        -P ${CMAKE_CURRENT_LIST_DIR}/HYPREDRV_RunScript.cmake
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            )
            set_tests_properties(hypredrive_test_ex7_mgr_frelax_ilu_reuse_1proc
                PROPERTIES
                FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}"
                SKIP_REGULAR_EXPRESSION "\\[test\\] Skipping example:"
                LABELS "integration;hypredrive"
            )
            hypredrv_maybe_disable_gpu_test(hypredrive_test_ex7_mgr_frelax_ilu_reuse_1proc)
            hypredrv_set_gpu_test_resources(hypredrive_test_ex7_mgr_frelax_ilu_reuse_1proc 1)
            hypredrv_append_test_environment(hypredrive_test_ex7_mgr_frelax_ilu_reuse_1proc
                "HYPREDRV_LOG_LEVEL=4")
        endif()

        hypredrv_flush_batched_hypredrive_tests()

        if(HYPREDRV_HAVE_HYPRE_30200_DEV0)
            # The new GEOS MGR strategy datasets require the HYPRE 3.2.0 MGR
            # behavior.  They keep their own input YAML in each
            # MPI-layout directory.  Use the configured data list instead of
            # globbing the source tree: datasets are downloaded after configure
            # in CI and are intentionally ignored by git.
            get_property(_sanitizer_enabled GLOBAL PROPERTY HYPREDRV_SANITIZER_ENABLED)
            foreach(_dataset_name IN LISTS HYPREDRV_DATASETS)
                # Upstream column-lumped MGR restriction leaks through v3.2.0.
                # Keep these datasets in normal runs, and exercise them under
                # LSan on master where the upstream fix is available.
                if(_sanitizer_enabled AND NOT HYPREDRV_HAVE_HYPRE_30200_DEV1 AND
                   _dataset_name MATCHES "^(tcmpf1k|tcmpres1k|tmpporo1k)$")
                    message(STATUS "Skipping ${_dataset_name} under sanitizers: requires hypre > 3.2.0")
                    continue()
                endif()
                # These datasets use different input arrangements and have
                # dedicated regressions elsewhere in this file.
                if(_dataset_name STREQUAL "compflow6k" OR
                   _dataset_name STREQUAL "poromech2k" OR
                   _dataset_name STREQUAL "ps3d10pt7")
                    continue()
                endif()

                # The MHD strategy inputs use nested MGR F-relaxation, which was
                # added on the HYPRE 3.1 development stream at develop >= 5.
                # Keep these tests enabled for supported HYPRE builds, but do not
                # make the older-version compatibility configurations fail on a
                # feature they cannot provide.
                if(_dataset_name MATCHES "^mhd" AND NOT HYPREDRV_HAVE_HYPRE_30100_DEV5)
                    message(STATUS
                        "Skipping ${_dataset_name} dataset regressions: "
                        "nested MGR F-relaxation requires HYPRE >= 3.1.0 develop >= 5")
                    continue()
                endif()

                foreach(_dataset_variant IN ITEMS np1 np4)
                    if(_dataset_variant STREQUAL "np1")
                        set(_dataset_num_procs 1)
                    else()
                        set(_dataset_num_procs 4)
                    endif()

                    set(_dataset_variant_dir
                        "${CMAKE_SOURCE_DIR}/data/${_dataset_name}/${_dataset_variant}")
                    string(MAKE_C_IDENTIFIER
                        "${_dataset_name}_${_dataset_variant}" _dataset_test_suffix)
                    set(_dataset_test_name
                        "hypredrive_test_${_dataset_test_suffix}")

                    add_executable_test(${_dataset_test_name} hypredrive-cli
                        ${_dataset_num_procs}
                        WORKING_DIRECTORY "${_dataset_variant_dir}"
                        REQUIRE_DATASET "${_dataset_variant_dir}"
                        ARGS input.yml
                        REQUIRE_CONTAINS "Solving linear system #0"
                    )
                    set_tests_properties(${_dataset_test_name}
                        PROPERTIES
                            LABELS "integration;hypredrive;dataset"
                    )
                endforeach()
            endforeach()
        else()
            message(STATUS
                "Skipping GEOS MGR dataset tests: HYPRE >= 3.2.0 is required")
        endif()
        unset(_dataset_variant_dir)
        unset(_dataset_variant)
        unset(_dataset_num_procs)
        unset(_dataset_name)
        unset(_dataset_test_suffix)
        unset(_dataset_test_name)

        # Test main.c help/usage/error branches
        # Note: --help exits with 0, so we need to allow that
        add_executable_test(hypredrive_help hypredrive-cli 1 ARGS "--help" FAIL_REGULAR_EXPRESSION "^$")
        add_executable_test(hypredrive_help_short hypredrive-cli 1 ARGS "-h" FAIL_REGULAR_EXPRESSION "^$")
        add_executable_test(hypredrive_no_args hypredrive-cli 1 ARGS "" FAIL_REGULAR_EXPRESSION "^$")
        set_tests_properties(hypredrive_no_args PROPERTIES WILL_FAIL TRUE)

        set(_cli_matrix "${CMAKE_CURRENT_BINARY_DIR}/cli-smoke.A")
        set(_cli_config "${CMAKE_CURRENT_BINARY_DIR}/cli-smoke.yml")
        file(CONFIGURE OUTPUT "${_cli_matrix}.00000" CONTENT "0 0 0 0\n0 0 2.0\n")
        file(CONFIGURE OUTPUT "${_cli_config}" CONTENT
            "linear_system:\n  matrix_filename: @_cli_matrix@\n  rhs_mode: ones\nsolver: pcg\npreconditioner: jacobi\n" @ONLY)

        # System information is hidden by default.
        add_executable_test(hypredrive_info_default hypredrive-cli 1
            ARGS "${_cli_config}"
            REQUIRE_CONTAINS "HYPRE execution policy:"
            FAIL_REGULAR_EXPRESSION "${HYPREDRV_FAIL_REGEX_DEFAULT}|System Information"
        )

        # Exercise the long-form info flag parsing ("--info").
        add_executable_test(hypredrive_info_longflag hypredrive-cli 1
            ARGS "--info" "${_cli_config}"
            REQUIRE_CONTAINS "System Information" "HYPRE execution policy:"
        )

        # Exercise config-file detection when override args are present
        add_executable_test(hypredrive_cli_extra hypredrive-cli 1
            ARGS "${_cli_config}" "--args" "--solver:pcg:max_iter" "5"
            FAIL_REGULAR_EXPRESSION "^$"
        )
        add_executable_test(hypredrive_cli_extra_nodash hypredrive-cli 1
            ARGS "${_cli_config}" "--args" "solver:pcg:max_iter" "5"
            REQUIRE_CONTAINS "max_iter: 5"
        )

        # Preconditioner presets, several configurations, and rejected options.
        add_executable_test(hypredrive_cli_extra_preset hypredrive-cli 1
            ARGS "-p" "poisson" "${_cli_config}" "--prec-preset" "elasticity_2d"
            REQUIRE_CONTAINS "HYPRE execution policy:"
        )
        add_executable_test(hypredrive_cli_extra_cases hypredrive-cli 1
            ARGS "${_cli_config}" "-a" "--solver:pcg:max_iter" "5" "${_cli_config}" "-i"
            REQUIRE_CONTAINS "hypredrive case 1/2" "hypredrive case 2/2"
        )
        foreach(_case "preset_value;${_cli_config};-p" "unknown;${_cli_config};--bogus;--bogus2"
                "no_config;--info")
            list(POP_FRONT _case _name)
            add_executable_test(hypredrive_cli_rejects_${_name} hypredrive-cli 1
                ARGS ${_case} FAIL_REGULAR_EXPRESSION "^$")
            set_tests_properties(hypredrive_cli_rejects_${_name} PROPERTIES
                PASS_REGULAR_EXPRESSION "unknown or incomplete option|[Uu]sage")
        endforeach()

        # Library calls return errors; the CLI turns them into an error report
        # and a failing exit through HYPREDRV_SAFE_CALL.
        add_executable_test(hypredrive_cli_error_aborts hypredrive-cli 1
            ARGS "${_cli_config}" "--args" "--linear_system:matrix_filename"
                 "data/no-such-dir/no-such-matrix"
            FAIL_REGULAR_EXPRESSION "^$"
        )
        set_tests_properties(hypredrive_cli_error_aborts PROPERTIES
            PASS_REGULAR_EXPRESSION "HYPREDRIVE Failure!!!.*Invalid filename")

        # A '#' inside a quoted value is part of the value, not the start of a comment.
        set(_cli_hash_matrix "${CMAKE_CURRENT_BINARY_DIR}/cli-smoke#hash.A")
        set(_cli_hash_config "${CMAKE_CURRENT_BINARY_DIR}/cli-smoke-hash.yml")
        file(CONFIGURE OUTPUT "${_cli_hash_matrix}.00000" CONTENT "0 0 0 0\n0 0 2.0\n")
        file(CONFIGURE OUTPUT "${_cli_hash_config}" CONTENT
            "linear_system:\n  matrix_filename: \"@_cli_hash_matrix@\" # comment\n  rhs_mode: ones\nsolver: pcg\npreconditioner: jacobi\n" @ONLY)
        add_executable_test(hypredrive_cli_hash_in_quoted_path hypredrive-cli 1
            ARGS "${_cli_hash_config}"
            REQUIRE_CONTAINS "HYPRE execution policy:"
        )

        # File names that would overflow hypre's fixed-size reader buffers are rejected
        # with a clear message instead of crashing inside hypre.
        string(REPEAT "d" 300 _cli_long_name)
        add_executable_test(hypredrive_cli_rejects_long_filename hypredrive-cli 1
            ARGS "${_cli_config}" "--args" "--linear_system:matrix_filename"
                 "${_cli_long_name}"
            FAIL_REGULAR_EXPRESSION "^$"
        )
        set_tests_properties(hypredrive_cli_rejects_long_filename PROPERTIES
            PASS_REGULAR_EXPRESSION "hypre's file readers accept at most")

        # A matrix file that exists but cannot be parsed is reported as a read
        # failure, not as a missing file.
        set(_cli_bad_matrix "${CMAKE_CURRENT_BINARY_DIR}/cli-smoke-bad.A")
        file(CONFIGURE OUTPUT "${_cli_bad_matrix}.00000" CONTENT "not a matrix\n")
        add_executable_test(hypredrive_cli_rejects_unreadable_matrix hypredrive-cli 1
            ARGS "${_cli_config}" "--args" "--linear_system:matrix_filename"
                 "${_cli_bad_matrix}"
            FAIL_REGULAR_EXPRESSION "^$"
        )
        set_tests_properties(hypredrive_cli_rejects_unreadable_matrix PROPERTIES
            PASS_REGULAR_EXPRESSION "Failed to read matrix file")
        set(_cli_bad_rhs "${CMAKE_CURRENT_BINARY_DIR}/cli-smoke-bad.b")
        file(CONFIGURE OUTPUT "${_cli_bad_rhs}.00000" CONTENT "not a vector\n")
        add_executable_test(hypredrive_cli_rejects_unreadable_rhs hypredrive-cli 1
            ARGS "${_cli_config}" "--args" "--linear_system:rhs_mode" "file"
                 "--linear_system:rhs_filename" "${_cli_bad_rhs}"
            FAIL_REGULAR_EXPRESSION "^$"
        )
        set_tests_properties(hypredrive_cli_rejects_unreadable_rhs PROPERTIES
            PASS_REGULAR_EXPRESSION "Failed to read vector file")
    else()
        message(STATUS "Skipping hypredrive integration tests (requires hypre >= 2.19.0).")
    endif()
endif()
