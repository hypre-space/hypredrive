# Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: MIT

# Download a dataset archive, verify its SHA-256 checksum, and extract it.
# Usage: cmake -DURL=<url> -DTARBALL=<file> -DDEST=<dir> -DSHA256=<hash>
#              [-DSTAMP=<file>] [-DREQUIRED=ON|OFF] -P <this file>
# STAMP is touched after a successful extraction. When REQUIRED is OFF, a download
# that fails (for example offline) only warns and leaves STAMP absent, so the next
# build tries again; a checksum mismatch always fails.

foreach(_var URL TARBALL DEST SHA256)
    if(NOT ${_var})
        message(FATAL_ERROR "HYPREDRV_FetchDataset.cmake: ${_var} is required")
    endif()
endforeach()

# Retry transient gateway/server errors (for example Zenodo 429/5xx) with
# exponential backoff: 2, 5, 15, 30 and 60 seconds between six attempts.
set(_backoff_seconds 2 5 15 30 60)
set(_verified FALSE)
foreach(_attempt RANGE 1 6)
    file(REMOVE "${TARBALL}")
    file(DOWNLOAD "${URL}" "${TARBALL}"
        TLS_VERIFY ON
        INACTIVITY_TIMEOUT 60
        STATUS _status)
    list(GET _status 0 _code)
    if(_code EQUAL 0)
        file(SHA256 "${TARBALL}" _actual)
        if("${_actual}" STREQUAL "${SHA256}")
            set(_verified TRUE)
            break()
        endif()
        message(STATUS
            "Download attempt ${_attempt} of ${URL} had checksum mismatch: "
            "${_actual} != ${SHA256}")
    else()
        message(STATUS "Download attempt ${_attempt} of ${URL} failed: ${_status}")
        # Do not sleep through all backoff retries when offline and datasets are optional
        # (curl status 6: could not resolve host).
        if(NOT REQUIRED AND _code EQUAL 6)
            break()
        endif()
    endif()
    if(_attempt LESS 6)
        math(EXPR _idx "${_attempt} - 1")
        list(GET _backoff_seconds ${_idx} _delay)
        execute_process(COMMAND ${CMAKE_COMMAND} -E sleep ${_delay})
    endif()
endforeach()
if(NOT _verified)
    file(REMOVE "${TARBALL}")
    if(NOT _code EQUAL 0 AND NOT REQUIRED)
        message(WARNING
            "Could not download ${URL}: ${_status}\n"
            "Tests that need this dataset will be skipped. Build the 'data' target again "
            "when the network is available, or configure with -DHYPREDRV_DATASETS= to "
            "skip datasets.")
        return()
    elseif(NOT _code EQUAL 0)
        message(FATAL_ERROR "Failed to download ${URL}: ${_status}")
    else()
        message(FATAL_ERROR "Checksum mismatch for ${TARBALL}: ${_actual} != ${SHA256}")
    endif()
endif()

file(ARCHIVE_EXTRACT INPUT "${TARBALL}" DESTINATION "${DEST}")
if(STAMP)
    file(TOUCH "${STAMP}")
endif()
