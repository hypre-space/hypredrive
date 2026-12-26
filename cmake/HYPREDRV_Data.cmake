# Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: MIT

# Dataset download/extract helper targets (uses Zenodo record)

if(NOT HYPREDRV_ENABLE_DATA)
  return()
endif()

# Offline builds (common on clusters) should not fail at build time: a failed download
# warns and the tests that need the dataset skip. CI keeps download failures fatal so a
# Zenodo outage cannot silently turn most of the suite into skips.
if(DEFINED ENV{CI} AND NOT "$ENV{CI}" STREQUAL "" AND NOT "$ENV{CI}" MATCHES "^(0|[Ff]alse|FALSE)$")
    set(_hypredrv_data_required_default ON)
else()
    set(_hypredrv_data_required_default OFF)
endif()
option(HYPREDRV_DATA_REQUIRED "Fail the build when a dataset cannot be downloaded"
       ${_hypredrv_data_required_default})
unset(_hypredrv_data_required_default)

set(HYPREDRV_DATA_ZENODO_RECORD "22116856" CACHE STRING "Zenodo record id for datasets")
set(HYPREDRV_DATA_BASE_URL "https://zenodo.org/api/records/${HYPREDRV_DATA_ZENODO_RECORD}/files" CACHE STRING "Base URL for dataset files on Zenodo API")

# Declare archive defaults and the default selection from the same manifest.
macro(hypredrv_dataset name sha256)
    list(APPEND _default_datasets "${name}")
    set(HYPREDRV_ARCHIVE_${name} "${name}.tar.gz" CACHE STRING "Archive name for ${name}")
    set(HYPREDRV_SHA256_${name} "${sha256}" CACHE STRING "SHA-256 checksum for ${name}")
endmacro()

set(_default_datasets)
hypredrv_dataset(alcontact1k 52d941eff73dd3ee66661955cc9f3972a6f45f548c73fd1192f3d7b276791b39)
hypredrv_dataset(cmpf1k 5d008f369e404be977cb33ca9861624b6e82516f592e98b0a9ef727645348fd5)
hypredrv_dataset(cmphyb1k d0f0b1347debf4a8c678f3461d254e649bdba85cea6542e982f6b9d32fc4af64)
hypredrv_dataset(cmpres1k 3efcf7e030714ad55caa7d60be0d7899f478ffb5b08fc67877efd12f255e1a95)
hypredrv_dataset(cmpreshyb1k 3103317daff43c7da03df10295ffd29a06fc0be622f2b44b9cebd25ecb1e3cef)
hypredrv_dataset(compflow6k ba807b3bff32d90e18595ac0e5fb153bba019badc9e8b23bb7b7ac00b21ddd14)
hypredrv_dataset(hspporo1k bb426478f65e8668ba88dd1e6a79a38dcf60beb3c07ab14e996c541b3d0a4c7f)
hypredrv_dataset(hydrofrac1k 9a574bd83dd10cf09bd7d0630498fef628d1d86d27228c88a8432e412926827c)
hypredrv_dataset(immf1k 06f04d657bba1f3546159c86914602f6224d43dbd613133d7267505fbc7e50cc)
hypredrv_dataset(lcontact1k 419b91a908129e33a172d3e0886dfa47272600e707b508c2ecd9002a09f5a607)
hypredrv_dataset(lcontactbs1k 64ff40240fae9bc4cf995f648f48bad73a09110bb841009de68ea214cdaf0a10)
hypredrv_dataset(mhd2dldc1k 8cf133f71a50a57038062b084aa2de3f8e4f3683ec6f74c27f97cba3fa8ee44d)
hypredrv_dataset(mhd3ddbdt1k 52ac170c7114c81862caa2a8ed365b0cd30fe07a90f8411672cc2e71ae0e4f11)
hypredrv_dataset(mpporo1k 4670e3ecef5a5b658f4c210743452a42738efd1e28a9370778bce449b4bd5341)
hypredrv_dataset(mpporores1k 26c9427350af3ab310e7ea83c752602cb9d02087ca5e4fe8bd45223ba24e407f)
hypredrv_dataset(poromech2k 7dbdaf271adbae00bfb45cc76690c4356100418fe4f62eebf66aa43a433e0f5e)
hypredrv_dataset(ps3d10pt7 ae3a96e97cb60c7bf2281b9c8cdbf9c17157e2b136b774eb8bd5adc6f55c4c4a)
hypredrv_dataset(rcmpobl1k 46c78f8bd1deadf9ef76a8e9af4ba4668a0e28b0cb6e883a99502ed05d458c03)
hypredrv_dataset(smef1k 8e69d353b9534a5168dd8f0fa8f69e9fd657fd8d6dc0e7378930852e8e3b0adc)
hypredrv_dataset(sphyb1k 369f9ffa3ad32b6c5b6586e32ec12f5a99a39eb99c2f642d72760ce25e2d415c)
hypredrv_dataset(spporo1k a7e3b924da91df5b7b5188aedb21a2107aba26fea53b67563bb92b445d047cc1)
hypredrv_dataset(spporocf1k d69e2280c25022eac3fe1114ba3c321e7a681097c7602090ec27373517f1c7b9)
hypredrv_dataset(spporoef1k cf3522a0e41d954a79649f9a1862349b34e3aa0d4019683d124c1ba457dadbf3)
hypredrv_dataset(spporores1k 0a004fefb9edd0ea207785d92475e1fe442c1cdc59bacad68102ecbf136086ad)
hypredrv_dataset(spres1k cbc1a9b5bced60f29b38725c613b29ec144e8131fe8a0afd004c7ee5b151f5c4)
hypredrv_dataset(spreshyb1k a666597c476797457fbab2a9deb32f7a4e9294e1adc390cc08fd99d62c5f2c1d)
hypredrv_dataset(tcmpf1k 9792eeca70a0b6118f62773cf483b4c2de043ab72c26109c8e004928d1b462f9)
hypredrv_dataset(tcmpres1k 9afd6be780fe96bc868e65e0948562c260b05330a93d4c363caf3f1a0476291d)
hypredrv_dataset(tmpporo1k 087660c59492dcfc7440dd4a0514394f36c9d206ecd88f4b7fec3e4b941a5eb1)
hypredrv_dataset(tspporo1k 904c455b1da5b11d514f0fcb5279160558cb69424d2ca9865a043850c9bf08c4)
hypredrv_dataset(tspporores1k 327fabb283e3697bc89dec2062676cceceb0b85a2e83f8185f0487ae06dbb43e)
hypredrv_dataset(tspres1k acbe3bbad9a06000500fb5d5636692b7177b323087db85a6024579e591b4a87f)
set(HYPREDRV_DATASETS "${_default_datasets}" CACHE STRING "Datasets to fetch from Zenodo")
if(HYPREDRV_ENABLE_TESTING AND NOT HYPREDRV_DATASETS)
    message(STATUS "HYPREDRV_DATASETS is empty: tests that need the datasets (most solver "
                   "and linear-system tests) will report Skipped")
endif()

set(_dl_dir "${CMAKE_BINARY_DIR}/downloads")
set(_stamp_dir "${CMAKE_BINARY_DIR}/stamps")
file(MAKE_DIRECTORY "${_dl_dir}" "${_stamp_dir}")

set(_dl_extract_script "${CMAKE_SOURCE_DIR}/cmake/HYPREDRV_FetchDataset.cmake")
set(_data_dir "${CMAKE_SOURCE_DIR}/data")

# Require a complete partition set in one format the reader can open.
function(hypredrv_dataset_present out_var dataset_dir name)
    set(prefixes IJ.out.A IJ.out.b)
    if(NOT name STREQUAL "ps3d10pt7")
        list(APPEND prefixes dofmap.out)
    endif()
    set(layouts np1 np4)
    if(name STREQUAL "poromech2k")
        set(layouts)
        foreach(step RANGE 0 24)
            if(step LESS 10)
                set(step "0${step}")
            endif()
            list(APPEND layouts "np1/ls_000${step}")
        endforeach()
    endif()
    foreach(layout IN LISTS layouts)
        set(dir "${dataset_dir}/${layout}")
        file(GLOB parts CONFIGURE_DEPENDS RELATIVE "${dir}"
            "${dir}/IJ.out.A.*" "${dir}/IJ.out.b.*" "${dir}/dofmap.out.*")
        set(last_rank 0)
        if(layout STREQUAL "np4")
            set(last_rank 3)
        endif()
        foreach(prefix IN LISTS prefixes)
            set(suffix "")
            if("${prefix}.00000.bin" IN_LIST parts)
                set(suffix ".bin")
            endif()
            foreach(rank RANGE 0 ${last_rank})
                if(NOT "${prefix}.0000${rank}${suffix}" IN_LIST parts)
                    set(${out_var} FALSE PARENT_SCOPE)
                    return()
                endif()
            endforeach()
        endforeach()
    endforeach()
    set(${out_var} TRUE PARENT_SCOPE)
endfunction()

set(_dataset_stamps)
foreach(dataset IN LISTS HYPREDRV_DATASETS)
    set(archive "${HYPREDRV_ARCHIVE_${dataset}}")
    set(sha256  "${HYPREDRV_SHA256_${dataset}}")
    set(url     "${HYPREDRV_DATA_BASE_URL}/${archive}/content")
    set(tarball "${_dl_dir}/${archive}")
    set(stamp   "${_stamp_dir}/data_${dataset}.stamp")
    set(dataset_dir "${_data_dir}/${dataset}")

    hypredrv_dataset_present(_dataset_exists "${dataset_dir}" "${dataset}")
    if(_dataset_exists)
        add_custom_command(OUTPUT "${stamp}"
            COMMAND ${CMAKE_COMMAND} -E touch "${stamp}"
            COMMENT "Dataset ${dataset} already present"
            VERBATIM
        )
    else()
        # A previous build's stamp may outlive an extracted partition.
        file(REMOVE "${stamp}")
        add_custom_command(OUTPUT "${stamp}"
          COMMAND ${CMAKE_COMMAND} -E echo "Fetching ${dataset} from ${url}"
          COMMAND ${CMAKE_COMMAND} -DURL=${url} -DTARBALL=${tarball} -DDEST=${_data_dir}
                  -DSHA256=${sha256} -DSTAMP=${stamp}
                  -DREQUIRED=${HYPREDRV_DATA_REQUIRED} -P "${_dl_extract_script}"
          COMMENT "Download and extract dataset: ${dataset}"
          VERBATIM
        )
    endif()

    list(APPEND _dataset_stamps "${stamp}")
endforeach()

# Part of the default build so tests find their datasets, but no executable depends on
# it: building only hypredrive-cli or the library never downloads anything.
add_custom_target(data ALL
    DEPENDS ${_dataset_stamps}
)

add_custom_target(data-clean
    COMMAND ${CMAKE_COMMAND} -E rm -f ${_dataset_stamps}
    COMMENT "Remove dataset fetch stamps (extracted files remain under data/)"
)
