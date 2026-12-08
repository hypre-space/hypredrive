/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef COMP_HEADER
#define COMP_HEADER

#include <stddef.h>
#include <stdint.h>

typedef enum
{
   COMP_NONE  = 0,
   COMP_ZLIB  = 1,
   COMP_ZSTD  = 2,
   COMP_LZ4   = 3,
   COMP_LZ4HC = 4,
   COMP_BLOSC = 5
} comp_alg_t;

typedef struct
{
   int (*read_at)(void *, uint64_t, void *, size_t);
   void *ctx;
} hypredrv_SliceSource;

typedef struct hypredrv_SliceStream_struct hypredrv_SliceStream;

const char *hypredrv_compression_get_name(comp_alg_t);
const char *hypredrv_compression_get_extension(comp_alg_t);
void        hypredrv_compress(comp_alg_t, size_t, const void *, size_t *, void **, int);
void        hypredrv_decompress(comp_alg_t, size_t, const void *, size_t *, void **);
int hypredrv_decompress_slice(comp_alg_t, size_t, const void *, size_t, size_t, void **);
hypredrv_SliceStream *hypredrv_SliceStreamCreate(comp_alg_t, size_t,
                                                 const hypredrv_SliceSource *);
int hypredrv_SliceStreamRead(hypredrv_SliceStream *, const hypredrv_SliceSource *, size_t,
                             size_t, void **);
void hypredrv_SliceStreamDestroy(hypredrv_SliceStream **);

#endif /* COMP_HEADER */
