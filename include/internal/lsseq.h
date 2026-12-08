/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef LSSEQ_HEADER
#define LSSEQ_HEADER

#include <stddef.h>
#include <stdint.h>
#include "HYPRE.h"
#include "HYPRE_IJ_mv.h"
#include "HYPRE_utilities.h"
#include "internal/comp.h"
#include "internal/compatibility.h"
#include "internal/containers.h"

#define LSSEQ_MAGIC UINT64_C(0x3151534c56445248) /* "HDRVLSQ1" */
#define LSSEQ_VERSION UINT32_C(1)
#define LSSEQ_INFO_MAGIC UINT64_C(0x31464E4956524448) /* "HDRVINF1" */
#define LSSEQ_INFO_VERSION UINT32_C(1)

enum
{
   LSSEQ_FLAG_HAS_DOFMAP      = 1u << 0,
   LSSEQ_FLAG_HAS_TIMESTEPS   = 1u << 1,
   LSSEQ_FLAG_HAS_INFO        = 1u << 2,
   LSSEQ_INFO_FLAG_PAYLOAD_KV = 1u << 0,
   LSSEQ_PART_BLOB_ENTRIES    = 6,
   LSSEQ_MAX_TIMESTEPS        = 1024u * 1024u
};

typedef struct LSSeqHeader_struct
{
   uint64_t magic;
   uint32_t version, flags, codec, num_systems, num_parts, num_patterns, num_timesteps;
   uint64_t offset_part_meta, offset_pattern_meta, offset_sys_part_meta;
   uint64_t offset_timestep_meta, offset_blob_data, offset_part_blob_table;
} LSSeqHeader;

typedef struct LSSeqInfoHeader_struct
{
   uint64_t magic;
   uint32_t version, flags, endian_tag, reserved;
   uint64_t payload_size, payload_hash_fnv1a64, blob_hash_fnv1a64, blob_bytes;
} LSSeqInfoHeader;

typedef struct LSSeqPartMeta_struct
{
   uint64_t row_lower, row_upper, nrows, row_index_size, value_size;
} LSSeqPartMeta;

typedef struct LSSeqPatternMeta_struct
{
   uint32_t part_id, reserved;
   uint64_t nnz, rows_blob_offset, rows_blob_size, cols_blob_offset, cols_blob_size;
} LSSeqPatternMeta;

typedef struct LSSeqSystemPartMeta_struct
{
   uint32_t pattern_id, flags;
   uint64_t nnz, values_blob_offset, values_blob_size;
   uint64_t rhs_blob_offset, rhs_blob_size;
   uint64_t dof_blob_offset, dof_blob_size, dof_num_entries;
} LSSeqSystemPartMeta;

typedef struct LSSeqTimestepEntry_struct
{
   int32_t timestep, ls_start;
} LSSeqTimestepEntry;

int  hypredrv_LSSeqReadSummary(const char *, int *, int *, int *, int *);
int  hypredrv_LSSeqReadInfo(const char *, char **, size_t *);
int  hypredrv_LSSeqReadMatrix(MPI_Comm, const char *, int, HYPRE_MemoryLocation,
                              HYPRE_IJMatrix *);
int  hypredrv_LSSeqReadRHS(MPI_Comm, const char *, int, HYPRE_MemoryLocation,
                           HYPRE_IJVector *);
int  hypredrv_LSSeqReadDofmap(MPI_Comm, const char *, int, IntArray **);
int  hypredrv_LSSeqReadTimestepsWithIds(const char *, IntArray **, IntArray **);
void hypredrv_LSSeqReleaseCaches(void);

#endif /* LSSEQ_HEADER */
