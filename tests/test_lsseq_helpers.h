/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef TEST_LSSEQ_HELPERS_HEADER
#define TEST_LSSEQ_HELPERS_HEADER

#include <stdint.h>
#include <stdio.h>
#include "HYPRE.h"
#include "internal/lsseq.h"
#include "test_helpers.h"

static inline uint64_t
test_fnv1a64(const void *data, size_t nbytes)
{
   const unsigned char *bytes = (const unsigned char *)data;
   uint64_t             hash  = UINT64_C(1469598103934665603);
   for (size_t i = 0; i < nbytes; i++)
   {
      hash ^= (uint64_t)bytes[i];
      hash *= UINT64_C(1099511628211);
   }
   return hash;
}

/* Two 2x2 systems on one part: distinct sparsity patterns, a right-hand side and a
 * dofmap each, and one timestep per system. */
static inline void
write_lsseq_two_systems_fixture(const char *filename)
{
   const char          payload[]       = "foo=bar\nhello=world\n";
   LSSeqHeader         header          = {0};
   LSSeqInfoHeader     info            = {0};
   LSSeqPartMeta       part_meta[1]    = {0};
   LSSeqPatternMeta    pattern_meta[2] = {0};
   LSSeqSystemPartMeta sys_meta[2]     = {0};
   LSSeqTimestepEntry  timesteps[2]    = {0};
   HYPRE_BigInt        rows0[2] = {0, 1}, cols0[2] = {0, 1};
   HYPRE_BigInt        rows1[3] = {0, 0, 1}, cols1[3] = {0, 1, 1};
   double              vals0[2] = {10.0, 20.0}, vals1[3] = {5.0, 1.0, 3.0};
   double              rhs0[2] = {1.0, 2.0}, rhs1[2] = {3.0, 4.0};
   int32_t             dof0[2] = {0, 1}, dof1[2] = {1, 1};
   uint64_t            part_blob_table[LSSEQ_PART_BLOB_ENTRIES];
   FILE               *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);

   header.magic   = LSSEQ_MAGIC;
   header.version = LSSEQ_VERSION;
   header.flags = LSSEQ_FLAG_HAS_INFO | LSSEQ_FLAG_HAS_DOFMAP | LSSEQ_FLAG_HAS_TIMESTEPS;
   header.codec = (uint32_t)COMP_NONE;
   header.num_systems   = 2;
   header.num_parts     = 1;
   header.num_patterns  = 2;
   header.num_timesteps = 2;
   header.offset_part_meta =
      sizeof(LSSeqHeader) + sizeof(LSSeqInfoHeader) + (uint64_t)(sizeof(payload) - 1u);
   header.offset_pattern_meta    = header.offset_part_meta + sizeof(part_meta);
   header.offset_sys_part_meta   = header.offset_pattern_meta + sizeof(pattern_meta);
   header.offset_part_blob_table = header.offset_sys_part_meta + sizeof(sys_meta);
   header.offset_timestep_meta = header.offset_part_blob_table + sizeof(part_blob_table);
   header.offset_blob_data     = header.offset_timestep_meta + sizeof(timesteps);

   info.magic                = LSSEQ_INFO_MAGIC;
   info.version              = LSSEQ_INFO_VERSION;
   info.flags                = LSSEQ_INFO_FLAG_PAYLOAD_KV;
   info.endian_tag           = UINT32_C(0x01020304);
   info.payload_size         = (uint64_t)(sizeof(payload) - 1u);
   info.payload_hash_fnv1a64 = test_fnv1a64(payload, sizeof(payload) - 1u);

   part_meta[0].row_upper      = 1;
   part_meta[0].nrows          = 2;
   part_meta[0].row_index_size = sizeof(HYPRE_BigInt);
   part_meta[0].value_size     = sizeof(double);

   uint64_t blob_offset             = header.offset_blob_data;
   pattern_meta[0].nnz              = 2;
   pattern_meta[0].rows_blob_offset = blob_offset;
   pattern_meta[0].rows_blob_size   = sizeof(rows0);
   blob_offset += sizeof(rows0);
   pattern_meta[0].cols_blob_offset = blob_offset;
   pattern_meta[0].cols_blob_size   = sizeof(cols0);
   blob_offset += sizeof(cols0);

   pattern_meta[1].nnz              = 3;
   pattern_meta[1].rows_blob_offset = blob_offset;
   pattern_meta[1].rows_blob_size   = sizeof(rows1);
   blob_offset += sizeof(rows1);
   pattern_meta[1].cols_blob_offset = blob_offset;
   pattern_meta[1].cols_blob_size   = sizeof(cols1);
   blob_offset += sizeof(cols1);

   uint64_t pattern_size = blob_offset - header.offset_blob_data;
   part_blob_table[0]    = pattern_size;
   part_blob_table[1]    = sizeof(vals0) + sizeof(vals1);
   part_blob_table[2]    = pattern_size + part_blob_table[1];
   part_blob_table[3]    = sizeof(rhs0) + sizeof(rhs1);
   part_blob_table[4]    = part_blob_table[2] + part_blob_table[3];
   part_blob_table[5]    = sizeof(dof0) + sizeof(dof1);

   sys_meta[0].pattern_id       = 0;
   sys_meta[0].nnz              = 2;
   sys_meta[0].values_blob_size = sizeof(vals0);
   sys_meta[0].rhs_blob_size    = sizeof(rhs0);
   sys_meta[0].dof_blob_size    = sizeof(dof0);
   sys_meta[0].dof_num_entries  = 2;

   sys_meta[1].pattern_id         = 1;
   sys_meta[1].nnz                = 3;
   sys_meta[1].values_blob_offset = sizeof(vals0);
   sys_meta[1].values_blob_size   = sizeof(vals1);
   sys_meta[1].rhs_blob_offset    = sizeof(rhs0);
   sys_meta[1].rhs_blob_size      = sizeof(rhs1);
   sys_meta[1].dof_blob_offset    = sizeof(dof0);
   sys_meta[1].dof_blob_size      = sizeof(dof1);
   sys_meta[1].dof_num_entries    = 2;

   timesteps[1].timestep = 1;
   timesteps[1].ls_start = 1;
   info.blob_bytes =
      pattern_size + part_blob_table[1] + part_blob_table[3] + part_blob_table[5];

   ASSERT_EQ_SIZE(fwrite(&header, sizeof(header), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&info, sizeof(info), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(payload, sizeof(payload) - 1u, 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(part_meta, sizeof(part_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(pattern_meta, sizeof(pattern_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(sys_meta, sizeof(sys_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(part_blob_table, sizeof(part_blob_table), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(timesteps, sizeof(timesteps), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(rows0, sizeof(rows0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(cols0, sizeof(cols0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(rows1, sizeof(rows1), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(cols1, sizeof(cols1), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(vals0, sizeof(vals0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(vals1, sizeof(vals1), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(rhs0, sizeof(rhs0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(rhs1, sizeof(rhs1), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(dof0, sizeof(dof0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(dof1, sizeof(dof1), 1, fp), 1);
   fclose(fp);
}

#endif /* TEST_LSSEQ_HELPERS_HEADER */
