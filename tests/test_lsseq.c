/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#if defined(_MSC_VER)
#include <sys/utime.h>
#define utimbuf _utimbuf
#define utime _utime
#else
#include <utime.h>
#endif

#include "internal/comp.h"
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/linsys.h"
#include "internal/lsseq.h"
#include "test_helpers.h"

static uint64_t
fnv1a64(const void *data, size_t nbytes)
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

static LSSeqHeader
make_base_header(void)
{
   LSSeqHeader h;
   memset(&h, 0, sizeof(h));
   h.magic                  = LSSEQ_MAGIC;
   h.version                = LSSEQ_VERSION;
   h.flags                  = LSSEQ_FLAG_HAS_INFO;
   h.codec                  = (uint32_t)COMP_NONE;
   h.num_systems            = 1;
   h.num_parts              = 1;
   h.num_patterns           = 1;
   h.offset_part_meta       = sizeof(LSSeqHeader) + sizeof(LSSeqInfoHeader);
   h.offset_part_blob_table = 500;
   return h;
}

static LSSeqInfoHeader
make_base_info(const char *payload)
{
   LSSeqInfoHeader info;
   memset(&info, 0, sizeof(info));
   info.magic      = LSSEQ_INFO_MAGIC;
   info.version    = LSSEQ_INFO_VERSION;
   info.flags      = LSSEQ_INFO_FLAG_PAYLOAD_KV;
   info.endian_tag = UINT32_C(0x01020304);
   if (payload)
   {
      size_t len                = strlen(payload);
      info.payload_size         = (uint64_t)len;
      info.payload_hash_fnv1a64 = fnv1a64(payload, len);
   }
   return info;
}

static void
write_raw_lsseq(const char *filename, const LSSeqHeader *h, const LSSeqInfoHeader *info,
                const char *payload, const void *extra, size_t extra_sz)
{
   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   if (h) ASSERT_EQ_SIZE(fwrite(h, sizeof(*h), 1, fp), 1);
   if (info) ASSERT_EQ_SIZE(fwrite(info, sizeof(*info), 1, fp), 1);
   if (payload && payload[0])
   {
      size_t len = strlen(payload);
      ASSERT_EQ_SIZE(fwrite(payload, 1, len, fp), len);
   }
   if (extra && extra_sz > 0)
   {
      ASSERT_EQ_SIZE(fwrite(extra, 1, extra_sz, fp), extra_sz);
   }
   ASSERT_EQ(fclose(fp), 0);
   add_temp_file(filename);
}

static void
write_test_container(const char *filename, bool with_info)
{
   const char          payload[] = "foo=bar\nhello=world\n";
   LSSeqHeader         header    = {0};
   LSSeqInfoHeader     info      = make_base_info(payload);
   LSSeqPartMeta       part_meta[1];
   LSSeqPatternMeta    pattern_meta[2];
   LSSeqSystemPartMeta sys_meta[2];
   LSSeqTimestepEntry  timesteps[2];
   HYPRE_BigInt        rows0[2] = {0, 1}, cols0[2] = {0, 1};
   HYPRE_BigInt        rows1[3] = {0, 0, 1}, cols1[3] = {0, 1, 1};
   double              vals0[2] = {10.0, 20.0}, vals1[3] = {5.0, 1.0, 3.0};
   double              rhs0[2] = {1.0, 2.0}, rhs1[2] = {3.0, 4.0};
   int32_t             dof0[2] = {0, 1}, dof1[2] = {1, 1};
   uint64_t            part_blob_table[LSSEQ_PART_BLOB_ENTRIES] = {0};

   memset(part_meta, 0, sizeof(part_meta));
   memset(pattern_meta, 0, sizeof(pattern_meta));
   memset(sys_meta, 0, sizeof(sys_meta));
   memset(timesteps, 0, sizeof(timesteps));

   header.magic   = LSSEQ_MAGIC;
   header.version = LSSEQ_VERSION;
   header.flags   = (with_info ? LSSEQ_FLAG_HAS_INFO : 0u) | LSSEQ_FLAG_HAS_DOFMAP |
                  LSSEQ_FLAG_HAS_TIMESTEPS;
   header.codec         = (uint32_t)COMP_NONE;
   header.num_systems   = 2;
   header.num_parts     = 1;
   header.num_patterns  = 2;
   header.num_timesteps = 2;

   header.offset_part_meta =
      sizeof(header) + (with_info ? sizeof(info) + sizeof(payload) - 1u : 0u);
   header.offset_pattern_meta  = header.offset_part_meta + sizeof(part_meta);
   header.offset_sys_part_meta = header.offset_pattern_meta + sizeof(pattern_meta);
   if (with_info)
   {
      header.offset_part_blob_table = header.offset_sys_part_meta + sizeof(sys_meta);
      header.offset_timestep_meta =
         header.offset_part_blob_table + sizeof(part_blob_table);
   }
   else
   {
      header.offset_timestep_meta = header.offset_sys_part_meta + sizeof(sys_meta);
   }
   header.offset_blob_data = header.offset_timestep_meta + sizeof(timesteps);

   part_meta[0].row_lower      = 0;
   part_meta[0].row_upper      = 1;
   part_meta[0].nrows          = 2;
   part_meta[0].row_index_size = sizeof(HYPRE_BigInt);
   part_meta[0].value_size     = sizeof(double);

   uint64_t blob_offset             = header.offset_blob_data;
   pattern_meta[0].part_id          = 0;
   pattern_meta[0].nnz              = 2;
   pattern_meta[0].rows_blob_offset = blob_offset;
   pattern_meta[0].rows_blob_size   = sizeof(rows0);
   blob_offset += sizeof(rows0);
   pattern_meta[0].cols_blob_offset = blob_offset;
   pattern_meta[0].cols_blob_size   = sizeof(cols0);
   blob_offset += sizeof(cols0);

   pattern_meta[1].part_id          = 0;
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

   timesteps[0].timestep = 0;
   timesteps[0].ls_start = 0;
   timesteps[1].timestep = 1;
   timesteps[1].ls_start = 1;
   info.blob_bytes =
      pattern_size + part_blob_table[1] + part_blob_table[3] + part_blob_table[5];

   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   ASSERT_EQ_SIZE(fwrite(&header, sizeof(header), 1, fp), 1);
   if (with_info)
   {
      ASSERT_EQ_SIZE(fwrite(&info, sizeof(info), 1, fp), 1);
      ASSERT_EQ_SIZE(fwrite(payload, sizeof(payload) - 1u, 1, fp), 1);
   }
   ASSERT_EQ_SIZE(fwrite(part_meta, sizeof(part_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(pattern_meta, sizeof(pattern_meta), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(sys_meta, sizeof(sys_meta), 1, fp), 1);
   if (with_info)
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
   add_temp_file(filename);
}

typedef enum
{
   EMPTY_ROW_BLOB_MISMATCH,
   PATTERN_ID_OOB,
   PATTERN_PART_MISMATCH,
   VALUES_SLICE_ZERO_CSIZE_NONZERO_DECOMP,
   VALUES_SLICE_OUT_OF_BOUNDS,
   ROWS_BLOB_DECODED_SIZE_MISMATCH,
   INFO_NO_DOFMAP_TIMESTEPS,
   TIMESTEPS_FLAG_ZERO_COUNT,
   HAS_DOFMAP_ZERO_DOF_ENTRIES,
   ZERO_PATTERN_NNZ,
   ZERO_NROWS_RHS,
} SinglePartFixture;

static void
write_single_part_fixture(const char *filename, SinglePartFixture fixture)
{
   const char          payload[] = "k=v\n";
   const HYPRE_BigInt  indices[] = {0, 1};
   const double        values[] = {10.0, 20.0}, rhs[] = {1.0, 2.0};
   const int32_t       labels[]                       = {0, 1};
   LSSeqHeader         header                         = {0};
   LSSeqInfoHeader     info                           = make_base_info(payload);
   LSSeqPartMeta       part                           = {0};
   LSSeqPatternMeta    pattern                        = {0};
   LSSeqSystemPartMeta system                         = {0};
   LSSeqTimestepEntry  timestep                       = {0};
   uint64_t            blobs[LSSEQ_PART_BLOB_ENTRIES] = {0};
   size_t              rows_bytes = sizeof(indices), cols_bytes = sizeof(indices);
   size_t              values_bytes = sizeof(values), rhs_bytes = sizeof(rhs),
          dof_bytes = sizeof(labels);

   header.flags = LSSEQ_FLAG_HAS_INFO | LSSEQ_FLAG_HAS_TIMESTEPS | LSSEQ_FLAG_HAS_DOFMAP;
   header.num_timesteps = 1;
   part.row_upper       = 1;
   part.nrows           = 2;
   pattern.nnz          = 2;
   switch (fixture)
   {
      case EMPTY_ROW_BLOB_MISMATCH:
         rows_bytes = 0;
         break;
      case ROWS_BLOB_DECODED_SIZE_MISMATCH:
         rows_bytes = sizeof(indices[0]);
         break;
      case PATTERN_ID_OOB:
         system.pattern_id = 5;
         break;
      case PATTERN_PART_MISMATCH:
         pattern.part_id = 1;
         break;
      case VALUES_SLICE_ZERO_CSIZE_NONZERO_DECOMP:
         values_bytes = 0;
         break;
      case VALUES_SLICE_OUT_OF_BOUNDS:
         values_bytes = sizeof(values[0]);
         break;
      case HAS_DOFMAP_ZERO_DOF_ENTRIES:
         dof_bytes = 0;
         break;
      case TIMESTEPS_FLAG_ZERO_COUNT:
         header.num_timesteps = 0;
         dof_bytes            = 0;
         break;
      case INFO_NO_DOFMAP_TIMESTEPS:
         dof_bytes = 0;
         break;
      case ZERO_PATTERN_NNZ:
         pattern.nnz = 0;
         rows_bytes = cols_bytes = values_bytes = rhs_bytes = dof_bytes = 0;
         break;
      case ZERO_NROWS_RHS:
         part.nrows = part.row_upper = 0;
         rhs_bytes = dof_bytes = 0;
         break;
   }
   if (!dof_bytes && fixture != HAS_DOFMAP_ZERO_DOF_ENTRIES)
      header.flags &= ~(uint32_t)LSSEQ_FLAG_HAS_DOFMAP;

   header.magic       = LSSEQ_MAGIC;
   header.version     = LSSEQ_VERSION;
   header.codec       = COMP_NONE;
   header.num_systems = header.num_parts = header.num_patterns = 1;
   header.offset_part_meta       = sizeof(header) + sizeof(info) + sizeof(payload) - 1;
   header.offset_pattern_meta    = header.offset_part_meta + sizeof(part);
   header.offset_sys_part_meta   = header.offset_pattern_meta + sizeof(pattern);
   header.offset_part_blob_table = header.offset_sys_part_meta + sizeof(system);
   header.offset_timestep_meta   = header.offset_part_blob_table + sizeof(blobs);
   header.offset_blob_data =
      header.offset_timestep_meta + header.num_timesteps * sizeof(timestep);

   part.row_index_size      = sizeof(indices[0]);
   part.value_size          = sizeof(values[0]);
   pattern.rows_blob_offset = header.offset_blob_data;
   pattern.rows_blob_size   = rows_bytes;
   pattern.cols_blob_offset = pattern.rows_blob_offset + rows_bytes;
   pattern.cols_blob_size   = cols_bytes;

   blobs[0] = rows_bytes + cols_bytes;
   blobs[1] = values_bytes;
   blobs[2] = blobs[0] + values_bytes;
   blobs[3] = rhs_bytes;
   blobs[4] = blobs[2] + rhs_bytes;
   blobs[5] = dof_bytes;

   system.nnz              = pattern.nnz;
   system.values_blob_size = pattern.nnz * sizeof(values[0]);
   system.rhs_blob_size    = rhs_bytes;
   system.dof_blob_size    = dof_bytes;
   system.dof_num_entries  = dof_bytes / sizeof(labels[0]);
   info.blob_bytes         = blobs[4] + dof_bytes;

   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   ASSERT_EQ_SIZE(fwrite(&header, sizeof(header), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&info, sizeof(info), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(payload, 1, sizeof(payload) - 1, fp), sizeof(payload) - 1);
   ASSERT_EQ_SIZE(fwrite(&part, sizeof(part), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&pattern, sizeof(pattern), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&system, sizeof(system), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(blobs, sizeof(blobs), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&timestep, sizeof(timestep), header.num_timesteps, fp),
                  header.num_timesteps);
   ASSERT_EQ_SIZE(fwrite(indices, 1, rows_bytes, fp), rows_bytes);
   ASSERT_EQ_SIZE(fwrite(indices, 1, cols_bytes, fp), cols_bytes);
   ASSERT_EQ_SIZE(fwrite(values, 1, values_bytes, fp), values_bytes);
   ASSERT_EQ_SIZE(fwrite(rhs, 1, rhs_bytes, fp), rhs_bytes);
   ASSERT_EQ_SIZE(fwrite(labels, 1, dof_bytes, fp), dof_bytes);
   ASSERT_EQ(fclose(fp), 0);
}

static void
write_two_part_unsorted_container(const char *filename)
{
   const char          payload[] = "foo=bar\nhello=world\n";
   LSSeqHeader         header    = {0};
   LSSeqInfoHeader     info      = make_base_info(payload);
   LSSeqPartMeta       part_meta[2];
   LSSeqPatternMeta    pattern_meta[2];
   LSSeqSystemPartMeta sys_meta[2];
   LSSeqTimestepEntry  timesteps[1];
   uint64_t            part_blob_table[LSSEQ_PART_BLOB_ENTRIES * 2];
   HYPRE_BigInt        rows0[2] = {0, 1}, cols0[2] = {0, 1};
   HYPRE_BigInt        rows1[3] = {0, 0, 1}, cols1[3] = {0, 1, 1};
   double              vals0[2] = {10.0, 20.0}, vals1[3] = {5.0, 1.0, 3.0};
   double              rhs0[2] = {1.0, 2.0}, rhs1[2] = {3.0, 4.0};
   int32_t             dof0[2] = {0, 1}, dof1[2] = {1, 1};

   memset(part_meta, 0, sizeof(part_meta));
   memset(pattern_meta, 0, sizeof(pattern_meta));
   memset(sys_meta, 0, sizeof(sys_meta));
   memset(timesteps, 0, sizeof(timesteps));
   memset(part_blob_table, 0, sizeof(part_blob_table));

   header.magic   = LSSEQ_MAGIC;
   header.version = LSSEQ_VERSION;
   header.flags = LSSEQ_FLAG_HAS_INFO | LSSEQ_FLAG_HAS_DOFMAP | LSSEQ_FLAG_HAS_TIMESTEPS;
   header.codec = (uint32_t)COMP_NONE;
   header.num_systems            = 1;
   header.num_parts              = 2;
   header.num_patterns           = 2;
   header.num_timesteps          = 1;
   header.offset_part_meta       = sizeof(header) + sizeof(info) + sizeof(payload) - 1u;
   header.offset_pattern_meta    = header.offset_part_meta + sizeof(part_meta);
   header.offset_sys_part_meta   = header.offset_pattern_meta + sizeof(pattern_meta);
   header.offset_part_blob_table = header.offset_sys_part_meta + sizeof(sys_meta);
   header.offset_timestep_meta = header.offset_part_blob_table + sizeof(part_blob_table);
   header.offset_blob_data     = header.offset_timestep_meta + sizeof(timesteps);

   /* Part 0 has higher global rows than part 1 so reader must sort them. */
   part_meta[0] = (LSSeqPartMeta){100, 101, 2, sizeof(HYPRE_BigInt), sizeof(double)};
   part_meta[1] = (LSSeqPartMeta){0, 1, 2, sizeof(HYPRE_BigInt), sizeof(double)};

   uint64_t off                     = header.offset_blob_data;
   pattern_meta[0].part_id          = 0;
   pattern_meta[0].nnz              = 2;
   pattern_meta[0].rows_blob_offset = off;
   pattern_meta[0].rows_blob_size   = sizeof(rows0);
   off += sizeof(rows0);
   pattern_meta[0].cols_blob_offset = off;
   pattern_meta[0].cols_blob_size   = sizeof(cols0);
   off += sizeof(cols0);
   pattern_meta[1].part_id          = 1;
   pattern_meta[1].nnz              = 3;
   pattern_meta[1].rows_blob_offset = off;
   pattern_meta[1].rows_blob_size   = sizeof(rows1);
   off += sizeof(rows1);
   pattern_meta[1].cols_blob_offset = off;
   pattern_meta[1].cols_blob_size   = sizeof(cols1);
   off += sizeof(cols1);

   uint64_t pat_end     = off - header.offset_blob_data;
   uint64_t p0_chunk    = sizeof(vals0) + sizeof(rhs0) + sizeof(dof0);
   uint64_t part1_start = pat_end + p0_chunk;

   part_blob_table[0]  = pat_end;
   part_blob_table[1]  = sizeof(vals0);
   part_blob_table[2]  = pat_end + sizeof(vals0);
   part_blob_table[3]  = sizeof(rhs0);
   part_blob_table[4]  = pat_end + sizeof(vals0) + sizeof(rhs0);
   part_blob_table[5]  = sizeof(dof0);
   part_blob_table[6]  = part1_start;
   part_blob_table[7]  = sizeof(vals1);
   part_blob_table[8]  = part1_start + sizeof(vals1);
   part_blob_table[9]  = sizeof(rhs1);
   part_blob_table[10] = part1_start + sizeof(vals1) + sizeof(rhs1);
   part_blob_table[11] = sizeof(dof1);

   sys_meta[0].pattern_id       = 0;
   sys_meta[0].nnz              = 2;
   sys_meta[0].values_blob_size = sizeof(vals0);
   sys_meta[0].rhs_blob_size    = sizeof(rhs0);
   sys_meta[0].dof_blob_size    = sizeof(dof0);
   sys_meta[0].dof_num_entries  = 2;
   sys_meta[1].pattern_id       = 1;
   sys_meta[1].nnz              = 3;
   sys_meta[1].values_blob_size = sizeof(vals1);
   sys_meta[1].rhs_blob_size    = sizeof(rhs1);
   sys_meta[1].dof_blob_size    = sizeof(dof1);
   sys_meta[1].dof_num_entries  = 2;

   info.blob_bytes = pat_end + p0_chunk + sizeof(vals1) + sizeof(rhs1) + sizeof(dof1);

   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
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
   ASSERT_EQ_SIZE(fwrite(rhs0, sizeof(rhs0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(dof0, sizeof(dof0), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(vals1, sizeof(vals1), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(rhs1, sizeof(rhs1), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(dof1, sizeof(dof1), 1, fp), 1);
   fclose(fp);
   add_temp_file(filename);
}

#if defined(HYPREDRV_USING_ZLIB) || defined(HYPREDRV_USING_LZ4)
static void
write_lsseq_compressed_parts(const char *filename, comp_alg_t codec,
                             uint64_t rows_declared, double rhs_base)
{
   const char          payload[] = "k=v\n";
   LSSeqHeader         header    = {0};
   LSSeqInfoHeader     info      = make_base_info(payload);
   LSSeqPartMeta       part      = {0, 1, 2, sizeof(HYPRE_BigInt), sizeof(double)};
   LSSeqPatternMeta    pattern   = {0};
   LSSeqSystemPartMeta system    = {0};
   LSSeqTimestepEntry  timestep  = {0};
   uint64_t            blobs[LSSEQ_PART_BLOB_ENTRIES] = {0};
   HYPRE_BigInt        rows0[2] = {0, 1}, cols0[2] = {0, 1};
   double              vals0[2] = {10.0, 20.0}, rhs0[2] = {rhs_base, rhs_base + 1.0};
   int32_t             dof0[2] = {0, 1};
   void               *z[5]    = {NULL};
   size_t              zsz[5]  = {0};
   const void         *src[5]  = {rows0, cols0, vals0, rhs0, dof0};
   const size_t ssz[5] = {sizeof(rows0), sizeof(cols0), sizeof(vals0), sizeof(rhs0),
                          sizeof(dof0)};

   hypredrv_ErrorCodeResetAll();
   for (int i = 0; i < 5; i++)
   {
      hypredrv_compress(codec, ssz[i], src[i], &zsz[i], &z[i], -1);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(z[i]);
   }
   if (rows_declared) memcpy(z[0], &rows_declared, sizeof(rows_declared));

   header.magic   = LSSEQ_MAGIC;
   header.version = LSSEQ_VERSION;
   header.flags = LSSEQ_FLAG_HAS_INFO | LSSEQ_FLAG_HAS_DOFMAP | LSSEQ_FLAG_HAS_TIMESTEPS;
   header.codec = (uint32_t)codec;
   header.num_systems = header.num_parts = header.num_patterns = header.num_timesteps = 1;
   header.offset_part_meta       = sizeof(header) + sizeof(info) + sizeof(payload) - 1u;
   header.offset_pattern_meta    = header.offset_part_meta + sizeof(part);
   header.offset_sys_part_meta   = header.offset_pattern_meta + sizeof(pattern);
   header.offset_part_blob_table = header.offset_sys_part_meta + sizeof(system);
   header.offset_timestep_meta   = header.offset_part_blob_table + sizeof(blobs);
   header.offset_blob_data       = header.offset_timestep_meta + sizeof(timestep);

   uint64_t off             = header.offset_blob_data;
   pattern.nnz              = 2;
   pattern.rows_blob_offset = off;
   pattern.rows_blob_size   = (uint64_t)zsz[0];
   off += (uint64_t)zsz[0];
   pattern.cols_blob_offset = off;
   pattern.cols_blob_size   = (uint64_t)zsz[1];
   off += (uint64_t)zsz[1];
   uint64_t pat_end = off - header.offset_blob_data;

   blobs[0] = pat_end;
   blobs[1] = (uint64_t)zsz[2];
   blobs[2] = pat_end + blobs[1];
   blobs[3] = (uint64_t)zsz[3];
   blobs[4] = blobs[2] + blobs[3];
   blobs[5] = (uint64_t)zsz[4];

   system.nnz              = 2;
   system.values_blob_size = sizeof(vals0);
   system.rhs_blob_size    = sizeof(rhs0);
   system.dof_blob_size    = sizeof(dof0);
   system.dof_num_entries  = 2;
   info.blob_bytes         = blobs[4] + blobs[5];

   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   ASSERT_EQ_SIZE(fwrite(&header, sizeof(header), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&info, sizeof(info), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(payload, sizeof(payload) - 1u, 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&part, sizeof(part), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&pattern, sizeof(pattern), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&system, sizeof(system), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(blobs, sizeof(blobs), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&timestep, sizeof(timestep), 1, fp), 1);
   for (int i = 0; i < 5; i++)
   {
      ASSERT_EQ_SIZE(fwrite(z[i], zsz[i], 1, fp), 1);
      free(z[i]);
   }
   fclose(fp);
}

static void
assert_compressed_part_values(const char *filename, double rhs_base)
{
   HYPRE_IJMatrix mat        = NULL;
   HYPRE_IJVector rhs        = NULL;
   IntArray      *dofmap     = NULL;
   HYPRE_BigInt   indices[2] = {0, 1};
   HYPRE_Complex  values[2]  = {0};

   hypredrv_ErrorCodeResetAll();
   ASSERT_TRUE(
      hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, filename, 0, HYPRE_MEMORY_HOST, &mat));
   ASSERT_EQ((int)hypredrv_LinearSystemMatrixGetNumNonzeros(mat), 2);
   HYPRE_IJMatrixDestroy(mat);
   ASSERT_TRUE(
      hypredrv_LSSeqReadRHS(MPI_COMM_SELF, filename, 0, HYPRE_MEMORY_HOST, &rhs));
   ASSERT_EQ(HYPRE_IJVectorGetValues(rhs, 2, indices, values), 0);
   ASSERT_EQ_DOUBLE((double)values[0], rhs_base, 1.0e-12);
   ASSERT_EQ_DOUBLE((double)values[1], rhs_base + 1.0, 1.0e-12);
   HYPRE_IJVectorDestroy(rhs);
   ASSERT_TRUE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, filename, 0, &dofmap));
   ASSERT_EQ(dofmap->size, 2);
   ASSERT_EQ(dofmap->data[0], 0);
   ASSERT_EQ(dofmap->data[1], 1);
   hypredrv_IntArrayDestroy(&dofmap);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
}
#endif

static void
test_lsseq_valid_reads_summary_info_timesteps_and_two_part_sort(void)
{
   const char *fn = "test_lsseq_main.bin";
   write_test_container(fn, true);

   int num_systems = 0, num_patterns = 0, has_dofmap = 0, has_timesteps = 0;
   hypredrv_ErrorCodeResetAll();
   ASSERT_TRUE(hypredrv_LSSeqReadSummary(fn, &num_systems, &num_patterns, &has_dofmap,
                                         &has_timesteps));
   ASSERT_EQ(num_systems, 2);
   ASSERT_EQ(num_patterns, 2);
   ASSERT_TRUE(has_dofmap && has_timesteps);
   int ns_only = 0;
   ASSERT_TRUE(hypredrv_LSSeqReadSummary(fn, &ns_only, NULL, NULL, NULL));
   ASSERT_EQ(ns_only, 2);

   /* Info block */
   char  *payload = NULL;
   size_t nbytes  = 0;
   ASSERT_TRUE(hypredrv_LSSeqReadInfo(fn, &payload, &nbytes));
   ASSERT_NOT_NULL(payload);
   ASSERT_TRUE(nbytes > 0 && strstr(payload, "foo=bar") != NULL);
   free(payload);

   /* Timesteps: optional NULL ids, full ids+starts, and replacing existing arrays */
   IntArray *ids = NULL, *starts = NULL;
   ASSERT_TRUE(hypredrv_LSSeqReadTimestepsWithIds(fn, NULL, &starts));
   ASSERT_EQ((int)starts->size, 2);
   ASSERT_EQ(starts->data[1], 1);
   hypredrv_IntArrayDestroy(&starts);

   ids             = hypredrv_IntArrayCreate(3);
   starts          = hypredrv_IntArrayCreate(1);
   ids->data[0]    = -1;
   starts->data[0] = -1;
   ASSERT_TRUE(hypredrv_LSSeqReadTimestepsWithIds(fn, &ids, &starts));
   ASSERT_EQ((int)ids->size, 2);
   ASSERT_EQ((int)starts->size, 2);
   ASSERT_EQ(ids->data[0], 0);
   ASSERT_EQ(ids->data[1], 1);
   hypredrv_IntArrayDestroy(&ids);
   hypredrv_IntArrayDestroy(&starts);

   /* Matrix, RHS, and Dofmap for both systems */
   HYPRE_IJMatrix mat = NULL;
   HYPRE_IJVector rhs = NULL;
   IntArray      *dof = NULL;
   ASSERT_TRUE(hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &mat));
   ASSERT_EQ((int)hypredrv_LinearSystemMatrixGetNumNonzeros(mat), 2);
   HYPRE_IJMatrixDestroy(mat);
   ASSERT_TRUE(hypredrv_LSSeqReadRHS(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &rhs));
   HYPRE_IJVectorDestroy(rhs);
   ASSERT_TRUE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, fn, 0, &dof));
   ASSERT_EQ((int)dof->size, 2);
   ASSERT_EQ(dof->data[0], 0);
   ASSERT_EQ(dof->data[1], 1);
   hypredrv_IntArrayDestroy(&dof);

   mat = NULL;
   ASSERT_TRUE(hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 1, HYPRE_MEMORY_HOST, &mat));
   ASSERT_EQ((int)hypredrv_LinearSystemMatrixGetNumNonzeros(mat), 3);
   HYPRE_IJMatrixDestroy(mat);
   ASSERT_TRUE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, fn, 1, &dof));
   ASSERT_EQ(dof->data[0], 1);
   ASSERT_EQ(dof->data[1], 1);
   hypredrv_IntArrayDestroy(&dof);

   /* Two-part unsorted container is sorted by row range */
   const char   *twopart    = "test_lsseq_twopart.bin";
   HYPRE_BigInt  indices[4] = {0, 1, 2, 3};
   HYPRE_Complex values[4]  = {0};
   write_two_part_unsorted_container(twopart);
   mat = NULL;
   rhs = NULL;
   ASSERT_TRUE(
      hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, twopart, 0, HYPRE_MEMORY_HOST, &mat));
   ASSERT_EQ((int)hypredrv_LinearSystemMatrixGetNumNonzeros(mat), 5);
   ASSERT_TRUE(hypredrv_LSSeqReadRHS(MPI_COMM_SELF, twopart, 0, HYPRE_MEMORY_HOST, &rhs));
   ASSERT_EQ(HYPRE_IJVectorGetValues(rhs, 4, indices, values), 0);
   ASSERT_EQ_DOUBLE((double)values[0], 3.0, 1.0e-12);
   ASSERT_EQ_DOUBLE((double)values[1], 4.0, 1.0e-12);
   ASSERT_EQ_DOUBLE((double)values[2], 1.0, 1.0e-12);
   ASSERT_EQ_DOUBLE((double)values[3], 2.0, 1.0e-12);
   ASSERT_TRUE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, twopart, 0, &dof));
   ASSERT_EQ((int)dof->size, 4);
   ASSERT_EQ(dof->data[0], 1);
   ASSERT_EQ(dof->data[2], 0);
   hypredrv_IntArrayDestroy(&dof);
   HYPRE_IJVectorDestroy(rhs);
   HYPRE_IJMatrixDestroy(mat);

   /* No-dofmap, zero-dof-entries, zero-nnz matrix, zero-nrows RHS, timestep edge modes */
   const char *fn_nd = "test_lsseq_no_dof.bin";
   write_single_part_fixture(fn_nd, INFO_NO_DOFMAP_TIMESTEPS);
   add_temp_file(fn_nd);
   ASSERT_TRUE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, fn_nd, 0, &dof));
   ASSERT_EQ((int)dof->size, 0);
   hypredrv_IntArrayDestroy(&dof);
   ASSERT_TRUE(hypredrv_LSSeqReadTimestepsWithIds(fn_nd, NULL, &starts));
   ASSERT_EQ((int)starts->size, 1);
   hypredrv_IntArrayDestroy(&starts);

   const char *fn_z0 = "test_lsseq_dof0.bin";
   write_single_part_fixture(fn_z0, HAS_DOFMAP_ZERO_DOF_ENTRIES);
   add_temp_file(fn_z0);
   ASSERT_TRUE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, fn_z0, 0, &dof));
   ASSERT_EQ((int)dof->size, 0);
   hypredrv_IntArrayDestroy(&dof);

   const char *fn_zt = "test_lsseq_zt.bin";
   write_single_part_fixture(fn_zt, TIMESTEPS_FLAG_ZERO_COUNT);
   add_temp_file(fn_zt);
   hypredrv_ErrorCodeResetAll();
   ASSERT_FALSE(hypredrv_LSSeqReadTimestepsWithIds(fn_zt, &ids, &starts));
   ASSERT_FALSE(hypredrv_LSSeqReadTimestepsWithIds(fn_zt, NULL, &starts));

   /* Strip HAS_TIMESTEPS flag from valid container */
   FILE       *fp = fopen(fn, "r+b");
   LSSeqHeader hdr;
   ASSERT_NOT_NULL(fp);
   ASSERT_EQ_SIZE(fread(&hdr, sizeof(hdr), 1, fp), 1);
   hdr.flags &= ~(unsigned int)LSSEQ_FLAG_HAS_TIMESTEPS;
   ASSERT_EQ(fseek(fp, 0, SEEK_SET), 0);
   ASSERT_EQ_SIZE(fwrite(&hdr, sizeof(hdr), 1, fp), 1);
   fclose(fp);
   hypredrv_ErrorCodeResetAll();
   ASSERT_FALSE(hypredrv_LSSeqReadTimestepsWithIds(fn, NULL, &starts));

   /* Zero-nnz matrix succeeds; inconsistent zero-nrows RHS rejected */
   const char *fn_znnz = "test_lsseq_znnz.bin";
   write_single_part_fixture(fn_znnz, ZERO_PATTERN_NNZ);
   add_temp_file(fn_znnz);
   mat = NULL;
   hypredrv_ErrorCodeResetAll();
   ASSERT_TRUE(
      hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn_znnz, 0, HYPRE_MEMORY_HOST, &mat));
   ASSERT_EQ((int)hypredrv_LinearSystemMatrixGetNumNonzeros(mat), 0);
   HYPRE_IJMatrixDestroy(mat);

   const char *fn_znr = "test_lsseq_znr.bin";
   write_single_part_fixture(fn_znr, ZERO_NROWS_RHS);
   add_temp_file(fn_znr);
   rhs = NULL;
   hypredrv_ErrorCodeResetAll();
   ASSERT_FALSE(hypredrv_LSSeqReadRHS(MPI_COMM_SELF, fn_znr, 0, HYPRE_MEMORY_HOST, &rhs));
   ASSERT_NULL(rhs);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   hypredrv_ErrorStateReset();
}

static void
test_lsseq_public_api_guards_and_missing_paths(void)
{
   const char *fn = "test_lsseq_guards.bin";
   write_test_container(fn, true);

   int            ns      = 0;
   char          *payload = NULL;
   size_t         nbytes  = 0;
   HYPRE_IJMatrix mat     = NULL;
   HYPRE_IJVector rhs     = NULL;
   IntArray      *dof     = NULL;

   /* NULL argument guards */
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadSummary(NULL, &ns, NULL, NULL, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadInfo(NULL, &payload, &nbytes));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadInfo("unused.bin", NULL, &nbytes));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadInfo("unused.bin", &payload, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadRHS(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, fn, 0, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadTimestepsWithIds(fn, NULL, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);

   /* Out-of-range ls_id */
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 99, HYPRE_MEMORY_HOST, &mat));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadRHS(MPI_COMM_SELF, fn, 99, HYPRE_MEMORY_HOST, &rhs));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, fn, 99, &dof));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);

   /* Non-existent file across all entry points */
   char gone[PATH_MAX];
   test_scratch_path(gone, sizeof(gone), "hypredrive_lsseq_nonexistent.bin");
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadSummary(gone, NULL, NULL, NULL, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadInfo(gone, &payload, &nbytes));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(
      hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, gone, 0, HYPRE_MEMORY_HOST, &mat));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadRHS(MPI_COMM_SELF, gone, 0, HYPRE_MEMORY_HOST, &rhs));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, gone, 0, &dof));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);

   /* Truncated 8-byte header */
   char stub[8] = {0};
   write_raw_lsseq("test_lsseq_trunc8.bin", NULL, NULL, NULL, stub, sizeof(stub));
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(
      hypredrv_LSSeqReadSummary("test_lsseq_trunc8.bin", NULL, NULL, NULL, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   hypredrv_ErrorStateReset();
}

static void
test_lsseq_header_and_info_validation_errors(void)
{
   const char    *fn      = "test_lsseq_hdr_err.bin";
   char          *payload = NULL;
   size_t         nbytes  = 0;
   HYPRE_IJMatrix mat     = NULL;
   IntArray      *starts  = NULL;

   /* Container without HAS_INFO rejected on matrix and timesteps load */
   write_test_container("test_lsseq_noinfo.bin", false);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, "test_lsseq_noinfo.bin", 0,
                                         HYPRE_MEMORY_HOST, &mat));
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(
      hypredrv_LSSeqReadTimestepsWithIds("test_lsseq_noinfo.bin", NULL, &starts));

   /* Invalid header fields rejected by ReadSummary */
   for (int kind = 0; kind < 8; kind++)
   {
      LSSeqHeader h = make_base_header();
      switch (kind)
      {
         case 0:
            h.magic = UINT64_C(0xdeadbeefcafebabe);
            break;
         case 1:
            h.version = 999u;
            break;
         case 2:
            h.codec = 99999u;
            break;
         case 3:
            h.num_systems = 0;
            break;
         case 4:
            h.num_parts = 0;
            break;
         case 5:
            h.num_parts = 2000000u;
            break;
         case 6:
            h.num_patterns = 2000000u;
            break;
         case 7:
            h.flags |= LSSEQ_FLAG_HAS_TIMESTEPS;
            h.num_timesteps = 2000000u;
            break;
      }
      write_raw_lsseq(fn, &h, NULL, NULL, NULL, 0);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(hypredrv_LSSeqReadSummary(fn, NULL, NULL, NULL, NULL));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }
   {
      LSSeqHeader h            = make_base_header();
      h.offset_part_blob_table = 0;
      write_raw_lsseq(fn, &h, NULL, NULL, NULL, 0);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(hypredrv_LSSeqReadSummary(fn, NULL, NULL, NULL, NULL));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }

   /* ReadInfo error paths: header-only, missing HAS_INFO flag, bad
    * magic/ver/endian/hash/oversized */
   {
      LSSeqHeader h = make_base_header();
      write_raw_lsseq(fn, &h, NULL, NULL, NULL, 0);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(hypredrv_LSSeqReadInfo(fn, &payload, &nbytes));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

      h.flags = LSSEQ_FLAG_HAS_DOFMAP;
      write_raw_lsseq(fn, &h, NULL, NULL, NULL, 0);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(hypredrv_LSSeqReadInfo(fn, &payload, &nbytes));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(
         hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &mat));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }

   for (int kind = 0; kind < 5; kind++)
   {
      LSSeqHeader     h    = make_base_header();
      LSSeqInfoHeader info = make_base_info(kind == 3 ? "abc" : NULL);
      const char     *pl   = (kind == 3) ? "abc" : NULL;
      switch (kind)
      {
         case 0:
            info.magic = UINT64_C(0xAAAAAAAAAAAAAAAA);
            break;
         case 1:
            info.version = 999u;
            break;
         case 2:
            info.endian_tag = UINT32_C(0xFFFFFFFF);
            break;
         case 3:
            info.payload_hash_fnv1a64 = 1u;
            break;
         case 4:
            info.payload_size = (uint64_t)(16u * 1024u * 1024u) + 1u;
            break;
      }
      write_raw_lsseq(fn, &h, &info, pl, NULL, 0);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(hypredrv_LSSeqReadInfo(fn, &payload, &nbytes));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
      if (kind == 1)
      {
         hypredrv_ErrorStateReset();
         ASSERT_FALSE(
            hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &mat));
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
      }
   }

   /* Info/metadata overlap, early part_meta offset, and truncated metadata tables */
   {
      LSSeqHeader     h    = make_base_header();
      LSSeqInfoHeader info = make_base_info("overlap");
      h.offset_part_meta   = sizeof(h) + sizeof(info) + info.payload_size - 1u;
      write_raw_lsseq(fn, &h, &info, "overlap", NULL, 0);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(
         hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &mat));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

      h                  = make_base_header();
      info               = make_base_info(NULL);
      h.offset_part_meta = sizeof(h) + 4u;
      write_raw_lsseq(fn, &h, &info, NULL, NULL, 0);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(
         hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &mat));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }

   /* Truncated part metadata, pattern metadata, and blob table */
   for (int stage = 0; stage < 3; stage++)
   {
      const char          pl[]    = "k=v\n";
      LSSeqHeader         h       = make_base_header();
      LSSeqInfoHeader     info    = make_base_info(pl);
      LSSeqPartMeta       pm      = {0, 1, 2, sizeof(HYPRE_BigInt), sizeof(double)};
      LSSeqPatternMeta    pat     = {0};
      LSSeqSystemPartMeta sys     = {0};
      char                stub[4] = {0};

      h.offset_part_meta       = sizeof(h) + sizeof(info) + sizeof(pl) - 1u;
      h.offset_pattern_meta    = h.offset_part_meta + sizeof(pm);
      h.offset_sys_part_meta   = h.offset_pattern_meta + sizeof(pat);
      h.offset_part_blob_table = h.offset_sys_part_meta + sizeof(sys);
      h.offset_timestep_meta =
         h.offset_part_blob_table + LSSEQ_PART_BLOB_ENTRIES * sizeof(uint64_t);
      h.offset_blob_data = h.offset_timestep_meta;

      FILE *fp = fopen(fn, "wb");
      ASSERT_NOT_NULL(fp);
      fwrite(&h, sizeof(h), 1, fp);
      fwrite(&info, sizeof(info), 1, fp);
      fwrite(pl, 1, sizeof(pl) - 1u, fp);
      if (stage == 0) fwrite(stub, sizeof(stub), 1, fp);
      else
      {
         fwrite(&pm, sizeof(pm), 1, fp);
         if (stage == 1) fwrite(stub, sizeof(stub), 1, fp);
         else
         {
            fwrite(&pat, sizeof(pat), 1, fp);
            fwrite(&sys, sizeof(sys), 1, fp);
         }
      }
      fclose(fp);
      add_temp_file(fn);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(
         hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &mat));
      ASSERT_NULL(mat);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }
   hypredrv_ErrorStateReset();
}

static void
patch_sys0_u64(const char *filename, size_t field_offset, uint64_t new_val, bool delta)
{
   LSSeqHeader header;
   uint64_t    val = 0;
   FILE       *fp  = fopen(filename, "r+b");
   ASSERT_NOT_NULL(fp);
   ASSERT_EQ_SIZE(fread(&header, sizeof(header), 1, fp), 1);
   ASSERT_EQ(fseek(fp, (long)(header.offset_sys_part_meta + field_offset), SEEK_SET), 0);
   if (delta)
   {
      ASSERT_EQ_SIZE(fread(&val, sizeof(val), 1, fp), 1);
      val -= new_val;
      ASSERT_EQ(fseek(fp, (long)(header.offset_sys_part_meta + field_offset), SEEK_SET),
                0);
   }
   else
   {
      val = new_val;
   }
   ASSERT_EQ_SIZE(fwrite(&val, sizeof(val), 1, fp), 1);
   fclose(fp);
}

static void
test_lsseq_pattern_blob_slice_and_overflow_errors(void)
{
   const char       *fn       = "test_lsseq_pat_err.bin";
   HYPRE_IJMatrix    mat      = NULL;
   HYPRE_IJVector    rhs      = NULL;
   IntArray         *dof      = NULL;
   SinglePartFixture bad_fx[] = {
      EMPTY_ROW_BLOB_MISMATCH,    PATTERN_ID_OOB,
      PATTERN_PART_MISMATCH,      VALUES_SLICE_ZERO_CSIZE_NONZERO_DECOMP,
      VALUES_SLICE_OUT_OF_BOUNDS, ROWS_BLOB_DECODED_SIZE_MISMATCH,
   };
   for (size_t i = 0; i < sizeof(bad_fx) / sizeof(bad_fx[0]); i++)
   {
      write_single_part_fixture(fn, bad_fx[i]);
      add_temp_file(fn);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(
         hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &mat));
      ASSERT_NULL(mat);
   }

   /* Short values, RHS, and dofmap slices rejected */
   write_test_container(fn, true);
   patch_sys0_u64(fn, offsetof(LSSeqSystemPartMeta, values_blob_size), 8u, true);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &mat));
   ASSERT_NULL(mat);

   write_test_container(fn, true);
   patch_sys0_u64(fn, offsetof(LSSeqSystemPartMeta, rhs_blob_size), 8u, true);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadRHS(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &rhs));
   ASSERT_NULL(rhs);

   write_test_container(fn, true);
   patch_sys0_u64(fn, offsetof(LSSeqSystemPartMeta, dof_blob_size), 1u, false);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, fn, 0, &dof));
   ASSERT_NULL(dof);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   /* Inverted part row range rejected */
   write_single_part_fixture(fn, INFO_NO_DOFMAP_TIMESTEPS);
   add_temp_file(fn);
   {
      LSSeqHeader   hdr;
      LSSeqPartMeta part;
      FILE         *fp = fopen(fn, "r+b");
      ASSERT_NOT_NULL(fp);
      ASSERT_EQ_SIZE(fread(&hdr, sizeof(hdr), 1, fp), 1);
      ASSERT_EQ(fseek(fp, (long)hdr.offset_part_meta, SEEK_SET), 0);
      ASSERT_EQ_SIZE(fread(&part, sizeof(part), 1, fp), 1);
      part.row_lower = UINT64_MAX;
      ASSERT_EQ(fseek(fp, (long)hdr.offset_part_meta, SEEK_SET), 0);
      ASSERT_EQ_SIZE(fwrite(&part, sizeof(part), 1, fp), 1);
      fclose(fp);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(
         hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &mat));
      ASSERT_NULL(mat);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }

   /* Wrapped blob offsets rejected for matrix, RHS, and dofmap slots */
   for (int slot = 0; slot < 3; slot++)
   {
      for (int end_overflow = 0; end_overflow < 2; end_overflow++)
      {
         write_test_container(fn, true);
         FILE       *fp = fopen(fn, "r+b");
         LSSeqHeader hdr;
         ASSERT_NOT_NULL(fp);
         ASSERT_EQ_SIZE(fread(&hdr, sizeof(hdr), 1, fp), 1);
         uint64_t offset = UINT64_MAX - hdr.offset_blob_data + (end_overflow ? 0u : 1u);
         ASSERT_EQ(fseek(fp,
                         (long)(hdr.offset_part_blob_table + slot * 2 * sizeof(uint64_t)),
                         SEEK_SET),
                   0);
         ASSERT_EQ_SIZE(fwrite(&offset, sizeof(offset), 1, fp), 1);
         fclose(fp);

         hypredrv_ErrorStateReset();
         if (slot == 0)
            ASSERT_FALSE(
               hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &mat));
         else if (slot == 1)
            ASSERT_FALSE(
               hypredrv_LSSeqReadRHS(MPI_COMM_SELF, fn, 0, HYPRE_MEMORY_HOST, &rhs));
         else ASSERT_FALSE(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, fn, 0, &dof));
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
      }
   }
   hypredrv_ErrorStateReset();
}

static void
test_lsseq_compressed_roundtrip_cache_and_errors(void)
{
#if defined(HYPREDRV_USING_ZLIB)
   /* Cache reuse, capacity eviction, and stale-rewrite invalidation */
   char filenames[4][64];
   hypredrv_LSSeqReleaseCaches();
   for (int i = 0; i < 4; i++)
   {
      snprintf(filenames[i], sizeof(filenames[i]), "test_lsseq_cached_%d.bin", i);
      write_lsseq_compressed_parts(filenames[i], COMP_ZLIB, 0, 1.0 + i);
      add_temp_file(filenames[i]);
      assert_compressed_part_values(filenames[i], 1.0 + i);
      assert_compressed_part_values(filenames[i], 1.0 + i);
   }
   assert_compressed_part_values(filenames[0], 1.0);
   hypredrv_LSSeqReleaseCaches();
   assert_compressed_part_values(filenames[0], 1.0);

   /* Same inode, size, and timestamp with different compressed bytes */
   const char    *rewrite   = "test_lsseq_cached_rewrite.bin";
   struct utimbuf timestamp = {1234567890, 1234567890};
   struct stat    before, after;
   hypredrv_LSSeqReleaseCaches();
   write_lsseq_compressed_parts(rewrite, COMP_ZLIB, 0, 3.0);
   add_temp_file(rewrite);
   ASSERT_EQ(utime(rewrite, &timestamp), 0);
   ASSERT_EQ(stat(rewrite, &before), 0);
   assert_compressed_part_values(rewrite, 3.0);
   write_lsseq_compressed_parts(rewrite, COMP_ZLIB, 0, 5.0);
   ASSERT_EQ(utime(rewrite, &timestamp), 0);
   ASSERT_EQ(stat(rewrite, &after), 0);
   ASSERT_EQ_SIZE((size_t)before.st_size, (size_t)after.st_size);
   assert_compressed_part_values(rewrite, 5.0);
   assert_compressed_part_values(rewrite, 5.0);
   hypredrv_LSSeqReleaseCaches();

   /* Declared decoded size mismatch rejected before allocation */
   const char    *bad_sz = "test_lsseq_zlib_declared_size.bin";
   HYPRE_IJMatrix mat    = NULL;
   write_lsseq_compressed_parts(bad_sz, COMP_ZLIB, UINT64_C(1) << 31, 1.0);
   add_temp_file(bad_sz);
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(
      hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, bad_sz, 0, HYPRE_MEMORY_HOST, &mat));
   ASSERT_NULL(mat);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_FILE_UNEXPECTED_ENTRY);
   hypredrv_ErrorStateReset();
#endif

#if defined(HYPREDRV_USING_LZ4)
   const char *lz4_fn = "test_lsseq_lz4_slices.bin";
   write_lsseq_compressed_parts(lz4_fn, COMP_LZ4, 0, 5.0);
   add_temp_file(lz4_fn);
   assert_compressed_part_values(lz4_fn, 5.0);
   assert_compressed_part_values(lz4_fn, 5.0);
   hypredrv_LSSeqReleaseCaches();

   const uint64_t sizes[] = {(UINT64_C(1) << 34) + 1, (UINT64_C(1) << 32) + 1};
   for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++)
   {
      LSSeqHeader    header;
      uint64_t       table[LSSEQ_PART_BLOB_ENTRIES];
      HYPRE_IJVector rhs = NULL;
      write_lsseq_compressed_parts(lz4_fn, COMP_LZ4, 0, 5.0);
      FILE *fp = fopen(lz4_fn, "r+b");
      ASSERT_NOT_NULL(fp);
      ASSERT_EQ_SIZE(fread(&header, sizeof(header), 1, fp), 1);
      ASSERT_EQ(fseek(fp, (long)header.offset_part_blob_table, SEEK_SET), 0);
      ASSERT_EQ_SIZE(fread(table, sizeof(table), 1, fp), 1);
      ASSERT_EQ(fseek(fp, (long)(header.offset_blob_data + table[2]), SEEK_SET), 0);
      ASSERT_EQ_SIZE(fwrite(&sizes[i], sizeof(sizes[i]), 1, fp), 1);
      fclose(fp);
      hypredrv_ErrorStateReset();
      ASSERT_FALSE(
         hypredrv_LSSeqReadRHS(MPI_COMM_SELF, lz4_fn, 0, HYPRE_MEMORY_HOST, &rhs));
      ASSERT_NULL(rhs);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_LSSeqReleaseCaches();
   }
   hypredrv_ErrorStateReset();
#endif
}

static void
test_lsseq_stream_cleanup(void)
{
#if defined(__linux__)
   const char *files[] = {"test_lsseq_fd_valid.bin", "test_lsseq_fd_header.bin",
                          "test_lsseq_fd_info.bin", "test_lsseq_fd_metadata.bin"};
   write_test_container(files[0], true);
   {
      LSSeqHeader h = make_base_header();
      h.magic       = UINT64_C(0xdeadbeefcafebabe);
      write_raw_lsseq(files[1], &h, NULL, NULL, NULL, 0);
   }
   {
      LSSeqHeader     h    = make_base_header();
      LSSeqInfoHeader info = make_base_info(NULL);
      info.version         = 999u;
      write_raw_lsseq(files[2], &h, &info, NULL, NULL, 0);
   }
   {
      const char      pl[]     = "k=v\n";
      LSSeqHeader     h        = make_base_header();
      LSSeqInfoHeader info     = make_base_info(pl);
      LSSeqPartMeta   pm       = {0, 1, 2, sizeof(HYPRE_BigInt), sizeof(double)};
      h.offset_part_meta       = sizeof(h) + sizeof(info) + sizeof(pl) - 1u;
      h.offset_pattern_meta    = h.offset_part_meta + sizeof(pm);
      h.offset_sys_part_meta   = h.offset_pattern_meta + sizeof(LSSeqPatternMeta);
      h.offset_part_blob_table = h.offset_sys_part_meta + sizeof(LSSeqSystemPartMeta);
      h.offset_timestep_meta =
         h.offset_part_blob_table + LSSEQ_PART_BLOB_ENTRIES * sizeof(uint64_t);
      h.offset_blob_data = h.offset_timestep_meta;
      write_raw_lsseq(files[3], &h, &info, pl, &pm, sizeof(pm));
   }

   int open_files[2] = {0, 0};
   for (int pass = 0; pass < 2; pass++)
   {
      DIR *fds = opendir("/proc/self/fd");
      ASSERT_NOT_NULL(fds);
      while (readdir(fds)) open_files[pass]++;
      ASSERT_EQ(closedir(fds), 0);
      if (pass) break;
      for (int repeat = 0; repeat < 8; repeat++)
      {
         for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++)
         {
            HYPRE_IJMatrix matrix = NULL;
            HYPRE_IJVector rhs    = NULL;
            IntArray      *dofmap = NULL;
            hypredrv_ErrorCodeResetAll();
            ASSERT_EQ(hypredrv_LSSeqReadMatrix(MPI_COMM_SELF, files[i], 0,
                                               HYPRE_MEMORY_HOST, &matrix),
                      i == 0);
            hypredrv_ErrorCodeResetAll();
            ASSERT_EQ(
               hypredrv_LSSeqReadRHS(MPI_COMM_SELF, files[i], 0, HYPRE_MEMORY_HOST, &rhs),
               i == 0);
            hypredrv_ErrorCodeResetAll();
            ASSERT_EQ(hypredrv_LSSeqReadDofmap(MPI_COMM_SELF, files[i], 0, &dofmap),
                      i == 0);
            if (matrix) HYPRE_IJMatrixDestroy(matrix);
            if (rhs) HYPRE_IJVectorDestroy(rhs);
            hypredrv_IntArrayDestroy(&dofmap);
         }
         char     *payload = NULL;
         size_t    size    = 0;
         IntArray *ids = NULL, *starts = NULL;
         hypredrv_ErrorCodeResetAll();
         ASSERT_TRUE(hypredrv_LSSeqReadSummary(files[0], NULL, NULL, NULL, NULL));
         ASSERT_TRUE(hypredrv_LSSeqReadInfo(files[0], &payload, &size));
         free(payload);
         ASSERT_TRUE(hypredrv_LSSeqReadTimestepsWithIds(files[0], &ids, &starts));
         hypredrv_IntArrayDestroy(&ids);
         hypredrv_IntArrayDestroy(&starts);
         ASSERT_FALSE(hypredrv_LSSeqReadInfo(files[2], &payload, &size));
         hypredrv_ErrorCodeResetAll();
         ASSERT_FALSE(hypredrv_LSSeqReadSummary(files[1], NULL, NULL, NULL, NULL));
         hypredrv_ErrorCodeResetAll();
      }
   }
   ASSERT_EQ(open_files[0], open_files[1]);
#endif
}

static void
lsseq_mpi_testpath(char *buf, size_t buflen, const char *basename)
{
   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   if (!rank)
   {
      memset(buf, 0, buflen);
      test_scratch_path(buf, buflen, basename);
   }
   MPI_Bcast(buf, (int)buflen, MPI_CHAR, 0, MPI_COMM_WORLD);
}

static void
lsseq_mpi_write_parts_with_info(const char *filename, uint32_t nparts)
{
   const char           payload[] = "test=mpi\n";
   LSSeqHeader          header    = {0};
   LSSeqInfoHeader      info      = make_base_info(payload);
   LSSeqPartMeta       *parts     = calloc(nparts, sizeof(*parts));
   LSSeqPatternMeta    *patterns  = calloc(nparts, sizeof(*patterns));
   LSSeqSystemPartMeta *systems   = calloc(nparts, sizeof(*systems));
   uint64_t            *blobs = calloc(nparts * LSSEQ_PART_BLOB_ENTRIES, sizeof(*blobs));
   ASSERT_NOT_NULL(parts);
   ASSERT_NOT_NULL(patterns);
   ASSERT_NOT_NULL(systems);
   ASSERT_NOT_NULL(blobs);

   header.magic                = LSSEQ_MAGIC;
   header.version              = LSSEQ_VERSION;
   header.flags                = LSSEQ_FLAG_HAS_INFO | LSSEQ_FLAG_HAS_DOFMAP;
   header.codec                = COMP_NONE;
   header.num_systems          = 1;
   header.num_parts            = nparts;
   header.num_patterns         = nparts;
   header.offset_part_meta     = sizeof(header) + sizeof(info) + sizeof(payload) - 1;
   header.offset_pattern_meta  = header.offset_part_meta + nparts * sizeof(*parts);
   header.offset_sys_part_meta = header.offset_pattern_meta + nparts * sizeof(*patterns);
   header.offset_part_blob_table =
      header.offset_sys_part_meta + nparts * sizeof(*systems);
   header.offset_blob_data =
      header.offset_part_blob_table + nparts * LSSEQ_PART_BLOB_ENTRIES * sizeof(*blobs);
   uint64_t offset = header.offset_blob_data;
   for (uint32_t p = 0; p < nparts; p++)
   {
      uint64_t row = nparts - p - 1;
      parts[p]     = (LSSeqPartMeta){row, row, 1, sizeof(HYPRE_BigInt), sizeof(double)};
      patterns[p].part_id          = p;
      patterns[p].nnz              = 1;
      patterns[p].rows_blob_offset = offset;
      patterns[p].rows_blob_size   = sizeof(HYPRE_BigInt);
      offset += sizeof(HYPRE_BigInt);
      patterns[p].cols_blob_offset = offset;
      patterns[p].cols_blob_size   = sizeof(HYPRE_BigInt);
      offset += sizeof(HYPRE_BigInt);
      uint64_t *part_blobs = blobs + p * LSSEQ_PART_BLOB_ENTRIES;
      for (int slot = 0; slot < 3; slot++)
      {
         part_blobs[slot * 2]     = offset - header.offset_blob_data;
         part_blobs[slot * 2 + 1] = slot == 2 ? sizeof(int32_t) : sizeof(double);
         offset += part_blobs[slot * 2 + 1];
      }
      systems[p].pattern_id       = p;
      systems[p].nnz              = 1;
      systems[p].values_blob_size = sizeof(double);
      systems[p].rhs_blob_size    = sizeof(double);
      systems[p].dof_blob_size    = sizeof(int32_t);
      systems[p].dof_num_entries  = 1;
   }
   info.blob_bytes = offset - header.offset_blob_data;

   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   ASSERT_EQ_SIZE(fwrite(&header, sizeof(header), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(&info, sizeof(info), 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(payload, sizeof(payload) - 1, 1, fp), 1);
   ASSERT_EQ_SIZE(fwrite(parts, sizeof(*parts), nparts, fp), nparts);
   ASSERT_EQ_SIZE(fwrite(patterns, sizeof(*patterns), nparts, fp), nparts);
   ASSERT_EQ_SIZE(fwrite(systems, sizeof(*systems), nparts, fp), nparts);
   ASSERT_EQ_SIZE(fwrite(blobs, sizeof(*blobs), nparts * LSSEQ_PART_BLOB_ENTRIES, fp),
                  nparts * LSSEQ_PART_BLOB_ENTRIES);
   for (uint32_t p = 0; p < nparts; p++)
   {
      HYPRE_BigInt row   = (HYPRE_BigInt)(nparts - p - 1);
      double       value = 10.0 + row, rhs = 20.0 + row;
      int32_t      dof = (int32_t)row;
      fwrite(&row, sizeof(row), 1, fp);
      fwrite(&row, sizeof(row), 1, fp);
      fwrite(&value, sizeof(value), 1, fp);
      fwrite(&rhs, sizeof(rhs), 1, fp);
      fwrite(&dof, sizeof(dof), 1, fp);
   }
   ASSERT_EQ(fclose(fp), 0);
   free(blobs);
   free(systems);
   free(patterns);
   free(parts);
}

static void
test_lsseq_mpi_one_part_with_two_ranks_fails(void)
{
   int            myid = 0, nprocs = 0;
   char           path[4096];
   HYPRE_IJMatrix mat = NULL;

   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   if (nprocs < 2) return;
   lsseq_mpi_testpath(path, sizeof(path), "test_lsseq_mpi_1part.bin");
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   if (myid == 0) write_single_part_fixture(path, ZERO_PATTERN_NNZ);
   MPI_Barrier(MPI_COMM_WORLD);

   hypredrv_ErrorCodeResetAll();
   ASSERT_FALSE(
      hypredrv_LSSeqReadMatrix(MPI_COMM_WORLD, path, 0, HYPRE_MEMORY_HOST, &mat));
   ASSERT_NULL(mat);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   if (myid == 0) (void)remove(path);
   MPI_Barrier(MPI_COMM_WORLD);
}

static void
test_lsseq_mpi_part_distribution(void)
{
   int rank = 0, nprocs = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   if (nprocs < 2) return;
   char path[4096];
   lsseq_mpi_testpath(path, sizeof(path), "test_lsseq_mpi_parts.bin");
   for (int extra = 0; extra < 2; extra++)
   {
      if (!rank) lsseq_mpi_write_parts_with_info(path, (uint32_t)(nprocs + extra));
      MPI_Barrier(MPI_COMM_WORLD);
      HYPRE_IJMatrix matrix = NULL;
      HYPRE_IJVector rhs    = NULL;
      IntArray      *dofmap = NULL;
      hypredrv_ErrorCodeResetAll();
      ASSERT_TRUE(
         hypredrv_LSSeqReadMatrix(MPI_COMM_WORLD, path, 0, HYPRE_MEMORY_HOST, &matrix));
      ASSERT_TRUE(
         hypredrv_LSSeqReadRHS(MPI_COMM_WORLD, path, 0, HYPRE_MEMORY_HOST, &rhs));
      ASSERT_TRUE(hypredrv_LSSeqReadDofmap(MPI_COMM_WORLD, path, 0, &dofmap));
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_BigInt lower = 0, upper = 0, clower = 0, cupper = 0;
      ASSERT_EQ(HYPRE_IJMatrixGetLocalRange(matrix, &lower, &upper, &clower, &cupper), 0);
      int expected_rows = !rank && extra ? 2 : 1;
      ASSERT_EQ(lower, rank ? rank + extra : 0);
      ASSERT_EQ(upper - lower + 1, expected_rows);
      ASSERT_EQ(dofmap->size, expected_rows);
      for (int i = 0; i < expected_rows; i++)
      {
         HYPRE_BigInt  row   = lower + i;
         HYPRE_Int     ncols = 1;
         HYPRE_Complex value = 0;
         ASSERT_EQ(HYPRE_IJMatrixGetValues(matrix, 1, &ncols, &row, &row, &value), 0);
         ASSERT_EQ_DOUBLE((double)value, 10.0 + row, 1.0e-12);
         ASSERT_EQ(HYPRE_IJVectorGetValues(rhs, 1, &row, &value), 0);
         ASSERT_EQ_DOUBLE((double)value, 20.0 + row, 1.0e-12);
         ASSERT_EQ(dofmap->data[i], row);
      }
      HYPRE_IJMatrixDestroy(matrix);
      HYPRE_IJVectorDestroy(rhs);
      hypredrv_IntArrayDestroy(&dofmap);
      MPI_Barrier(MPI_COMM_WORLD);
   }
}

static void
test_lsseq_mpi_rank_local_failures(void)
{
   int rank = 0, nprocs = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   if (nprocs < 2) return;
   char path[4096], missing[4096];
   lsseq_mpi_testpath(path, sizeof(path), "test_lsseq_mpi_failure.bin");
   lsseq_mpi_testpath(missing, sizeof(missing), "missing.bin");
   for (int phase = 0; phase < 3; phase++)
   {
      if (!rank)
      {
         lsseq_mpi_write_parts_with_info(path, (uint32_t)nprocs);
         if (phase > 0)
         {
            FILE       *fp = fopen(path, "r+b");
            LSSeqHeader header;
            ASSERT_NOT_NULL(fp);
            ASSERT_EQ_SIZE(fread(&header, sizeof(header), 1, fp), 1);
            if (phase == 1)
            {
               LSSeqPartMeta part;
               ASSERT_EQ(fseek(fp, (long)header.offset_part_meta, SEEK_SET), 0);
               ASSERT_EQ_SIZE(fread(&part, sizeof(part), 1, fp), 1);
               part.value_size = 3;
               ASSERT_EQ(fseek(fp, (long)header.offset_part_meta, SEEK_SET), 0);
               ASSERT_EQ_SIZE(fwrite(&part, sizeof(part), 1, fp), 1);
            }
            else
            {
               uint64_t blobs[LSSEQ_PART_BLOB_ENTRIES] = {0};
               ASSERT_EQ(fseek(fp, (long)header.offset_part_blob_table, SEEK_SET), 0);
               ASSERT_EQ_SIZE(fwrite(blobs, sizeof(blobs), 1, fp), 1);
            }
            ASSERT_EQ(fclose(fp), 0);
         }
      }
      MPI_Barrier(MPI_COMM_WORLD);
      const char    *input  = phase == 0 && rank == nprocs - 1 ? missing : path;
      HYPRE_IJMatrix matrix = NULL;
      HYPRE_IJVector rhs    = NULL;
      IntArray      *dofmap = NULL;
      hypredrv_ErrorCodeResetAll();
      ASSERT_FALSE(
         hypredrv_LSSeqReadMatrix(MPI_COMM_WORLD, input, 0, HYPRE_MEMORY_HOST, &matrix));
      ASSERT_NULL(matrix);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_ErrorCodeResetAll();
      ASSERT_FALSE(
         hypredrv_LSSeqReadRHS(MPI_COMM_WORLD, input, 0, HYPRE_MEMORY_HOST, &rhs));
      ASSERT_NULL(rhs);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      if (phase != 1)
      {
         hypredrv_ErrorCodeResetAll();
         ASSERT_FALSE(hypredrv_LSSeqReadDofmap(MPI_COMM_WORLD, input, 0, &dofmap));
         ASSERT_NULL(dofmap);
         ASSERT_TRUE(hypredrv_ErrorCodeActive());
      }
      hypredrv_ErrorCodeResetAll();
      HYPRE_ClearAllErrors();
      MPI_Barrier(MPI_COMM_WORLD);
   }
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   TEST_HYPRE_INIT();

   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   if (rank == 0)
   {
      RUN_TEST(test_lsseq_compressed_roundtrip_cache_and_errors);
      RUN_TEST(test_lsseq_valid_reads_summary_info_timesteps_and_two_part_sort);
      RUN_TEST(test_lsseq_public_api_guards_and_missing_paths);
      RUN_TEST(test_lsseq_header_and_info_validation_errors);
      RUN_TEST(test_lsseq_pattern_blob_slice_and_overflow_errors);
      RUN_TEST(test_lsseq_stream_cleanup);
      cleanup_temp_files();
   }
   MPI_Barrier(MPI_COMM_WORLD);

   RUN_TEST(test_lsseq_mpi_one_part_with_two_ranks_fails);
   RUN_TEST(test_lsseq_mpi_part_distribution);
   RUN_TEST(test_lsseq_mpi_rank_local_failures);

   TEST_HYPRE_FINALIZE();
   MPI_Finalize();
   return 0;
}
