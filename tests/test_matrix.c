/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "HYPRE.h"
#include "internal/error.h"
#include "internal/linsys.h"
#include "test_helpers.h"

static void
create_matrix_part_typed(const char *prefix, uint32_t part_id, HYPRE_BigInt row_lower,
                         HYPRE_BigInt row_upper, size_t nnz, const void *rows,
                         size_t row_elem_size, const void *cols, size_t col_elem_size,
                         const void *vals, size_t val_elem_size)
{
   char filename[256];
   snprintf(filename, sizeof(filename), "%s.%05u.bin", prefix, part_id);
   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);

   uint64_t header[11] = {0};
   header[1]           = (uint64_t)row_elem_size;
   header[2]           = (uint64_t)val_elem_size;
   header[5]           = (uint64_t)(row_upper - row_lower + 1);
   header[6]           = (uint64_t)nnz;
   header[7]           = (uint64_t)row_lower;
   header[8]           = (uint64_t)row_upper;

   ASSERT_EQ_SIZE(fwrite(header, sizeof(uint64_t), 11, fp), 11u);
   if (nnz > 0)
   {
      ASSERT_EQ(fwrite(rows, row_elem_size, nnz, fp), nnz);
      ASSERT_EQ(fwrite(cols, col_elem_size, nnz, fp), nnz);
      ASSERT_EQ(fwrite(vals, val_elem_size, nnz, fp), nnz);
   }
   fclose(fp);
   add_temp_file(filename);
}

static void
create_matrix_part(const char *prefix, uint32_t part_id, HYPRE_BigInt row_lower,
                   HYPRE_BigInt row_upper, size_t nnz, const HYPRE_BigInt *rows,
                   const HYPRE_BigInt *cols, const double *vals)
{
   create_matrix_part_typed(prefix, part_id, row_lower, row_upper, nnz, rows,
                            sizeof(HYPRE_BigInt), cols, sizeof(HYPRE_BigInt), vals,
                            sizeof(double));
}

static void
assert_matrix_read_rejects_loc(const char *prefix, HYPRE_MemoryLocation loc)
{
   HYPRE_IJMatrix mat = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJMatrixReadMultipartBinary(prefix, MPI_COMM_SELF, 1, loc, &mat);
   ASSERT_NULL(mat);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   cleanup_temp_files();
}

static void
assert_matrix_read_rejects(const char *prefix)
{
   assert_matrix_read_rejects_loc(prefix, HYPRE_MEMORY_HOST);
}

static void
test_IJMatrixReadMultipartBinary_valid_dtypes_and_layouts(void)
{
   HYPRE_IJMatrix mat = NULL;
   void          *obj = NULL;

   /* All supported (index_size, value_size) dtype combinations */
   HYPRE_BigInt rb[1] = {0}, cb[1] = {0};
   uint32_t     r32[1] = {0}, c32[1] = {0};
   uint64_t     r64[1] = {0}, c64[1] = {0};
   double       vd[1] = {5.0};
   float        vf[1] = {2.5f};

   const struct
   {
      const void *rows;
      const void *cols;
      size_t      idx_sz;
      const void *vals;
      size_t      val_sz;
   } dtype_cases[] = {
      {rb, cb, sizeof(HYPRE_BigInt), vd, sizeof(double)},
      {rb, cb, sizeof(HYPRE_BigInt), vf, sizeof(float)},
      {r32, c32, sizeof(uint32_t), vd, sizeof(double)},
      {r32, c32, sizeof(uint32_t), vf, sizeof(float)},
      {r64, c64, sizeof(uint64_t), vd, sizeof(double)},
      {r64, c64, sizeof(uint64_t), vf, sizeof(float)},
   };
   for (size_t i = 0; i < sizeof(dtype_cases) / sizeof(dtype_cases[0]); i++)
   {
      const char *prefix = "test_matrix_dtype";
      create_matrix_part_typed(prefix, 0, 0, 0, 1, dtype_cases[i].rows,
                               dtype_cases[i].idx_sz, dtype_cases[i].cols,
                               dtype_cases[i].idx_sz, dtype_cases[i].vals,
                               dtype_cases[i].val_sz);
      mat = NULL;
      obj = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJMatrixReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST,
                                           &mat);
      ASSERT_NOT_NULL(mat);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_IJMatrixGetObject(mat, &obj);
      ASSERT_NOT_NULL(obj);
      HYPRE_IJMatrixDestroy(mat);
      cleanup_temp_files();
   }

   /* Zero nnz */
   create_matrix_part("test_matrix_zero_nnz", 0, 0, 0, 0, NULL, NULL, NULL);
   mat = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJMatrixReadMultipartBinary("test_matrix_zero_nnz", MPI_COMM_SELF, 1,
                                        HYPRE_MEMORY_HOST, &mat);
   ASSERT_NOT_NULL(mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_IJMatrixDestroy(mat);
   cleanup_temp_files();

   /* Multipart single rank (g_nparts=2) */
   HYPRE_BigInt r0[1] = {0}, c0[1] = {0}, r1[1] = {1}, c1[1] = {1};
   const double v1[1] = {1.0};
   create_matrix_part("test_matrix_mp", 0, 0, 0, 1, r0, c0, v1);
   create_matrix_part("test_matrix_mp", 1, 1, 1, 1, r1, c1, v1);
   mat = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJMatrixReadMultipartBinary("test_matrix_mp", MPI_COMM_SELF, 2,
                                        HYPRE_MEMORY_HOST, &mat);
   ASSERT_NOT_NULL(mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_IJMatrixDestroy(mat);
   cleanup_temp_files();

   /* Interleaved rows with repeated (row, col) where later duplicate wins */
   HYPRE_BigInt  rows[7]     = {0, 1, 0, 2, 2, 1, 0};
   HYPRE_BigInt  cols[7]     = {0, 1, 1, 2, 0, 0, 0};
   const double  vals[7]     = {9.0, 4.0, -1.0, 6.0, -3.0, -2.0, 5.0};
   const double  want[9]     = {5.0, -1.0, 0.0, -2.0, 4.0, 0.0, -3.0, 0.0, 6.0};
   HYPRE_Int     ncols[3]    = {3, 3, 3};
   HYPRE_BigInt  get_rows[3] = {0, 1, 2};
   HYPRE_BigInt  get_cols[9] = {0, 1, 2, 0, 1, 2, 0, 1, 2};
   HYPRE_Complex got[9]      = {0};
   create_matrix_part("test_matrix_interleaved", 0, 0, 2, 7, rows, cols, vals);
   mat = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJMatrixReadMultipartBinary("test_matrix_interleaved", MPI_COMM_SELF, 1,
                                        HYPRE_MEMORY_HOST, &mat);
   ASSERT_NOT_NULL(mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(HYPRE_IJMatrixGetValues(mat, 3, ncols, get_rows, get_cols, got), 0);
   for (int k = 0; k < 9; k++) ASSERT_EQ_DOUBLE(got[k], want[k], 0.0);
   HYPRE_IJMatrixDestroy(mat);
   cleanup_temp_files();
}

static void
test_IJMatrixReadMultipartBinary_header_and_path_errors(void)
{
   HYPRE_IJMatrix mat = NULL;

   /* Missing file, zero parts, unsafe path prefix */
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJMatrixReadMultipartBinary("missing_matrix", MPI_COMM_SELF, 1,
                                        HYPRE_MEMORY_HOST, &mat);
   ASSERT_NULL(mat);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);

   hypredrv_ErrorCodeResetAll();
   hypredrv_IJMatrixReadMultipartBinary("unused_prefix", MPI_COMM_SELF, 0,
                                        HYPRE_MEMORY_HOST, &mat);
   ASSERT_NULL(mat);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   hypredrv_ErrorCodeResetAll();
   hypredrv_IJMatrixReadMultipartBinary("../unsafe_matrix_prefix", MPI_COMM_SELF, 1,
                                        HYPRE_MEMORY_HOST, &mat);
   ASSERT_NULL(mat);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   /* Short header on host and device paths */
   const HYPRE_MemoryLocation locs[2] = {HYPRE_MEMORY_HOST, HYPRE_MEMORY_DEVICE};
   for (int l = 0; l < 2; l++)
   {
      const char *prefix = "test_matrix_short";
      FILE       *fp     = fopen("test_matrix_short.00000.bin", "wb");
      ASSERT_NOT_NULL(fp);
      uint64_t hdr[5] = {0};
      ASSERT_EQ_SIZE(fwrite(hdr, sizeof(uint64_t), 5, fp), 5u);
      fclose(fp);
      add_temp_file("test_matrix_short.00000.bin");
      assert_matrix_read_rejects_loc(prefix, locs[l]);
   }

   /* Malformed 11-entry headers */
   const struct
   {
      uint64_t             idx_sz;
      uint64_t             val_sz;
      uint64_t             nnz;
      uint64_t             rlo;
      uint64_t             rhi;
      HYPRE_MemoryLocation loc;
   } bad_headers[] = {
      {sizeof(HYPRE_BigInt), sizeof(double), 1, 8, 4, HYPRE_MEMORY_HOST},
      {sizeof(HYPRE_BigInt), sizeof(double), UINT64_C(200000001), 0, 0,
       HYPRE_MEMORY_HOST},
      {sizeof(HYPRE_BigInt), sizeof(double), 1, 0, 200000000, HYPRE_MEMORY_HOST},
      {3, sizeof(double), 1, 0, 0, HYPRE_MEMORY_HOST},
      {7, sizeof(double), 0, 0, 0, HYPRE_MEMORY_DEVICE},
   };
   for (size_t i = 0; i < sizeof(bad_headers) / sizeof(bad_headers[0]); i++)
   {
      FILE *fp = fopen("test_matrix_badhdr.00000.bin", "wb");
      ASSERT_NOT_NULL(fp);
      uint64_t header[11] = {0};
      header[1]           = bad_headers[i].idx_sz;
      header[2]           = bad_headers[i].val_sz;
      header[6]           = bad_headers[i].nnz;
      header[7]           = bad_headers[i].rlo;
      header[8]           = bad_headers[i].rhi;
      ASSERT_EQ_SIZE(fwrite(header, sizeof(uint64_t), 11, fp), 11u);
      fclose(fp);
      add_temp_file("test_matrix_badhdr.00000.bin");
      assert_matrix_read_rejects_loc("test_matrix_badhdr", bad_headers[i].loc);
   }

   /* Invalid value dtype */
   HYPRE_BigInt r[1] = {0}, c[1] = {0};
   double       v[1] = {2.0};
   create_matrix_part_typed("test_matrix_badval", 0, 0, 0, 1, r, sizeof(HYPRE_BigInt), c,
                            sizeof(HYPRE_BigInt), v, 3);
   assert_matrix_read_rejects("test_matrix_badval");
}

static void
test_IJMatrixReadMultipartBinary_truncated_and_invalid_entries(void)
{
   /* Truncated payloads: host (rows, cols, float vals, double vals) + device u32 (rows,
    * cols) */
   for (int stage = 0; stage < 6; stage++)
   {
      FILE *fp = fopen("test_matrix_trunc.00000.bin", "wb");
      ASSERT_NOT_NULL(fp);
      uint64_t header[11] = {0};
      bool     is_dev     = (stage >= 4);
      header[1]           = (uint64_t)(is_dev ? sizeof(uint32_t) : sizeof(HYPRE_BigInt));
      header[2]           = (uint64_t)(stage == 2 ? sizeof(float) : sizeof(double));
      header[5]           = 1;
      header[6]           = 2;
      ASSERT_EQ_SIZE(fwrite(header, sizeof(uint64_t), 11, fp), 11u);
      if (!is_dev)
      {
         HYPRE_BigInt z[2] = {0, 0};
         if (stage == 0) fwrite(z, sizeof(HYPRE_BigInt), 1, fp);
         else
         {
            fwrite(z, sizeof(HYPRE_BigInt), 2, fp);
            if (stage == 1) fwrite(z, sizeof(HYPRE_BigInt), 1, fp);
            else
            {
               fwrite(z, sizeof(HYPRE_BigInt), 2, fp);
               if (stage == 2)
               {
                  float vf = 1.0f;
                  fwrite(&vf, sizeof(vf), 1, fp);
               }
               else
               {
                  double vd = 1.0;
                  fwrite(&vd, sizeof(vd), 1, fp);
               }
            }
         }
      }
      else
      {
         uint32_t z32[2] = {0, 0};
         if (stage == 4) fwrite(z32, sizeof(uint32_t), 1, fp);
         else
         {
            fwrite(z32, sizeof(uint32_t), 2, fp);
            fwrite(z32, sizeof(uint32_t), 1, fp);
         }
      }
      fclose(fp);
      add_temp_file("test_matrix_trunc.00000.bin");
      assert_matrix_read_rejects_loc("test_matrix_trunc",
                                     is_dev ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST);
   }

   /* Negative / OOB row & col indices */
   const HYPRE_BigInt bad_rc[][2] = {{-1, 0}, {0, -1}, {1, 0}, {0, 1}};
   const double       one[1]      = {1.0};
   for (size_t i = 0; i < sizeof(bad_rc) / sizeof(bad_rc[0]); i++)
   {
      HYPRE_BigInt r[1] = {bad_rc[i][0]}, c[1] = {bad_rc[i][1]};
      create_matrix_part("test_matrix_badidx", 0, 0, 0, 1, r, c, one);
      assert_matrix_read_rejects("test_matrix_badidx");
   }

   /* uint64 index overflow (> 32-bit HYPRE_BigInt) */
   uint64_t     r64[2] = {0, UINT64_C(1) << 32}, c64[2] = {0, 1};
   const double v2[2] = {1.0, 2.0};
   create_matrix_part_typed("test_matrix_u64ovf", 0, 0, 1, 2, r64, sizeof(uint64_t), c64,
                            sizeof(uint64_t), v2, sizeof(double));
   assert_matrix_read_rejects("test_matrix_u64ovf");

   /* Non-finite float and double coefficients */
   HYPRE_BigInt z[1]    = {0};
   const float  fnan[1] = {NAN};
   const double dinf[1] = {INFINITY};
   create_matrix_part_typed("test_matrix_nan", 0, 0, 0, 1, z, sizeof(HYPRE_BigInt), z,
                            sizeof(HYPRE_BigInt), fnan, sizeof(float));
   assert_matrix_read_rejects("test_matrix_nan");
   create_matrix_part("test_matrix_inf", 0, 0, 0, 1, z, z, dinf);
   assert_matrix_read_rejects("test_matrix_inf");
}

typedef struct
{
   int changed_field;
   int change_on_values;
   int fail_want;
   int invalid_metadata;
   int index_loads;
   int value_loads;
} MatrixSourceFixture;

static int
load_matrix_source_fixture(void *ctx, uint32_t p, int want,
                           hypredrv_IJMatrixMemPart *part)
{
   MatrixSourceFixture *fixture = (MatrixSourceFixture *)ctx;
   part->nrows = part->nnz = 1;
   part->index_size        = sizeof(HYPRE_BigInt);
   part->value_size        = sizeof(double);
   part->label             = "memory matrix part";
   if (fixture->fail_want == want) return 0;
   if (fixture->invalid_metadata == 1) part->nnz = UINT64_MAX;
   else if (fixture->invalid_metadata == 2) part->nrows = UINT64_MAX;
   if (want && (!fixture->change_on_values || (want & HYPREDRV_PART_VALUES)))
   {
      switch (fixture->changed_field)
      {
         case 1:
            part->nnz++;
            break;
         case 2:
            part->nrows++;
            break;
         case 3:
            part->index_size = part->index_size == 4 ? 8 : 4;
            break;
         case 4:
            part->value_size = sizeof(float);
            break;
      }
   }
   if (want & HYPREDRV_PART_INDICES)
   {
      fixture->index_loads++;
      HYPRE_BigInt row = (HYPRE_BigInt)p, col = (HYPRE_BigInt)p;
      part->rows = malloc(sizeof(row));
      part->cols = malloc(sizeof(col));
      ASSERT_NOT_NULL(part->rows);
      ASSERT_NOT_NULL(part->cols);
      memcpy(part->rows, &row, sizeof(row));
      memcpy(part->cols, &col, sizeof(col));
   }
   if (want & HYPREDRV_PART_VALUES)
   {
      fixture->value_loads++;
      double value = 10.0 + p;
      part->vals   = malloc(sizeof(value));
      ASSERT_NOT_NULL(part->vals);
      memcpy(part->vals, &value, sizeof(value));
   }
   return 1;
}

static void
test_matrix_source_parts_and_communicator(void)
{
   MatrixSourceFixture         fixture = {0};
   hypredrv_IJMatrixPartSource source  = {&fixture, 1, load_matrix_source_fixture};
   HYPRE_IJMatrix              mat     = NULL;
   fixture.fail_want                   = -1;

   for (int values_pass = 0; values_pass < 2; values_pass++)
   {
      fixture.change_on_values = values_pass;
      for (int field = 1; field <= 4; field++)
      {
         fixture.changed_field = field;
         hypredrv_ErrorCodeResetAll();
         hypredrv_IJMatrixBuildFromSource(MPI_COMM_SELF, &source, HYPRE_MEMORY_HOST,
                                          &mat);
         ASSERT_NULL(mat);
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
      }
   }
   fixture.changed_field = 0;
   for (int invalid = 1; invalid <= 2; invalid++)
   {
      fixture.invalid_metadata = invalid;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJMatrixBuildFromSource(MPI_COMM_SELF, &source, HYPRE_MEMORY_HOST, &mat);
      ASSERT_NULL(mat);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }
   fixture.invalid_metadata = 0;
   for (int want = 0; want <= HYPREDRV_PART_VALUES; want++)
   {
      fixture.fail_want = want;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJMatrixBuildFromSource(MPI_COMM_SELF, &source, HYPRE_MEMORY_HOST, &mat);
      ASSERT_NULL(mat);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }

   /* Valid build across memory locations + IJMatrixComm checks */
   fixture.fail_want            = -1;
   source.nparts                = 2;
   HYPRE_BigInt         rows[2] = {0, 1}, cols[2] = {0, 1};
   HYPRE_Int            ncols[2]    = {1, 1};
   HYPRE_Complex        vals[2]     = {0};
   HYPRE_MemoryLocation locations[] = {
      HYPRE_MEMORY_HOST,
#ifndef HYPRE_USING_GPU
      HYPRE_MEMORY_DEVICE,
#endif
   };
   ASSERT_TRUE(hypredrv_IJSystemComm(NULL, NULL, NULL) == MPI_COMM_NULL);
   for (size_t i = 0; i < sizeof(locations) / sizeof(locations[0]); i++)
   {
      fixture.index_loads = fixture.value_loads = 0;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJMatrixBuildFromSource(MPI_COMM_SELF, &source, locations[i], &mat);
      ASSERT_NOT_NULL(mat);
      ASSERT_EQ(fixture.index_loads, 2);
      ASSERT_EQ(fixture.value_loads, 2);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE(hypredrv_IJSystemComm(mat, NULL, NULL) == MPI_COMM_SELF);
      ASSERT_EQ(HYPRE_IJMatrixGetValues(mat, 2, ncols, rows, cols, vals), 0);
      ASSERT_EQ_DOUBLE((double)vals[0], 10.0, 1.0e-12);
      ASSERT_EQ_DOUBLE((double)vals[1], 11.0, 1.0e-12);
      HYPRE_IJMatrixDestroy(mat);
      mat = NULL;
   }
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 0, 0, 0, &mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_TRUE(hypredrv_IJSystemComm(mat, NULL, NULL) == MPI_COMM_NULL);
   HYPRE_IJMatrixDestroy(mat);
   hypredrv_ErrorStateReset();
}

static void
test_mpi_gnparts_lt_nprocs(void)
{
   int nprocs = 0;
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   if (nprocs < 2) return;

   HYPRE_IJMatrix mat = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJMatrixReadMultipartBinary("test_matrix_mpi_noprefix", MPI_COMM_WORLD, 1,
                                        HYPRE_MEMORY_HOST, &mat);
   ASSERT_NULL(mat);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
}

static void
test_mpi_two_ranks_offdiagonal_and_multipart_distribution(void)
{
   int nprocs = 0, myid = 0;
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   if (nprocs < 2) return;

   const char *prefix_offd = "test_matrix_mpi_offd";
   if (myid == 0)
   {
      HYPRE_BigInt r0[1] = {0}, c0[1] = {1}, r1[1] = {1}, c1[1] = {1};
      double       v0[1] = {2.0}, v1[1] = {3.0};
      create_matrix_part(prefix_offd, 0, 0, 0, 1, r0, c0, v0);
      create_matrix_part(prefix_offd, 1, 1, 1, 1, r1, c1, v1);
   }
   MPI_Barrier(MPI_COMM_WORLD);
   {
      HYPRE_IJMatrix mat = NULL;
      void          *obj = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJMatrixReadMultipartBinary(prefix_offd, MPI_COMM_WORLD, 2,
                                           HYPRE_MEMORY_HOST, &mat);
      ASSERT_NOT_NULL(mat);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_IJMatrixGetObject(mat, &obj);
      ASSERT_NOT_NULL(obj);
      HYPRE_IJMatrixDestroy(mat);
   }
   if (myid == 0) cleanup_temp_files();
   MPI_Barrier(MPI_COMM_WORLD);

   const char *prefix_three = "test_matrix_mpi_gp3";
   if (myid == 0)
   {
      create_matrix_part(prefix_three, 0, 0, 0, 0, NULL, NULL, NULL);
      create_matrix_part(prefix_three, 1, 1, 1, 0, NULL, NULL, NULL);
      create_matrix_part(prefix_three, 2, 2, 2, 0, NULL, NULL, NULL);
   }
   MPI_Barrier(MPI_COMM_WORLD);
   {
      HYPRE_IJMatrix mat = NULL;
      void          *obj = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJMatrixReadMultipartBinary(prefix_three, MPI_COMM_WORLD, 3,
                                           HYPRE_MEMORY_HOST, &mat);
      ASSERT_NOT_NULL(mat);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_IJMatrixGetObject(mat, &obj);
      ASSERT_NOT_NULL(obj);
      HYPRE_IJMatrixDestroy(mat);
   }
   if (myid == 0) cleanup_temp_files();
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
      RUN_TEST(test_IJMatrixReadMultipartBinary_valid_dtypes_and_layouts);
      RUN_TEST(test_IJMatrixReadMultipartBinary_header_and_path_errors);
      RUN_TEST(test_IJMatrixReadMultipartBinary_truncated_and_invalid_entries);
      RUN_TEST(test_matrix_source_parts_and_communicator);
   }
   MPI_Barrier(MPI_COMM_WORLD);

   RUN_TEST(test_mpi_gnparts_lt_nprocs);
   RUN_TEST(test_mpi_two_ranks_offdiagonal_and_multipart_distribution);

   TEST_HYPRE_FINALIZE();
   MPI_Finalize();
   return 0;
}
