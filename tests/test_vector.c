/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HYPRE.h"
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/linsys.h"
#include "test_helpers.h"

static void
create_temp_binary_typed(const char *prefix, uint32_t part_id, uint64_t val_size,
                         uint64_t nrows, const void *values, size_t write_count)
{
   char filename[256];
   snprintf(filename, sizeof(filename), "%s.%05u.bin", prefix, part_id);
   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);

   uint64_t header[8] = {0};
   header[1]          = val_size;
   header[5]          = nrows;
   ASSERT_EQ_SIZE(fwrite(header, sizeof(uint64_t), 8, fp), 8u);
   if (write_count > 0 && values)
   {
      ASSERT_EQ_SIZE(fwrite(values, (size_t)val_size, write_count, fp), write_count);
   }
   fclose(fp);
   add_temp_file(filename);
}

static void
create_temp_binary(const char *prefix, uint32_t part_id, uint64_t nrows,
                   const double *values)
{
   create_temp_binary_typed(prefix, part_id, sizeof(double), nrows, values,
                            (size_t)nrows);
}

static void
test_IJVectorReadMultipartBinary_valid_cases(void)
{
   HYPRE_IJVector vec   = NULL;
   double         vd[3] = {1.0, 2.0, 3.0};
   float          vf[4] = {1.5f, 2.5f, 3.5f, 4.5f};

   /* Double, float, and zero-row reads */
   create_temp_binary("test_vec_dbl", 0, 3, vd);
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("test_vec_dbl", MPI_COMM_SELF, 1,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_IJVectorDestroy(vec);
   cleanup_temp_files();

   create_temp_binary_typed("test_vec_flt", 0, sizeof(float), 4, vf, 4);
   vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("test_vec_flt", MPI_COMM_SELF, 1,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_IJVectorDestroy(vec);
   cleanup_temp_files();

   create_temp_binary("test_vec_zero", 0, 0, vd);
   vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("test_vec_zero", MPI_COMM_SELF, 1,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_IJVectorDestroy(vec);
   cleanup_temp_files();

   /* Multipart single rank: double+double and mixed float+double */
   create_temp_binary("test_vec_mp", 0, 2, vd);
   create_temp_binary("test_vec_mp", 1, 1, vd + 2);
   vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("test_vec_mp", MPI_COMM_SELF, 2,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_IJVectorDestroy(vec);
   cleanup_temp_files();

   create_temp_binary_typed("test_vec_mixed", 0, sizeof(float), 1, vf, 1);
   create_temp_binary("test_vec_mixed", 1, 1, vd);
   vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("test_vec_mixed", MPI_COMM_SELF, 2,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_IJVectorDestroy(vec);
   cleanup_temp_files();

   /* IntArrayParRead ASCII single-rank check */
   FILE *fp = fopen("test_intarray_prefix.00000", "w");
   ASSERT_NOT_NULL(fp);
   fprintf(fp, "%zu\n%d %d %d\n", (size_t)3, 7, 8, 9);
   fclose(fp);
   add_temp_file("test_intarray_prefix.00000");

   IntArray *array = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IntArrayParRead(MPI_COMM_SELF, "test_intarray_prefix", &array);
   ASSERT_NOT_NULL(array);
   ASSERT_EQ(array->size, 3);
   ASSERT_EQ(array->data[0], 7);
   ASSERT_EQ(array->data[2], 9);
   ASSERT_EQ(array->unique_size, 3);
   ASSERT_EQ(array->g_unique_size, 3);
   hypredrv_IntArrayDestroy(&array);
   cleanup_temp_files();
}

static void
test_IJVectorReadMultipartBinary_error_cases(void)
{
   HYPRE_IJVector vec = NULL;

   /* Missing file and invalid part count */
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("missing_vector", MPI_COMM_SELF, 1,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);

   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("unused_prefix", MPI_COMM_SELF, 0,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   /* Short header */
   FILE *fp = fopen("test_vec_bad_header.00000.bin", "wb");
   ASSERT_NOT_NULL(fp);
   uint64_t short_hdr[4] = {0};
   fwrite(short_hdr, sizeof(uint64_t), 4, fp);
   fclose(fp);
   add_temp_file("test_vec_bad_header.00000.bin");
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("test_vec_bad_header", MPI_COMM_SELF, 1,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
#if defined(HYPRE_USING_GPU)
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("test_vec_bad_header", MPI_COMM_SELF, 1,
                                        HYPRE_MEMORY_DEVICE, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
#endif
   cleanup_temp_files();

   /* Invalid coef dtype, oversized row count, truncated float & double payloads */
   float  vf = 1.0f;
   double vd = 1.0;
   const struct
   {
      uint64_t             val_size;
      uint64_t             nrows;
      const void          *vals;
      size_t               nwrite;
      HYPRE_MemoryLocation loc;
   } bad_files[] = {
      {UINT64_C(7), 1, NULL, 0, HYPRE_MEMORY_HOST},
      {sizeof(double), UINT64_C(200000001), NULL, 0, HYPRE_MEMORY_HOST},
      {sizeof(float), 8, &vf, 1, HYPRE_MEMORY_HOST},
      {sizeof(double), 8, &vd, 1, HYPRE_MEMORY_HOST},
#if defined(HYPRE_USING_GPU)
      {UINT64_C(99), 0, NULL, 0, HYPRE_MEMORY_DEVICE},
#endif
   };
   for (size_t i = 0; i < sizeof(bad_files) / sizeof(bad_files[0]); i++)
   {
      create_temp_binary_typed("test_vec_err", 0, bad_files[i].val_size,
                               bad_files[i].nrows, bad_files[i].vals,
                               bad_files[i].nwrite);
      vec = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJVectorReadMultipartBinary("test_vec_err", MPI_COMM_SELF, 1,
                                           bad_files[i].loc, &vec);
      ASSERT_NULL(vec);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
      cleanup_temp_files();
   }
   hypredrv_ErrorStateReset();
}

typedef struct
{
   int fail_values;
   int invalid_metadata;
   int change_rows;
   int change_width;
   int nonfinite;
   int empty_part;
} VectorSourceFixture;

static int
load_vector_source_fixture(void *ctx, uint32_t p, int want_values,
                           hypredrv_IJVectorMemPart *part)
{
   VectorSourceFixture *fixture = (VectorSourceFixture *)ctx;
   part->nrows                  = fixture->empty_part && p == 1 ? 0 : 1;
   part->value_size             = sizeof(double);
   part->label                  = NULL;
   if (fixture->fail_values == want_values) return 0;
   if (fixture->invalid_metadata == 1) part->value_size = 3;
   else if (fixture->invalid_metadata == 2) part->nrows = UINT64_MAX;
   if (want_values)
   {
      double value = fixture->nonfinite ? NAN : 3.0 + p;
      if (fixture->change_rows > 0) part->nrows++;
      if (fixture->change_rows < 0) part->nrows--;
      if (fixture->change_width) part->value_size = sizeof(float);
      part->vals = malloc(sizeof(value));
      ASSERT_NOT_NULL(part->vals);
      memcpy(part->vals, &value, sizeof(value));
   }
   return 1;
}

static void
test_vector_source_parts_and_communicator(void)
{
   VectorSourceFixture         fixture = {0};
   hypredrv_IJVectorPartSource source  = {&fixture, 1, load_vector_source_fixture};
   HYPRE_IJVector              vec     = NULL;

   for (int pass = 0; pass < 2; pass++)
   {
      fixture.fail_values = pass;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJVectorBuildFromSource(MPI_COMM_SELF, &source, HYPRE_MEMORY_HOST, &vec);
      ASSERT_NULL(vec);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }
   fixture.fail_values = -1;
   for (int invalid = 1; invalid <= 2; invalid++)
   {
      fixture.invalid_metadata = invalid;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJVectorBuildFromSource(MPI_COMM_SELF, &source, HYPRE_MEMORY_HOST, &vec);
      ASSERT_NULL(vec);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }
   fixture.invalid_metadata = 0;
   for (int change = -1; change <= 1; change++)
   {
      fixture.change_rows  = change;
      fixture.change_width = change == 0;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJVectorBuildFromSource(MPI_COMM_SELF, &source, HYPRE_MEMORY_HOST, &vec);
      ASSERT_NULL(vec);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   }
   fixture.change_rows = fixture.change_width = 0;
   fixture.nonfinite                          = 1;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorBuildFromSource(MPI_COMM_SELF, &source, HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
#ifdef HYPRE_SINGLE
   double      oor    = (double)HYPRE_REAL_MAX * 2.0;
   const char *prefix = "test_vector_coefficient_out_of_range";
   create_temp_binary(prefix, 0, 1, &oor);
   hypredrv_ErrorStateReset();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST,
                                        &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   cleanup_temp_files();
#endif

   /* Valid empty-part build and IJVectorComm checks */
   fixture.nonfinite   = 0;
   fixture.empty_part  = 1;
   source.nparts       = 2;
   HYPRE_BigInt  index = 0;
   HYPRE_Complex value = 0;
   hypredrv_ErrorStateReset();
   ASSERT_TRUE(hypredrv_IJVectorComm(NULL) == MPI_COMM_NULL);
   hypredrv_IJVectorBuildFromSource(MPI_COMM_SELF, &source, HYPRE_MEMORY_HOST, &vec);
   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE(hypredrv_IJVectorComm(vec) == MPI_COMM_SELF);
   ASSERT_EQ(HYPRE_IJVectorGetValues(vec, 1, &index, &value), 0);
   ASSERT_EQ_DOUBLE((double)value, 3.0, 1.0e-12);
   HYPRE_IJVectorDestroy(vec);
   vec = NULL;
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 0, &vec), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(vec, HYPRE_PARCSR), 0);
   ASSERT_TRUE(hypredrv_IJVectorComm(vec) == MPI_COMM_SELF);
   HYPRE_IJVectorDestroy(vec);
}

static void
test_mpi_gnparts_lt_nprocs(void)
{
   int nprocs = 0, rank = 0;
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   if (nprocs < 2) return;

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("test_vector_mpi_noprefix", MPI_COMM_WORLD, 1,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   hypredrv_ErrorStateReset();
   hypredrv_IJVectorReadMultipartBinary(rank ? NULL : "test_vector_mpi_noprefix",
                                        MPI_COMM_WORLD, (uint64_t)nprocs,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   hypredrv_ErrorStateReset();
}

static void
test_mpi_two_ranks_multipart(void)
{
   int nprocs = 0, myid = 0;
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   if (nprocs < 2) return;

   const char *prefix = "test_vector_mpi_gp2";
   if (myid == 0)
   {
      double v0[1] = {1.0}, v1[1] = {2.0};
      create_temp_binary(prefix, 0, 1, v0);
      create_temp_binary(prefix, 1, 1, v1);
   }
   MPI_Barrier(MPI_COMM_WORLD);
   {
      HYPRE_IJVector vec = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_WORLD, 2, HYPRE_MEMORY_HOST,
                                           &vec);
      ASSERT_NOT_NULL(vec);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_IJVectorDestroy(vec);
   }
   if (myid == 0) cleanup_temp_files();
   MPI_Barrier(MPI_COMM_WORLD);

   const char *prefix_three = "test_vector_mpi_gp3";
   if (myid == 0)
   {
      double v0[1] = {10.0}, v1[2] = {20.0, 30.0}, v2[1] = {40.0};
      create_temp_binary(prefix_three, 0, 1, v0);
      create_temp_binary(prefix_three, 1, 2, v1);
      create_temp_binary(prefix_three, 2, 1, v2);
   }
   MPI_Barrier(MPI_COMM_WORLD);
   {
      HYPRE_IJVector vec    = NULL;
      HYPRE_BigInt   ilower = 0, iupper = -1, indices[3] = {0, 0, 0};
      HYPRE_Complex  values[3] = {0.0, 0.0, 0.0};
      hypredrv_ErrorCodeResetAll();
      hypredrv_IJVectorReadMultipartBinary(prefix_three, MPI_COMM_WORLD, 3,
                                           HYPRE_MEMORY_HOST, &vec);
      ASSERT_NOT_NULL(vec);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(HYPRE_IJVectorGetLocalRange(vec, &ilower, &iupper), 0);
      HYPRE_Int nlocal = (HYPRE_Int)(iupper - ilower + 1);
      ASSERT_EQ(nlocal, myid == 0 ? 3 : 1);
      for (HYPRE_Int i = 0; i < nlocal; i++) indices[i] = ilower + i;
      ASSERT_EQ(HYPRE_IJVectorGetValues(vec, nlocal, indices, values), 0);
      for (HYPRE_Int i = 0; i < nlocal; i++)
      {
         ASSERT_EQ_DOUBLE((double)values[i], 10.0 * (double)(indices[i] + 1), 1.0e-12);
      }
      HYPRE_IJVectorDestroy(vec);
   }
   if (myid == 0) cleanup_temp_files();
   MPI_Barrier(MPI_COMM_WORLD);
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
      RUN_TEST(test_IJVectorReadMultipartBinary_valid_cases);
      RUN_TEST(test_IJVectorReadMultipartBinary_error_cases);
      RUN_TEST(test_vector_source_parts_and_communicator);
   }
   MPI_Barrier(MPI_COMM_WORLD);

   RUN_TEST(test_mpi_gnparts_lt_nprocs);
   RUN_TEST(test_mpi_two_ranks_multipart);

   TEST_HYPRE_FINALIZE();
   MPI_Finalize();
   return 0;
}
