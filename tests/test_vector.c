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
create_temp_binary(const char *prefix, uint32_t part_id, uint64_t nrows,
                   const double *values)
{
   char filename[256];
   snprintf(filename, sizeof(filename), "%s.%05u.bin", prefix, part_id);
   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);

   uint64_t header[8] = {0};
   header[1]          = sizeof(double);
   header[5]          = nrows;

   ASSERT_EQ_SIZE(fwrite(header, sizeof(uint64_t), 8, fp), 8u);
   if (nrows > 0)
   {
      ASSERT_EQ_SIZE(fwrite(values, sizeof(double), (size_t)nrows, fp), (size_t)nrows);
   }
   fclose(fp);

   add_temp_file(filename);
}

static void
create_temp_binary_float(const char *prefix, uint32_t part_id, uint64_t nrows,
                         const float *values)
{
   char filename[256];
   snprintf(filename, sizeof(filename), "%s.%05u.bin", prefix, part_id);
   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);

   uint64_t header[8] = {0};
   header[1]          = sizeof(float);
   header[5]          = nrows;

   fwrite(header, sizeof(uint64_t), 8, fp);
   fwrite(values, sizeof(float), nrows, fp);
   fclose(fp);

   add_temp_file(filename);
}

static void
create_temp_binary_invalid_coef_size(const char *prefix, uint32_t part_id, uint64_t bad_size,
                                      uint64_t nrows)
{
   char filename[256];
   snprintf(filename, sizeof(filename), "%s.%05u.bin", prefix, part_id);
   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);

   uint64_t header[8] = {0};
   header[1]          = bad_size;
   header[5]          = nrows;

   fwrite(header, sizeof(uint64_t), 8, fp);
   fclose(fp);

   add_temp_file(filename);
}

static void
test_hypredrv_IJVectorReadMultipartBinary_success(void)
{
   const char *prefix    = "test_vec_success";
   double      values[3] = {1.0, 2.0, 3.0};

   create_temp_binary(prefix, 0, 3, values);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST, &vec);

   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   HYPRE_IJVectorDestroy(vec);
   cleanup_temp_files();
}

static void
test_hypredrv_IJVectorReadMultipartBinary_invalid_coef_dtype(void)
{
   const char *prefix = "test_vec_bad_coef";
   create_temp_binary_invalid_coef_size(prefix, 0, UINT64_C(7), 1);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   cleanup_temp_files();
}

static void
test_hypredrv_IJVectorReadMultipartBinary_zero_nrows_success(void)
{
   const char *prefix = "test_vec_zero_rows";
   double       dummy  = 0.0;

   create_temp_binary(prefix, 0, 0, &dummy);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST, &vec);

   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   HYPRE_IJVectorDestroy(vec);
   cleanup_temp_files();
}

static void
test_hypredrv_IJVectorReadMultipartBinary_multipart_single_rank(void)
{
   const char *prefix = "test_vec_multipart";
   double      v0[2]  = {10.0, 20.0};
   double      v1[1]  = {30.0};

   create_temp_binary(prefix, 0, 2, v0);
   create_temp_binary(prefix, 1, 1, v1);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 2, HYPRE_MEMORY_HOST, &vec);

   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   HYPRE_IJVectorDestroy(vec);
   cleanup_temp_files();
}

static void
test_hypredrv_IJVectorReadMultipartBinary_multipart_mixed_float_double(void)
{
   const char *prefix = "test_vec_mixed";
   float       vf[1]  = {1.25f};
   double      vd[1]  = {9.0};

   create_temp_binary_float(prefix, 0, 1, vf);
   create_temp_binary(prefix, 1, 1, vd);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 2, HYPRE_MEMORY_HOST, &vec);

   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   HYPRE_IJVectorDestroy(vec);
   cleanup_temp_files();
}

static void
test_hypredrv_IJVectorReadMultipartBinary_missing_file(void)
{
   HYPRE_IJVector vec = NULL;

   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("missing_vector", MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST,
                               &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
}

static void
test_hypredrv_IJVectorReadMultipartBinary_invalid_part_count(void)
{
   HYPRE_IJVector vec = NULL;

   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("unused_prefix", MPI_COMM_SELF, 0, HYPRE_MEMORY_HOST,
                                        &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
}

static void
test_hypredrv_IJVectorReadMultipartBinary_bad_header(void)
{
   const char *prefix = "test_vec_bad_header";
   char        filename[256];
   uint64_t    header[4] = {0};

   snprintf(filename, sizeof(filename), "%s.00000.bin", prefix);
   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   fwrite(header, sizeof(uint64_t), 4, fp); /* fewer than expected */
   fclose(fp);
   add_temp_file(filename);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   cleanup_temp_files();
}

static void
test_hypredrv_IJVectorReadMultipartBinary_float_coefficients(void)
{
   const char *prefix    = "test_vec_float";
   float       values[4] = {1.5f, 2.5f, 3.5f, 4.5f};

   create_temp_binary_float(prefix, 0, 4, values);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST, &vec);

   ASSERT_NOT_NULL(vec);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   HYPRE_IJVectorDestroy(vec);
   cleanup_temp_files();
}

static void
test_hypredrv_IJVectorReadMultipartBinary_oversized_row_header(void)
{
   const char *prefix = "test_vec_oversized_rows";
   char        filename[256];
   uint64_t    header[8] = {0};

   snprintf(filename, sizeof(filename), "%s.00000.bin", prefix);
   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   header[1] = sizeof(double);
   header[5] = UINT64_C(200000001);
   ASSERT_EQ_SIZE(fwrite(header, sizeof(uint64_t), 8, fp), 8u);
   fclose(fp);
   add_temp_file(filename);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   cleanup_temp_files();
}

static void
test_hypredrv_IJVectorReadMultipartBinary_float_truncated_payload(void)
{
   const char *prefix = "test_vec_float_trunc";
   char        filename[256];
   uint64_t    header[8] = {0};

   snprintf(filename, sizeof(filename), "%s.00000.bin", prefix);
   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   header[1] = sizeof(float);
   header[5] = 8;
   ASSERT_EQ_SIZE(fwrite(header, sizeof(uint64_t), 8, fp), 8u);
   /* Write fewer coefficients than header claims */
   {
      float v = 1.0f;
      ASSERT_EQ_SIZE(fwrite(&v, sizeof(float), 1, fp), 1u);
   }
   fclose(fp);
   add_temp_file(filename);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   cleanup_temp_files();
}

static void
test_hypredrv_IJVectorReadMultipartBinary_double_truncated_payload(void)
{
   const char *prefix = "test_vec_double_trunc";
   char        filename[256];
   uint64_t    header[8] = {0};

   snprintf(filename, sizeof(filename), "%s.00000.bin", prefix);
   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   header[1] = sizeof(double);
   header[5] = 8;
   ASSERT_EQ_SIZE(fwrite(header, sizeof(uint64_t), 8, fp), 8u);
   {
      double v = 1.0;
      ASSERT_EQ_SIZE(fwrite(&v, sizeof(v), 1, fp), 1u);
   }
   fclose(fp);
   add_temp_file(filename);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   cleanup_temp_files();
}

#if defined(HYPRE_USING_GPU)
static void
test_hypredrv_IJVectorReadMultipartBinary_short_header_device_path(void)
{
   const char *prefix = "test_vec_short_dev";
   char        filename[256];
   snprintf(filename, sizeof(filename), "%s.00000.bin", prefix);

   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   uint64_t header[5] = {0};
   ASSERT_EQ_SIZE(fwrite(header, sizeof(uint64_t), 5, fp), 5u);
   fclose(fp);
   add_temp_file(filename);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_DEVICE, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   cleanup_temp_files();
}

static void
test_hypredrv_IJVectorReadMultipartBinary_device_invalid_coef_zero_rows(void)
{
   const char *prefix = "test_vec_dev_bad_coef0";
   char        filename[256];
   snprintf(filename, sizeof(filename), "%s.00000.bin", prefix);

   FILE *fp = fopen(filename, "wb");
   ASSERT_NOT_NULL(fp);
   uint64_t header[8] = {0};
   header[1]          = UINT64_C(99);
   header[5]          = 0;
   ASSERT_EQ_SIZE(fwrite(header, sizeof(uint64_t), 8, fp), 8u);
   fclose(fp);
   add_temp_file(filename);

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_DEVICE, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   cleanup_temp_files();
}
#endif /* HYPRE_USING_GPU */

static void
test_IntArrayParRead_ascii(void)
{
   const char *prefix = "test_intarray_prefix";
   char        filename[256];

   snprintf(filename, sizeof(filename), "%s.00000", prefix);
   FILE *fp = fopen(filename, "w");
   ASSERT_NOT_NULL(fp);
   fprintf(fp, "%zu\n", (size_t)3);
   fprintf(fp, "%d %d %d\n", 7, 8, 9);
   fclose(fp);
   add_temp_file(filename);

   IntArray *array = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IntArrayParRead(MPI_COMM_SELF, prefix, &array);
   ASSERT_NOT_NULL(array);
   ASSERT_EQ(array->size, 3);
   ASSERT_EQ(array->data[0], 7);
   ASSERT_EQ(array->data[2], 9);
   ASSERT_EQ(array->unique_size, 3);
   ASSERT_EQ(array->g_unique_size, 3);

   hypredrv_IntArrayDestroy(&array);
   cleanup_temp_files();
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
   if (fixture->fail_values == want_values)
   {
      return 0;
   }
   if (fixture->invalid_metadata == 1)
   {
      part->value_size = 3;
   }
   else if (fixture->invalid_metadata == 2)
   {
      part->nrows = UINT64_MAX;
   }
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
test_vector_source_rejects_failed_and_changed_parts(void)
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
   fixture.nonfinite   = 1;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorBuildFromSource(MPI_COMM_SELF, &source, HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
#ifdef HYPRE_SINGLE
   double      value  = (double)HYPRE_REAL_MAX * 2.0;
   const char *prefix = "test_vector_coefficient_out_of_range";
   create_temp_binary(prefix, 0, 1, &value);
   hypredrv_ErrorStateReset();
   hypredrv_IJVectorReadMultipartBinary(prefix, MPI_COMM_SELF, 1, HYPRE_MEMORY_HOST,
                                        &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   cleanup_temp_files();
#endif
   hypredrv_ErrorCodeResetAll();
   hypredrv_ErrorMsgClear();
}

static void
test_vector_source_empty_part_and_communicator(void)
{
   VectorSourceFixture         fixture = {0};
   hypredrv_IJVectorPartSource source  = {&fixture, 2, load_vector_source_fixture};
   HYPRE_IJVector              vec     = NULL;
   HYPRE_BigInt                index   = 0;
   HYPRE_Complex               value   = 0;
   fixture.fail_values                 = -1;
   fixture.empty_part                  = 1;
   hypredrv_ErrorCodeResetAll();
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
   if (nprocs < 2)
   {
      return;
   }

   HYPRE_IJVector vec = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_IJVectorReadMultipartBinary("test_vector_mpi_noprefix", MPI_COMM_WORLD, 1,
                                        HYPRE_MEMORY_HOST, &vec);
   ASSERT_NULL(vec);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);

   /* One rank detects an invalid prefix before any rank opens its parts. */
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
   if (nprocs < 2)
   {
      return;
   }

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
   if (myid == 0)
   {
      cleanup_temp_files();
   }
   MPI_Barrier(MPI_COMM_WORLD);

   /* g_nparts=3 on 2 ranks: rank0 concatenates parts {0,1}, rank1 reads part {2}. */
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
      HYPRE_IJVector vec = NULL;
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
      for (HYPRE_Int i = 0; i < nlocal; i++)
      {
         indices[i] = ilower + i;
      }
      ASSERT_EQ(HYPRE_IJVectorGetValues(vec, nlocal, indices, values), 0);
      for (HYPRE_Int i = 0; i < nlocal; i++)
      {
         ASSERT_EQ_DOUBLE((double)values[i], 10.0 * (double)(indices[i] + 1), 1.0e-12);
      }
      HYPRE_IJVectorDestroy(vec);
   }
   if (myid == 0)
   {
      cleanup_temp_files();
   }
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
      RUN_TEST(test_vector_source_rejects_failed_and_changed_parts);
      RUN_TEST(test_vector_source_empty_part_and_communicator);

      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_success);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_invalid_coef_dtype);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_zero_nrows_success);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_multipart_single_rank);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_multipart_mixed_float_double);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_missing_file);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_invalid_part_count);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_bad_header);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_float_coefficients);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_oversized_row_header);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_float_truncated_payload);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_double_truncated_payload);
#if defined(HYPRE_USING_GPU)
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_short_header_device_path);
      RUN_TEST(test_hypredrv_IJVectorReadMultipartBinary_device_invalid_coef_zero_rows);
#endif
      RUN_TEST(test_IntArrayParRead_ascii);
   }
   MPI_Barrier(MPI_COMM_WORLD);

   RUN_TEST(test_mpi_gnparts_lt_nprocs);
   RUN_TEST(test_mpi_two_ranks_multipart);

   TEST_HYPRE_FINALIZE();
   MPI_Finalize();
   return 0;
}
