/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mpi.h>

#include "internal/containers.h"
#include "internal/error.h"
#include "test_helpers.h"

static void
test_StrArray_and_StrIntMapArray(void)
{
   const char *strs[] = {"one", "two", "three"};
   StrArray    arr    = STR_ARRAY_CREATE(strs);
   ASSERT_TRUE(hypredrv_StrArrayEntryExists(arr, "one"));
   ASSERT_TRUE(hypredrv_StrArrayEntryExists(arr, "three"));
   ASSERT_FALSE(hypredrv_StrArrayEntryExists(arr, "four"));
   ASSERT_FALSE(hypredrv_StrArrayEntryExists(arr, ""));

   char *joined = hypredrv_StrArrayToString(arr);
   ASSERT_NOT_NULL(joined);
   ASSERT_STREQ(joined, "one, two, three");
   free(joined);
   ASSERT_NULL(hypredrv_StrArrayToString(STR_ARRAY_VOID()));

   const char *gaps[] = {NULL, "", "one", NULL, "two"};
   joined             = hypredrv_StrArrayToString(STR_ARRAY_CREATE(gaps));
   ASSERT_STREQ(joined, "one, two");
   free(joined);

   static const StrIntMap sparse[] = {{NULL, 1}, {"a", 2}, {NULL, 2}, {"", 2}, {"b", 2}};
   joined = hypredrv_StrIntMapArrayDomainToString(STR_INT_MAP_ARRAY_CREATE(sparse));
   ASSERT_STREQ(joined, "a/b (2)");
   free(joined);

   StrIntMapArray onoff = STR_INT_MAP_ARRAY_CREATE_ON_OFF();
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(onoff, "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(onoff, "off", NULL));
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(onoff, "invalid", NULL));
   ASSERT_MAP_VALUE(onoff, "on", 1);
   ASSERT_MAP_VALUE(onoff, "off", 0);
   ASSERT_MAP_VALUE(onoff, "1", 1);
   ASSERT_MAP_VALUE(onoff, " +01 \t", 1);
   int         value     = 17;
   const char *invalid[] = {NULL,
                            "",
                            "invalid",
                            "2",
                            "1junk",
                            "1.0",
                            "999999999999999999999",
                            "-999999999999999999999"};
   for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++)
   {
      ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(onoff, invalid[i], &value));
      ASSERT_EQ(value, 17);
   }
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(STR_INT_MAP_ARRAY_VOID(), "on", &value));
   ASSERT_EQ(value, 17);

   /* Empty-string key, alias grouping, and no-printable domain */
   static const StrIntMap alias_map[] = {
      {"", -1}, {"none", -1}, {"single", 7}, {"jacobi", 7}};
   StrIntMapArray alias_arr = STR_INT_MAP_ARRAY_CREATE(alias_map);
   ASSERT_MAP_VALUE(alias_arr, "", -1);
   ASSERT_MAP_VALUE(alias_arr, "none", -1);
   ASSERT_MAP_VALUE(alias_arr, " -1 ", -1);
   ASSERT_MAP_VALUE(alias_arr, "jacobi", 7);
   ASSERT_MAP_VALUE(alias_arr, "7", 7);

   char *domain = hypredrv_StrIntMapArrayDomainToString(alias_arr);
   ASSERT_NOT_NULL(domain);
   ASSERT_STREQ(domain, "none (-1), single/jacobi (7)");
   free(domain);

   static const StrIntMap empty_only[] = {{"", -1}};
   ASSERT_NULL(
      hypredrv_StrIntMapArrayDomainToString(STR_INT_MAP_ARRAY_CREATE(empty_only)));
   ASSERT_NULL(hypredrv_StrIntMapArrayDomainToString(STR_INT_MAP_ARRAY_VOID()));

   /* INT_MIN / INT_MAX values preserve pre-existing error codes */
   static const StrIntMap bounds[] = {{"minimum", INT_MIN}, {"maximum", INT_MAX}};
   StrIntMapArray         bmap     = STR_INT_MAP_ARRAY_CREATE(bounds);
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(bmap, "minimum", NULL));
   ASSERT_MAP_VALUE(bmap, "minimum", INT_MIN);
   ASSERT_MAP_VALUE(bmap, "maximum", INT_MAX);
   char min_str[32], max_str[32];
   snprintf(min_str, sizeof(min_str), "%d", INT_MIN);
   snprintf(max_str, sizeof(max_str), "%d", INT_MAX);
   ASSERT_MAP_VALUE(bmap, min_str, INT_MIN);
   ASSERT_MAP_VALUE(bmap, max_str, INT_MAX);
   hypredrv_ErrorCodeSet(ERROR_MISSING_KEY);
   ASSERT_MAP_VALUE(bmap, "minimum", INT_MIN);
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(bmap, "invalid", &value));
   ASSERT_EQ(value, 17);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_KEY);
   hypredrv_ErrorStateReset();
}

static void
test_numeric_and_stack_arrays(void)
{
   /* StackIntArray basic, single, empty, and capacity overflow */
   StackIntArray sarr = STACK_INTARRAY_CREATE();
   ASSERT_EQ(sarr.size, 0);
   hypredrv_StrToStackIntArray("1,2,3", &sarr);
   ASSERT_EQ(sarr.size, 3);
   ASSERT_EQ(sarr.data[0], 1);
   ASSERT_EQ(sarr.data[2], 3);
   hypredrv_StrToStackIntArray("42", &sarr);
   ASSERT_EQ(sarr.size, 1);
   ASSERT_EQ(sarr.data[0], 42);
   hypredrv_StrToStackIntArray("", &sarr);
   ASSERT_EQ(sarr.size, 0);

   char text[2 * MAX_STACK_ARRAY_LENGTH + 3];
   for (size_t i = 0; i < MAX_STACK_ARRAY_LENGTH + 1; i++)
   {
      text[2 * i]     = '1';
      text[2 * i + 1] = ',';
   }
   text[2 * MAX_STACK_ARRAY_LENGTH] = '\0';
   hypredrv_ErrorStateReset();
   hypredrv_StrToStackIntArray(text, &sarr);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(sarr.size, MAX_STACK_ARRAY_LENGTH);
   text[2 * MAX_STACK_ARRAY_LENGTH]     = '2';
   text[2 * MAX_STACK_ARRAY_LENGTH + 1] = '\0';
   hypredrv_StrToStackIntArray(text, &sarr);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   ASSERT_EQ_SIZE(sarr.size, MAX_STACK_ARRAY_LENGTH);
   hypredrv_ErrorStateReset();

   /* IntArray & DoubleArray valid parsing and empty inputs */
   IntArray    *integers = NULL;
   DoubleArray *doubles  = NULL;
   char         bounds[128];
   snprintf(bounds, sizeof(bounds), "[%d, 0, %d]", INT_MIN, INT_MAX);
   hypredrv_StrToIntArray(bounds, &integers);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(integers);
   ASSERT_EQ_SIZE(integers->size, 3);
   ASSERT_EQ(integers->data[0], INT_MIN);
   ASSERT_EQ(integers->data[2], INT_MAX);
   hypredrv_IntArrayDestroy(&integers);
   ASSERT_NULL(integers);

   hypredrv_StrToDoubleArray("[1.25,\t-2e3,\n0]", &doubles);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(doubles->size, 3);
   ASSERT_EQ_DOUBLE(doubles->data[0], 1.25, 0.0);
   ASSERT_EQ_DOUBLE(doubles->data[1], -2000.0, 0.0);
   hypredrv_DoubleArrayDestroy(&doubles);

   hypredrv_StrToIntArray("[]", &integers);
   hypredrv_StrToDoubleArray("", &doubles);
   ASSERT_EQ_SIZE(integers->size, 0);
   ASSERT_EQ_SIZE(doubles->size, 0);
   hypredrv_IntArrayDestroy(&integers);
   hypredrv_DoubleArrayDestroy(&doubles);

   /* Invalid entries rejected cleanly */
   const char *bad_ints[]    = {"1, nope",     "2x",
                                "1.5",         "2147483648",
                                "-2147483649", "99999999999999999999999999999"};
   const char *bad_doubles[] = {"1, nope", "2x", "nan", "inf", "-inf", "1e309", "1e-400"};
   for (size_t i = 0; i < sizeof(bad_ints) / sizeof(bad_ints[0]); i++)
   {
      IntArray     *array = NULL;
      StackIntArray stack = {.data = {42}, .size = 1};
      hypredrv_ErrorStateReset();
      hypredrv_StrToIntArray(bad_ints[i], &array);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
      ASSERT_NULL(array);
      hypredrv_ErrorStateReset();
      hypredrv_StrToStackIntArray(bad_ints[i], &stack);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
      ASSERT_EQ_SIZE(stack.size, 1);
      ASSERT_EQ(stack.data[0], 42);
   }
   for (size_t i = 0; i < sizeof(bad_doubles) / sizeof(bad_doubles[0]); i++)
   {
      DoubleArray *array = NULL;
      hypredrv_ErrorStateReset();
      hypredrv_StrToDoubleArray(bad_doubles[i], &array);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
      ASSERT_NULL(array);
   }

   /* IntArray create/zero/unique-small-range/WriteAsciiByRank fopen failure */
   IntArray *zero = hypredrv_IntArrayCreate(0);
   ASSERT_NOT_NULL(zero);
   ASSERT_EQ(zero->size, 0);
   hypredrv_IntArrayDestroy(&zero);

   const int small_data[] = {5, -2, 5, 3, -2, 3, 5, 4};
   hypredrv_ErrorStateReset();
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 8, small_data, &integers);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(integers->unique_size, 4);
   ASSERT_EQ(integers->unique_data[0], -2);
   ASSERT_EQ(integers->unique_data[3], 5);
   hypredrv_IntArrayDestroy(&integers);

   IntArray *one = hypredrv_IntArrayCreate(1);
   one->data[0]  = 42;
   hypredrv_ErrorStateReset();
   hypredrv_IntArrayWriteAsciiByRank(MPI_COMM_SELF, one,
                                     "/nonexistent_dir_hypredrive_zzzz/prefix");
   ASSERT_NE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND, 0);
   hypredrv_IntArrayDestroy(&one);
   hypredrv_ErrorStateReset();
}

/* NULL inputs, and array tokens too long for the stack buffer. */
static void
test_container_argument_guards(void)
{
   IntArray     *ints  = (IntArray *)&ints;
   DoubleArray  *dbls  = (DoubleArray *)&dbls;
   StackIntArray stack = {0};
   hypredrv_ErrorStateReset();
   hypredrv_StrToIntArray(NULL, &ints);
   ASSERT_NULL(ints);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   hypredrv_StrToDoubleArray(NULL, &dbls);
   ASSERT_NULL(dbls);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   hypredrv_StrToStackIntArray(NULL, &stack);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);

   char text[256];
   memset(text, '0', sizeof(text));
   memcpy(text + sizeof(text) - 2, "7", 2);
   hypredrv_ErrorStateReset();
   hypredrv_StrToIntArray(text, &ints);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(ints->size, 1);
   ASSERT_EQ(ints->data[0], 7);
   hypredrv_IntArrayDestroy(&ints);

   int found = 0;
   ASSERT_FALSE(hypredrv_IntArrayEntryExists(NULL, found));
   IntArray empty = {0};
   ASSERT_FALSE(hypredrv_IntArrayEntryExists(&empty, found));
   ASSERT_EQ(hypredrv_IntArrayWriteAsciiByRank(MPI_COMM_SELF, NULL, "unused"),
             ERROR_NONE);
   empty.size = 1;
   ASSERT_EQ(hypredrv_IntArrayWriteAsciiByRank(MPI_COMM_SELF, &empty, "unused"),
             ERROR_NONE);

   DofLabelMap *map = hypredrv_DofLabelMapCreate();
   hypredrv_DofLabelMapAdd(NULL, "u", 0);
   hypredrv_DofLabelMapAdd(map, NULL, 0);
   ASSERT_EQ_SIZE(map->size, 0);
   ASSERT_EQ(hypredrv_DofLabelMapLookup(NULL, "u"), -1);
   ASSERT_EQ(hypredrv_DofLabelMapLookup(map, NULL), -1);
   hypredrv_DofLabelMapDestroy(&map);
   hypredrv_DofLabelMapDestroy(&map);
   hypredrv_DofLabelMapDestroy(NULL);
}

static void
test_DofLabelMap(void)
{
   ASSERT_EQ(hypredrv_DofLabelMapLookup(NULL, "v_x"), -1);

   DofLabelMap *map = hypredrv_DofLabelMapCreate();
   ASSERT_NOT_NULL(map);
   ASSERT_EQ((int)map->size, 0);

   hypredrv_DofLabelMapAdd(map, "v_x", 0);
   hypredrv_DofLabelMapAdd(map, "v_y", 1);
   hypredrv_DofLabelMapAdd(map, "P", 2);
   ASSERT_EQ((int)map->size, 3);
   ASSERT_EQ(hypredrv_DofLabelMapLookup(map, "v_x"), 0);
   ASSERT_EQ(hypredrv_DofLabelMapLookup(map, "v_y"), 1);
   ASSERT_EQ(hypredrv_DofLabelMapLookup(map, "P"), 2);
   ASSERT_EQ(hypredrv_DofLabelMapLookup(map, "unknown"), -1);
   ASSERT_EQ(hypredrv_DofLabelMapLookup(map, ""), -1);

   char name[32];
   for (int i = 0; i < 20; i++)
   {
      snprintf(name, sizeof(name), "label_%d", i);
      hypredrv_DofLabelMapAdd(map, name, i + 10);
   }
   ASSERT_EQ((int)map->size, 23);
   for (int i = 0; i < 20; i++)
   {
      snprintf(name, sizeof(name), "label_%d", i);
      ASSERT_EQ(hypredrv_DofLabelMapLookup(map, name), i + 10);
   }

   hypredrv_DofLabelMapDestroy(&map);
   ASSERT_NULL(map);
}

static void
test_IntArray_distributed_labels(void)
{
   int rank, nprocs;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   const int  root_data[]  = {INT_MAX, 7, INT_MIN, 7};
   const int  other_data[] = {9, 7, INT_MAX};
   const int  expected[]   = {INT_MIN, 7, 9, INT_MAX};
   const int *data         = rank == 0 ? root_data : other_data;
   int        size         = rank == 0 ? 4 : 3;
   IntArray  *array        = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_IntArrayBuild(MPI_COMM_WORLD, size, data, &array);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(array);
   ASSERT_EQ_SIZE(array->size, size);
   ASSERT_EQ_SIZE(array->unique_size, 3);
   for (int i = 0; i < size; i++) ASSERT_EQ(array->data[i], data[i]);
   ASSERT_EQ_SIZE(array->g_unique_size, nprocs == 1 ? 3 : 4);
   ASSERT_EQ(array->g_unique_data[0], INT_MIN);
   ASSERT_EQ(array->g_unique_data[1], 7);
   ASSERT_EQ(array->g_unique_data[array->g_unique_size - 1], INT_MAX);
   if (nprocs > 1)
   {
      for (size_t i = 0; i < 4; i++) ASSERT_EQ(array->g_unique_data[i], expected[i]);
   }
   hypredrv_IntArrayDestroy(&array);

   for (int all_empty = 0; all_empty <= 1; all_empty++)
   {
      size = rank == 0 || all_empty ? 0 : 3;
      hypredrv_IntArrayBuild(MPI_COMM_WORLD, size, size ? other_data : NULL, &array);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(array);
      ASSERT_EQ_SIZE(array->unique_size, size);
      ASSERT_EQ_SIZE(array->g_unique_size, nprocs == 1 || all_empty ? 0 : 3);
      if (array->g_unique_size)
      {
         ASSERT_EQ(array->g_unique_data[0], 7);
         ASSERT_EQ(array->g_unique_data[1], 9);
         ASSERT_EQ(array->g_unique_data[2], INT_MAX);
      }
      hypredrv_IntArrayDestroy(&array);
   }
}

static void
test_IntArray_patterns_and_invalid_sizes(void)
{
   IntArray *array         = NULL;
   const int interleaved[] = {0, 1, 2, 0, 1, 2};
   const int contiguous[]  = {0, 0, 1, 1, 2, 2};
   hypredrv_ErrorStateReset();
   hypredrv_IntArrayBuildPattern(MPI_COMM_WORLD, 2, 3, true, &array);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(array->size, 6);
   for (int i = 0; i < 6; i++) ASSERT_EQ(array->data[i], interleaved[i]);
   hypredrv_IntArrayDestroy(&array);
   hypredrv_IntArrayBuildPattern(MPI_COMM_WORLD, 2, 3, false, &array);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(array->size, 6);
   for (int i = 0; i < 6; i++) ASSERT_EQ(array->data[i], contiguous[i]);
   hypredrv_IntArrayDestroy(&array);

   int rank, nprocs;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   int bad_rank = rank == nprocs - 1;
   hypredrv_IntArrayBuild(MPI_COMM_WORLD, bad_rank ? 1 : 0, NULL, &array);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   ASSERT_NULL(array);
   hypredrv_ErrorStateReset();
   hypredrv_IntArrayBuildPattern(MPI_COMM_WORLD, bad_rank ? -1 : 0, 2, false, &array);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   ASSERT_NULL(array);
   hypredrv_ErrorStateReset();
   hypredrv_IntArrayBuildPattern(MPI_COMM_WORLD, bad_rank ? INT_MAX : 0, 2, true, &array);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_OUT_OF_BOUNDS);
   ASSERT_NULL(array);
   hypredrv_ErrorStateReset();
   ASSERT_NULL(hypredrv_IntArrayCreate(SIZE_MAX));
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_ALLOCATION);
   hypredrv_ErrorStateReset();
   ASSERT_NULL(hypredrv_DoubleArrayCreate(SIZE_MAX));
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_ALLOCATION);
   hypredrv_ErrorStateReset();
}

static void
test_IntArray_partition_reads(void)
{
   int rank, nprocs;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   char directory[128];
   test_scratch_path(directory, sizeof(directory), "hypredrv-containers-XXXXXX");
   if (rank == 0) ASSERT_NOT_NULL(hypredrv_Mkdtemp(directory));
   MPI_Bcast(directory, sizeof(directory), MPI_CHAR, 0, MPI_COMM_WORLD);
   char prefix[160], filename[192];
   snprintf(prefix, sizeof(prefix), "%s/dofmap", directory);
   for (int binary = 0; binary <= 1; binary++)
   {
      snprintf(filename, sizeof(filename), "%s.%05d%s", prefix, rank,
               binary ? ".bin" : "");
      for (int invalid = 0; invalid <= 2; invalid++)
      {
         FILE *fp = fopen(filename, binary ? "wb" : "w");
         ASSERT_NOT_NULL(fp);
         size_t count   = invalid == 2 && rank == nprocs - 1 ? SIZE_MAX : 3;
         size_t written = invalid && rank == nprocs - 1 ? 2 : 3;
         int    data[]  = {rank, rank, rank};
         if (binary)
         {
            ASSERT_EQ_SIZE(fwrite(&count, sizeof(count), 1, fp), 1);
            ASSERT_EQ_SIZE(fwrite(data, sizeof(int), written, fp), written);
         }
         else
         {
            fprintf(fp, "%zu\n", count);
            for (size_t i = 0; i < written; i++) fprintf(fp, "%d\n", data[i]);
         }
         ASSERT_EQ(fclose(fp), 0);
         MPI_Barrier(MPI_COMM_WORLD);
         IntArray *array = NULL;
         hypredrv_ErrorStateReset();
         hypredrv_IntArrayParRead(MPI_COMM_WORLD, prefix, &array);
         if (invalid)
         {
            ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_FILE_UNEXPECTED_ENTRY);
            ASSERT_NULL(array);
         }
         else
         {
            ASSERT_FALSE(hypredrv_ErrorCodeActive());
            ASSERT_NOT_NULL(array);
            ASSERT_EQ_SIZE(array->size, 3);
            for (size_t i = 0; i < 3; i++) ASSERT_EQ(array->data[i], rank);
            ASSERT_EQ_SIZE(array->unique_size, 1);
            ASSERT_EQ(array->unique_data[0], rank);
            ASSERT_EQ_SIZE(array->g_unique_size, nprocs);
            for (int i = 0; i < nprocs; i++) ASSERT_EQ(array->g_unique_data[i], i);
            hypredrv_IntArrayDestroy(&array);
         }
         MPI_Barrier(MPI_COMM_WORLD);
      }
      ASSERT_EQ(unlink(filename), 0);
      MPI_Barrier(MPI_COMM_WORLD);
   }
   if (rank == 0) ASSERT_EQ(rmdir(directory), 0);
   hypredrv_ErrorStateReset();

   /* Overlong output prefixes must fail rather than truncate the rank suffix. */
   IntArray *small = hypredrv_IntArrayCreate(1);
   ASSERT_NOT_NULL(small);
   small->data[0] = 0;
   char long_prefix[MAX_FILENAME_LENGTH];
   memset(long_prefix, 'a', sizeof(long_prefix) - 1);
   long_prefix[sizeof(long_prefix) - 1] = '\0';
   ASSERT_EQ_U32(hypredrv_IntArrayWriteAsciiByRank(MPI_COMM_WORLD, small, long_prefix),
                 ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   hypredrv_IntArrayDestroy(&small);
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   if (rank == 0)
   {
      RUN_TEST(test_container_argument_guards);
      RUN_TEST(test_DofLabelMap);
      RUN_TEST(test_StrArray_and_StrIntMapArray);
      RUN_TEST(test_numeric_and_stack_arrays);
   }
   MPI_Barrier(MPI_COMM_WORLD);

   RUN_TEST(test_IntArray_distributed_labels);
   RUN_TEST(test_IntArray_partition_reads);
   RUN_TEST(test_IntArray_patterns_and_invalid_sizes);

   MPI_Finalize();
   return 0;
}
