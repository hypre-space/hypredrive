/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif
#include "internal/containers.h"
#include "internal/utils.h"
#include "test_helpers.h"

static void
test_string_transforms(void)
{
   static const struct
   {
      const char *in;
      const char *want;
   } lower_cases[] = {
      {"HELLO WORLD", "hello world"},
      {"MiXeD CaSe", "mixed case"},
      {"lowercase", "lowercase"},
      {"", ""},
      {"HELLO123_WORLD!@#", "hello123_world!@#"},
   };
   for (size_t i = 0; i < sizeof(lower_cases) / sizeof(lower_cases[0]); i++)
   {
      char *str = strdup(lower_cases[i].in);
      ASSERT_STREQ(hypredrv_StrToLowerCase(str), lower_cases[i].want);
      free(str);
   }

   static const struct
   {
      const char *in;
      const char *want;
   } trim_cases[] = {
      {"  test  ", "  test"},
      {"  test", "  test"},
      {"no spaces", "no spaces"},
      {"", ""},
      {"     ", ""},
   };
   for (size_t i = 0; i < sizeof(trim_cases) / sizeof(trim_cases[0]); i++)
   {
      char *str = strdup(trim_cases[i].in);
      hypredrv_StrTrim(str);
      ASSERT_STREQ(str, trim_cases[i].want);
      free(str);
   }
   ASSERT_NULL(hypredrv_StrTrim(NULL));

   hypredrv_TrimTrailingWhitespace(NULL);
   char trailing[] = "prefix\t \n";
   hypredrv_TrimTrailingWhitespace(trailing);
   ASSERT_STREQ(trailing, "prefix");

   hypredrv_NormalizeWhitespace(NULL);
   char norm[] = "  hello   world  ";
   hypredrv_NormalizeWhitespace(norm);
   ASSERT_STREQ(norm, "hello world");
}

static void
test_numeric_and_range_helpers(void)
{
   static const struct
   {
      int value;
      int digits;
   } digit_cases[] = {
      {0, 0}, {1, 1}, {9, 1}, {10, 2}, {99, 2}, {100, 3}, {999, 3},
      {9999, 4}, {1000000, 7}, {9999999, 7},
   };
   for (size_t i = 0; i < sizeof(digit_cases) / sizeof(digit_cases[0]); i++)
   {
      ASSERT_EQ(hypredrv_ComputeNumberOfDigits(digit_cases[i].value),
                digit_cases[i].digits);
   }

   const uint64_t expected_first[6] = {0, 3, 6, 9, 12, 14};
   const uint64_t expected_count[6] = {3, 3, 3, 3, 2, 2};
   uint64_t       cursor            = 0;
   for (int rank = 0; rank < 6; rank++)
   {
      uint64_t first = 0, count = 0;
      hypredrv_MultipartRange(16, 6, rank, &first, &count);
      ASSERT_EQ_SIZE(first, expected_first[rank]);
      ASSERT_EQ_SIZE(count, expected_count[rank]);
      ASSERT_EQ_SIZE(first, cursor);
      cursor += count;
   }
   ASSERT_EQ_SIZE(cursor, 16);
}

static void
test_filename_and_path_helpers(void)
{
   static const struct
   {
      const char *full;
      const char *dir;
      const char *base;
   } split_cases[] = {
      {"/path/to/file.txt", "/path/to", "file.txt"},
      {"file.txt", ".", "file.txt"},
      {"/file.txt", "/", "file.txt"},
   };
   for (size_t i = 0; i < sizeof(split_cases) / sizeof(split_cases[0]); i++)
   {
      char *dirname = NULL, *basename = NULL;
      hypredrv_SplitFilename(split_cases[i].full, &dirname, &basename);
      ASSERT_STREQ(dirname, split_cases[i].dir);
      ASSERT_STREQ(basename, split_cases[i].base);
      free(dirname);
      free(basename);
   }

   ASSERT_TRUE(hypredrv_PathIsUnderRoot("/file.txt", "/"));
   ASSERT_FALSE(hypredrv_PathIsUnderRoot("relative.txt", "/"));
   ASSERT_FALSE(hypredrv_PathIsUnderRoot("/root-other/file", "/root"));

   static const struct
   {
      const char *dir;
      const char *base;
      const char *want;
   } combine_cases[] = {
      {"/path/to", "file.txt", "/path/to/file.txt"},
      {"/path/to/", "file.txt", "/path/to/file.txt"},
      {"", "file.txt", "file.txt"},
   };
   for (size_t i = 0; i < sizeof(combine_cases) / sizeof(combine_cases[0]); i++)
   {
      char *filename = NULL;
      hypredrv_CombineFilename(combine_cases[i].dir, combine_cases[i].base, &filename);
      ASSERT_STREQ(filename, combine_cases[i].want);
      free(filename);
   }
}

static void
test_IsYAMLFilename(void)
{
   static const struct
   {
      const char *path;
      bool        valid;
   } cases[] = {
      {"file.yml", true},
      {"file.yaml", true},
      {"path/to/file.yml", true},
      {"path/to/file.yaml", true},
      {"file.txt", false},
      {"file.c", false},
      {"file", false},
      {"path/to/file", false},
      {"", false},
      {".hidden", false},
      {".gitignore", false},
      {"file name.yml", false},
      {"file name.yaml", false},
      {"path/to/file name.yml", false},
   };
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      ASSERT_EQ(hypredrv_IsYAMLFilename(cases[i].path), cases[i].valid);
   }
}

static void
create_mock_file(const char *path, const char *content)
{
   FILE *fp = fopen(path, "wb");
   ASSERT_NOT_NULL(fp);
   if (content) fputs(content, fp);
   fclose(fp);
   add_temp_file(path);
}

static void
test_partition_and_binary_data_helpers(void)
{
   create_mock_file("test_data.00000.bin", "binary data");
   ASSERT_EQ(hypredrv_CheckBinaryDataExists("test_data"), 1);
   cleanup_temp_files();

   create_mock_file("test_part.00000.bin", NULL);
   create_mock_file("test_part.00001.bin", NULL);
   ASSERT_EQ(hypredrv_CountNumberOfPartitions("test_part"), 2);
   cleanup_temp_files();

   create_mock_file("test_part.00000", NULL);
   create_mock_file("test_part.00001", NULL);
   create_mock_file("test_part.00002", NULL);
   ASSERT_EQ(hypredrv_CountNumberOfPartitions("test_part"), 3);
   cleanup_temp_files();

   ASSERT_EQ(hypredrv_CountNumberOfPartitions("nonexistent"), 0);
   ASSERT_EQ(hypredrv_CountNumberOfPartitions(NULL), 0);

   char overlong[MAX_FILENAME_LENGTH];
   memset(overlong, 'x', sizeof(overlong) - 1);
   overlong[sizeof(overlong) - 1] = '\0';
   ASSERT_EQ(hypredrv_CheckBinaryDataExists(overlong), 0);
   ASSERT_EQ(hypredrv_CountNumberOfPartitions(overlong), 0);
}

int
main(void)
{
   RUN_TEST(test_string_transforms);
   RUN_TEST(test_numeric_and_range_helpers);
   RUN_TEST(test_filename_and_path_helpers);
   RUN_TEST(test_IsYAMLFilename);
   RUN_TEST(test_partition_and_binary_data_helpers);

   cleanup_temp_files();
   return 0;
}
