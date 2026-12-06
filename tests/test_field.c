/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <stdlib.h>
#include <string.h>

#include "internal/containers.h"
#include "internal/field.h"
#include "internal/yaml.h"
#include "test_helpers.h"

static YAMLnode *
make_node(const char *value)
{
   YAMLnode *node   = hypredrv_YAMLnodeCreate("dummy", "", 0);
   node->mapped_val = strdup(value);
   return node;
}

typedef struct
{
   long long wide_int;
   long long wide_nonneg;
} WideFields;

static void
test_FieldType_integers_and_wide_offset_map(void)
{
   int       target = 0;
   YAMLnode *node   = make_node("42");
   hypredrv_FieldTypeIntSet(&target, node);
   ASSERT_EQ(target, 42);
   hypredrv_YAMLnodeDestroy(node);

   const char *bad_ints[] = {"", "12x", "1.25", "2147483648", "-2147483649"};
   for (size_t i = 0; i < sizeof(bad_ints) / sizeof(bad_ints[0]); i++)
   {
      int value = 17;
      node      = make_node(bad_ints[i]);
      hypredrv_ErrorStateReset();
      hypredrv_FieldTypeIntSet(&value, node);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
      ASSERT_EQ(value, 17);
      hypredrv_YAMLnodeDestroy(node);
   }

   /* Non-negative and positive integer bounds */
   const struct
   {
      void       (*setter)(void *, YAMLnode *);
      const char  *ok_val;
      int          ok_expected;
      const char  *bad_vals[3];
   } bounded[] = {
      {hypredrv_FieldTypeNonNegIntSet, "0", 0, {"-1", "-4", "abc"}},
      {hypredrv_FieldTypePositiveIntSet, "1", 1, {"0", "-3", ""}},
   };
   for (size_t b = 0; b < sizeof(bounded) / sizeof(bounded[0]); b++)
   {
      int value = 17;
      node      = make_node(bounded[b].ok_val);
      hypredrv_ErrorStateReset();
      bounded[b].setter(&value, node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(value, bounded[b].ok_expected);
      hypredrv_YAMLnodeDestroy(node);

      for (size_t i = 0; i < 3; i++)
      {
         value = 17;
         node  = make_node(bounded[b].bad_vals[i]);
         hypredrv_ErrorStateReset();
         bounded[b].setter(&value, node);
         ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
         ASSERT_EQ(value, 17);
         hypredrv_YAMLnodeDestroy(node);
      }
   }

   /* Integer setters via FieldOffsetMapSet must overwrite wide members cleanly
    * and leave members untouched on rejected input. */
   const FieldOffsetMap map[] = {
      FIELD_OFFSET_MAP_ENTRY(WideFields, wide_int, hypredrv_FieldTypeIntSet),
      FIELD_OFFSET_MAP_ENTRY(WideFields, wide_int, hypredrv_FieldTypeNonNegIntSet),
      FIELD_OFFSET_MAP_ENTRY(WideFields, wide_int, hypredrv_FieldTypePositiveIntSet),
   };
   const char *rejected[] = {"2147483648", "-1", "0"};
   long long   previous   = (long long)UINT_MAX + 4;
   YAMLnode   *three      = make_node("3");
   YAMLnode   *bad        = make_node("invalid");
   for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); i++)
   {
      WideFields fields = {previous, -1};
      hypredrv_ErrorStateReset();
      hypredrv_ErrorCodeSet(ERROR_MISSING_SOLVER);
      hypredrv_FieldOffsetMapSet(&map[i], &fields, three);
      ASSERT_TRUE(fields.wide_int == 3);
      ASSERT_TRUE(fields.wide_nonneg == -1);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_SOLVER);

      fields.wide_int = previous;
      hypredrv_ErrorStateReset();
      hypredrv_FieldOffsetMapSet(&map[i], &fields, bad);
      ASSERT_TRUE(fields.wide_int == previous);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);

      YAMLnode *out_of_range = make_node(rejected[i]);
      hypredrv_ErrorStateReset();
      hypredrv_FieldOffsetMapSet(&map[i], &fields, out_of_range);
      ASSERT_TRUE(fields.wide_int == previous);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
      hypredrv_YAMLnodeDestroy(out_of_range);
   }
   hypredrv_ErrorStateReset();
   hypredrv_YAMLnodeDestroy(three);
   hypredrv_YAMLnodeDestroy(bad);
}

static void
test_FieldType_real_and_width(void)
{
   double    target = 0.0;
   YAMLnode *node   = make_node("3.1415");
   hypredrv_FieldTypeDoubleSet(&target, node);
   ASSERT_EQ_DOUBLE(target, 3.1415, 1e-12);
   hypredrv_YAMLnodeDestroy(node);

   const char *nonfinite[] = {"1e309", "1e-400", "nan", "inf", "-inf"};
   for (size_t i = 0; i < sizeof(nonfinite) / sizeof(nonfinite[0]); i++)
   {
      target = 17.0;
      node   = make_node(nonfinite[i]);
      hypredrv_ErrorCodeResetAll();
      hypredrv_FieldTypeDoubleSet(&target, node);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
      ASSERT_EQ_DOUBLE(target, 17.0, 0.0);
      hypredrv_YAMLnodeDestroy(node);
   }

   typedef struct
   {
      float       value;
      int         guard;
      long double wide;
   } Fields;
   Fields               fields = {0, 1234, 0};
   const FieldOffsetMap map[]  = {
      FIELD_OFFSET_MAP_ENTRY(Fields, value, hypredrv_FieldTypeDoubleSet),
      FIELD_OFFSET_MAP_ENTRY(Fields, wide, hypredrv_FieldTypeDoubleSet),
   };
   node = make_node("1.25");
   hypredrv_FieldOffsetMapSet(&map[0], &fields, node);
   hypredrv_FieldOffsetMapSet(&map[1], &fields, node);
   ASSERT_TRUE(fields.value == 1.25f && fields.wide == 1.25L);
   ASSERT_EQ(fields.guard, 1234);
   hypredrv_YAMLnodeDestroy(node);
#if LDBL_MAX_EXP > DBL_MAX_EXP
   node = make_node("1e400");
   hypredrv_FieldOffsetMapSet(&map[1], &fields, node);
   ASSERT_EQ(fields.wide, 1e400L);
   hypredrv_YAMLnodeDestroy(node);
#endif
   node = make_node("1e100");
   hypredrv_FieldOffsetMapSet(&map[0], &fields, node);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_TRUE(fields.value == 1.25f);
   ASSERT_EQ(fields.guard, 1234);
   hypredrv_YAMLnodeDestroy(node);
   hypredrv_ErrorStateReset();
}

static void
test_FieldType_char_string_and_noop(void)
{
   char      ch   = 0;
   YAMLnode *node = make_node("Z");
   hypredrv_FieldTypeCharSet(&ch, node);
   ASSERT_EQ(ch, 'Z');
   hypredrv_YAMLnodeDestroy(node);

   char buffer[MAX_FILENAME_LENGTH];
   node = make_node("output.txt");
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldTypeStringSet(buffer, node);
   ASSERT_STREQ(buffer, "output.txt");
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(node);

   /* Unmapped node produces empty string */
   node = hypredrv_YAMLnodeCreate("key", "ignored", 0);
   free(node->mapped_val);
   node->mapped_val = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldTypeStringSet(buffer, node);
   ASSERT_STREQ(buffer, "");
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(node);

   /* Overlong string rejected */
   char *big = (char *)malloc((size_t)MAX_FILENAME_LENGTH + 32);
   ASSERT_NOT_NULL(big);
   memset(big, 'x', (size_t)MAX_FILENAME_LENGTH + 31);
   big[MAX_FILENAME_LENGTH + 31] = '\0';
   node                          = make_node(big);
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldTypeStringSet(buffer, node);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
   ASSERT_STREQ(buffer, "");
   hypredrv_YAMLnodeDestroy(node);
   free(big);

   int x = 42;
   node  = make_node("x");
   hypredrv_FieldTypeNoopSet(&x, node);
   ASSERT_EQ(x, 42);
   hypredrv_YAMLnodeDestroy(node);
   hypredrv_ErrorStateReset();
}

static void
test_FieldType_arrays(void)
{
   StackIntArray stack = STACK_INTARRAY_CREATE();
   YAMLnode     *node  = make_node("10, 20, 30");
   hypredrv_FieldTypeStackIntArraySet(&stack, node);
   ASSERT_EQ(stack.size, 3);
   ASSERT_EQ(stack.data[0], 10);
   ASSERT_EQ(stack.data[2], 30);
   hypredrv_YAMLnodeDestroy(node);

   /* Preserves existing array on error, replaces on valid input, and supports fresh NULL */
   IntArray    *integers = hypredrv_IntArrayCreate(1);
   DoubleArray *doubles  = hypredrv_DoubleArrayCreate(1);
   ASSERT_NOT_NULL(integers);
   ASSERT_NOT_NULL(doubles);
   integers->data[0]         = 17;
   doubles->data[0]          = 17.0;
   IntArray    *old_integers = integers;
   DoubleArray *old_doubles  = doubles;
   YAMLnode    *bad          = make_node("1, invalid");
   hypredrv_ErrorStateReset();
   hypredrv_FieldTypeIntArraySet(&integers, bad);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   ASSERT_PTR_EQ(integers, old_integers);
   ASSERT_EQ_SIZE(integers->size, 1);
   ASSERT_EQ(integers->data[0], 17);
   hypredrv_ErrorStateReset();
   hypredrv_FieldTypeDoubleArraySet(&doubles, bad);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   ASSERT_PTR_EQ(doubles, old_doubles);
   ASSERT_EQ_SIZE(doubles->size, 1);
   ASSERT_EQ_DOUBLE(doubles->data[0], 17.0, 0.0);
   hypredrv_YAMLnodeDestroy(bad);

   YAMLnode *valid = make_node("0.5, 1.0, 2.5");
   hypredrv_ErrorStateReset();
   hypredrv_FieldTypeDoubleArraySet(&doubles, valid);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(doubles->size, 3);
   ASSERT_EQ_DOUBLE(doubles->data[0], 0.5, 1e-12);
   ASSERT_EQ_DOUBLE(doubles->data[2], 2.5, 1e-12);
   hypredrv_YAMLnodeDestroy(valid);

   valid = make_node("1, 2, 3, 4");
   hypredrv_FieldTypeIntArraySet(&integers, valid);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(integers->size, 4);
   ASSERT_EQ(integers->data[0], 1);
   ASSERT_EQ(integers->data[3], 4);
   hypredrv_IntArrayDestroy(&integers);
   hypredrv_DoubleArrayDestroy(&doubles);

   /* Also verify fresh NULL output pointers */
   hypredrv_FieldTypeIntArraySet(&integers, valid);
   ASSERT_NOT_NULL(integers);
   ASSERT_EQ_SIZE(integers->size, 4);
   hypredrv_IntArrayDestroy(&integers);
   hypredrv_FieldTypeDoubleArraySet(&doubles, valid);
   ASSERT_NOT_NULL(doubles);
   ASSERT_EQ_SIZE(doubles->size, 4);
   hypredrv_DoubleArrayDestroy(&doubles);
   hypredrv_YAMLnodeDestroy(valid);
}

int
main(void)
{
   RUN_TEST(test_FieldType_integers_and_wide_offset_map);
   RUN_TEST(test_FieldType_real_and_width);
   RUN_TEST(test_FieldType_char_string_and_noop);
   RUN_TEST(test_FieldType_arrays);
   return 0;
}
