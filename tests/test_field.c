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
#include "internal/gen_macros.h"
#include "internal/yaml.h"
#include "test_helpers.h"

static YAMLnode *
make_node(const char *value)
{
   YAMLnode *node   = hypredrv_YAMLnodeCreate("dummy", "", 0);
   node->mapped_val = strdup(value);
   return node;
}

static void
assign(FieldKind kind, FieldCheck check, void *field, size_t size, YAMLnode *node)
{
   const FieldDesc desc = {.name = "dummy", .size = size, .kind = kind, .check = check};
   hypredrv_FieldAssign(&desc, field, node);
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
   assign(FIELD_INT, FIELD_ANY, &target, sizeof(target), node);
   ASSERT_EQ(target, 42);
   hypredrv_YAMLnodeDestroy(node);

   const char *bad_ints[] = {"", "12x", "1.25", "2147483648", "-2147483649"};
   for (size_t i = 0; i < sizeof(bad_ints) / sizeof(bad_ints[0]); i++)
   {
      int value = 17;
      node      = make_node(bad_ints[i]);
      hypredrv_ErrorStateReset();
      assign(FIELD_INT, FIELD_ANY, &value, sizeof(value), node);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
      ASSERT_EQ(value, 17);
      hypredrv_YAMLnodeDestroy(node);
   }

   /* Non-negative and positive integer bounds */
   const struct
   {
      FieldCheck  check;
      const char *ok_val;
      int         ok_expected;
      const char *bad_vals[3];
   } bounded[] = {
      {FIELD_GE0, "0", 0, {"-1", "-4", "abc"}},
      {FIELD_GT0, "1", 1, {"0", "-3", ""}},
   };
   for (size_t b = 0; b < sizeof(bounded) / sizeof(bounded[0]); b++)
   {
      int value = 17;
      node      = make_node(bounded[b].ok_val);
      hypredrv_ErrorStateReset();
      assign(FIELD_INT, bounded[b].check, &value, sizeof(value), node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(value, bounded[b].ok_expected);
      hypredrv_YAMLnodeDestroy(node);

      for (size_t i = 0; i < 3; i++)
      {
         value = 17;
         node  = make_node(bounded[b].bad_vals[i]);
         hypredrv_ErrorStateReset();
         assign(FIELD_INT, bounded[b].check, &value, sizeof(value), node);
         ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
         ASSERT_EQ(value, 17);
         hypredrv_YAMLnodeDestroy(node);
      }
   }

   /* Integer assignment must overwrite wide members cleanly and leave members
    * untouched on rejected input. */
   const FieldDesc map[] = {
      {.name   = "wide_int",
       .offset = offsetof(WideFields, wide_int),
       .size   = sizeof(long long),
       .kind   = FIELD_INT},
      {.name   = "wide_int",
       .offset = offsetof(WideFields, wide_int),
       .size   = sizeof(long long),
       .kind   = FIELD_INT,
       .check  = FIELD_GE0},
      {.name   = "wide_int",
       .offset = offsetof(WideFields, wide_int),
       .size   = sizeof(long long),
       .kind   = FIELD_INT,
       .check  = FIELD_GT0},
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
      hypredrv_FieldAssign(&map[i], &fields, three);
      ASSERT_TRUE(fields.wide_int == 3);
      ASSERT_TRUE(fields.wide_nonneg == -1);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_SOLVER);

      fields.wide_int = previous;
      hypredrv_ErrorStateReset();
      hypredrv_FieldAssign(&map[i], &fields, bad);
      ASSERT_TRUE(fields.wide_int == previous);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);

      YAMLnode *out_of_range = make_node(rejected[i]);
      hypredrv_ErrorStateReset();
      hypredrv_FieldAssign(&map[i], &fields, out_of_range);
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
   assign(FIELD_REAL, FIELD_ANY, &target, sizeof(target), node);
   ASSERT_EQ_DOUBLE(target, 3.1415, 1e-12);
   hypredrv_YAMLnodeDestroy(node);

   const char *nonfinite[] = {"1e309", "1e-400", "nan", "inf", "-inf"};
   for (size_t i = 0; i < sizeof(nonfinite) / sizeof(nonfinite[0]); i++)
   {
      target = 17.0;
      node   = make_node(nonfinite[i]);
      hypredrv_ErrorCodeResetAll();
      assign(FIELD_REAL, FIELD_ANY, &target, sizeof(target), node);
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
   Fields                 fields = {0, 1234, 0};
   static const FieldDesc map[]  = {
      {.name   = "value",
        .offset = offsetof(Fields, value),
        .size   = sizeof(fields.value),
        .kind   = FIELD_REAL,
        .r      = 0.5},
      {.name   = "wide",
        .offset = offsetof(Fields, wide),
        .size   = sizeof(fields.wide),
        .kind   = FIELD_REAL,
        .r      = 0.25},
   };
   node = make_node("1.25");
   hypredrv_FieldAssign(&map[0], &fields, node);
   hypredrv_FieldAssign(&map[1], &fields, node);
   ASSERT_TRUE(fields.value == 1.25f && fields.wide == 1.25L);
   ASSERT_EQ(fields.guard, 1234);
   hypredrv_YAMLnodeDestroy(node);
#if LDBL_MAX_EXP > DBL_MAX_EXP
   node = make_node("1e400");
   hypredrv_FieldAssign(&map[1], &fields, node);
   ASSERT_EQ(fields.wide, 1e400L);
   hypredrv_YAMLnodeDestroy(node);
#endif
   node = make_node("1e100");
   hypredrv_FieldAssign(&map[0], &fields, node);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_TRUE(fields.value == 1.25f);
   ASSERT_EQ(fields.guard, 1234);
   hypredrv_YAMLnodeDestroy(node);
   hypredrv_ErrorStateReset();

   /* Table defaults use the same width-aware store as parsing. */
   static const char       *keys[] = {"value", "wide"};
   static const FieldSchema schema = {
      .fields = map, .keys = {keys, 2}, .size = sizeof(Fields)};
   memset(&fields, 0xff, sizeof(fields));
   hypredrv_FieldDefaults(&schema, &fields);
   ASSERT_TRUE(fields.value == 0.5f && fields.wide == 0.25L);
   ASSERT_EQ(fields.guard, 0);
}

static void
test_FieldType_char_string_and_noop(void)
{
   char      ch   = 0;
   YAMLnode *node = make_node("Z");
   assign(FIELD_CHAR, FIELD_ANY, &ch, sizeof(ch), node);
   ASSERT_EQ(ch, 'Z');
   hypredrv_YAMLnodeDestroy(node);

   char buffer[MAX_FILENAME_LENGTH];
   node = make_node("output.txt");
   hypredrv_ErrorCodeResetAll();
   assign(FIELD_STRING, FIELD_ANY, buffer, sizeof(buffer), node);
   ASSERT_STREQ(buffer, "output.txt");
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLnodeDestroy(node);

   /* Unmapped node produces empty string */
   node = hypredrv_YAMLnodeCreate("key", "ignored", 0);
   free(node->mapped_val);
   node->mapped_val = NULL;
   hypredrv_ErrorCodeResetAll();
   assign(FIELD_STRING, FIELD_ANY, buffer, sizeof(buffer), node);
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
   assign(FIELD_STRING, FIELD_ANY, buffer, sizeof(buffer), node);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
   ASSERT_STREQ(buffer, "");
   hypredrv_YAMLnodeDestroy(node);
   free(big);

   int x = 42;
   node  = make_node("x");
   assign(FIELD_NOOP, FIELD_ANY, &x, sizeof(x), node);
   ASSERT_EQ(x, 42);
   hypredrv_YAMLnodeDestroy(node);
   hypredrv_ErrorStateReset();
}

static void
test_FieldType_arrays(void)
{
   StackIntArray stack = STACK_INTARRAY_CREATE();
   YAMLnode     *node  = make_node("10, 20, 30");
   assign(FIELD_STACK_ARRAY, FIELD_ANY, &stack, sizeof(stack), node);
   ASSERT_EQ(stack.size, 3);
   ASSERT_EQ(stack.data[0], 10);
   ASSERT_EQ(stack.data[2], 30);
   hypredrv_YAMLnodeDestroy(node);

   /* Preserves existing array on error, replaces on valid input, and supports fresh NULL
    */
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
   assign(FIELD_INT_ARRAY, FIELD_ANY, &integers, sizeof(integers), bad);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   ASSERT_PTR_EQ(integers, old_integers);
   ASSERT_EQ_SIZE(integers->size, 1);
   ASSERT_EQ(integers->data[0], 17);
   hypredrv_ErrorStateReset();
   assign(FIELD_REAL_ARRAY, FIELD_ANY, &doubles, sizeof(doubles), bad);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   ASSERT_PTR_EQ(doubles, old_doubles);
   ASSERT_EQ_SIZE(doubles->size, 1);
   ASSERT_EQ_DOUBLE(doubles->data[0], 17.0, 0.0);
   hypredrv_YAMLnodeDestroy(bad);

   YAMLnode *valid = make_node("0.5, 1.0, 2.5");
   hypredrv_ErrorStateReset();
   assign(FIELD_REAL_ARRAY, FIELD_ANY, &doubles, sizeof(doubles), valid);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(doubles->size, 3);
   ASSERT_EQ_DOUBLE(doubles->data[0], 0.5, 1e-12);
   ASSERT_EQ_DOUBLE(doubles->data[2], 2.5, 1e-12);
   hypredrv_YAMLnodeDestroy(valid);

   valid = make_node("1, 2, 3, 4");
   assign(FIELD_INT_ARRAY, FIELD_ANY, &integers, sizeof(integers), valid);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(integers->size, 4);
   ASSERT_EQ(integers->data[0], 1);
   ASSERT_EQ(integers->data[3], 4);
   hypredrv_IntArrayDestroy(&integers);
   hypredrv_DoubleArrayDestroy(&doubles);

   /* Also verify fresh NULL output pointers */
   assign(FIELD_INT_ARRAY, FIELD_ANY, &integers, sizeof(integers), valid);
   ASSERT_NOT_NULL(integers);
   ASSERT_EQ_SIZE(integers->size, 4);
   hypredrv_IntArrayDestroy(&integers);
   assign(FIELD_REAL_ARRAY, FIELD_ANY, &doubles, sizeof(doubles), valid);
   ASSERT_NOT_NULL(doubles);
   ASSERT_EQ_SIZE(doubles->size, 4);
   hypredrv_DoubleArrayDestroy(&doubles);
   hypredrv_YAMLnodeDestroy(valid);
}

static void
count_calls(void *field, YAMLnode *node)
{
   (void)node;
   (*(int *)field)++;
}

static void
inspect_borrowed_flat_key(void *field, YAMLnode *node)
{
   const char *borrowed = *(const char **)field;
   ASSERT_STREQ(borrowed, "original-configuration-key");
   ASSERT_STREQ(node->key, "type");
}

static const StrIntMap k_on_off_pairs[] = {{"on", 1}, {"off", 0}};
static const StrIntMap k_limit_pairs[]  = {{"minimum", INT_MIN}, {"maximum", INT_MAX}};

static const StrIntMapArray k_on_off = {k_on_off_pairs, 2};
static const StrIntMapArray k_limits = {k_limit_pairs, 2};

typedef struct
{
   int  solver;
   char k_empty[MAX_FILENAME_LENGTH];
   int  type;
} SchemaFixture;

#define Counting_FIELDS(_X, _s)                                          \
   _X(_s, solver, FIELD_CUSTOM, .set = count_calls, .values = &k_on_off) \
   _X(_s, k_empty, FIELD_CUSTOM, .set = count_calls)                     \
   _X(_s, type, FIELD_CUSTOM, .set = count_calls, .values = &k_on_off)

#define Fixture_FIELDS(_X, _s)                    \
   _X(_s, solver, FIELD_INT, .values = &k_on_off) \
   _X(_s, k_empty, FIELD_STRING)                  \
   _X(_s, type, FIELD_INT, .i = 7, .values = &k_on_off)

#define Limits_FIELDS(_X, _s) _X(_s, type, FIELD_INT, .values = &k_limits)

#define TEST_SCHEMA(_n, _type)                                               \
   static const char       *_n##_keys[]  = {_n##_FIELDS(FIELD_KEY, _type)};  \
   static const FieldDesc   _n##_descs[] = {_n##_FIELDS(FIELD_DESC, _type)}; \
   static const FieldSchema _n##_schema  = {                                 \
       .fields = _n##_descs,                                                 \
       .keys   = {_n##_keys, sizeof(_n##_keys) / sizeof(_n##_keys[0])},      \
       .size   = sizeof(_type)}

TEST_SCHEMA(Counting, SchemaFixture);
TEST_SCHEMA(Fixture, SchemaFixture);
TEST_SCHEMA(Limits, SchemaFixture);

static void
test_Field_validate_values_and_parse(void)
{
   /* Integer limit mapping (INT_MIN / INT_MAX) through a value map */
   const char *names[]  = {"minimum", "maximum"};
   const int   values[] = {INT_MIN, INT_MAX};
   for (size_t i = 0; i < 2; i++)
   {
      char expected[32];
      snprintf(expected, sizeof(expected), "%d", values[i]);
      const char *tokens[] = {names[i], expected};
      for (size_t j = 0; j < 2; j++)
      {
         YAMLnode *n = hypredrv_YAMLnodeCreate("type", tokens[j], 0);
         ASSERT_EQ(hypredrv_FieldValidate(&Limits_schema, n), 0);
         ASSERT_EQ(n->valid, YAML_NODE_VALID);
         ASSERT_STREQ(n->mapped_val, expected);
         SchemaFixture out = {0};
         hypredrv_FieldAssign(&Limits_schema.fields[0], &out, n);
         ASSERT_EQ(out.type, values[i]);
         hypredrv_YAMLnodeDestroy(n);
      }
   }

   /* Dash key, invalid indent/divisor skip, unknown key, avail_* bookkeeping */
   YAMLnode *n = hypredrv_YAMLnodeCreate("-", "ignored", 0);
   ASSERT_EQ(hypredrv_FieldValidate(&Counting_schema, n), SIZE_MAX);
   ASSERT_EQ(n->valid, YAML_NODE_VALID);
   hypredrv_YAMLnodeDestroy(n);

   n        = hypredrv_YAMLnodeCreate("solver", "on", 0);
   n->valid = YAML_NODE_INVALID_INDENT;
   hypredrv_FieldValidate(&Counting_schema, n);
   ASSERT_EQ(n->valid, YAML_NODE_INVALID_INDENT);
   n->valid = YAML_NODE_INVALID_DIVISOR;
   hypredrv_FieldValidate(&Counting_schema, n);
   ASSERT_EQ(n->valid, YAML_NODE_INVALID_DIVISOR);
   hypredrv_YAMLnodeDestroy(n);

   n = hypredrv_YAMLnodeCreate("solver", "bogus", 0);
   ASSERT_EQ(hypredrv_FieldValidate(&Counting_schema, n), SIZE_MAX);
   ASSERT_EQ(n->valid, YAML_NODE_INVALID_VAL);
   ASSERT_EQ(n->avail_vals.size, 2);
   ASSERT_EQ(n->avail_keys.size, 0);
   hypredrv_YAMLnodeDestroy(n);

   n = hypredrv_YAMLnodeCreate("k_empty", "anything", 0);
   ASSERT_EQ(hypredrv_FieldValidate(&Counting_schema, n), 1);
   ASSERT_EQ(n->valid, YAML_NODE_VALID);
   ASSERT_STREQ(n->mapped_val, "anything");
   hypredrv_YAMLnodeDestroy(n);

   n = hypredrv_YAMLnodeCreate("unknown", "x", 0);
   ASSERT_EQ(hypredrv_FieldValidate(&Counting_schema, n), SIZE_MAX);
   ASSERT_EQ(n->valid, YAML_NODE_INVALID_KEY);
   ASSERT_EQ(n->avail_keys.size, 3);
   hypredrv_YAMLnodeDestroy(n);

   ASSERT_EQ(hypredrv_FieldValues(&Counting_schema, "solver").size, 2);
   ASSERT_EQ(hypredrv_FieldValues(&Counting_schema, "k_empty").size, 0);
   ASSERT_EQ(hypredrv_FieldValues(&Counting_schema, "unknown").size, 0);

   /* Parse: NULL parent, borrowed flat key, invalid flat value */
   int calls = 0;
   ASSERT_FALSE(hypredrv_FieldParse(&Counting_schema, &calls, NULL, NULL));
   ASSERT_EQ(calls, 0);

   static const FieldDesc   borrowed_field  = {.name   = "type",
                                               .size   = sizeof(const char *),
                                               .kind   = FIELD_CUSTOM,
                                               .set    = inspect_borrowed_flat_key,
                                               .values = &k_on_off};
   static const char       *borrowed_keys[] = {"type"};
   static const FieldSchema borrowed_schema = {.fields = &borrowed_field,
                                               .keys   = {borrowed_keys, 1},
                                               .size   = sizeof(const char *)};
   n                    = hypredrv_YAMLnodeCreate("original-configuration-key", "on", 0);
   const char *borrowed = n->key;
   ASSERT_TRUE(hypredrv_FieldParse(&borrowed_schema, &borrowed, n, NULL));
   ASSERT_PTR_EQ(n->key, borrowed);
   hypredrv_YAMLnodeDestroy(n);

   n     = hypredrv_YAMLnodeCreate("mypre", "bogus", 0);
   calls = 0;
   hypredrv_FieldParse(&borrowed_schema, &calls, n, NULL);
   ASSERT_EQ(n->valid, YAML_NODE_INVALID_VAL);
   ASSERT_EQ(calls, 0);
   ASSERT_EQ(n->avail_vals.size, 2);
   ASSERT_STREQ(n->key, "mypre");
   hypredrv_YAMLnodeDestroy(n);

   /* Parse children: matched fields, ignored child, invalid entries */
   SchemaFixture result     = {.solver = -1, .type = -1};
   YAMLnode     *body       = hypredrv_YAMLnodeCreate("method", "", 0);
   YAMLnode     *type       = hypredrv_YAMLnodeCreate("type", "off", 1);
   YAMLnode     *ignored    = hypredrv_YAMLnodeCreate("type", "on", 1);
   YAMLnode     *text       = hypredrv_YAMLnodeCreate("k_empty", "payload", 1);
   YAMLnode     *solver     = hypredrv_YAMLnodeCreate("solver", "on", 1);
   YAMLnode     *bad_value  = hypredrv_YAMLnodeCreate("solver", "bogus", 1);
   YAMLnode     *bad_key    = hypredrv_YAMLnodeCreate("unknown", "on", 1);
   YAMLnode     *sequence   = hypredrv_YAMLnodeCreate("-", "on", 1);
   YAMLnode     *children[] = {type, ignored, text, solver, bad_value, bad_key, sequence};
   for (size_t i = 0; i < sizeof(children) / sizeof(children[0]); i++)
      hypredrv_YAMLnodeAddChild(body, children[i]);
   int ignored_validity = ignored->valid;
   hypredrv_ErrorStateReset();
   hypredrv_ErrorCodeSet(ERROR_MISSING_SOLVER);
   ASSERT_FALSE(hypredrv_FieldParse(&Fixture_schema, &result, body, ignored));
   ASSERT_EQ(result.solver, 1);
   ASSERT_STREQ(result.k_empty, "payload");
   ASSERT_EQ(result.type, 0);
   ASSERT_EQ(ignored->valid, ignored_validity);
   ASSERT_NULL(ignored->mapped_val);
   ASSERT_EQ(bad_value->valid, YAML_NODE_INVALID_VAL);
   ASSERT_EQ(bad_key->valid, YAML_NODE_INVALID_KEY);
   ASSERT_EQ(sequence->valid, YAML_NODE_VALID);
   ASSERT_EQ(hypredrv_ErrorCodeGet(), ERROR_MISSING_SOLVER);
   hypredrv_YAMLnodeDestroy(body);
   hypredrv_ErrorStateReset();
}

typedef struct
{
   int           level;
   char          label[16];
   SchemaFixture inner;
   int           state;
} NestedFixture;

static int g_released;

static void
nested_init(void *base)
{
   ((NestedFixture *)base)->state = 99;
}

static void
nested_release(void *base)
{
   (void)base;
   g_released++;
}

#define Nested_FIELDS(_X, _s)                           \
   _X(_s, level, FIELD_INT, .i = 3, .check = FIELD_GT0) \
   _X(_s, label, FIELD_STRING, .s = "default")          \
   _X(_s, inner, FIELD_NESTED, .schema = &Fixture_schema)

static const char       *Nested_keys[]  = {Nested_FIELDS(FIELD_KEY, NestedFixture)};
static const FieldDesc   Nested_descs[] = {Nested_FIELDS(FIELD_DESC, NestedFixture)};
static const FieldSchema Nested_schema  = {.fields  = Nested_descs,
                                           .keys    = {Nested_keys, 3},
                                           .size    = sizeof(NestedFixture),
                                           .init    = nested_init,
                                           .release = nested_release};

static void
test_Field_defaults_nested_and_hooks(void)
{
   NestedFixture nested;
   memset(&nested, 0xff, sizeof(nested));
   hypredrv_FieldDefaults(&Nested_schema, &nested);
   ASSERT_EQ(nested.level, 3);
   ASSERT_STREQ(nested.label, "default");
   ASSERT_EQ(nested.inner.type, 7);
   ASSERT_EQ(nested.inner.solver, 0);
   ASSERT_EQ(nested.state, 99);

   /* A nested section is released, reset to defaults, then parsed. */
   YAMLnode *body = hypredrv_YAMLnodeCreate("outer", "", 0);
   YAMLnode *lvl  = hypredrv_YAMLnodeCreate("level", "5", 1);
   YAMLnode *sect = hypredrv_YAMLnodeCreate("inner", "", 1);
   YAMLnode *sub  = hypredrv_YAMLnodeCreate("solver", "on", 2);
   hypredrv_YAMLnodeAddChild(sect, sub);
   hypredrv_YAMLnodeAddChild(body, lvl);
   hypredrv_YAMLnodeAddChild(body, sect);
   nested.inner.type = 1;
   g_released        = 0;
   hypredrv_ErrorStateReset();
   ASSERT_TRUE(hypredrv_FieldParse(&Nested_schema, &nested, body, NULL));
   ASSERT_EQ(nested.level, 5);
   ASSERT_EQ(nested.inner.solver, 1);
   ASSERT_EQ(nested.inner.type, 7);
   ASSERT_EQ(g_released, 0);
   hypredrv_FieldSetNested(&Nested_schema, &nested, body);
   ASSERT_EQ(g_released, 1);
   ASSERT_EQ(nested.state, 99);
   hypredrv_YAMLnodeDestroy(body);

   /* Checked integers reject out-of-range values and keep the default. */
   body = hypredrv_YAMLnodeCreate("outer", "", 0);
   hypredrv_YAMLnodeAddChild(body, hypredrv_YAMLnodeCreate("level", "0", 1));
   hypredrv_FieldDefaults(&Nested_schema, &nested);
   hypredrv_ErrorStateReset();
   hypredrv_FieldParse(&Nested_schema, &nested, body, NULL);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   ASSERT_EQ(nested.level, 3);
   hypredrv_YAMLnodeDestroy(body);
   hypredrv_ErrorStateReset();
}

int
main(void)
{
   RUN_TEST(test_FieldType_integers_and_wide_offset_map);
   RUN_TEST(test_FieldType_real_and_width);
   RUN_TEST(test_FieldType_char_string_and_noop);
   RUN_TEST(test_FieldType_arrays);
   RUN_TEST(test_Field_validate_values_and_parse);
   RUN_TEST(test_Field_defaults_nested_and_hooks);
   return 0;
}
