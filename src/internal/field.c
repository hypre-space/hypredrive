/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/field.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

static void
FieldStoreInt(void *dst, size_t size, long long value)
{
   int narrow = (int)value;
   if (size == sizeof(long long)) memcpy(dst, &value, size);
   else memcpy(dst, &narrow, sizeof(narrow));
}

static void
FieldStoreReal(void *dst, size_t size, double value)
{
   float       single = (float)value;
   long double wide   = (long double)value;
   if (size == sizeof(float)) memcpy(dst, &single, size);
   else if (size == sizeof(long double)) memcpy(dst, &wide, size);
   else memcpy(dst, &value, size);
}

static void
InitInt(const FieldDesc *d, void *field)
{
   FieldStoreInt(field, d->size, d->i);
}

static void
InitReal(const FieldDesc *d, void *field)
{
   FieldStoreReal(field, d->size, d->r);
}

static void
InitString(const FieldDesc *d, void *field)
{
   if (d->s) snprintf((char *)field, d->size, "%s", d->s);
}

static void
InitNested(const FieldDesc *d, void *field)
{
   hypredrv_FieldDefaults(d->schema, field);
}

static void
AssignInt(const FieldDesc *d, void *field, YAMLnode *node)
{
   static const int k_min[] = {[FIELD_ANY] = INT_MIN, [FIELD_GE0] = 0, [FIELD_GT0] = 1};
   const char      *src     = node->mapped_val ? node->mapped_val : "";
   int              value   = 0;
   if (!hypredrv_ParseInt(src, &value))
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Invalid integer value '%s' for key '%s'",
                         src, node->key);
   else if (value < k_min[d->check])
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Value %d for key '%s' must be >= %d", value,
                         node->key, k_min[d->check]);
   else FieldStoreInt(field, d->size, value);
}

static void
AssignReal(const FieldDesc *d, void *field, YAMLnode *node)
{
   const char *src = node->mapped_val ? node->mapped_val : "";
   if (!hypredrv_ParseReal(src, d->size, field))
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Invalid floating-point value '%s' for key '%s'", src,
                         node->key);
}

static void
AssignString(const FieldDesc *d, void *field, YAMLnode *node)
{
   const char *src = node->mapped_val ? node->mapped_val : "";
   if ((size_t)snprintf((char *)field, d->size, "%s", src) < d->size) return;
   ((char *)field)[0] = '\0';
   hypredrv_ErrorFail(ERROR_INVALID_VAL, "Value for key '%s' exceeds %zu characters",
                      node->key, d->size - 1);
}

static void
AssignChar(const FieldDesc *d, void *field, YAMLnode *node)
{
   (void)d;
   const char *src = node->mapped_val ? node->mapped_val : "";
   sscanf(src, "%c", (char *)field);
}

static void
AssignIntArray(const FieldDesc *d, void *field, YAMLnode *node)
{
   (void)d;
   IntArray *arr = NULL;
   hypredrv_StrToIntArray(node->mapped_val, &arr);
   if (!arr) return;
   hypredrv_IntArrayDestroy((IntArray **)field);
   *((IntArray **)field) = arr;
}

static void
AssignRealArray(const FieldDesc *d, void *field, YAMLnode *node)
{
   (void)d;
   DoubleArray *arr = NULL;
   hypredrv_StrToDoubleArray(node->mapped_val, &arr);
   if (!arr) return;
   hypredrv_DoubleArrayDestroy((DoubleArray **)field);
   *((DoubleArray **)field) = arr;
}

static void
AssignStackArray(const FieldDesc *d, void *field, YAMLnode *node)
{
   (void)d;
   hypredrv_StrToStackIntArray(node->mapped_val, (StackIntArray *)field);
}

static void
AssignNested(const FieldDesc *d, void *field, YAMLnode *node)
{
   hypredrv_FieldSetNested(d->schema, field, node);
}

static void
AssignCustom(const FieldDesc *d, void *field, YAMLnode *node)
{
   d->set(field, node);
}

static const struct
{
   void (*init)(const FieldDesc *, void *);
   void (*assign)(const FieldDesc *, void *, YAMLnode *);
} k_field_ops[] = {[FIELD_INT]         = {InitInt, AssignInt},
                   [FIELD_REAL]        = {InitReal, AssignReal},
                   [FIELD_STRING]      = {InitString, AssignString},
                   [FIELD_CHAR]        = {NULL, AssignChar},
                   [FIELD_INT_ARRAY]   = {NULL, AssignIntArray},
                   [FIELD_REAL_ARRAY]  = {NULL, AssignRealArray},
                   [FIELD_STACK_ARRAY] = {NULL, AssignStackArray},
                   [FIELD_NESTED]      = {InitNested, AssignNested},
                   [FIELD_CUSTOM]      = {NULL, AssignCustom},
                   [FIELD_NOOP]        = {NULL, NULL}};

_Static_assert(sizeof(k_field_ops) / sizeof(k_field_ops[0]) == FIELD_KIND_COUNT,
               "every field kind needs an ops entry");

static size_t
FieldFind(const FieldSchema *schema, const char *key)
{
   for (size_t i = 0; i < schema->keys.size; i++)
      if (!strcmp(schema->keys.data[i], key)) return i;
   return SIZE_MAX;
}

void
hypredrv_FieldDefaults(const FieldSchema *schema, void *base)
{
   memset(base, 0, schema->size);
   for (size_t i = 0; i < schema->keys.size; i++)
   {
      const FieldDesc *d = &schema->fields[i];
      if (k_field_ops[d->kind].init)
         k_field_ops[d->kind].init(d, (char *)base + d->offset);
   }
   if (schema->init) schema->init(base);
}

void
hypredrv_FieldAssign(const FieldDesc *d, void *base, YAMLnode *node)
{
   if (k_field_ops[d->kind].assign)
      k_field_ops[d->kind].assign(d, (char *)base + d->offset, node);
}

static void
FieldValidateMap(YAMLnode *node, const StrIntMapArray *map)
{
   node->avail_vals = *map;
   int mapped       = 0;
   if (!hypredrv_StrIntMapArrayLookup(*map, node->val, &mapped))
   {
      node->valid = YAML_NODE_INVALID_VAL;
      return;
   }
   char buf[32];
   snprintf(buf, sizeof(buf), "%d", mapped);
   char *copy = strdup(buf);
   if (!copy)
   {
      hypredrv_AllocationFailure("YAML mapped value");
      return;
   }
   free(node->mapped_val);
   node->mapped_val = copy;
   node->valid      = YAML_NODE_VALID;
}

size_t
hypredrv_FieldValidate(const FieldSchema *schema, YAMLnode *node)
{
   if (!strcmp(node->key, "-"))
   {
      node->valid = YAML_NODE_VALID;
      return SIZE_MAX;
   }
   if (node->valid == YAML_NODE_INVALID_DIVISOR ||
       node->valid == YAML_NODE_INVALID_INDENT)
      return SIZE_MAX;
   size_t field = FieldFind(schema, node->key);
   if (field == SIZE_MAX)
   {
      node->avail_keys = schema->keys;
      node->valid      = YAML_NODE_INVALID_KEY;
      return SIZE_MAX;
   }
   if (schema->fields[field].values)
   {
      FieldValidateMap(node, schema->fields[field].values);
   }
   else
   {
      if (!node->mapped_val)
      {
         node->mapped_val = strdup(node->val);
         if (!node->mapped_val)
         {
            hypredrv_AllocationFailure("YAML mapped value");
            return SIZE_MAX;
         }
      }
      node->valid = YAML_NODE_VALID;
   }
   return node->valid == YAML_NODE_VALID ? field : SIZE_MAX;
}

void
hypredrv_FieldSetNested(const FieldSchema *schema, void *base, YAMLnode *node)
{
   if (schema->release) schema->release(base);
   hypredrv_FieldDefaults(schema, base);
   hypredrv_FieldParse(schema, base, node, NULL);
}

bool
hypredrv_FieldParse(const FieldSchema *schema, void *base, YAMLnode *parent,
                    const YAMLnode *ignored)
{
   if (!parent) return false;
   if (schema->parse)
   {
      schema->parse(schema, base, parent);
      return true;
   }
   bool valid = true;
   if (parent->children)
   {
      YAML_NODE_ITERATE(parent, child)
      {
         if (child == ignored) continue;
         size_t field = hypredrv_FieldValidate(schema, child);
         valid &= (child->valid == YAML_NODE_VALID);
         if (field != SIZE_MAX) hypredrv_FieldAssign(&schema->fields[field], base, child);
      }
      return valid;
   }
   char *original_key = parent->key;
   parent->key        = "type";
   size_t field       = hypredrv_FieldValidate(schema, parent);
   valid              = (bool)(parent->valid == YAML_NODE_VALID);
   if (field != SIZE_MAX) hypredrv_FieldAssign(&schema->fields[field], base, parent);
   parent->key = original_key;
   return valid;
}

StrIntMapArray
hypredrv_FieldValues(const FieldSchema *schema, const char *key)
{
   size_t field = FieldFind(schema, key);
   if (field == SIZE_MAX || !schema->fields[field].values)
      return STR_INT_MAP_ARRAY_VOID();
   return *schema->fields[field].values;
}
