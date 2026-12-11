/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef FIELD_HEADER
#define FIELD_HEADER

#include <stddef.h>
#include "internal/containers.h"
#include "internal/yaml.h"

typedef enum
{
   FIELD_INT,
   FIELD_REAL,
   FIELD_STRING,
   FIELD_CHAR,
   FIELD_INT_ARRAY,
   FIELD_REAL_ARRAY,
   FIELD_STACK_ARRAY,
   FIELD_NESTED,
   FIELD_CUSTOM,
   FIELD_NOOP,
   FIELD_KIND_COUNT
} FieldKind;

/* Range constraint applied to integer values; kept separate from the kind so other
 * kinds can reuse it. */
typedef enum
{
   FIELD_ANY,
   FIELD_GE0,
   FIELD_GT0
} FieldCheck;

typedef struct FieldSchema_struct FieldSchema;

typedef struct FieldDesc_struct
{
   const char *name;
   size_t      offset, size;
   FieldKind   kind;
   FieldCheck  check;
   union
   {
      long long   i;
      double      r;
      const char *s;
   };
   const StrIntMapArray *values;
   const FieldSchema    *schema;
   void (*set)(void *field, YAMLnode *node);
} FieldDesc;

/* Optional hooks cover what a table row cannot express: init sets state that is not a
 * YAML key, release frees allocations before a nested section is replaced, and parse
 * replaces the generic key walk for sections with irregular syntax (tag lets one hook
 * serve several schemas). */
struct FieldSchema_struct
{
   const FieldDesc *fields;
   StrArray         keys;
   size_t           size;
   int              tag;
   void (*init)(void *base);
   void (*release)(void *base);
   void (*parse)(const FieldSchema *schema, void *base, YAMLnode *parent);
};

void   hypredrv_FieldDefaults(const FieldSchema *, void *);
size_t hypredrv_FieldValidate(const FieldSchema *, YAMLnode *);
void   hypredrv_FieldAssign(const FieldDesc *, void *, YAMLnode *);
bool   hypredrv_FieldParse(const FieldSchema *, void *, YAMLnode *, const YAMLnode *);
void   hypredrv_FieldSetNested(const FieldSchema *, void *, YAMLnode *);
StrIntMapArray hypredrv_FieldValues(const FieldSchema *, const char *);

#define FIELD_ONOFF .values = &hypredrv_OnOffMapArray

#define FIELD_MAP(_name, ...)                                                            \
   static const StrIntMap      _name##_pairs[] = {__VA_ARGS__};                          \
   static const StrIntMapArray _name           = {_name##_pairs, sizeof(_name##_pairs) / \
                                                                    sizeof(_name##_pairs[0])}

#endif /* FIELD_HEADER */
