/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef YAML_HEADER
#define YAML_HEADER

#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/utils.h"

typedef enum YAMLvalidity_enum
{
   YAML_NODE_UNKNOWN,
   YAML_NODE_VALID,
   YAML_NODE_INVALID_KEY,
   YAML_NODE_INVALID_VAL,
   YAML_NODE_UNEXPECTED_VAL,
   YAML_NODE_INVALID_INDENT,
   YAML_NODE_INVALID_DIVISOR
} YAMLvalidity;

typedef enum YAMLprintMode_enum
{
   YAML_PRINT_MODE_NO_CHECKING,
   YAML_PRINT_MODE_ONLY_VALID,
   YAML_PRINT_MODE_ANY
} YAMLprintMode;

typedef struct YAMLnode_struct
{
   char                   *key, *val, *mapped_val;
   StrIntMapArray          avail_vals;
   StrArray                avail_keys;
   struct YAMLnode_struct *parent, *children, *next;
   int                     level, source_indent;
   YAMLvalidity            valid;
} YAMLnode;

static inline const char *
hypredrv_YAMLnodeValue(const YAMLnode *node)
{
   return node->mapped_val ? node->mapped_val : node->val;
}

typedef struct YAMLtree
{
   YAMLnode *root;
   int       base_indent;
} YAMLtree;

typedef StrArray (*YAMLGetValidKeysFunc)(void);
typedef StrIntMapArray (*YAMLGetValidValuesFunc)(const char *);

size_t hypredrv_YAMLnodeValidateSchema(YAMLnode *, StrArray, YAMLGetValidValuesFunc);
void   hypredrv_YAMLtextRead(const char *, const char *, int, int *, size_t *, char **);
YAMLtree *hypredrv_YAMLtreeCreate(int);
void      hypredrv_YAMLtreeDestroy(YAMLtree **);
void      hypredrv_YAMLtreeBuild(int, const char *, YAMLtree **);
void      hypredrv_YAMLtreeUpdate(int, char **, YAMLtree *);
void      hypredrv_YAMLtreePrint(YAMLtree *, YAMLprintMode);
void      hypredrv_YAMLtreeValidate(YAMLtree *);
void      hypredrv_YAMLtreeExpandIncludes(YAMLtree *, const char *);
YAMLnode *hypredrv_YAMLnodeCreate(const char *, const char *, int);
void      hypredrv_YAMLnodeDestroy(YAMLnode *);
void      hypredrv_YAMLnodeAddChild(YAMLnode *, YAMLnode *);
void      hypredrv_YAMLnodeValidate(YAMLnode *);
void      hypredrv_YAMLnodePrint(YAMLnode *, YAMLprintMode);
YAMLnode *hypredrv_YAMLnodeFindChildByKey(YAMLnode *, const char *);
YAMLnode *hypredrv_YAMLnodeFindSingleChild(YAMLnode *, const YAMLnode *,
                                           hypredrv_error_t);
size_t    hypredrv_YAMLnodeSequenceSize(const YAMLnode *);

#define YAML_NODE_SET_VALID(_node) (_node)->valid = YAML_NODE_VALID
#define YAML_NODE_SET_INVALID_KEY(_node) (_node)->valid = YAML_NODE_INVALID_KEY
#define YAML_NODE_SET_INVALID_VAL(_node) (_node)->valid = YAML_NODE_INVALID_VAL
#define YAML_NODE_SET_VALID_IF_NO_VAL(_node) \
   (_node)->valid =                          \
      (!strcmp((_node)->val, "")) ? YAML_NODE_VALID : YAML_NODE_UNEXPECTED_VAL
#define YAML_NODE_ITERATE(_parent, _child)                           \
   for (YAMLnode * (_child) = (_parent)->children; (_child) != NULL; \
        (_child)            = (_child)->next)

#endif /* YAML_HEADER */
