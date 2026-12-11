/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/presets.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "internal/compatibility.h"
#include "internal/error.h"
#include "internal/precon.h"
#include "internal/solver.h"

typedef struct Preset_struct
{
   char                 *name, *text, *help;
   hypredrv_PresetKind   kind;
   struct Preset_struct *next;
} Preset;

/* Built-ins followed by user presets, in registration order. */
static Preset g_presets[] = {
   {"poisson", "amg", "BoomerAMG for poisson", HYPREDRV_PRESET_PRECON, &g_presets[1]},
   {"elasticity_2d", "amg:\n  coarsening:\n    num_functions: 2\n    strong_th: 0.8",
    "BoomerAMG for 2D elasticity", HYPREDRV_PRESET_PRECON, &g_presets[2]},
   {"elasticity_3d", "amg:\n  coarsening:\n    num_functions: 3\n    strong_th: 0.8",
    "BoomerAMG for 3D elasticity", HYPREDRV_PRESET_PRECON, NULL},
};
#define NUM_BUILTIN_PRESETS (sizeof(g_presets) / sizeof(g_presets[0]))

typedef struct
{
   const char *label;
   StrIntMapArray (*types)(void);
} PresetKindSpec;

static const PresetKindSpec *
LookupPresetKind(hypredrv_PresetKind kind)
{
   static const PresetKindSpec k_specs[2] = {
      [HYPREDRV_PRESET_PRECON] = {"preconditioner", hypredrv_PreconGetValidTypeIntMap},
      [HYPREDRV_PRESET_SOLVER] = {"solver", hypredrv_SolverGetValidTypeIntMap}};
   return (unsigned)kind < 2u ? &k_specs[kind] : NULL;
}

static char
NormChar(char c)
{
   return (c == '-') ? '_' : (char)tolower((unsigned char)c);
}

static bool
PresetNameEq(const char *a, const char *b)
{
   for (; *a && NormChar(*a) == NormChar(*b); a++) b++;
   return (bool)(*a == '\0' && *b == '\0');
}

static const Preset *
PresetFind(const char *name, int kind_filter)
{
   for (const Preset *p = g_presets; p; p = p->next)
      if ((kind_filter < 0 || (int)p->kind == kind_filter) && PresetNameEq(name, p->name))
         return p;
   return NULL;
}

static void
PresetDestroy(Preset *p)
{
   free(p->name);
   free(p->text);
   free(p->help);
   free(p);
}

uint32_t
hypredrv_PresetRegisterTyped(const char *name, const char *yaml_text, const char *help,
                             hypredrv_PresetKind kind)
{
   if (!LookupPresetKind(kind) || !name || !*name || !yaml_text || !*yaml_text)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "Preset registration requires a solver/preconditioner "
                                "kind and nonempty name and YAML text");
   if (PresetFind(name, -1))
      return hypredrv_ErrorFail(ERROR_INVALID_VAL, "Preset '%s' is already defined",
                                name);
   Preset *p = (Preset *)calloc(1, sizeof(*p));
   if (p) p->name = strdup(name);
   if (!p || !p->name)
   {
      free(p);
      return hypredrv_AllocationFailure("Failed to allocate preset name");
   }
   for (char *c = p->name; *c; c++) *c = NormChar(*c);
   StrIntMapArray solvers = hypredrv_SolverGetValidTypeIntMap();
   if (kind == HYPREDRV_PRESET_SOLVER &&
       (hypredrv_StrIntMapArrayLookup(solvers, p->name, NULL) ||
        (strcmp(name, p->name) != 0 &&
         hypredrv_StrIntMapArrayLookup(solvers, name, NULL))))
   {
      PresetDestroy(p);
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "Preset '%s' conflicts with a built-in solver", name);
   }
   p->kind = kind;
   p->text = strdup(yaml_text);
   p->help = strdup(help ? help : "");
   if (!p->text || !p->help)
   {
      PresetDestroy(p);
      return hypredrv_AllocationFailure("Failed to allocate preset definition");
   }
   Preset **tail = &g_presets[NUM_BUILTIN_PRESETS - 1].next;
   while (*tail) tail = &(*tail)->next;
   *tail = p;
   return ERROR_NONE;
}

void
hypredrv_PresetFreeUserPresets(void)
{
   Preset *last = &g_presets[NUM_BUILTIN_PRESETS - 1];
   for (Preset *p = last->next, *next; p; p = next)
   {
      next = p->next;
      PresetDestroy(p);
   }
   last->next = NULL;
}

static size_t
FormatPresetHelp(hypredrv_PresetKind kind, const char *label, char *out, size_t cap)
{
   char   ignored[1];
   size_t len = (size_t)snprintf((out) ? out : ignored, (out) ? cap : 0,
                                 "Available %s presets:\n", label);
   for (const Preset *p = g_presets; p; p = p->next)
      if (p->kind == kind)
      {
         bool fits = (bool)(out && len < cap);
         len += (size_t)snprintf((fits) ? out + len : ignored, (fits) ? cap - len : 0,
                                 "    - %s: %s\n", p->name, p->help);
      }
   return len;
}

char *
hypredrv_PresetHelpTyped(hypredrv_PresetKind kind)
{
   const PresetKindSpec *spec = LookupPresetKind(kind);
   if (!spec)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Unknown preset kind: %d", (int)kind);
      return NULL;
   }
   size_t bytes = FormatPresetHelp(kind, spec->label, NULL, 0) + 1;
   char  *out   = (char *)malloc(bytes);
   if (out) FormatPresetHelp(kind, spec->label, out, bytes);
   return out;
}

YAMLnode *
hypredrv_PresetLoadTypeNode(const char *preset_name, hypredrv_PresetKind kind,
                            YAMLtree **tree_out, int *method_out)
{
   *tree_out = NULL;
   if (hypredrv_ErrorCodeActive()) return NULL;
   const PresetKindSpec *spec = LookupPresetKind(kind);
   if (!spec)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Unknown preset kind: %d", (int)kind);
      return NULL;
   }
   const char   *query  = preset_name ? preset_name : "";
   const Preset *preset = PresetFind(query, (int)kind);
   if (!preset)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Unknown %s preset: '%s'", spec->label,
                         query);
      char *help = hypredrv_PresetHelpTyped(kind);
      if (help) hypredrv_ErrorMsgAdd("%s", help);
      free(help);
      return NULL;
   }
   hypredrv_YAMLtreeBuild(2, preset->text, tree_out);
   YAMLnode *type_node = *tree_out ? (*tree_out)->root->children : NULL;
   int       method    = 0;
   if (!hypredrv_ErrorCodeActive())
   {
      if (!type_node || type_node->next)
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "Preset '%s' must expand to a single %s type", preset->name,
                            spec->label);
      }
      else if (!hypredrv_StrIntMapArrayLookup(spec->types(), type_node->key, &method))
      {
         hypredrv_ErrorFail(ERROR_INVALID_KEY, "Unknown %s type: '%s'", spec->label,
                            type_node->key);
      }
      else
      {
         *method_out = method;
         return type_node;
      }
   }
   hypredrv_YAMLtreeDestroy(tree_out);
   return NULL;
}
