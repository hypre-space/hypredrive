/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "internal/compatibility.h"
#ifndef _MSC_VER
#include <dirent.h>
#include <strings.h>
#include <unistd.h>
#endif
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#define HYPREDRV_MKDIR(path, mode) _mkdir(path)
#define HYPREDRV_RMDIR(path) _rmdir(path)
#else
#define HYPREDRV_MKDIR(path, mode) mkdir(path, mode)
#define HYPREDRV_RMDIR(path) rmdir(path)
#endif
#ifdef _MSC_VER
#define HYPREDRV_STAT_STRUCT struct _stat
#define HYPREDRV_STAT(path, info) _stat((path), (info))
#define HYPREDRV_STAT_IS_DIR(mode) (((mode) & _S_IFMT) == _S_IFDIR)
#else
#define HYPREDRV_STAT_STRUCT struct stat
#define HYPREDRV_STAT(path, info) stat((path), (info))
#define HYPREDRV_STAT_IS_DIR(mode) S_ISDIR(mode)
#endif

#include "internal/error.h"
#include "internal/linsys.h"
#include "internal/utils.h"
#include "logging.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define PS(x) PRINT_SYSTEM_##x
#define PS_IS_THR(b) ((b) >= PS(BASIS_ITERATIONS) && (b) <= PS(BASIS_SOLVE_TIME))
#define PS_STAGE_NAME(s) ((unsigned)(s) < 3u ? k_stages[s].str : "build")
#define PS_BASIS_NAME(b) ((unsigned)(b) < 6u ? k_bases[b].str : "unknown")
#define PS_FAIL(code, ...) (hypredrv_ErrorFail((code), __VA_ARGS__), false)
#define PS_ALL_ART                                                                    \
   (PS(ARTIFACT_MATRIX) | PS(ARTIFACT_PRECMAT) | PS(ARTIFACT_RHS) | PS(ARTIFACT_X0) | \
    PS(ARTIFACT_XREF) | PS(ARTIFACT_SOLUTION) | PS(ARTIFACT_DOFMAP) |                 \
    PS(ARTIFACT_METADATA))

enum
{
   SEEN_EVERY     = 1u << 0,
   SEEN_IDS       = 1u << 1,
   SEEN_RANGES    = 1u << 2,
   SEEN_THRESHOLD = 1u << 3,
   SEEN_SELECTORS = 1u << 4
};

typedef struct
{
   int     basis;
   uint8_t req_seen, req_stages;
   bool    is_threshold;
} PrintTypeSpec;

static const PrintTypeSpec k_type_specs[] = {
   [PS(TYPE_ALL)]               = {-1, 0, 0, false},
   [PS(TYPE_EVERY_N_SYSTEMS)]   = {PS(BASIS_LINEAR_SYSTEM), 0, 0, false},
   [PS(TYPE_EVERY_N_TIMESTEPS)] = {PS(BASIS_TIMESTEP), 0, 0, false},
   [PS(TYPE_IDS)]               = {PS(BASIS_LINEAR_SYSTEM), SEEN_IDS, 0, false},
   [PS(TYPE_RANGES)]            = {PS(BASIS_LINEAR_SYSTEM), SEEN_RANGES, 0, false},
   [PS(TYPE_ITERATIONS_OVER)]   = {PS(BASIS_ITERATIONS), SEEN_THRESHOLD,
                                   PS(STAGE_APPLY_BIT), true},
   [PS(TYPE_SETUP_TIME_OVER)]   = {PS(BASIS_SETUP_TIME), SEEN_THRESHOLD,
                                   PS(STAGE_SETUP_BIT) | PS(STAGE_APPLY_BIT), true},
   [PS(TYPE_SOLVE_TIME_OVER)]   = {PS(BASIS_SOLVE_TIME), SEEN_THRESHOLD,
                                   PS(STAGE_APPLY_BIT), true},
   [PS(TYPE_SELECTORS)]         = {-1, SEEN_SELECTORS, 0, false}};

#define M(s, v) {s, v}
static const StrIntMap k_types[]  = {M("all", PS(TYPE_ALL)),
                                     M("every_n_systems", PS(TYPE_EVERY_N_SYSTEMS)),
                                     M("every_n_timesteps", PS(TYPE_EVERY_N_TIMESTEPS)),
                                     M("ids", PS(TYPE_IDS)),
                                     M("ranges", PS(TYPE_RANGES)),
                                     M("iterations_over", PS(TYPE_ITERATIONS_OVER)),
                                     M("setup_time_over", PS(TYPE_SETUP_TIME_OVER)),
                                     M("solve_time_over", PS(TYPE_SOLVE_TIME_OVER)),
                                     M("selectors", PS(TYPE_SELECTORS))};
static const StrIntMap k_stages[] = {
   M("build", PS(STAGE_BUILD_BIT)), M("setup", PS(STAGE_SETUP_BIT)),
   M("apply", PS(STAGE_APPLY_BIT)),
   M("all", PS(STAGE_BUILD_BIT) | PS(STAGE_SETUP_BIT) | PS(STAGE_APPLY_BIT))};
static const StrIntMap k_artifacts[] = {M("matrix", PS(ARTIFACT_MATRIX)),
                                        M("precmat", PS(ARTIFACT_PRECMAT)),
                                        M("rhs", PS(ARTIFACT_RHS)),
                                        M("x0", PS(ARTIFACT_X0)),
                                        M("xref", PS(ARTIFACT_XREF)),
                                        M("solution", PS(ARTIFACT_SOLUTION)),
                                        M("dofmap", PS(ARTIFACT_DOFMAP)),
                                        M("metadata", PS(ARTIFACT_METADATA)),
                                        M("all", PS_ALL_ART)};
static const StrIntMap k_bases[]     = {M("linear_system", PS(BASIS_LINEAR_SYSTEM)),
                                        M("timestep", PS(BASIS_TIMESTEP)),
                                        M("level", PS(BASIS_LEVEL)),
                                        M("iterations", PS(BASIS_ITERATIONS)),
                                        M("setup_time", PS(BASIS_SETUP_TIME)),
                                        M("solve_time", PS(BASIS_SOLVE_TIME)),
                                        M("ids", PS(BASIS_LINEAR_SYSTEM))};
#undef M

static const char *k_print_keys[] = {
   "enabled", "overwrite", "type",   "stage",     "output_dir", "artifacts", "selectors",
   "every",   "ids",       "ranges", "threshold", "basis",      "level"};

typedef enum
{
   PK_ENABLED,
   PK_OVERWRITE,
   PK_TYPE,
   PK_STAGE,
   PK_OUTPUT_DIR,
   PK_ARTIFACTS,
   PK_SELECTORS,
   PK_EVERY,
   PK_IDS,
   PK_RANGES,
   PK_THRESHOLD,
   PK_BASIS,
   PK_LEVEL,
   PK_UNKNOWN
} PrintKey;

// clang-format off
StrArray hypredrv_PrintSystemGetValidKeys(void) { return (StrArray){k_print_keys, 11}; }
StrArray hypredrv_PrintSystemSelectorGetValidKeys(void) { return (StrArray){k_print_keys + 7, 6}; }
// clang-format on

#define KM(k, a, n) {(k), (a), (n)}
StrIntMapArray
hypredrv_PrintSystemGetValidValues(const char *key)
{
   static const struct
   {
      const char      *key;
      const StrIntMap *map;
      size_t           size;
   } k_maps[] = {KM("enabled", NULL, 0),
                 KM("overwrite", NULL, 0),
                 KM("type", k_types, ARRAY_SIZE(k_types)),
                 KM("stage", k_stages, ARRAY_SIZE(k_stages)),
                 KM("artifacts", k_artifacts, ARRAY_SIZE(k_artifacts)),
                 KM("basis", k_bases, 6)};
   for (size_t i = 0; key && i < ARRAY_SIZE(k_maps); i++)
      if (!strcmp(key, k_maps[i].key))
         return k_maps[i].map ? (StrIntMapArray){k_maps[i].map, k_maps[i].size}
                              : STR_INT_MAP_ARRAY_CREATE_ON_OFF();
   return STR_INT_MAP_ARRAY_VOID();
}
#undef KM

void
hypredrv_PrintSystemSetDefaultArgs(PrintSystem_args *args)
{
   if (!args) return;
   *args = (PrintSystem_args){.type       = PS(TYPE_ALL),
                              .stage_mask = PS(STAGE_BUILD_BIT),
                              .artifacts  = PS(ARTIFACT_MATRIX) | PS(ARTIFACT_RHS) |
                                           PS(ARTIFACT_DOFMAP),
                              .selection = {.every = 1}};
   snprintf(args->output_dir, sizeof(args->output_dir), "%s", "hypredrive-data");
}

static void
SelectionDestroy(PrintSystemSelection *sel)
{
   hypredrv_IntArrayDestroy(&sel->ids);
   free(sel->ranges.data);
   sel->ranges = (IntRangeArray){0};
}

static void
SelectorsDestroy(PrintSystem_args *args)
{
   for (size_t i = 0; args->selectors && i < args->num_selectors; i++)
      SelectionDestroy(&args->selectors[i].selection);
   free(args->selectors);
   args->selectors     = NULL;
   args->num_selectors = 0;
}

void
hypredrv_PrintSystemDestroyArgs(PrintSystem_args *args)
{
   if (!args) return;
   SelectionDestroy(&args->selection);
   SelectorsDestroy(args);
}

static bool
LookupNameCI(const StrIntMap *table, size_t count, const char *name, int *out)
{
   for (size_t i = 0; name && i < count; i++)
      if (!strcasecmp(name, table[i].str))
      {
         *out = table[i].num;
         return true;
      }
   return false;
}

static bool
ParseOnOff(const char *value, int *out)
{
   if (value && (value[0] == '0' || value[0] == '1') && !value[1])
   {
      *out = value[0] - '0';
      return true;
   }
   return LookupNameCI(hypredrv_OnOffMapArray.data, hypredrv_OnOffMapArray.size, value,
                       out);
}

static bool
RangeArrayAppend(IntRangeArray *ranges, int begin, int end)
{
   IntRange *grown =
      (IntRange *)realloc(ranges->data, (ranges->size + 1) * sizeof(*grown));
   if (!grown) return PS_FAIL(ERROR_ALLOCATION, "Failed to allocate range list");
   ranges->data = grown;
   ranges->data[ranges->size++] =
      begin <= end ? (IntRange){begin, end} : (IntRange){end, begin};
   return true;
}

#define SKIP_SP(p) ((p) + strspn((p), " \t\r\n\f\v"))

static bool
ParseRangePair(const char *value, int *begin, int *end)
{
   if (!value) return false;
   const char *p = SKIP_SP(value);
   char       *e = NULL;
   if (*p == '[') p++;
   long long a = strtoll(p, &e, 10); /* long is 32-bit on Windows */
   if (e == p) return false;
   p = SKIP_SP(e);
   if (*p != ',' && *p != '-' && *p != ':') return false;
   p           = SKIP_SP(p + 1);
   long long b = strtoll(p, &e, 10);
   if (e == p) return false;
   p = SKIP_SP(e);
   if (*p == ']') p++;
   if (*SKIP_SP(p) != '\0' || a < INT_MIN || a > INT_MAX || b < INT_MIN || b > INT_MAX)
      return false;
   *begin = (int)a;
   *end   = (int)b;
   return true;
}
#undef SKIP_SP

static bool
ParseIntArrayNode(const YAMLnode *node, IntArray **out)
{
   hypredrv_IntArrayDestroy(out);
   if (!node->children)
   {
      const char *val = hypredrv_YAMLnodeValue(node);
      if (val) hypredrv_StrToIntArray(val, out);
      return (bool)(*out != NULL);
   }
   IntArray *ids = hypredrv_IntArrayCreate(hypredrv_YAMLnodeSequenceSize(node));
   if (!ids) return PS_FAIL(ERROR_ALLOCATION, "Failed to allocate id list");
   size_t idx = 0;
   for (const YAMLnode *it = node->children; it; it = it->next)
      if (!strcmp(it->key, "-") &&
          !hypredrv_ParseInt(hypredrv_YAMLnodeValue(it), &ids->data[idx++]))
      {
         hypredrv_IntArrayDestroy(&ids);
         return false;
      }
   *out = ids;
   return true;
}

static bool
ParseRangesNode(const YAMLnode *node, IntRangeArray *ranges)
{
   free(ranges->data);
   *ranges   = (IntRangeArray){0};
   int begin = 0, end = 0;
   if (!node->children)
      return (bool)(ParseRangePair(hypredrv_YAMLnodeValue(node), &begin, &end) &&
                    RangeArrayAppend(ranges, begin, end));
   for (const YAMLnode *it = node->children; it; it = it->next)
      if (!strcmp(it->key, "-") &&
          (!ParseRangePair(hypredrv_YAMLnodeValue(it), &begin, &end) ||
           !RangeArrayAppend(ranges, begin, end)))
         return false;
   return (bool)(ranges->size > 0);
}

static bool
ParseArtifactsNode(const YAMLnode *node, int *out)
{
   int artifacts = 0, bit = 0;
   if (node->children)
   {
      for (const YAMLnode *it = node->children; it; it = it->next)
      {
         if (strcmp(it->key, "-") != 0) continue;
         if (!LookupNameCI(k_artifacts, ARRAY_SIZE(k_artifacts),
                           hypredrv_YAMLnodeValue(it), &bit))
            return false;
         artifacts |= bit;
      }
   }
   else
   {
      const char *p = hypredrv_YAMLnodeValue(node);
      if (!p) return false;
      while (*(p += strspn(p, "[], \t")))
      {
         size_t len = strcspn(p, "[], \t");
         char   tok[32];
         if (len >= sizeof(tok)) return false;
         snprintf(tok, len + 1, "%s", p);
         if (!LookupNameCI(k_artifacts, ARRAY_SIZE(k_artifacts), tok, &bit)) return false;
         artifacts |= bit;
         p += len;
      }
   }
   if (!artifacts) return false;
   *out = artifacts;
   return true;
}

static PrintKey
LookupPrintKey(const char *name)
{
   for (int i = 0; i < PK_UNKNOWN; i++)
      if (!strcmp(name, k_print_keys[i])) return (PrintKey)i;
   return PK_UNKNOWN;
}

static bool
ParseSelectionField(PrintSystemSelection *sel, uint8_t *seen, const YAMLnode *node,
                    PrintKey key)
{
   const char *val = hypredrv_YAMLnodeValue(node);
   bool        ok  = false;
   if (key == PK_EVERY)
      ok = (bool)(hypredrv_ParseInt(val, &sel->every) && sel->every > 0);
   else if (key == PK_IDS)
      ok = (bool)(ParseIntArrayNode(node, &sel->ids) && sel->ids && sel->ids->size);
   else if (key == PK_RANGES)
      ok = (bool)(ParseRangesNode(node, &sel->ranges) && sel->ranges.size);
   else if (key == PK_THRESHOLD)
      ok = (bool)(hypredrv_ParseDouble(val, &sel->threshold) && sel->threshold >= 0.0);
   if (ok) *seen |= (uint8_t)(1u << (unsigned)(key - PK_EVERY));
   return ok;
}

static bool
ParseSelectorNode(const YAMLnode *node, DumpSelector_args *out)
{
   uint8_t seen = 0;
   if (!node->children) return false;
   *out = (DumpSelector_args){.basis = PS(BASIS_LINEAR_SYSTEM)};
   for (const YAMLnode *c = node->children; c; c = c->next)
   {
      const char *val = hypredrv_YAMLnodeValue(c);
      PrintKey    key = LookupPrintKey(c->key);
      bool        ok  = false;
      if (key == PK_BASIS)
         ok = LookupNameCI(k_bases, ARRAY_SIZE(k_bases), val, &out->basis);
      else if (key == PK_LEVEL)
         ok = (bool)(hypredrv_ParseInt(val, &out->level) &&
                     (unsigned)out->level < (unsigned)STATS_MAX_LEVELS);
      else ok = ParseSelectionField(&out->selection, &seen, c, key);
      if (!ok) return false;
   }
   bool has_thr = (bool)((seen & SEEN_THRESHOLD) != 0);
   bool has_idx = (bool)((seen & (SEEN_EVERY | SEEN_IDS | SEEN_RANGES)) != 0);
   return (bool)(PS_IS_THR(out->basis) ? (has_thr && !has_idx) : (!has_thr && has_idx));
}

static bool
ApplySelectors(PrintSystem_args *args, const YAMLnode *child)
{
   size_t count = child->children ? hypredrv_YAMLnodeSequenceSize(child) : 0;
   if (!count)
      return PS_FAIL(ERROR_INVALID_VAL,
                     child->children
                        ? "linear_system.print_system.selectors cannot be empty"
                        : "linear_system.print_system.selectors must be a sequence");
   DumpSelector_args *list =
      (DumpSelector_args *)hypredrv_Calloc(count, sizeof(*list), "selector list");
   if (!list) return false;
   size_t idx = 0;
   for (YAMLnode *it = child->children; it; it = it->next)
   {
      if (strcmp(it->key, "-") != 0) continue;
      if (!ParseSelectorNode(it, &list[idx]))
      {
         for (size_t j = 0; j <= idx; j++) SelectionDestroy(&list[j].selection);
         free(list);
         return PS_FAIL(ERROR_INVALID_VAL,
                        "Invalid linear_system.print_system.selectors entry at index %d",
                        (int)idx);
      }
      it->valid = YAML_NODE_VALID;
      idx++;
   }
   SelectorsDestroy(args);
   args->selectors     = list;
   args->num_selectors = count;
   return true;
}

static bool
ApplyChild(PrintSystem_args *args, YAMLnode *child, uint8_t *seen)
{
   static const struct
   {
      const StrIntMap *map;
      size_t           size, offset;
   } k_enums[4] = {
      {NULL, 0, offsetof(PrintSystem_args, enabled)},
      {NULL, 0, offsetof(PrintSystem_args, overwrite)},
      {k_types, ARRAY_SIZE(k_types), offsetof(PrintSystem_args, type)},
      {k_stages, ARRAY_SIZE(k_stages), offsetof(PrintSystem_args, stage_mask)}};
   const char *val   = hypredrv_YAMLnodeValue(child);
   PrintKey    key   = LookupPrintKey(child->key);
   bool        valid = false;
   if (key <= PK_STAGE)
   {
      int iv = 0;
      if (k_enums[key].map)
         valid = LookupNameCI(k_enums[key].map, k_enums[key].size, val, &iv);
      else valid = ParseOnOff(val, &iv);
      if (valid) memcpy((char *)args + k_enums[key].offset, &iv, sizeof(iv));
   }
   else if (key == PK_OUTPUT_DIR)
   {
      valid = (bool)(val != NULL);
      if (valid) snprintf(args->output_dir, sizeof(args->output_dir), "%s", val);
   }
   else if (key == PK_ARTIFACTS)
   {
      valid = ParseArtifactsNode(child, &args->artifacts);
   }
   else if (key == PK_SELECTORS)
   {
      if (!ApplySelectors(args, child)) return false;
      *seen |= SEEN_SELECTORS;
      valid = true;
   }
   else if (key >= PK_EVERY && key <= PK_THRESHOLD)
   {
      valid = ParseSelectionField(&args->selection, seen, child, key);
   }
   else
   {
      return PS_FAIL(ERROR_INVALID_KEY,
                     "Unknown key under linear_system.print_system: '%s'", child->key);
   }
   if (!valid)
      return PS_FAIL(ERROR_INVALID_VAL, "Invalid linear_system.print_system.%s: '%s'",
                     child->key, val ? val : "");
   if (key == PK_IDS || key == PK_RANGES || key == PK_ARTIFACTS)
      for (YAMLnode *it = child->children; it; it = it->next)
         if (!strcmp(it->key, "-")) it->valid = YAML_NODE_VALID;
   child->valid = YAML_NODE_VALID;
   return true;
}

static void
PrintSystemValidateSelection(PrintSystem_args *args, uint8_t seen)
{
   const PrintTypeSpec *spec = &k_type_specs[args->type];
   if ((args->type == PS(TYPE_EVERY_N_SYSTEMS) ||
        args->type == PS(TYPE_EVERY_N_TIMESTEPS)) &&
       !(seen & SEEN_EVERY))
      args->selection.every = 1;
   const char *err = NULL;
   if (args->type == PS(TYPE_ALL) &&
       (seen & (SEEN_EVERY | SEEN_IDS | SEEN_RANGES | SEEN_SELECTORS)))
      err = "type=all cannot be combined with selectors";
   else if (spec->req_seen && !(seen & spec->req_seen))
      err = "type requires its companion selection key";
   else if (args->type != PS(TYPE_SELECTORS) && (seen & SEEN_SELECTORS))
      err = "selectors requires type=selectors";
   else if (!spec->is_threshold && (seen & SEEN_THRESHOLD))
      err = "threshold requires a threshold-based type";
   else if (spec->req_stages && !(args->stage_mask & spec->req_stages))
      err = "type requires a compatible stage";
   if (err) hypredrv_ErrorFail(ERROR_INVALID_VAL, "linear_system.print_system: %s", err);
}

void
hypredrv_PrintSystemSetArgs(void *field, YAMLnode *node)
{
   PrintSystem_args *args = (PrintSystem_args *)field;
   if (!args || !node) return;
   hypredrv_PrintSystemDestroyArgs(args);
   hypredrv_PrintSystemSetDefaultArgs(args);
   if (!node->children)
   {
      const char *val = hypredrv_YAMLnodeValue(node);
      if (val && val[0] && !ParseOnOff(val, &args->enabled))
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "Invalid linear_system.print_system value: '%s'", val);
      return;
   }
   uint8_t seen = 0;
   for (YAMLnode *c = node->children; c; c = c->next)
      if (!ApplyChild(args, c, &seen)) return;
   PrintSystemValidateSelection(args, seen);
}

static bool
PathJoin(char *dst, size_t dst_size, const char *base, const char *leaf)
{
   size_t blen = strlen(base);
   int    n    = snprintf(dst, dst_size, "%s%s%s", base,
                    (blen > 0 && base[blen - 1] != '/') ? "/" : "", leaf);
   return (bool)(n >= 0 && (size_t)n < dst_size);
}

static bool
PathExists(const char *path)
{
   HYPREDRV_STAT_STRUCT st;
   return (bool)(HYPREDRV_STAT(path, &st) == 0);
}

static bool
EnsureDir(const char *path)
{
   if (!path || !path[0]) return false;
   char cur[2 * MAX_FILENAME_LENGTH];
   if (snprintf(cur, sizeof(cur), "%s", path) < 0) return false;
   for (size_t i = 1, len = strlen(cur); i <= len; i++)
   {
      if (cur[i] != '/' && cur[i] != '\0') continue;
      char saved = cur[i];
      cur[i]     = '\0';
      if (cur[0])
      {
         HYPREDRV_STAT_STRUCT st;
         if (HYPREDRV_STAT(cur, &st) != 0)
         {
            if (HYPREDRV_MKDIR(cur, 0775) != 0 && errno != EEXIST) return false;
         }
         else if (!HYPREDRV_STAT_IS_DIR(st.st_mode))
         {
            return false;
         }
      }
      cur[i] = saved;
   }
   return true;
}

typedef enum
{
   DIR_WALK_MAX_ID,
   DIR_WALK_REMOVE
} DirWalkKind;

typedef struct
{
   DirWalkKind kind;
   union
   {
      int         max_id;
      const char *parent;
   } u;
} DirWalk;

static bool RemoveTree(const char *path);

static bool
DirWalkStep(DirWalk *w, const char *name, bool is_dir)
{
   if (w->kind == DIR_WALK_REMOVE)
   {
      char child[2 * MAX_FILENAME_LENGTH];
      return (bool)(PathJoin(child, sizeof(child), w->u.parent, name) &&
                    RemoveTree(child));
   }
   if (is_dir && !strncmp(name, "ls_", 3) && isdigit((unsigned char)name[3]))
   {
      char *end = NULL;
      long  val = strtol(name + 3, &end, 10);
      if (*end == '\0' && val >= 0 && val <= INT_MAX && (int)val > w->u.max_id)
         w->u.max_id = (int)val;
   }
   return true;
}

static int
DirWalkRun(const char *path, DirWalk *w)
{
#ifdef _MSC_VER
   char pattern[2 * MAX_FILENAME_LENGTH];
   if (!PathJoin(pattern, sizeof(pattern), path, "*")) return -2;
   struct _finddata_t ent;
   intptr_t           h = _findfirst(pattern, &ent);
   if (h == -1L) return -1;
   bool ok = true;
   do
      if (strcmp(ent.name, ".") != 0 && strcmp(ent.name, "..") != 0)
         ok = DirWalkStep(w, ent.name, (bool)((ent.attrib & _A_SUBDIR) != 0));
   while (ok && _findnext(h, &ent) == 0);
   _findclose(h);
   return ok ? 0 : -2;
#else
   DIR *dir = NULL;
#ifndef _WIN32
   if (w->kind == DIR_WALK_REMOVE)
   {
      int dfd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
      if (dfd < 0) return -1;
      dir = fdopendir(dfd);
      if (!dir)
      {
         close(dfd);
         return -2;
      }
   }
   else
#endif
   {
      dir = opendir(path);
      if (!dir) return -1;
   }
   const struct dirent *ent = NULL;
   bool                 ok  = true;
   while (ok && (ent = readdir(dir)) != NULL)
      if (strcmp(ent->d_name, ".") != 0 && strcmp(ent->d_name, "..") != 0)
         ok = DirWalkStep(w, ent->d_name, true);
   closedir(dir);
   return ok ? 0 : -2;
#endif
}

static int
FindMaxDumpIndex(const char *base_dir)
{
   DirWalk w = {DIR_WALK_MAX_ID, {.max_id = -1}};
   (void)DirWalkRun(base_dir, &w);
   return w.u.max_id;
}

static bool
RemoveTree(const char *path)
{
   if (!path || !path[0]) return false;
#ifdef _MSC_VER
   HYPREDRV_STAT_STRUCT st;
   if (HYPREDRV_STAT(path, &st) != 0) return (bool)(errno == ENOENT);
   if (!HYPREDRV_STAT_IS_DIR(st.st_mode))
      return (bool)(remove(path) == 0 || errno == ENOENT);
#endif
   DirWalk w  = {DIR_WALK_REMOVE, {.parent = path}};
   int     rc = DirWalkRun(path, &w);
   if (rc == -2) return false;
   if (rc == -1)
   {
      if (errno == ENOENT) return true;
#ifdef _WIN32
      return (bool)(remove(path) == 0 || errno == ENOENT);
#else
      return (bool)(unlink(path) == 0 || errno == ENOENT);
#endif
   }
   return (bool)(HYPREDRV_RMDIR(path) == 0 || errno == ENOENT);
}

/* hypre's IJ writers (HYPRE_IJVectorPrint, and HYPRE_IJMatrixPrint in older hypre)
 * format "<path>.<rank>" into a 255-byte stack buffer without a bounds check. */
static bool
HyprePrintNameFits(const char *path)
{
   enum
   {
      HYPRE_PRINT_NAME_BUFFER = 255,
      HYPRE_PRINT_NAME_MARGIN = 16
   };
   size_t len = strlen(path);
   if (len + HYPRE_PRINT_NAME_MARGIN < (size_t)HYPRE_PRINT_NAME_BUFFER) return true;
   hypredrv_ErrorFail(ERROR_INVALID_VAL,
                      "Output path is %zu characters long; hypre's IJ writers accept at "
                      "most %d: '%s'",
                      len, HYPRE_PRINT_NAME_BUFFER - HYPRE_PRINT_NAME_MARGIN - 1, path);
   return false;
}

static void
LinearSystemMakeDumpDir(MPI_Comm comm, char *run_dir, size_t run_dir_size)
{
   int myid = 0;
   MPI_Comm_rank(comm, &myid);
   if (!myid)
   {
      const char *root = "hypre-data";
      if (!PathExists(root)) (void)HYPREDRV_MKDIR(root, 0775);
      snprintf(run_dir, run_dir_size, "%s/ls_%05d", root, FindMaxDumpIndex(root) + 1);
      if (!PathExists(run_dir)) (void)HYPREDRV_MKDIR(run_dir, 0775);
   }
   MPI_Bcast(run_dir, (int)run_dir_size, MPI_CHAR, 0, comm);
}

void
hypredrv_LinearSystemPrintData(MPI_Comm comm, LS_args *args, HYPRE_IJMatrix mat_A,
                               HYPRE_IJVector vec_b, const IntArray *dofmap)
{
   const char *bases[3] = {
      (args && args->matrix_basename[0]) ? args->matrix_basename : "IJ.out.A",
      (args && args->rhs_basename[0]) ? args->rhs_basename : "IJ.out.b",
      (args && args->dofmap_basename[0]) ? args->dofmap_basename : "dofmap"};
   bool use_dir = (bool)(!args || (!args->matrix_basename[0] && !args->rhs_basename[0] &&
                                   !args->dofmap_basename[0]));
   char run_dir[256] = "";
   if (use_dir) LinearSystemMakeDumpDir(comm, run_dir, sizeof(run_dir));
   const int max_base = (int)(MAX_FILENAME_LENGTH - 1 - strlen(".out"));
   char      paths[3][2 * MAX_FILENAME_LENGTH];
   for (int i = 0; i < 3; i++)
      snprintf(paths[i], sizeof(paths[i]), "%s%s%.*s.out", run_dir, use_dir ? "/" : "",
               max_base, bases[i]);
   if (mat_A)
   {
      if (HyprePrintNameFits(paths[0])) HYPRE_IJMatrixPrint(mat_A, paths[0]);
   }
   else
   {
      hypredrv_ErrorFail(ERROR_FILE_NOT_FOUND, "Matrix not set; skipping matrix print.");
   }
   if (vec_b)
   {
      if (HyprePrintNameFits(paths[1])) HYPRE_IJVectorPrint(vec_b, paths[1]);
   }
   else
   {
      hypredrv_ErrorFail(ERROR_FILE_NOT_FOUND, "RHS not set; skipping vector print.");
   }
   if (dofmap && dofmap->data) hypredrv_IntArrayWriteAsciiByRank(comm, dofmap, paths[2]);
}

static int
SelectorBasisValue(const DumpSelector_args *sel, const PrintSystemContext *ctx)
{
   if (sel->basis == PS(BASIS_TIMESTEP)) return ctx->timestep_index;
   if (sel->basis == PS(BASIS_LEVEL))
      return (unsigned)sel->level < (unsigned)STATS_MAX_LEVELS
                ? ctx->level_ids[sel->level]
                : -1;
   return ctx->system_index;
}

static double
MetricValue(int basis, const PrintSystemContext *ctx)
{
   if (basis == PS(BASIS_ITERATIONS))
      return ctx->last_iter >= 0 ? (double)ctx->last_iter : -1.0;
   if (basis == PS(BASIS_SETUP_TIME)) return ctx->last_setup_time;
   if (basis == PS(BASIS_SOLVE_TIME)) return ctx->last_solve_time;
   return -1.0;
}

static bool
SelectorMatches(const DumpSelector_args *sel, const PrintSystemContext *ctx)
{
   if (PS_IS_THR(sel->basis))
   {
      double m = MetricValue(sel->basis, ctx);
      return (bool)(m >= 0.0 && m >= sel->selection.threshold);
   }
   int val = SelectorBasisValue(sel, ctx);
   if (val < 0) return false;
   if ((sel->selection.every > 0 && (val % sel->selection.every) == 0) ||
       hypredrv_IntArrayEntryExists(sel->selection.ids, val))
      return true;
   for (size_t i = 0; sel->selection.ranges.data && i < sel->selection.ranges.size; i++)
      if (val >= sel->selection.ranges.data[i].begin &&
          val <= sel->selection.ranges.data[i].end)
         return true;
   return false;
}

#define DUMP_RET(res, ...) \
   (hypredrv_FormatReason(reason, reason_size, __VA_ARGS__), (res))

static bool
ShouldDumpDetailed(const PrintSystem_args *cfg, const PrintSystemContext *ctx,
                   char *reason, size_t reason_size)
{
   reason[0] = '\0';
   if (!cfg->enabled) return DUMP_RET(false, "%s", "print_system disabled");
   if ((unsigned)ctx->stage > (unsigned)PS(STAGE_APPLY) ||
       !(cfg->stage_mask & (1 << ctx->stage)))
      return DUMP_RET(false, "stage '%s' not selected", PS_STAGE_NAME(ctx->stage));
   if ((unsigned)cfg->type > (unsigned)PS(TYPE_SELECTORS))
      return DUMP_RET(false, "unknown type=%d", cfg->type);
   if (cfg->type == PS(TYPE_ALL)) return DUMP_RET(true, "%s", "type=all");
   if (cfg->type == PS(TYPE_SELECTORS))
   {
      for (size_t i = 0; cfg->selectors && i < cfg->num_selectors; i++)
      {
         const DumpSelector_args *sel = &cfg->selectors[i];
         if (!SelectorMatches(sel, ctx)) continue;
         if (PS_IS_THR(sel->basis))
            return DUMP_RET(true,
                            "selector[%zu] basis=%s metric_value=%.2e threshold=%.2e", i,
                            PS_BASIS_NAME(sel->basis), MetricValue(sel->basis, ctx),
                            sel->selection.threshold);
         return DUMP_RET(true, "selector[%zu] basis=%s level=%d basis_value=%d", i,
                         PS_BASIS_NAME(sel->basis), sel->level,
                         SelectorBasisValue(sel, ctx));
      }
      return DUMP_RET(false,
                      cfg->num_selectors ? "no selector matched (count=%zu)"
                                         : "selectors list is empty",
                      cfg->num_selectors);
   }
   const PrintTypeSpec *spec = &k_type_specs[cfg->type];
   DumpSelector_args    sel  = {.basis = spec->basis};
   if (spec->is_threshold)
   {
      sel.selection.threshold = cfg->selection.threshold;
      hypredrv_FormatReason(reason, reason_size, "%s=%.3e threshold=%.3e",
                            k_types[cfg->type].str, MetricValue(spec->basis, ctx),
                            cfg->selection.threshold);
   }
   else if (cfg->type == PS(TYPE_IDS))
   {
      sel.selection.ids = cfg->selection.ids;
      hypredrv_FormatReason(reason, reason_size, "system_index=%d ids_size=%zu",
                            ctx->system_index,
                            cfg->selection.ids ? cfg->selection.ids->size : 0);
   }
   else if (cfg->type == PS(TYPE_RANGES))
   {
      sel.selection.ranges = cfg->selection.ranges;
      hypredrv_FormatReason(reason, reason_size, "system_index=%d ranges_size=%zu",
                            ctx->system_index, cfg->selection.ranges.size);
   }
   else
   {
      sel.selection.every = cfg->selection.every;
      hypredrv_FormatReason(reason, reason_size, "%s=%d every=%d",
                            cfg->type == PS(TYPE_EVERY_N_TIMESTEPS) ? "timestep_index"
                                                                    : "system_index",
                            SelectorBasisValue(&sel, ctx), cfg->selection.every);
   }
   return SelectorMatches(&sel, ctx);
}
#undef DUMP_RET

static void
DumpDirObjectToken(const char *object_name, char *token, size_t size)
{
   size_t di = 0;
   for (size_t si = 0; object_name && object_name[si] && di + 1 < size; si++)
   {
      unsigned char ch = (unsigned char)object_name[si];
      token[di++]      = (isalnum(ch) || ch == '_' || ch == '-') ? (char)ch : '_';
   }
   if (!di) snprintf(token, size, "%s", "unnamed");
   else token[di] = '\0';
}

static bool
ChooseDumpDirLocal(PrintSystem_args *cfg, const char *object_name, char *dump_dir,
                   size_t dump_dir_size)
{
   char token[MAX_FILENAME_LENGTH], base_dir[2 * MAX_FILENAME_LENGTH];
   DumpDirObjectToken(object_name, token, sizeof(token));
   const char *root = cfg->output_dir[0] ? cfg->output_dir : "hypre-dumps";
   if (!PathJoin(base_dir, sizeof(base_dir), root, token)) return false;
   if (cfg->overwrite && !cfg->overwrite_prepared)
   {
      if (PathExists(base_dir) && !RemoveTree(base_dir)) return false;
      cfg->next_dump_index    = 0;
      cfg->overwrite_prepared = 1;
   }
   if (!EnsureDir(base_dir)) return false;
   char leaf[32];
   int  idx = cfg->overwrite ? cfg->next_dump_index++ : FindMaxDumpIndex(base_dir) + 1;
   if (idx < 0) return false;
   do
   {
      snprintf(leaf, sizeof(leaf), "ls_%05d", idx++);
      if (!PathJoin(dump_dir, dump_dir_size, base_dir, leaf)) return false;
      if (cfg->overwrite)
         return (bool)((!PathExists(dump_dir) || RemoveTree(dump_dir)) &&
                       EnsureDir(dump_dir));
   } while (PathExists(dump_dir));
   return EnsureDir(dump_dir);
}

static bool
ChooseDumpDir(MPI_Comm comm, PrintSystem_args *cfg, const char *object_name,
              char *dump_dir, size_t dump_dir_size)
{
   int mypid = 0, ok = 0;
   MPI_Comm_rank(comm, &mypid);
   if (!mypid) ok = (int)ChooseDumpDirLocal(cfg, object_name, dump_dir, dump_dir_size);
   MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
   if (!ok)
   {
      dump_dir[0] = '\0';
      return false;
   }
   MPI_Bcast(dump_dir, (int)dump_dir_size, MPI_CHAR, 0, comm);
   return EnsureDir(dump_dir);
}

static void
WriteMetadataAndIndex(MPI_Comm comm, const PrintSystem_args *cfg,
                      const PrintSystemContext *ctx, const char *dump_dir,
                      const char *object_name, int ls_id)
{
   int mypid = 0;
   MPI_Comm_rank(comm, &mypid);
   if (mypid) return;
   const char *obj   = object_name ? object_name : "unnamed";
   const char *stage = PS_STAGE_NAME(ctx->stage);
   char        path[2 * MAX_FILENAME_LENGTH], parent[2 * MAX_FILENAME_LENGTH];
   if ((cfg->artifacts & PS(ARTIFACT_METADATA)) &&
       PathJoin(path, sizeof(path), dump_dir, "metadata.txt"))
   {
      FILE *fp = hypredrv_FopenCreateRestricted(path, 0, 0);
      if (fp)
      {
         fprintf(fp,
                 "object_name=%s\nstage=%s\nsystem_index=%d\nstats_ls_id=%d\n"
                 "timestep_index=%d\nlast_iter=%d\nlast_setup_time=%.17g\n"
                 "last_solve_time=%.17g\nvariant_index=%d\nrepetition_index=%d\n"
                 "artifacts_mask=%d\n",
                 obj, stage, ctx->system_index, ctx->stats_ls_id, ctx->timestep_index,
                 ctx->last_iter, ctx->last_setup_time, ctx->last_solve_time,
                 ctx->variant_index, ctx->repetition_index, cfg->artifacts);
         for (int lvl = 0; lvl < STATS_MAX_LEVELS; lvl++)
            fprintf(fp, "level_%d_id=%d\n", lvl, ctx->level_ids[lvl]);
         fclose(fp);
      }
      HYPREDRV_LOG_COMMF(3, comm, object_name, ls_id,
                         "print_system write metadata: %s/metadata.txt", dump_dir);
   }
   if (snprintf(parent, sizeof(parent), "%s", dump_dir) < (int)sizeof(parent))
   {
      char *slash = strrchr(parent, '/');
      if (slash && slash != parent)
      {
         *slash   = '\0';
         FILE *fp = PathJoin(path, sizeof(path), parent, "systems_index.txt")
                       ? hypredrv_FopenCreateRestricted(path, 1, 0)
                       : NULL;
         if (fp)
         {
            fprintf(fp,
                    "%s (object=%s stage=%s system=%d stats_ls=%d timestep=%d "
                    "last_iter=%d last_setup=%.2e last_solve=%.2e variant=%d "
                    "repetition=%d)\n",
                    slash + 1, obj, stage, ctx->system_index, ctx->stats_ls_id,
                    ctx->timestep_index, ctx->last_iter, ctx->last_setup_time,
                    ctx->last_solve_time, ctx->variant_index, ctx->repetition_index);
            fclose(fp);
         }
      }
   }
   HYPREDRV_LOG_COMMF(3, comm, object_name, ls_id,
                      "print_system append systems index: %s", dump_dir);
}

typedef enum
{
   ART_MATRIX,
   ART_VECTOR,
   ART_DOFMAP
} ArtifactKind;

typedef struct
{
   const char *filename, *label, *null_note;
   union
   {
      HYPRE_IJMatrix  matrix;
      HYPRE_IJVector  vector;
      const IntArray *dofmap;
   } u;
   int          bit;
   ArtifactKind kind;
} PrintSystemArtifact;

static uint32_t
WriteArtifact(MPI_Comm comm, const PrintSystemArtifact *art, int mask,
              const char *dump_dir, const char *object_name, int ls_id)
{
   if (!(mask & art->bit)) return ERROR_NONE;
   bool missing = false;
   if (art->kind == ART_MATRIX) missing = (bool)!art->u.matrix;
   else if (art->kind == ART_VECTOR) missing = (bool)!art->u.vector;
   else missing = (bool)(!art->u.dofmap || !art->u.dofmap->data);
   if (missing)
   {
      HYPREDRV_LOG_COMMF(3, comm, object_name, ls_id, "print_system skip %s: %s",
                         art->label, art->null_note);
      return ERROR_NONE;
   }
   char path[2 * MAX_FILENAME_LENGTH];
   if (!PathJoin(path, sizeof(path), dump_dir, art->filename))
      return hypredrv_ErrorFail(ERROR_FILE_NOT_FOUND,
                                "print_system path too long for %s artifact", art->label);
   HYPREDRV_LOG_COMMF(3, comm, object_name, ls_id, "print_system write %s: %s",
                      art->label, path);
   if (art->kind == ART_DOFMAP)
      return hypredrv_IntArrayWriteAsciiByRank(comm, art->u.dofmap, path);
   if (!HyprePrintNameFits(path)) return hypredrv_ErrorCodeGet();
   HYPRE_Int ierr = art->kind == ART_MATRIX ? HYPRE_IJMatrixPrint(art->u.matrix, path)
                                            : HYPRE_IJVectorPrint(art->u.vector, path);
   return ierr ? hypredrv_ErrorFail(ERROR_HYPRE_INTERNAL,
                                    "Could not write %s artifact to %s", art->label, path)
               : ERROR_NONE;
}

#define PRINT_ART(lbl, note, fld, ptr, bit, k) \
   {lbl ".out", (lbl), (note), {.fld = (ptr)}, PS(ARTIFACT_##bit), ART_##k}

uint32_t
hypredrv_LinearSystemDumpScheduled(MPI_Comm comm, LS_args *args, HYPRE_IJMatrix mat_A,
                                   HYPRE_IJMatrix mat_M, HYPRE_IJVector vec_b,
                                   HYPRE_IJVector vec_x0, HYPRE_IJVector vec_xref,
                                   HYPRE_IJVector vec_x, const IntArray *dofmap,
                                   const PrintSystemContext *ctx, const char *object_name)
{
   if (!args || !ctx) return ERROR_NONE;
   PrintSystem_args *cfg   = &args->print_system;
   int               ls_id = ctx->stats_ls_id >= 0 ? ctx->stats_ls_id : ctx->system_index;
   const char       *type_name = (unsigned)cfg->type <= (unsigned)PS(TYPE_SELECTORS)
                                    ? k_types[cfg->type].str
                                    : "unknown";
   char              reason[160];
   bool              should = ShouldDumpDetailed(cfg, ctx, reason, sizeof(reason));
   HYPREDRV_LOG_COMMF(3, comm, object_name, ls_id,
                      "print_system evaluate: stage=%s type=%s artifacts=0x%x "
                      "system_index=%d timestep_index=%d variant=%d repetition=%d (%s)",
                      PS_STAGE_NAME(ctx->stage), type_name, cfg->artifacts,
                      ctx->system_index, ctx->timestep_index, ctx->variant_index,
                      ctx->repetition_index, reason);
   if (!should)
   {
      HYPREDRV_LOG_COMMF(3, comm, object_name, ls_id,
                         "print_system skip: selection did not match");
      return ERROR_NONE;
   }
   char dump_dir[2 * MAX_FILENAME_LENGTH];
   if (!ChooseDumpDir(comm, cfg, object_name, dump_dir, sizeof(dump_dir)))
   {
      HYPREDRV_LOG_COMMF(2, comm, object_name, ls_id,
                         "print_system failed: cannot create dump directory");
      return hypredrv_ErrorFail(
         ERROR_FILE_NOT_FOUND,
         "Failed to create dump directory for linear_system.print_system");
   }
   HYPREDRV_LOG_COMMF(2, comm, object_name, ls_id, "print_system dump dir: %s", dump_dir);
   const PrintSystemArtifact artifacts[] = {
      PRINT_ART("matrix", "matrix object is NULL", matrix, mat_A, MATRIX, MATRIX),
      PRINT_ART("precmat", "preconditioner matrix is NULL", matrix, mat_M, PRECMAT,
                MATRIX),
      PRINT_ART("rhs", "rhs vector is NULL", vector, vec_b, RHS, VECTOR),
      PRINT_ART("x0", "initial guess vector is NULL", vector, vec_x0, X0, VECTOR),
      PRINT_ART("xref", "reference solution is NULL", vector, vec_xref, XREF, VECTOR),
      PRINT_ART("solution", "solution vector is NULL", vector, vec_x, SOLUTION, VECTOR),
      PRINT_ART("dofmap", "dofmap is NULL", dofmap, dofmap, DOFMAP, DOFMAP)};
   for (size_t i = 0; i < ARRAY_SIZE(artifacts); i++)
   {
      uint32_t st =
         WriteArtifact(comm, &artifacts[i], cfg->artifacts, dump_dir, object_name, ls_id);
      if (st) return st;
   }
   WriteMetadataAndIndex(comm, cfg, ctx, dump_dir, object_name, ls_id);
   HYPREDRV_LOG_COMMF(2, comm, object_name, ls_id, "print_system dump complete");
   return ERROR_NONE;
}

int
hypredrv_PrintSystemNeedsTimestepSchedule(const PrintSystem_args *cfg)
{
   if (!cfg || !cfg->enabled) return 0;
   if (cfg->type == PS(TYPE_EVERY_N_TIMESTEPS)) return 1;
   if (cfg->type != PS(TYPE_SELECTORS) || !cfg->selectors) return 0;
   for (size_t i = 0; i < cfg->num_selectors; i++)
      if (cfg->selectors[i].basis == PS(BASIS_TIMESTEP)) return 1;
   return 0;
}
