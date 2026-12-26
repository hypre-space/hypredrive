/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/yaml.h"
#include <limits.h>
#include <stdint.h>
#include "internal/field.h"

#define YAML_FAIL(ret, code, ...) (hypredrv_ErrorFail((code), __VA_ARGS__), (ret))

enum
{
   YAML_LINE_INITIAL_CAPACITY   = 1024,
   YAML_INCLUDE_MAX_DEPTH       = 16,
   YAML_SEQ_MAX_NESTING         = 32,
   YAML_EXPANDED_TEXT_MAX_BYTES = 8 * 1024 * 1024,
   YAML_MAX_OVERRIDE_SEGMENTS   = 64
};

/* Open compact sequence items ("- key: value"). The keys of such an item start at the
 * column after "- ", which is not on the base-indent grid unless the base is 2. Each
 * entry maps raw columns inside the item onto that grid (see YAMLseqNormalize). */
typedef struct
{
   int count;
   struct
   {
      int dash, key, norm; /* raw dash column, raw key column, normalized dash column */
   } item[YAML_SEQ_MAX_NESTING];
} YAMLseqStack;

/* One frame per file being read or expanded. Frames live on the C stack and chain to
 * the including file, so depth and cycle checks walk the chain. */
typedef struct YAMLfile
{
   const char            *path;
   const struct YAMLfile *up;
   int                    base, prev; /* indentation state while reading the file */
   YAMLseqStack           seq;
} YAMLfile;

typedef struct
{
   char  *root_dir; /* includes may not escape this directory */
   char  *text;
   size_t len, cap, bytes;
   int    base_indent;
} YAMLreader;

typedef struct
{
   const char *suffix;
   uint32_t    error_mask;
} YAMLValiditySpec;

static const YAMLValiditySpec k_validity_specs[] = {
   [YAML_NODE_UNKNOWN]         = {" <-- * INVALID ENTRY *", ERROR_NONE},
   [YAML_NODE_VALID]           = {"", ERROR_NONE},
   [YAML_NODE_INVALID_KEY]     = {" <-- * INVALID KEY *",
                                  ERROR_INVALID_KEY | ERROR_MAYBE_INVALID_VAL},
   [YAML_NODE_INVALID_VAL]     = {" <-- * INVALID VALUE *", ERROR_INVALID_VAL},
   [YAML_NODE_UNEXPECTED_VAL]  = {" <-- * UNEXPECTED VALUE *", ERROR_UNEXPECTED_VAL},
   [YAML_NODE_INVALID_INDENT]  = {" <-- * INVALID INDENTATION *",
                                  ERROR_YAML_INVALID_INDENT},
   [YAML_NODE_INVALID_DIVISOR] = {" <-- * INVALID DIVISOR *",
                                  ERROR_YAML_INVALID_DIVISOR}};

static bool
YAMLfileEnter(const YAMLfile *file, const char *kind)
{
   int  depth = 0;
   bool cycle = false;
   for (const YAMLfile *f = file->up; f; f = f->up)
   {
      depth++;
      cycle |= !strcmp(f->path, file->path);
   }
   if (depth >= YAML_INCLUDE_MAX_DEPTH)
      return YAML_FAIL(false, ERROR_OUT_OF_BOUNDS, "YAML %s depth exceeded max depth %d",
                       kind, YAML_INCLUDE_MAX_DEPTH);
   if (cycle)
      return YAML_FAIL(false, ERROR_INVALID_VAL, "YAML include cycle detected at '%s'",
                       file->path);
   return true;
}

static bool
YAMLreaderRoot(YAMLreader *rd, const char *dirname)
{
   const char *dir = (dirname && dirname[0]) ? dirname : ".";
   rd->root_dir    = hypredrv_Realpath(dir);
   if (!rd->root_dir)
      return YAML_FAIL(false, ERROR_FILE_NOT_FOUND,
                       "Failed to resolve YAML root directory '%s'", dir);
   return true;
}

static char *
YAMLresolvePath(const YAMLreader *rd, const char *dirname, const char *basename)
{
   if (basename[0] == '/')
      return YAML_FAIL(NULL, ERROR_INVALID_VAL,
                       "Absolute include paths are not allowed: '%s'", basename);
   char *combined = NULL;
   hypredrv_CombineFilename((dirname && dirname[0]) ? dirname : ".", basename, &combined);
   if (!combined)
      return YAML_FAIL(NULL, ERROR_ALLOCATION,
                       "Failed to construct include path for '%s'", basename);
   char *resolved = hypredrv_Realpath(combined);
   if (!resolved)
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_NOT_FOUND);
      hypredrv_ErrorMsgAddInvalidFilename(combined);
   }
   else if (!hypredrv_PathIsUnderRoot(resolved, rd->root_dir))
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Include path escapes YAML root: '%s'",
                         resolved);
      free(resolved);
      resolved = NULL;
   }
   free(combined);
   return resolved;
}

/* Drops the line ending and any comment. As in YAML, '#' starts a comment only at the
 * start of the line or after a space or tab, and never inside a quoted scalar. A quote
 * opens a scalar only at its start (after a space, a tab, '[', '{', ',' or ':'), so an
 * apostrophe inside a plain word does not hide a later comment. */
static void
YAMLlineStrip(char *line)
{
   size_t len = strlen(line);
   while (len && strchr("\r\n", line[len - 1])) line[--len] = '\0';
   char quote = '\0';
   for (size_t i = 0; i < len; i++)
   {
      char c = line[i], prev = i ? line[i - 1] : ' ';
      if (quote)
      {
         if (quote == '"' && c == '\\' && i + 1 < len) i++;
         else if (quote == '\'' && c == '\'' && i + 1 < len && line[i + 1] == '\'') i++;
         else if (c == quote) quote = '\0';
      }
      else if ((c == '"' || c == '\'') && strchr(" \t[{,:", prev))
      {
         quote = c;
      }
      else if (c == '#' && strchr(" \t", prev))
      {
         line[i] = '\0';
         return;
      }
   }
}

/* Reads one line of any length into *buf, growing it as needed. Returns 1 for a line,
 * 0 at end of file, and -1 after reporting an error. */
static int
YAMLreadLine(FILE *fp, char **buf, size_t *cap)
{
   size_t len = 0;
   if (!*buf)
   {
      *buf = (char *)hypredrv_Malloc(YAML_LINE_INITIAL_CAPACITY, "YAML line buffer");
      if (!*buf) return -1;
      *cap = YAML_LINE_INITIAL_CAPACITY;
   }
   while (fgets(*buf + len, (int)(*cap - len), fp))
   {
      len += strlen(*buf + len);
      if ((len && (*buf)[len - 1] == '\n') || len + 1 < *cap) return 1;
      if (*cap >= (size_t)YAML_EXPANDED_TEXT_MAX_BYTES)
         return YAML_FAIL(-1, ERROR_OUT_OF_BOUNDS, "YAML line exceeds %d bytes limit",
                          YAML_EXPANDED_TEXT_MAX_BYTES);
      size_t next_cap = (*cap <= (size_t)YAML_EXPANDED_TEXT_MAX_BYTES / 2)
                           ? (*cap * 2)
                           : (size_t)YAML_EXPANDED_TEXT_MAX_BYTES;
      char  *grown    = (char *)realloc(*buf, next_cap);
      if (!grown)
         return YAML_FAIL(-1, ERROR_ALLOCATION, "Failed to allocate YAML line buffer");
      *buf = grown;
      *cap = next_cap;
   }
   return len > 0;
}

static void
YAMLStripQuotes(char *s, bool allow_single)
{
   size_t len = strlen(s);
   if (len < 2 || s[0] != s[len - 1]) return;
   char q = s[0];
   if (q != '"' && !(allow_single && q == '\'')) return;
   size_t out = 0;
   for (size_t i = 1; i + 1 < len; i++)
   {
      if (q == '\'' && s[i] == '\'' && i + 2 < len && s[i + 1] == '\'') i++;
      else if (q == '"' && s[i] == '\\' && i + 2 < len &&
               (s[i + 1] == '"' || s[i + 1] == '\\'))
         i++;
      s[out++] = s[i];
   }
   s[out] = '\0';
}

#define YAML_IS_SEQ(s) ((s)[0] == '-' && ((s)[1] == '\0' || (s)[1] == ' '))

static void      YAMLincludePathNormalize(char *path);
static YAMLnode *YAMLnodeCreate(const char *key, const char *val, int level,
                                bool include_path);

static int
YAMLlineIndentWidth(const char *line)
{
   size_t pos = strspn(line, " ");
   if (line[pos] == '\t')
      return YAML_FAIL(-1, ERROR_YAML_MIXED_INDENT,
                       "Tab characters are not allowed in YAML input!");
   return (int)pos;
}

/* Returns the column a line at raw column pos would have if every compact sequence
 * item put its keys one base step right of its dash, and opens an item when the line
 * is one. Inside an item, the item's keys map to dash + step and deeper lines keep
 * their offset from the keys. A deeper line that is not a whole number of steps from
 * the keys but sits on the absolute grid keeps its raw column, as before compact items
 * were mapped. Anything else comes back off the grid, so the caller rejects it. */
static int
YAMLseqNormalize(YAMLseqStack *st, int step, const char *content, int pos)
{
   while (st->count && pos <= st->item[st->count - 1].dash) st->count--;
   if (step <= 0) return pos;
   int norm = pos;
   if (st->count)
   {
      int dash = st->item[st->count - 1].dash, key = st->item[st->count - 1].key;
      int base = st->item[st->count - 1].norm + step, rel = pos - key;
      if (rel < 0) norm = base - 1;
      else if (rel % step == 0) norm = base + rel;
      else if (dash == base - step && pos % step == 0 && pos >= base + step) norm = pos;
      else norm = base + rel;
   }
   if (norm % step == 0 && YAML_IS_SEQ(content) && st->count < YAML_SEQ_MAX_NESTING)
   {
      const char *rest = content + 1 + strspn(content + 1, " ");
      if (*rest && *rest != '{' && strchr(rest, ':'))
      {
         st->item[st->count].dash   = pos;
         st->item[st->count].key    = pos + (int)(rest - content);
         st->item[st->count++].norm = norm;
      }
   }
   return norm;
}

static bool
YAMLindentCheck(YAMLfile *file, int *shared_base, const char *content, int pos)
{
   if (pos > 0 && file->base == -1)
   {
      *shared_base = file->base = pos;
      if (pos < 2)
         return YAML_FAIL(false, ERROR_YAML_INVALID_BASE_INDENT,
                          "Base indentation in YAML input must be at least 2 spaces");
   }
   pos = YAMLseqNormalize(&file->seq, file->base, content, pos);
   if (pos <= 0) return true;
   if (file->base > 0 && pos % file->base != 0)
      return YAML_FAIL(false, ERROR_YAML_INCONSISTENT_INDENT,
                       "Inconsistent indentation detected in YAML input!%s",
                       (file->seq.count && file->base != 2)
                          ? " Keys of a compact sequence item ('- key:') start two "
                            "columns after the dash; nest their entries in whole "
                            "indentation steps from there."
                          : "");
   if (file->prev >= 0 && pos > file->prev &&
       pos - file->prev > file->base * (YAML_IS_SEQ(content) ? 4 : 2))
      return YAML_FAIL(false, ERROR_YAML_INVALID_INDENT_JUMP,
                       "Invalid indentation jump detected in YAML input!");
   file->prev = pos;
   return true;
}

static bool
YAMLtextAppend(YAMLreader *rd, const char *line, size_t pad)
{
   size_t extra = pad + strlen(line) + 1u;
   if (extra > (size_t)YAML_EXPANDED_TEXT_MAX_BYTES - rd->bytes)
      return YAML_FAIL(false, ERROR_OUT_OF_BOUNDS, "Expanded YAML exceeds %d bytes limit",
                       YAML_EXPANDED_TEXT_MAX_BYTES);
   rd->bytes += extra;
   if (rd->cap < rd->len + extra + 1)
   {
      while (rd->cap < rd->len + extra + 1) rd->cap *= 2;
      char *buf = (char *)realloc(rd->text, rd->cap);
      if (!buf)
         return YAML_FAIL(false, ERROR_ALLOCATION, "Failed to allocate YAML text buffer");
      rd->text = buf;
   }
   memset(rd->text + rd->len, ' ', pad);
   snprintf(rd->text + rd->len + pad, extra - pad + 1, "%s\n", line);
   rd->len += extra;
   return true;
}

static bool
YAMLextractIncludePath(const char *content, char **inc_out)
{
   *inc_out = NULL;
   if (strncmp(content, "include:", 8) != 0) return true;
   const char *raw = content + 8 + strspn(content + 8, " ");
   if (!*raw) return true;
   char *inc = strdup(raw);
   if (!inc)
   {
      hypredrv_ErrorFail(ERROR_ALLOCATION, "Failed to copy YAML include path");
      return false;
   }
   YAMLincludePathNormalize(inc);
   *inc_out = inc;
   return true;
}

/* Appends the lines of a file to rd->text, each shifted right by pad columns. An
 * include line splices its file in at the include line's own column. */
static void
YAMLreadFile(YAMLreader *rd, const YAMLfile *up, const char *dirname,
             const char *basename, int pad)
{
   char *path = YAMLresolvePath(rd, dirname, basename);
   if (!path) return;
   YAMLfile here = {path, up, rd->base_indent, -1, {0}};
   if (YAMLfileEnter(&here, "include"))
   {
      FILE  *fp   = fopen(path, "r");
      char  *line = NULL, *dir = NULL, *base = NULL;
      size_t cap     = 0;
      bool   discard = false;
      int    got     = 0;
      if (!fp)
      {
         hypredrv_ErrorCodeSet(ERROR_FILE_NOT_FOUND);
         hypredrv_ErrorMsgAddInvalidFilename(path);
      }
      hypredrv_SplitFilename(path, &dir, &base);
      while (fp && (got = YAMLreadLine(fp, &line, &cap)) > 0)
      {
         YAMLlineStrip(line);
         /* Blank and comment-only lines carry no indentation, whatever their spaces */
         if (!line[strspn(line, " ")]) continue;
         int pos = YAMLlineIndentWidth(line);
         if (pos < 0 || !YAMLindentCheck(&here, &rd->base_indent, line + pos, pos))
         {
            discard = true;
            break;
         }
         const char *content = line + pos;
         if (!YAML_IS_SEQ(content) && !strchr(content, ':')) continue;
         char *inc = NULL;
         if (!YAMLextractIncludePath(content, &inc))
         {
            discard = true;
            break;
         }
         if (inc && *inc)
         {
            YAMLreadFile(rd, &here, dir, inc, pad + pos);
            free(inc);
            if (hypredrv_ErrorCodeActive()) break;
         }
         else
         {
            bool appended = YAMLtextAppend(rd, line, (size_t)pad);
            free(inc);
            if (!appended)
            {
               discard = true;
               break;
            }
         }
      }
      if (discard || got < 0)
      {
         free(rd->text);
         rd->text = NULL;
         rd->len  = 0;
      }
      if (fp) fclose(fp);
      free(line);
      free(base);
      free(dir);
   }
   free(path);
}

void
hypredrv_YAMLtextRead(const char *dirname, const char *basename, int level,
                      int *base_indent_ptr, size_t *length_ptr, char **text_ptr)
{
   YAMLreader rd  = {.text        = *text_ptr,
                     .len         = *length_ptr,
                     .cap         = *length_ptr + 1,
                     .base_indent = *base_indent_ptr};
   int        pad = level > 0 ? level * (rd.base_indent > 0 ? rd.base_indent : 2) : 0;
   if (YAMLreaderRoot(&rd, dirname)) YAMLreadFile(&rd, NULL, dirname, basename, pad);
   *base_indent_ptr = rd.base_indent;
   *length_ptr      = rd.len;
   *text_ptr        = rd.text;
   free(rd.root_dir);
}

static void
YAMLnodeCheckSourceMapping(YAMLnode *node)
{
   for (const YAMLnode *sib = node->parent->children; sib != node; sib = sib->next)
   {
      if (sib->source_indent >= 0 && node->source_indent >= 0 &&
          sib->source_indent != node->source_indent)
         node->valid = YAML_NODE_INVALID_INDENT;
      if (strcmp(node->key, "-") != 0 && strcmp(sib->key, node->key) == 0)
      {
         fprintf(stderr, "WARNING: duplicate YAML key '%s'; last value wins\n",
                 node->key);
         break;
      }
   }
}

static void
YAMLnodeValidateMap(YAMLnode *node, StrIntMapArray map_array)
{
   node->avail_vals = map_array;
   int mapped       = 0;
   if (!hypredrv_StrIntMapArrayLookup(map_array, node->val, &mapped))
   {
      node->valid = YAML_NODE_INVALID_VAL;
      return;
   }
   char buf[32];
   snprintf(buf, sizeof(buf), "%d", mapped);
   free(node->mapped_val);
   node->mapped_val = strdup(buf);
   if (node->mapped_val) node->valid = YAML_NODE_VALID;
   else hypredrv_AllocationFailure("YAML mapped value");
}

size_t
hypredrv_YAMLnodeValidateSchema(YAMLnode *node, StrArray keys,
                                YAMLGetValidValuesFunc get_vals)
{
   if (!strcmp(node->key, "-"))
   {
      node->valid = YAML_NODE_VALID;
      return SIZE_MAX;
   }
   if (node->valid == YAML_NODE_INVALID_DIVISOR ||
       node->valid == YAML_NODE_INVALID_INDENT)
      return SIZE_MAX;
   size_t field = 0;
   while (field < keys.size && strcmp(keys.data[field], node->key) != 0) field++;
   bool           known = field < keys.size;
   StrIntMapArray map   = STR_INT_MAP_ARRAY_VOID();
   if (known || !strcmp(node->key, "type")) map = get_vals(node->key);
   if (map.size > 0)
   {
      YAMLnodeValidateMap(node, map);
   }
   else if (known)
   {
      if (!node->mapped_val) node->mapped_val = strdup(node->val);
      node->valid = YAML_NODE_VALID;
   }
   else
   {
      node->avail_keys = keys;
      node->valid      = YAML_NODE_INVALID_KEY;
   }
   if (known && node->valid == YAML_NODE_VALID) return field;
   return SIZE_MAX;
}

static const char *
YAMLflowFail(const YAMLnode *parent, const char *detail)
{
   hypredrv_ErrorFail(ERROR_INVALID_VAL, "Malformed YAML flow mapping for key '%s': %s",
                      parent->key, detail);
   return NULL;
}

static void
YAMLtrim(const char **begin, const char **end)
{
   while (*begin < *end && strchr(" \t", **begin)) ++*begin;
   while (*end > *begin && strchr(" \t", (*end)[-1])) --*end;
}

static char *
YAMLdupTrimmed(const char *begin, const char *end)
{
   YAMLtrim(&begin, &end);
   size_t len  = (size_t)(end - begin);
   char  *copy = (char *)hypredrv_Malloc(len + 1, "YAML flow-mapping token");
   if (copy) snprintf(copy, len + 1, "%.*s", (int)len, begin);
   return copy;
}

static const char *
YAMLflowEnd(const YAMLnode *parent, const char *pos, bool is_key, char quote,
            const int depth[2])
{
   if (is_key)
      return YAMLflowFail(parent, (quote) ? "unterminated quoted mapping key"
                                          : "expected ':' after mapping key");
   if (quote || depth[0] || depth[1])
      return YAMLflowFail(parent, (quote) ? "unterminated quoted mapping value"
                                          : "unbalanced nested collection");
   return pos;
}

/* Returns the end of a flow key (its ':') or of a flow value (a top-level ',' or the
 * limit), skipping quoted text and balanced {} and []. NULL after reporting an error. */
static const char *
YAMLflowScan(const YAMLnode *parent, const char *pos, const char *limit, bool is_key)
{
   char quote    = '\0';
   int  depth[2] = {0, 0};
   for (; pos < limit; pos++)
   {
      if (quote)
      {
         if (quote == '"' && *pos == '\\') pos++;
         else if (*pos == quote) quote = '\0';
      }
      else if (*pos == '"' || *pos == '\'')
      {
         quote = *pos;
      }
      else if (is_key)
      {
         if (*pos == ':') return pos;
         if (strchr(",{}[]", *pos))
            return YAMLflowFail(parent, "expected ':' after a simple mapping key");
      }
      else if (strchr("{[", *pos))
      {
         depth[*pos == '[']++;
      }
      else if (strchr("}]", *pos))
      {
         if (--depth[*pos == ']'] < 0)
            return YAMLflowFail(parent, *pos == '}' ? "unexpected '}' in mapping value"
                                                    : "unexpected ']' in mapping value");
      }
      else if (*pos == ',' && !depth[0] && !depth[1])
      {
         return pos;
      }
   }
   return YAMLflowEnd(parent, pos, is_key, quote, depth);
}

static YAMLnode *YAMLnodeCreateFlow(const char *, const char *, int, bool);

static bool
YAMLflowChildren(YAMLnode *parent, const char *pos, const char *limit)
{
   while (true)
   {
      while (pos < limit && strchr(" \t", *pos)) pos++;
      if (pos == limit) return true;
      const char *key_end = YAMLflowScan(parent, pos, limit, true);
      const char *val_end =
         key_end ? YAMLflowScan(parent, key_end + 1, limit, false) : NULL;
      if (!val_end) return false;
      char *key       = YAMLdupTrimmed(pos, key_end),
           *val       = YAMLdupTrimmed(key_end + 1, val_end);
      YAMLnode *child = NULL;
      if (key && val)
      {
         YAMLStripQuotes(key, true);
         if (key[0])
            child = YAMLnodeCreateFlow(key, val, parent->level + 1,
                                       (bool)!strcmp(parent->key, "include"));
         else YAMLflowFail(parent, "mapping keys must not be empty");
      }
      free(key);
      free(val);
      if (!child) return false;
      hypredrv_YAMLnodeAddChild(parent, child);
      YAMLnodeCheckSourceMapping(child);
      if (val_end == limit) return true;
      pos = val_end + 1;
   }
}

/* A value starting with '{' becomes a node whose children are the flow entries. */
static YAMLnode *
YAMLnodeCreateFlow(const char *key, const char *raw_val, int level,
                   bool parent_is_include)
{
   const char *begin = raw_val, *end = raw_val + strlen(raw_val);
   YAMLtrim(&begin, &end);
   bool path =
      (bool)(!strcmp(key, "include") || (parent_is_include && !strcmp(key, "-")));
   if (begin == end || *begin != '{') return YAMLnodeCreate(key, raw_val, level, path);
   YAMLnode *node = YAMLnodeCreate(key, "", level, false);
   bool      ok   = false;
   if (node && (end - begin < 2 || end[-1] != '}'))
      YAMLflowFail(node, "expected matching '{' and '}'");
   else if (node) ok = YAMLflowChildren(node, begin + 1, end - 1);
   if (ok) return node;
   hypredrv_YAMLnodeDestroy(node);
   return NULL;
}

YAMLtree *
hypredrv_YAMLtreeCreate(int base_indent)
{
   YAMLtree *tree = (YAMLtree *)hypredrv_Malloc(sizeof(YAMLtree), "tree");
   if (!tree) return NULL;
   tree->root        = hypredrv_YAMLnodeCreate("", "", -1);
   tree->base_indent = base_indent;
   if (!tree->root) hypredrv_YAMLtreeDestroy(&tree);
   return tree;
}

void
hypredrv_YAMLtreeDestroy(YAMLtree **tree_ptr)
{
   if (!*tree_ptr) return;
   hypredrv_YAMLnodeDestroy((*tree_ptr)->root);
   free(*tree_ptr);
   *tree_ptr = NULL;
}

static char *
YAMLsplitAt(char *sep)
{
   *sep = '\0';
   return sep + 1 + strspn(sep + 1, " ");
}

/* Creates a node and attaches it below the nearest shallower open node. */
static bool
YAMLtreeAppendNode(YAMLnode **cur, const char *key, const char *val, int level,
                   int source_indent)
{
   YAMLnode *parent = *cur;
   while (parent->level >= level) parent = parent->parent;
   YAMLnode *node =
      YAMLnodeCreateFlow(key, val, level, (bool)!strcmp(parent->key, "include"));
   if (!node) return false;
   node->source_indent = source_indent;
   hypredrv_YAMLnodeAddChild(parent, node);
   *cur = node;
   YAMLnodeCheckSourceMapping(node);
   return true;
}

static bool
YAMLtreeAppendLine(char *content, int indent, int step, YAMLseqStack *seq, YAMLnode **cur)
{
   int norm  = YAMLseqNormalize(seq, step, content, indent);
   int level = norm / step;
   if (level > (*cur)->level && (*cur)->val[0])
   {
      (*cur)->valid = YAML_NODE_UNEXPECTED_VAL;
      return YAML_FAIL(false, ERROR_UNEXPECTED_VAL,
                       "YAML key '%s' cannot have both a scalar value and nested entries",
                       (*cur)->key);
   }
   bool ok, no_colon = false;
   if (YAML_IS_SEQ(content))
   {
      char *rest = content + 1 + strspn(content + 1, " ");
      char *sep  = (*rest == '{') ? NULL : strchr(rest, ':');
      ok         = YAMLtreeAppendNode(cur, "-", sep ? "" : rest, level, indent);
      if (ok && sep)
         ok = YAMLtreeAppendNode(cur, rest, YAMLsplitAt(sep), level + 1,
                                 indent + (int)(rest - content));
   }
   else
   {
      char *sep = strchr(content, ':');
      no_colon  = sep == NULL;
      ok = YAMLtreeAppendNode(cur, content, sep ? YAMLsplitAt(sep) : "", level, indent);
   }
   if (!ok) return false;
   if (norm % step != 0) (*cur)->valid = YAML_NODE_INVALID_INDENT;
   if (no_colon) (*cur)->valid = YAML_NODE_INVALID_DIVISOR;
   return true;
}

void
hypredrv_YAMLtreeBuild(int base_indent, const char *text, YAMLtree **tree_ptr)
{
   char *copy = strdup(text ? text : "");
   if (!copy)
   {
      hypredrv_AllocationFailure("Failed to allocate YAML text copy");
      return;
   }
   YAMLtree *tree = hypredrv_YAMLtreeCreate(base_indent);
   if (!tree)
   {
      free(copy);
      return;
   }
   YAMLnode    *parent = tree->root;
   char        *save   = NULL;
   YAMLseqStack seq    = {0};
   for (char *line = strtok_r(copy, "\n", &save); line;
        line       = strtok_r(NULL, "\n", &save))
   {
      YAMLlineStrip(line);
      if (!line[strspn(line, " \t")] ||
          ((!strncmp(line, "---", 3) || !strncmp(line, "...", 3)) &&
           !line[3 + strspn(line + 3, " \t")]))
         continue;
      int indent = YAMLlineIndentWidth(line);
      if (indent < 0)
      {
         hypredrv_YAMLtreeDestroy(&tree);
         free(copy);
         return;
      }
      if (!YAMLtreeAppendLine(line + indent, indent, base_indent > 0 ? base_indent : 2,
                              &seq, &parent))
         break;
   }
   free(copy);
   *tree_ptr = tree;
}

static void
YAMLnodeShift(YAMLnode *node, int delta)
{
   node->level += delta;
   YAML_NODE_ITERATE(node, child) YAMLnodeShift(child, delta);
}

static void YAMLexpand(YAMLreader *, const YAMLfile *, YAMLnode *, const char *, int);

/* Reads one included file, parses it and splices its top-level nodes under a new "-"
 * node appended to parent. */
static bool
YAMLexpandFile(YAMLreader *rd, const YAMLfile *up, YAMLnode *parent, int level,
               const char *dirname, const char *rel_path, int base_indent)
{
   char *path = YAMLresolvePath(rd, dirname, rel_path);
   if (!path) return false;
   const YAMLfile here = {.path = path, .up = up};
   YAMLreader     inc  = {
           .root_dir = rd->root_dir, .cap = 1, .bytes = rd->bytes, .base_indent = base_indent};
   YAMLtree *tree = NULL;
   YAMLnode *seq  = NULL;
   bool      ok   = false;
   if (YAMLfileEnter(&here, "include expansion"))
   {
      YAMLreadFile(&inc, NULL, dirname, rel_path, 0);
      rd->bytes = inc.bytes;
      ok        = (bool)!hypredrv_ErrorCodeActive();
   }
   if (ok && inc.text)
   {
      char *dir = NULL, *base = NULL;
      hypredrv_YAMLtreeBuild(inc.base_indent, inc.text, &tree);
      hypredrv_SplitFilename(path, &dir, &base);
      if (tree) YAMLexpand(rd, &here, tree->root, dir, inc.base_indent);
      seq = (tree && !hypredrv_ErrorCodeActive())
               ? hypredrv_YAMLnodeCreate("-", "", level)
               : NULL;
      ok  = seq != NULL;
      free(base);
      free(dir);
   }
   if (seq)
   {
      for (YAMLnode *c = tree->root->children, *next; c; c = next)
      {
         next    = c->next;
         c->next = NULL;
         YAMLnodeShift(c, level - c->level + 1);
         hypredrv_YAMLnodeAddChild(seq, c);
      }
      tree->root->children = NULL;
      hypredrv_YAMLnodeAddChild(parent, seq);
   }
   hypredrv_YAMLtreeDestroy(&tree);
   free(inc.text);
   free(path);
   return ok;
}

static void
YAMLexpand(YAMLreader *rd, const YAMLfile *up, YAMLnode *node, const char *dirname,
           int base_indent)
{
   for (YAMLnode **link = &node->children; *link && !hypredrv_ErrorCodeActive();)
   {
      YAMLnode *child = *link;
      if (strcmp(child->key, "include") != 0)
      {
         YAMLexpand(rd, up, child, dirname, base_indent);
         link = &child->next;
         continue;
      }
      if (!rd->root_dir && !YAMLreaderRoot(rd, dirname)) return;
      *link       = child->next;
      child->next = NULL;
      bool ok     = (bool)(child->val[0] == '\0' ||
                       YAMLexpandFile(rd, up, node, child->level, dirname, child->val,
                                          base_indent));
      YAML_NODE_ITERATE(child, item)
      if (ok && !strcmp(item->key, "-") && item->val[0])
         ok = YAMLexpandFile(rd, up, node, child->level, dirname, item->val, base_indent);
      hypredrv_YAMLnodeDestroy(child);
      if (!ok) return;
   }
}

static void
YAMLnodeFlagMixedContent(YAMLnode *node)
{
   if (hypredrv_ErrorCodeActive()) return;
   size_t seq = hypredrv_YAMLnodeSequenceSize(node), total = 0;
   YAML_NODE_ITERATE(node, c) total++;
   if (seq && seq < total)
   {
      hypredrv_ErrorFail(
         ERROR_YAML_TREE_INVALID,
         "Invalid YAML content: node '%s' mixes mapping keys and sequence items",
         node->key);
      return;
   }
   YAML_NODE_ITERATE(node, child) YAMLnodeFlagMixedContent(child);
}

void
hypredrv_YAMLtreeExpandIncludes(YAMLtree *tree, const char *base_dir)
{
   if (!tree) return;
   YAMLreader rd = {0};
   YAMLexpand(&rd, NULL, tree->root, (base_dir && base_dir[0]) ? base_dir : ".",
              tree->base_indent > 0 ? tree->base_indent : 2);
   free(rd.root_dir);
   YAMLnodeFlagMixedContent(tree->root);
}

/* Include paths are file names: keep their case, drop surrounding quotes of either
 * kind, and ignore trailing blanks (including the blank left before a comment). */
static void
YAMLincludePathNormalize(char *path)
{
   hypredrv_TrimTrailingWhitespace(path);
   YAMLStripQuotes(path, true);
   hypredrv_TrimTrailingWhitespace(path);
}

static char *
YAMLscalarValueCreate(const char *key, const char *val, bool include_path)
{
   char *value = hypredrv_StrTrim(strdup(val));
   if (!value) return NULL;
   if (include_path)
   {
      YAMLincludePathNormalize(value);
      return value;
   }
   if (!(strstr(key, "name") || strstr(key, "_dir") || !strcmp(key, "output_prefix") ||
         !strcmp(key, "ooc_prefix")))
      hypredrv_StrToLowerCase(value);
   YAMLStripQuotes(value, true);
   return value;
}

static void
YAMLnodeDestroyChildren(YAMLnode *node)
{
   for (YAMLnode *c = node->children, *next = NULL; c; c = next)
   {
      next = c->next;
      hypredrv_YAMLnodeDestroy(c);
   }
   node->children = NULL;
}

static void YAMLoverride(YAMLnode *, char *const *, int, const char *);

/* Replaces the value of w; with more path segments left, descends into w instead. */
static void
YAMLoverrideSet(YAMLnode *w, char *const *segs, int nsegs, const char *value)
{
   bool  leaf = nsegs == 1;
   char *val  = leaf
                   ? YAMLscalarValueCreate(w->key, value, (bool)!strcmp(w->key, "include"))
                   : strdup("");
   if (!val)
   {
      hypredrv_AllocationFailure("YAML scalar value");
      return;
   }
   if (leaf) YAMLnodeDestroyChildren(w);
   free(w->val);
   free(w->mapped_val);
   w->val        = val;
   w->mapped_val = NULL;
   w->valid      = YAML_NODE_UNKNOWN;
   if (!leaf) YAMLoverride(w, segs + 1, nsegs - 1, value);
}

static void
YAMLoverride(YAMLnode *node, char *const *segs, int nsegs, const char *value)
{
   if (hypredrv_YAMLnodeSequenceSize(node) > 0)
   {
      YAML_NODE_ITERATE(node, item)
      if (!strcmp(item->key, "-")) YAMLoverride(item, segs, nsegs, value);
      return;
   }
   bool found = false;
   YAML_NODE_ITERATE(node, w)
   if (!strcmp(w->key, segs[0]))
   {
      found = true;
      YAMLoverrideSet(w, segs, nsegs, value);
   }
   YAMLnode *added = found ? NULL : hypredrv_YAMLnodeCreate(segs[0], "", node->level + 1);
   if (added)
   {
      hypredrv_YAMLnodeAddChild(node, added);
      YAMLoverrideSet(added, segs, nsegs, value);
   }
}

static bool
YAMLoverrideRange(int argc, char **argv, int *first, int *last)
{
   static const char *k_stop[] = {"-h", "--help", "-i", "--info", "-p", "--prec-preset"};
   int                start = 0, end = argc;
   bool               full = false;
   for (int i = 0; i < argc && !full; i++)
      if (argv[i] && (!strcmp(argv[i], "-a") || !strcmp(argv[i], "--args")))
      {
         full  = true;
         start = i + 1;
      }
   if (full)
   {
      for (int i = start; i < argc && end == argc; i += 2)
         if (argv[i] && (hypredrv_IsYAMLFilename(argv[i]) ||
                         hypredrv_StrArrayEntryExists(STR_ARRAY_CREATE(k_stop), argv[i])))
            end = i;
   }
   else
   {
      if (argc <= 0 || argc % 2 != 0) return false;
      for (int i = 0; i < argc; i += 2)
         if (!argv[i] || !argv[i + 1] || strncmp(argv[i], "--", 2) != 0) return false;
   }
   *first = start;
   *last  = end;
   return true;
}

void
hypredrv_YAMLtreeUpdate(int argc, char **argv, YAMLtree *tree)
{
   if (!tree)
   {
      hypredrv_ErrorFail(ERROR_YAML_TREE_NULL, "Cannot update a void YAML tree!");
      return;
   }
   int start, end;
   if (!YAMLoverrideRange(argc, argv, &start, &end)) return;
   if ((end - start) % 2 != 0)
   {
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Invalid CLI overrides: expected pairs of '--path:to:key value'");
      return;
   }
   for (int i = start; i < end; i += 2)
   {
      const char *key = argv[i], *val = argv[i + 1];
      bool        dashed = (bool)(key && strncmp(key, "--", 2) == 0);
      if (!key || (!dashed && !strchr(key, ':'))) continue;
      if (!val || !strncmp(val, "--", 2))
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL, "Missing value for override '%s'", key);
         return;
      }
      char *path  = strdup(dashed ? key + 2 : key), *segs[YAML_MAX_OVERRIDE_SEGMENTS];
      char *save  = NULL;
      int   nsegs = 0;
      if (!path)
      {
         hypredrv_ErrorFail(ERROR_ALLOCATION, "Failed to copy YAML override path");
         return;
      }
      for (char *s = strtok_r(path, ":", &save); s && nsegs < YAML_MAX_OVERRIDE_SEGMENTS;
           s       = strtok_r(NULL, ":", &save))
         segs[nsegs++] = s;
      if (nsegs) YAMLoverride(tree->root, segs, nsegs, val);
      else hypredrv_ErrorFail(ERROR_INVALID_KEY, "Invalid override path: '%s'", key);
      free(path);
      if (!nsegs) return;
   }
}

static YAMLnode *
YAMLnodeCreate(const char *key, const char *val, int level, bool include_path)
{
   YAMLnode *node = (YAMLnode *)hypredrv_Calloc(1, sizeof(YAMLnode), "node");
   if (!node) return NULL;
   node->level         = level;
   node->source_indent = -1;
   node->key           = hypredrv_StrTrim(strdup(key));
   node->val = node->key ? YAMLscalarValueCreate(node->key, val, include_path) : NULL;
   if (!node->val)
   {
      hypredrv_AllocationFailure("Memory allocation failed");
      hypredrv_YAMLnodeDestroy(node);
      return NULL;
   }
   return node;
}

YAMLnode *
hypredrv_YAMLnodeCreate(const char *key, const char *val, int level)
{
   return YAMLnodeCreate(key, val, level, (bool)(!strcmp(key, "include")));
}

void
hypredrv_YAMLnodeDestroy(YAMLnode *node)
{
   if (!node) return;
   YAMLnodeDestroyChildren(node);
   free(node->key);
   free(node->val);
   free(node->mapped_val);
   free(node);
}

void
hypredrv_YAMLnodeAddChild(YAMLnode *parent, YAMLnode *child)
{
   child->parent   = parent;
   YAMLnode **link = &parent->children;
   while (*link) link = &(*link)->next;
   *link = child;
}

size_t
hypredrv_YAMLnodeSequenceSize(const YAMLnode *node)
{
   size_t count = 0;
   for (const YAMLnode *it = node->children; it; it = it->next)
      if (!strcmp(it->key, "-")) count++;
   return count;
}

YAMLnode *
hypredrv_YAMLnodeFindChildByKey(YAMLnode *parent, const char *key)
{
   if (!parent) return NULL;
   YAML_NODE_ITERATE(parent, child)
   if (!strcmp(child->key, key)) return child;
   return NULL;
}

YAMLnode *
hypredrv_YAMLnodeFindSingleChild(YAMLnode *parent, const YAMLnode *ignored,
                                 hypredrv_error_t missing_err)
{
   YAMLnode *body = NULL;
   YAML_NODE_ITERATE(parent, c)
   {
      if (c == ignored) continue;
      if (body)
      {
         hypredrv_ErrorCodeSet(ERROR_EXTRA_KEY);
         hypredrv_ErrorMsgAddExtraKey(c->key);
         return NULL;
      }
      body = c;
   }
   if (!body) hypredrv_ErrorCodeSet(missing_err);
   return body;
}

void
hypredrv_YAMLnodeValidate(YAMLnode *node)
{
   if (!node) return;
   if (!strcmp(node->key, "-")) node->valid = YAML_NODE_VALID;
   hypredrv_ErrorCodeSet(k_validity_specs[node->valid].error_mask);
   const char *fmt   = "Available values for \"%s\": %s";
   char       *avail = NULL;
   if (node->valid == YAML_NODE_INVALID_KEY && node->avail_keys.size > 0)
   {
      fmt   = "Unknown key \"%s\". Available keys: %s";
      avail = hypredrv_StrArrayToString(node->avail_keys);
   }
   else if (node->valid == YAML_NODE_INVALID_VAL && node->avail_vals.size > 0)
   {
      avail = hypredrv_StrIntMapArrayDomainToString(node->avail_vals);
   }
   if (avail) hypredrv_ErrorMsgAddUnique(fmt, node->key, avail);
   free(avail);
   YAML_NODE_ITERATE(node, child) hypredrv_YAMLnodeValidate(child);
}

void
hypredrv_YAMLtreeValidate(YAMLtree *tree)
{
   if (!tree)
   {
      hypredrv_ErrorFail(ERROR_YAML_TREE_NULL, "Cannot validate a void YAML tree!");
      return;
   }
   YAML_NODE_ITERATE(tree->root, child) hypredrv_YAMLnodeValidate(child);
}

void
hypredrv_YAMLnodePrint(YAMLnode *node, YAMLprintMode print_mode)
{
   if (!node) return;
   bool      is_seq       = strcmp(node->key, "-") == 0;
   bool      any          = print_mode == YAML_PRINT_MODE_ANY;
   YAMLnode *inline_child = (is_seq && node->val[0] == '\0') ? node->children : NULL;
   if (is_seq)
   {
      printf("%*s- ", 2 * node->level, "");
      if (inline_child) printf("%s: %s\n", inline_child->key, inline_child->val);
      else printf("%s\n", node->val);
   }
   bool show = (bool)((is_seq) ? (any && node->valid == YAML_NODE_UNKNOWN)
                               : (print_mode != YAML_PRINT_MODE_ONLY_VALID ||
                                  node->valid == YAML_NODE_VALID));
   if (show)
      printf("%*s: %s%s\n", (2 * node->level) + (int)strlen(node->key), node->key,
             node->val, any ? k_validity_specs[node->valid].suffix : "");
   if (inline_child)
   {
      YAML_NODE_ITERATE(inline_child, gc) hypredrv_YAMLnodePrint(gc, print_mode);
      for (YAMLnode *sib = inline_child->next; sib; sib = sib->next)
         hypredrv_YAMLnodePrint(sib, print_mode);
   }
   else
   {
      YAML_NODE_ITERATE(node, child) hypredrv_YAMLnodePrint(child, print_mode);
   }
}

void
hypredrv_YAMLtreePrint(YAMLtree *tree, YAMLprintMode print_mode)
{
   if (!tree)
   {
      hypredrv_ErrorFail(ERROR_YAML_TREE_NULL, "Cannot print a void YAML tree!");
      return;
   }
   PRINT_DASHED_LINE(MAX_DIVISOR_LENGTH);
   YAML_NODE_ITERATE(tree->root, child) hypredrv_YAMLnodePrint(child, print_mode);
   PRINT_DASHED_LINE(MAX_DIVISOR_LENGTH);
}
