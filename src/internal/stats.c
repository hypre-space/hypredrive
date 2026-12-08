/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/stats.h"
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include "logging.h"

#undef PACKAGE_NAME
#undef PACKAGE_BUGREPORT
#undef PACKAGE_STRING
#undef PACKAGE_TARNAME
#undef PACKAGE_URL
#undef PACKAGE_VERSION
#include "HYPREDRV_config.h"
#ifdef HYPREDRV_USING_CALIPER
#include <caliper/cali.h>
#endif

enum
{
   STATS_INITIAL_CAPACITY = 16,
   STATS_ENTRY_WIDTH      = 10,
   STATS_TIME_WIDTH       = 11,
   STATS_RES_WIDTH        = 10,
   STATS_ITERS_WIDTH      = 6
};

typedef struct
{
   double min, max, sum, ssq;
} RunningStat;

typedef struct
{
   int       solves;
   long long iters;
   double    setup, solve;
} LevelStats;

static bool
StatsCounterValid(const Stats *stats)
{
   return (bool)(stats && stats->counter >= 0 && stats->counter < stats->capacity);
}

static uint32_t
StatsGrowBuffer(void **ptr, int *cap, int index, int init_cap, size_t elem_size,
                bool zero_new, const char *msg)
{
   if (index < 0 || index == INT_MAX) return hypredrv_AllocationFailure("%s", msg);
   int min_cap = index + 1;
   if (min_cap <= *cap) return ERROR_NONE;
   int ncap = init_cap;
   if (*cap > 0) ncap = (*cap > INT_MAX / 2) ? INT_MAX : (*cap * 2);
   if (ncap < min_cap) ncap = min_cap;
   if ((size_t)ncap > SIZE_MAX / elem_size) return hypredrv_AllocationFailure("%s", msg);
   void *grown = realloc(*ptr, (size_t)ncap * elem_size);
   if (!grown) return hypredrv_AllocationFailure("%s", msg);
   if (zero_new)
      memset((char *)grown + ((size_t)*cap * elem_size), 0,
             (size_t)(ncap - *cap) * elem_size);
   *ptr = grown;
   *cap = ncap;
   return ERROR_NONE;
}

static void
AssignCurrentSolveEntryPath(Stats *stats)
{
   int seg[STATS_MAX_LEVELS + 2], nseg = 0, lvl_start = 0;
   if (stats->pending_timestep_id >= 0)
   {
      seg[nseg++] = stats->pending_timestep_id;
      if (stats->level_active & 1) lvl_start = 1;
   }
   for (int lvl = lvl_start; lvl < STATS_MAX_LEVELS; lvl++)
      if ((stats->level_active & (1 << lvl)) && stats->level_current_id[lvl] > 0)
         seg[nseg++] = stats->level_current_id[lvl];
   if (nseg > 0 && stats->ls_counter > 0) seg[nseg++] = stats->ls_counter;

   char *slot                 = stats->entries[stats->counter].path;
   slot[0]                    = '\0';
   stats->pending_timestep_id = -1;
   for (size_t i = 0, pos = 0; i < (size_t)nseg && pos + 1 < STATS_PATH_LABEL_LENGTH; i++)
   {
      int w =
         snprintf(slot + pos, STATS_PATH_LABEL_LENGTH - pos, i ? ".%d" : "%d", seg[i]);
      if (w < 0) break;
      pos += (size_t)w < STATS_PATH_LABEL_LENGTH - pos
                ? (size_t)w
                : (STATS_PATH_LABEL_LENGTH - pos - 1);
   }
}

static uint32_t
StatsBeginEntry(Stats *stats, bool is_matrix)
{
   bool inc = (bool)(is_matrix || stats->counter < 0 || stats->reps > 0);
   if (inc && stats->counter == INT_MAX)
      return hypredrv_AllocationFailure("Could not grow solve statistics");
   int      index  = stats->counter + (int)inc;
   uint32_t status = StatsGrowBuffer((void **)&stats->entries, &stats->capacity, index,
                                     STATS_INITIAL_CAPACITY, sizeof(StatsEntry), true,
                                     "Could not grow solve statistics");
   if (status) return status;
   stats->counter = index;
   if (is_matrix)
   {
      stats->matrix_counter = index;
      stats->reps           = 0;
   }
   else
   {
      stats->reps++;
   }
   stats->entries[index].path[0] = '\0';
   stats->pending_timestep_id    = -1;
   return ERROR_NONE;
}

static uint32_t
StatsUpdatePhase(Stats *stats, StatsPhase phase, bool begin)
{
   if (begin)
   {
      if (phase == STATS_MATRIX)
      {
         uint32_t status = StatsBeginEntry(stats, true);
         if (status) return status;
      }
      if (phase == STATS_SOLVE)
      {
         if (!stats->reps) stats->reps = 1;
         if (stats->reps == 1 && stats->counter == stats->matrix_counter)
         {
            stats->ls_counter++;
            stats->matrix_counter = -1;
         }
      }
      if (stats->counter < 0) stats->counter = 0;
      if (phase == STATS_SOLVE)
      {
         stats->entries[stats->counter].solved = true;
         stats->solve_end                      = stats->counter + 1;
         AssignCurrentSolveEntryPath(stats);
      }
   }
   if (stats->counter >= 0)
      stats->entries[stats->counter].time[phase] += begin ? -MPI_Wtime() : MPI_Wtime();
   return ERROR_NONE;
}

static uint32_t
StatsUpdateTimer(Stats *stats, const char *name, bool begin)
{
   static const struct
   {
      const char *name;
      StatsPhase  phase;
   } k_phases[] = {{"matrix", STATS_MATRIX}, {"system", STATS_MATRIX},
                   {"rhs", STATS_RHS},       {"dofmap", STATS_DOFMAP},
                   {"prec", STATS_PREC},     {"solve", STATS_SOLVE}};
   if (strncmp(name, "Run", 3) == 0) return ERROR_NONE;
   for (size_t i = 0; i < sizeof(k_phases) / sizeof(k_phases[0]); i++)
      if (!strcmp(name, k_phases[i].name))
         return StatsUpdatePhase(stats, k_phases[i].phase, begin);

   if (!strcmp(name, "reset_x0"))
   {
      uint32_t status = begin ? StatsBeginEntry(stats, false) : ERROR_NONE;
      if (status) return status;
      stats->reset_x0 += begin ? -MPI_Wtime() : MPI_Wtime();
      return ERROR_NONE;
   }
   double *timer = NULL;
   if (!strcmp(name, "initialize")) timer = &stats->initialize;
   else if (!strcmp(name, "finalize")) timer = &stats->finalize;
   if (!timer)
      return hypredrv_ErrorFail(ERROR_UNKNOWN_TIMING, "Unknown timer key: '%s'", name);
   *timer += begin ? -MPI_Wtime() : MPI_Wtime();
   return ERROR_NONE;
}

Stats *
hypredrv_StatsCreate(void)
{
   Stats *s = (Stats *)hypredrv_Calloc(1, sizeof(*s), "stats");
   if (!s) return NULL;
   *s         = (Stats){.capacity            = STATS_INITIAL_CAPACITY,
                        .counter             = -1,
                        .num_reps            = 1,
                        .num_systems         = -1,
                        .matrix_counter      = -1,
                        .time_factor         = 1.0,
                        .pending_timestep_id = -1};
   s->entries = (StatsEntry *)calloc((size_t)s->capacity, sizeof(*s->entries));
   bool ok    = (bool)(s->entries != NULL);
   for (int i = 0; i < STATS_MAX_LEVELS; i++)
   {
      s->level_stack[i] = (AnnotationContext){.level = -1, .annotation_id = -1};
      s->level_entries[i] =
         (LevelEntry *)calloc(STATS_TIMESTEP_CAPACITY, sizeof(LevelEntry));
      s->level_capacity[i] = s->level_entries[i] ? STATS_TIMESTEP_CAPACITY : 0;
      ok                   = (bool)(ok && s->level_entries[i] != NULL);
   }
   if (!ok)
   {
      hypredrv_AllocationFailure("Memory allocation failed");
      hypredrv_StatsDestroy(&s);
      return NULL;
   }
   return s;
}

void
hypredrv_StatsDestroy(Stats **stats_ptr)
{
   if (!stats_ptr || !*stats_ptr) return;
   Stats *stats = *stats_ptr;
   free(stats->entries);
   for (int i = 0; i < STATS_MAX_LEVELS; i++)
   {
      free(stats->level_stack[i].name);
      free(stats->level_entries[i]);
   }
   free(stats);
   *stats_ptr = NULL;
}

static void
StatsCaliperMark(HYPREDRV_AnnotateAction action, const char *name)
{
#ifdef HYPREDRV_USING_CALIPER
   char mark[1024];
   snprintf(mark, sizeof(mark), "HYPREDRV_%.1014s", name);
   if (action == HYPREDRV_ANNOTATE_BEGIN) CALI_MARK_BEGIN(mark);
   else CALI_MARK_END(mark);
#else
   (void)action;
   (void)name;
#endif
}

void
hypredrv_CaliperRegion(HYPREDRV_AnnotateAction action, const char *fmt, ...)
{
#ifdef HYPREDRV_USING_CALIPER
   char    name[1024];
   va_list args;
   va_start(args, fmt);
   vsnprintf(name, sizeof(name), fmt, args);
   va_end(args);
   if (action == HYPREDRV_ANNOTATE_BEGIN) CALI_MARK_BEGIN(name);
   else CALI_MARK_END(name);
#else
   (void)action;
   (void)fmt;
#endif
}

static uint32_t
AnnotateFormatted(Stats *stats, HYPREDRV_AnnotateAction action, const char *name)
{
   if (action == HYPREDRV_ANNOTATE_BEGIN)
   {
      StatsCaliperMark(action, name);
      return StatsUpdateTimer(stats, name, true);
   }
   if (action == HYPREDRV_ANNOTATE_END)
   {
      uint32_t status = StatsUpdateTimer(stats, name, false);
      StatsCaliperMark(action, name);
      return status;
   }
   return ERROR_NONE;
}

uint32_t
hypredrv_StatsAnnotate(Stats *stats, HYPREDRV_AnnotateAction action, const char *name)
{
   return stats ? AnnotateFormatted(stats, action, name ? name : "(null)") : ERROR_NONE;
}

static char *
FormatAnnotationNameWithId(const char *name, int id)
{
   const char *base                                = name ? name : "(null)";
   char        suffix[(sizeof(id) * CHAR_BIT) + 2] = "";
   size_t      slen = (id >= 0) ? (size_t)snprintf(suffix, sizeof(suffix), "-%d", id) : 0;
   size_t      blen = strlen(base);
   if (blen > SIZE_MAX - slen - 1)
   {
      hypredrv_AllocationFailure("Annotation name is too long");
      return NULL;
   }
   char *out = (char *)hypredrv_Malloc(blen + slen + 1, "annotation name");
   if (out) snprintf(out, blen + slen + 1, "%s%s", base, suffix);
   return out;
}

uint32_t
hypredrv_StatsAnnotateWithId(Stats *stats, HYPREDRV_AnnotateAction action,
                             const char *name, int id)
{
   if (id < 0) return hypredrv_StatsAnnotate(stats, action, name);
   if (!stats) return ERROR_NONE;
   char *formatted = FormatAnnotationNameWithId(name, id);
   if (!formatted) return ERROR_ALLOCATION;
   uint32_t status = AnnotateFormatted(stats, action, formatted);
   free(formatted);
   return status;
}

static uint32_t
StatsAnnotateLevelBegin(Stats *stats, AnnotationContext *ctx, int level, const char *name,
                        int id)
{
   if (ctx->name)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "Level %d already has active annotation '%s'", level,
                                ctx->name);
   if (stats->level_current_id[level] == INT_MAX)
      return hypredrv_AllocationFailure("Too many annotations at level %d", level);
   char *formatted = FormatAnnotationNameWithId(name, id);
   if (!formatted) return ERROR_ALLOCATION;
   *ctx = (AnnotationContext){formatted, MPI_Wtime(), level, id >= 0 ? id : -1};
   if (level >= stats->level_depth) stats->level_depth = level + 1;
   stats->level_active |= 1 << level;
   stats->level_current_id[level]++;
   stats->level_system_start[level] = stats->ls_counter;
   stats->level_solve_start[level]  = stats->solve_end;
   for (int c = level + 1; c < STATS_MAX_LEVELS; c++) stats->level_current_id[c] = 0;
   return ERROR_NONE;
}

uint32_t
hypredrv_StatsAnnotateLevelWithId(Stats *stats, HYPREDRV_AnnotateAction action, int level,
                                  const char *name, int id)
{
   if (!stats) return ERROR_NONE;
   if (level < 0 || level >= STATS_MAX_LEVELS)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "Annotation level %d out of range [0, %d)", level,
                                STATS_MAX_LEVELS);
   AnnotationContext *ctx = &stats->level_stack[level];
   if (action == HYPREDRV_ANNOTATE_BEGIN)
      return StatsAnnotateLevelBegin(stats, ctx, level, name, id);

   if (!ctx->name) return ERROR_NONE;
   char *formatted = FormatAnnotationNameWithId(name, id);
   if (!formatted) return ERROR_ALLOCATION;
   int  req_id  = id >= 0 ? id : -1;
   bool matches = (bool)(ctx->annotation_id == req_id && !strcmp(ctx->name, formatted));
   if (!matches)
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Level %d annotation mismatch: expected '%s' (id %d), got '%s' (id %d)", level,
         ctx->name, ctx->annotation_id, formatted, req_id);
   free(formatted);
   if (!matches) return ERROR_INVALID_VAL;

   if (stats->level_active & (1 << level))
   {
      int      count = stats->level_count[level];
      uint32_t status =
         StatsGrowBuffer((void **)&stats->level_entries[level],
                         &stats->level_capacity[level], count, STATS_TIMESTEP_CAPACITY,
                         sizeof(LevelEntry), false, "Too many annotation entries");
      if (status) return status;
      stats->level_entries[level][count] =
         (LevelEntry){stats->level_current_id[level], stats->level_solve_start[level],
                      stats->level_system_start[level], stats->solve_end};
      stats->level_count[level]++;
      stats->level_active &= ~(1 << level);
   }
   free(ctx->name);
   *ctx = (AnnotationContext){.level = -1, .annotation_id = -1};
   while (stats->level_depth > 0 && !stats->level_stack[stats->level_depth - 1].name)
      stats->level_depth--;
   return ERROR_NONE;
}

static void
PrintDivisor(FILE *stream)
{
   static const int k_w[] = {STATS_ENTRY_WIDTH, STATS_TIME_WIDTH, STATS_TIME_WIDTH,
                             STATS_TIME_WIDTH,  STATS_RES_WIDTH,  STATS_RES_WIDTH,
                             STATS_ITERS_WIDTH};
   for (size_t i = 0; i < sizeof(k_w) / sizeof(k_w[0]); i++)
   {
      fputc('+', stream);
      for (int j = 0; j < k_w[i] + 2; j++) fputc('-', stream);
   }
   fputs("+\n", stream);
}

static bool
EntryHasSolve(const Stats *stats, int i)
{
   return (bool)(i >= 0 && i <= stats->counter &&
                 (stats->entries[i].iterations > 0 ||
                  stats->entries[i].time[STATS_SOLVE] > 0.0));
}

static double
EntryBuildTime(const Stats *stats, const StatsEntry *e)
{
   return stats->time_factor *
          (e->time[STATS_DOFMAP] + e->time[STATS_MATRIX] + e->time[STATS_RHS]);
}

static void
PrintEntry(FILE *stream, const Stats *stats, int idx, int display_idx, bool use_path)
{
   const StatsEntry *e = &stats->entries[idx];
   char              label[STATS_PATH_LABEL_LENGTH];
   if (use_path && e->path[0])
   {
      size_t plen = strlen(e->path);
      if (plen <= STATS_ENTRY_WIDTH) snprintf(label, sizeof(label), "%s", e->path);
      else
         snprintf(label, sizeof(label), "...%s",
                  e->path + (plen - ((size_t)STATS_ENTRY_WIDTH - 3)));
   }
   else
   {
      snprintf(label, sizeof(label), "%d", display_idx);
   }
   double build = EntryBuildTime(stats, e);
   fprintf(stream, "| %*s | ", STATS_ENTRY_WIDTH, label);
   if (build > 0.0) fprintf(stream, "%*.3f", STATS_TIME_WIDTH, build);
   else fprintf(stream, "%*s", STATS_TIME_WIDTH, "");
   fprintf(stream, " | %*.3f | %*.3f | %*.2e | %*.2e | %*d |\n", STATS_TIME_WIDTH,
           stats->time_factor * e->time[STATS_PREC], STATS_TIME_WIDTH,
           stats->time_factor * e->time[STATS_SOLVE], STATS_RES_WIDTH,
           e->initial_residual, STATS_RES_WIDTH, e->relative_residual, STATS_ITERS_WIDTH,
           e->iterations);
}

static void
PrintAggregateBreakdown(FILE *stream, const Stats *stats, int max_entry, int count)
{
   RunningStat cols[6];
   for (int c = 0; c < 6; c++) cols[c] = (RunningStat){.min = HUGE_VAL};
   for (int i = 0; i <= max_entry; i++)
   {
      if (!EntryHasSolve(stats, i)) continue;
      const StatsEntry *e       = &stats->entries[i];
      double            vals[6] = {EntryBuildTime(stats, e),
                                   stats->time_factor * e->time[STATS_PREC],
                                   stats->time_factor * e->time[STATS_SOLVE],
                                   e->initial_residual,
                                   e->relative_residual,
                                   (double)e->iterations};
      for (int c = 0; c < 6; c++)
      {
         if (vals[c] < cols[c].min) cols[c].min = vals[c];
         if (vals[c] > cols[c].max) cols[c].max = vals[c];
         cols[c].sum += vals[c];
         cols[c].ssq += vals[c] * vals[c];
      }
   }

   double n = (double)count, rows[4][6];
   for (int c = 0; c < 6; c++)
   {
      double mean = cols[c].sum / n;
      double var  = (n > 1.0) ? (cols[c].ssq - (n * mean * mean)) / (n - 1.0) : 0.0;
      rows[0][c]  = cols[c].min;
      rows[1][c]  = cols[c].max;
      rows[2][c]  = mean;
      rows[3][c]  = (var > 0.0) ? sqrt(var) : 0.0;
   }
   static const char *const k_labels[4] = {"Min.", "Max.", "Avg.", "Std."};
   PrintDivisor(stream);
   for (int r = 0; r < 4; r++)
   {
      fprintf(stream, "| %*s | %*.3f | %*.3f | %*.3f | %*.2e | %*.2e | ",
              STATS_ENTRY_WIDTH, k_labels[r], STATS_TIME_WIDTH, rows[r][0],
              STATS_TIME_WIDTH, rows[r][1], STATS_TIME_WIDTH, rows[r][2], STATS_RES_WIDTH,
              rows[r][3], STATS_RES_WIDTH, rows[r][4]);
      if (r < 2) fprintf(stream, "%*d |\n", STATS_ITERS_WIDTH, (int)rows[r][5]);
      else fprintf(stream, "%*.1f |\n", STATS_ITERS_WIDTH, rows[r][5]);
   }
   fprintf(stream, "| %*s | %*.3f | %*.3f | %*.3f | %*s | %*s | %*lld |\n",
           STATS_ENTRY_WIDTH, "Total", STATS_TIME_WIDTH, cols[0].sum, STATS_TIME_WIDTH,
           cols[1].sum, STATS_TIME_WIDTH, cols[2].sum, STATS_RES_WIDTH, "",
           STATS_RES_WIDTH, "", STATS_ITERS_WIDTH, (long long)cols[5].sum);
}

void
hypredrv_StatsPrintToStream(const Stats *stats, int print_level, FILE *stream)
{
   if (!stats || !stream || print_level < 1) return;
   for (size_t i = 0; i < MAX_DIVISOR_LENGTH; i++) fputc('=', stream);
   fputc('\n', stream);
   if (stats->object_name[0])
      fprintf(stream, "\n\nSTATISTICS SUMMARY for %s:\n\n", stats->object_name);
   else fprintf(stream, "\n\nSTATISTICS SUMMARY:\n\n");

   bool use_path = false;
   for (int i = 0; i <= stats->counter && !use_path; i++)
      if (EntryHasSolve(stats, i) && stats->entries[i].path[0]) use_path = true;

   char tlabel[32];
   snprintf(tlabel, sizeof(tlabel), "times %s", stats->use_millisec ? "[ms]" : "[s]");
   PrintDivisor(stream);
   fprintf(stream, "| %*s | %*s | %*s | %*s | %*s | %*s | %*s |\n", STATS_ENTRY_WIDTH, "",
           STATS_TIME_WIDTH, "LS build", STATS_TIME_WIDTH, "setup", STATS_TIME_WIDTH,
           "solve", STATS_RES_WIDTH, "initial", STATS_RES_WIDTH, "relative",
           STATS_ITERS_WIDTH, "");
   fprintf(stream, "| %*s | %*s | %*s | %*s | %*s | %*s | %*s |\n", STATS_ENTRY_WIDTH,
           use_path ? "Path" : "Entry", STATS_TIME_WIDTH, tlabel, STATS_TIME_WIDTH,
           tlabel, STATS_TIME_WIDTH, tlabel, STATS_RES_WIDTH, "res. norm",
           STATS_RES_WIDTH, "res. norm", STATS_ITERS_WIDTH, "iters");
   PrintDivisor(stream);

   int display_idx = 0;
   for (int i = 0; i <= stats->counter; i++)
      if (EntryHasSolve(stats, i)) PrintEntry(stream, stats, i, display_idx++, use_path);
   if (display_idx > 1 && print_level > 1)
      PrintAggregateBreakdown(stream, stats, stats->counter, display_idx);
   PrintDivisor(stream);
   fputc('\n', stream);
}

void
hypredrv_StatsPrint(const Stats *stats, int print_level)
{
   hypredrv_StatsPrintToStream(stats, print_level, stdout);
}

// clang-format off
#define STATS_TIMER_SET(fn, ms, fac) \
   void fn(Stats *s) { if (s) { s->use_millisec = (ms); s->time_factor = (fac); } }
#define STATS_ENTRY_SET(fn, type, fld) \
   void fn(Stats *s, type v) { if (StatsCounterValid(s)) s->entries[s->counter].fld = v; }
#define STATS_FIELD_SET(fn, type, fld) \
   void fn(Stats *s, type v) { if (s) s->fld = v; }
#define STATS_PHASE_GET(fn, phase) \
   double fn(const Stats *s) { return StatsCounterValid(s) ? s->entries[s->counter].time[phase] * s->time_factor : 0.0; }

STATS_TIMER_SET(hypredrv_StatsTimerSetMilliseconds, true, 1000.0)
STATS_TIMER_SET(hypredrv_StatsTimerSetSeconds, false, 1.0)
STATS_ENTRY_SET(hypredrv_StatsIterSet, int, iterations)
STATS_ENTRY_SET(hypredrv_StatsInitialResNormSet, double, initial_residual)
STATS_ENTRY_SET(hypredrv_StatsRelativeResNormSet, double, relative_residual)
STATS_FIELD_SET(hypredrv_StatsSetNumReps, int, num_reps)
STATS_FIELD_SET(hypredrv_StatsSetNumLinearSystems, int, num_systems)
STATS_FIELD_SET(hypredrv_StatsSetPendingTimestepContext, int, pending_timestep_id)
STATS_PHASE_GET(hypredrv_StatsGetLastSetupTime, STATS_PREC)
STATS_PHASE_GET(hypredrv_StatsGetLastSolveTime, STATS_SOLVE)
// clang-format on

void
hypredrv_StatsSetObjectName(Stats *stats, const char *name)
{
   if (stats)
      snprintf(stats->object_name, sizeof(stats->object_name), "%s", name ? name : "");
}

int
hypredrv_StatsGetLinearSystemID(const Stats *stats)
{
   return stats ? (stats->ls_counter - 1) : -1;
}

const char *
hypredrv_StatsGetLogObjectName(const Stats *stats, char *buffer, size_t buffer_size)
{
   if (!stats) return NULL;
   if (stats->object_name[0]) return stats->object_name;
   return (stats->runtime_object_id > 0 && buffer && buffer_size > 0)
             ? hypredrv_FormatLogObjectId(stats->runtime_object_id, buffer, buffer_size)
             : NULL;
}

int
hypredrv_StatsGetLastIter(const Stats *stats)
{
   return StatsCounterValid(stats) ? stats->entries[stats->counter].iterations : -1;
}

int
hypredrv_StatsLevelGetCount(const Stats *stats, int level)
{
   return (stats && level >= 0 && level < STATS_MAX_LEVELS) ? stats->level_count[level]
                                                            : 0;
}

int
hypredrv_StatsLevelGetEntry(const Stats *stats, int level, int index, LevelEntry *entry)
{
   if (!stats || !entry || level < 0 || level >= STATS_MAX_LEVELS || index < 0 ||
       index >= stats->level_count[level])
      return -1;
   *entry = stats->level_entries[level][index];
   return 0;
}

uint32_t
hypredrv_StatsLevelGetCountChecked(const Stats *stats, int level, int *count,
                                   const char *caller)
{
   if (!count || !stats)
      return hypredrv_ErrorFail(ERROR_UNKNOWN, "%s: %s", caller,
                                count ? "no active stats context"
                                      : "count pointer is NULL");
   if (level < 0 || level >= STATS_MAX_LEVELS)
      return hypredrv_ErrorFail(ERROR_UNKNOWN, "%s: invalid level %d (max %d)", caller,
                                level, STATS_MAX_LEVELS - 1);
   *count = stats->level_count[level];
   return ERROR_NONE;
}

static LevelStats
ComputeLevelStats(const Stats *stats, const LevelEntry *entry)
{
   LevelStats out = {0};
   int        lo  = entry->solve_start < 0 ? 0 : entry->solve_start;
   int hi = entry->solve_end > stats->capacity ? stats->capacity : entry->solve_end;
   for (int i = lo; i < hi; i++)
   {
      if (!stats->entries[i].solved) continue;
      out.solves++;
      out.iters += stats->entries[i].iterations;
      out.setup += stats->entries[i].time[STATS_PREC];
      out.solve += stats->entries[i].time[STATS_SOLVE];
   }
   return out;
}

uint32_t
hypredrv_StatsLevelGetEntrySummary(const Stats *stats, int level, int index,
                                   int *entry_id, int *num_solves, int *linear_iters,
                                   double *setup_time, double *solve_time)
{
   if (!stats)
      return hypredrv_ErrorFail(ERROR_UNKNOWN,
                                "StatsLevelGetEntry: no active stats context");
   LevelEntry entry;
   if (hypredrv_StatsLevelGetEntry(stats, level, index, &entry) != 0)
      return hypredrv_ErrorFail(
         ERROR_UNKNOWN, "StatsLevelGetEntry: invalid level %d or index %d", level, index);
   if (entry_id) *entry_id = entry.id;
   LevelStats ls = ComputeLevelStats(stats, &entry);
   if (num_solves) *num_solves = ls.solves;
   if (setup_time) *setup_time = ls.setup;
   if (solve_time) *solve_time = ls.solve;
   if (linear_iters)
   {
      if (ls.iters > INT_MAX || ls.iters < INT_MIN)
         return hypredrv_ErrorFail(
            ERROR_OUT_OF_BOUNDS,
            "StatsLevelGetEntry: total iterations do not fit an int");
      *linear_iters = (int)ls.iters;
   }
   return ERROR_NONE;
}

void
hypredrv_StatsLevelPrint(const Stats *stats, int level)
{
   int count = hypredrv_StatsLevelGetCount(stats, level);
   if (!count) return;
   long long total_solves = 0, total_linear = 0;
   double    total_setup = 0.0, total_solve = 0.0;
   for (int i = 0; i < count; i++)
   {
      LevelStats ls = ComputeLevelStats(stats, &stats->level_entries[level][i]);
      total_solves += ls.solves;
      total_linear += ls.iters;
      total_setup += ls.setup;
      total_solve += ls.solve;
   }
   double inv_s = total_solves > 0 ? 1.0 / (double)total_solves : 0.0;
   double inv_c = 1.0 / (double)count;
   printf("\nAggregate Summary:\n"
          "--------------------------------------------------------------\n"
          "Total number of Non-linear iterations: %lld\n"
          "Total number of linear iterations:     %lld\n"
          "Avg. LS iterations:                    %.2f\n"
          "Avg. LS times: (setup, solve, total):  %.4f, %.4f, %.4f\n"
          "Total LS times: (setup, solve, total): %.4f, %.4f, %.4f\n"
          "Avg. LS iterations per timestep:       %.2f\n"
          "Avg. LS times per timestep: (s, s, t): %.4f, %.4f, %.4f\n"
          "--------------------------------------------------------------\n\n",
          total_solves, total_linear, (double)total_linear * inv_s, total_setup * inv_s,
          total_solve * inv_s, (total_setup + total_solve) * inv_s, total_setup,
          total_solve, total_setup + total_solve, (double)total_linear * inv_c,
          total_setup * inv_c, total_solve * inv_c, (total_setup + total_solve) * inv_c);
}
