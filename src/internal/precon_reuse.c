/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/precon_reuse.h"
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include "internal/error.h"
#include "internal/precon.h"
#include "internal/utils.h"
#include "logging.h"
#include "object.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define PR(x) PRECON_REUSE_##x
#define M(s, v) \
   {            \
      s, v      \
   }
#define REUSE_FAIL(...) (hypredrv_ErrorFail(ERROR_INVALID_VAL, __VA_ARGS__), false)
#define MAX_OBS PRECON_REUSE_MAX_OBSERVATIONS
#define BOOT_SOLVES PRECON_REUSE_BOOTSTRAP_SOLVES

enum
{
   PRECON_REUSE_BOOTSTRAP_SOLVES = 3,
   PRECON_REUSE_MAX_OBSERVATIONS = 256
};

typedef struct
{
   double setup_time, solve_time;
   int    num_solves, iterations;
} ReuseSample;

struct PreconReuseState_struct
{
   const PreconReuse_args *args;
   const IntArray         *timestep_starts;
   const Stats            *stats;
   PreconReuseObservation  obs[PRECON_REUSE_MAX_OBSERVATIONS];
   size_t                  head, count;
   double                  baseline_iters, baseline_setup_time, baseline_solve_time;
   PreconReuseObservation  baseline, last_observation;
   int                     last_rebuild_level_ids[STATS_MAX_LEVELS];
   int                     baseline_valid, bad_decision_streak;
   int                     last_solve_succeeded, last_decision_ls_id;
};

static const StrIntMap k_policy_map[]         = {M("static", PR(POLICY_STATIC)),
                                                 M("adaptive", PR(POLICY_ADAPTIVE)),
                                                 M("always", PR(POLICY_STATIC))};
static const StrIntMap k_direction_map[]      = {M("above", PR(DIRECTION_ABOVE)),
                                                 M("below", PR(DIRECTION_BELOW))};
static const StrIntMap k_mean_kind_map[]      = {M("arithmetic", PR(MEAN_ARITHMETIC)),
                                                 M("geometric", PR(MEAN_GEOMETRIC)),
                                                 M("harmonic", PR(MEAN_HARMONIC)),
                                                 M("rms", PR(MEAN_RMS)),
                                                 M("min", PR(MEAN_MIN)),
                                                 M("max", PR(MEAN_MAX)),
                                                 M("power", PR(MEAN_POWER))};
static const StrIntMap k_transform_kind_map[] = {
   M("raw", PR(TRANSFORM_RAW)),
   M("delta_from_baseline", PR(TRANSFORM_DELTA_FROM_BASELINE)),
   M("ratio_to_baseline", PR(TRANSFORM_RATIO_TO_BASELINE)),
   M("relative_increase", PR(TRANSFORM_RELATIVE_INCREASE))};
static const StrIntMap k_baseline_kind_map[] = {
   M("rebuild", PR(BASELINE_REBUILD)), M("window_mean", PR(BASELINE_WINDOW_MEAN))};
static const StrIntMap k_metric_map[] = {
   M("iterations", PR(METRIC_ITERATIONS)), M("solve_time", PR(METRIC_SOLVE_TIME)),
   M("setup_time", PR(METRIC_SETUP_TIME)), M("total_time", PR(METRIC_TOTAL_TIME)),
   M("solve_overhead_vs_setup", PR(METRIC_SOLVE_OVERHEAD_VS_SETUP))};
static const StrIntMap k_history_source_map[] = {
   M("linear_solves", PR(HISTORY_LINEAR_SOLVES)),
   M("active_level", PR(HISTORY_ACTIVE_LEVEL)),
   M("completed_level", PR(HISTORY_COMPLETED_LEVEL))};
static const StrIntMap k_reduction_map[] = {M("none", PR(REDUCTION_NONE)),
                                            M("mean", PR(REDUCTION_MEAN)),
                                            M("sum", PR(REDUCTION_SUM))};

StrArray
hypredrv_PreconReuseGetValidKeys(PreconReuseSection section)
{
   static const char *k_root[]   = {"enabled",
                                    "frequency",
                                    "linear_system_ids",
                                    "linear_solver_ids",
                                    "per_timestep",
                                    "type",
                                    "policy",
                                    "guards",
                                    "adaptive"};
   static const char *k_guards[] = {
      "min_reuse_solves",         "max_reuse_solves",          "min_history_points",
      "bad_decisions_to_rebuild", "max_iteration_ratio",       "max_solve_time_ratio",
      "rebuild_on_new_timestep",  "rebuild_on_solver_failure", "rebuild_on_new_level"};
   static const char *k_adaptive[] = {"rebuild_threshold", "positive_floor",
                                      "components"};
   static const char *k_comp[] = {"name",   "enabled", "metric", "weight",    "direction",
                                  "target", "scale",   "mean",   "transform", "history"};
   static const char *k_mean[] = {"kind", "power"};
   static const char *k_xform[]  = {"kind", "baseline", "amortization_window"};
   static const char *k_hist[]   = {"source", "level", "max_points", "reduction"};
   static const StrArray k_all[] = {[PR(SECTION_ROOT)]     = STR_ARRAY_CREATE(k_root),
                                    [PR(SECTION_GUARDS)]   = STR_ARRAY_CREATE(k_guards),
                                    [PR(SECTION_ADAPTIVE)] = STR_ARRAY_CREATE(k_adaptive),
                                    [PR(SECTION_COMPONENT)] = STR_ARRAY_CREATE(k_comp),
                                    [PR(SECTION_MEAN)]      = STR_ARRAY_CREATE(k_mean),
                                    [PR(SECTION_TRANSFORM)] = STR_ARRAY_CREATE(k_xform),
                                    [PR(SECTION_HISTORY)]   = STR_ARRAY_CREATE(k_hist)};
   return (unsigned)section < ARRAY_SIZE(k_all) ? k_all[section] : STR_ARRAY_VOID();
}

#define VM(sec, k, tbl)                  \
   {                                     \
      (sec), (k), (tbl), ARRAY_SIZE(tbl) \
   }
#define VO(k)          \
   {                   \
      -1, (k), NULL, 0 \
   }
StrIntMapArray
hypredrv_PreconReuseGetValidValues(PreconReuseSection section, const char *key)
{
   static const struct
   {
      int              sec;
      const char      *key;
      const StrIntMap *map;
      size_t           size;
   } k_maps[] = {VM(PR(SECTION_MEAN), "kind", k_mean_kind_map),
                 VM(PR(SECTION_TRANSFORM), "kind", k_transform_kind_map),
                 VM(-1, "type", k_policy_map),
                 VM(-1, "policy", k_policy_map),
                 VM(-1, "metric", k_metric_map),
                 VM(-1, "direction", k_direction_map),
                 VM(-1, "baseline", k_baseline_kind_map),
                 VM(-1, "source", k_history_source_map),
                 VM(-1, "reduction", k_reduction_map),
                 VO("enabled"),
                 VO("per_timestep"),
                 VO("rebuild_on_new_timestep"),
                 VO("rebuild_on_solver_failure")};
   for (size_t i = 0; key && i < ARRAY_SIZE(k_maps); i++)
      if ((k_maps[i].sec < 0 || k_maps[i].sec == (int)section) &&
          !strcmp(key, k_maps[i].key))
         return k_maps[i].map ? (StrIntMapArray){k_maps[i].map, k_maps[i].size}
                              : STR_INT_MAP_ARRAY_CREATE_ON_OFF();
   return STR_INT_MAP_ARRAY_VOID();
}
#undef VM
#undef VO
#undef M

static const PreconReuseScoreComponent_args k_comp_default = {
   .name      = "component",
   .enabled   = 1,
   .metric    = PR(METRIC_ITERATIONS),
   .weight    = 1.0,
   .direction = PR(DIRECTION_ABOVE),
   .target    = 1.25,
   .scale     = 0.25,
   .mean      = {.kind = PR(MEAN_ARITHMETIC), .power = 1.0},
   .transform = {.kind                = PR(TRANSFORM_RATIO_TO_BASELINE),
                 .baseline            = PR(BASELINE_REBUILD),
                 .amortization_window = 10},
   .history   = {.source     = PR(HISTORY_LINEAR_SOLVES),
                 .level      = -1,
                 .max_points = 5,
                 .reduction  = PR(REDUCTION_NONE)}};

void
hypredrv_PreconReuseSetDefaultArgs(PreconReuse_args *args)
{
   if (!args) return;
   *args = (PreconReuse_args){
      .policy   = PR(POLICY_STATIC),
      .guards   = {.max_reuse_solves          = -1,
                   .min_history_points        = 1,
                   .bad_decisions_to_rebuild  = 1,
                   .max_iteration_ratio       = -1.0,
                   .max_solve_time_ratio      = -1.0,
                   .rebuild_on_solver_failure = 1},
      .adaptive = {.rebuild_threshold = 1.0, .positive_floor = 1.0e-12}};
}

void
hypredrv_PreconReuseDestroyArgs(PreconReuse_args *args)
{
   if (!args) return;
   hypredrv_IntArrayDestroy(&args->linear_system_ids);
   hypredrv_IntArrayDestroy(&args->guards.rebuild_on_new_level);
   free(args->adaptive.components);
   args->adaptive.components     = NULL;
   args->adaptive.num_components = 0;
   args->frequency = args->per_timestep = args->enabled = 0;
}

static void
StateReset(PreconReuseState *state)
{
   static const PreconReuseObservation k_obs  = {.system_index    = -1,
                                                 .timestep_index  = -1,
                                                 .level_ids       = {-1, -1, -1, -1},
                                                 .iters           = -1,
                                                 .solve_succeeded = 1,
                                                 .setup_time      = -1.0,
                                                 .solve_time      = -1.0};
   const PreconReuse_args             *args   = state->args;
   const IntArray                     *starts = state->timestep_starts;
   const Stats                        *stats  = state->stats;
   *state                                     = (PreconReuseState){.args                 = args,
                                                                   .timestep_starts      = starts,
                                                                   .stats                = stats,
                                                                   .baseline             = k_obs,
                                                                   .last_observation     = k_obs,
                                                                   .last_solve_succeeded = 1,
                                                                   .last_decision_ls_id  = -1};
   for (int i = 0; i < STATS_MAX_LEVELS; i++)
      state->last_rebuild_level_ids[i] =
         (stats && stats->level_current_id[i] > 0) ? stats->level_current_id[i] - 1 : -1;
}

PreconReuseState *
hypredrv_PreconReuseStateCreate(const PreconReuse_args *args,
                                const IntArray *timestep_starts, const Stats *stats)
{
   if (!args)
      return (hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                 "Preconditioner reuse requires parsed arguments"),
              NULL);
   PreconReuseState *state = (PreconReuseState *)hypredrv_Calloc(
      1, sizeof(*state), "preconditioner reuse state");
   if (!state) return NULL;
   state->args            = args;
   state->timestep_starts = timestep_starts;
   state->stats           = stats;
   StateReset(state);
   return state;
}

void
hypredrv_PreconReuseStateDestroy(PreconReuseState **state)
{
   if (!state || !*state) return;
   free(*state);
   *state = NULL;
}

void
hypredrv_PreconReuseStateRecordObservation(PreconReuseState             *state,
                                           const PreconReuseObservation *obs)
{
   if (!state || !obs) return;
   size_t slot = (state->head + state->count) % MAX_OBS;
   if (state->count < MAX_OBS)
   {
      state->count++;
   }
   else
   {
      slot        = state->head;
      state->head = (state->head + 1u) % MAX_OBS;
   }
   state->obs[slot]            = *obs;
   state->last_observation     = *obs;
   state->last_solve_succeeded = obs->solve_succeeded;
   state->last_decision_ls_id  = -1;

   if (!state->baseline_valid && state->count == BOOT_SOLVES)
   {
      state->baseline = state->obs[state->head];
      double iters = 0.0, setup = 0.0, solve = 0.0;
      for (int i = 0; i < BOOT_SOLVES; i++)
      {
         const PreconReuseObservation *o =
            &state->obs[(state->head + (size_t)i) % MAX_OBS];
         iters += (double)o->iters;
         setup += o->setup_time;
         solve += o->solve_time;
      }
      double inv                 = 1.0 / (double)BOOT_SOLVES;
      state->baseline_iters      = iters * inv;
      state->baseline_setup_time = state->baseline.setup_time = setup * inv;
      state->baseline_solve_time = state->baseline.solve_time = solve * inv;
      state->baseline.iters = (int)lrint(state->baseline_iters);
      state->baseline_valid = 1;
   }
}

static int
CurrentLevelID(const Stats *stats, int level)
{
   if (!stats || (unsigned)level >= (unsigned)STATS_MAX_LEVELS ||
       !(stats->level_active & (1 << level)) || stats->level_current_id[level] <= 0)
      return -1;
   return stats->level_current_id[level] - 1;
}

static bool
ResolveTimestepContext(const IntArray *starts, const Stats *stats, int ls_id, int *ts_idx,
                       int *ts_start)
{
   *ts_idx = *ts_start = -1;
   if (ls_id < 0) return false;
   int idx = -1;
   for (size_t i = 0; starts && starts->data && i < starts->size; i++)
   {
      if (starts->data[i] > ls_id) break;
      idx = (int)i;
   }
   if (idx >= 0)
   {
      *ts_idx   = idx;
      *ts_start = starts->data[idx];
   }
   else
   {
      *ts_idx = CurrentLevelID(stats, 0);
      *ts_start =
         (stats && (stats->level_active & 1) && stats->level_system_start[0] >= 0 &&
          stats->level_system_start[0] <= ls_id)
            ? stats->level_system_start[0]
            : -1;
   }
   return (bool)(*ts_start >= 0 && ls_id >= *ts_start);
}

int
hypredrv_PreconReuseResolveTimestepIndex(const IntArray *timestep_starts,
                                         const Stats *stats, int system_index)
{
   int ts_idx = -1, ts_start = -1;
   ResolveTimestepContext(timestep_starts, stats, system_index, &ts_idx, &ts_start);
   return ts_idx;
}

void
hypredrv_PreconReuseRecordSolve(hypredrv_t *hypredrv, bool solve_succeeded)
{
   const PreconReuseState *st = hypredrv->precon_reuse_state;
   if (!st->args->enabled || st->args->policy != PR(POLICY_ADAPTIVE)) return;
   int                    sys_idx = hypredrv->current_system_index >= 0
                                       ? hypredrv->current_system_index
                                       : hypredrv_StatsGetLinearSystemID(st->stats);
   PreconReuseObservation obs     = {
          .system_index    = sys_idx,
          .timestep_index  = hypredrv_PreconReuseResolveTimestepIndex(st->timestep_starts,
                                                                      st->stats, sys_idx),
          .iters           = hypredrv_StatsGetLastIter(st->stats),
          .setup_time      = hypredrv_StatsGetLastSetupTime(st->stats),
          .solve_time      = hypredrv_StatsGetLastSolveTime(st->stats),
          .solve_succeeded = (int)solve_succeeded};
   for (int lvl = 0; lvl < STATS_MAX_LEVELS; lvl++)
      obs.level_ids[lvl] =
         st->stats->level_current_id[lvl] > 0 ? st->stats->level_current_id[lvl] - 1 : -1;
   hypredrv_PreconReuseStateRecordObservation(hypredrv->precon_reuse_state, &obs);
}

int
hypredrv_PreconReuseShouldRebuildStatic(const PreconReuse_args *args,
                                        const IntArray         *timestep_starts,
                                        const Stats *stats, int next_ls_id)
{
   if (!args) return 1;
   if (next_ls_id < 0) next_ls_id = 0;
   int freq = (args->enabled && args->frequency >= 0) ? args->frequency : 0;
   if (args->enabled && args->linear_system_ids && args->linear_system_ids->size > 0)
      return (int)hypredrv_IntArrayEntryExists(args->linear_system_ids, next_ls_id);
   if (args->enabled && args->per_timestep)
   {
      int ts_idx = -1, ts_start = -1;
      if (!ResolveTimestepContext(timestep_starts, stats, next_ls_id, &ts_idx,
                                  &ts_start) ||
          next_ls_id != ts_start)
         return 0;
      return ts_idx < 0 || (ts_idx % (freq > 0 ? freq : 1)) == 0;
   }
   return (next_ls_id % ((long long)freq + 1)) == 0;
}

static double
SampleMetric(const ReuseSample *s, PreconReuseMetric metric, PreconReuseReduction red)
{
   const double v[5] = {[PR(METRIC_ITERATIONS)] = (double)s->iterations,
                        [PR(METRIC_SOLVE_TIME)] = s->solve_time,
                        [PR(METRIC_SETUP_TIME)] = s->setup_time,
                        [PR(METRIC_TOTAL_TIME)] = s->setup_time + s->solve_time,
                        [PR(METRIC_SOLVE_OVERHEAD_VS_SETUP)] = s->solve_time};
   double       val  = v[(unsigned)metric < 5u ? metric : PR(METRIC_SOLVE_TIME)];
   if (red == PR(REDUCTION_MEAN) && s->num_solves > 0 &&
       metric != PR(METRIC_SOLVE_OVERHEAD_VS_SETUP))
      val /= (double)s->num_solves;
   return val;
}

static int
CollectCompletedLevelSamples(int level, const PreconReuseState *state, const Stats *stats,
                             ReuseSample *samples, int max_samples)
{
   int count    = 0;
   int start_ls = state->baseline_valid && state->baseline.system_index >= 0
                     ? state->baseline.system_index
                     : 0;
   for (int idx = hypredrv_StatsLevelGetCount(stats, level) - 1;
        idx >= 0 && count < max_samples; idx--)
   {
      LevelEntry entry;
      int        ns = 0, iters = 0;
      double     su = 0.0, sv = 0.0;
      if (hypredrv_StatsLevelGetEntry(stats, level, idx, &entry) != 0 ||
          (entry.system_start >= start_ls &&
           hypredrv_StatsLevelGetEntrySummary(stats, level, idx, NULL, &ns, &iters, &su,
                                              &sv) != 0))
      {
         hypredrv_ErrorCodeResetAll();
         continue;
      }
      if (entry.system_start >= start_ls)
         samples[count++] = (ReuseSample){su, sv, ns, iters};
   }
   return count;
}

static int
CollectSamples(const PreconReuseScoreComponent_args *c, const PreconReuseState *state,
               const Stats *stats, ReuseSample *samples, int max_samples)
{
   int count = 0;
   if (c->history.source == PR(HISTORY_COMPLETED_LEVEL))
   {
      count = CollectCompletedLevelSamples(c->history.level, state, stats, samples,
                                           max_samples);
   }
   else
   {
      int flvl = c->history.source == PR(HISTORY_ACTIVE_LEVEL) ? c->history.level : -1;
      int active_id = flvl >= 0 ? CurrentLevelID(stats, flvl) : -1;
      if (flvl >= 0 && active_id < 0) return 0;
      for (size_t j = 0; j < state->count && count < max_samples; j++)
      {
         const PreconReuseObservation *o =
            &state->obs[(state->head + state->count - 1u - j) % MAX_OBS];
         if (flvl >= 0 && o->level_ids[flvl] != active_id) continue;
         samples[count++] = (ReuseSample){o->setup_time, o->solve_time, 1, o->iters};
      }
   }
   for (int i = 0; i < count / 2; i++)
   {
      ReuseSample tmp        = samples[i];
      samples[i]             = samples[count - i - 1];
      samples[count - i - 1] = tmp;
   }
   return count;
}

static double
GeneralizedMean(const double *vals, int count, const PreconReuseMean_args *mean,
                double floor_val)
{
   if (count <= 0) return -1.0;
   if (mean->kind == PR(MEAN_MIN) || mean->kind == PR(MEAN_MAX))
   {
      double acc = vals[0];
      for (int i = 1; i < count; i++)
         acc = mean->kind == PR(MEAN_MIN) ? fmin(acc, vals[i]) : fmax(acc, vals[i]);
      return acc;
   }
   static const double k_pow[7] = {[PR(MEAN_ARITHMETIC)] = 1.0,
                                   [PR(MEAN_GEOMETRIC)]  = 0.0,
                                   [PR(MEAN_HARMONIC)]   = -1.0,
                                   [PR(MEAN_RMS)]        = 2.0};
   double p = mean->kind == PR(MEAN_POWER) ? mean->power : k_pow[mean->kind], acc = 0.0;
   if (fabs(p) < 1.0e-12)
   {
      for (int i = 0; i < count; i++) acc += log(fmax(vals[i], floor_val));
      return exp(acc / (double)count);
   }
   for (int i = 0; i < count; i++)
      acc += pow(p <= 0.0 ? fmax(vals[i], floor_val) : vals[i], p);
   return pow(acc / (double)count, 1.0 / p);
}

static double
BaselineValue(const PreconReuseScoreComponent_args *c, const PreconReuseState *state,
              const ReuseSample *samples, int count, double floor_val)
{
   if (c->metric == PR(METRIC_SOLVE_OVERHEAD_VS_SETUP)) return 1.0;
   if (c->transform.baseline == PR(BASELINE_WINDOW_MEAN))
   {
      double sum = 0.0;
      for (int i = 0; i < count; i++)
         sum += SampleMetric(samples + i, c->metric, c->history.reduction);
      return sum / (double)count;
   }
   if (!state->baseline_valid) return floor_val;
   ReuseSample base = {state->baseline_setup_time, state->baseline_solve_time, 1,
                       (int)lrint(state->baseline_iters)};
   return SampleMetric(&base, c->metric, PR(REDUCTION_NONE));
}

static double
TransformSample(const PreconReuseScoreComponent_args *c, const PreconReuseState *state,
                const ReuseSample *s, double base, double floor_val)
{
   if (c->metric == PR(METRIC_SOLVE_OVERHEAD_VS_SETUP))
   {
      double b_setup = state->baseline_valid ? state->baseline_setup_time : 0.0;
      double b_solve = state->baseline_valid ? state->baseline_solve_time : 0.0;
      double sv      = SampleMetric(s, PR(METRIC_SOLVE_TIME), c->history.reduction);
      return fmax(sv - b_solve, 0.0) /
             fmax(b_setup / (double)c->transform.amortization_window, floor_val);
   }
   double       raw    = SampleMetric(s, c->metric, c->history.reduction);
   double       b      = fmax(base, floor_val);
   double       diff   = fmax(raw - b, 0.0);
   const double out[4] = {[PR(TRANSFORM_RAW)]                 = raw,
                          [PR(TRANSFORM_DELTA_FROM_BASELINE)] = diff,
                          [PR(TRANSFORM_RATIO_TO_BASELINE)]   = raw / b,
                          [PR(TRANSFORM_RELATIVE_INCREASE)]   = diff / b};
   return out[(unsigned)c->transform.kind < 4u ? c->transform.kind : 0u];
}

static void
AppendSummary(char *summary, size_t cap, const char *text)
{
   size_t used = strlen(summary), sl = used ? 2u : 0u, tl = strlen(text);
   if (used >= cap - 1) return;
   const char *sep = used ? "; " : "";
   if (used + sl + tl >= cap - 1)
   {
      if (used + 4 <= cap - 1 && (used < 3 || strcmp(summary + used - 3, "...") != 0))
         snprintf(summary + used, cap - used, "%s...", sep);
      return;
   }
   snprintf(summary + used, cap - used, "%s%s", sep, text);
}

static int
UpdateBadStreak(PreconReuseState *state, int next_ls_id, int is_bad)
{
   if (state->last_decision_ls_id == next_ls_id) return state->bad_decision_streak;
   state->last_decision_ls_id = next_ls_id;
   state->bad_decision_streak = is_bad ? (state->bad_decision_streak + 1) : 0;
   return state->bad_decision_streak;
}

static bool HYPREDRV_PRINTF_FORMAT(4, 5)
   SetDecision(PreconReuseDecision *d, int *rebuild, int value, const char *fmt, ...)
{
   d->should_rebuild = *rebuild = value;
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(d->summary, sizeof(d->summary), fmt, ap);
   va_end(ap);
   return true;
}

static bool
AdaptiveContextChanged(const PreconReuseGuards_args *g, const IntArray *starts,
                       const Stats *stats, const PreconReuseState *st, int next_ls_id,
                       PreconReuseDecision *d, int *rebuild)
{
   int cur_ts = -1, cur_start = -1;
   if (st->count > 0 && g->rebuild_on_new_timestep &&
       ResolveTimestepContext(starts, stats, next_ls_id, &cur_ts, &cur_start) &&
       cur_ts >= 0 && st->last_observation.timestep_index >= 0 &&
       cur_ts != st->last_observation.timestep_index)
      return SetDecision(d, rebuild, 1,
                         "guard=new_timestep previous=%d current=%d start=%d",
                         st->last_observation.timestep_index, cur_ts, cur_start);
   for (size_t i = 0; g->rebuild_on_new_level && i < g->rebuild_on_new_level->size; i++)
   {
      int lvl = g->rebuild_on_new_level->data[i], cur = CurrentLevelID(stats, lvl);
      if (cur >= 0 && cur != st->last_rebuild_level_ids[lvl])
         return SetDecision(d, rebuild, 1,
                            "guard=new_level level=%d previous=%d current=%d", lvl,
                            st->last_rebuild_level_ids[lvl], cur);
   }
   return false;
}

static bool
AdaptiveGuardsDecide(const PreconReuse_args *args, const IntArray *starts,
                     const Stats *stats, PreconReuseState *st, int next_ls_id,
                     PreconReuseDecision *d, int *rebuild)
{
   const PreconReuseGuards_args *g = &args->guards;
   if (next_ls_id <= 0 || (!st->count && !st->baseline_valid))
      return SetDecision(d, rebuild, 1, "adaptive initial build");
   if (g->max_reuse_solves >= 0 && d->age >= g->max_reuse_solves)
      return SetDecision(d, rebuild, 1, "guard=max_reuse_solves age=%d limit=%d", d->age,
                         g->max_reuse_solves);
   if (st->count > 0 && g->rebuild_on_solver_failure && !st->last_solve_succeeded)
      return SetDecision(d, rebuild, 1, "guard=solver_failure last_solve_succeeded=0");
   if (AdaptiveContextChanged(g, starts, stats, st, next_ls_id, d, rebuild)) return true;
   const struct
   {
      const char *name, *field;
      double      limit, base, cur;
   } ratios[2] = {{"max_iteration_ratio", "iters", g->max_iteration_ratio,
                   st->baseline_iters, (double)st->last_observation.iters},
                  {"max_solve_time_ratio", "solve_time", g->max_solve_time_ratio,
                   st->baseline_solve_time, st->last_observation.solve_time}};
   for (int i = 0;
        st->baseline_valid && st->count > 0 && st->last_solve_succeeded && i < 2; i++)
      if (ratios[i].limit > 0.0 && ratios[i].base > 0.0 &&
          ratios[i].cur / ratios[i].base >= ratios[i].limit)
         return SetDecision(
            d, rebuild, 1, "guard=%s ratio=%.6g limit=%.6g baseline=%.6g %s=%.6g",
            ratios[i].name, ratios[i].cur / ratios[i].base, ratios[i].limit,
            ratios[i].base, ratios[i].field, ratios[i].cur);
   if (!st->baseline_valid)
   {
      UpdateBadStreak(st, next_ls_id, 0);
      return SetDecision(d, rebuild, 0,
                         "mode=bootstrap bootstrap=%d/%d baseline=pending streak=%d",
                         (int)st->count, BOOT_SOLVES, st->bad_decision_streak);
   }
   if (g->min_reuse_solves > 0 && d->age < g->min_reuse_solves)
   {
      UpdateBadStreak(st, next_ls_id, 0);
      return SetDecision(d, rebuild, 0,
                         "guard=min_reuse_solves age=%d limit=%d baseline_iters=%.6g "
                         "baseline_setup=%.6g baseline_solve=%.6g streak=%d",
                         d->age, g->min_reuse_solves, st->baseline_iters,
                         st->baseline_setup_time, st->baseline_solve_time,
                         st->bad_decision_streak);
   }
   return false;
}

static int
AdaptiveScore(const PreconReuse_args *args, const Stats *stats, PreconReuseState *st,
              int next_ls_id, PreconReuseDecision *d)
{
   int buf_size = 1;
   for (size_t i = 0; i < args->adaptive.num_components; i++)
      if (args->adaptive.components[i].enabled &&
          args->adaptive.components[i].history.max_points > buf_size)
         buf_size = args->adaptive.components[i].history.max_points;
   ReuseSample  stack_s[MAX_OBS];
   double       stack_v[MAX_OBS];
   ReuseSample *heap_buf =
      buf_size > MAX_OBS ? (ReuseSample *)hypredrv_Malloc(
                              (size_t)buf_size * (sizeof(ReuseSample) + sizeof(double)),
                              "adaptive reuse working buffers")
                         : NULL;
   if (buf_size > MAX_OBS && !heap_buf) return 1;
   ReuseSample *samples = heap_buf ? heap_buf : stack_s;
   double      *values  = heap_buf ? (double *)(heap_buf + buf_size) : stack_v;
   int          used = 0, max_hist = 0;
   for (size_t i = 0; i < args->adaptive.num_components; i++)
   {
      const PreconReuseScoreComponent_args *c = &args->adaptive.components[i];
      if (!c->enabled) continue;
      int n = CollectSamples(c, st, stats, samples,
                             c->history.max_points > 0 ? c->history.max_points : 1);
      if (n > max_hist) max_hist = n;
      if (n < args->guards.min_history_points) continue;
      double base = BaselineValue(c, st, samples, n, args->adaptive.positive_floor);
      for (int j = 0; j < n; j++)
         values[j] =
            TransformSample(c, st, samples + j, base, args->adaptive.positive_floor);
      double agg  = GeneralizedMean(values, n, &c->mean, args->adaptive.positive_floor);
      double sign = c->direction == PR(DIRECTION_ABOVE) ? 1.0 : -1.0;
      double contrib = c->weight * fmax(sign * (agg - c->target) / c->scale, 0.0);
      d->score += contrib;
      used++;
      char entry[256];
      snprintf(entry, sizeof(entry), "%s agg=%.6g contrib=%.6g pts=%d", c->name, agg,
               contrib, n);
      AppendSummary(d->summary, sizeof(d->summary), entry);
   }
   free(heap_buf);
   d->history_points = max_hist;
   if (!used)
   {
      UpdateBadStreak(st, next_ls_id, 0);
      snprintf(d->summary, sizeof(d->summary),
               "mode=adaptive history=insufficient points=%d required=%d "
               "baseline_iters=%.6g baseline_setup=%.6g baseline_solve=%.6g streak=%d",
               max_hist, args->guards.min_history_points, st->baseline_iters,
               st->baseline_setup_time, st->baseline_solve_time, st->bad_decision_streak);
      return 0;
   }
   static const char *const k_lbl[3] = {"good", "hold", "rebuild"};
   int                      is_bad   = d->score >= args->adaptive.rebuild_threshold;
   int                      streak   = UpdateBadStreak(st, next_ls_id, is_bad);
   d->should_rebuild = is_bad && streak >= args->guards.bad_decisions_to_rebuild;
   char status[256];
   snprintf(status, sizeof(status),
            "mode=adaptive bootstrap=%d/%d baseline_iters=%.6g baseline_setup=%.6g "
            "baseline_solve=%.6g streak=%d/%d threshold=%.6g status=%s",
            BOOT_SOLVES, BOOT_SOLVES, st->baseline_iters, st->baseline_setup_time,
            st->baseline_solve_time, streak, args->guards.bad_decisions_to_rebuild,
            args->adaptive.rebuild_threshold, k_lbl[is_bad + d->should_rebuild]);
   AppendSummary(d->summary, sizeof(d->summary), status);
   return d->should_rebuild;
}

int
hypredrv_PreconReuseShouldRebuild(PreconReuseState *state, int next_ls_id,
                                  PreconReuseDecision *decision)
{
   PreconReuseDecision discarded;
   if (!decision) decision = &discarded;
   *decision = (PreconReuseDecision){0};
   if (!state)
   {
      decision->should_rebuild = 1;
      snprintf(decision->summary, sizeof(decision->summary), "%s", "initial build");
      return 1;
   }
   const PreconReuse_args *args = state->args;
   decision->age                = (int)state->count;
   if (args->policy == PR(POLICY_ADAPTIVE) && args->enabled)
   {
      int rebuild              = 0;
      decision->used_adaptive  = 1;
      decision->history_points = (int)state->count;
      if (AdaptiveGuardsDecide(args, state->timestep_starts, state->stats, state,
                               next_ls_id, decision, &rebuild))
         return rebuild;
      return AdaptiveScore(args, state->stats, state, next_ls_id, decision);
   }
   decision->should_rebuild = hypredrv_PreconReuseShouldRebuildStatic(
      args, state->timestep_starts, state->stats, next_ls_id);
   snprintf(decision->summary, sizeof(decision->summary),
            "static enabled=%d freq=%d per_timestep=%d", args->enabled, args->frequency,
            args->per_timestep);
   return decision->should_rebuild;
}

static void
LogReuseDecision(hypredrv_t *hypredrv, PreconReusePhase phase, int next_ls_id,
                 int rebuild, const PreconReuseDecision *decision)
{
   static const char *const k_callers[3] = {"PreconCreate", "LinearSolverSetup",
                                            "PreconDestroy"};
   if (decision->used_adaptive)
      HYPREDRV_LOG_OBJECTF(2, hypredrv,
                           "%s adaptive reuse decision: next_ls_id=%d rebuild=%d "
                           "score=%.6g age=%d history_points=%d %s",
                           k_callers[phase], next_ls_id, rebuild, decision->score,
                           decision->age, decision->history_points, decision->summary);
   else
      HYPREDRV_LOG_OBJECTF(
         2, hypredrv, "%s preconditioner reuse decision: next_ls_id=%d rebuild=%d %s",
         k_callers[phase], next_ls_id, rebuild, decision->summary);
}

#if HYPRE_CHECK_MIN_VERSION(30100, 28)
static void
PreserveMGRHandles(hypredrv_t *hypredrv, PreconReusePhase phase, int next_ls_id)
{
   if (phase != PR(SETUP) && hypredrv->precon &&
       hypredrv_InputArgsActivePrecon(hypredrv->iargs)->method == PRECON_MGR)
   {
      MGR_args *mgr = &hypredrv_InputArgsActivePrecon(hypredrv->iargs)->mgr;
      int       nf = 0, ng = 0, nc = 0;
      hypredrv_MGRSelectCachedSolversToKeep(mgr, hypredrv->precon_reuse_timesteps.starts,
                                            hypredrv->stats, next_ls_id);
      hypredrv_MGRCountKeepFlags(mgr, &nf, &ng, &nc);
      if (nf || ng || nc)
         HYPREDRV_LOG_OBJECTF(
            2, hypredrv,
            "preserving cached MGR handles across %s: coarse=%d frelax=%d grelax=%d",
            (phase == PR(CREATE)) ? "recreate" : "destroy", nc, nf, ng);
   }
}
#endif

bool
hypredrv_PreconReuseDecide(hypredrv_t *hypredrv, PreconReusePhase phase)
{
   int                 next_ls_id = hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1;
   PreconReuseDecision decision   = {0};
   PreconReuseState   *st         = hypredrv->precon_reuse_state;
   int saved_streak = st->bad_decision_streak, saved_ls_id = st->last_decision_ls_id;
   int local_rebuild = 1;
   if (!hypredrv_ErrorCodeActive())
   {
      if (phase == PR(CREATE) && (!hypredrv->precon || !hypredrv->precon_is_setup))
      {
         bool pending = (bool)(hypredrv->precon && !hypredrv->precon->setup_called);
         decision.used_adaptive =
            hypredrv->iargs->precon_reuse.policy == PR(POLICY_ADAPTIVE);
         const char *reason = "recreate because previous setup failed";
         if (!hypredrv->precon) reason = "create because preconditioner is NULL";
         else if (pending) reason = "preconditioner pending setup";
         snprintf(decision.summary, sizeof(decision.summary), "%s", reason);
         local_rebuild = !pending;
      }
      else
      {
         local_rebuild = hypredrv_PreconReuseShouldRebuild(st, next_ls_id, &decision);
      }
   }
   int rebuild = 1;
   MPI_Allreduce(&local_rebuild, &rebuild, 1, MPI_INT, MPI_MAX, hypredrv->comm);
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm))
   {
      st->bad_decision_streak = saved_streak;
      st->last_decision_ls_id = saved_ls_id;
      return false;
   }
   if (rebuild != local_rebuild)
   {
      size_t used = strlen(decision.summary);
      snprintf(decision.summary + used, sizeof(decision.summary) - used,
               "%scollective_rebuild=%d local_rebuild=%d", used ? " " : "", rebuild,
               local_rebuild);
   }
   LogReuseDecision(hypredrv, phase, next_ls_id, rebuild, &decision);
   if (!rebuild) return false;
   if (phase == PR(CREATE) && hypredrv->iargs->precon_reuse.policy == PR(POLICY_ADAPTIVE))
      StateReset(st);
#if HYPRE_CHECK_MIN_VERSION(30100, 28)
   PreserveMGRHandles(hypredrv, phase, next_ls_id);
#endif
   return true;
}

enum
{
   SEEN_ENABLED    = 1u << 0,
   SEEN_FREQ       = 1u << 1,
   SEEN_LS_IDS     = 1u << 2,
   SEEN_PER_TS     = 1u << 3,
   SEEN_POLICY     = 1u << 4,
   SEEN_ADAPTIVE   = 1u << 5,
   SEEN_MIN_HIST   = 1u << 6,
   SEEN_BAD_DEC    = 1u << 7,
   SEEN_MAX_IT_RAT = 1u << 8,
   SEEN_ALWAYS     = 1u << 9
};

typedef enum
{
   RF_INT,
   RF_DBL,
   RF_ENUM,
   RF_STR
} ReuseFieldKind;

enum
{
   RC_ANY,
   RC_GE0,
   RC_GT0,
   RC_RATIO
};

typedef struct
{
   const char      *name;
   const StrIntMap *map;
   size_t           offset, size, map_size;
   ReuseFieldKind   kind;
   uint8_t          check;
   uint16_t         seen_bit;
} ReuseFieldSpec;

#define RFE(st, fld, k, chk, bit)                                                 \
   {                                                                              \
      #fld, NULL, offsetof(st, fld), sizeof(((st *)0)->fld), 0, (k), (chk), (bit) \
   }
#define RFM(st, fld, m, bit)                                                           \
   {                                                                                   \
      #fld, (m), offsetof(st, fld), sizeof(((st *)0)->fld), ARRAY_SIZE(m), RF_ENUM, 0, \
         (bit)                                                                         \
   }

static bool
RejectVal(YAMLnode *node, const char *what, const char *val)
{
   hypredrv_ErrorFail(ERROR_INVALID_VAL, "Invalid %s: '%s'", what, val ? val : "");
   if (node) YAML_NODE_SET_INVALID_VAL(node);
   return false;
}

static bool
ParseScalarChild(const ReuseFieldSpec *specs, size_t nspecs, char *base, YAMLnode *child,
                 uint16_t *seen, const char *section)
{
   const ReuseFieldSpec *sp = NULL;
   for (size_t i = 0; i < nspecs && !sp; i++)
      if (!strcmp(specs[i].name, child->key)) sp = &specs[i];
   if (!sp)
   {
      hypredrv_ErrorFail(ERROR_INVALID_KEY,
                         "Unknown key under preconditioner.reuse%s%s: '%s'",
                         section[0] ? "." : "", section, child->key);
      YAML_NODE_SET_INVALID_KEY(child);
      return false;
   }
   const char *val = hypredrv_YAMLnodeValue(child), *sval = val ? val : "";
   char       *dst = base + sp->offset;
   bool        ok  = true;
   int         iv  = 0;
   double      dv  = 0.0;
   if (sp->kind == RF_INT)
   {
      ok = hypredrv_ParseInt(val, &iv);
      dv = (double)iv;
   }
   else if (sp->kind == RF_DBL)
   {
      ok = hypredrv_ParseDouble(val, &dv);
   }
   else if (sp->kind == RF_ENUM)
   {
      StrIntMapArray m =
         sp->map ? (StrIntMapArray){sp->map, sp->map_size} : hypredrv_OnOffMapArray;
      ok = hypredrv_StrIntMapArrayLookup(m, val, &iv);
   }
   else
   {
      snprintf(dst, sp->size, "%s", sval);
   }
   if (ok && (sp->kind == RF_INT || sp->kind == RF_DBL))
   {
      const bool bnd[4] = {[RC_ANY]   = true,
                           [RC_GE0]   = (bool)(dv >= 0.0),
                           [RC_GT0]   = (bool)(dv > 0.0),
                           [RC_RATIO] = (bool)(dv == -1.0 || dv > 0.0)};
      ok                = bnd[sp->check];
   }
   if (!ok)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Invalid preconditioner.reuse.%s.%s: '%s'",
                         section, child->key, sval);
      YAML_NODE_SET_INVALID_VAL(child);
      return false;
   }
   if (sp->kind == RF_DBL) memcpy(dst, &dv, sizeof(dv));
   else if (sp->kind != RF_STR) memcpy(dst, &iv, sizeof(iv));
   if (seen) *seen |= sp->seen_bit;
   YAML_NODE_SET_VALID(child);
   return true;
}

static bool
ParseComponentNode(YAMLnode *node, PreconReuseScoreComponent_args *c, int idx)
{
   typedef PreconReuseScoreComponent_args CompA;
   typedef PreconReuseMean_args           MeanA;
   typedef PreconReuseTransform_args      XformA;
   typedef PreconReuseHistory_args        HistA;
   static const ReuseFieldSpec            comp_specs[] = {
      RFE(CompA, name, RF_STR, RC_ANY, 0),   RFE(CompA, enabled, RF_ENUM, RC_ANY, 0),
      RFM(CompA, metric, k_metric_map, 0),   RFM(CompA, direction, k_direction_map, 0),
      RFE(CompA, weight, RF_DBL, RC_GE0, 0), RFE(CompA, target, RF_DBL, RC_ANY, 0),
      RFE(CompA, scale, RF_DBL, RC_GT0, 0)};
   static const ReuseFieldSpec mean_specs[]  = {RFM(MeanA, kind, k_mean_kind_map, 0),
                                                RFE(MeanA, power, RF_DBL, RC_ANY, 0)};
   static const ReuseFieldSpec xform_specs[] = {
      RFM(XformA, kind, k_transform_kind_map, 0),
      RFM(XformA, baseline, k_baseline_kind_map, 0),
      RFE(XformA, amortization_window, RF_INT, RC_GT0, 0)};
   static const ReuseFieldSpec hist_specs[] = {
      RFM(HistA, source, k_history_source_map, 0), RFE(HistA, level, RF_INT, RC_ANY, 0),
      RFE(HistA, max_points, RF_INT, RC_GT0, 0),
      RFM(HistA, reduction, k_reduction_map, 0)};
   static const struct
   {
      const char           *key, *section, *sh_label;
      size_t                offset, nspecs, sh_size;
      const ReuseFieldSpec *specs;
      const StrIntMap      *sh_map;
   } k_subs[3] = {
      {"mean", "adaptive.score.mean", "preconditioner.reuse.adaptive.score mean",
       offsetof(CompA, mean), ARRAY_SIZE(mean_specs), ARRAY_SIZE(k_mean_kind_map),
       mean_specs, k_mean_kind_map},
      {"transform", "adaptive.score.transform", "preconditioner.reuse transform",
       offsetof(CompA, transform), ARRAY_SIZE(xform_specs),
       ARRAY_SIZE(k_transform_kind_map), xform_specs, k_transform_kind_map},
      {"history", "adaptive.score.history", NULL, offsetof(CompA, history),
       ARRAY_SIZE(hist_specs), 0, hist_specs, NULL}};
   *c = k_comp_default;
   snprintf(c->name, sizeof(c->name), "component_%d", idx);
   YAML_NODE_ITERATE(node, child)
   {
      int sub = -1;
      for (int s = 0; s < 3 && sub < 0; s++)
         if (!strcmp(child->key, k_subs[s].key)) sub = s;
      if (sub < 0)
      {
         if (!ParseScalarChild(comp_specs, ARRAY_SIZE(comp_specs), (char *)c, child, NULL,
                               "adaptive.score.components"))
            return false;
         continue;
      }
      if (!child->children && k_subs[sub].sh_map)
      {
         int iv = 0;
         if (!hypredrv_StrIntMapArrayLookup(
                (StrIntMapArray){k_subs[sub].sh_map, k_subs[sub].sh_size},
                hypredrv_YAMLnodeValue(child), &iv))
            return RejectVal(NULL, k_subs[sub].sh_label, hypredrv_YAMLnodeValue(child));
         if (sub == 0) c->mean.kind = (PreconReuseMeanKind)iv;
         else c->transform.kind = (PreconReuseTransformKind)iv;
      }
      YAML_NODE_ITERATE(child, gc)
      if (!ParseScalarChild(k_subs[sub].specs, k_subs[sub].nspecs,
                            (char *)c + k_subs[sub].offset, gc, NULL,
                            k_subs[sub].section))
         return false;
      YAML_NODE_SET_VALID(child);
      if (sub == 2 && c->history.source != PR(HISTORY_LINEAR_SOLVES) &&
          (unsigned)c->history.level >= (unsigned)STATS_MAX_LEVELS)
         return REUSE_FAIL("preconditioner.reuse history source '%d' requires level",
                           (int)c->history.source);
   }
   YAML_NODE_SET_VALID(node);
   return true;
}

static bool
ParseRebuildOnNewLevel(YAMLnode *child, PreconReuseGuards_args *guards)
{
   IntArray *levels = NULL;
   bool      ok     = true;
   if (child->children)
   {
      levels = hypredrv_IntArrayCreate(hypredrv_YAMLnodeSequenceSize(child));
      if (!levels)
      {
         hypredrv_AllocationFailure("Failed to allocate guard levels");
         return false;
      }
      size_t idx = 0;
      for (YAMLnode *it = child->children; it && ok; it = it->next)
      {
         if (strcmp(it->key, "-") != 0) continue;
         YAMLnode *ln = hypredrv_YAMLnodeFindChildByKey(it, "level");
         ok =
            hypredrv_ParseInt(hypredrv_YAMLnodeValue(ln ? ln : it), &levels->data[idx++]);
         if (ok) YAML_NODE_SET_VALID(it);
      }
   }
   else
   {
      hypredrv_StrToIntArray(hypredrv_YAMLnodeValue(child), &levels);
      ok = (bool)(levels != NULL);
   }
   for (size_t i = 0; ok && i < levels->size; i++)
      ok = (bool)((unsigned)levels->data[i] < (unsigned)STATS_MAX_LEVELS);
   if (!ok)
   {
      hypredrv_IntArrayDestroy(&levels);
      if (!child->children) YAML_NODE_SET_INVALID_VAL(child);
      return REUSE_FAIL("Invalid preconditioner.reuse.guards.rebuild_on_new_level");
   }
   hypredrv_IntArrayDestroy(&guards->rebuild_on_new_level);
   guards->rebuild_on_new_level = levels;
   YAML_NODE_SET_VALID(child);
   return true;
}

static bool
ParseAdaptiveComponents(YAMLnode *child, PreconReuseAdaptive_args *ad)
{
   size_t count = hypredrv_YAMLnodeSequenceSize(child);
   if (!count)
      return REUSE_FAIL("preconditioner.reuse.adaptive.components cannot be empty");
   PreconReuseScoreComponent_args *list =
      (PreconReuseScoreComponent_args *)hypredrv_Calloc(count, sizeof(*list),
                                                        "adaptive components");
   if (!list) return false;
   size_t idx = 0;
   for (YAMLnode *it = child->children; it; it = it->next)
   {
      if (strcmp(it->key, "-") != 0) continue;
      if (!ParseComponentNode(it, &list[idx], (int)idx))
      {
         free(list);
         return false;
      }
      idx++;
   }
   free(ad->components);
   ad->components     = list;
   ad->num_components = count;
   YAML_NODE_SET_VALID(child);
   return true;
}

static bool
ParsePolicyValue(const char *val, PreconReusePolicy *policy, bool *is_always)
{
   int iv = 0;
   if (!hypredrv_StrIntMapArrayLookup(STR_INT_MAP_ARRAY_CREATE(k_policy_map), val, &iv))
      return false;
   *policy    = (PreconReusePolicy)iv;
   *is_always = (bool)(val && !strcmp(val, "always"));
   return true;
}

static bool
FinalizeReuseArgs(PreconReuse_args *args, YAMLnode *parent, uint16_t seen)
{
   if (seen & SEEN_ALWAYS)
   {
      IntArray *ids = hypredrv_IntArrayCreate(1);
      if (!ids || !ids->data)
      {
         hypredrv_IntArrayDestroy(&ids);
         hypredrv_AllocationFailure(
            "Failed to allocate preconditioner.reuse.always selector");
         YAML_NODE_SET_INVALID_VAL(parent);
         return false;
      }
      ids->data[0] = 0;
      hypredrv_IntArrayDestroy(&args->linear_system_ids);
      args->linear_system_ids = ids;
   }
   if (args->policy == PR(POLICY_ADAPTIVE))
   {
      if (!args->adaptive.num_components)
      {
         PreconReuseScoreComponent_args *list =
            (PreconReuseScoreComponent_args *)hypredrv_Calloc(
               2, sizeof(*list), "default adaptive reuse components");
         if (!list)
         {
            YAML_NODE_SET_INVALID_VAL(parent);
            return false;
         }
         list[0] = list[1] = k_comp_default;
         snprintf(list[0].name, sizeof(list[0].name), "efficiency");
         list[0].metric = PR(METRIC_SOLVE_OVERHEAD_VS_SETUP);
         list[0].target = list[0].scale = 1.0;
         list[0].transform.kind         = PR(TRANSFORM_RAW);
         snprintf(list[1].name, sizeof(list[1].name), "stability");
         list[1].target    = 1.5;
         list[1].scale     = 0.5;
         list[1].mean.kind = PR(MEAN_RMS);
         free(args->adaptive.components);
         args->adaptive.components     = list;
         args->adaptive.num_components = 2;
      }
      if (!(seen & SEEN_MIN_HIST)) args->guards.min_history_points = BOOT_SOLVES;
      if (!(seen & SEEN_BAD_DEC)) args->guards.bad_decisions_to_rebuild = 2;
      if (!(seen & SEEN_MAX_IT_RAT)) args->guards.max_iteration_ratio = 3.0;
   }
   if (!args->enabled)
   {
      hypredrv_IntArrayDestroy(&args->linear_system_ids);
      args->frequency = args->per_timestep = 0;
   }
   return true;
}

static bool
ParseRootChild(PreconReuse_args *args, YAMLnode *child, uint16_t *seen)
{
   typedef PreconReuse_args         RArgs;
   typedef PreconReuseGuards_args   GArgs;
   typedef PreconReuseAdaptive_args AArgs;
   static const ReuseFieldSpec      root_specs[] = {
      RFE(RArgs, enabled, RF_ENUM, RC_ANY, SEEN_ENABLED),
      RFE(RArgs, frequency, RF_INT, RC_GE0, SEEN_FREQ),
      RFE(RArgs, per_timestep, RF_ENUM, RC_ANY, 0)};
   static const ReuseFieldSpec guards_specs[] = {
      RFE(GArgs, min_reuse_solves, RF_INT, RC_GE0, 0),
      RFE(GArgs, max_reuse_solves, RF_INT, RC_ANY, 0),
      RFE(GArgs, min_history_points, RF_INT, RC_GT0, SEEN_MIN_HIST),
      RFE(GArgs, bad_decisions_to_rebuild, RF_INT, RC_GT0, SEEN_BAD_DEC),
      RFE(GArgs, max_iteration_ratio, RF_DBL, RC_RATIO, SEEN_MAX_IT_RAT),
      RFE(GArgs, max_solve_time_ratio, RF_DBL, RC_RATIO, 0),
      RFE(GArgs, rebuild_on_new_timestep, RF_ENUM, RC_ANY, 0),
      RFE(GArgs, rebuild_on_solver_failure, RF_ENUM, RC_ANY, 0)};
   static const ReuseFieldSpec adaptive_specs[] = {
      RFE(AArgs, rebuild_threshold, RF_DBL, RC_ANY, 0),
      RFE(AArgs, positive_floor, RF_DBL, RC_GT0, 0)};
   const char *val = hypredrv_YAMLnodeValue(child);
   if (!strcmp(child->key, "linear_system_ids") ||
       !strcmp(child->key, "linear_solver_ids"))
   {
      IntArray *ids = NULL;
      hypredrv_StrToIntArray(val, &ids);
      if (!ids) return RejectVal(child, "preconditioner.reuse.linear_system_ids", val);
      hypredrv_IntArrayDestroy(&args->linear_system_ids);
      args->linear_system_ids = ids;
      *seen |= SEEN_LS_IDS;
   }
   else if (!strcmp(child->key, "type") || !strcmp(child->key, "policy"))
   {
      bool is_always = false;
      if (!ParsePolicyValue(val, &args->policy, &is_always))
         return RejectVal(child, "value for preconditioner.reuse.type", val);
      *seen |= SEEN_POLICY | (is_always ? SEEN_ALWAYS : 0u);
   }
   else if (!strcmp(child->key, "guards"))
   {
      YAML_NODE_ITERATE(child, gc)
      if (!strcmp(gc->key, "rebuild_on_new_level"))
      {
         if (!ParseRebuildOnNewLevel(gc, &args->guards)) return false;
      }
      else if (!ParseScalarChild(guards_specs, ARRAY_SIZE(guards_specs),
                                 (char *)&args->guards, gc, seen, "guards"))
      {
         return false;
      }
   }
   else if (!strcmp(child->key, "adaptive"))
   {
      YAML_NODE_ITERATE(child, gc)
      if (!strcmp(gc->key, "components"))
      {
         if (!ParseAdaptiveComponents(gc, &args->adaptive)) return false;
      }
      else if (!ParseScalarChild(adaptive_specs, ARRAY_SIZE(adaptive_specs),
                                 (char *)&args->adaptive, gc, NULL, "adaptive"))
      {
         return false;
      }
      *seen |= SEEN_ADAPTIVE;
   }
   else
   {
      if (!ParseScalarChild(root_specs, ARRAY_SIZE(root_specs), (char *)args, child, seen,
                            ""))
         return false;
      if (!strcmp(child->key, "per_timestep") && args->per_timestep) *seen |= SEEN_PER_TS;
      return true;
   }
   YAML_NODE_SET_VALID(child);
   return true;
}

static const char *
ValidateReuseCombinations(const PreconReuse_args *args, uint16_t seen)
{
   bool     is_static  = (bool)(args->policy == PR(POLICY_STATIC));
   uint16_t static_sel = seen & (SEEN_FREQ | SEEN_LS_IDS | SEEN_PER_TS);
   if ((seen & SEEN_ALWAYS) && !args->enabled)
      return "always cannot be combined with enabled: off";
   if (is_static && ((seen & SEEN_ADAPTIVE) || args->adaptive.num_components > 0))
      return "adaptive block requires type: adaptive";
   if (!is_static && ((seen & SEEN_ALWAYS) || static_sel))
      return "type: adaptive cannot be combined with always, frequency, "
             "linear_system_ids, or per_timestep";
   if (is_static && (seen & SEEN_ALWAYS) && static_sel)
      return "always cannot be combined with frequency, linear_system_ids, or "
             "per_timestep";
   if (is_static && (seen & SEEN_LS_IDS) && (seen & (SEEN_FREQ | SEEN_PER_TS)))
      return "linear_system_ids cannot be combined with frequency or per_timestep";
   return NULL;
}

void
hypredrv_PreconReuseSetArgsFromYAML(PreconReuse_args *args, YAMLnode *parent)
{
   if (!args || !parent) return;
   if (!parent->children && parent->val && parent->val[0])
   {
      bool     is_always = false;
      uint16_t seen      = 0;
      bool     ok        = hypredrv_ParseInt(parent->val, &args->frequency);
      if (ok) args->policy = PR(POLICY_STATIC);
      else if ((ok = ParsePolicyValue(parent->val, &args->policy, &is_always)))
         seen = is_always ? SEEN_ALWAYS : 0u;
      if (!ok)
      {
         (void)RejectVal(parent, "preconditioner.reuse value", parent->val);
         return;
      }
      args->enabled = 1;
      if (FinalizeReuseArgs(args, parent, seen)) YAML_NODE_SET_VALID(parent);
      return;
   }
   uint16_t seen = 0;
   YAML_NODE_ITERATE(parent, child)
   if (!ParseRootChild(args, child, &seen)) return;
   if (!(seen & SEEN_ENABLED)) args->enabled = 1;
   if ((seen & SEEN_ADAPTIVE) && !(seen & SEEN_POLICY))
      args->policy = PR(POLICY_ADAPTIVE);
   const char *err = ValidateReuseCombinations(args, seen);
   if (err)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "preconditioner.reuse: %s", err);
      YAML_NODE_SET_INVALID_VAL(parent);
      return;
   }
   (void)FinalizeReuseArgs(args, parent, seen);
}
