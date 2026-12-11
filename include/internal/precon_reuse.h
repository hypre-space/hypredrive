/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef PRECON_REUSE_HEADER
#define PRECON_REUSE_HEADER

#include <stdbool.h>
#include "internal/containers.h"
#include "internal/object_fwd.h"
#include "internal/stats.h"

struct YAMLnode_struct;

typedef enum PreconReusePolicy_enum
{
   PRECON_REUSE_POLICY_STATIC = 0,
   PRECON_REUSE_POLICY_ADAPTIVE
} PreconReusePolicy;

typedef enum PreconReuseDirection_enum
{
   PRECON_REUSE_DIRECTION_ABOVE = 0,
   PRECON_REUSE_DIRECTION_BELOW
} PreconReuseDirection;

typedef enum PreconReuseMeanKind_enum
{
   PRECON_REUSE_MEAN_ARITHMETIC = 0,
   PRECON_REUSE_MEAN_GEOMETRIC,
   PRECON_REUSE_MEAN_HARMONIC,
   PRECON_REUSE_MEAN_RMS,
   PRECON_REUSE_MEAN_MIN,
   PRECON_REUSE_MEAN_MAX,
   PRECON_REUSE_MEAN_POWER
} PreconReuseMeanKind;

typedef enum PreconReuseTransformKind_enum
{
   PRECON_REUSE_TRANSFORM_RAW = 0,
   PRECON_REUSE_TRANSFORM_DELTA_FROM_BASELINE,
   PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE,
   PRECON_REUSE_TRANSFORM_RELATIVE_INCREASE
} PreconReuseTransformKind;

typedef enum PreconReuseBaselineKind_enum
{
   PRECON_REUSE_BASELINE_REBUILD = 0,
   PRECON_REUSE_BASELINE_WINDOW_MEAN
} PreconReuseBaselineKind;

typedef enum PreconReuseMetric_enum
{
   PRECON_REUSE_METRIC_ITERATIONS = 0,
   PRECON_REUSE_METRIC_SOLVE_TIME,
   PRECON_REUSE_METRIC_SETUP_TIME,
   PRECON_REUSE_METRIC_TOTAL_TIME,
   PRECON_REUSE_METRIC_SOLVE_OVERHEAD_VS_SETUP
} PreconReuseMetric;

typedef enum PreconReuseHistorySource_enum
{
   PRECON_REUSE_HISTORY_LINEAR_SOLVES = 0,
   PRECON_REUSE_HISTORY_ACTIVE_LEVEL,
   PRECON_REUSE_HISTORY_COMPLETED_LEVEL
} PreconReuseHistorySource;

typedef enum PreconReuseReduction_enum
{
   PRECON_REUSE_REDUCTION_NONE = 0,
   PRECON_REUSE_REDUCTION_MEAN,
   PRECON_REUSE_REDUCTION_SUM
} PreconReuseReduction;

typedef enum
{
   PRECON_REUSE_CREATE,
   PRECON_REUSE_SETUP,
   PRECON_REUSE_DESTROY
} PreconReusePhase;

typedef enum
{
   PRECON_REUSE_SECTION_ROOT,
   PRECON_REUSE_SECTION_GUARDS,
   PRECON_REUSE_SECTION_ADAPTIVE,
   PRECON_REUSE_SECTION_COMPONENT,
   PRECON_REUSE_SECTION_MEAN,
   PRECON_REUSE_SECTION_TRANSFORM,
   PRECON_REUSE_SECTION_HISTORY
} PreconReuseSection;

typedef struct PreconReuseMean_args_struct
{
   PreconReuseMeanKind kind;
   double              power;
} PreconReuseMean_args;

typedef struct PreconReuseTransform_args_struct
{
   PreconReuseTransformKind kind;
   PreconReuseBaselineKind  baseline;
   int                      amortization_window;
} PreconReuseTransform_args;

typedef struct PreconReuseHistory_args_struct
{
   PreconReuseHistorySource source;
   int                      level, max_points;
   PreconReuseReduction     reduction;
} PreconReuseHistory_args;

typedef struct PreconReuseScoreComponent_args_struct
{
   char                      name[64];
   int                       enabled;
   PreconReuseMetric         metric;
   double                    weight, target, scale;
   PreconReuseDirection      direction;
   PreconReuseMean_args      mean;
   PreconReuseTransform_args transform;
   PreconReuseHistory_args   history;
} PreconReuseScoreComponent_args;

typedef struct PreconReuseGuards_args_struct
{
   int       min_reuse_solves, max_reuse_solves, min_history_points;
   int       bad_decisions_to_rebuild, rebuild_on_new_timestep, rebuild_on_solver_failure;
   double    max_iteration_ratio, max_solve_time_ratio;
   IntArray *rebuild_on_new_level;
} PreconReuseGuards_args;

typedef struct PreconReuseAdaptive_args_struct
{
   double                          rebuild_threshold, positive_floor;
   PreconReuseScoreComponent_args *components;
   size_t                          num_components;
} PreconReuseAdaptive_args;

typedef struct PreconReuse_args_struct
{
   int                      enabled, frequency, per_timestep;
   IntArray                *linear_system_ids;
   PreconReusePolicy        policy;
   PreconReuseGuards_args   guards;
   PreconReuseAdaptive_args adaptive;
} PreconReuse_args;

typedef struct PreconReuseObservation_struct
{
   int    system_index, timestep_index, iters, solve_succeeded;
   int    level_ids[STATS_MAX_LEVELS];
   double setup_time, solve_time;
} PreconReuseObservation;

typedef struct PreconReuseState_struct PreconReuseState;

typedef struct PreconReuseDecision_struct
{
   int    should_rebuild, used_adaptive, age, history_points;
   double score;
   char   summary[1024];
} PreconReuseDecision;

typedef struct PreconReuseTimesteps_struct
{
   IntArray *ids;
   IntArray *starts;
} PreconReuseTimesteps;

StrArray       hypredrv_PreconReuseGetValidKeys(PreconReuseSection);
StrIntMapArray hypredrv_PreconReuseGetValidValues(PreconReuseSection, const char *);
void           hypredrv_PreconReuseSetDefaultArgs(PreconReuse_args *);
void           hypredrv_PreconReuseDestroyArgs(PreconReuse_args *);
void hypredrv_PreconReuseSetArgsFromYAML(PreconReuse_args *, struct YAMLnode_struct *);
PreconReuseState *hypredrv_PreconReuseStateCreate(const PreconReuse_args *,
                                                  const IntArray *, const Stats *);
void              hypredrv_PreconReuseStateDestroy(PreconReuseState **);
void              hypredrv_PreconReuseStateRecordObservation(PreconReuseState *,
                                                             const PreconReuseObservation *);
bool              hypredrv_PreconReuseDecide(hypredrv_t *, PreconReusePhase);
void              hypredrv_PreconReuseRecordSolve(hypredrv_t *, bool);
int hypredrv_PreconReuseResolveTimestepIndex(const IntArray *, const Stats *, int);
int hypredrv_PreconReuseShouldRebuildStatic(const PreconReuse_args *, const IntArray *,
                                            const Stats *, int);
int hypredrv_PreconReuseShouldRebuild(PreconReuseState *, int, PreconReuseDecision *);

#endif /* PRECON_REUSE_HEADER */
