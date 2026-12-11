/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef STATS_HEADER
#define STATS_HEADER

#include <stdio.h>
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/utils.h"

enum StatsConstants
{
   STATS_MAX_LEVELS        = 4,
   STATS_TIMESTEP_CAPACITY = 64,
   STATS_PATH_LABEL_LENGTH = 64
};

typedef enum
{
   HYPREDRV_ANNOTATE_BEGIN = 0,
   HYPREDRV_ANNOTATE_END   = 1
} HYPREDRV_AnnotateAction;

typedef struct
{
   char  *name;
   double start_time;
   int    level, annotation_id;
} AnnotationContext;

typedef struct
{
   int id, solve_start, system_start, solve_end;
} LevelEntry;

typedef enum
{
   STATS_MATRIX,
   STATS_RHS,
   STATS_DOFMAP,
   STATS_PREC,
   STATS_SOLVE,
   STATS_NUM_PHASES
} StatsPhase;

typedef struct
{
   double time[STATS_NUM_PHASES];
   double relative_residual, initial_residual;
   int    iterations;
   bool   solved;
   char   path[STATS_PATH_LABEL_LENGTH];
} StatsEntry;

typedef struct Stats_struct
{
   int               capacity, counter, reps, ls_counter, solve_end;
   int               matrix_counter, num_reps, num_systems;
   AnnotationContext level_stack[STATS_MAX_LEVELS];
   int               level_depth;
   StatsEntry       *entries;
   double            initialize, finalize, reset_x0, time_factor;
   bool              use_millisec;
   int               runtime_object_id;
   char              object_name[MAX_FILENAME_LENGTH];
   int               level_count[STATS_MAX_LEVELS], level_capacity[STATS_MAX_LEVELS];
   LevelEntry       *level_entries[STATS_MAX_LEVELS];
   int               level_active, level_current_id[STATS_MAX_LEVELS];
   int level_system_start[STATS_MAX_LEVELS], level_solve_start[STATS_MAX_LEVELS];
   int pending_timestep_id;
} Stats;

Stats   *hypredrv_StatsCreate(void);
void     hypredrv_StatsDestroy(Stats **stats_ptr);
uint32_t hypredrv_StatsAnnotate(Stats *, HYPREDRV_AnnotateAction, const char *);
/* Caliper region named by a printf format, without a timer; a no-op without Caliper. */
void hypredrv_CaliperRegion(HYPREDRV_AnnotateAction, const char *, ...)
   HYPREDRV_PRINTF_FORMAT(2, 3);
uint32_t    hypredrv_StatsAnnotateWithId(Stats *, HYPREDRV_AnnotateAction, const char *,
                                         int);
uint32_t    hypredrv_StatsAnnotateLevelWithId(Stats *, HYPREDRV_AnnotateAction, int,
                                              const char *, int);
void        hypredrv_StatsTimerSetMilliseconds(Stats *);
void        hypredrv_StatsTimerSetSeconds(Stats *);
void        hypredrv_StatsIterSet(Stats *, int);
void        hypredrv_StatsInitialResNormSet(Stats *, double);
void        hypredrv_StatsRelativeResNormSet(Stats *, double);
void        hypredrv_StatsSetNumReps(Stats *, int);
void        hypredrv_StatsSetNumLinearSystems(Stats *, int);
void        hypredrv_StatsSetObjectName(Stats *, const char *);
void        hypredrv_StatsSetPendingTimestepContext(Stats *, int);
int         hypredrv_StatsGetLinearSystemID(const Stats *);
const char *hypredrv_StatsGetLogObjectName(const Stats *, char *, size_t);
int         hypredrv_StatsGetLastIter(const Stats *);
double      hypredrv_StatsGetLastSetupTime(const Stats *);
double      hypredrv_StatsGetLastSolveTime(const Stats *);
int         hypredrv_StatsLevelGetCount(const Stats *, int);
int         hypredrv_StatsLevelGetEntry(const Stats *, int, int, LevelEntry *);
uint32_t    hypredrv_StatsLevelGetCountChecked(const Stats *, int, int *, const char *);
uint32_t hypredrv_StatsLevelGetEntrySummary(const Stats *, int, int, int *, int *, int *,
                                            double *, double *);
void     hypredrv_StatsLevelPrint(const Stats *, int);
void     hypredrv_StatsPrintToStream(const Stats *, int, FILE *);
void     hypredrv_StatsPrint(const Stats *, int);

#endif /* STATS_HEADER */
