/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <limits.h>
#include <mpi.h>
#include <stdio.h>
#include <string.h>

#include "HYPREDRV.h"
#include "internal/error.h"
#include "internal/stats.h"
#include "test_helpers.h"

static void
annotate_pair(Stats *s, const char *name)
{
   hypredrv_StatsAnnotate(s, HYPREDRV_ANNOTATE_BEGIN, name);
   hypredrv_StatsAnnotate(s, HYPREDRV_ANNOTATE_END, name);
}

static void
test_Stats_lifecycle_timers_and_annotations(void)
{
   Stats *s = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(s);

   hypredrv_StatsTimerSetMilliseconds(s);
   hypredrv_StatsTimerSetSeconds(s);
   hypredrv_StatsSetNumReps(s, 2);
   hypredrv_StatsSetNumLinearSystems(s, 1);

   /* Negative-counter bootstrap for rhs/dofmap/prec before any matrix annotation */
   annotate_pair(s, "rhs");
   annotate_pair(s, "dofmap");
   annotate_pair(s, "prec");

   /* Basic lifecycle annotations, aliases, Run* ignore, unknown keys, and setters */
   annotate_pair(s, "matrix");
   annotate_pair(s, "system");
   hypredrv_StatsAnnotateWithId(s, HYPREDRV_ANNOTATE_BEGIN, "matrix", -1);
   hypredrv_StatsAnnotateWithId(s, HYPREDRV_ANNOTATE_END, "matrix", -1);

   hypredrv_ErrorStateReset();
   annotate_pair(s, "RunStep");
   ASSERT_EQ(hypredrv_ErrorCodeGet() & ERROR_UNKNOWN_TIMING, 0);

   hypredrv_StatsAnnotate(s, HYPREDRV_ANNOTATE_BEGIN, "not_a_timer");
   ASSERT_NE(hypredrv_ErrorCodeGet() & ERROR_UNKNOWN_TIMING, 0);
   hypredrv_ErrorStateReset();
   hypredrv_StatsAnnotate(s, HYPREDRV_ANNOTATE_END, "not_a_timer_either");
   ASSERT_NE(hypredrv_ErrorCodeGet() & ERROR_UNKNOWN_TIMING, 0);
   hypredrv_ErrorStateReset();

   annotate_pair(s, "reset_x0");
   annotate_pair(s, "prec");
   hypredrv_StatsIterSet(s, 7);
   hypredrv_StatsInitialResNormSet(s, 3.0e-2);
   hypredrv_StatsRelativeResNormSet(s, 1.0e-6);
   annotate_pair(s, "solve");
   /* Second repetition triggers reps > 0 path on reset_x0 */
   annotate_pair(s, "reset_x0");
   annotate_pair(s, "solve");

   annotate_pair(s, "initialize");
   annotate_pair(s, "finalize");

   (void)hypredrv_StatsGetLinearSystemID(s);
   (void)hypredrv_StatsGetLastIter(s);
   (void)hypredrv_StatsGetLastSetupTime(s);
   (void)hypredrv_StatsGetLastSolveTime(s);
   hypredrv_StatsPrint(s, 0);
   hypredrv_StatsDestroy(&s);
   ASSERT_NULL(s);

   /* Library callers skipping reset_x0 still advance linear system ID once per system */
   s = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(s);
   for (int i = 0; i < 3; i++)
   {
      annotate_pair(s, "system");
      ASSERT_EQ(hypredrv_StatsGetLinearSystemID(s), i - 1);
      annotate_pair(s, "solve");
      ASSERT_EQ(hypredrv_StatsGetLinearSystemID(s), i);
      annotate_pair(s, "solve");
      ASSERT_EQ(hypredrv_StatsGetLinearSystemID(s), i);
   }
   hypredrv_StatsDestroy(&s);

   /* Pending timestep context + nested level path */
   s = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(s);
   hypredrv_StatsSetPendingTimestepContext(s, 42);
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 0, "L0", -1);
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 1, "L1", -1);
   annotate_pair(s, "matrix");
   annotate_pair(s, "reset_x0");
   annotate_pair(s, "solve");
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 1, "L1", -1);
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, "L0", -1);
   hypredrv_StatsDestroy(&s);
}

static void
test_Stats_level_annotations_and_errors(void)
{
   Stats *s = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(s);

   /* Nested levels, query APIs, and error branches */
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 0, "L0", -1);
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 1, "L1", -1);
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 1, "L1", -1);
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, "L0", -1);
   ASSERT_TRUE(hypredrv_StatsLevelGetCount(s, 0) >= 0);

   LevelEntry entry;
   (void)hypredrv_StatsLevelGetEntry(s, 0, 0, &entry);
   (void)hypredrv_StatsLevelGetEntry(s, 0, -1, &entry);
   hypredrv_StatsLevelPrint(s, 0);

   /* Invalid levels, duplicate begin, end without begin, mismatched name */
   hypredrv_ErrorStateReset();
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, -1, "bad", -1);
   ASSERT_NE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL, 0);
   hypredrv_ErrorStateReset();
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, STATS_MAX_LEVELS, "bad",
                                     -1);
   ASSERT_NE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL, 0);

   hypredrv_ErrorStateReset();
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 0, "L0", -1);
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 0, "L0dup", -1);
   ASSERT_NE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL, 0);
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, "L0", -1);

   hypredrv_ErrorStateReset();
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 2, "ghost", -1);
   ASSERT_EQ(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL, 0);

   hypredrv_ErrorStateReset();
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 1, "L1", -1);
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 1, "wrong", -1);
   ASSERT_NE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL, 0);
   hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 1, "L1", -1);

   /* Checked count helper */
   int count = 0;
   hypredrv_ErrorStateReset();
   ASSERT_NE(hypredrv_StatsLevelGetCountChecked(s, 0, NULL, "utest"), ERROR_NONE);
   hypredrv_ErrorStateReset();
   ASSERT_NE(hypredrv_StatsLevelGetCountChecked(NULL, 0, &count, "utest"), ERROR_NONE);
   hypredrv_ErrorStateReset();
   ASSERT_NE(hypredrv_StatsLevelGetCountChecked(s, -1, &count, "utest"), ERROR_NONE);
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_StatsLevelGetCountChecked(s, 0, &count, "utest"), ERROR_NONE);
   hypredrv_StatsDestroy(&s);

   /* Long annotation identity + distinct id from name + failed transition preservation */
   s = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(s);
   char name[1537];
   memset(name, 'a', sizeof(name) - 1);
   name[sizeof(name) - 1] = '\0';
   memcpy(name, "literal-%n-%s-", 14);
   ASSERT_EQ(hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 0, name, 7),
             ERROR_NONE);
   char *active_name = s->level_stack[0].name;
   ASSERT_EQ(hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, name, 8),
             ERROR_INVALID_VAL);
   ASSERT_PTR_EQ(s->level_stack[0].name, active_name);
   ASSERT_EQ_SIZE(strlen(active_name), strlen(name) + 2);
   ASSERT_EQ(strcmp(active_name + strlen(name), "-7"), 0);
   hypredrv_ErrorStateReset();
   name[sizeof(name) - 2] = 'b';
   ASSERT_EQ(hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, name, 7),
             ERROR_INVALID_VAL);
   name[sizeof(name) - 2] = 'a';
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, name, 7),
             ERROR_NONE);
   ASSERT_NULL(s->level_stack[0].name);
   ASSERT_EQ(s->level_count[0], 1);

   ASSERT_EQ(
      hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 0, "step-7", -1),
      ERROR_NONE);
   ASSERT_EQ(hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, "step", 7),
             ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, "step-7", -2),
             ERROR_NONE);
   hypredrv_StatsDestroy(&s);

   /* Failed allocation transition preserves stack context */
   s = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(s);
   ASSERT_EQ(hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 0, "step", 7),
             ERROR_NONE);
   active_name         = s->level_stack[0].name;
   LevelEntry *entries = s->level_entries[0];
   int         cap     = s->level_capacity[0];
   s->level_count[0]   = INT_MAX;
   ASSERT_EQ(hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, "step", 7),
             ERROR_ALLOCATION);
   ASSERT_PTR_EQ(s->level_stack[0].name, active_name);
   ASSERT_PTR_EQ(s->level_entries[0], entries);
   ASSERT_EQ(s->level_capacity[0], cap);
   ASSERT_EQ(s->level_depth, 1);
   s->level_count[0] = 0;
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, "step", 7),
             ERROR_NONE);
   s->level_current_id[0] = INT_MAX;
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 0, "step", 8),
             ERROR_ALLOCATION);
   ASSERT_EQ(s->level_depth, 0);
   hypredrv_ErrorStateReset();
   hypredrv_StatsDestroy(&s);

   /* Level summary wrapper, repetitions, and integer overflow guard */
   s = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(s);
   s->entries[0].solved = s->entries[1].solved = true;
   s->level_count[0]                           = 1;
   s->level_entries[0][0].id                   = 7;
   s->level_entries[0][0].solve_start          = 0;
   s->level_entries[0][0].solve_end            = 2;
   s->entries[0].iterations                    = 3;
   s->entries[1].iterations                    = 5;
   s->entries[0].time[STATS_PREC]              = 1.0;
   s->entries[1].time[STATS_PREC]              = 2.0;
   s->entries[0].time[STATS_SOLVE]             = 4.0;
   s->entries[1].time[STATS_SOLVE]             = 6.0;
   int    entry_id = 0, num_solves = 0, linear_iters = 0;
   double setup_time = 0.0, solve_time = 0.0;
   ASSERT_EQ(hypredrv_StatsLevelGetEntrySummary(s, 0, 0, &entry_id, &num_solves,
                                                &linear_iters, &setup_time, &solve_time),
             0);
   ASSERT_EQ(entry_id, 7);
   ASSERT_EQ(num_solves, 2);
   ASSERT_EQ(linear_iters, 8);
   ASSERT_EQ_DOUBLE(setup_time, 3.0, 1e-12);
   ASSERT_EQ_DOUBLE(solve_time, 10.0, 1e-12);
   ASSERT_EQ(hypredrv_StatsLevelGetEntrySummary(s, 0, 0, NULL, NULL, NULL, NULL, NULL),
             0);
   ASSERT_NE(hypredrv_StatsLevelGetEntrySummary(s, 0, -1, &entry_id, &num_solves,
                                                &linear_iters, &setup_time, &solve_time),
             0);
   hypredrv_StatsDestroy(&s);

   s = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(s);
   for (int level_entry = 0; level_entry < 2; level_entry++)
   {
      hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 0, "step", -1);
      for (int build = 0; build < 2; build++) annotate_pair(s, "matrix");
      for (int rep = 0; rep < 3; rep++)
      {
         annotate_pair(s, "reset_x0");
         hypredrv_StatsAnnotate(s, HYPREDRV_ANNOTATE_BEGIN, "solve");
         hypredrv_StatsIterSet(s, level_entry + rep + 1);
         hypredrv_StatsAnnotate(s, HYPREDRV_ANNOTATE_END, "solve");
      }
      hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, "step", -1);
      int solves = 0, iterations = 0;
      ASSERT_EQ(hypredrv_StatsLevelGetEntrySummary(s, 0, level_entry, NULL, &solves,
                                                   &iterations, NULL, NULL),
                ERROR_NONE);
      ASSERT_EQ(solves, 3);
      ASSERT_EQ(iterations, 6 + 3 * level_entry);
   }
   hypredrv_StatsIterSet(s, INT_MAX);
   int iterations = 0;
   ASSERT_EQ(hypredrv_StatsLevelGetEntrySummary(s, 0, 1, NULL, NULL, &iterations, NULL,
                                                NULL),
             ERROR_OUT_OF_BOUNDS);
   hypredrv_ErrorStateReset();
   hypredrv_StatsDestroy(&s);
}

static void
test_Stats_capacity_growth(void)
{
   Stats *s = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(s);

   /* 65 iterations grow both main entry array and level entry array past 64 */
   for (int i = 0; i < 65; i++)
   {
      hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_BEGIN, 0, "L0", -1);
      annotate_pair(s, "matrix");
      annotate_pair(s, "reset_x0");
      annotate_pair(s, "solve");
      hypredrv_StatsAnnotateLevelWithId(s, HYPREDRV_ANNOTATE_END, 0, "L0", -1);
   }
   ASSERT_TRUE(hypredrv_StatsLevelGetCount(s, 0) >= 64);
   hypredrv_StatsDestroy(&s);
}

static void
test_Stats_print_and_stream_branches(void)
{
   Stats *s = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(s);

   hypredrv_StatsPrintToStream(NULL, 1, stdout);
   hypredrv_StatsPrintToStream(s, 1, NULL);
   hypredrv_StatsPrintToStream(s, 0, stdout);

   s->counter                         = 2;
   s->matrix_counter                  = 0;
   s->ls_counter                      = 1;
   s->entries[0].iterations           = 2;
   s->entries[1].iterations           = 0;
   s->entries[2].iterations           = 4;
   s->entries[0].time[STATS_PREC]     = 0.1;
   s->entries[1].time[STATS_PREC]     = 0.0;
   s->entries[2].time[STATS_PREC]     = 0.2;
   s->entries[0].time[STATS_SOLVE]    = 0.3;
   s->entries[1].time[STATS_SOLVE]    = 0.0;
   s->entries[2].time[STATS_SOLVE]    = 0.4;
   s->entries[0].initial_residual     = 1.0;
   s->entries[1].initial_residual     = 0.0;
   s->entries[2].initial_residual     = 2.0;
   s->entries[0].relative_residual    = 0.1;
   s->entries[1].relative_residual    = 0.0;
   s->entries[2].relative_residual    = 0.2;
   s->entries[0].time[STATS_DOFMAP]   = 0.01;
   s->entries[0].time[STATS_RHS]      = 0.02;
   s->entries[0].time[STATS_MATRIX]   = 0.03;
   s->entries[1].time[STATS_DOFMAP]   = 0.0;
   s->entries[1].time[STATS_RHS]      = 0.0;
   s->entries[1].time[STATS_MATRIX]   = 0.0;
   s->entries[2].time[STATS_DOFMAP]   = 0.5;
   s->entries[2].time[STATS_RHS]      = 0.5;
   s->entries[2].time[STATS_MATRIX]   = 0.5;

   hypredrv_StatsPrintToStream(s, 1, stdout);
   hypredrv_StatsPrintToStream(s, 2, stdout);

   hypredrv_StatsSetObjectName(s, "objA");
   hypredrv_StatsPrint(s, 2);
   hypredrv_StatsSetObjectName(s, "");
   hypredrv_StatsPrint(s, 2);

   for (int i = 0; i < s->capacity; i++) s->entries[i].path[0] = '\0';
   memset(s->entries[0].path, 'a', (size_t)(STATS_PATH_LABEL_LENGTH - 1));
   s->entries[0].path[STATS_PATH_LABEL_LENGTH - 1] = '\0';
   hypredrv_StatsPrint(s, 1);

   FILE *tmp = tmpfile();
   ASSERT_NOT_NULL(tmp);
   /* Also exercise EntryHasSolve with iterations == 0 && solve_time > 0.0 */
   s->entries[0].iterations     = 0;
   s->entries[0].time[STATS_SOLVE] = 0.25;
   hypredrv_StatsPrintToStream(s, 1, tmp);
   fclose(tmp);

   hypredrv_StatsDestroy(&s);
}

static void
test_Stats_null_pointer_guards(void)
{
   hypredrv_ErrorStateReset();
   hypredrv_StatsDestroy(NULL);
   Stats *dead = NULL;
   hypredrv_StatsDestroy(&dead);

   hypredrv_StatsAnnotate(NULL, HYPREDRV_ANNOTATE_BEGIN, "matrix");
   hypredrv_StatsAnnotateLevelWithId(NULL, HYPREDRV_ANNOTATE_BEGIN, 0, "L", -1);
   hypredrv_StatsAnnotateLevelWithId(NULL, HYPREDRV_ANNOTATE_END, 0, "L", -1);
   hypredrv_StatsTimerSetMilliseconds(NULL);
   hypredrv_StatsTimerSetSeconds(NULL);
   hypredrv_StatsIterSet(NULL, 1);
   hypredrv_StatsInitialResNormSet(NULL, 1.0);
   hypredrv_StatsRelativeResNormSet(NULL, 1.0);
   hypredrv_StatsSetNumReps(NULL, 1);
   hypredrv_StatsSetNumLinearSystems(NULL, 1);
   hypredrv_StatsSetObjectName(NULL, "x");
   hypredrv_StatsSetPendingTimestepContext(NULL, 0);

   ASSERT_EQ(hypredrv_StatsGetLinearSystemID(NULL), -1);
   ASSERT_EQ(hypredrv_StatsGetLastIter(NULL), -1);
   ASSERT_EQ_DOUBLE(hypredrv_StatsGetLastSetupTime(NULL), 0.0, 0.0);
   ASSERT_EQ_DOUBLE(hypredrv_StatsGetLastSolveTime(NULL), 0.0, 0.0);
   ASSERT_EQ(hypredrv_StatsLevelGetCount(NULL, 0), 0);

   LevelEntry le;
   ASSERT_NE(hypredrv_StatsLevelGetEntry(NULL, 0, 0, &le), 0);
   Stats *sx = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(sx);
   ASSERT_NE(hypredrv_StatsLevelGetEntry(sx, 0, 0, NULL), 0);
   hypredrv_StatsDestroy(&sx);

   int    eid = 0, ns = 0, li = 0;
   double st = 0.0, sv = 0.0;
   ASSERT_NE(hypredrv_StatsLevelGetEntrySummary(NULL, 0, 0, &eid, &ns, &li, &st, &sv), 0);
   hypredrv_StatsLevelPrint(NULL, 0);
   hypredrv_StatsPrint(NULL, 1);
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

   RUN_TEST(test_Stats_lifecycle_timers_and_annotations);
   RUN_TEST(test_Stats_level_annotations_and_errors);
   RUN_TEST(test_Stats_capacity_growth);
   RUN_TEST(test_Stats_print_and_stream_branches);
   RUN_TEST(test_Stats_null_pointer_guards);

   MPI_Finalize();
   return 0;
}
