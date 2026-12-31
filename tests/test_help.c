/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "internal/help.h"
#include "test_helpers.h"

static char *
capture_help_with_status(const char *topic, int *status)
{
   FILE *fp = tmpfile();
   ASSERT_NOT_NULL(fp);

   int rc = hypredrv_HelpPrint(fp, "hypredrive-cli", topic);
   ASSERT_EQ(fflush(fp), 0);
   long length = ftell(fp);
   ASSERT_TRUE(length >= 0);
   rewind(fp);
   char *buf = malloc((size_t)length + 1);
   ASSERT_NOT_NULL(buf);
   size_t size = fread(buf, 1, (size_t)length, fp);
   ASSERT_FALSE(ferror(fp));
   ASSERT_EQ_SIZE(size, (size_t)length);
   buf[size] = '\0';
   fclose(fp);
   if (status) *status = rc;
   return buf;
}

static void
assert_contains(const char *text, const char *needle)
{
   if (!strstr(text, needle))
   {
      fprintf(stderr, "FAIL: expected output to contain \"%s\"\nOutput:\n%s\n", needle,
              text);
      exit(1);
   }
}

static void
assert_not_contains(const char *text, const char *needle)
{
   if (strstr(text, needle))
   {
      fprintf(stderr, "FAIL: expected output NOT to contain \"%s\"\nOutput:\n%s\n",
              needle, text);
      exit(1);
   }
}

static void
test_HelpPrint_topics_table(void)
{
   static const struct
   {
      const char *topic;
      const char *required[8];
      const char *forbidden;
   } cases[] = {
      {NULL, {"general", "linear_system", "solver", "preconditioner", NULL}, NULL},
      {"general", {"device_lazy_init", "Defer GPU device initialization", NULL}, NULL},
      {"solver", {"pcg", "gmres", "fgmres", "bicgstab", NULL}, NULL},
      {"solver:gmres:max_iter",
       {"Help for solver:gmres:max_iter",
        "max_iter  <value>  Maximum number of iterations", NULL},
       NULL},
      {"solver.gmres.max_iter", {"Help for solver:gmres:max_iter", NULL}, NULL},
      {"solver:gmres",
       {"skip_real_res_check  <one of>  Skip GMRES real residual verification",
        "on/yes/true (1)", "off/no/false (0)", NULL},
       NULL},
      {"solver:dsuperlu",
       {"SuperLU_DIST direct solver", "parallel_symbolic", "column_permutation",
        "lookahead_etree", NULL},
       NULL},
      {"solver:mumps",
       {"MUMPS direct solver", "pivot_threshold", "ooc_directory", "parallel_ordering",
        NULL},
       NULL},
      {"solver:mumps:icntl", {"MUMPS integer controls", "<integer>", NULL}, NULL},
      {"solver:mumps:cntl", {"MUMPS real controls", NULL}, NULL},
      {"solver:dsuperlu:row_permutation",
       {"row_permutation", "mc64", "hwpm", NULL},
       NULL},
      {"solver:mumps:icntl:7",
       {"Help for solver:mumps:icntl:7", "Configuration value", NULL},
       NULL},
      {"solver:mumps:cntl:1",
       {"Help for solver:mumps:cntl:1", "Configuration value", NULL},
       NULL},
      {"preconditioner:mgr:coarsest_level:mumps", {"MUMPS direct solver", NULL}, NULL},
      {"preconditioner:mgr:coarsest_level:pcd", {"mass_solver", "reuse_ap", NULL}, NULL},
      {"preconditioner:mgr:coarsest_level:pcd:mass_solver:pcg", {"max_iter", NULL}, NULL},
      {"preconditioner:mgr:level:0:f_relaxation:dsuperlu",
       {"SuperLU_DIST direct solver", NULL},
       NULL},
      {"linear_system",
       {"init_guess_mode", "previous", "rhs_mode", "randsol", NULL},
       NULL},
      {"linear_system:print_system",
       {"enabled", "every_n_systems", "setup_time_over", "build (1)", "apply (4)",
        "matrix", "selectors", NULL},
       NULL},
      {"linear_system:print_system:selectors:0",
       {"basis", "linear_system", "iterations", "threshold", NULL},
       NULL},
      {"preconditioner:mgr",
       {"matched_q_sweeps", "ignored by afsai", "interp_sweeps", "interp_weight",
        "injection_upcycle", "pmax", "G-row contract", NULL},
       NULL},
      {"preconditioner:mgr:level:f_relaxation",
       {"num_sweeps", "jacobi", "none (-1)", "Nested topics:", "amg", NULL},
       NULL},
      {"preconditioner:mgr:level:0",
       {"matched_q", "off (0)", "on/polynomial (1)", "afsai (2)", "Q=S*G^T*G*S",
        "matched_f_backsolve", "Selected-level matched F or Schur-GMRES(1) action", NULL},
       NULL},
      {"preconditioner:mgr:level:0:f_relaxation",
       {"symmetric_diagonal_scaling", NULL},
       NULL},
      {"preconditioner:mgr:level:0:f_relaxation:amg",
       {"Help for preconditioner:mgr:level:0:f_relaxation:amg", "AMG preconditioner",
        "coarsening", NULL},
       NULL},
      {"preconditioner:reuse",
       {"frequency", "static/always", "guards", "adaptive", NULL},
       NULL},
      {"preconditioner:reuse:guards",
       {"min_reuse_solves", "rebuild_on_solver_failure", NULL},
       NULL},
      {"preconditioner:reuse:adaptive", {"rebuild_threshold", "components", NULL}, NULL},
      {"preconditioner:reuse:adaptive:components",
       {"metric", "history", "<index>", NULL},
       NULL},
      {"preconditioner:reuse:adaptive:components:0:mean",
       {"kind", "arithmetic", "rms", "power", NULL},
       "static/always"},
      {"preconditioner:reuse:adaptive:components:0:transform",
       {"ratio_to_baseline", "window_mean", "amortization_window", NULL},
       NULL},
      {"preconditioner:reuse:adaptive:components:0:history",
       {"linear_solves", "completed_level", "none (0)", "mean (1)", "sum (2)", NULL},
       NULL},
   };

   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      int   status = -1;
      char *out    = capture_help_with_status(cases[i].topic, &status);
      ASSERT_EQ(status, 0);
      for (size_t j = 0; cases[i].required[j] != NULL; j++)
      {
         assert_contains(out, cases[i].required[j]);
      }
      if (cases[i].forbidden)
      {
         assert_not_contains(out, cases[i].forbidden);
      }
      free(out);
   }
}

static void
test_HelpPrint_unknown_topic(void)
{
   int   status = 0;
   char *out    = capture_help_with_status("preconditioner:does_not_exist", &status);
   ASSERT_EQ(status, 1);
   assert_contains(out, "Unknown help topic");
   assert_contains(out, "Nested topics:");
   free(out);
}

static void
test_HelpRequested_joins_topic_args(void)
{
   char  topic[128];
   char *argv[] = {"hypredrive-cli", "--help", "preconditioner", "mgr", "level"};
   ASSERT_EQ(hypredrv_HelpRequested(5, argv, topic, sizeof(topic)), 1);
   ASSERT_STREQ(topic, "preconditioner:mgr:level");
}

int
main(void)
{
   RUN_TEST(test_HelpPrint_topics_table);
   RUN_TEST(test_HelpPrint_unknown_topic);
   RUN_TEST(test_HelpRequested_joins_topic_args);
   return 0;
}
