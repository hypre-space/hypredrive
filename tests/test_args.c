/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "HYPREDRV.h"
#ifndef _MSC_VER
#include <unistd.h>
#endif

#include "internal/args.h"
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/precon_reuse.h"
#include "internal/presets.h"
#include "internal/scaling.h"
#include "internal/stats.h"
#include "internal/utils.h"
#include "internal/yaml.h"
#include "object.h"
#include "test_helpers.h"
#include "test_solution_helpers.h"

static input_args *
parse_config(const char *yaml_text)
{
   input_args *args    = NULL;
   char       *argv0   = strdup(yaml_text);
   char       *argv[1] = {argv0};

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args, NULL);
   free(argv0);
   return args;
}

static input_args *
parse_config_with_overrides(const char *yaml_text, int override_argc,
                            char **override_argv)
{
   input_args *args  = NULL;
   char       *argv0 = strdup(yaml_text);
   char      **argv  = (char **)calloc((size_t)override_argc + 1, sizeof(char *));
   argv[0]           = argv0;
   for (int i = 0; i < override_argc; i++) argv[i + 1] = override_argv[i];

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, override_argc + 1, argv,
                                         &args, NULL);
   free(argv);
   free(argv0);
   return args;
}

static void
test_InputArgsParse_general_ls_and_solver_options(void)
{
   /* Default vendor flags, general defaults, and missing solver keeps PCG default */
   input_args *args = parse_config("preconditioner: amg\n");
   ASSERT_NOT_NULL(args);
#ifdef HYPRE_USING_GPU
   ASSERT_EQ(args->general.use_vendor_spgemm, 1);
   ASSERT_EQ(args->general.use_vendor_spmv, 1);
#if defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP)
   ASSERT_EQ(args->general.use_vendor_sptrans, 0);
#else
   ASSERT_EQ(args->general.use_vendor_sptrans, 1);
#endif
#else
   ASSERT_EQ(args->general.use_vendor_spgemm, 0);
   ASSERT_EQ(args->general.use_vendor_spmv, 0);
   ASSERT_EQ(args->general.use_vendor_sptrans, 0);
#endif
   ASSERT_STREQ(args->general.name, "");
   ASSERT_STREQ(args->general.statistics_filename, "");
   ASSERT_EQ(args->general.device_lazy_init, 0);
   ASSERT_EQ(args->solver.method, SOLVER_PCG);
   hypredrv_InputArgsDestroy(&args);

   /* All general flags, statistics levels, linear_system keys, scaling, and exec_policy
    * mirror */
   args = parse_config("general:\n"
                       "  name: flow-solver\n"
                       "  statistics_filename: stats.out\n"
                       "  warmup: yes\n"
                       "  statistics: 2\n"
                       "  use_millisec: yes\n"
                       "  device_lazy_init: no\n"
                       "  print_config_params: no\n"
                       "  exec_policy: device\n"
                       "  use_vendor_spgemm: yes\n"
                       "  use_vendor_spmv: yes\n"
                       "  use_vendor_sptrans: yes\n"
                       "  num_repetitions: 3\n"
                       "  dev_pool_size: 2\n"
                       "  uvm_pool_size: 3\n"
                       "  host_pool_size: 4\n"
                       "  pinned_pool_size: 0.25\n"
                       "linear_system:\n"
                       "  matrix_filename: m.bin\n"
                       "  rhs_filename: r.bin\n"
                       "  rhs_mode: file\n"
                       "solver:\n"
                       "  scaling:\n"
                       "    enabled: 1\n"
                       "    type: rhs_l2\n"
                       "  pcg:\n"
                       "    max_iter: 50\n"
                       "preconditioner:\n"
                       "  amg:\n"
                       "    print_level: 0\n");
   ASSERT_NOT_NULL(args);
   ASSERT_STREQ(args->general.name, "flow-solver");
   ASSERT_STREQ(args->general.statistics_filename, "stats.out");
   ASSERT_EQ(args->general.warmup, 1);
   ASSERT_EQ(args->general.statistics, 2);
   ASSERT_TRUE(args->general.use_millisec);
   ASSERT_EQ(args->general.print_config_params, 0);
   ASSERT_EQ(args->general.exec_policy, 1);
   ASSERT_EQ(args->ls.exec_policy, 1);
   ASSERT_EQ(args->general.use_vendor_spgemm, 1);
   ASSERT_EQ(args->general.use_vendor_spmv, 1);
   ASSERT_EQ(args->general.use_vendor_sptrans, 1);
   ASSERT_EQ(args->general.num_repetitions, 3);
   ASSERT_EQ((int)(args->general.dev_pool_size / (double)GB_TO_BYTES), 2);
   ASSERT_EQ((int)(args->general.uvm_pool_size / (double)GB_TO_BYTES), 3);
   ASSERT_EQ((int)(args->general.host_pool_size / (double)GB_TO_BYTES), 4);
   ASSERT_TRUE(args->general.pinned_pool_size > 0);
   ASSERT_STREQ(args->ls.matrix_filename, "m.bin");
   ASSERT_STREQ(args->ls.rhs_filename, "r.bin");
   ASSERT_EQ((int)args->ls.rhs_mode, 2);
   ASSERT_EQ(args->scaling.enabled, 1);
   ASSERT_EQ((int)args->scaling.type, (int)SCALING_RHS_L2);
   ASSERT_EQ(args->solver.method, SOLVER_PCG);
   hypredrv_InputArgsDestroy(&args);

   /* Host exec_policy mirror + lib_mode vs driver_mode print_config_params */
   args =
      parse_config("general:\n  exec_policy: host\nsolver: pcg\npreconditioner: amg\n");
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->general.exec_policy, 0);
   ASSERT_EQ(args->ls.exec_policy, 0);
   hypredrv_InputArgsDestroy(&args);

   input_args *lib = NULL, *drv = NULL;
   char       *simple_argv[] = {"preconditioner: amg\n"};
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, true, 1, simple_argv, &lib, NULL);
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, simple_argv, &drv,
                                         NULL);
   ASSERT_EQ(lib->general.print_config_params, 0);
   ASSERT_EQ(drv->general.print_config_params, 1);
   hypredrv_InputArgsDestroy(&lib);
   hypredrv_InputArgsDestroy(&drv);

   /* Solver value-only shorthands + root solver/precon not shadowed by nested wrapper */
   const struct
   {
      const char *yaml;
      solver_t    method;
   } solver_cases[] = {
      {"solver: bicgstab\npreconditioner: amg\n", SOLVER_BICGSTAB},
      {"solver: fgmres\npreconditioner: amg\n", SOLVER_FGMRES},
      {"wrapper:\n  solver: bicgstab\n  preconditioner: fsai\nsolver: "
       "pcg\npreconditioner: amg\n",
       SOLVER_PCG},
   };
   for (size_t i = 0; i < sizeof(solver_cases) / sizeof(solver_cases[0]); i++)
   {
      args = parse_config(solver_cases[i].yaml);
      ASSERT_NOT_NULL(args);
      ASSERT_EQ(args->solver.method, solver_cases[i].method);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->method, PRECON_BOOMERAMG);
      hypredrv_InputArgsDestroy(&args);
   }
}

static void
test_InputArgsParse_precon_methods_variants_and_presets(void)
{
   /* Value-only fsai, stationary jacobi/gauss-seidel, and AMG relaxation type */
   input_args *args = parse_config("solver: gmres\npreconditioner: fsai\n");
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->method, PRECON_FSAI);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->fsai.print_level, 0);
   hypredrv_InputArgsDestroy(&args);

   const struct
   {
      const char *name;
      HYPRE_Int   relax_type;
   } stationary[] = {
#ifdef HYPRE_USING_GPU
      {"jacobi", 7}, /* Jacobi through the matvec: weighted Jacobi has no device code */
#else
      {"jacobi", 0},
#endif
      {"gauss-seidel", 3}};
   for (size_t i = 0; i < 2; i++)
   {
      char yaml[128];
      snprintf(yaml, sizeof(yaml), "solver: gmres\npreconditioner: %s\n",
               stationary[i].name);
      args = parse_config(yaml);
      ASSERT_NOT_NULL(args);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->method, PRECON_BOOMERAMG);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.coarsening.max_levels, 1);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.relaxation.type,
                stationary[i].relax_type);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.relaxation.down_sweeps, 1);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.relaxation.up_sweeps, 0);
      hypredrv_InputArgsDestroy(&args);
   }

   args = parse_config("solver: gmres\npreconditioner:\n  amg:\n    relaxation:\n"
                       "      type: 8\n      down_type: 13\n");
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.relaxation.type, 8);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.relaxation.down_type, 13);
   hypredrv_InputArgsDestroy(&args);
   args = parse_config("solver: gmres\npreconditioner:\n  amg:\n    relaxation:\n"
                       "      type: l1-hsgs\n");
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.relaxation.type, 8);
   hypredrv_InputArgsDestroy(&args);
   args = parse_config("solver: gmres\npreconditioner: amg\n");
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.relaxation.type, -1);
   hypredrv_InputArgsDestroy(&args);

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   args = parse_config("solver: pcg\npreconditioner: schwarz\n");
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->method, PRECON_SCHWARZ);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->schwarz.variant, 10);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->schwarz.overlap, 1);
   hypredrv_InputArgsDestroy(&args);

   args = parse_config("solver: pcg\npreconditioner:\n  schwarz:\n"
                       "    variant: ras-ilut\n    overlap: 2\n"
                       "    local_solver_type: ilut\n    ilut_droptol: 1.0e-3\n");
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->schwarz.variant, 20);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->schwarz.overlap, 2);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->schwarz.local_solver_type, 1);
   hypredrv_InputArgsDestroy(&args);

   args = parse_config("solver: pcg\npreconditioner:\n  schwarz:\n"
                       "    variant: ras-spdirect\n    local_solver_type: spdirect\n");
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->schwarz.variant, 40);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->schwarz.local_solver_type, 3);
   hypredrv_InputArgsDestroy(&args);
#endif

   /* Presets: builtin, scalar body preservation, and rejected user presets */
   args = parse_config("solver: pcg\npreconditioner:\n  preset: elasticity-2D\n");
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->method, PRECON_BOOMERAMG);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.coarsening.num_functions, 2);
   hypredrv_InputArgsDestroy(&args);

   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_PresetRegisterTyped("scalar_ilu_body", "ilu: bj-ilut\n", "unit",
                                          HYPREDRV_PRESET_PRECON),
             0);
   const char *scalar_cfgs[] = {
      "preconditioner:\n  preset: scalar_ilu_body\n",
      "preconditioner:\n  - ilu: bj-ilut\n",
      "preconditioner:\n  ilu: bj-ilut\n",
   };
   for (size_t i = 0; i < 3; i++)
   {
      args = parse_config(scalar_cfgs[i]);
      ASSERT_NOT_NULL(args);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->method, PRECON_ILU);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->ilu.type, 1);
      hypredrv_InputArgsDestroy(&args);
   }
   ASSERT_NULL(parse_config("preconditioner:\n  - ilu: unknown_ilu_type\n"));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_PresetFreeUserPresets();

   const char *bad_presets[] = {
      "amg:\n  print_level: 0\nfsai:\n  print_level: 0\n",
      "not_a_real_precon_keyword:\n  print_level: 0\n",
      "amg:\n  unknown_option: 1\n",
      "ilu: unknown_ilu_type\n",
      "mgr: unexpected_scalar\n",
      "mgr:\n  level:\n    0:\n      f_dofs: [0]\n      f_relaxation:\n"
      "        gmres:\n          max_iter: 2\n  unknown_option: 1\n",
   };
   for (size_t i = 0; i < sizeof(bad_presets) / sizeof(bad_presets[0]); i++)
   {
      hypredrv_ErrorStateReset();
      ASSERT_EQ(hypredrv_PresetRegisterTyped("bad_precon_preset", bad_presets[i], "unit",
                                             HYPREDRV_PRESET_PRECON),
                0);
      ASSERT_NULL(
         parse_config("solver: gmres\npreconditioner:\n  preset: bad_precon_preset\n"));
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(
         parse_config("solver: gmres\npreconditioner:\n  - preset: bad_precon_preset\n"));
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_PresetFreeUserPresets();
   }

   /* Variants: typed sequence under amg, root sequence with mixed types & preset */
   args = parse_config("solver: pcg\npreconditioner:\n  amg:\n"
                       "    - print_level: 1\n      coarsening:\n        type: HMIS\n    "
                       "    strong_th: 0.25\n"
                       "    - print_level: 2\n      coarsening:\n        type: PMIS\n    "
                       "    strong_th: 0.5\n");
   ASSERT_EQ(args->num_precon_variants, 2);
   ASSERT_EQ(args->precon_variants[0].amg.coarsening.type, 10);
   ASSERT_EQ(args->precon_variants[1].amg.coarsening.type, 8);
   hypredrv_InputArgsDestroy(&args);

   args = parse_config("solver: pcg\npreconditioner:\n"
                       "  - preset: elasticity-2D\n"
                       "  - fsai:\n      print_level: 4\n");
   ASSERT_EQ(args->num_precon_variants, 2);
   ASSERT_EQ(args->precon_variants[0].method, PRECON_BOOMERAMG);
   ASSERT_EQ(args->precon_variants[0].amg.coarsening.num_functions, 2);
   ASSERT_EQ(args->precon_variants[1].method, PRECON_FSAI);
   ASSERT_EQ(args->precon_variants[1].fsai.print_level, 4);
   hypredrv_InputArgsDestroy(&args);
   hypredrv_ErrorStateReset();
}

static void
test_InputArgsParse_precon_reuse_and_mgr_options(void)
{
   /* Top-level reuse forms: frequency, linear_system_ids, alias, per_timestep,
    * shorthands, adaptive */
   input_args *args = parse_config("solver: pcg\npreconditioner:\n  amg:\n    "
                                   "print_level: 0\n  reuse:\n    frequency: 2\n");
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_EQ(args->precon_reuse.frequency, 2);
   ASSERT_NULL(args->precon_reuse.linear_system_ids);
   hypredrv_InputArgsDestroy(&args);

   args = parse_config("solver: pcg\npreconditioner:\n  reuse:\n    linear_system_ids: "
                       "[0, 3, 5]\n  amg:\n    print_level: 0\n");
   ASSERT_EQ((int)args->precon_reuse.linear_system_ids->size, 3);
   ASSERT_EQ(args->precon_reuse.linear_system_ids->data[2], 5);
   hypredrv_InputArgsDestroy(&args);

   args = parse_config("solver: pcg\npreconditioner:\n  reuse:\n    linear_solver_ids: "
                       "[1, 2]\n  amg:\n    print_level: 0\n");
   ASSERT_EQ((int)args->precon_reuse.linear_system_ids->size, 2);
   hypredrv_InputArgsDestroy(&args);

   args = parse_config(
      "linear_system:\n  timestep_filename: timesteps.txt\n"
      "solver: pcg\npreconditioner:\n  reuse:\n    per_timestep: on\n    frequency: 2\n"
      "  amg:\n    print_level: 0\n");
   ASSERT_EQ(args->precon_reuse.per_timestep, 1);
   ASSERT_EQ(args->precon_reuse.frequency, 2);
   ASSERT_STREQ(args->ls.timestep_filename, "timesteps.txt");
   hypredrv_InputArgsDestroy(&args);

   args = parse_config(
      "solver: pcg\npreconditioner:\n  reuse: 7\n  amg:\n    print_level: 0\n");
   ASSERT_EQ(args->precon_reuse.frequency, 7);
   ASSERT_EQ((int)args->precon_reuse.policy, (int)PRECON_REUSE_POLICY_STATIC);
   hypredrv_InputArgsDestroy(&args);

   args = parse_config(
      "solver: pcg\npreconditioner:\n  reuse: adaptive\n  amg:\n    print_level: 0\n");
   ASSERT_EQ((int)args->precon_reuse.policy, (int)PRECON_REUSE_POLICY_ADAPTIVE);
   hypredrv_InputArgsDestroy(&args);

   args = parse_config(
      "solver: pcg\npreconditioner:\n  reuse:\n    enabled: yes\n    type: adaptive\n"
      "    guards:\n      min_history_points: 2\n      min_reuse_solves: 1\n"
      "      bad_decisions_to_rebuild: 2\n"
      "    adaptive:\n      rebuild_threshold: 0.5\n      components:\n"
      "        - name: solve-time-floor\n          metric: solve_time\n"
      "          target: 1.0e-12\n          scale: 1.0e-12\n"
      "          mean:\n            kind: arithmetic\n"
      "          transform:\n            kind: raw\n"
      "          history:\n            source: linear_solves\n            max_points: 2\n"
      "  amg:\n    print_level: 0\n");
   ASSERT_EQ(args->precon_reuse.guards.min_history_points, 2);
   ASSERT_EQ(args->precon_reuse.guards.bad_decisions_to_rebuild, 2);
   ASSERT_TRUE(args->precon_reuse.adaptive.num_components >= 1);
   hypredrv_InputArgsDestroy(&args);

   /* MGR flat g_relaxation amg/ilu defaults + component reuse blocks & always alias */
   args = parse_config("solver: gmres\npreconditioner:\n  mgr:\n    level:\n"
                       "      0:\n        f_dofs: [2]\n        g_relaxation: amg\n"
                       "      1:\n        f_dofs: [1]\n        g_relaxation: ilu\n"
                       "    coarsest_level: amg\n");
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->mgr.level[0].g_relaxation.type, 20);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->mgr.level[0].g_relaxation.amg.max_iter,
             1);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->mgr.level[1].g_relaxation.type, 16);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->mgr.level[1].g_relaxation.ilu.max_iter,
             1);
   hypredrv_InputArgsDestroy(&args);

   args = parse_config("solver: gmres\npreconditioner:\n  mgr:\n    level:\n"
                       "      0:\n        f_dofs: [0]\n"
                       "        f_relaxation:\n          amg:\n            max_iter: 1\n "
                       "         reuse:\n            frequency: 2\n"
                       "        g_relaxation:\n          ilu:\n            max_iter: 1\n "
                       "         reuse: adaptive\n"
                       "      1:\n        f_dofs: [1]\n"
                       "        f_relaxation:\n          amg:\n            max_iter: 1\n "
                       "         reuse: always\n"
                       "    coarsest_level:\n      amg:\n        max_iter: 1\n      "
                       "reuse:\n        enabled: off\n");
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)
                ->mgr.level[0]
                .f_relaxation.reuse.args.frequency,
             2);
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(args)
                ->mgr.level[0]
                .g_relaxation.reuse.args.policy,
             (int)PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)
                ->mgr.level[1]
                .f_relaxation.reuse.args.linear_system_ids->data[0],
             0);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->mgr.coarsest_level.reuse.args.enabled,
             0);
   hypredrv_InputArgsDestroy(&args);

   /* MGR cycle valid + rejected values */
   const struct
   {
      const char *cycle;
      int         want_cycle;
      int         want_pos;
   } cycles[] = {
      {"1", 1, 1},      {"2", 2, 1},      {"v", 1, 1},      {"V", 1, 1},
      {"v(1,0)", 1, 1}, {"v(0,1)", 1, 2}, {"v(1,1)", 1, 3}, {"w", 2, 1},
      {"w(1,0)", 2, 1}, {"w(0,1)", 2, 2}, {"w(1,1)", 2, 3},
   };
   for (size_t i = 0; i < sizeof(cycles) / sizeof(cycles[0]); i++)
   {
      char yaml[256];
      snprintf(yaml, sizeof(yaml),
               "solver: gmres\npreconditioner:\n  mgr:\n    cycle: %s\n"
               "    level:\n      0:\n        f_dofs: [2]\n    coarsest_level: amg\n",
               cycles[i].cycle);
      args = parse_config(yaml);
      ASSERT_NOT_NULL(args);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->mgr.cycle, cycles[i].want_cycle);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->mgr.cycle_smooth_pos,
                cycles[i].want_pos);
      hypredrv_InputArgsDestroy(&args);
   }
   const char *bad_cycles[] = {"0", "-1", "3", "x(1,1)", "\" v \""};
   for (size_t i = 0; i < sizeof(bad_cycles) / sizeof(bad_cycles[0]); i++)
   {
      char yaml[256];
      snprintf(yaml, sizeof(yaml),
               "solver: gmres\npreconditioner:\n  mgr:\n    cycle: %s\n"
               "    level:\n      0:\n        f_dofs: [2]\n    coarsest_level: amg\n",
               bad_cycles[i]);
      ASSERT_NULL(parse_config(yaml));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   }
   hypredrv_ErrorStateReset();
}

static void
test_InputArgsParse_validation_errors_table(void)
{
   static const struct
   {
      const char      *yaml;
      hypredrv_error_t expected_err; /* 0 means any active error */
   } cases[] = {
      {"solver: gmres\npreconditioner: poisson\n", ERROR_INVALID_VAL},
      {"solver: gmres\n", ERROR_MISSING_KEY},
      {"solver: pcg\npreconditioner:\n  preset: __no_such__\n", 0},
      {"solver: pcg\npreconditioner:\n  preset:\n", 0},
      {"solver: pcg\npreconditioner: totally_unknown\n", 0},
      {"solver: pcg\npreconditioner:\n  amg:\n    print_level: 0\n  orphan_key: 1\n", 0},
      {"solver: pcg\npreconditioner:\n  reuse: not_valid\n  amg:\n    print_level: 0\n",
       0},
      {"solver: pcg\npreconditioner:\n  reuse:\n    frequency: 1\n    bad_key: 0\n  "
       "amg:\n    print_level: 0\n",
       0},
      {"solver: gmres\npreconditioner:\n  mgr:\n    level:\n      0:\n        f_dofs: "
       "[0]\n"
       "        f_relaxation:\n          amg:\n            max_iter: 1\n"
       "          reuse:\n            not_a_key: 0\n    coarsest_level: amg\n",
       0},
      {"solver: pcg\npreconditioner:\n  variants:\n    - amg:\n        print_level: 0\n  "
       "    fsai:\n        print_level: 1\n",
       0},
      {"solver: pcg\nsolver: gmres\npreconditioner: amg\n", ERROR_EXTRA_KEY},
      {"solver: pcg\npreconditioner: amg\npreconditioner: fsai\n", ERROR_EXTRA_KEY},
      {"general:\n  name: a\ngeneral:\n  name: b\nsolver: pcg\npreconditioner: amg\n",
       ERROR_EXTRA_KEY},
      {"linear_system: bad\n  matrix_filename: m.bin\nsolver: pcg\npreconditioner: amg\n",
       ERROR_UNEXPECTED_VAL},
      {"solver:\npreconditioner: amg\n", ERROR_MISSING_SOLVER},
      {"solver:\n  pcg:\n    max_iter: 10\n  gmres:\n    max_iter: 20\npreconditioner: "
       "amg\n",
       ERROR_EXTRA_KEY},
      {"solver: pcg\npreconditioner:\n  -\n  - amg:\n      print_level: 0\n", 0},
      {"solver: pcg\npreconditioner:\n", ERROR_MISSING_PRECON},
      {"solver: pcg\npreconditioner:\n  amg:\n    print_level: 0\n  fsai:\n    "
       "print_level: 0\n",
       ERROR_EXTRA_KEY},
      {"solver: pcg\npreconditioner:\n  variants: 1\n", 0},
      {"solver: pcg\npreconditioner:\n  - not_a_real_precon_type:\n      print_level: "
       "0\n",
       0},
      {"solver: pcg\npreconditioner:\n  - preset: __no_such__\n", 0},
      {"solver:\n  scaling:\n    enabled: 1\npreconditioner: amg\n",
       ERROR_MISSING_SOLVER},
      {"solver:\n  gmres:\n    max_iter: 2\n  scaling:\n    enabled: 1\n  pcg:\n    "
       "max_iter: 3\npreconditioner: amg\n",
       ERROR_EXTRA_KEY},
      {"solver:\n  unknown_solver:\n    max_iter: 2\n  scaling:\n    enabled: "
       "1\npreconditioner: amg\n",
       ERROR_INVALID_KEY},
      {"solver: gmres\npreconditioner:\n  reuse: 2\n", ERROR_MISSING_PRECON},
      {"solver: gmres\npreconditioner:\n  amg:\n    max_iter: 1\n  reuse: 2\n  ilu: "
       "bj-ilut\n",
       ERROR_EXTRA_KEY},
   };
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      input_args *args = parse_config(cases[i].yaml);
      ASSERT_NULL(args);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      if (cases[i].expected_err)
         ASSERT_TRUE((hypredrv_ErrorCodeGet() & cases[i].expected_err) != 0);
   }

   /* Malformed numeric fields table (valid vs invalid) */
   static const struct
   {
      const char *format;
      const char *invalid;
   } num_cases[] = {
      {"general:\n  host_pool_size: %s\n", "2GB"},
      {"general:\n  dev_pool_size: %s\n", "-1"},
      {"general:\n  uvm_pool_size: %s\n", "1e308"},
      {"general:\n  pinned_pool_size: %s\n", "nan"},
      {"solver:\n  scaling:\n    custom_values: [1, %s]\n  pcg:\n    max_iter: 10\n",
       "nan"},
      {"preconditioner:\n  reuse:\n    frequency: %s\n  amg:\n    max_iter: 1\n", "2x"},
      {"preconditioner:\n  reuse:\n    frequency: %s\n  amg:\n    max_iter: 1\n",
       "2147483648"},
      {"preconditioner:\n  reuse:\n    type: adaptive\n    adaptive:\n      "
       "positive_floor: %s\n  amg:\n    max_iter: 1\n",
       "nan"},
      {"linear_system:\n  print_system:\n    type: iterations_over\n    stage: apply\n   "
       " threshold: %s\n",
       "nan"},
      {"linear_system:\n  dof_labels:\n    p: %s\n", "2x"},
      {"linear_system:\n  dof_labels: {p: %s}\n", "2147483648"},
   };
   for (size_t i = 0; i < sizeof(num_cases) / sizeof(num_cases[0]); i++)
   {
      for (int invalid = 0; invalid <= 1; invalid++)
      {
         char cfg[512];
         snprintf(cfg, sizeof(cfg), num_cases[i].format,
                  invalid ? num_cases[i].invalid : "2");
         if (!strstr(cfg, "preconditioner:")) strcat(cfg, "preconditioner: amg\n");
         input_args *args = parse_config(cfg);
         if (invalid)
         {
            ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
            ASSERT_NULL(args);
         }
         else
         {
            ASSERT_FALSE(hypredrv_ErrorCodeActive());
            ASSERT_NOT_NULL(args);
            hypredrv_InputArgsDestroy(&args);
         }
      }
   }
   hypredrv_ErrorStateReset();
}

static void
test_InputArgsParse_preserves_reserved_node_order(void)
{
   const char *scaling   = "  scaling:\n    enabled: 1\n    type: rhs_l2\n";
   const char *solver    = "  gmres:\n    max_iter: 17\n";
   const char *reuse     = "  reuse:\n    frequency: 3\n";
   const char *methods[] = {
      "  amg:\n    print_level: 0\n",
      "  preset: poisson\n",
      "  variants:\n    - amg:\n        print_level: 0\n    - ilu: bj-ilut\n",
   };
   const char *keys[] = {"amg", "preset", "variants"};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      for (int reserved_first = 0; reserved_first <= 1; reserved_first++)
      {
         char config[1024], output[8192];
         snprintf(
            config, sizeof(config),
            "general:\n  print_config_params: yes\nsolver:\n%s%spreconditioner:\n%s%s",
            reserved_first ? scaling : solver, reserved_first ? solver : scaling,
            reserved_first ? reuse : methods[i], reserved_first ? methods[i] : reuse);

         FILE *capture = tmpfile();
         ASSERT_NOT_NULL(capture);
         fflush(stdout);
         int saved_stdout = dup(STDOUT_FILENO);
         ASSERT_TRUE(saved_stdout >= 0);
         ASSERT_TRUE(dup2(fileno(capture), STDOUT_FILENO) >= 0);
         input_args *args = parse_config(config);
         fflush(stdout);
         ASSERT_TRUE(dup2(saved_stdout, STDOUT_FILENO) >= 0);
         close(saved_stdout);
         rewind(capture);
         size_t size  = fread(output, 1, sizeof(output) - 1, capture);
         output[size] = '\0';
         fclose(capture);

         ASSERT_NOT_NULL(args);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_EQ(args->solver.max_iter, 17);
         ASSERT_EQ(args->scaling.type, SCALING_RHS_L2);
         ASSERT_EQ(args->precon_reuse.frequency, 3);
         ASSERT_EQ(args->num_precon_variants, i == 2 ? 2 : 1);
         ASSERT_EQ(strstr(output, "scaling") < strstr(output, "gmres"), reserved_first);
         ASSERT_EQ(strstr(output, "reuse") < strstr(output, keys[i]), reserved_first);
         hypredrv_InputArgsDestroy(&args);
      }
   }
}

static void
test_InputArgsParsePrecon_partial_variants_cleanup_and_retry(void)
{
   const char *mgr_preset =
      "mgr:\n  level:\n    0:\n      f_dofs: [0]\n      f_relaxation:\n"
      "        gmres:\n          max_iter: 2\n";
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_PresetRegisterTyped("cleanup_mgr", mgr_preset, "unit",
                                          HYPREDRV_PRESET_PRECON),
             0);
   const char *formats[] = {
      "preconditioner:\n  - preset: cleanup_mgr\n  - mgr:\n      level:\n        0:\n"
      "          f_dofs: [0]\n          f_relaxation:\n            gmres:\n              "
      "max_iter: %s\n",
      "preconditioner:\n  variants:\n    - preset: cleanup_mgr\n    - mgr:\n        "
      "level:\n          0:\n"
      "            f_dofs: [0]\n            f_relaxation:\n              gmres:\n        "
      "        max_iter: %s\n",
      "preconditioner:\n  mgr:\n    - level:\n        0:\n          f_dofs: [0]\n"
      "          f_relaxation:\n            gmres:\n              max_iter: 2\n"
      "    - level:\n        0:\n          f_dofs: [0]\n"
      "          f_relaxation:\n            gmres:\n              max_iter: %s\n",
   };
   for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
   {
      for (int invalid = 1; invalid >= 0; invalid--)
      {
         char text[1024];
         snprintf(text, sizeof(text), formats[i], invalid ? "invalid" : "3");
         input_args *args = parse_config(text);
         if (invalid)
         {
            ASSERT_NULL(args);
            ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
         }
         else
         {
            ASSERT_NOT_NULL(args);
            ASSERT_EQ(args->num_precon_variants, 2);
            NestedKrylov_args *first =
               args->precon_variants[0].mgr.level[0].f_relaxation.krylov;
            NestedKrylov_args *second =
               args->precon_variants[1].mgr.level[0].f_relaxation.krylov;
            ASSERT_TRUE(first && second && first != second);
            ASSERT_EQ(first->solver.max_iter, 2);
            ASSERT_EQ(second->solver.max_iter, 3);
            hypredrv_InputArgsDestroy(&args);
         }
      }
   }
   hypredrv_PresetFreeUserPresets();
   hypredrv_ErrorStateReset();
}

static void
test_InputArgsParse_cli_files_overrides_and_scaling_guards(void)
{
   /* CLI overrides on inline YAML, yaml-suffix override value, and inline yaml with .yaml
    * suffix */
   char *overrides[] = {
      "--solver:pcg:max_iter",
      "50",
      "--preconditioner:amg:print_level",
      "2",
      "--general:statistics",
      "off",
      "--general:use_vendor_spgemm",
      "on",
      "--general:use_vendor_spmv",
      "on",
      "--general:use_vendor_sptrans",
      "on",
      "--general:statistics_filename",
      "stats_cli.out",
      "--general:device_lazy_init",
      "off",
      "--general:name",
      "run.yml",
   };
   input_args *args = parse_config_with_overrides(
      "solver: gmres\npreconditioner:\n  amg:\n    print_level: 0\n", 18, overrides);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver.method, SOLVER_PCG);
   ASSERT_EQ(args->solver.max_iter, 50);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.print_level, 2);
   ASSERT_STREQ(args->general.statistics_filename, "stats_cli.out");
   ASSERT_STREQ(args->general.name, "run.yml");
   hypredrv_InputArgsDestroy(&args);

   args = parse_config("solver: pcg\npreconditioner: amg\n"
                       "general:\n  statistics_filename: report.yaml");
   ASSERT_NOT_NULL(args);
   ASSERT_STREQ(args->general.statistics_filename, "report.yaml");
   hypredrv_InputArgsDestroy(&args);

   /* File-based driver mode, legacy mode, nodash overrides, stop at -i, subdir include,
    * parent-relative */
   char dir[256], subdir[288], outer[288], inner[288], mgr_file[288], bad_file[288],
      miss_inc[288], unsafe[PATH_MAX], missing[PATH_MAX];
   test_scratch_path(dir, sizeof(dir), "hypred_args_files");
   snprintf(subdir, sizeof(subdir), "%s/run", dir);
   snprintf(outer, sizeof(outer), "%s/outer.yml", dir);
   snprintf(inner, sizeof(inner), "%s/inner.yml", dir);
   snprintf(mgr_file, sizeof(mgr_file), "%s/mgr.yml", dir);
   snprintf(bad_file, sizeof(bad_file), "%s/bad.yml", dir);
   snprintf(miss_inc, sizeof(miss_inc), "%s/miss_inc.yml", dir);
   test_scratch_path(unsafe, sizeof(unsafe), "unsafe..yml");
   test_scratch_path(missing, sizeof(missing), "hypredrive_no_such_config.yml");
   ASSERT_EQ(mkdir(dir, 0700), 0);
   ASSERT_EQ(mkdir(subdir, 0700), 0);

   FILE *fp = fopen(outer, "w");
   fprintf(fp, "include: inner.yml\n");
   fclose(fp);
   fp = fopen(inner, "w");
   fprintf(fp, "solver: pcg\npreconditioner:\n  amg:\n    print_level: 0\n");
   fclose(fp);
   fp = fopen(mgr_file, "w");
   fprintf(fp, "solver: gmres\npreconditioner:\n  mgr:\n    print_level: 0\n"
               "    level:\n      0:\n        f_dofs: [2]\n        f_relaxation: single\n"
               "    coarsest_level: amg\n");
   fclose(fp);
   fp = fopen(bad_file, "w");
   fprintf(fp, "linear_system: x\n  matrix_filename: m.bin\n");
   fclose(fp);
   fp = fopen(miss_inc, "w");
   fprintf(fp, "include: this_include_file_does_not_exist.yml\n");
   fclose(fp);
   fp = fopen(unsafe, "w");
   fprintf(fp, "solver: pcg\n");
   fclose(fp);

   /* Include from subdir, legacy overrides, driver -i + --args nodash, driver -a before
    * -i */
   char *a_inc[]  = {outer};
   char *a_leg[]  = {inner, "--solver:pcg:max_iter", "100"};
   char *a_drv1[] = {
      "hypredrive-cli", "-i", mgr_file, "--args", "preconditioner:mgr:print_level", "1"};
   char *a_drv2[] = {"hypredrive", "-a", "--general:device_lazy_init", "on", "-i", inner};
   char *a_drv3[] = {
      "hypredrive", "-i", inner, "--args", "--preconditioner:amg:print_level", "2"};

   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, a_inc, &args, NULL);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver.method, SOLVER_PCG);
   hypredrv_InputArgsDestroy(&args);

   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 3, a_leg, &args, NULL);
   ASSERT_EQ(args->solver.max_iter, 100);
   hypredrv_InputArgsDestroy(&args);

   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 6, a_drv1, &args, NULL);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->mgr.print_level, 1);
   hypredrv_InputArgsDestroy(&args);

   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 6, a_drv2, &args, NULL);
   ASSERT_EQ(args->general.device_lazy_init, 1);
   hypredrv_InputArgsDestroy(&args);

   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 6, a_drv3, &args, NULL);
   ASSERT_EQ(hypredrv_InputArgsActivePrecon(args)->amg.print_level, 2);
   hypredrv_InputArgsDestroy(&args);

   /* Parent-relative config path */
   char cwd[512];
   ASSERT_NOT_NULL(getcwd(cwd, sizeof(cwd)));
   ASSERT_EQ(chdir(subdir), 0);
   char *a_rel[] = {"../inner.yml"};
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, a_rel, &args, NULL);
   ASSERT_EQ(chdir(cwd), 0);
   ASSERT_NOT_NULL(args);
   hypredrv_InputArgsDestroy(&args);

   /* File & source errors + ParseWithObjectName logging paths */
   char *null_src[] = {NULL};
   char *null_ovr[] = {"solver: pcg\npreconditioner: amg\n", "--general:name", NULL};
   const struct
   {
      int    argc;
      char **argv;
   } bad_srcs[] = {{0, NULL}, {-1, NULL}, {1, NULL}, {1, null_src}, {3, null_ovr}};
   for (size_t i = 0; i < sizeof(bad_srcs) / sizeof(bad_srcs[0]); i++)
   {
      hypredrv_ErrorStateReset();
      hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, bad_srcs[i].argc,
                                            bad_srcs[i].argv, &args, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      ASSERT_NULL(args);
   }

   char *a_miss[]    = {missing};
   char *a_drvmiss[] = {"hypredrive", "-i", missing};
   char *a_unsafe[]  = {unsafe};
   char *a_badf[]    = {bad_file};
   char *a_minc[]    = {miss_inc};
   char *a_obj_ok[]  = {"solver: pcg\npreconditioner: amg\n"};
   char *a_obj_bad[] = {"solver: [\n"};
   char *a_obj_dup[] = {"solver: pcg\nsolver: gmres\npreconditioner: amg\n"};

   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, a_miss, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 3, a_drvmiss, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, a_unsafe, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, a_badf, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, a_minc, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, true, 1, a_obj_ok, &args, "obj");
   ASSERT_NOT_NULL(args);
   hypredrv_InputArgsDestroy(&args);
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, true, 1, a_obj_bad, &args, "obj");
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, a_obj_dup, &args,
                                         "obj");
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_EXTRA_KEY) != 0);

   unlink(outer);
   unlink(inner);
   unlink(mgr_file);
   unlink(bad_file);
   unlink(miss_inc);
   unlink(unsafe);
   rmdir(subdir);
   rmdir(dir);

   /* Scaling error paths without system objects */
   Scaling_args     sargs;
   Scaling_context *sctx = NULL;
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_ScalingPrepare(MPI_COMM_SELF, NULL, NULL, NULL, NULL, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_UNKNOWN);
   hypredrv_ErrorStateReset();
   hypredrv_FieldDefaults(&hypredrv_ScalingSchema, &sargs);
   ASSERT_TRUE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &sctx, NULL, NULL, NULL));
   ASSERT_FALSE(hypredrv_ScalingIsApplied(sctx));
   sargs.enabled = 1;
   sargs.type    = (scaling_type_t)999;
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   ASSERT_FALSE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &sctx, NULL, NULL, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_UNKNOWN);
#else
   ASSERT_TRUE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &sargs, &sctx, NULL, NULL, NULL));
#endif
   hypredrv_ErrorStateReset();
   hypredrv_ScalingApplyToSystem(sctx, NULL, NULL, NULL, NULL);
   hypredrv_ScalingUndoOnSystem(sctx);
   hypredrv_ScalingContextDestroy(&sctx);
}

static void
test_mpi_public_config_replacement_preserves_live_state(void)
{
   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   char schedule[PATH_MAX] = {0}, missing[PATH_MAX] = {0};
   if (!rank)
   {
      test_scratch_path(schedule, sizeof(schedule), "mpi-live-schedule.txt");
      test_scratch_path(missing, sizeof(missing), "mpi-missing-schedule.txt");
      FILE *fp = fopen(schedule, "w");
      ASSERT_NOT_NULL(fp);
      ASSERT_TRUE(fputs("1\n31 0\n", fp) >= 0);
      ASSERT_EQ(fclose(fp), 0);
   }
   MPI_Bcast(schedule, sizeof(schedule), MPI_CHAR, 0, MPI_COMM_WORLD);
   MPI_Bcast(missing, sizeof(missing), MPI_CHAR, 0, MPI_COMM_WORLD);
   char yaml[PATH_MAX + 512];
   snprintf(
      yaml, sizeof(yaml),
      "general:\n  name: mpi-live\n  exec_policy: host\n  statistics: on\n"
      "  use_millisec: on\n  num_repetitions: 2\n"
      "linear_system:\n  timestep_filename: %s\n  init_guess_mode: zeros\n"
      "solver: gmres\npreconditioner:\n  reuse: adaptive\n  amg:\n    print_level: 0\n",
      schedule);
   char      *argv[] = {yaml};
   HYPREDRV_t obj    = NULL;
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   HYPRE_BigInt rows[] = {0, 1}, columns[] = {rank};
   HYPRE_Real   values[] = {5.0}, rhs[] = {10.0};
   ASSERT_EQ(
      HYPREDRV_LinearSystemSetMatrixFromCSR(obj, rank, rank, rows, columns, values),
      ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, rank, rank, rhs), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   ASSERT_TRUE(test_reuse_decision(obj->precon_reuse_state, 0).age > 0);
   input_args      *original_args   = obj->iargs;
   hypredrv_Solver *original_solver = obj->solver;
   HYPRE_Precon     original_precon = obj->precon;
   IntArray        *original_ids    = obj->precon_reuse_timesteps.ids;
   IntArray        *original_starts = obj->precon_reuse_timesteps.starts;
   const int        num_cases =
#ifdef HYPRE_USING_GPU
      4;
#else
      3;
#endif
   for (int failure = 0; failure < num_cases; failure++)
   {
      snprintf(yaml, sizeof(yaml),
               "general:\n  name: candidate\n  statistics: on\n  exec_policy: host\n"
               "  num_repetitions: 9\nlinear_system:\n  timestep_filename: %s\n"
               "solver: pcg\npreconditioner: amg\n",
               failure == 1 && rank == 1 ? missing : schedule);
      if (failure == 0 && rank == 1)
         snprintf(yaml, sizeof(yaml),
                  "solver:\n  pcg:\n    max_iter: invalid\npreconditioner: amg\n");
#ifdef HYPRE_USING_GPU
      if (failure == 3 && rank == 1)
         snprintf(yaml, sizeof(yaml),
                  "general:\n  exec_policy: device\nsolver: pcg\npreconditioner:\n"
                  "  amg:\n    interpolation:\n      prolongation_type: standard\n");
#endif
      PreconReuseState *history = obj->precon_reuse_state;
      size_t history_count      = test_reuse_decision(obj->precon_reuse_state, 0).age;
      bool   invalid_vec        = failure == 2 && rank == 1;
      ASSERT_NE(
         HYPREDRV_InputArgsParse(invalid_vec ? 0 : 1, invalid_vec ? NULL : argv, obj),
         ERROR_NONE);
      ASSERT_PTR_EQ(obj->iargs, original_args);
      ASSERT_PTR_EQ(obj->solver, original_solver);
      ASSERT_PTR_EQ(obj->precon, original_precon);
      ASSERT_TRUE(obj->precon_is_setup);
      ASSERT_PTR_EQ(obj->precon_reuse_timesteps.ids, original_ids);
      ASSERT_PTR_EQ(obj->precon_reuse_timesteps.starts, original_starts);
      ASSERT_EQ(original_ids->data[0], 31);
      ASSERT_PTR_EQ(obj->precon_reuse_state, history);
      ASSERT_EQ_SIZE(test_reuse_decision(obj->precon_reuse_state, 0).age, history_count);
      ASSERT_STREQ(obj->stats->object_name, "mpi-live");
      ASSERT_EQ(obj->stats->num_reps, 2);
      ASSERT_TRUE(obj->stats->use_millisec);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      HYPRE_Complex *solution = NULL;
      ASSERT_EQ(test_copy_solution_values(obj, &solution), ERROR_NONE);
      ASSERT_EQ_DOUBLE((double)solution[0], 2.0, TEST_REAL_TOL);
   }
   snprintf(yaml, sizeof(yaml),
            "general:\n  name: mpi-replacement\n  exec_policy: host\n  statistics: off\n"
            "solver: pcg\npreconditioner: amg\n");
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   ASSERT_TRUE(obj->iargs != original_args);
   ASSERT_NULL(obj->solver);
   ASSERT_NULL(obj->precon);
   ASSERT_NULL(obj->precon_reuse_timesteps.ids);
   ASSERT_EQ_SIZE(test_reuse_decision(obj->precon_reuse_state, 0).age, 0);
   ASSERT_STREQ(obj->stats->object_name, "mpi-replacement");
   ASSERT_FALSE(obj->stats->use_millisec);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   HYPRE_Complex *solution = NULL;
   ASSERT_EQ(test_copy_solution_values(obj, &solution), ERROR_NONE);
   ASSERT_EQ_DOUBLE((double)solution[0], 2.0, TEST_REAL_TOL);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
}

static void
test_mpi_preset_and_variant_changes_are_collective(void)
{
   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   HYPREDRV_t fresh = NULL;
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &fresh), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(fresh), ERROR_NONE);
   ASSERT_NE(HYPREDRV_InputArgsSetPreconVariant(fresh, 0), ERROR_NONE);
   ASSERT_EQ(
      HYPREDRV_SolverPresetRegister(
         "mpi-rejected-initial", rank == 1 ? "pcg:\n  max_iter: invalid\n" : "pcg", NULL),
      ERROR_NONE);
   ASSERT_NE(HYPREDRV_InputArgsSetSolverPreset(fresh, "mpi-rejected-initial"),
             ERROR_NONE);
   ASSERT_NULL(fresh->iargs);
   for (int kind = 0; kind < 2; kind++)
      for (int failure = 0; failure < 2; failure++)
      {
         const char *name = kind ? "gmres" : "poisson";
         if (rank == 1) name = failure ? "missing-mpi-preset" : NULL;
         uint32_t code = kind ? HYPREDRV_InputArgsSetSolverPreset(fresh, name)
                              : HYPREDRV_InputArgsSetPreconPreset(fresh, name);
         ASSERT_NE(code, ERROR_NONE);
         ASSERT_NULL(fresh->iargs);
      }
   ASSERT_EQ(HYPREDRV_InputArgsSetSolverPreset(fresh, "gmres"), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(fresh, 0), ERROR_NONE);
   HYPRE_BigInt rows[] = {0, 1}, columns[] = {rank};
   HYPRE_Real   values[] = {4.0}, rhs[] = {2.0};
   ASSERT_EQ(
      HYPREDRV_LinearSystemSetMatrixFromCSR(fresh, rank, rank, rows, columns, values),
      ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(fresh, rank, rank, rhs), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(fresh), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(fresh), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(fresh), ERROR_NONE);
   HYPRE_Complex *solution = NULL;
   ASSERT_EQ(test_copy_solution_values(fresh, &solution), ERROR_NONE);
   ASSERT_EQ_DOUBLE(solution[0], 0.5, 1e-12);
   ASSERT_EQ(HYPREDRV_Destroy(&fresh), ERROR_NONE);

   ASSERT_EQ(HYPREDRV_SolverPresetRegister("mpi-bad-solver",
                                           "pcg:\n  max_iter: invalid\n", NULL),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_SolverPresetRegister("mpi-mixed-solver",
                                           rank == 1 ? "pcg" : "gmres", NULL),
             ERROR_NONE);
   ASSERT_EQ(
      HYPREDRV_PreconPresetRegister("mpi-mixed-precon", rank == 1 ? "ilu" : "amg", NULL),
      ERROR_NONE);
   ASSERT_EQ(HYPREDRV_PreconPresetRegister(
                "mpi-owned-precon",
                "mgr:\n  level:\n    0:\n      f_dofs: [0]\n      f_relaxation:\n"
                "        gmres:\n          max_iter: 2\n  coarsest_level: amg\n",
                NULL),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_PreconPresetRegister(
                "mpi-bad-precon",
                "mgr:\n  level:\n    0:\n      f_dofs: [0]\n      f_relaxation:\n"
                "        gmres:\n          max_iter: invalid\n  coarsest_level: amg\n",
                NULL),
             ERROR_NONE);
#ifdef HYPRE_USING_GPU
   ASSERT_EQ(HYPREDRV_PreconPresetRegister(
                "mpi-host-only-precon",
                "amg:\n  interpolation:\n    prolongation_type: standard\n", NULL),
             ERROR_NONE);
#endif
   const int locations[] = {
      0,
#ifdef HYPRE_USING_GPU
      1,
#endif
   };
   for (size_t p = 0; p < sizeof(locations) / sizeof(locations[0]); p++)
   {
      char yaml[512];
      snprintf(yaml, sizeof(yaml),
               "general:\n  exec_policy: %s\n  statistics: off\n"
               "linear_system:\n  init_guess_mode: zeros\n"
               "solver:\n  gmres:\n    print_level: 3\n"
               "preconditioner:\n  reuse: adaptive\n  amg:\n"
               "    - max_iter: 1\n    - max_iter: 2\n",
               locations[p] ? "device" : "host");
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
      char *argv[] = {yaml};
      ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
      HYPRE_BigInt rrows[] = {0, 1}, rcols[] = {rank};
      HYPRE_Real   rvals[] = {5.0}, rrhs[] = {10.0};
      ASSERT_EQ(
         HYPREDRV_LinearSystemSetMatrixFromCSR(obj, rank, rank, rrows, rcols, rvals),
         ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, rank, rank, rrhs), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      int label = 0;
      ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 1, &label), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      input_args          *original_args     = obj->iargs;
      precon_args         *original_variants = obj->iargs->precon_variants;
      hypredrv_Solver     *original_solver   = obj->solver;
      HYPRE_Precon         original_precon   = obj->precon;
      hypredrv_VectorTags *original_tags     = obj->vector_tags;
      ASSERT_PTR_EQ(original_precon->args, &original_variants[0]);

      const int num_cases = locations[p] ? 13 : 12;
      for (int failure = 0; failure < num_cases; failure++)
      {
         PreconReuseState *history = obj->precon_reuse_state;
         size_t   history_count    = test_reuse_decision(obj->precon_reuse_state, 0).age;
         uint32_t code;
         if (failure < 3)
         {
            int index = 1;
            if (rank == 1) index = failure == 0 ? -1 : failure == 1 ? 2 : 0;
            code = HYPREDRV_InputArgsSetPreconVariant(obj, index);
         }
         else if (failure < 7)
         {
            const char *name = "pcg";
            if (failure == 6) name = "mpi-mixed-solver";
            else if (rank == 1)
               name = failure == 3   ? NULL
                      : failure == 4 ? "missing-mpi-solver"
                                     : "mpi-bad-solver";
            code = HYPREDRV_InputArgsSetSolverPreset(obj, name);
         }
         else if (failure < 11)
         {
            const char *name =
               failure == 8 && !locations[p] ? "mpi-owned-precon" : "poisson";
            if (failure == 10) name = "mpi-mixed-precon";
            else if (rank == 1)
               name = failure == 7   ? NULL
                      : failure == 8 ? "missing-mpi-precon"
                                     : "mpi-bad-precon";
            code = HYPREDRV_InputArgsSetPreconPreset(obj, name);
         }
         else if (failure == 11)
            code = rank == 1 ? HYPREDRV_InputArgsSetSolverPreset(obj, "pcg")
                             : HYPREDRV_InputArgsSetPreconPreset(obj, "poisson");
         else
            code = HYPREDRV_InputArgsSetPreconPreset(
               obj, rank == 1 ? "mpi-host-only-precon" : "poisson");
         ASSERT_NE(code, ERROR_NONE);
         ASSERT_PTR_EQ(obj->iargs, original_args);
         ASSERT_PTR_EQ(obj->iargs->precon_variants, original_variants);
         ASSERT_PTR_EQ(obj->solver, original_solver);
         ASSERT_PTR_EQ(obj->precon, original_precon);
         ASSERT_PTR_EQ(obj->vector_tags, original_tags);
         ASSERT_PTR_EQ(obj->precon_reuse_state, history);
         ASSERT_EQ_SIZE(test_reuse_decision(obj->precon_reuse_state, 0).age,
                        history_count);
         ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
         HYPRE_Complex *sol = NULL;
         ASSERT_EQ(test_copy_solution_values(obj, &sol), ERROR_NONE);
         ASSERT_EQ_DOUBLE((double)sol[0], 2.0, TEST_REAL_TOL);
      }
      ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(obj, 0), ERROR_NONE);
      ASSERT_PTR_EQ(obj->solver, original_solver);
      for (int change = 0; change < 3; change++)
      {
         if (change == 0)
            ASSERT_EQ(HYPREDRV_InputArgsSetSolverPreset(obj, "pcg"), ERROR_NONE);
         else if (change == 1)
            ASSERT_EQ(HYPREDRV_InputArgsSetPreconPreset(obj, "poisson"), ERROR_NONE);
         else ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(obj, 1), ERROR_NONE);
         ASSERT_NULL(obj->solver);
         ASSERT_NULL(obj->vector_tags);
         if (change == 0) ASSERT_PTR_EQ(obj->precon, original_precon);
         else ASSERT_NULL(obj->precon);
         ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
         HYPRE_Complex *sol = NULL;
         ASSERT_EQ(test_copy_solution_values(obj, &sol), ERROR_NONE);
         ASSERT_EQ_DOUBLE((double)sol[0], 2.0, TEST_REAL_TOL);
         ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_PreconApply(obj, (HYPRE_Vector)obj->vec_b.handle,
                                        (HYPRE_Vector)obj->vec_x.handle),
                   ERROR_NONE);
         ASSERT_EQ(test_copy_solution_values(obj, &sol), ERROR_NONE);
         ASSERT_EQ_DOUBLE((double)sol[0], 2.0, TEST_REAL_TOL);
      }
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
}

static void
test_mpi_config_file_root_only(void)
{
   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   char original_dir[PATH_MAX], local_dir[PATH_MAX];
   ASSERT_NOT_NULL(getcwd(original_dir, sizeof(original_dir)));
   test_scratch_path(local_dir, sizeof(local_dir), "config-cwd");
   ASSERT_EQ(mkdir(local_dir, 0700), 0);
   ASSERT_EQ(chdir(local_dir), 0);
   if (!rank)
   {
      const char *names[]    = {"config.yml", "solver.yml"};
      const char *contents[] = {"include: solver.yml\npreconditioner: amg\n",
                                "solver:\n  pcg:\n    max_iter: 17\n"};
      for (size_t i = 0; i < 2; i++)
      {
         FILE *fp = fopen(names[i], "w");
         ASSERT_NOT_NULL(fp);
         fputs(contents[i], fp);
         fclose(fp);
      }
   }
   MPI_Barrier(MPI_COMM_WORLD);
   char       *argv[] = {"config.yml"};
   input_args *args   = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_WORLD, true, 1, argv, &args, NULL);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver.max_iter, 17);
   hypredrv_InputArgsDestroy(&args);
   char *driver_argv[] = {"hypredrive", "-i", "config.yml", "-a", "--solver:pcg:max_iter",
                          "23"};
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_WORLD, true, 6, driver_argv, &args,
                                         NULL);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver.max_iter, 23);
   hypredrv_InputArgsDestroy(&args);
   if (!rank)
   {
      FILE *fp = fopen("empty.yml", "w");
      ASSERT_NOT_NULL(fp);
      fclose(fp);
   }
   MPI_Barrier(MPI_COMM_WORLD);
   argv[0] = "empty.yml";
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_WORLD, true, 1, argv, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_KEY);
   ASSERT_NULL(args);
   ASSERT_EQ(chdir(original_dir), 0);
}

static void
test_mpi_config_source_validation_and_recovery(void)
{
   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   char       *inline_argv[]     = {"solver: pcg\npreconditioner: amg\n"};
   char       *null_argv[]       = {NULL};
   char       *override_argv[]   = {inline_argv[0], "--general:statistics", "off"};
   char       *null_value_argv[] = {inline_argv[0], "--general:statistics", NULL};
   char       *null_key_argv[]   = {inline_argv[0], NULL, "off"};
   input_args *args              = NULL;
   for (int failure = 0; failure < 7; failure++)
   {
      int          argc   = failure < 5 ? 1 : 3;
      char       **argv   = failure < 5 ? inline_argv : override_argv;
      input_args **output = &args;
      if (rank == 1)
      {
         if (failure == 0) argc = 0;
         if (failure == 1) argc = -1;
         if (failure == 2) argv = NULL;
         if (failure == 3) argv = null_argv;
         if (failure == 4) output = NULL;
         if (failure == 5) argv = null_value_argv;
         if (failure == 6) argv = null_key_argv;
      }
      hypredrv_ErrorStateReset();
      hypredrv_InputArgsParseWithObjectName(MPI_COMM_WORLD, true, argc, argv, output,
                                            NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      ASSERT_NULL(args);
      ASSERT_TRUE(hypredrv_ErrorReportIsCollective());
   }
   char missing[PATH_MAX] = {0};
   if (!rank) test_scratch_path(missing, sizeof(missing), "missing.yml");
   MPI_Bcast(missing, sizeof(missing), MPI_CHAR, 0, MPI_COMM_WORLD);
   char *file_argv[] = {missing};
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(
      MPI_COMM_WORLD, true, 1, rank == 1 ? file_argv : inline_argv, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_NULL(args);
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_WORLD, true, 1, file_argv, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
   ASSERT_NULL(args);
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_WORLD, true, 1, inline_argv, &args,
                                         NULL);
   ASSERT_NOT_NULL(args);
   hypredrv_InputArgsDestroy(&args);
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

   int rank = 0, nprocs = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   if (rank == 0)
   {
      RUN_TEST(test_InputArgsParse_general_ls_and_solver_options);
      RUN_TEST(test_InputArgsParse_precon_methods_variants_and_presets);
      RUN_TEST(test_InputArgsParse_precon_reuse_and_mgr_options);
      RUN_TEST(test_InputArgsParse_validation_errors_table);
      RUN_TEST(test_InputArgsParse_preserves_reserved_node_order);
      RUN_TEST(test_InputArgsParsePrecon_partial_variants_cleanup_and_retry);
      RUN_TEST(test_InputArgsParse_cli_files_overrides_and_scaling_guards);
   }
   MPI_Barrier(MPI_COMM_WORLD);

   if (nprocs >= 2)
   {
      ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
      RUN_TEST(test_mpi_config_file_root_only);
      RUN_TEST(test_mpi_config_source_validation_and_recovery);
      RUN_TEST(test_mpi_public_config_replacement_preserves_live_state);
      RUN_TEST(test_mpi_preset_and_variant_changes_are_collective);
      ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
   }

   MPI_Finalize();
   return 0;
}
