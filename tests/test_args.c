#include "HYPREDRV.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif

#include "internal/args.h"
#include "internal/presets.h"
#include "internal/precon_reuse.h"
#include "internal/scaling.h"
#include "internal/error.h"
#include "internal/stats.h"
#include "object.h"
#include "test_helpers.h"
#include "test_solution_helpers.h"
#include "internal/utils.h"
#include "internal/yaml.h"

static YAMLtree *
build_tree(const char *text)
{
   char     *buffer = strdup(text);
   YAMLtree *tree   = NULL;
   hypredrv_YAMLtreeBuild(2, buffer, &tree);
   free(buffer);
   return tree;
}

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

   char **argv = (char **)calloc((size_t)override_argc + 1, sizeof(char *));
   argv[0]     = argv0;
   for (int i = 0; i < override_argc; i++)
   {
      argv[i + 1] = override_argv[i];
   }

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, override_argc + 1, argv,
                                         &args, NULL);

   free(argv);
   free(argv0);
   return args;
}

static void
test_InputArgsParse_general_vendor_defaults(void)
{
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

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParseGeneral_flags(void)
{
   const char yaml_text[] = "general:\n"
                            "  name: flow-solver\n"
                            "  statistics_filename: stats.out\n"
                            "  warmup: yes\n"
                            "  statistics: off\n"
                            "  use_millisec: yes\n"
                            "  device_lazy_init: no\n"
                            "  print_config_params: no\n"
                            "  use_vendor_spgemm: yes\n"
                            "  use_vendor_spmv: yes\n"
                            "  use_vendor_sptrans: yes\n"
                            "  num_repetitions: 3\n"
                            "  dev_pool_size: 2\n"
                            "  uvm_pool_size: 3\n"
                            "  host_pool_size: 4\n"
                            "  pinned_pool_size: 0.25\n"
                            "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 50\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_STREQ(args->general.name, "flow-solver");
   ASSERT_STREQ(args->general.statistics_filename, "stats.out");
   ASSERT_EQ(args->general.warmup, 1);
   ASSERT_EQ(args->general.statistics, 0);
   ASSERT_EQ(args->general.print_config_params, 0);
   ASSERT_EQ(args->general.device_lazy_init, 0);
   ASSERT_EQ(args->general.use_vendor_spgemm, 1);
   ASSERT_EQ(args->general.use_vendor_spmv, 1);
   ASSERT_EQ(args->general.use_vendor_sptrans, 1);
   ASSERT_EQ(args->general.num_repetitions, 3);
   ASSERT_EQ((int)(args->general.dev_pool_size / (double)GB_TO_BYTES), 2);
   ASSERT_EQ((int)(args->general.uvm_pool_size / (double)GB_TO_BYTES), 3);
   ASSERT_EQ((int)(args->general.host_pool_size / (double)GB_TO_BYTES), 4);
   ASSERT_TRUE(args->general.pinned_pool_size > 0);
   ASSERT_EQ(args->solver_method, SOLVER_PCG);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParseGeneral_use_millisec_sets_timer(void)
{
   const char yaml_text[] = "general:\n"
                            "  use_millisec: yes\n"
                            "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   /* Verify parsed value; stats initialization happens inside HYPREDRV_InputArgsParse */
   ASSERT_TRUE(args->general.use_millisec);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParseSolver_value_only(void)
{
   const char yaml_text[] = "solver: bicgstab\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver_method, SOLVER_BICGSTAB);
   ASSERT_EQ(args->solver.bicgstab.print_level, 0);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_value_only(void)
{
   const char yaml_text[] = "solver:\n"
                            "  gmres:\n"
                            "    max_iter: 30\n"
                            "preconditioner: fsai\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_FSAI);
   ASSERT_EQ(args->precon.fsai.print_level, 0);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_stationary_value_only(void)
{
   struct
   {
      const char *name;
      HYPRE_Int   relax_type;
   } cases[] = {{"jacobi", 0}, {"gauss-seidel", 3}};

   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      char yaml_text[128];
      snprintf(yaml_text, sizeof(yaml_text), "solver: gmres\npreconditioner: %s\n",
               cases[i].name);

      input_args *args = parse_config(yaml_text);
      ASSERT_NOT_NULL(args);
      ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);
      ASSERT_EQ(args->precon.amg.coarsening.max_levels, 1);
      ASSERT_EQ(args->precon.amg.relaxation.type, cases[i].relax_type);
      ASSERT_EQ(args->precon.amg.relaxation.down_type, cases[i].relax_type);
      ASSERT_EQ(args->precon.amg.relaxation.coarse_type, cases[i].relax_type);
      ASSERT_EQ(args->precon.amg.relaxation.down_sweeps, 1);
      ASSERT_EQ(args->precon.amg.relaxation.up_sweeps, 0);
      ASSERT_EQ(args->precon.amg.relaxation.coarse_sweeps, 1);

      hypredrv_InputArgsDestroy(&args);
   }
}

static void
test_InputArgsParsePrecon_amg_relaxation_type(void)
{
   /* The global relaxation type is accepted as an integer or by name, and keeps
      the cycle-specific slots independent. */
   const char numeric[] = "solver: gmres\n"
                          "preconditioner:\n"
                          "  amg:\n"
                          "    relaxation:\n"
                          "      type: 8\n"
                          "      down_type: 13\n";

   input_args *args = parse_config(numeric);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon.amg.relaxation.type, 8);
   ASSERT_EQ(args->precon.amg.relaxation.down_type, 13);
   hypredrv_InputArgsDestroy(&args);

   const char named[] = "solver: gmres\n"
                        "preconditioner:\n"
                        "  amg:\n"
                        "    relaxation:\n"
                        "      type: l1-hsgs\n";

   args = parse_config(named);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon.amg.relaxation.type, 8);
   hypredrv_InputArgsDestroy(&args);

   /* Omitted: the default leaves hypre's own setting untouched. */
   const char omitted[] = "solver: gmres\npreconditioner: amg\n";

   args = parse_config(omitted);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon.amg.relaxation.type, -1);
   hypredrv_InputArgsDestroy(&args);
}

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
static void
test_InputArgsParsePrecon_schwarz_value_only(void)
{
   const char yaml_text[] = "solver: pcg\n"
                            "preconditioner: schwarz\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_SCHWARZ);
   ASSERT_EQ(args->precon.schwarz.variant, 10);
   ASSERT_EQ(args->precon.schwarz.overlap, 1);
   ASSERT_EQ(args->precon.schwarz.local_solver_type, 0);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_schwarz_typed_block(void)
{
   const char yaml_text[] = "solver: pcg\n"
                            "preconditioner:\n"
                            "  schwarz:\n"
                            "    variant: ras-ilut\n"
                            "    overlap: 2\n"
                            "    local_solver_type: ilut\n"
                            "    ilut_droptol: 1.0e-3\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_SCHWARZ);
   ASSERT_EQ(args->precon.schwarz.variant, 20);
   ASSERT_EQ(args->precon.schwarz.overlap, 2);
   ASSERT_EQ(args->precon.schwarz.local_solver_type, 1);
   ASSERT_EQ(args->precon.schwarz.ilut_droptol, (HYPRE_Real)1.0e-3L);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_schwarz_spdirect(void)
{
   const char yaml_text[] = "solver: pcg\n"
                            "preconditioner:\n"
                            "  schwarz:\n"
                            "    variant: ras-spdirect\n"
                            "    local_solver_type: spdirect\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_SCHWARZ);
   ASSERT_EQ(args->precon.schwarz.variant, 40);
   ASSERT_EQ(args->precon.schwarz.local_solver_type, 3);

   hypredrv_InputArgsDestroy(&args);
}
#endif

static void
test_InputArgsParsePrecon_preset_value_only(void)
{
   const char yaml_text[] = "solver:\n"
                            "  gmres:\n"
                            "    max_iter: 30\n"
                            "preconditioner: poisson\n";

   input_args *args = parse_config(yaml_text);
   /* Value-only presets are not supported. */
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_NULL(args);
}

static void
test_InputArgsParsePrecon_preset_explicit_key(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  preset: elasticity-2D\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);
   ASSERT_EQ(args->precon.amg.coarsening.num_functions, 2);
   ASSERT_TRUE(args->precon.amg.coarsening.strong_th > 0.79 &&
               args->precon.amg.coarsening.strong_th < 0.81);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_missing(void)
{
   const char yaml_text[] = "solver:\n"
                            "  gmres:\n"
                            "    max_iter: 40\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_KEY);
   ASSERT_NULL(args);
}

static void
test_InputArgsParsePrecon_variants(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    - print_level: 1\n"
                            "      coarsening:\n"
                            "        type: HMIS\n"
                            "        strong_th: 0.25\n"
                            "    - print_level: 1\n"
                            "      coarsening:\n"
                            "        type: PMIS\n"
                            "        strong_th: 0.5\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->num_precon_variants, 2);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);

   /* Check first variant */
   ASSERT_EQ(args->precon_variants[0].amg.print_level, 1);
   ASSERT_EQ(args->precon_variants[0].amg.coarsening.type, 10); /* HMIS */
   ASSERT_TRUE(args->precon_variants[0].amg.coarsening.strong_th > 0.24 &&
               args->precon_variants[0].amg.coarsening.strong_th < 0.26);

   /* Check second variant */
   ASSERT_EQ(args->precon_variants[1].amg.print_level, 1);
   ASSERT_EQ(args->precon_variants[1].amg.coarsening.type, 8); /* PMIS */
   ASSERT_TRUE(args->precon_variants[1].amg.coarsening.strong_th > 0.49 &&
               args->precon_variants[1].amg.coarsening.strong_th < 0.51);

   /* Check active variant is set to first */
   ASSERT_EQ(args->active_precon_variant, 0);
   ASSERT_EQ(args->precon.amg.print_level, 1);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_mgr_flat_g_relaxation_amg_defaults(void)
{
   const char yaml_text[] = "solver:\n"
                            "  gmres:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  mgr:\n"
                            "    level:\n"
                            "      0:\n"
                            "        f_dofs: [2]\n"
                            "        g_relaxation: amg\n"
                            "    coarsest_level: amg\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_MGR);
   ASSERT_EQ(args->precon.mgr.level[0].g_relaxation.type, 20);
   ASSERT_EQ(args->precon.mgr.level[0].g_relaxation.amg.max_iter, 1);
   ASSERT_EQ(args->precon.mgr.level[0].g_relaxation.amg.interpolation.prolongation_type,
             6);
   ASSERT_TRUE(args->precon.mgr.level[0].g_relaxation.amg.coarsening.type == 8 ||
               args->precon.mgr.level[0].g_relaxation.amg.coarsening.type == 10);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_mgr_flat_g_relaxation_ilu_defaults(void)
{
   const char yaml_text[] = "solver:\n"
                            "  gmres:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  mgr:\n"
                            "    level:\n"
                            "      0:\n"
                            "        f_dofs: [2]\n"
                            "        g_relaxation: ilu\n"
                            "    coarsest_level: amg\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_MGR);
   ASSERT_EQ(args->precon.mgr.level[0].g_relaxation.type, 16);
   ASSERT_EQ(args->precon.mgr.level[0].g_relaxation.ilu.max_iter, 1);
   ASSERT_EQ(args->precon.mgr.level[0].g_relaxation.ilu.type, 0);
   ASSERT_EQ(args->precon.mgr.level[0].g_relaxation.ilu.fill_level, 0);

   hypredrv_InputArgsDestroy(&args);
}

static input_args *
parse_mgr_cycle_config(const char *cycle)
{
   char yaml_text[512];

   snprintf(yaml_text, sizeof(yaml_text),
            "solver:\n"
            "  gmres:\n"
            "    max_iter: 10\n"
            "preconditioner:\n"
            "  mgr:\n"
            "    cycle: %s\n"
            "    level:\n"
            "      0:\n"
            "        f_dofs: [2]\n"
            "    coarsest_level: amg\n",
            cycle);

   return parse_config(yaml_text);
}

static void
assert_mgr_cycle_value(const char *cycle, int expected_cycle, int expected_smooth_pos)
{
   input_args *args = parse_mgr_cycle_config(cycle);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_MGR);
   ASSERT_EQ(args->precon.mgr.cycle, expected_cycle);
   ASSERT_EQ(args->precon.mgr.cycle_smooth_pos, expected_smooth_pos);
   hypredrv_InputArgsDestroy(&args);
}

static void
assert_mgr_cycle_rejected(const char *cycle)
{
   input_args *args = parse_mgr_cycle_config(cycle);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
}

static void
test_InputArgsParsePrecon_mgr_cycle(void)
{
   assert_mgr_cycle_value("1", 1, 1);
   assert_mgr_cycle_value("2", 2, 1);
   assert_mgr_cycle_value("v", 1, 1);
   assert_mgr_cycle_value("v(1,0)", 1, 1);
   assert_mgr_cycle_value("v(0,1)", 1, 2);
   assert_mgr_cycle_value("v(1,1)", 1, 3);
   assert_mgr_cycle_value("w", 2, 1);
   assert_mgr_cycle_value("w(1,0)", 2, 1);
   assert_mgr_cycle_value("w(0,1)", 2, 2);
   assert_mgr_cycle_value("w(1,1)", 2, 3);
   assert_mgr_cycle_value("V", 1, 1);

   assert_mgr_cycle_rejected("0");
   assert_mgr_cycle_rejected("-1");
   assert_mgr_cycle_rejected("3");
   assert_mgr_cycle_rejected("x(1,1)");
   assert_mgr_cycle_rejected("\" v \"");
}

static void
test_InputArgsParsePrecon_mgr_component_reuse_blocks(void)
{
   const char yaml_text[] = "solver:\n"
                            "  gmres:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  mgr:\n"
                            "    level:\n"
                            "      0:\n"
                            "        f_dofs: [0]\n"
                            "        f_relaxation:\n"
                            "          amg:\n"
                            "            max_iter: 1\n"
                            "          reuse:\n"
                            "            frequency: 2\n"
                            "        g_relaxation:\n"
                            "          ilu:\n"
                            "            max_iter: 1\n"
                            "          reuse: adaptive\n"
                            "    coarsest_level:\n"
                            "      amg:\n"
                            "        max_iter: 1\n"
                            "      reuse:\n"
                            "        enabled: off\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_MGR);

   ASSERT_EQ(args->precon.mgr.level[0].f_relaxation.reuse.present, 1);
   ASSERT_EQ(args->precon.mgr.level[0].f_relaxation.reuse.args.frequency, 2);
   ASSERT_EQ((int)args->precon.mgr.level[0].f_relaxation.reuse.args.policy,
             (int)PRECON_REUSE_POLICY_STATIC);

   ASSERT_EQ(args->precon.mgr.level[0].g_relaxation.reuse.present, 1);
   ASSERT_EQ((int)args->precon.mgr.level[0].g_relaxation.reuse.args.policy,
             (int)PRECON_REUSE_POLICY_ADAPTIVE);

   ASSERT_EQ(args->precon.mgr.coarsest_level.reuse.present, 1);
   ASSERT_EQ(args->precon.mgr.coarsest_level.reuse.args.enabled, 0);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_mgr_component_reuse_unknown_nested_key(void)
{
   const char yaml_text[] = "solver:\n"
                            "  gmres:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  mgr:\n"
                            "    level:\n"
                            "      0:\n"
                            "        f_dofs: [0]\n"
                            "        f_relaxation:\n"
                            "          amg:\n"
                            "            max_iter: 1\n"
                            "          reuse:\n"
                            "            frequency: 1\n"
                            "            not_a_reuse_key: 0\n"
                            "    coarsest_level: amg\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParsePrecon_mgr_component_reuse_always_alias(void)
{
   const char yaml_text[] = "solver:\n"
                            "  gmres:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  mgr:\n"
                            "    level:\n"
                            "      0:\n"
                            "        f_dofs: [0]\n"
                            "        f_relaxation:\n"
                            "          amg:\n"
                            "            max_iter: 1\n"
                            "          reuse: always\n"
                            "    coarsest_level: amg\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_MGR);

   ASSERT_EQ(args->precon.mgr.level[0].f_relaxation.reuse.present, 1);
   ASSERT_EQ(args->precon.mgr.level[0].f_relaxation.reuse.args.enabled, 1);
   ASSERT_EQ((int)args->precon.mgr.level[0].f_relaxation.reuse.args.policy,
             (int)PRECON_REUSE_POLICY_STATIC);
   ASSERT_NOT_NULL(args->precon.mgr.level[0].f_relaxation.reuse.args.linear_system_ids);
   ASSERT_EQ_SIZE(args->precon.mgr.level[0].f_relaxation.reuse.args.linear_system_ids->size,
                  1);
   ASSERT_EQ(args->precon.mgr.level[0].f_relaxation.reuse.args.linear_system_ids->data[0],
             0);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_root_sequence_variants(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  - amg:\n"
                            "      print_level: 2\n"
                            "  - fsai:\n"
                            "      print_level: 3\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->num_precon_variants, 2);
   ASSERT_EQ(args->active_precon_variant, 0);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);
   ASSERT_EQ(args->precon_methods[0], PRECON_BOOMERAMG);
   ASSERT_EQ(args->precon_methods[1], PRECON_FSAI);
   ASSERT_EQ(args->precon_variants[0].amg.print_level, 2);
   ASSERT_EQ(args->precon_variants[1].fsai.print_level, 3);
   ASSERT_EQ(args->precon.amg.print_level, 2);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_root_sequence_with_preset(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  - preset: elasticity-2D\n"
                            "  - fsai:\n"
                            "      print_level: 4\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->num_precon_variants, 2);
   ASSERT_EQ(args->active_precon_variant, 0);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);
   ASSERT_EQ(args->precon_methods[0], PRECON_BOOMERAMG);
   ASSERT_EQ(args->precon_variants[0].amg.coarsening.num_functions, 2);
   ASSERT_EQ(args->precon_methods[1], PRECON_FSAI);
   ASSERT_EQ(args->precon_variants[1].fsai.print_level, 4);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_reuse_frequency(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  reuse:\n"
                            "    frequency: 2\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_EQ(args->precon_reuse.frequency, 2);
   ASSERT_EQ(args->precon_reuse.per_timestep, 0);
   ASSERT_NULL(args->precon_reuse.linear_system_ids);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_reuse_linear_system_ids(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  reuse:\n"
                            "    linear_system_ids: [0, 3, 5]\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_NOT_NULL(args->precon_reuse.linear_system_ids);
   ASSERT_EQ((int)args->precon_reuse.linear_system_ids->size, 3);
   ASSERT_EQ(args->precon_reuse.linear_system_ids->data[0], 0);
   ASSERT_EQ(args->precon_reuse.linear_system_ids->data[1], 3);
   ASSERT_EQ(args->precon_reuse.linear_system_ids->data[2], 5);
   ASSERT_EQ(args->precon_reuse.per_timestep, 0);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_reuse_per_timestep(void)
{
   const char yaml_text[] = "linear_system:\n"
                            "  timestep_filename: timesteps.txt\n"
                            "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  reuse:\n"
                            "    per_timestep: on\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_EQ(args->precon_reuse.per_timestep, 1);
   ASSERT_STREQ(args->ls.timestep_filename, "timesteps.txt");

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_reuse_per_timestep_with_frequency(void)
{
   const char yaml_text[] = "linear_system:\n"
                            "  timestep_filename: timesteps.txt\n"
                            "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  reuse:\n"
                            "    per_timestep: on\n"
                            "    frequency: 2\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_EQ(args->precon_reuse.per_timestep, 1);
   ASSERT_EQ(args->precon_reuse.frequency, 2);
   ASSERT_STREQ(args->ls.timestep_filename, "timesteps.txt");

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_reuse_scalar_frequency_shorthand(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  reuse: 7\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_EQ(args->precon_reuse.frequency, 7);
   ASSERT_EQ((int)args->precon_reuse.policy, (int)PRECON_REUSE_POLICY_STATIC);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_reuse_scalar_adaptive_shorthand(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  reuse: adaptive\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_EQ((int)args->precon_reuse.policy, (int)PRECON_REUSE_POLICY_ADAPTIVE);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_reuse_invalid_scalar_value(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  reuse: not_a_valid_policy_or_int\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParsePrecon_reuse_unknown_nested_key(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  reuse:\n"
                            "    frequency: 1\n"
                            "    not_a_reuse_key: 0\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParsePrecon_reuse_linear_solver_ids_alias(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  reuse:\n"
                            "    linear_solver_ids: [1, 2]\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_NOT_NULL(args->precon_reuse.linear_system_ids);
   ASSERT_EQ((int)args->precon_reuse.linear_system_ids->size, 2);
   ASSERT_EQ(args->precon_reuse.linear_system_ids->data[0], 1);
   ASSERT_EQ(args->precon_reuse.linear_system_ids->data[1], 2);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_reuse_adaptive_with_guards(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  reuse:\n"
                            "    type: adaptive\n"
                            "    guards:\n"
                            "      min_history_points: 2\n"
                            "      bad_decisions_to_rebuild: 2\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_EQ((int)args->precon_reuse.policy, (int)PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_EQ(args->precon_reuse.guards.min_history_points, 2);
   ASSERT_EQ(args->precon_reuse.guards.bad_decisions_to_rebuild, 2);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_unknown_preset_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  preset: __hypredrv_no_such_preset__\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParsePrecon_preset_missing_name_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  preset:\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParse_linear_system_matrix_rhs_file_keys(void)
{
   const char yaml_text[] = "linear_system:\n"
                            "  matrix_filename: m.bin\n"
                            "  rhs_filename: r.bin\n"
                            "  rhs_mode: file\n"
                            "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_STREQ(args->ls.matrix_filename, "m.bin");
   ASSERT_STREQ(args->ls.rhs_filename, "r.bin");
   ASSERT_EQ((int)args->ls.rhs_mode, 2);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_reuse_adaptive_with_component_sequence(void)
{
   const char yaml_text[] =
      "solver:\n"
      "  pcg:\n"
      "    max_iter: 10\n"
      "preconditioner:\n"
      "  reuse:\n"
      "    enabled: yes\n"
      "    type: adaptive\n"
      "    guards:\n"
      "      min_history_points: 2\n"
      "      min_reuse_solves: 1\n"
      "    adaptive:\n"
      "      rebuild_threshold: 0.5\n"
      "      components:\n"
      "        - name: solve-time-floor\n"
      "          metric: solve_time\n"
      "          target: 1.0e-12\n"
      "          scale: 1.0e-12\n"
      "          mean:\n"
      "            kind: arithmetic\n"
      "          transform:\n"
      "            kind: raw\n"
      "          history:\n"
      "            source: linear_solves\n"
      "            max_points: 2\n"
      "  amg:\n"
      "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_EQ((int)args->precon_reuse.policy, (int)PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_TRUE(args->precon_reuse.adaptive.num_components >= 1);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParse_scaling_enabled_rhs_l2(void)
{
   /* Scaling belongs to the root "solver" section. */
   const char yaml_text[] = "solver:\n"
                            "  scaling:\n"
                            "    enabled: 1\n"
                            "    type: rhs_l2\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->scaling.enabled, 1);
   ASSERT_EQ((int)args->scaling.type, (int)SCALING_RHS_L2);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_unknown_type_value_only_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner: totally_unknown_precon_method\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParsePrecon_extra_sibling_key_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n"
                            "  orphan_key: 1\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParsePrecon_variants_two_top_level_keys_under_item_rejected(void)
{
   /* Each sequence item under preconditioner.variants must contain exactly one
    * preconditioner type key (see InputArgsParsePreconRootSequence). */
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  variants:\n"
                            "    - amg:\n"
                            "        print_level: 0\n"
                            "      fsai:\n"
                            "        print_level: 1\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_YAMLtreeBuild_inconsistent_indent(void)
{
   const char yaml_text[] = "root:\n"
                            "   child: value\n";

   YAMLtree *tree = build_tree(yaml_text);

   hypredrv_ErrorCodeResetAll();
   hypredrv_YAMLtreeValidate(tree);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_YAML_INVALID_INDENT);

   hypredrv_YAMLtreeDestroy(&tree);
}

static void
test_YAMLtextRead_missing_file(void)
{
   int    base_indent = -1;
   size_t length      = 0;
   char  *text        = NULL;

   hypredrv_ErrorCodeResetAll();
   hypredrv_YAMLtextRead("nonexistent_dir", "missing.yml", 0, &base_indent, &length, &text);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
}

static void
test_YAMLtreeUpdate_overrides_solver_and_precon(void)
{
   const char yaml_text[] = "solver: gmres\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   char *overrides[] = {
      "--solver:pcg:max_iter", "50",  "--preconditioner:amg:print_level", "2",
      "--general:statistics",  "off", "--general:use_vendor_spgemm",      "on",
      "--general:use_vendor_spmv", "on", "--general:use_vendor_sptrans", "on",
      "--general:statistics_filename", "stats_cli.out", "--general:device_lazy_init",
      "off",
   };

   input_args *args = parse_config_with_overrides(yaml_text, 16, overrides);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver_method, SOLVER_PCG);
   ASSERT_EQ(args->solver.pcg.max_iter, 50);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);
   ASSERT_EQ(args->precon.amg.print_level, 2);
   ASSERT_EQ(args->general.statistics, 0);
   ASSERT_EQ(args->general.use_vendor_spgemm, 1);
   ASSERT_EQ(args->general.use_vendor_spmv, 1);
   ASSERT_EQ(args->general.use_vendor_sptrans, 1);
   ASSERT_EQ(args->general.device_lazy_init, 0);
   ASSERT_STREQ(args->general.statistics_filename, "stats_cli.out");

   hypredrv_InputArgsDestroy(&args);
}

static void
test_YAMLtreeUpdate_override_value_with_yaml_suffix(void)
{
   /* An override value that looks like a YAML filename must not be
      rediscovered as the configuration file when argv[0] is inline YAML. */
   const char yaml_text[] = "solver: pcg\n"
                            "preconditioner: amg\n";

   char *overrides[] = {"--general:name", "run.yml"};

   input_args *args = parse_config_with_overrides(yaml_text, 2, overrides);
   ASSERT_NOT_NULL(args);
   ASSERT_STREQ(args->general.name, "run.yml");
   ASSERT_EQ(args->solver_method, SOLVER_PCG);

   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParse_inline_yaml_with_filename_suffix(void)
{
   input_args *args = parse_config("solver: pcg\npreconditioner: amg\n"
                                   "general:\n  statistics_filename: report.yaml");
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(args);
   ASSERT_STREQ(args->general.statistics_filename, "report.yaml");
   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParse_driver_mode_with_config_file(void)
{
   /* Test the branch where config file is found anywhere in argv (driver mode) */
   input_args *args        = NULL;
   char        yaml_file[256];
   test_scratch_path(yaml_file, sizeof(yaml_file), "test_config.yml");
   FILE *fp = fopen(yaml_file, "w");
   ASSERT_NOT_NULL(fp);
   fprintf(fp, "solver: pcg\npreconditioner: amg\n");
   fclose(fp);

   char *argv[] = {"hypredrive", "-i", yaml_file};
   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 3, argv, &args, NULL);

   if (!hypredrv_ErrorCodeActive())
   {
      ASSERT_NOT_NULL(args);
      ASSERT_EQ(args->solver_method, SOLVER_PCG);
      hypredrv_InputArgsDestroy(&args);
   }

   unlink(yaml_file);
}

static void
test_InputArgsParse_null_argv0_error(void)
{
   /* Test the branch where argv[0] is NULL (error path) */
   input_args *args   = NULL;
   char       *argv[] = {NULL};

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args, NULL);

   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
}

static void
test_InputArgsParse_file_not_found_error(void)
{
   /* Test the branch where file doesn't exist */
   input_args *args   = NULL;
   char       *argv[] = {"nonexistent.yml"};

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args, NULL);

   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
}

static void
test_InputArgsParse_legacy_mode_with_overrides(void)
{
   /* Test legacy mode: argv[0] is YAML filename, argv[1..] are override pairs */
   input_args *args        = NULL;
   char        yaml_file[256];
   test_scratch_path(yaml_file, sizeof(yaml_file), "test_config2.yml");
   FILE *fp = fopen(yaml_file, "w");
   ASSERT_NOT_NULL(fp);
   fprintf(fp, "solver: gmres\npreconditioner: amg\n");
   fclose(fp);

   char *argv[] = {yaml_file, "--solver:pcg:max_iter", "100"};
   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 3, argv, &args, NULL);

   if (!hypredrv_ErrorCodeActive())
   {
      ASSERT_NOT_NULL(args);
      ASSERT_EQ(args->solver_method, SOLVER_PCG);
      ASSERT_EQ(args->solver.pcg.max_iter, 100);
      hypredrv_InputArgsDestroy(&args);
   }

   unlink(yaml_file);
}

static void
test_InputArgsParse_driver_mode_with_nodash_overrides(void)
{
   input_args *args        = NULL;
   char        yaml_file[256];
   test_scratch_path(yaml_file, sizeof(yaml_file), "test_config3.yml");
   FILE *fp = fopen(yaml_file, "w");
   ASSERT_NOT_NULL(fp);
   fprintf(fp, "solver: gmres\n"
               "preconditioner:\n"
               "  mgr:\n"
               "    print_level: 0\n"
               "    level:\n"
               "      0:\n"
               "        f_dofs: [2]\n"
               "        f_relaxation: single\n"
               "    coarsest_level: amg\n");
   fclose(fp);

   char *argv2[] = {"hypredrive-cli", "-i", yaml_file, "--args",
                    "preconditioner:mgr:print_level", "1"};
   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 6, argv2, &args, NULL);

   if (!hypredrv_ErrorCodeActive())
   {
      ASSERT_NOT_NULL(args);
      ASSERT_EQ(args->precon_method, PRECON_MGR);
      ASSERT_EQ(args->precon.mgr.print_level, 1);
      hypredrv_InputArgsDestroy(&args);
   }

   unlink(yaml_file);
}

static void
test_InputArgsParse_root_solver_not_shadowed_by_nested_solver(void)
{
   const char yaml_text[] = "wrapper:\n"
                            "  solver: bicgstab\n"
                            "solver: pcg\n"
                            "preconditioner: amg\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver_method, SOLVER_PCG);
   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParse_root_precon_not_shadowed_by_nested_precon(void)
{
   const char yaml_text[] = "wrapper:\n"
                            "  preconditioner: fsai\n"
                            "solver: pcg\n"
                            "preconditioner: amg\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);
   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParse_duplicate_root_solver_rejected(void)
{
   const char yaml_text[] = "solver: pcg\n"
                            "solver: gmres\n"
                            "preconditioner: amg\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_EXTRA_KEY) != 0);
}

static void
test_InputArgsParse_duplicate_root_preconditioner_rejected(void)
{
   const char yaml_text[] = "solver: pcg\n"
                            "preconditioner: amg\n"
                            "preconditioner: fsai\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_EXTRA_KEY) != 0);
}

static void
test_InputArgsParse_duplicate_root_general_rejected(void)
{
   const char yaml_text[] = "general:\n"
                            "  name: a\n"
                            "general:\n"
                            "  name: b\n"
                            "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_EXTRA_KEY) != 0);
}

static void
test_InputArgsParse_linear_system_unexpected_scalar_value(void)
{
   /* Scalar + nested entries on linear_system -> YAML_NODE_UNEXPECTED_VAL */
   const char yaml_text[] = "linear_system: not_allowed\n"
                            "  matrix_filename: m.bin\n"
                            "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_UNEXPECTED_VAL) != 0);
}

static void
test_InputArgsParse_solver_section_missing_keeps_defaults(void)
{
   /* An absent top-level solver keeps the constructor defaults. */
   const char yaml_text[] = "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver_method, SOLVER_PCG);
   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParse_solver_empty_block_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_MISSING_SOLVER) != 0);
}

static void
test_InputArgsParse_solver_two_types_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "  gmres:\n"
                            "    max_iter: 20\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_EXTRA_KEY) != 0);
}

static void
test_InputArgsParsePrecon_root_sequence_item_empty_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  -\n"
                            "  - amg:\n"
                            "      print_level: 0\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParsePrecon_typed_block_empty_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_MISSING_PRECON) != 0);
}

static void
test_InputArgsParsePrecon_typed_block_two_children_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n"
                            "  fsai:\n"
                            "    print_level: 0\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_EXTRA_KEY) != 0);
}

static void
test_InputArgsParsePrecon_variants_not_sequence_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  variants: 1\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParsePrecon_reuse_after_amg(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n"
                            "  reuse:\n"
                            "    frequency: 2\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_reuse.enabled, 1);
   ASSERT_EQ(args->precon_reuse.frequency, 2);
   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParse_general_statistics_level_2(void)
{
   const char yaml_text[] = "general:\n"
                            "  statistics: 2\n"
                            "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->general.statistics, 2);
   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParse_lib_mode_print_config_params(void)
{
   input_args *lib = NULL;
   input_args *drv = NULL;

   char *argv[] = {"preconditioner: amg\n"};
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, true, 1, argv, &lib, NULL);
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &drv, NULL);
   ASSERT_NOT_NULL(lib);
   ASSERT_NOT_NULL(drv);
   ASSERT_EQ(lib->general.print_config_params, 0);
   ASSERT_EQ(drv->general.print_config_params, 1);

   hypredrv_InputArgsDestroy(&lib);
   hypredrv_InputArgsDestroy(&drv);
}

static void
test_InputArgsParse_invalid_yaml_file_on_disk(void)
{
   char path[256];
   test_scratch_path(path, sizeof(path), "hypred_args_bad_local.yml");

   FILE *fp = fopen(path, "w");
   ASSERT_NOT_NULL(fp);
   fprintf(fp, "linear_system: x\n");
   fprintf(fp, "  matrix_filename: m.bin\n");
   fclose(fp);

   char *argv[] = {path};
   input_args *args = NULL;

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args, NULL);

   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   unlink(path);
}

static void
test_InputArgsParse_include_from_subdirectory(void)
{
   char dir[256];
   char outer[288];
   char inner[288];
   test_scratch_path(dir, sizeof(dir), "hypred_args_inc_local");
   (void)snprintf(outer, sizeof(outer), "%s/outer.yml", dir);
   (void)snprintf(inner, sizeof(inner), "%s/inner.yml", dir);

   ASSERT_EQ(mkdir(dir, 0700), 0);

   FILE *fo = fopen(outer, "w");
   ASSERT_NOT_NULL(fo);
   fprintf(fo, "include: inner.yml\n");
   fclose(fo);

   FILE *fi = fopen(inner, "w");
   ASSERT_NOT_NULL(fi);
   fprintf(fi, "solver: pcg\n");
   fprintf(fi, "preconditioner:\n");
   fprintf(fi, "  amg:\n");
   fprintf(fi, "    print_level: 0\n");
   fclose(fi);

   char *argv[] = {outer};
   input_args *args = NULL;

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args, NULL);

   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver_method, SOLVER_PCG);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);

   hypredrv_InputArgsDestroy(&args);
   unlink(outer);
   unlink(inner);
   rmdir(dir);
}

static void
test_InputArgsParse_parent_relative_config_path(void)
{
   char cwd[512];
   char dir[256];
   char subdir[288];
   char config[288];
   input_args *args = NULL;

   ASSERT_NOT_NULL(getcwd(cwd, sizeof(cwd)));

   test_scratch_path(dir, sizeof(dir), "hypred_args_parent_local");
   (void)snprintf(subdir, sizeof(subdir), "%s/run", dir);
   (void)snprintf(config, sizeof(config), "%s/config.yml", dir);

   ASSERT_EQ(mkdir(dir, 0700), 0);
   ASSERT_EQ(mkdir(subdir, 0700), 0);

   FILE *fp = fopen(config, "w");
   ASSERT_NOT_NULL(fp);
   fprintf(fp, "solver: pcg\n");
   fprintf(fp, "preconditioner: amg\n");
   fclose(fp);

   ASSERT_EQ(chdir(subdir), 0);
   char *argv[] = {"../config.yml"};

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args, NULL);

   /* Restore cwd before any result assertions so later tests are unaffected
    * if the parse unexpectedly fails. */
   int restore_cwd = chdir(cwd);
   ASSERT_EQ(restore_cwd, 0);

   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver_method, SOLVER_PCG);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);

   hypredrv_InputArgsDestroy(&args);
   unlink(config);
   rmdir(subdir);
   rmdir(dir);
}

static void
test_InputArgsParse_driver_mode_config_not_argv0_with_overrides(void)
{
   char yaml_file[256];
   test_scratch_path(yaml_file, sizeof(yaml_file), "hypred_args_drv_local.yml");

   FILE *fp = fopen(yaml_file, "w");
   ASSERT_NOT_NULL(fp);
   fprintf(fp, "solver: gmres\n");
   fprintf(fp, "preconditioner:\n");
   fprintf(fp, "  amg:\n");
   fprintf(fp, "    print_level: 0\n");
   fclose(fp);

   /* Config is argv[2], not argv[0]; driver mode requires --args before override pairs. */
   char *argv[] = {"hypredrive", "-i", yaml_file, "--args",
                   "--preconditioner:amg:print_level", "2"};
   input_args *args = NULL;

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 6, argv, &args, NULL);

   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver_method, SOLVER_GMRES);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);
   ASSERT_EQ(args->precon.amg.print_level, 2);

   hypredrv_InputArgsDestroy(&args);
   unlink(yaml_file);
}

static void
test_InputArgsParse_driver_mode_overrides_stop_at_info_flag(void)
{
   char yaml_file[256];
   test_scratch_path(yaml_file, sizeof(yaml_file), "hypred_args_info_local.yml");

   FILE *fp = fopen(yaml_file, "w");
   ASSERT_NOT_NULL(fp);
   fprintf(fp, "solver: pcg\n");
   fprintf(fp, "preconditioner: amg\n");
   fclose(fp);

   char *argv[] = {"hypredrive", "-a", "--general:device_lazy_init", "on", "-i",
                   yaml_file};
   input_args *args = NULL;

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 6, argv, &args, NULL);

   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->general.device_lazy_init, 1);
   ASSERT_EQ(args->solver_method, SOLVER_PCG);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);

   hypredrv_InputArgsDestroy(&args);
   unlink(yaml_file);
}

static void
test_InputArgsParseWithObjectName_basic(void)
{
   const char yaml_text[] = "solver: pcg\n"
                              "preconditioner:\n"
                              "  amg:\n"
                              "    print_level: 0\n";

   input_args *args    = NULL;
   char       *argv0   = strdup(yaml_text);
   char       *argv[1] = {argv0};

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, true, 1, argv, &args,
                                         "test_args_object");
   free(argv0);

   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver_method, SOLVER_PCG);
   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParseWithObjectName_invalid_yaml_tree(void)
{
   /* Triggers rank-0 error before section parsing; exercises HYPREDRV_LOGF paths with a
    * non-NULL log object name. */
   const char yaml_text[] = "solver: [\n";
   input_args *args       = NULL;
   char       *argv0      = strdup(yaml_text);
   char       *argv[1]    = {argv0};

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, true, 1, argv, &args,
                                         "args_parse_obj");
   free(argv0);

   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParseWithObjectName_duplicate_solver_post_parse(void)
{
   /* ERROR_EXTRA_KEY is raised during section parsing; post-parse validation still runs
    * and returns through the failure path with logging (non-NULL log object name). */
   const char yaml_text[] = "solver: pcg\n"
                            "solver: gmres\n"
                            "preconditioner: amg\n";

   input_args *args    = NULL;
   char       *argv0   = strdup(yaml_text);
   char       *argv[1] = {argv0};

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args,
                                         "args_parse_obj");
   free(argv0);

   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_EXTRA_KEY) != 0);
}

static void
test_InputArgsParse_general_exec_policy_mirrors_to_ls(void)
{
   const char yaml_text[] = "general:\n"
                            "  exec_policy: device\n"
                            "solver: pcg\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->general.exec_policy, 1);
   ASSERT_EQ(args->ls.exec_policy, 1);

   hypredrv_InputArgsDestroy(&args);

   const char yaml_host[] = "general:\n"
                            "  exec_policy: host\n"
                            "solver: pcg\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    print_level: 0\n";

   args = parse_config(yaml_host);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->general.exec_policy, 0);
   ASSERT_EQ(args->ls.exec_policy, 0);
   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParse_invalid_source(void)
{
   char *null_source[]   = {NULL};
   char *null_override[] = {"solver: pcg\npreconditioner: amg\n", "--general:name", NULL};
   const struct
   {
      int    argc;
      char **argv;
   } invalid[] = {{0, NULL}, {-1, NULL}, {1, NULL}, {1, null_source}, {3, null_override}};
   for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++)
   {
      input_args *args = NULL;
      hypredrv_ErrorStateReset();
      hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, invalid[i].argc,
                                            invalid[i].argv, &args, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      ASSERT_NULL(args);
   }
}

static void
test_InputArgsParse_rejects_missing_and_unsafe_filename(void)
{
   input_args *args = NULL;
   hypredrv_ErrorCodeResetAll();
   char missing[PATH_MAX];
   test_scratch_path(missing, sizeof(missing), "hypredrive_no_such_config.yml");
   char *argv[] = {missing};
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args, NULL);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);

   char unsafe[PATH_MAX];
   test_scratch_path(unsafe, sizeof(unsafe), "unsafe..yml");
   FILE *fp = fopen(unsafe, "w");
   ASSERT_NOT_NULL(fp);
   ASSERT_TRUE(fputs("solver: pcg\n", fp) >= 0);
   ASSERT_EQ(fclose(fp), 0);
   hypredrv_ErrorCodeResetAll();
   argv[0] = unsafe;
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args, NULL);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_UNEXPECTED_ENTRY);
}

static void
test_InputArgsParse_solver_value_only_fgmres_and_bicgstab(void)
{
   const char yaml_f[] = "solver: fgmres\n"
                         "preconditioner:\n"
                         "  amg:\n"
                         "    print_level: 0\n";
   const char yaml_b[] = "solver: bicgstab\n"
                         "preconditioner:\n"
                         "  amg:\n"
                         "    print_level: 0\n";

   input_args *af = parse_config(yaml_f);
   ASSERT_NOT_NULL(af);
   ASSERT_EQ(af->solver_method, SOLVER_FGMRES);
   ASSERT_EQ(af->solver.fgmres.print_level, 0);
   hypredrv_InputArgsDestroy(&af);

   input_args *ab = parse_config(yaml_b);
   ASSERT_NOT_NULL(ab);
   ASSERT_EQ(ab->solver_method, SOLVER_BICGSTAB);
   ASSERT_EQ(ab->solver.bicgstab.print_level, 0);
   hypredrv_InputArgsDestroy(&ab);
}

static void
test_InputArgsParsePrecon_amg_typed_sequence_variants(void)
{
   /* Sequence items directly under typed preconditioner.amg (InputArgsParsePreconTypedBlock). */
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  amg:\n"
                            "    - print_level: 1\n"
                            "    - print_level: 2\n";

   input_args *args = parse_config(yaml_text);
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->num_precon_variants, 2);
   ASSERT_EQ(args->precon_variants[0].amg.print_level, 1);
   ASSERT_EQ(args->precon_variants[1].amg.print_level, 2);
   hypredrv_InputArgsDestroy(&args);
}

static void
test_InputArgsParsePrecon_root_sequence_unknown_type_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  - not_a_real_precon_type:\n"
                            "      print_level: 0\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParse_driver_mode_missing_config_file(void)
{
   input_args *args   = NULL;
   char missing[PATH_MAX];
   test_scratch_path(missing, sizeof(missing), "hypred_args_missing_config.yml");
   char *argv[] = {"hypredrive", "-i", missing};

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 3, argv, &args, NULL);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND) != 0);
}

static void
test_InputArgsParsePrecon_root_sequence_preset_invalid_rejected(void)
{
   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 10\n"
                            "preconditioner:\n"
                            "  - preset: __hypredrv_no_such_preset__\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_InputArgsParse_file_include_target_missing(void)
{
   /* The root's config read fails while expanding an include. */
   char path[256];
   test_scratch_path(path, sizeof(path), "hypred_args_inc_miss_local.yml");

   FILE *fp = fopen(path, "w");
   ASSERT_NOT_NULL(fp);
   fprintf(fp, "include: this_include_file_does_not_exist.yml\n");
   fclose(fp);

   char *argv[] = {path};
   input_args *args = NULL;

   hypredrv_ErrorCodeResetAll();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_SELF, false, 1, argv, &args, NULL);

   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   unlink(path);
}

static void
test_Scaling_error_paths_without_system_objects(void)
{
   Scaling_args     args;
   Scaling_context *ctx = NULL;
   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_ScalingPrepare(MPI_COMM_SELF, NULL, NULL, NULL, NULL, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_UNKNOWN);

   hypredrv_ErrorStateReset();
   hypredrv_ScalingSetDefaultArgs(&args);
   ASSERT_TRUE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, NULL, NULL, NULL));
   ASSERT_NULL(ctx);
   ASSERT_FALSE(hypredrv_ScalingIsApplied(ctx));

   args.enabled = 1;
   args.type    = (scaling_type_t)999;
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   ASSERT_FALSE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, NULL, NULL, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_UNKNOWN);
#else
   ASSERT_TRUE(hypredrv_ScalingPrepare(MPI_COMM_SELF, &args, &ctx, NULL, NULL, NULL));
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
#endif
   ASSERT_NULL(ctx);
   hypredrv_ErrorStateReset();
   hypredrv_ScalingApplyToSystem(ctx, NULL, NULL, NULL, NULL);
   hypredrv_ScalingUndoOnSystem(ctx);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_ScalingContextDestroy(&ctx);
   ASSERT_NULL(ctx);
}

static void
test_PreconPreset_user_registered_two_types_rejected(void)
{
   /* Drives PreconPresetBuildArgs() multi-child preset failure (args.c). */
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(
      hypredrv_PresetRegisterTyped("hypredrv_test_two_precon_types",
                                   "amg:\n  print_level: 0\nfsai:\n  print_level: 0\n",
                                   "unit", HYPREDRV_PRESET_PRECON),
      0);

   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 1\n"
                            "preconditioner:\n"
                            "  preset: hypredrv_test_two_precon_types\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_PresetFreeUserPresets();
}

static void
test_PreconPreset_user_registered_unknown_type_rejected(void)
{
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(
      hypredrv_PresetRegisterTyped("hypredrv_test_bad_precon_type",
                                   "not_a_real_precon_keyword:\n  print_level: 0\n",
                                   "unit", HYPREDRV_PRESET_PRECON),
      0);

   const char yaml_text[] = "solver:\n"
                            "  pcg:\n"
                            "    max_iter: 1\n"
                            "preconditioner:\n"
                            "  preset: hypredrv_test_bad_precon_type\n";

   hypredrv_ErrorCodeResetAll();
   input_args *args = parse_config(yaml_text);
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_PresetFreeUserPresets();
}

static void
test_PreconPresets_reject_invalid_fields(void)
{
   const char *precon_texts[] = {
      "amg:\n  unknown_option: 1\n",
      "ilu: unknown_ilu_type\n",
      "mgr: unexpected_scalar\n",
      "mgr:\n  level:\n    0:\n      f_dofs: [0]\n      f_relaxation:\n"
      "        gmres:\n          max_iter: 2\n  unknown_option: 1\n",
   };
   for (size_t i = 0; i < sizeof(precon_texts) / sizeof(precon_texts[0]); i++)
   {
      hypredrv_ErrorCodeResetAll();
      ASSERT_EQ(hypredrv_PresetRegisterTyped("invalid_precon_body", precon_texts[i],
                                             "unit", HYPREDRV_PRESET_PRECON),
                0);
      input_args *args =
         parse_config("solver: gmres\npreconditioner:\n  preset: invalid_precon_body\n");
      ASSERT_NULL(args);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      args = parse_config(
         "solver: gmres\npreconditioner:\n  - preset: invalid_precon_body\n");
      ASSERT_NULL(args);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_PresetFreeUserPresets();
   }

   hypredrv_ErrorCodeResetAll();
}

static void
test_Precon_real_method_bodies_preserve_scalar_values(void)
{
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(hypredrv_PresetRegisterTyped("scalar_ilu_body", "ilu: bj-ilut\n", "unit",
                                          HYPREDRV_PRESET_PRECON),
             0);
   const char *configs[] = {
      "preconditioner:\n  preset: scalar_ilu_body\n",
      "preconditioner:\n  - ilu: bj-ilut\n",
      "preconditioner:\n  ilu: bj-ilut\n",
   };
   for (size_t i = 0; i < sizeof(configs) / sizeof(configs[0]); i++)
   {
      input_args *args = parse_config(configs[i]);
      ASSERT_NOT_NULL(args);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args->precon_method, PRECON_ILU);
      ASSERT_EQ(args->precon.ilu.type, 1);
      hypredrv_InputArgsDestroy(&args);
   }
   input_args *args = parse_config("preconditioner:\n  - ilu: unknown_ilu_type\n");
   ASSERT_NULL(args);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_PresetFreeUserPresets();
   hypredrv_ErrorCodeResetAll();
   args = parse_config("preconditioner:\n  preset: poisson\n");
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->precon_method, PRECON_BOOMERAMG);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_InputArgsDestroy(&args);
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

         /* The public parser prints the parsed tree before releasing it. Check
          * that observable ordering, rather than exposing a test-only parser. */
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
         ASSERT_EQ(args->solver.gmres.max_iter, 17);
         ASSERT_EQ(args->scaling.type, SCALING_RHS_L2);
         ASSERT_EQ(args->precon_reuse.frequency, 3);
         ASSERT_EQ(args->num_precon_variants, i == 2 ? 2 : 1);
         char *printed_solver  = strstr(output, "gmres");
         char *printed_scaling = strstr(output, "scaling");
         char *printed_method  = strstr(output, keys[i]);
         char *printed_reuse   = strstr(output, "reuse");
         ASSERT_NOT_NULL(printed_solver);
         ASSERT_NOT_NULL(printed_scaling);
         ASSERT_NOT_NULL(printed_method);
         ASSERT_NOT_NULL(printed_reuse);
         ASSERT_EQ(printed_scaling < printed_solver, reserved_first);
         ASSERT_EQ(printed_reuse < printed_method, reserved_first);
         hypredrv_InputArgsDestroy(&args);
      }
   }
}

static void
test_InputArgsParse_reserved_options_do_not_hide_method_errors(void)
{
   const struct
   {
      const char      *text;
      hypredrv_error_t error;
   } cases[] = {
      {"solver:\n  scaling:\n    enabled: 1\npreconditioner: amg\n",
       ERROR_MISSING_SOLVER},
      {"solver:\n  gmres:\n    max_iter: 2\n  scaling:\n    enabled: 1\n"
       "  pcg:\n    max_iter: 3\npreconditioner: amg\n",
       ERROR_EXTRA_KEY},
      {"solver:\n  unknown_solver:\n    max_iter: 2\n  scaling:\n    enabled: 1\n"
       "preconditioner: amg\n",
       ERROR_INVALID_KEY},
      {"solver: gmres\npreconditioner:\n  reuse: 2\n", ERROR_MISSING_PRECON},
      {"solver: gmres\npreconditioner:\n  amg:\n    max_iter: 1\n"
       "  reuse: 2\n  ilu: bj-ilut\n",
       ERROR_EXTRA_KEY},
   };
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      input_args *args = parse_config(cases[i].text);
      ASSERT_NULL(args);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & cases[i].error);
   }
   hypredrv_ErrorCodeResetAll();
}

static void
test_InputArgsParse_rejects_malformed_numbers(void)
{
   const struct
   {
      const char *format;
      const char *invalid;
   } cases[] = {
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
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      for (int invalid = 0; invalid <= 1; invalid++)
      {
         char config[512];
         hypredrv_ErrorStateReset();
         snprintf(config, sizeof(config), cases[i].format,
                  invalid ? cases[i].invalid : "2");
         if (!strstr(config, "preconditioner:")) strcat(config, "preconditioner: amg\n");
         input_args *args = parse_config(config);
         if (invalid)
         {
            ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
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
      "preconditioner:\n"
      "  - preset: cleanup_mgr\n"
      "  - mgr:\n"
      "      level:\n"
      "        0:\n"
      "          f_dofs: [0]\n"
      "          f_relaxation:\n"
      "            gmres:\n"
      "              max_iter: %s\n",
      "preconditioner:\n"
      "  variants:\n"
      "    - preset: cleanup_mgr\n"
      "    - mgr:\n"
      "        level:\n"
      "          0:\n"
      "            f_dofs: [0]\n"
      "            f_relaxation:\n"
      "              gmres:\n"
      "                max_iter: %s\n",
      "preconditioner:\n"
      "  mgr:\n"
      "    - level:\n"
      "        0:\n"
      "          f_dofs: [0]\n"
      "          f_relaxation:\n"
      "            gmres:\n"
      "              max_iter: 2\n"
      "    - level:\n"
      "        0:\n"
      "          f_dofs: [0]\n"
      "          f_relaxation:\n"
      "            gmres:\n"
      "              max_iter: %s\n",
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
            ASSERT_FALSE(hypredrv_ErrorCodeActive());
            ASSERT_EQ(args->num_precon_variants, 2);
            ASSERT_EQ(args->precon_methods[0], PRECON_MGR);
            ASSERT_EQ(args->precon_methods[1], PRECON_MGR);
            NestedKrylov_args *first =
               args->precon_variants[0].mgr.level[0].f_relaxation.krylov;
            NestedKrylov_args *second =
               args->precon_variants[1].mgr.level[0].f_relaxation.krylov;
            ASSERT_NOT_NULL(first);
            ASSERT_NOT_NULL(second);
            ASSERT_TRUE(first != second);
            ASSERT_EQ(first->solver.gmres.max_iter, 2);
            ASSERT_EQ(second->solver.gmres.max_iter, 3);
            ASSERT_TRUE(args->precon.mgr.level[0].f_relaxation.krylov == first);
            hypredrv_InputArgsDestroy(&args);
         }
      }
   }
   hypredrv_PresetFreeUserPresets();
   hypredrv_ErrorStateReset();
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
      bool   invalid_vector     = failure == 2 && rank == 1;
      ASSERT_NE(HYPREDRV_InputArgsParse(invalid_vector ? 0 : 1,
                                        invalid_vector ? NULL : argv, obj),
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
   ASSERT_NULL(obj->precon_reuse_timesteps.starts);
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
   ASSERT_NULL(fresh->precon_reuse_state);
   for (int kind = 0; kind < 2; kind++)
      for (int failure = 0; failure < 2; failure++)
      {
         const char *name = kind ? "gmres" : "poisson";
         if (rank == 1) name = failure ? "missing-mpi-preset" : NULL;
         uint32_t code = kind ? HYPREDRV_InputArgsSetSolverPreset(fresh, name)
                              : HYPREDRV_InputArgsSetPreconPreset(fresh, name);
         ASSERT_NE(code, ERROR_NONE);
         ASSERT_NULL(fresh->iargs);
         ASSERT_NULL(fresh->precon_reuse_state);
      }
   ASSERT_EQ(HYPREDRV_InputArgsSetSolverPreset(fresh, "gmres"), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_InputArgsSetPreconVariant(fresh, 0), ERROR_NONE);
   ASSERT_NOT_NULL(fresh->precon_reuse_state);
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
      ASSERT_TRUE(test_reuse_decision(obj->precon_reuse_state, 0).age > 0);
      input_args          *original_args     = obj->iargs;
      precon_t            *original_methods  = obj->iargs->precon_methods;
      precon_args         *original_variants = obj->iargs->precon_variants;
      hypredrv_Solver     *original_solver   = obj->solver;
      HYPRE_Precon         original_precon   = obj->precon;
      hypredrv_VectorTags *original_tags     = obj->vector_tags;

      const int num_cases = locations[p] ? 13 : 12;
      for (int failure = 0; failure < num_cases; failure++)
      {
         PreconReuseState *history = obj->precon_reuse_state;
         size_t history_count      = test_reuse_decision(obj->precon_reuse_state, 0).age;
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
         ASSERT_PTR_EQ(obj->iargs->precon_methods, original_methods);
         ASSERT_PTR_EQ(obj->iargs->precon_variants, original_variants);
         ASSERT_EQ(obj->iargs->active_precon_variant, 0);
         ASSERT_EQ(obj->iargs->solver_method, SOLVER_GMRES);
         ASSERT_EQ(obj->iargs->precon_method, PRECON_BOOMERAMG);
         ASSERT_EQ(obj->iargs->precon.amg.max_iter, 1);
         ASSERT_EQ(original_variants[1].amg.max_iter, 2);
         ASSERT_PTR_EQ(obj->solver, original_solver);
         ASSERT_PTR_EQ(obj->precon, original_precon);
         ASSERT_PTR_EQ(obj->vector_tags, original_tags);
         ASSERT_TRUE(obj->precon_is_setup);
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
      ASSERT_PTR_EQ(obj->precon, original_precon);
      ASSERT_PTR_EQ(obj->vector_tags, original_tags);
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
         else
         {
            ASSERT_NULL(obj->precon);
            ASSERT_FALSE(obj->precon_is_setup);
         }
         ASSERT_EQ(obj->iargs->active_precon_variant, change == 2 ? 1 : 0);
         ASSERT_EQ(obj->iargs->precon.amg.max_iter, change == 2 ? 2 : 1);
         ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
         HYPRE_Complex *sol = NULL;
         ASSERT_EQ(test_copy_solution_values(obj, &sol), ERROR_NONE);
         ASSERT_EQ_DOUBLE((double)sol[0], 2.0, TEST_REAL_TOL);
         ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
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
      for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
      {
         FILE *fp = fopen(names[i], "w");
         ASSERT_NOT_NULL(fp);
         ASSERT_TRUE(fputs(contents[i], fp) >= 0);
         ASSERT_EQ(fclose(fp), 0);
      }
   }
   MPI_Barrier(MPI_COMM_WORLD);
   char       *argv[] = {"config.yml"};
   input_args *args   = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_WORLD, true, 1, argv, &args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver.pcg.max_iter, 17);
   hypredrv_InputArgsDestroy(&args);
   char *driver_argv[] = {"hypredrive", "-i", "config.yml", "-a", "--solver:pcg:max_iter",
                          "23"};
   hypredrv_InputArgsParseWithObjectName(MPI_COMM_WORLD, true, 6, driver_argv, &args,
                                         NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(args);
   ASSERT_EQ(args->solver.pcg.max_iter, 23);
   hypredrv_InputArgsDestroy(&args);
   if (!rank)
   {
      FILE *fp = fopen("empty.yml", "w");
      ASSERT_NOT_NULL(fp);
      ASSERT_EQ(fclose(fp), 0);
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
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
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
      RUN_TEST(test_InputArgsParse_general_vendor_defaults);
      RUN_TEST(test_InputArgsParseGeneral_flags);
      RUN_TEST(test_InputArgsParse_rejects_malformed_numbers);
      RUN_TEST(test_InputArgsParsePrecon_partial_variants_cleanup_and_retry);
      RUN_TEST(test_InputArgsParse_preserves_reserved_node_order);
      RUN_TEST(test_InputArgsParse_reserved_options_do_not_hide_method_errors);
      RUN_TEST(test_PreconPresets_reject_invalid_fields);
      RUN_TEST(test_Precon_real_method_bodies_preserve_scalar_values);
      RUN_TEST(test_InputArgsParseGeneral_use_millisec_sets_timer);
      RUN_TEST(test_InputArgsParseSolver_value_only);
      RUN_TEST(test_InputArgsParsePrecon_value_only);
      RUN_TEST(test_InputArgsParsePrecon_stationary_value_only);
      RUN_TEST(test_InputArgsParsePrecon_amg_relaxation_type);
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      RUN_TEST(test_InputArgsParsePrecon_schwarz_value_only);
      RUN_TEST(test_InputArgsParsePrecon_schwarz_typed_block);
      RUN_TEST(test_InputArgsParsePrecon_schwarz_spdirect);
#endif
      RUN_TEST(test_InputArgsParsePrecon_preset_value_only);
      RUN_TEST(test_InputArgsParsePrecon_preset_explicit_key);
      RUN_TEST(test_InputArgsParsePrecon_missing);
      RUN_TEST(test_InputArgsParsePrecon_variants);
      RUN_TEST(test_InputArgsParsePrecon_mgr_flat_g_relaxation_amg_defaults);
      RUN_TEST(test_InputArgsParsePrecon_mgr_flat_g_relaxation_ilu_defaults);
      RUN_TEST(test_InputArgsParsePrecon_mgr_cycle);
      RUN_TEST(test_InputArgsParsePrecon_mgr_component_reuse_blocks);
      RUN_TEST(test_InputArgsParsePrecon_mgr_component_reuse_unknown_nested_key);
      RUN_TEST(test_InputArgsParsePrecon_mgr_component_reuse_always_alias);
      RUN_TEST(test_InputArgsParsePrecon_root_sequence_variants);
      RUN_TEST(test_InputArgsParsePrecon_root_sequence_with_preset);
      RUN_TEST(test_InputArgsParse_linear_system_matrix_rhs_file_keys);
      RUN_TEST(test_InputArgsParse_scaling_enabled_rhs_l2);
      RUN_TEST(test_InputArgsParsePrecon_reuse_adaptive_with_component_sequence);
      RUN_TEST(test_InputArgsParsePrecon_reuse_frequency);
      RUN_TEST(test_InputArgsParsePrecon_reuse_linear_system_ids);
      RUN_TEST(test_InputArgsParsePrecon_reuse_per_timestep);
      RUN_TEST(test_InputArgsParsePrecon_reuse_per_timestep_with_frequency);
      RUN_TEST(test_InputArgsParsePrecon_reuse_scalar_frequency_shorthand);
      RUN_TEST(test_InputArgsParsePrecon_reuse_scalar_adaptive_shorthand);
      RUN_TEST(test_InputArgsParsePrecon_reuse_invalid_scalar_value);
      RUN_TEST(test_InputArgsParsePrecon_reuse_unknown_nested_key);
      RUN_TEST(test_InputArgsParsePrecon_reuse_linear_solver_ids_alias);
      RUN_TEST(test_InputArgsParsePrecon_reuse_adaptive_with_guards);
      RUN_TEST(test_InputArgsParsePrecon_unknown_preset_rejected);
      RUN_TEST(test_InputArgsParsePrecon_preset_missing_name_rejected);
      RUN_TEST(test_InputArgsParsePrecon_variants_two_top_level_keys_under_item_rejected);
      RUN_TEST(test_InputArgsParsePrecon_unknown_type_value_only_rejected);
      RUN_TEST(test_InputArgsParsePrecon_extra_sibling_key_rejected);
      RUN_TEST(test_YAMLtreeBuild_inconsistent_indent);
      RUN_TEST(test_YAMLtextRead_missing_file);
      RUN_TEST(test_YAMLtreeUpdate_overrides_solver_and_precon);
      RUN_TEST(test_YAMLtreeUpdate_override_value_with_yaml_suffix);
      RUN_TEST(test_InputArgsParse_inline_yaml_with_filename_suffix);
      RUN_TEST(test_InputArgsParse_driver_mode_with_config_file);
      RUN_TEST(test_InputArgsParse_null_argv0_error);
      RUN_TEST(test_InputArgsParse_file_not_found_error);
      RUN_TEST(test_InputArgsParse_legacy_mode_with_overrides);
      RUN_TEST(test_InputArgsParse_driver_mode_with_nodash_overrides);
      RUN_TEST(test_InputArgsParse_root_solver_not_shadowed_by_nested_solver);
      RUN_TEST(test_InputArgsParse_root_precon_not_shadowed_by_nested_precon);
      RUN_TEST(test_InputArgsParse_duplicate_root_solver_rejected);
      RUN_TEST(test_InputArgsParse_duplicate_root_preconditioner_rejected);
      RUN_TEST(test_InputArgsParse_duplicate_root_general_rejected);
      RUN_TEST(test_InputArgsParse_linear_system_unexpected_scalar_value);
      RUN_TEST(test_InputArgsParse_solver_section_missing_keeps_defaults);
      RUN_TEST(test_InputArgsParse_solver_empty_block_rejected);
      RUN_TEST(test_InputArgsParse_solver_two_types_rejected);
      RUN_TEST(test_InputArgsParsePrecon_root_sequence_item_empty_rejected);
      RUN_TEST(test_InputArgsParsePrecon_typed_block_empty_rejected);
      RUN_TEST(test_InputArgsParsePrecon_typed_block_two_children_rejected);
      RUN_TEST(test_InputArgsParsePrecon_variants_not_sequence_rejected);
      RUN_TEST(test_InputArgsParsePrecon_reuse_after_amg);
      RUN_TEST(test_InputArgsParse_general_statistics_level_2);
      RUN_TEST(test_InputArgsParse_lib_mode_print_config_params);
      RUN_TEST(test_InputArgsParse_invalid_yaml_file_on_disk);
      RUN_TEST(test_InputArgsParse_include_from_subdirectory);
      RUN_TEST(test_InputArgsParse_parent_relative_config_path);
      RUN_TEST(test_InputArgsParse_driver_mode_config_not_argv0_with_overrides);
      RUN_TEST(test_InputArgsParse_driver_mode_overrides_stop_at_info_flag);
      RUN_TEST(test_InputArgsParseWithObjectName_basic);
      RUN_TEST(test_InputArgsParseWithObjectName_invalid_yaml_tree);
      RUN_TEST(test_InputArgsParseWithObjectName_duplicate_solver_post_parse);
      RUN_TEST(test_InputArgsParse_general_exec_policy_mirrors_to_ls);
      RUN_TEST(test_InputArgsParse_invalid_source);
      RUN_TEST(test_InputArgsParse_rejects_missing_and_unsafe_filename);
      RUN_TEST(test_InputArgsParse_solver_value_only_fgmres_and_bicgstab);
      RUN_TEST(test_InputArgsParsePrecon_amg_typed_sequence_variants);
      RUN_TEST(test_InputArgsParsePrecon_root_sequence_unknown_type_rejected);
      RUN_TEST(test_InputArgsParse_driver_mode_missing_config_file);
      RUN_TEST(test_InputArgsParsePrecon_root_sequence_preset_invalid_rejected);
      RUN_TEST(test_InputArgsParse_file_include_target_missing);
      RUN_TEST(test_Scaling_error_paths_without_system_objects);
      RUN_TEST(test_PreconPreset_user_registered_two_types_rejected);
      RUN_TEST(test_PreconPreset_user_registered_unknown_type_rejected);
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
