#include <math.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HYPRE.h"
#include "_hypre_parcsr_ls.h"
#include "_hypre_utilities.h"
#include "internal/amg.h"
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/fsai.h"
#include "internal/gen_macros.h"
#include "internal/ilu.h"
#include "internal/mgr.h"
#include "internal/mgr_internal.h"
#include "internal/precision.h"
#include "internal/precon.h"
#include "internal/solver.h"
#include "internal/yaml.h"
#include "logging.h"
#include "test_helpers.h"
#include "test_ij_helpers.h"

typedef struct
{
   const char *key;
   const char *value;
} kv_pair;

/* Invalid preconditioner enum for checking method validation at creation. */
static const precon_t PRECON_INVALID = (precon_t)9999;

static YAMLnode *
add_child(YAMLnode *parent, const char *key, const char *val, int level)
{
   YAMLnode *child = hypredrv_YAMLnodeCreate(key, val, level);
   hypredrv_YAMLnodeAddChild(parent, child);
   return child;
}

static void
parse_reuse_yaml(const char *yaml_text, PreconReuse_args *args, YAMLtree **out_tree)
{
   YAMLtree *tree = NULL;
   hypredrv_PreconReuseSetDefaultArgs(args);
   hypredrv_ErrorCodeResetAll();
   hypredrv_YAMLtreeBuild(2, yaml_text, &tree);
   ASSERT_NOT_NULL(tree);
   ASSERT_NOT_NULL(tree->root);
   ASSERT_NOT_NULL(tree->root->children);
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(args, tree->root->children);
   if (out_tree)
   {
      *out_tree = tree;
   }
   else
   {
      hypredrv_YAMLtreeDestroy(&tree);
   }
}

static PreconReuseObservation
make_reuse_observation(int system_index, int timestep_index, int iters, double setup_time,
                       double solve_time)
{
   PreconReuseObservation obs;
   memset(&obs, 0, sizeof(obs));
   obs.system_index    = system_index;
   obs.timestep_index  = timestep_index;
   obs.iters           = iters;
   obs.solve_succeeded = 1;
   obs.setup_time      = setup_time;
   obs.solve_time      = solve_time;
   for (int level = 0; level < STATS_MAX_LEVELS; level++)
   {
      obs.level_ids[level] = -1;
   }
   return obs;
}

static void
seed_post_bootstrap_state(PreconReuseState *state, int baseline_iters, double setup_time,
                          double solve_time)
{
   ASSERT_NOT_NULL(state);
   for (int i = 0; i < 3; i++)
   {
      PreconReuseObservation obs =
         make_reuse_observation(i, 0, baseline_iters, setup_time, solve_time);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
   }
}

static PreconReuseScoreComponent_args *
init_single_component_adaptive(PreconReuse_args *args, const char *name,
                               PreconReuseMetric metric, PreconReuseMeanKind mean_kind,
                               PreconReuseTransformKind transform_kind, double target,
                               double scale)
{
   hypredrv_PreconReuseSetDefaultArgs(args);
   args->enabled                    = 1;
   args->policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args->guards.min_history_points  = 1;
   args->adaptive.rebuild_threshold = 0.5;
   args->adaptive.num_components    = 1;
   args->adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args->adaptive.components);
   PreconReuseScoreComponent_args *c = &args->adaptive.components[0];
   snprintf(c->name, sizeof(c->name), "%s", name);
   c->enabled                       = 1;
   c->metric                        = metric;
   c->weight                        = 1.0;
   c->direction                     = PRECON_REUSE_DIRECTION_ABOVE;
   c->target                        = target;
   c->scale                         = scale;
   c->mean.kind                     = mean_kind;
   c->transform.kind                = transform_kind;
   c->transform.baseline            = PRECON_REUSE_BASELINE_REBUILD;
   c->transform.amortization_window = 10;
   c->history.source                = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   c->history.level                 = -1;
   c->history.max_points            = 2;
   c->history.reduction             = PRECON_REUSE_REDUCTION_NONE;
   return c;
}

static void
precon_test_set_static_mgr_component_reuse(MGRComponentReuse_args *reuse, int frequency)
{
   ASSERT_NOT_NULL(reuse);
   memset(reuse, 0, sizeof(*reuse));
   hypredrv_PreconReuseSetDefaultArgs(&reuse->args);
   reuse->present        = 1;
   reuse->args.enabled   = 1;
   reuse->args.policy    = PRECON_REUSE_POLICY_STATIC;
   reuse->args.frequency = frequency;
}

static HYPRE_IJMatrix
precon_test_ij_matrix_diag(HYPRE_Int n, double diag)
{
   HYPRE_IJMatrix mat = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, n - 1, 0, n - 1, &mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(mat), 0);
   for (HYPRE_Int i = 0; i < n; i++)
   {
      HYPRE_Int     ncols = 1;
      HYPRE_BigInt  row   = (HYPRE_BigInt)i;
      HYPRE_Complex value = diag;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(mat, 1, &ncols, &row, &row, &value), 0);
   }
   ASSERT_EQ(HYPRE_IJMatrixAssemble(mat), 0);
   return mat;
}

static HYPRE_IJMatrix
precon_test_ij_matrix_2x2(void)
{
   HYPRE_IJMatrix mat = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 1, 0, 1, &mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(mat), 0);
   HYPRE_Int     ncols[2]  = {2, 2};
   HYPRE_BigInt  rows[2]   = {0, 1};
   HYPRE_BigInt  cols[4]   = {0, 1, 0, 1};
   HYPRE_Complex values[4] = {4.0, 1.0, 1.0, 3.0};
   ASSERT_EQ(HYPRE_IJMatrixSetValues(mat, 2, ncols, rows, cols, values), 0);
   ASSERT_EQ(HYPRE_IJMatrixAssemble(mat), 0);
   return mat;
}

static HYPRE_IJMatrix
precon_test_ij_matrix_4x4(void)
{
   HYPRE_IJMatrix mat = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 3, 0, 3, &mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(mat), 0);
   HYPRE_Int     ncols[4]   = {4, 4, 4, 4};
   HYPRE_BigInt  rows[4]    = {0, 1, 2, 3};
   HYPRE_BigInt  cols[16]   = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
   HYPRE_Complex values[16] = {4.0, 1.0, 1.0, 1.0, 1.0, 4.0, 1.0, 1.0,
                               1.0, 1.0, 4.0, 1.0, 1.0, 1.0, 1.0, 4.0};
   ASSERT_EQ(HYPRE_IJMatrixSetValues(mat, 4, ncols, rows, cols, values), 0);
   ASSERT_EQ(HYPRE_IJMatrixAssemble(mat), 0);
   return mat;
}

static HYPRE_IJVector
precon_test_ij_vector_2(double value0, double value1)
{
   HYPRE_IJVector vec = NULL;
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 1, &vec), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(vec, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize(vec), 0);
   HYPRE_BigInt  indices[2] = {0, 1};
   HYPRE_Complex values[2]  = {value0, value1};
   ASSERT_EQ(HYPRE_IJVectorSetValues(vec, 2, indices, values), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(vec), 0);
   return vec;
}

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
static HYPRE_IJVector
precon_test_ij_multivector_comm(MPI_Comm comm, HYPRE_Int num_entries,
                                HYPRE_Int num_components, const HYPRE_Complex *values)
{
   HYPRE_IJVector vec  = NULL;
   int            rank = 0;
   MPI_Comm_rank(comm, &rank);
   HYPRE_BigInt jlower = (HYPRE_BigInt)rank * num_entries;
   ASSERT_EQ(HYPRE_IJVectorCreate(comm, jlower, jlower + num_entries - 1, &vec), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(vec, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorSetNumComponents(vec, num_components), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize_v2(vec, HYPRE_MEMORY_HOST), 0);

   HYPRE_BigInt *indices = malloc((size_t)num_entries * sizeof(*indices));
   ASSERT_NOT_NULL(indices);
   for (HYPRE_Int i = 0; i < num_entries; i++) indices[i] = jlower + i;
   for (HYPRE_Int c = 0; c < num_components; c++)
   {
      ASSERT_EQ(HYPRE_IJVectorSetComponent(vec, c), 0);
      ASSERT_EQ(HYPRE_IJVectorSetValues(vec, num_entries, indices,
                                        values + ((size_t)c * (size_t)num_entries)),
                0);
   }
   ASSERT_EQ(HYPRE_IJVectorAssemble(vec), 0);
   free(indices);
   return vec;
}

static HYPRE_IJVector
precon_test_ij_multivector(HYPRE_Int num_entries, HYPRE_Int num_components,
                           const HYPRE_Complex *values)
{
   return precon_test_ij_multivector_comm(MPI_COMM_SELF, num_entries, num_components,
                                          values);
}

static void
assert_amg_rbm_values(const AMG_args *args, HYPRE_Int local_size,
                      const HYPRE_Complex expected[3][4])
{
   ASSERT_EQ(args->num_rbms, 3);
   for (HYPRE_Int mode = 0; mode < 3; mode++)
   {
      ASSERT_NOT_NULL(args->rbms[mode]);
      hypre_Vector *local = hypre_ParVectorLocalVector(args->rbms[mode]);
      ASSERT_NOT_NULL(local);
      ASSERT_EQ(hypre_VectorSize(local), local_size);
      HYPRE_Complex *data = hypre_VectorData(local);
      ASSERT_NOT_NULL(data);
      for (HYPRE_Int i = 0; i < local_size; i++)
         ASSERT_TRUE(data[i] == expected[mode][i]);
   }
}
#endif

/*-----------------------------------------------------------------------------
 * 1. Precon schema, defaults, and method args dispatch
 *-----------------------------------------------------------------------------*/

static void
test_precon_schema_defaults_and_method_args(void)
{
   StrArray keys = hypredrv_PreconGetValidKeys();
   ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, "amg"));
   ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, "mgr"));
   ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, "ilu"));
   ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, "fsai"));
   ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, "ams"));
   ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, "ads"));
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, "schwarz"));
#endif
   ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, "reuse"));

   StrIntMapArray map = hypredrv_PreconGetValidTypeIntMap();
   ASSERT_MAP_VALUE(map, "none", PRECON_NONE);
   ASSERT_MAP_VALUE(map, "amg", PRECON_BOOMERAMG);
   ASSERT_MAP_VALUE(map, "jacobi", PRECON_BOOMERAMG);
   ASSERT_MAP_VALUE(map, "gauss-seidel", PRECON_BOOMERAMG);
   ASSERT_MAP_VALUE(map, "mgr", PRECON_MGR);
   ASSERT_MAP_VALUE(map, "ams", PRECON_AMS);
   ASSERT_MAP_VALUE(map, "ads", PRECON_ADS);
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   ASSERT_MAP_VALUE(map, "schwarz", PRECON_SCHWARZ);
#endif

   precon_args args;

   /* Set method args, empty body defaults, and unknown key rejection */
   {
      YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
      YAMLnode *amg_node = add_child(parent, "amg", "", 1);
      add_child(amg_node, "max_iter", "5", 2);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetMethodArgs(PRECON_BOOMERAMG, &args, amg_node);
      ASSERT_EQ(amg_node->valid, YAML_NODE_VALID);
      ASSERT_EQ(args.method, PRECON_BOOMERAMG);
      ASSERT_EQ(args.amg.max_iter, 5);
      hypredrv_YAMLnodeDestroy(parent);
   }
   {
      YAMLnode *body = hypredrv_YAMLnodeCreate("amg", "", 0);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetMethodArgs(PRECON_BOOMERAMG, &args, body);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.amg.max_iter, 1);
      ASSERT_EQ(body->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(body);
   }
   {
      YAMLnode *parent       = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
      YAMLnode *unknown_node = add_child(parent, "unknown", "value", 1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetMethodArgs(PRECON_BOOMERAMG, &args, unknown_node);
      ASSERT_EQ(unknown_node->valid, YAML_NODE_INVALID_KEY);
      hypredrv_YAMLnodeDestroy(parent);
   }

   /* MGR coarsest_level flat spdirect/ILU and nested ILU */
   {
      const struct
      {
         const char *val;
         HYPRE_Int   expected_type;
      } flat_cases[] = {{"spdirect", 29}, {"ilu", 32}};
      for (size_t i = 0; i < sizeof(flat_cases) / sizeof(flat_cases[0]); i++)
      {
         hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args.mgr);
         YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
         YAMLnode *mgr_node = add_child(parent, "mgr", "", 1);
         add_child(mgr_node, "coarsest_level", flat_cases[i].val, 2);
         hypredrv_ErrorCodeResetAll();
         hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);
         ASSERT_EQ(args.mgr.coarsest_level.type, flat_cases[i].expected_type);
         hypredrv_YAMLnodeDestroy(parent);
      }

      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args.mgr);
      YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
      YAMLnode *mgr_node = add_child(parent, "mgr", "", 1);
      YAMLnode *cls_node = add_child(mgr_node, "coarsest_level", "", 2);
      YAMLnode *ilu_node = add_child(cls_node, "ilu", "", 3);
      add_child(ilu_node, "type", "bj-ilut", 4);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);
      ASSERT_EQ(args.mgr.coarsest_level.type, 32);
      ASSERT_EQ(args.mgr.coarsest_level.ilu.type, 1);
      hypredrv_YAMLnodeDestroy(parent);
   }

   /* MGR pcd coarsest level, with BoomerAMG or a nested Krylov solver for Ap */
   for (int nested = 0; nested < 2; nested++)
   {
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args.mgr);
      YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
      YAMLnode *mgr_node = add_child(parent, "mgr", "", 1);
      YAMLnode *cls_node = add_child(mgr_node, "coarsest_level", "", 2);
      YAMLnode *pcd_node = add_child(cls_node, "pcd", "", 3);
      add_child(pcd_node, "apply_order", "1", 4);
      add_child(pcd_node, "mass_inv_type", "diagonal", 4);
      add_child(pcd_node, "reuse_ap", "on", 4);
      YAMLnode *ap_node = add_child(pcd_node, nested ? "pcg" : "amg", "", 4);
      add_child(ap_node, "max_iter", "7", 5);
      if (nested)
      {
         YAMLnode *mass_node = add_child(pcd_node, "mass_solver", "", 4);
         add_child(add_child(mass_node, "pcg", "", 5), "max_iter", "3", 6);
      }
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.mgr.coarsest_level.type, MGR_SOLVER_TYPE_PCD);
      const MGRPCD_args *pcd = &args.mgr.coarsest_level.pcd;
      ASSERT_EQ(pcd->apply_order, 1);
      ASSERT_EQ(pcd->mass_inv_type, 1);
      ASSERT_EQ(pcd->schur_sign, -1);
      ASSERT_EQ(pcd->reuse_ap, 1);
      ASSERT_EQ(pcd->krylov != NULL, nested);
      ASSERT_EQ(pcd->mass_solver != NULL, nested);
      if (nested) ASSERT_EQ(pcd->mass_solver->solver.max_iter, 3);
      if (!nested) ASSERT_EQ(pcd->amg.max_iter, 7);
      ASSERT_TRUE(hypredrv_MGRUsesPCD(&args.mgr));
      hypredrv_PreconArgsDestroyOwnedConfig(&args);
      hypredrv_YAMLnodeDestroy(parent);
   }

   /* The PCD mass solver is exactly one nested solver */
   for (int bad = 0; bad < 3; bad++)
   {
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args.mgr);
      YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
      YAMLnode *mgr_node = add_child(parent, "mgr", "", 1);
      YAMLnode *cls_node = add_child(mgr_node, "coarsest_level", "", 2);
      YAMLnode *pcd_node = add_child(cls_node, "pcd", "", 3);
      YAMLnode *bad_node = add_child(pcd_node, "mass_solver", bad ? "" : "lumped", 4);
      if (bad) add_child(add_child(bad_node, "pcg", "", 5), "max_iter", "3", 6);
      if (bad == 1) add_child(add_child(bad_node, "gmres", "", 5), "max_iter", "3", 6);
      if (bad == 2) bad_node->children->key[0] = 'x';
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(args.mgr.coarsest_level.pcd.mass_solver);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconArgsDestroyOwnedConfig(&args);
      hypredrv_YAMLnodeDestroy(parent);
   }

   /* MGR ads F-relaxation, as a flat value or with the ADS options */
   for (int flat = 0; flat < 2; flat++)
   {
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args.mgr);
      YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
      YAMLnode *mgr_node = add_child(parent, "mgr", "", 1);
      YAMLnode *lvl_node = add_child(add_child(mgr_node, "level", "", 2), "0", "", 3);
      YAMLnode *frl_node = add_child(lvl_node, "f_relaxation", flat ? "ads" : "", 4);
      if (!flat) add_child(add_child(frl_node, "ads", "", 5), "cycle_type", "14", 6);
      add_child(mgr_node, "coarsest_level", "amg", 2);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.mgr.level[0].f_relaxation.type, MGR_SOLVER_TYPE_ADS);
      ASSERT_EQ(args.mgr.level[0].f_relaxation.ads.cycle_type, flat ? 1 : 14);
      ASSERT_TRUE(hypredrv_MGRUsesADS(&args.mgr));
      hypredrv_YAMLnodeDestroy(parent);
   }

   /* Nested MGR arguments come from malloc: the defaults clear borrowed operators */
   {
      MGR_args *mgr = (MGR_args *)malloc(sizeof(*mgr));
      ASSERT_NOT_NULL(mgr);
      memset(mgr, 0xff, sizeof(*mgr));
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, mgr);
      ASSERT_TRUE(!mgr->aux_grad && !mgr->aux_curl && !mgr->pcd_ops && !mgr->pcd_ap);
      for (int i = 0; i < 3; i++) ASSERT_TRUE(!mgr->aux_coord[i] && !mgr->pcd_copy[i]);
      free(mgr);
   }

   /* PreconArgsSetDefaultsForMethod across all methods including NULL and invalid */
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, NULL);
   memset(&args, 0, sizeof(args));
   const precon_t all_methods[] = {PRECON_BOOMERAMG, PRECON_MGR,   PRECON_ILU,
                                   PRECON_FSAI,      PRECON_AMS,   PRECON_ADS,
                                   PRECON_NONE,      (precon_t)999};
   for (size_t i = 0; i < sizeof(all_methods) / sizeof(all_methods[0]); i++)
   {
      hypredrv_PreconArgsSetDefaultsForMethod(all_methods[i], &args);
   }
}

/*-----------------------------------------------------------------------------
 * 2-6. PreconReuse YAML parsing, validation, static & adaptive policy tests
 *-----------------------------------------------------------------------------*/

static void
test_precon_reuse_yaml_parsing(void)
{
   PreconReuse_args args;

   /* Adaptive type with full guards & custom component */
   parse_reuse_yaml("reuse:\n"
                    "  enabled: yes\n"
                    "  type: adaptive\n"
                    "  guards:\n"
                    "    min_reuse_solves: 1\n"
                    "    max_reuse_solves: 7\n"
                    "    min_history_points: 2\n"
                    "    bad_decisions_to_rebuild: 3\n"
                    "    max_iteration_ratio: 2.25\n"
                    "    max_solve_time_ratio: 1.75\n"
                    "    rebuild_on_new_timestep: yes\n"
                    "    rebuild_on_solver_failure: no\n"
                    "  adaptive:\n"
                    "    rebuild_threshold: 0.75\n"
                    "    components:\n"
                    "      - name: iters-rms\n"
                    "        metric: iterations\n"
                    "        weight: 2.0\n"
                    "        target: 1.5\n"
                    "        scale: 0.25\n"
                    "        mean:\n"
                    "          kind: rms\n"
                    "        transform:\n"
                    "          kind: ratio_to_baseline\n"
                    "          baseline: rebuild\n"
                    "        history:\n"
                    "          source: active_level\n"
                    "          level: 0\n"
                    "          max_points: 3\n",
                    &args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_EQ(args.guards.min_reuse_solves, 1);
   ASSERT_EQ(args.guards.max_reuse_solves, 7);
   ASSERT_EQ(args.guards.min_history_points, 2);
   ASSERT_EQ(args.guards.bad_decisions_to_rebuild, 3);
   ASSERT_EQ_DOUBLE(args.guards.max_iteration_ratio, 2.25, 1e-12);
   ASSERT_EQ_DOUBLE(args.guards.max_solve_time_ratio, 1.75, 1e-12);
   ASSERT_EQ(args.guards.rebuild_on_new_timestep, 1);
   ASSERT_EQ(args.guards.rebuild_on_solver_failure, 0);
   ASSERT_EQ_DOUBLE(args.adaptive.rebuild_threshold, 0.75, 1e-12);
   ASSERT_EQ_SIZE(args.adaptive.num_components, 1);
   ASSERT_STREQ(args.adaptive.components[0].name, "iters-rms");
   ASSERT_EQ(args.adaptive.components[0].metric, PRECON_REUSE_METRIC_ITERATIONS);
   ASSERT_EQ(args.adaptive.components[0].mean.kind, PRECON_REUSE_MEAN_RMS);
   ASSERT_EQ(args.adaptive.components[0].history.source,
             PRECON_REUSE_HISTORY_ACTIVE_LEVEL);
   ASSERT_EQ(args.adaptive.components[0].history.max_points, 3);
   hypredrv_PreconReuseDestroyArgs(&args);

   /* Scalar "adaptive" and explicit type: adaptive share identical default components */
   PreconReuse_args scalar_args, explicit_args;
   parse_reuse_yaml("reuse: adaptive\n", &scalar_args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   parse_reuse_yaml("reuse:\n  enabled: on\n  type: adaptive\n", &explicit_args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(scalar_args.enabled, explicit_args.enabled);
   ASSERT_EQ(scalar_args.policy, PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_EQ(scalar_args.guards.min_history_points, 3);
   ASSERT_EQ(scalar_args.guards.bad_decisions_to_rebuild, 2);
   ASSERT_EQ_DOUBLE(scalar_args.guards.max_iteration_ratio, 3.0, 1e-12);
   ASSERT_EQ_SIZE(scalar_args.adaptive.num_components, 2);
   ASSERT_EQ_SIZE(explicit_args.adaptive.num_components, 2);
   ASSERT_STREQ(scalar_args.adaptive.components[0].name, "efficiency");
   ASSERT_STREQ(scalar_args.adaptive.components[1].name, "stability");
   for (size_t i = 0; i < scalar_args.adaptive.num_components; i++)
   {
      const PreconReuseScoreComponent_args *l = &scalar_args.adaptive.components[i];
      const PreconReuseScoreComponent_args *r = &explicit_args.adaptive.components[i];
      ASSERT_STREQ(l->name, r->name);
      ASSERT_EQ(l->metric, r->metric);
      ASSERT_EQ(l->mean.kind, r->mean.kind);
      ASSERT_EQ(l->transform.kind, r->transform.kind);
      ASSERT_EQ(l->history.source, r->history.source);
   }
   hypredrv_PreconReuseDestroyArgs(&scalar_args);
   hypredrv_PreconReuseDestroyArgs(&explicit_args);

   /* Disabled hard guards (-1) */
   parse_reuse_yaml(
      "reuse:\n  enabled: yes\n  type: adaptive\n"
      "  guards:\n    max_iteration_ratio: -1\n    max_solve_time_ratio: -1\n",
      &args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_DOUBLE(args.guards.max_iteration_ratio, -1.0, 1e-12);
   ASSERT_EQ_DOUBLE(args.guards.max_solve_time_ratio, -1.0, 1e-12);
   hypredrv_PreconReuseDestroyArgs(&args);

   /* rebuild_on_new_level block sequence & inline array */
   parse_reuse_yaml("reuse:\n  enabled: yes\n  type: adaptive\n"
                    "  guards:\n    rebuild_on_new_level:\n      - 0\n      - 2\n",
                    &args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(args.guards.rebuild_on_new_level);
   ASSERT_EQ_SIZE(args.guards.rebuild_on_new_level->size, 2);
   ASSERT_EQ(args.guards.rebuild_on_new_level->data[0], 0);
   ASSERT_EQ(args.guards.rebuild_on_new_level->data[1], 2);
   hypredrv_PreconReuseDestroyArgs(&args);

   parse_reuse_yaml("reuse:\n  enabled: yes\n  type: adaptive\n"
                    "  guards:\n    rebuild_on_new_level: [0, 1]\n",
                    &args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_SIZE(args.guards.rebuild_on_new_level->size, 2);
   hypredrv_PreconReuseDestroyArgs(&args);

   /* Adaptive inferred from adaptive block & type: adaptive without components */
   parse_reuse_yaml("reuse:\n  adaptive:\n    rebuild_threshold: 1.25\n", &args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ_DOUBLE(args.adaptive.rebuild_threshold, 1.25, 1e-12);
   ASSERT_EQ_SIZE(args.adaptive.num_components, 2);
   hypredrv_PreconReuseDestroyArgs(&args);

   parse_reuse_yaml("reuse:\n  type: adaptive\n  adaptive:\n    rebuild_threshold: 2.5\n",
                    &args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_DOUBLE(args.adaptive.rebuild_threshold, 2.5, 1e-12);
   ASSERT_EQ_SIZE(args.adaptive.num_components, 2);
   hypredrv_PreconReuseDestroyArgs(&args);

   /* Static shorthands: frequency, scalar always, type: always, linear_solver_ids alias
    */
   parse_reuse_yaml("reuse: 2\n", &args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_STATIC);
   ASSERT_EQ(args.frequency, 2);
   hypredrv_PreconReuseDestroyArgs(&args);

   const char *always_forms[] = {"reuse: always\n", "reuse:\n  type: always\n"};
   for (size_t i = 0; i < sizeof(always_forms) / sizeof(always_forms[0]); i++)
   {
      parse_reuse_yaml(always_forms[i], &args, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.enabled, 1);
      ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_STATIC);
      ASSERT_EQ(args.frequency, 0);
      ASSERT_NOT_NULL(args.linear_system_ids);
      ASSERT_EQ_SIZE(args.linear_system_ids->size, 1);
      ASSERT_EQ(args.linear_system_ids->data[0], 0);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   parse_reuse_yaml("reuse:\n  enabled: yes\n  linear_solver_ids: [0, 2]\n", &args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(args.linear_system_ids);
   ASSERT_EQ_SIZE(args.linear_system_ids->size, 2);
   ASSERT_EQ(args.linear_system_ids->data[1], 2);
   hypredrv_PreconReuseDestroyArgs(&args);

   /* enabled: off clears static fields */
   parse_reuse_yaml("reuse:\n  enabled: off\n  frequency: 5\n  per_timestep: on\n", &args,
                    NULL);
   ASSERT_EQ(args.enabled, 0);
   ASSERT_EQ(args.frequency, 0);
   ASSERT_EQ(args.per_timestep, 0);
   ASSERT_NULL(args.linear_system_ids);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_precon_reuse_yaml_validation_errors(void)
{
   static const struct
   {
      const char *yaml;
      uint32_t    expected_err;
   } err_cases[] = {
      {"reuse: not-a-number-or-policy\n", ERROR_INVALID_VAL},
      {"reuse:\n  always: yes\n", ERROR_INVALID_KEY},
      {"reuse:\n  not_a_valid_reuse_key: 1\n", ERROR_INVALID_KEY},
      {"reuse:\n  enabled: yes\n  type: static\n  adaptive:\n    rebuild_threshold: "
       "1.0\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  frequency: 2\n  adaptive:\n    rebuild_threshold: "
       "1.0\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: static\n  linear_system_ids: [0]\n  frequency: "
       "1\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  guards:\n    rebuild_on_new_level: "
       "[99]\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  guards:\n    min_reuse_solves: -1\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  guards:\n    "
       "bad_decisions_to_rebuild: 0\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  guards:\n    "
       "rebuild_on_new_timestep: maybe\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  guards:\n    bogus_guard: 1\n",
       ERROR_INVALID_KEY},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  guards:\n    rebuild_on_new_level:\n "
       "     - level: not-int\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    unknown_adaptive_key: "
       "1\n",
       ERROR_INVALID_KEY},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "weight: -1.0\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "metric: not-a-metric\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "enabled: maybe\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "scale: 0\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "not_a_component_key: 1\n",
       ERROR_INVALID_KEY},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "mean: not-a-mean-kind\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "mean:\n          kind: power\n          power: not-a-double\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "mean:\n          kind: arithmetic\n          bogus_child: 1\n",
       ERROR_INVALID_KEY},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "transform: not-a-transform\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "transform:\n          kind: raw\n          baseline: not-a-baseline\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "transform:\n          kind: raw\n          amortization_window: 0\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "metric: solve_overhead_vs_setup\n        transform:\n          kind: raw\n       "
       "   amortization_window: 0\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "transform:\n          kind: raw\n          extra_key: 1\n",
       ERROR_INVALID_KEY},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "history:\n          source: not-a-source\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "history:\n          source: active_level\n          level: -2\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "history:\n          source: linear_solves\n          max_points: 0\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "history:\n          source: linear_solves\n          reduction: "
       "not-a-reduction\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  enabled: yes\n  type: adaptive\n  adaptive:\n    components:\n      - "
       "history:\n          source: linear_solves\n          typo_key: 1\n",
       ERROR_INVALID_KEY},
      {"reuse:\n  enabled: no\n  type: always\n", ERROR_INVALID_VAL},
      {"reuse:\n  type: always\n  frequency: 2\n", ERROR_INVALID_VAL},
      {"reuse:\n  type: always\n  linear_system_ids: [0]\n", ERROR_INVALID_VAL},
      {"reuse:\n  type: adaptive\n  frequency: 2\n", ERROR_INVALID_VAL},
      {"reuse:\n  type: adaptive\n  linear_system_ids: [0]\n", ERROR_INVALID_VAL},
      {"reuse:\n  type: adaptive\n  per_timestep: on\n", ERROR_INVALID_VAL},
      {"reuse:\n  linear_system_ids: [0]\n  per_timestep: on\n", ERROR_INVALID_VAL},
      {"reuse:\n  type: static\n  adaptive:\n    positive_floor: 1.0\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  type: sometimes\n", ERROR_INVALID_VAL},
      {"reuse:\n  linear_system_ids: [a, b]\n", ERROR_INVALID_VAL},
      {"reuse:\n  type: adaptive\n  guards:\n    rebuild_on_new_level: junk\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  type: adaptive\n  guards:\n    rebuild_on_new_level:\n      - 0\n"
       "      - 99\n",
       ERROR_INVALID_VAL},
      {"reuse:\n  type: adaptive\n  guards:\n    max_iteration_ratio: 0.0\n",
       ERROR_INVALID_VAL},
   };
   hypredrv_PreconReuseSetArgsFromYAML(NULL, NULL);

   /* Accepted forms next to the rejected ones. */
   static const char *valid[] = {
      "reuse:\n  type: always\n",
      "reuse:\n  type: adaptive\n  guards:\n    rebuild_on_new_level: [0, 1]\n",
      "reuse:\n  type: adaptive\n  guards:\n    rebuild_on_new_level:\n      - 0\n"
      "      - level: 1\n    max_iteration_ratio: -1.0\n",
      "reuse:\n  type: adaptive\n  adaptive:\n    components:\n      - mean: rms\n"
      "        transform: raw\n",
      "reuse:\n  enabled: no\n  frequency: 3\n"};
   for (size_t i = 0; i < sizeof(valid) / sizeof(valid[0]); i++)
   {
      PreconReuse_args args;
      parse_reuse_yaml(valid[i], &args, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      if (i == 0) ASSERT_EQ(args.linear_system_ids->data[0], 0);
      if (i == 1 || i == 2) ASSERT_EQ(args.guards.rebuild_on_new_level->size, 2);
      if (i == 3)
      {
         ASSERT_EQ(args.adaptive.components[0].mean.kind, PRECON_REUSE_MEAN_RMS);
         ASSERT_EQ(args.adaptive.components[0].transform.kind,
                   PRECON_REUSE_TRANSFORM_RAW);
      }
      if (i == 4) ASSERT_EQ(args.frequency, 0);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   for (size_t i = 0; i < sizeof(err_cases) / sizeof(err_cases[0]); i++)
   {
      PreconReuse_args args;
      parse_reuse_yaml(err_cases[i].yaml, &args, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & err_cases[i].expected_err);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_ErrorCodeResetAll();
   }
}

static void
test_precon_reuse_static_and_lifecycle(void)
{
   /* Null no-ops and StateCreate/ShouldRebuild argument checks */
   hypredrv_PreconReuseSetDefaultArgs(NULL);
   hypredrv_PreconReuseDestroyArgs(NULL);
   hypredrv_PreconReuseStateDestroy(NULL);
   hypredrv_PreconReuseStateRecordObservation(NULL, NULL);

   hypredrv_ErrorStateReset();
   ASSERT_NULL(hypredrv_PreconReuseStateCreate(NULL, NULL, NULL));
   ASSERT_EQ(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();

   PreconReuseDecision decision;
   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(NULL, 0, &decision));
   ASSERT_EQ(decision.should_rebuild, 1);
   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(NULL, 0, NULL));
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(NULL, 1, &decision), 1);

   PreconReuse_args  args;
   PreconReuseState *state = NULL;
   hypredrv_PreconReuseSetDefaultArgs(&args);
   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 0, NULL));
   hypredrv_PreconReuseStateDestroy(&state);
   ASSERT_NULL(state);

   /* Static disabled always rebuilds */
   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled   = 0;
   args.policy    = PRECON_REUSE_POLICY_STATIC;
   args.frequency = 5;
   state          = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 7, &decision), 1);
   hypredrv_PreconReuseStateDestroy(&state);

   /* Static frequency and linear_system_ids */
   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled   = 1;
   args.policy    = PRECON_REUSE_POLICY_STATIC;
   args.frequency = 2;
   state          = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 5, &decision), 0);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 6, &decision), 1);
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){1, 3}, &args.linear_system_ids);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 2, &decision), 0);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 1, &decision), 1);
   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);

   /* Static per_timestep: with starts, missing context, and embedded stats */
   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled      = 1;
   args.policy       = PRECON_REUSE_POLICY_STATIC;
   args.per_timestep = 1;
   args.frequency    = 2;
   IntArray *starts  = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 10}, &starts);
   state = hypredrv_PreconReuseStateCreate(&args, starts, NULL);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 10, &decision), 0);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 0, &decision), 1);
   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_IntArrayDestroy(&starts);

   args.frequency = 1;
   state          = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 5, &decision), 0);
   hypredrv_PreconReuseStateDestroy(&state);

   Stats *stats = hypredrv_StatsCreate();
   stats->level_active |= (1u << 0);
   stats->level_system_start[0] = 5;
   stats->level_current_id[0]   = 2;
   state                        = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 5, &decision), 1);
   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_StatsDestroy(&stats);

   /* Adaptive initial build when next_ls_id <= 0 */
   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled = 1;
   args.policy  = PRECON_REUSE_POLICY_ADAPTIVE;
   state        = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 0, &decision), 1);
   ASSERT_NOT_NULL(strstr(decision.summary, "initial build"));
   hypredrv_PreconReuseStateDestroy(&state);
}

static void
test_precon_reuse_adaptive_guards_and_scopes(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   /* 1. Bootstrap defers scoring */
   {
      init_single_component_adaptive(&args, "bootstrap", PRECON_REUSE_METRIC_ITERATIONS,
                                     PRECON_REUSE_MEAN_ARITHMETIC,
                                     PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, 1.5, 0.25);
      args.adaptive.rebuild_threshold = 0.0;
      state                      = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      PreconReuseObservation obs = make_reuse_observation(0, 0, 10, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      obs.system_index = 1;
      obs.iters        = 50;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 2, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "mode=bootstrap"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   /* 2. Bad decision streak + duplicate ls_id skips streak increment */
   {
      PreconReuseScoreComponent_args *c = init_single_component_adaptive(
         &args, "iters-streak", PRECON_REUSE_METRIC_ITERATIONS,
         PRECON_REUSE_MEAN_ARITHMETIC, PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, 1.5,
         0.25);
      args.guards.bad_decisions_to_rebuild = 2;
      c->history.max_points                = 1;
      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "status=hold"));
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      obs.system_index = 4;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "status=rebuild"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   /* 3. min_reuse_solves and max_reuse_solves guards */
   {
      init_single_component_adaptive(&args, "iters-arith", PRECON_REUSE_METRIC_ITERATIONS,
                                     PRECON_REUSE_MEAN_ARITHMETIC,
                                     PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, 1.5, 0.5);
      args.guards.min_reuse_solves = 4;
      state                        = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 3, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "min_reuse_solves"));
      PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_EQ(decision.age, 4);
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.max_reuse_solves    = 4;
      args.adaptive.rebuild_threshold = 100.0;
      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      seed_post_bootstrap_state(state, 5, 1.0, 1.0);
      obs = make_reuse_observation(3, 0, 5, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "max_reuse_solves"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   /* 4. Hard guards: default/explicit max_iteration_ratio, max_solve_time_ratio,
    *    new_timestep, solver_failure, new_level */
   {
      parse_reuse_yaml("reuse: adaptive\n", &args, NULL);
      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      PreconReuseObservation obs = make_reuse_observation(3, 0, 31, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "max_iteration_ratio"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                     = 1;
      args.policy                      = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.max_solve_time_ratio = 2.0;
      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      obs = make_reuse_observation(3, 0, 10, 1.0, 2.5);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "max_solve_time_ratio"));
      hypredrv_PreconReuseStateDestroy(&state);

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                        = 1;
      args.policy                         = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.rebuild_on_new_timestep = 1;
      IntArray *ts                        = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 3}, &ts);
      state = hypredrv_PreconReuseStateCreate(&args, ts, NULL);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 3, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "new_timestep"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_IntArrayDestroy(&ts);

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                          = 1;
      args.policy                           = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.rebuild_on_solver_failure = 1;
      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      obs                 = make_reuse_observation(3, 0, 0, 1.0, 1.0);
      obs.solve_succeeded = 0;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "solver_failure"));
      hypredrv_PreconReuseStateDestroy(&state);

      Stats *stats = hypredrv_StatsCreate();
      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.adaptive.rebuild_threshold = 100.0;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, (int[]){0},
                             &args.guards.rebuild_on_new_level);
      stats->level_active |= (1 << 0);
      stats->level_current_id[0] = 4;
      state                      = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
      seed_post_bootstrap_state(state, 5, 1.0, 1.0);
      stats->level_current_id[0] = 5;
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 1, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "guard=new_level"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_StatsDestroy(&stats);
   }

   /* 5. Status good & insufficient history (min_history_points + inactive level miss) */
   {
      init_single_component_adaptive(
         &args, "low-score", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_ARITHMETIC,
         PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, 1.0e9, 1.0);
      args.adaptive.rebuild_threshold = 1.0e9;
      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      PreconReuseObservation obs = make_reuse_observation(3, 0, 10, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      obs.system_index = 4;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "status=good"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);

      init_single_component_adaptive(&args, "need-more", PRECON_REUSE_METRIC_ITERATIONS,
                                     PRECON_REUSE_MEAN_ARITHMETIC,
                                     PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, 0.0, 1.0);
      args.guards.min_history_points  = 50;
      args.adaptive.rebuild_threshold = 0.0;
      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "history=insufficient"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   /* 6. Active-level scope (hit & miss) and completed-level scope (hit, pre-rebuild
    * window, solve_overhead_vs_setup mean reduction) */
   {
      Stats                          *stats = hypredrv_StatsCreate();
      PreconReuseScoreComponent_args *c     = init_single_component_adaptive(
         &args, "active-level", PRECON_REUSE_METRIC_ITERATIONS,
         PRECON_REUSE_MEAN_ARITHMETIC, PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, 2.0,
         1.0);
      args.guards.min_history_points  = 2;
      args.adaptive.rebuild_threshold = 1.0;
      c->history.source               = PRECON_REUSE_HISTORY_ACTIVE_LEVEL;
      c->history.level                = 0;
      state = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "history=insufficient"));
      PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
      obs.level_ids[0]           = 1;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      obs.system_index = 4;
      obs.iters        = 40;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      stats->level_active |= (1 << 0);
      stats->level_current_id[0] = 2;
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "active-level"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_StatsDestroy(&stats);
   }
   {
      Stats                          *stats = hypredrv_StatsCreate();
      PreconReuseScoreComponent_args *c     = init_single_component_adaptive(
         &args, "completed-level", PRECON_REUSE_METRIC_SOLVE_TIME,
         PRECON_REUSE_MEAN_ARITHMETIC, PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, 1.5,
         0.5);
      args.guards.min_history_points = 2;
      c->history.source              = PRECON_REUSE_HISTORY_COMPLETED_LEVEL;
      c->history.level               = 0;
      c->history.reduction           = PRECON_REUSE_REDUCTION_MEAN;
      state = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      stats->counter                      = 1;
      stats->ls_counter                   = 2;
      stats->entries[0].time[STATS_SOLVE] = 3.0;
      stats->entries[1].time[STATS_SOLVE] = 4.0;
      stats->entries[0].time[STATS_PREC]  = 1.0;
      stats->entries[1].time[STATS_PREC]  = 1.0;
      stats->entries[0].iterations        = 10;
      stats->entries[0].solved            = true;
      stats->entries[1].iterations        = 12;
      stats->entries[1].solved            = true;
      stats->level_count[0]               = 2;
      stats->level_entries[0][0] =
         (LevelEntry){.id = 1, .system_start = 0, .solve_start = 0, .solve_end = 1};
      stats->level_entries[0][1] =
         (LevelEntry){.id = 2, .system_start = 1, .solve_start = 1, .solve_end = 2};
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "completed-level"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_StatsDestroy(&stats);
   }
   {
      Stats                          *stats = hypredrv_StatsCreate();
      PreconReuseScoreComponent_args *c     = init_single_component_adaptive(
         &args, "completed-window", PRECON_REUSE_METRIC_SOLVE_TIME,
         PRECON_REUSE_MEAN_ARITHMETIC, PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, 1.5,
         0.5);
      c->history.source    = PRECON_REUSE_HISTORY_COMPLETED_LEVEL;
      c->history.level     = 0;
      c->history.reduction = PRECON_REUSE_REDUCTION_MEAN;
      state                = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
      for (int i = 0; i < 3; i++)
      {
         PreconReuseObservation obs = make_reuse_observation(2 + i, 0, 10, 1.0, 1.0);
         hypredrv_PreconReuseStateRecordObservation(state, &obs);
      }
      stats->counter    = 3;
      stats->ls_counter = 4;
      for (int i = 0; i < 4; i++)
      {
         stats->entries[i].time[STATS_SOLVE] = i < 2 ? 100.0 : 1.0;
         stats->entries[i].time[STATS_PREC]  = 1.0;
         stats->entries[i].iterations        = 10;
         stats->entries[i].solved            = true;
      }
      stats->level_count[0] = 2;
      stats->level_entries[0][0] =
         (LevelEntry){.id = 1, .system_start = 0, .solve_start = 0, .solve_end = 2};
      stats->level_entries[0][1] =
         (LevelEntry){.id = 2, .system_start = 2, .solve_start = 2, .solve_end = 4};
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "completed-window"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_StatsDestroy(&stats);
   }
   {
      Stats                          *stats = hypredrv_StatsCreate();
      PreconReuseScoreComponent_args *c     = init_single_component_adaptive(
         &args, "completed-overhead", PRECON_REUSE_METRIC_SOLVE_OVERHEAD_VS_SETUP,
         PRECON_REUSE_MEAN_ARITHMETIC, PRECON_REUSE_TRANSFORM_RAW, 1.0, 0.25);
      c->transform.amortization_window = 2;
      c->history.source                = PRECON_REUSE_HISTORY_COMPLETED_LEVEL;
      c->history.level                 = 0;
      c->history.max_points            = 1;
      c->history.reduction             = PRECON_REUSE_REDUCTION_MEAN;
      state = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
      seed_post_bootstrap_state(state, 10, 4.0, 1.0);
      stats->counter    = 3;
      stats->ls_counter = 4;
      for (int i = 0; i < 4; i++)
      {
         stats->entries[i].time[STATS_SOLVE] = 2.0;
         stats->entries[i].time[STATS_PREC]  = 0.0;
         stats->entries[i].iterations        = 10;
         stats->entries[i].solved            = true;
      }
      stats->level_count[0] = 1;
      stats->level_entries[0][0] =
         (LevelEntry){.id = 1, .system_start = 0, .solve_start = 0, .solve_end = 4};
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "completed-overhead"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_StatsDestroy(&stats);
   }
}

static void
test_precon_reuse_adaptive_means_transforms_and_history(void)
{
   static const struct
   {
      const char              *name;
      PreconReuseMetric        metric;
      PreconReuseMeanKind      mean;
      double                   power;
      PreconReuseTransformKind transform;
      PreconReuseDirection     direction;
      double                   target;
      double                   scale;
      int                      iters1, iters2;
      double                   setup_t, solve_t;
      int                      expect_rebuild;
   } cases[] = {
      {"iters-rms", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_RMS, 0.0,
       PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, PRECON_REUSE_DIRECTION_ABOVE, 1.5, 0.25,
       25, 25, 1.0, 1.0, 1},
      {"setup-time", PRECON_REUSE_METRIC_SETUP_TIME, PRECON_REUSE_MEAN_ARITHMETIC, 0.0,
       PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, PRECON_REUSE_DIRECTION_ABOVE, 1.5, 0.5,
       10, 10, 3.0, 1.0, 1},
      {"iters-geom", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_GEOMETRIC, 0.0,
       PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, PRECON_REUSE_DIRECTION_ABOVE, 1.5, 0.5,
       30, 30, 1.0, 1.0, 1},
      {"solve-harm", PRECON_REUSE_METRIC_SOLVE_TIME, PRECON_REUSE_MEAN_HARMONIC, 0.0,
       PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, PRECON_REUSE_DIRECTION_ABOVE, 1.5, 0.5,
       10, 10, 1.0, 4.0, 1},
      {"iters-min", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_MIN, 0.0,
       PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, PRECON_REUSE_DIRECTION_ABOVE, 1.0, 0.5,
       30, 15, 1.0, 1.0, 1},
      {"iters-max", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_MAX, 0.0,
       PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, PRECON_REUSE_DIRECTION_ABOVE, 1.0, 0.5,
       15, 30, 1.0, 1.0, 1},
      {"power-zero", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_POWER, 0.0,
       PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, PRECON_REUSE_DIRECTION_ABOVE, 1.5, 0.5,
       30, 30, 1.0, 1.0, 1},
      {"power-neg", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_POWER, -1.0,
       PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, PRECON_REUSE_DIRECTION_ABOVE, 1.0, 1.0,
       30, 30, 1.0, 1.0, 1},
      {"iters-delta", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_ARITHMETIC, 0.0,
       PRECON_REUSE_TRANSFORM_DELTA_FROM_BASELINE, PRECON_REUSE_DIRECTION_ABOVE, 5.0, 1.0,
       20, 20, 1.0, 1.0, 1},
      {"rel-inc", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_ARITHMETIC, 0.0,
       PRECON_REUSE_TRANSFORM_RELATIVE_INCREASE, PRECON_REUSE_DIRECTION_ABOVE, 1.0, 1.0,
       30, 30, 1.0, 1.0, 1},
      {"total-time", PRECON_REUSE_METRIC_TOTAL_TIME, PRECON_REUSE_MEAN_ARITHMETIC, 0.0,
       PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, PRECON_REUSE_DIRECTION_ABOVE, 1.0, 1.0,
       10, 10, 3.0, 4.0, 1},
      {"below-dir", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_ARITHMETIC, 0.0,
       PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, PRECON_REUSE_DIRECTION_BELOW, 1.0, 1.0,
       10, 10, 1.0, 1.0, 0},
   };

   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      PreconReuse_args                args;
      PreconReuseDecision             decision;
      PreconReuseScoreComponent_args *c = init_single_component_adaptive(
         &args, cases[i].name, cases[i].metric, cases[i].mean, cases[i].transform,
         cases[i].target, cases[i].scale);
      c->mean.power           = cases[i].power;
      c->direction            = cases[i].direction;
      PreconReuseState *state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      PreconReuseObservation o1 = make_reuse_observation(
         3, 0, cases[i].iters1, cases[i].setup_t, cases[i].solve_t);
      PreconReuseObservation o2 = make_reuse_observation(
         4, 0, cases[i].iters2, cases[i].setup_t, cases[i].solve_t);
      hypredrv_PreconReuseStateRecordObservation(state, &o1);
      hypredrv_PreconReuseStateRecordObservation(state, &o2);
      ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 5, &decision),
                cases[i].expect_rebuild);
      ASSERT_NOT_NULL(strstr(decision.summary, cases[i].name));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   /* Summary truncation with 24 components */
   {
      PreconReuse_args    args;
      PreconReuseDecision decision;
      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                         = 1;
      args.policy                          = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points       = 1;
      args.guards.bad_decisions_to_rebuild = 1;
      args.adaptive.rebuild_threshold      = 0.1;
      args.adaptive.num_components         = 24;
      args.adaptive.components             = (PreconReuseScoreComponent_args *)calloc(
         24, sizeof(PreconReuseScoreComponent_args));
      for (size_t i = 0; i < 24; i++)
      {
         PreconReuseScoreComponent_args *c = &args.adaptive.components[i];
         snprintf(c->name, sizeof(c->name), "long_named_component_%04zu_extra", i);
         c->enabled            = 1;
         c->metric             = PRECON_REUSE_METRIC_ITERATIONS;
         c->weight             = 0.01;
         c->direction          = PRECON_REUSE_DIRECTION_ABOVE;
         c->target             = 1.0;
         c->scale              = 1.0;
         c->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
         c->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
         c->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
         c->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
         c->history.max_points = 1;
      }
      PreconReuseState *state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      PreconReuseObservation obs = make_reuse_observation(3, 0, 50, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_NOT_NULL(strstr(decision.summary, "..."));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   /* Realloc + cap drop-oldest at 256 observations */
   {
      PreconReuse_args                args;
      PreconReuseDecision             decision;
      PreconReuseScoreComponent_args *c = init_single_component_adaptive(
         &args, "cap", PRECON_REUSE_METRIC_ITERATIONS, PRECON_REUSE_MEAN_ARITHMETIC,
         PRECON_REUSE_TRANSFORM_RAW, 0.0, 1.0);
      args.adaptive.rebuild_threshold = 100.0;
      c->history.max_points           = 256;
      PreconReuseState *state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      for (int i = 0; i < 256; i++)
      {
         PreconReuseObservation obs =
            make_reuse_observation(i, 0, i ? 1 : 1000, 1.0, 1.0);
         hypredrv_PreconReuseStateRecordObservation(state, &obs);
      }
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 256, &decision));
      ASSERT_EQ(decision.age, 256);
      ASSERT_EQ_DOUBLE(decision.score, 1255.0 / 256.0, 1e-12);
      PreconReuseObservation extra = make_reuse_observation(256, 0, 1, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &extra);
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 257, &decision));
      ASSERT_EQ_DOUBLE(decision.score, 1.0, 1e-12);
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   /* window_mean baseline with >128 observations */
   {
      PreconReuse_args                args;
      PreconReuseDecision             decision;
      PreconReuseScoreComponent_args *c = init_single_component_adaptive(
         &args, "window-mean", PRECON_REUSE_METRIC_ITERATIONS,
         PRECON_REUSE_MEAN_ARITHMETIC, PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE, 1.0,
         10.0);
      c->transform.baseline   = PRECON_REUSE_BASELINE_WINDOW_MEAN;
      c->history.max_points   = 200;
      PreconReuseState *state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);
      for (int i = 0; i < 128; i++)
      {
         PreconReuseObservation o = make_reuse_observation(3 + i, 0, 10, 1.0, 1.0);
         hypredrv_PreconReuseStateRecordObservation(state, &o);
      }
      for (int i = 0; i < 24; i++)
      {
         PreconReuseObservation o = make_reuse_observation(200 + i, 0, 100, 1.0, 1.0);
         hypredrv_PreconReuseStateRecordObservation(state, &o);
      }
      (void)hypredrv_PreconReuseShouldRebuild(state, 501, &decision);
      ASSERT_NOT_NULL(strstr(decision.summary, "window-mean"));
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }
}

/*-----------------------------------------------------------------------------
 * 7-11. Core Precon error/lifecycle, AMG, AMS/ADS, and device eligibility tests
 *-----------------------------------------------------------------------------*/

static void
test_precon_create_setup_destroy_errors_and_none(void)
{
   /* Null precon destroy with verbose log, then restore quiet log level */
   setenv("HYPREDRV_LOG_LEVEL", "3", 1);
   hypredrv_LogInitializeFromEnv();
   HYPRE_Precon precon = NULL;
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);
   unsetenv("HYPREDRV_LOG_LEVEL");
   hypredrv_LogInitializeFromEnv();

   /* Invalid methods */
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   const precon_t invalid[] = {PRECON_INVALID, (precon_t)-1};
   for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++)
   {
      precon = NULL;
      hypredrv_ErrorCodeResetAll();
      args.method = invalid[i];
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
      ASSERT_NULL(precon);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
   }

   /* Missing arguments */
   precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_SELF, NULL, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NULL(precon);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_SELF, NULL, NULL, NULL, NULL, NULL, 0, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);

#if !HYPRE_CHECK_MIN_VERSION(22500, 0)
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_FSAI, &args);
   precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_SELF, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NULL(precon);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
#endif

   /* PRECON_NONE create/setup/apply/krylov/destroy (with NULL and 1x1 objects) */
   HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(1.0);
   HYPRE_IJVector b   = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x   = create_test_ijvector_1x1(0.0);

   precon = NULL;
   hypredrv_ErrorCodeResetAll();
   args.method = PRECON_NONE;
   hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);
   ASSERT_NULL(precon->main);
   hypredrv_PreconSetup(precon, NULL, NULL, NULL);
   hypredrv_PreconApply(precon, NULL, NULL, NULL);
   hypredrv_PreconApply(precon, (HYPRE_Matrix)mat, (HYPRE_Vector)b, (HYPRE_Vector)x);
   ASSERT_EQ(hypredrv_PreconKrylovSetup((HYPRE_Solver)precon, NULL, NULL, NULL), 0);
   ASSERT_EQ(hypredrv_PreconKrylovSolve((HYPRE_Solver)precon, NULL, NULL, NULL), 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   /* PreconSetup NULL precon and NULL A */
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(NULL, (HYPRE_Matrix)mat, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, NULL, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_PreconDestroy(&precon, NULL, 0);

   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(mat);
}

static void
test_precon_lifecycles_core_methods(void)
{
   /* 1x1 create/setup/apply/destroy across BoomerAMG, ILU, FSAI, Schwarz */
   const precon_t methods[] = {
      PRECON_BOOMERAMG,
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
      PRECON_ILU,
#endif
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      PRECON_FSAI,
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      PRECON_SCHWARZ,
#endif
   };
   HYPRE_IJMatrix mat1 = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector b1   = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x1   = create_test_ijvector_1x1(0.0);
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(methods[i], &args);
      HYPRE_Precon precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
      ASSERT_NOT_NULL(precon);
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat1, NULL, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconApply(precon, (HYPRE_Matrix)mat1, (HYPRE_Vector)b1,
                           (HYPRE_Vector)x1);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconDestroy(&precon, NULL, 0);
      ASSERT_NULL(precon);
   }
   HYPRE_IJVectorDestroy(x1);
   HYPRE_IJVectorDestroy(b1);
   HYPRE_IJMatrixDestroy(mat1);

   /* Stationary 2x2: jacobi and gauss-seidel exact sweep checks */
   const struct
   {
      const char *name;
      double      expected0, expected1;
   } stat_cases[] = {{"jacobi", 0.25, 2.0 / 3.0}, {"gauss-seidel", 0.25, 7.0 / 12.0}};
#ifdef HYPRE_USING_OPENMP
   int saved_threads = omp_get_max_threads();
   omp_set_num_threads(1);
#endif
   HYPRE_IJMatrix mat2 = precon_test_ij_matrix_2x2();
   HYPRE_IJVector b2   = precon_test_ij_vector_2(1.0, 2.0);
   for (size_t i = 0; i < sizeof(stat_cases) / sizeof(stat_cases[0]); i++)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForName(PRECON_BOOMERAMG, stat_cases[i].name, &args);
      HYPRE_Precon precon = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
      ASSERT_NOT_NULL(precon);
      HYPRE_Int max_levels = 0, down_sweeps = -1, up_sweeps = -1;
      ASSERT_EQ(HYPRE_BoomerAMGGetMaxLevels(precon->main, &max_levels), 0);
      ASSERT_EQ(HYPRE_BoomerAMGGetCycleNumSweeps(precon->main, &down_sweeps, 1), 0);
      ASSERT_EQ(HYPRE_BoomerAMGGetCycleNumSweeps(precon->main, &up_sweeps, 2), 0);
      ASSERT_EQ(max_levels, 1);
      ASSERT_EQ(down_sweeps, 1);
      ASSERT_EQ(up_sweeps, 0);

      HYPRE_IJVector x2 = precon_test_ij_vector_2(0.0, 0.0);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat2, NULL, NULL);
      hypredrv_PreconApply(precon, (HYPRE_Matrix)mat2, (HYPRE_Vector)b2,
                           (HYPRE_Vector)x2);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_BigInt  indices[2] = {0, 1};
      HYPRE_Complex values[2]  = {0.0, 0.0};
      ASSERT_EQ(HYPRE_IJVectorGetValues(x2, 2, indices, values), 0);
      ASSERT_EQ_DOUBLE(values[0], stat_cases[i].expected0, TEST_REAL_TOL);
      ASSERT_EQ_DOUBLE(values[1], stat_cases[i].expected1, TEST_REAL_TOL);
      hypredrv_PreconDestroy(&precon, NULL, 0);
      HYPRE_IJVectorDestroy(x2);
   }
   HYPRE_IJVectorDestroy(b2);
   HYPRE_IJMatrixDestroy(mat2);
#ifdef HYPRE_USING_OPENMP
   omp_set_num_threads(saved_threads);
#endif
}

static void
test_amg_negative_air_sweeps_are_rejected(void)
{
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   args.amg.relaxation.points     = 1;
   args.amg.relaxation.num_sweeps = -2;
   HYPRE_Solver amg               = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGCreate(&args.amg, &amg);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorCodeResetAll();
   HYPRE_ClearAllErrors();
   if (amg) HYPRE_BoomerAMGDestroy(amg);
}

static void
test_amg_dof_func_air_rbms_and_destroy_paths(void)
{
   /* 1. AMGSetDofFunc labels, out-of-range skip, size mismatch */
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
      args.amg.coarsening.num_functions = 2;
      HYPRE_Precon precon               = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
      HYPRE_IJMatrix mat    = precon_test_ij_matrix_diag(6, 2.0);
      IntArray      *dofmap = NULL;
      hypredrv_IntArrayBuildPattern(MPI_COMM_SELF, 3, 2, false, &dofmap);
      hypredrv_ErrorCodeResetAll();
      hypredrv_AMGSetDofFunc(&args.amg, dofmap, precon->main, mat);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypre_ParAMGData *amg_data = (hypre_ParAMGData *)precon->main;
#if HYPRE_CHECK_MIN_VERSION(22300, 0)
      hypre_IntArray *df = hypre_ParAMGDataDofFunc(amg_data);
      ASSERT_NOT_NULL(df);
      HYPRE_Int *df_data = hypre_IntArrayData(df);
#else
      HYPRE_Int *df_data = hypre_ParAMGDataDofFunc(amg_data);
#endif
      ASSERT_EQ(df_data[0], 0);
      ASSERT_EQ(df_data[3], 1);
      hypredrv_IntArrayDestroy(&dofmap);
      hypredrv_PreconDestroy(&precon, NULL, 0);

      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
      IntArray *bad = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 6, (int[]){0, 1, 2, 0, 1, 2}, &bad);
      hypredrv_ErrorCodeResetAll();
      hypredrv_AMGSetDofFunc(&args.amg, bad, precon->main, mat);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(hypre_ParAMGDataDofFunc((hypre_ParAMGData *)precon->main));
      hypredrv_IntArrayDestroy(&bad);

      IntArray *short_dm = NULL;
      hypredrv_IntArrayBuildPattern(MPI_COMM_SELF, 2, 2, false, &short_dm);
      hypredrv_ErrorCodeResetAll();
      hypredrv_AMGSetDofFunc(&args.amg, short_dm, precon->main, mat);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_IntArrayDestroy(&short_dm);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconDestroy(&precon, NULL, 0);
      HYPRE_IJMatrixDestroy(mat);
   }

   /* 2. AMGCreate AIR grid_relax_points */
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
      args.amg.coarsening.nodal       = 4;
      args.amg.relaxation.points      = 1;
      args.amg.relaxation.down_sweeps = 1;
      args.amg.relaxation.up_sweeps   = 3;
      HYPRE_Precon precon             = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
      hypre_ParAMGData *d = (hypre_ParAMGData *)precon->main;
      ASSERT_EQ(hypre_ParAMGInterpVecVariant(d), 2);
      ASSERT_EQ(hypre_ParAMGInterpVecQMax(d), 4);
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
      ASSERT_EQ(hypre_ParAMGSmoothInterpVectors(d), 1);
#endif
      HYPRE_Int **pts = hypre_ParAMGDataGridRelaxPoints(d);
      ASSERT_EQ(pts[1][0], 0);
      ASSERT_EQ(pts[2][0], -1);
      ASSERT_EQ(pts[2][1], -1);
      ASSERT_EQ(pts[2][2], 1);
      ASSERT_EQ(pts[3][0], 0);
      hypredrv_PreconDestroy(&precon, NULL, 0);

      args.amg.interp_vec_variant   = 1;
      args.amg.relaxation.up_sweeps = 2;
      HYPRE_Solver amg              = NULL;
      hypredrv_AMGCreate(&args.amg, &amg);
      d = (hypre_ParAMGData *)amg;
      ASSERT_EQ(hypre_ParAMGInterpVecVariant(d), 1);
      ASSERT_EQ(hypre_ParAMGInterpVecQMax(d), 0);
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
      ASSERT_EQ(hypre_ParAMGSmoothInterpVectors(d), 0);
#endif
      pts = hypre_ParAMGDataGridRelaxPoints(d);
      ASSERT_EQ(pts[2][0], -1);
      ASSERT_EQ(pts[2][1], -1);
      HYPRE_BoomerAMGDestroy(amg);
   }

   /* 3. AMG destroy paths: smoothers without setup, RBMs loop, log dispatch with no RBMs
    */
   {
      /* hypre lays out its AMG data per precision: the teardown guard has to work for
       * objects of every precision, not only the build's own. */
      const int smoothers[] = {4, 5};
      for (size_t p = 0; p < hypredrv_PrecisionMap.size; p++)
         for (size_t i = 0; i < sizeof(smoothers) / sizeof(smoothers[0]); i++)
         {
            precon_args args;
            hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
            args.amg.precision     = (HYPRE_Precision)hypredrv_PrecisionMap.data[p].num;
            args.amg.smoother.type = smoothers[i];
            args.amg.smoother.num_levels = 1;
            HYPRE_Precon precon          = NULL;
            hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0,
                                  NULL);
            hypredrv_PreconDestroy(&precon, NULL, 0);
            ASSERT_NULL(precon);
         }

      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
      HYPRE_ParVector pv = NULL;
      ASSERT_EQ(HYPRE_ParVectorCreate(MPI_COMM_SELF, 1, NULL, &pv), 0);
      ASSERT_EQ(HYPRE_ParVectorInitialize(pv), 0);
      args.amg.num_rbms           = 1;
      args.amg.rbms[0]            = pv;
      args.amg.interp_vec_variant = 1;
      HYPRE_Precon precon         = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
      ASSERT_PTR_EQ(args.amg.rbms[0], pv);
      hypredrv_PreconDestroy(&precon, NULL, 0);
      ASSERT_EQ(args.amg.num_rbms, 0);
      ASSERT_NULL(args.amg.rbms[0]);

      setenv("HYPREDRV_LOG_LEVEL", "3", 1);
      hypredrv_LogInitializeFromEnv();
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
      hypredrv_PreconDestroy(&precon, NULL, 0);
      unsetenv("HYPREDRV_LOG_LEVEL");
      hypredrv_LogInitializeFromEnv();
   }

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   /* 4. AMGSetRBMs & AMGSetProjectedRBMs: full/projected, validation, collective cache
    * miss */
   {
      static const HYPRE_Complex values[6][4] = {
         {0, 0, 0, 0},     {1, 1, 1, 1},     {2, 2, 2, 2},
         {30, 31, 32, 33}, {40, 41, 42, 43}, {50, 51, 52, 53},
      };
      static const HYPRE_Complex exp_full[3][4] = {
         {30, 31, 32, 33},
         {40, 41, 42, 43},
         {50, 51, 52, 53},
      };
      static const HYPRE_Complex exp_proj[3][4] = {
         {30, 32, 33, 0},
         {40, 42, 43, 0},
         {50, 52, 53, 0},
      };
      HYPRE_IJVector vec_nn = precon_test_ij_multivector(4, 6, &values[0][0]);
      AMG_args       args;
      hypredrv_FieldDefaults(&hypredrv_AMGSchema, &args);

      /* Validation: nodal==0 skips, NULL vec_nn skips, missing label & short vec error */
      hypredrv_ErrorCodeResetAll();
      hypredrv_AMGSetRBMs(&args, vec_nn);
      hypredrv_AMGSetProjectedRBMs(&args, vec_nn, NULL, 1, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.num_rbms, 0);

      args.coarsening.nodal = 4;
      hypredrv_AMGSetRBMs(&args, NULL);
      hypredrv_AMGSetProjectedRBMs(&args, NULL, NULL, 1, NULL, 0);
      ASSERT_EQ(args.num_rbms, 0);

      int      labels[4] = {2, 1, 2, 0};
      IntArray dofmap    = {.data = labels, .size = 4};
      int      bad_f[1]  = {99};
      hypredrv_ErrorCodeResetAll();
      hypredrv_AMGSetProjectedRBMs(&args, vec_nn, &dofmap, 1, bad_f, 1);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      HYPRE_IJVector short_vec = precon_test_ij_multivector(4, 1, &values[0][0]);
      int            ok_f[1]   = {0};
      hypredrv_ErrorCodeResetAll();
      hypredrv_AMGSetProjectedRBMs(&args, short_vec, &dofmap, 2, ok_f, 1);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_AMGDestroyRBMs(NULL);
      HYPRE_IJVectorDestroy(short_vec);

      /* Full -> projected -> cache hit -> generation invalidation -> full */
      hypredrv_ErrorCodeResetAll();
      hypredrv_AMGSetRBMs(&args, vec_nn);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.interp_vec_variant, 2);
      assert_amg_rbm_values(&args, 4, exp_full);

      int f_dofs[2] = {2, 0};
      hypredrv_AMGSetProjectedRBMs(&args, vec_nn, &dofmap, 1, f_dofs, 2);
      ASSERT_EQ(args.interp_vec_variant, 1);
      assert_amg_rbm_values(&args, 3, exp_proj);
      HYPRE_ParVector cached[3] = {args.rbms[0], args.rbms[1], args.rbms[2]};
      hypredrv_AMGSetProjectedRBMs(&args, vec_nn, &dofmap, 1, f_dofs, 2);
      for (int i = 0; i < 3; i++) ASSERT_TRUE(args.rbms[i] == cached[i]);
      hypredrv_AMGSetProjectedRBMs(&args, vec_nn, &dofmap, 2, f_dofs, 2);
      ASSERT_EQ(args.rbm_source_generation, 2);
      assert_amg_rbm_values(&args, 3, exp_proj);
      hypredrv_AMGSetRBMs(&args, vec_nn);
      assert_amg_rbm_values(&args, 4, exp_full);
      hypredrv_AMGDestroyRBMs(&args);
      HYPRE_IJVectorDestroy(vec_nn);

      /* Collective cache miss rebuild */
      HYPRE_IJVector wvec =
         precon_test_ij_multivector_comm(MPI_COMM_WORLD, 4, 6, &values[0][0]);
      hypredrv_FieldDefaults(&hypredrv_AMGSchema, &args);
      args.coarsening.nodal = 4;
      hypredrv_AMGSetProjectedRBMs(&args, wvec, &dofmap, 1, f_dofs, 2);
      int rank = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      if (rank == 0) hypredrv_AMGDestroyRBMs(&args);
      MPI_Barrier(MPI_COMM_WORLD);
      hypredrv_AMGSetProjectedRBMs(&args, wvec, &dofmap, 1, f_dofs, 2);
      assert_amg_rbm_values(&args, 3, exp_proj);
      hypredrv_AMGDestroyRBMs(&args);
      HYPRE_IJVectorDestroy(wvec);
   }
#endif
}

static void
test_ams_ads_args_lifecycles_and_operator_checks(void)
{
   /* AMS defaults & YAML */
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_AMS, &args);
   ASSERT_EQ(args.ams.dimension, 3);
   ASSERT_EQ(args.ams.max_iter, 1);
   ASSERT_EQ(args.ams.cycle_type, 1);
#ifdef HYPRE_USING_GPU
   ASSERT_EQ(args.ams.relax_type, 1);
   ASSERT_EQ(args.ams.alpha_coarsen_type, 8);
   ASSERT_EQ(args.ams.alpha_relax_type, 18);
   ASSERT_EQ(args.ams.alpha_interp_type, 6);
   ASSERT_EQ(args.ams.alpha_Pmax, 4);
   ASSERT_EQ(args.ams.alpha_coarse_relax_type, 18);
   ASSERT_EQ(args.ams.beta_coarsen_type, 8);
   ASSERT_EQ(args.ams.beta_relax_type, 18);
   ASSERT_EQ(args.ams.beta_interp_type, 6);
   ASSERT_EQ(args.ams.beta_Pmax, 4);
   ASSERT_EQ(args.ams.beta_coarse_relax_type, 18);
#else
   ASSERT_EQ(args.ams.relax_type, 2);
   ASSERT_EQ(args.ams.alpha_coarsen_type, 10);
   ASSERT_EQ(args.ams.alpha_relax_type, 3);
   ASSERT_EQ(args.ams.alpha_interp_type, 0);
   ASSERT_EQ(args.ams.alpha_coarse_relax_type, 8);
   ASSERT_EQ(args.ams.beta_relax_type, 3);
#endif
   ASSERT_EQ(hypredrv_AMSGetValidValues("cycle_type").size, 0);
   {
      YAMLnode *node = hypredrv_YAMLnodeCreate("ams", "", 0);
      add_child(node, "cycle_type", "7", 1);
      add_child(node, "dimension", "2", 1);
      add_child(node, "relax_type", "16", 1);
      add_child(node, "alpha_coarsen_type", "8", 1);
      add_child(node, "beta_strength_threshold", "0.5", 1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetMethodArgs(PRECON_AMS, &args, node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.ams.cycle_type, 7);
      ASSERT_EQ(args.ams.dimension, 2);
      ASSERT_EQ_DOUBLE(args.ams.beta_strength_threshold, 0.5, 1e-12);
      hypredrv_YAMLnodeDestroy(node);
   }

   /* ADS defaults & YAML */
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_ADS, &args);
   ASSERT_EQ(args.ads.max_iter, 1);
   ASSERT_EQ(args.ads.cycle_type, 1);
#ifdef HYPRE_USING_GPU
   ASSERT_EQ(args.ads.relax_type, 1);
   ASSERT_EQ(args.ads.ams_coarsen_type, 8);
   ASSERT_EQ(args.ads.ams_relax_type, 18);
   ASSERT_EQ(args.ads.ams_interp_type, 6);
   ASSERT_EQ(args.ads.ams_Pmax, 4);
   ASSERT_EQ(args.ads.amg_coarsen_type, 8);
   ASSERT_EQ(args.ads.amg_relax_type, 18);
   ASSERT_EQ(args.ads.amg_interp_type, 6);
   ASSERT_EQ(args.ads.amg_Pmax, 4);
#else
   ASSERT_EQ(args.ads.relax_type, 2);
   ASSERT_EQ(args.ads.ams_relax_type, 3);
   ASSERT_EQ(args.ads.amg_coarsen_type, 10);
   ASSERT_EQ(args.ads.amg_relax_type, 3);
   ASSERT_EQ(args.ads.amg_interp_type, 0);
#endif
   ASSERT_EQ(args.ads.cheby_order, 2);
   ASSERT_EQ(args.ads.ams_cycle_type, 11);
   ASSERT_EQ(hypredrv_ADSGetValidValues("cycle_type").size, 0);
   {
      YAMLnode *node = hypredrv_YAMLnodeCreate("ads", "", 0);
      add_child(node, "cycle_type", "14", 1);
      add_child(node, "ams_relax_type", "2", 1);
      add_child(node, "amg_coarsen_type", "8", 1);
      add_child(node, "cheby_order", "3", 1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetMethodArgs(PRECON_ADS, &args, node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.ads.cycle_type, 14);
      ASSERT_EQ(args.ads.cheby_order, 3);
      hypredrv_YAMLnodeDestroy(node);
   }

   /* AMS/ADS lifecycles (full ops, NULL ops) and missing operator object validation */
   HYPRE_IJMatrix G       = create_test_ijmatrix_1x1(1.0);
   HYPRE_IJMatrix C       = create_test_ijmatrix_1x1(1.0);
   HYPRE_IJVector v       = create_test_ijvector_1x1(0.0);
   HYPRE_IJMatrix m_shell = NULL;
   HYPRE_IJVector v_shell = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 0, 0, 0, &m_shell), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(m_shell, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 0, &v_shell), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(v_shell, HYPRE_PARCSR), 0);
   void *native_G = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(G, &native_G), 0);

   /* AMS with NULL operators */
   {
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_AMS, &args);
      HYPRE_Precon precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(precon);
      hypredrv_PreconDestroy(&precon, NULL, 0);
   }

   /* AMS and ADS with complete operators and each operator replaced by an empty shell */
   const precon_t methods[] = {PRECON_AMS, PRECON_ADS};
   for (size_t m = 0; m < 2; m++)
   {
      for (int missing = -1; missing < 5; missing++)
      {
         if (methods[m] == PRECON_AMS && missing == 1) continue;
         PreconOperators ops = {G, C, {v, v, v}, NULL, NULL};
         if (missing == 0) ops.G = m_shell;
         else if (missing == 1) ops.C = m_shell;
         else if (missing >= 2) ops.coord[missing - 2] = v_shell;
         hypredrv_PreconArgsSetDefaultsForMethod(methods[m], &args);
         HYPRE_Precon precon = NULL;
         hypredrv_ErrorCodeResetAll();
         hypredrv_PreconCreate(MPI_COMM_SELF, &args, NULL, NULL, &precon, NULL, 0, &ops);
         ASSERT_NOT_NULL(precon);
         ASSERT_EQ(precon->args->method, methods[m]);
         ASSERT_EQ(hypredrv_PreconValidateSetup(precon, (HYPRE_Matrix)native_G),
                   missing == -1);
         if (missing >= 0)
         {
            ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_PRECON);
            ASSERT_FALSE(precon->setup_called);
         }
         hypredrv_PreconDestroy(&precon, NULL, 0);
      }
   }
   hypredrv_ErrorCodeResetAll();
   HYPRE_IJVectorDestroy(v_shell);
   HYPRE_IJMatrixDestroy(m_shell);
   HYPRE_IJVectorDestroy(v);
   HYPRE_IJMatrixDestroy(C);
   HYPRE_IJMatrixDestroy(G);
}

static void
test_precon_supports_device(void)
{
   precon_args args;
   char        reason[160];

#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   /* hypre converts matrices on the host only. */
   const precon_t methods[] = {PRECON_BOOMERAMG, PRECON_MGR, PRECON_ILU, PRECON_AMS};
   for (size_t m = 0; m < sizeof(methods) / sizeof(methods[0]); m++)
   {
      hypredrv_PreconArgsSetDefaultsForMethod(methods[m], &args);
      ASSERT_TRUE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
      args.amg.precision = HYPRE_REAL_SINGLE;
      ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
      ASSERT_NOT_NULL(strstr(reason, "precision"));
   }
#endif

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   ASSERT_TRUE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   args.amg.interpolation.prolongation_type = 8;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "interpolation type 8"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.interp_sweeps = 1;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "P2 interpolation refinement"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels         = 2;
   args.mgr.level[0].matched_q = 1;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "matched sparse Q"));

   args.mgr.level[0].matched_q = 2;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "matched adaptive FSAI Q"));

   args.mgr.level[0].matched_q           = 0;
   args.mgr.level[0].matched_f_backsolve = 1;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "matched F backsolve"));

   args.mgr.level[0].matched_f_backsolve = 2;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "matched Schur GMRES(1)"));

   args.mgr.level[0].matched_f_backsolve                     = 0;
   args.mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 1;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "symmetric diagonal"));

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels                 = 2;
   args.mgr.level[0].f_relaxation.type = MGR_SOLVER_TYPE_SCHWARZ;
   args.mgr.level[0].g_relaxation.type = -1;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "Schwarz F-relaxation"));

   args.mgr.level[0].f_relaxation.type = 7;
   args.mgr.level[0].g_relaxation.type = MGR_SOLVER_TYPE_SCHWARZ;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "Schwarz global relaxation"));
#endif

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels          = 2;
   args.mgr.coarsest_level.type = MGR_SOLVER_TYPE_PCD;
   ASSERT_TRUE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   args.mgr.level[0].f_relaxation.type = MGR_SOLVER_TYPE_ADS;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "ADS F-relaxation"));

   /* Recurse through nested MGR and nested Krylov */
   MGR_args nested_mgr;
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &nested_mgr);
   nested_mgr.num_levels         = 2;
   nested_mgr.level[0].matched_q = 1;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels                = 2;
   args.mgr.level[0].f_relaxation.mgr = &nested_mgr;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "matched sparse Q"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   NestedKrylov_args nested_krylov;
   hypredrv_NestedKrylovSetDefaultArgs(&nested_krylov);
   nested_krylov.has_precon    = 1;
   nested_krylov.precon.method = PRECON_MGR;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &nested_krylov.precon);
   nested_krylov.precon.mgr.num_levels                                       = 2;
   nested_krylov.precon.mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 1;
   args.mgr.num_levels                                                       = 2;
   args.mgr.level[0].f_relaxation.krylov = &nested_krylov;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(&args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "symmetric diagonal"));
}

/*-----------------------------------------------------------------------------
 * 12-20. MGR ownership, dispatch, scaling, matched Schur, reuse, dofmap tests
 *-----------------------------------------------------------------------------*/

static void
test_mgr_frelax_ownership_binding_and_dispatch(void)
{
   /* 1. Release unowned handles */
   hypredrv_MGRNestedFRelaxDestroy(NULL);
   HYPRE_Solver h = NULL;
   hypredrv_MGRNestedFRelaxDestroy(&h);
   ASSERT_NULL(h);
   h = (HYPRE_Solver)(uintptr_t)1;
   hypredrv_MGRNestedFRelaxDestroy(&h);
   ASSERT_NULL(h);

   /* 2. Partial runtime release via MGRDestroy and PreconArgsDestroyRuntimeState */
   for (int path = 0; path < 2; path++)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.point_marker_data = malloc(3 * sizeof(HYPRE_Int));
      ASSERT_NOT_NULL(args.mgr.point_marker_data);
      args.mgr.point_marker_size = 3;
      ASSERT_EQ(HYPRE_BoomerAMGCreate(&args.mgr.csolver), 0);
      args.mgr.csolver_type = 0;
      if (path == 0)
      {
         HYPRE_Solver parent = NULL;
         hypredrv_MGRDestroy(&args.mgr, &parent, 0);
         ASSERT_NULL(parent);
      }
      else
      {
         hypredrv_PreconArgsDestroyRuntimeState(&args);
      }
      ASSERT_NULL(args.mgr.point_marker_data);
      ASSERT_EQ_SIZE(args.mgr.point_marker_size, 0);
      ASSERT_NULL(args.mgr.csolver);
      hypredrv_MGRDestroy(&args.mgr, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
   }

   /* 3. Nested F-relax creation validation (11 error paths) and recovery */
   hypredrv_ErrorStateReset();
   ASSERT_NULL(hypredrv_MGRNestedFRelaxCreate(NULL, 0, NULL, 0));
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   for (int path = 0; path < 11; path++)
   {
      hypredrv_ErrorStateReset();
      MGR_args parent, child;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &parent);
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &child);
      const int labels[] = {7, 9, 2, 7, 9};
      IntArray *dofmap   = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 5, labels, &dofmap);
      HYPRE_IJVector saved_rhs         = create_test_ijvector_1x1(1.0);
      parent.comm                      = MPI_COMM_SELF;
      parent.num_levels                = 2;
      parent.dofmap                    = dofmap;
      parent.level[0].f_dofs           = (StackIntArray){.data = {7, 2}, .size = 2};
      parent.level[0].f_relaxation.mgr = &child;
      child.dofmap                     = dofmap;
      child.vec_nn                     = saved_rhs;
      child.num_levels                 = 2;
      child.level[0].f_dofs            = (StackIntArray){.data = {7}, .size = 1};
      child.level[0].f_relaxation.type = 7;
      child.level[0].g_relaxation.type = -1;
      int level                        = 0;
      switch (path)
      {
         case 0:
            level = -1;
            break;
         case 1:
            parent.level[0].f_relaxation.mgr = NULL;
            break;
         case 2:
            parent.dofmap = NULL;
            break;
         case 3:
            parent.level[0].f_dofs.size = 0;
            break;
         case 4:
            parent.level[0].f_dofs.data[1] = 7;
            break;
         case 5:
            parent.level[0].f_dofs.data[1] = -1;
            break;
         case 6:
            parent.level[0].f_dofs.data[1] = 3;
            break;
         case 7:
            parent.level[0].f_dofs.data[1] = 99;
            break;
         case 8:
            parent.level[0].f_dofs.size = MAX_STACK_ARRAY_LENGTH + 1;
            break;
         case 9:
            child.num_levels = 0;
            break;
         case 10:
            child.coarsest_level.type = 999;
            break;
      }
      HYPRE_Solver solver = hypredrv_MGRNestedFRelaxCreate(&parent, level, NULL, 0);
      ASSERT_NULL(solver);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_PTR_EQ(child.dofmap, dofmap);
      ASSERT_PTR_EQ(child.vec_nn, saved_rhs);
      ASSERT_NULL(child.point_marker_data);
      ASSERT_NULL(child.csolver);

      hypredrv_ErrorStateReset();
      parent.dofmap                    = dofmap;
      parent.level[0].f_relaxation.mgr = &child;
      parent.level[0].f_dofs           = (StackIntArray){.data = {7, 2}, .size = 2};
      child.num_levels                 = 2;
      child.coarsest_level.type        = 0;
      solver = hypredrv_MGRNestedFRelaxCreate(&parent, 0, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(solver);
      ASSERT_EQ_SIZE(child.point_marker_size, 3);
      ASSERT_EQ(child.point_marker_data[0], child.point_marker_data[2]);
      ASSERT_NE(child.point_marker_data[0], child.point_marker_data[1]);
      HYPRE_Solver alias = solver;
      hypredrv_IntArrayDestroy(&dofmap);
      ASSERT_EQ(HYPRE_IJVectorDestroy(saved_rhs), 0);
      child.dofmap = parent.dofmap = NULL;
      child.vec_nn                 = NULL;
      hypredrv_MGRNestedFRelaxDestroy(&solver);
      ASSERT_NULL(solver);
      ASSERT_NULL(child.csolver);
      ASSERT_NULL(child.point_marker_data);
      hypredrv_MGRNestedFRelaxDestroy(&alias);
   }

#if HYPRE_CHECK_MIN_VERSION(30100, 0)
   /* 4. Nested F-relax native dispatch */
   {
      hypredrv_ErrorStateReset();
      MGR_args args, parent;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &parent);
      args.num_levels                  = 1;
      args.coarsest_level.amg.max_iter = 1;
      const int label                  = 0;
      IntArray *dofmap                 = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, &label, &dofmap);
      args.dofmap                      = dofmap;
      parent.comm                      = MPI_COMM_SELF;
      parent.num_levels                = 2;
      parent.dofmap                    = dofmap;
      parent.level[0].f_dofs           = (StackIntArray){.data = {0}, .size = 1};
      parent.level[0].f_relaxation.mgr = &args;
      HYPRE_Solver wrapper = hypredrv_MGRNestedFRelaxCreate(&parent, 0, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(wrapper);
      hypredrv_IntArrayDestroy(&dofmap);
      args.dofmap = parent.dofmap = NULL;
      hypre_Solver  *base         = (hypre_Solver *)wrapper;
      HYPRE_IJMatrix matrix       = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJVector rhs          = create_test_ijvector_1x1(1.0);
      HYPRE_IJVector solution     = create_test_ijvector_1x1(0.0);
      void          *A = NULL, *b = NULL, *x = NULL;
      ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &A), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(rhs, &b), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(solution, &x), 0);
      ASSERT_EQ(hypre_SolverSetup(base)(wrapper, (HYPRE_Matrix)A, (HYPRE_Vector)b,
                                        (HYPRE_Vector)x),
                0);
      ASSERT_EQ(hypre_SolverSolve(base)(wrapper, (HYPRE_Matrix)A, (HYPRE_Vector)b,
                                        (HYPRE_Vector)x),
                0);
      HYPRE_BigInt  row   = 0;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(solution, 1, &row, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-12);
      HYPRE_Solver cached_wrapper = wrapper;
      ASSERT_EQ(hypre_SolverDestroy(base)(wrapper), 0);
      hypredrv_MGRNestedFRelaxDestroy(&cached_wrapper);
      ASSERT_NULL(cached_wrapper);
      ASSERT_NULL(args.csolver);
      HYPRE_IJMatrixDestroy(matrix);
      HYPRE_IJVectorDestroy(rhs);
      HYPRE_IJVectorDestroy(solution);
   }
#endif

   /* 5. F-relax binding preserves native handles across scaling & failed reattach */
   {
      hypredrv_ErrorStateReset();
      MGR_args args;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
      args.num_levels           = 3;
      args.level[0].f_dofs.size = 0;
      args.level[1].f_dofs      = (StackIntArray){.data = {0}, .size = 1};
      MGRfrlx_args *config      = &args.level[1].f_relaxation;
      config->type              = 2;
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
      args.level[1].g_relaxation.type = 20;
#endif
      IntArray *dofmap = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 1}, &dofmap);
      args.dofmap         = dofmap;
      HYPRE_Solver parent = NULL;
      hypredrv_MGRCreate(MPI_COMM_SELF, &args, &parent, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.active_level_map[0], 1);
      HYPRE_Solver original = args.frelax[1];
      ASSERT_NOT_NULL(original);
      ASSERT_TRUE(hypredrv_MGRFRelaxAttach(&args, parent, 0, 0, NULL, 0));
      ASSERT_PTR_EQ(args.frelax[1], original);

      HYPRE_IJMatrix matrix   = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJVector rhs      = create_test_ijvector_1x1(1.0);
      HYPRE_IJVector solution = create_test_ijvector_1x1(0.0);
      void          *A = NULL, *b = NULL, *x = NULL;
      ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &A), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(rhs, &b), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(solution, &x), 0);
      ASSERT_EQ(HYPRE_BoomerAMGSetup(original, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                                     (HYPRE_ParVector)x),
                0);
      ASSERT_EQ(HYPRE_BoomerAMGSolve(original, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                                     (HYPRE_ParVector)x),
                0);
      HYPRE_BigInt  row   = 0;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(solution, 1, &row, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-12);
#if HYPRE_CHECK_MIN_VERSION(30100, 0)
      config->symmetric_diagonal_scaling = 1;
      ASSERT_TRUE(hypredrv_MGRFRelaxAttach(&args, parent, 0, 1, NULL, 0));
      ASSERT_TRUE(args.frelax[1] != original);
      HYPRE_Solver         scaled = args.frelax[1];
      hypredrv_SolverBase *base   = (hypredrv_SolverBase *)scaled;
      ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)x, 0.0), 0);
      ASSERT_EQ(base->setup(scaled, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x),
                0);
      ASSERT_EQ(base->solve(scaled, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x),
                0);
      ASSERT_EQ(HYPRE_IJVectorGetValues(solution, 1, &row, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-12);
      config->symmetric_diagonal_scaling = 0;
      ASSERT_TRUE(hypredrv_MGRFRelaxAttach(&args, parent, 0, 1, NULL, 0));
      ASSERT_TRUE(args.frelax[1] != scaled);
#endif
      original     = args.frelax[1];
      config->type = 32;
      hypredrv_FieldDefaults(&hypredrv_ILUSchema, &config->ilu);
      ASSERT_FALSE(hypredrv_MGRFRelaxAttach(&args, parent, 0, 1, NULL, 0));
      ASSERT_PTR_EQ(args.frelax[1], original);
      hypredrv_ErrorStateReset();
      args.frelax[1] = NULL;
      ASSERT_FALSE(hypredrv_MGRFRelaxAttach(&args, parent, 0, 1, NULL, 0));
      ASSERT_NULL(args.frelax[1]);
      args.frelax[1] = original;
      hypredrv_ErrorStateReset();
      config->type = 2;

      NestedKrylov_args staged;
      hypredrv_NestedKrylovSetDefaultArgs(&staged);
      args.num_levels    = 1;
      config->type       = 999;
      config->use_krylov = 1;
      config->krylov     = &staged;
      ASSERT_EQ(HYPRE_MGRDestroy(parent), 0);
      parent              = NULL;
      args.keep_frelax[1] = args.keep_grelax[1] = 1;
      hypredrv_MGRDestroy(&args, &parent, 0);
      ASSERT_NULL(args.frelax[1]);
      ASSERT_NULL(args.grelax[1]);
      HYPRE_IJMatrixDestroy(matrix);
      HYPRE_IJVectorDestroy(rhs);
      HYPRE_IJVectorDestroy(solution);
      hypredrv_IntArrayDestroy(&dofmap);
   }
}

static void
test_mgr_grelax_runtime_and_cleanup(void)
{
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
   const HYPRE_Int methods[] = {
      20,
      16,
#ifdef HYPRE_USING_DSUPERLU
      29,
#endif
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      33,
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      MGR_SOLVER_TYPE_SCHWARZ,
#endif
   };
   HYPRE_IJMatrix matrix   = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector rhs      = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector solution = create_test_ijvector_1x1(0.0);
   void          *A = NULL, *b = NULL, *x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(rhs, &b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(solution, &x), 0);
   IntArray *dofmap = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 1}, &dofmap);

   for (size_t i = 0; i < sizeof(methods) / sizeof(*methods); i++)
   {
      hypredrv_ErrorStateReset();
      MGR_args args;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
      args.num_levels                 = 3;
      args.level[0].f_dofs.size       = 0;
      args.level[1].f_dofs            = (StackIntArray){.data = {0}, .size = 1};
      args.level[1].f_relaxation.type = 7;
      MGRgrlx_args *config            = &args.level[1].g_relaxation;
      config->type                    = methods[i];
      switch (methods[i])
      {
         case 20:
            hypredrv_FieldDefaults(&hypredrv_AMGSchema, &config->amg);
            break;
         case 16:
            hypredrv_FieldDefaults(&hypredrv_ILUSchema, &config->ilu);
            break;
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
         case 33:
            hypredrv_FieldDefaults(&hypredrv_FSAISchema, &config->fsai);
            break;
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
         case MGR_SOLVER_TYPE_SCHWARZ:
            hypredrv_FieldDefaults(&hypredrv_SchwarzSchema, &config->schwarz);
            break;
#endif
      }
      args.dofmap         = dofmap;
      HYPRE_Solver parent = NULL;
      hypredrv_MGRCreate(MPI_COMM_SELF, &args, &parent, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.num_active_levels, 1);
      ASSERT_EQ(args.active_level_map[0], 1);
      ASSERT_NULL(args.grelax[0]);
      HYPRE_Solver original = args.grelax[1];
      ASSERT_NOT_NULL(original);
      ASSERT_TRUE(hypredrv_MGRGRelaxAttach(&args, parent, 0, 0, NULL, 0));
      ASSERT_PTR_EQ(args.grelax[1], original);

      hypredrv_SolverBase *base = (hypredrv_SolverBase *)original;
      ASSERT_EQ(base->is_setup, 0);
      ASSERT_NE(base->solve(original, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x),
                0);
      ASSERT_EQ(HYPRE_ClearAllErrors(), 0);
      ASSERT_EQ(base->setup(original, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x),
                0);
      ASSERT_EQ(base->is_setup, 1);

      config->type = 999;
      ASSERT_FALSE(hypredrv_MGRGRelaxAttach(&args, parent, 0, 1, NULL, 0));
      ASSERT_PTR_EQ(args.grelax[1], original);
      hypredrv_ErrorStateReset();
      ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)x, 0.0), 0);
      ASSERT_EQ(base->solve(original, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x),
                0);
      HYPRE_BigInt  row   = 0;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(solution, 1, &row, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-12);

      config->type = methods[i];
      ASSERT_TRUE(hypredrv_MGRGRelaxAttach(&args, parent, 0, 1, NULL, 0));
      ASSERT_TRUE(args.grelax[1] != original);
      HYPRE_Solver replacement = args.grelax[1];
      base                     = (hypredrv_SolverBase *)replacement;
      ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)x, 0.0), 0);
      ASSERT_EQ(
         base->setup(replacement, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x), 0);
      ASSERT_EQ(
         base->solve(replacement, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x), 0);
      ASSERT_EQ(HYPRE_IJVectorGetValues(solution, 1, &row, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-12);

      ASSERT_EQ(HYPRE_MGRDestroy(parent), 0);
      parent = NULL;
      hypredrv_MGRDestroyCachedSolvers(&args, 1);
      ASSERT_NULL(args.grelax[1]);
      hypredrv_MGRGRelaxDestroy(&replacement);
      hypredrv_MGRDestroy(&args, &parent, 0);
   }

   /* Cleanup uses created method even if staged config changes */
   {
      hypredrv_ErrorStateReset();
      MGR_args args;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
      args.num_levels                 = 2;
      args.level[0].f_dofs            = (StackIntArray){.data = {0}, .size = 1};
      args.level[0].f_relaxation.type = 7;
      args.level[0].g_relaxation.type = 20;
      hypredrv_FieldDefaults(&hypredrv_AMGSchema, &args.level[0].g_relaxation.amg);
      args.dofmap         = dofmap;
      HYPRE_Solver parent = NULL;
      hypredrv_MGRCreate(MPI_COMM_SELF, &args, &parent, NULL, 0);
      ASSERT_NOT_NULL(args.grelax[0]);
      NestedKrylov_args staged;
      hypredrv_NestedKrylovSetDefaultArgs(&staged);
      args.level[0].g_relaxation.type       = 999;
      args.level[0].g_relaxation.use_krylov = 1;
      args.level[0].g_relaxation.krylov     = &staged;
      hypredrv_MGRDestroy(&args, &parent, 0);
      ASSERT_NULL(parent);
      ASSERT_NULL(args.grelax[0]);
   }

   hypredrv_IntArrayDestroy(&dofmap);
   HYPRE_IJMatrixDestroy(matrix);
   HYPRE_IJVectorDestroy(rhs);
   HYPRE_IJVectorDestroy(solution);
#endif
}

#if HYPRE_CHECK_MIN_VERSION(30100, 0)
static HYPRE_PtrToSolverFcn equil_native_setup;
static int                  equil_setup_failure_mode;

static HYPRE_Int
equil_child_setup_failure(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                          HYPRE_Vector x)
{
   HYPRE_Int code = 0;
   if (equil_setup_failure_mode != 1) code = equil_native_setup(solver, A, b, x);
   if (equil_setup_failure_mode)
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, "Injected child setup failure");
      return HYPRE_GetError();
   }
   return code;
}
#endif

#if HYPRE_CHECK_MIN_VERSION(30100, 5)
static void
precon_test_apply_scaled_frelax(int scaled, HYPRE_Complex x[4])
{
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels                                       = 2;
   args.mgr.level[0].f_dofs.size                             = 1;
   args.mgr.level[0].f_dofs.data[0]                          = 0;
   args.mgr.level[0].f_relaxation.type                       = 2;
   args.mgr.level[0].f_relaxation.symmetric_diagonal_scaling = scaled;
   args.mgr.level[0].f_relaxation.amg.max_iter               = 1;
   args.mgr.level[0].g_relaxation.type                       = -1;
   args.mgr.coarsest_level.type                              = 0;
   args.mgr.coarsest_level.amg.max_iter                      = 1;

   IntArray *dofmap = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 4, (int[]){0, 1, 0, 1}, &dofmap);
   HYPRE_IJMatrix mat = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 3, 0, 3, &mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(mat), 0);
   HYPRE_Int     ncols[4]   = {4, 4, 4, 4};
   HYPRE_BigInt  rows[4]    = {0, 1, 2, 3};
   HYPRE_BigInt  cols[16]   = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
   HYPRE_Complex values[16] = {4.0, 1.0, 1.0,  1.0, 1.0, 9.0, 1.0, 1.0,
                               1.0, 1.0, 16.0, 1.0, 1.0, 1.0, 1.0, 25.0};
   ASSERT_EQ(HYPRE_IJMatrixSetValues(mat, 4, ncols, rows, cols, values), 0);
   ASSERT_EQ(HYPRE_IJMatrixAssemble(mat), 0);

   HYPRE_IJVector      vec[2]     = {NULL, NULL};
   const HYPRE_Complex init[2][4] = {{1.0, 2.0, 3.0, 4.0}, {0.0, 0.0, 0.0, 0.0}};
   for (int v = 0; v < 2; v++)
   {
      ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 3, &vec[v]), 0);
      ASSERT_EQ(HYPRE_IJVectorSetObjectType(vec[v], HYPRE_PARCSR), 0);
      ASSERT_EQ(HYPRE_IJVectorInitialize(vec[v]), 0);
      ASSERT_EQ(HYPRE_IJVectorSetValues(vec[v], 4, rows, init[v]), 0);
      ASSERT_EQ(HYPRE_IJVectorAssemble(vec[v]), 0);
   }

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat, NULL, NULL);
   hypredrv_PreconApply(precon, (HYPRE_Matrix)mat, (HYPRE_Vector)vec[0],
                        (HYPRE_Vector)vec[1]);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(HYPRE_IJVectorGetValues(vec[1], 4, rows, x), 0);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   HYPRE_IJVectorDestroy(vec[0]);
   HYPRE_IJVectorDestroy(vec[1]);
   HYPRE_IJMatrixDestroy(mat);
   hypredrv_IntArrayDestroy(&dofmap);
}
#endif

static void
test_mgr_scaled_frelax_and_minimal_apply(void)
{
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   /* Minimal 1x1 MGR create/setup/apply/destroy */
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels = 1;
      IntArray *dofmap    = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, (int[]){0}, &dofmap);
      HYPRE_Precon precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap, NULL, &precon, NULL, 0, NULL);
      HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(1.0);
      HYPRE_IJVector b   = create_test_ijvector_1x1(1.0);
      HYPRE_IJVector x   = create_test_ijvector_1x1(0.0);
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat, NULL, NULL);
      hypredrv_PreconApply(precon, (HYPRE_Matrix)mat, (HYPRE_Vector)b, (HYPRE_Vector)x);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconDestroy(&precon, NULL, 0);
      HYPRE_IJVectorDestroy(x);
      HYPRE_IJVectorDestroy(b);
      HYPRE_IJMatrixDestroy(mat);
      hypredrv_IntArrayDestroy(&dofmap);
   }
#endif

#if HYPRE_CHECK_MIN_VERSION(30100, 0)
   /* Equil wrapper factory admission */
   {
      HYPRE_Solver inner = NULL;
      ASSERT_EQ(HYPRE_BoomerAMGCreate(&inner), 0);
      ASSERT_NULL(hypredrv_MGRFRelaxEquilWrapperCreate(MPI_COMM_NULL, inner));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
      hypredrv_ErrorStateReset();
      ASSERT_NULL(hypredrv_MGRFRelaxEquilWrapperCreate(MPI_COMM_SELF, NULL));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
      hypredrv_ErrorStateReset();
      ASSERT_EQ(HYPRE_BoomerAMGCreate(&inner), 0);
      hypre_SolverSetup((hypre_Solver *)inner) = NULL;
      ASSERT_NULL(hypredrv_MGRFRelaxEquilWrapperCreate(MPI_COMM_SELF, inner));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
      hypredrv_ErrorStateReset();
      ASSERT_EQ(HYPRE_GetError(), 0);
   }

   /* Equil wrapper owns failed setup inputs */
   for (int failure = 1; failure <= 2; failure++)
   {
      HYPRE_Solver inner = NULL;
      ASSERT_EQ(HYPRE_BoomerAMGCreate(&inner), 0);
      ASSERT_EQ(HYPRE_BoomerAMGSetMaxIter(inner, 1), 0);
      ASSERT_EQ(HYPRE_BoomerAMGSetTol(inner, 0.0), 0);
      equil_native_setup                       = hypre_SolverSetup((hypre_Solver *)inner);
      hypre_SolverSetup((hypre_Solver *)inner) = equil_child_setup_failure;
      equil_setup_failure_mode                 = 0;
      HYPRE_Solver wrapper = hypredrv_MGRFRelaxEquilWrapperCreate(MPI_COMM_SELF, inner);
      ASSERT_NOT_NULL(wrapper);
      hypre_Solver  *base   = (hypre_Solver *)wrapper;
      HYPRE_IJMatrix A      = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJMatrix next_A = create_test_ijmatrix_1x1(9.0);
      HYPRE_IJVector b      = create_test_ijvector_1x1(2.0);
      HYPRE_IJVector x      = create_test_ijvector_1x1(0.0);
      void          *nA = NULL, *nNextA = NULL, *nb = NULL, *nx = NULL;
      ASSERT_EQ(HYPRE_IJMatrixGetObject(A, &nA), 0);
      ASSERT_EQ(HYPRE_IJMatrixGetObject(next_A, &nNextA), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(b, &nb), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(x, &nx), 0);
      ASSERT_EQ(hypre_SolverSetup(base)(wrapper, (HYPRE_Matrix)nA, NULL, NULL), 0);
      hypre_ParCSRMatrix *first = hypre_ParAMGDataAArray((hypre_ParAMGData *)inner)[0];
      equil_setup_failure_mode  = failure;
      ASSERT_NE(hypre_SolverSetup(base)(wrapper, (HYPRE_Matrix)nNextA, NULL, NULL), 0);
      hypre_ParCSRMatrix *retained = hypre_ParAMGDataAArray((hypre_ParAMGData *)inner)[0];
      if (failure == 1) ASSERT_PTR_EQ(retained, first);
      else ASSERT_TRUE(retained != first);
      ASSERT_EQ_DOUBLE(hypre_CSRMatrixData(hypre_ParCSRMatrixDiag(retained))[0], 1.0,
                       1e-12);
      HYPRE_ClearAllErrors();
      ASSERT_NE(
         hypre_SolverSolve(base)(wrapper, NULL, (HYPRE_Vector)nb, (HYPRE_Vector)nx), 0);
      HYPRE_ClearAllErrors();
      if (failure == 1)
      {
         equil_setup_failure_mode = 0;
         ASSERT_EQ(hypre_SolverSetup(base)(wrapper, (HYPRE_Matrix)nNextA, NULL, NULL), 0);
      }
      HYPRE_IJMatrixDestroy(A);
      HYPRE_IJMatrixDestroy(next_A);
      if (failure == 1)
      {
         ASSERT_EQ(
            hypre_SolverSolve(base)(wrapper, NULL, (HYPRE_Vector)nb, (HYPRE_Vector)nx),
            0);
         HYPRE_BigInt  row   = 0;
         HYPRE_Complex value = 0.0;
         ASSERT_EQ(HYPRE_IJVectorGetValues(x, 1, &row, &value), 0);
         ASSERT_EQ_DOUBLE(value, 2.0 / 9.0, TEST_REAL_TOL);
      }
      ASSERT_EQ(hypredrv_MGRFRelaxEquilWrapperDestroy(wrapper), 0);
      HYPRE_IJVectorDestroy(b);
      HYPRE_IJVectorDestroy(x);
   }
#endif

#if HYPRE_CHECK_MIN_VERSION(30100, 5)
   /* Repeated scaled F-relax setup with coarse reuse */
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                                       = 2;
      args.mgr.level[0].f_dofs.size                             = 1;
      args.mgr.level[0].f_dofs.data[0]                          = 0;
      args.mgr.level[0].f_relaxation.type                       = 2;
      args.mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 1;
      args.mgr.level[0].f_relaxation.amg.max_iter               = 1;
      args.mgr.level[0].g_relaxation.type                       = -1;
      args.mgr.coarsest_level.type                              = 0;
      args.mgr.coarsest_level.amg.max_iter                      = 1;
      precon_test_set_static_mgr_component_reuse(&args.mgr.coarsest_level.reuse, 1);

      IntArray *dofmap = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 4, (int[]){0, 1, 0, 1}, &dofmap);
      HYPRE_Precon precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap, NULL, &precon, NULL, 0, NULL);
      HYPRE_IJMatrix mat = precon_test_ij_matrix_4x4();
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat, NULL, NULL);
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat, NULL, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconDestroy(&precon, NULL, 0);
      HYPRE_IJMatrixDestroy(mat);
      hypredrv_IntArrayDestroy(&dofmap);
   }

   /* Scaled F-relax output matches unscaled on exact 2x2 F block */
   {
      HYPRE_Complex x_plain[4] = {0}, x_scaled[4] = {0};
      precon_test_apply_scaled_frelax(0, x_plain);
      precon_test_apply_scaled_frelax(1, x_scaled);
      for (int i = 0; i < 4; i++)
      {
         ASSERT_TRUE(x_plain[i] != 0.0);
         ASSERT_EQ_DOUBLE(x_scaled[i], x_plain[i], TEST_REAL_TOL * fabs(x_plain[i]));
      }
   }
#endif
}

static IntArray *
precon_test_intarray_plain_data_only(int n, const int *vals)
{
   IntArray *a = hypredrv_IntArrayCreate((size_t)n);
   memcpy(a->data, vals, (size_t)n * sizeof(int));
   return a;
}

/* One reduction level whose settings satisfy the refined-interpolation, injection
 * and matched-coupling requirements. */
static void
mgr_feature_args(MGR_args *mgr, IntArray *dofmap)
{
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, mgr);
   mgr->num_levels                                       = 2;
   mgr->level[0].f_dofs.size                             = 1;
   mgr->level[0].f_dofs.data[0]                          = 0;
   mgr->level[0].prolongation_type                       = 2;
   mgr->level[0].restriction_type                        = 0;
   mgr->level[0].coarse_level_type                       = 0;
   mgr->level[0].f_relaxation.type                       = 2;
   mgr->level[0].f_relaxation.num_sweeps                 = 1;
   mgr->level[0].f_relaxation.symmetric_diagonal_scaling = 1;
   mgr->level[0].f_relaxation.amg.max_iter               = 1;
   mgr->level[0].f_relaxation.amg.tolerance              = 0.0;
   mgr->level[0].g_relaxation.type                       = -1;
   hypredrv_MGRSetDofmap(mgr, dofmap);
}

/* Settings that no hypre build accepts, and settings that need a feature this
 * hypre may lack: both must be reported, never ignored. */
static void
test_mgr_feature_requirements(void)
{
   IntArray *dofmap = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 1}, &dofmap);
   for (int c = 0; c < 26; c++)
   {
      MGR_args mgr;
      mgr_feature_args(&mgr, dofmap);
      MGRlvl_args       *lv = &mgr.level[0];
      MGRComponent_args *fr = &lv->f_relaxation;
      if (c < 11) lv->matched_f_backsolve = 1;
      else if (c < 16) lv->matched_q = 1;
      else if (c < 21) mgr.interp_sweeps = 1;
      else if (c < 24) mgr.injection_upcycle = 1;
      if (c >= 11 && c < 16) fr->type = 7;
      switch (c)
      {
         case 0:
            fr->type = 7;
            break;
         case 1:
            fr->num_sweeps = 2;
            break;
         case 2:
            fr->symmetric_diagonal_scaling = 0;
            break;
         case 3:
            fr->amg.max_iter = 2;
            break;
         case 4:
            fr->amg.tolerance = 0.1;
            break;
         case 5:
            lv->g_relaxation.type = 7;
            break;
         case 6:
            lv->g_relaxation.use_krylov = 1;
            break;
         case 7:
            lv->restriction_type = 1;
            break;
         case 8:
            lv->coarse_level_type = 1;
            break;
         case 9:
            lv->prolongation_type = 0;
            break;
         case 10:
            fr->reuse.present = 1;
            break;
         case 11:
            fr->type = 2;
            break;
         case 12:
            fr->num_sweeps = 2;
            break;
         case 13:
            lv->g_relaxation.type = 7;
            break;
         case 14:
            lv->restriction_type = 1;
            break;
         case 15:
            mgr.pmax = 0;
            break;
         case 16:
            lv->prolongation_type = 12;
            break;
         case 17:
            lv->prolongation_type = 14;
            break;
         case 18:
            lv->restriction_type = 1;
            break;
         case 19:
            mgr.pmax = 0;
            break;
         case 20:
            lv->prolongation_type = 15;
            break;
         case 21:
            fr->num_sweeps = 0;
            break;
         case 22:
            fr->type = -1;
            break;
         case 23:
            lv->restriction_type = 1;
            break;
         case 24:
            mgr.interp_sweeps = -1;
            break;
         case 25:
            lv->matched_f_backsolve = 3;
            break;
         default:
            break;
      }
      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_SELF, &mgr, &precon, NULL, 0);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(precon);
      hypredrv_MGRDestroyCachedSolvers(&mgr, 1);
      free(mgr.point_marker_data);
   }
   hypredrv_ErrorCodeResetAll();
   hypredrv_IntArrayDestroy(&dofmap);
}

static void
test_mgr_matched_schur_and_interp_validation(void)
{
   /* 1. Depth cap */
   {
      MGR_args *chain = calloc(MAX_MGR_LEVELS + 1, sizeof(*chain));
      ASSERT_NOT_NULL(chain);
      for (int i = 0; i <= MAX_MGR_LEVELS; i++)
      {
         hypredrv_FieldDefaults(&hypredrv_MGRSchema, &chain[i]);
         chain[i].num_levels = 2;
         if (i < MAX_MGR_LEVELS) chain[i].level[0].f_relaxation.mgr = &chain[i + 1];
      }
      ASSERT_FALSE(hypredrv_MGRHasMatchedSchurGMRES1(&chain[0]));
      chain[MAX_MGR_LEVELS - 1].level[0].matched_f_backsolve = 2;
      ASSERT_TRUE(hypredrv_MGRHasMatchedSchurGMRES1(&chain[0]));
      free(chain);
   }

   /* 2. interp_weight & block interp validation */
   {
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels                 = 2;
      mgr.level[0].f_dofs.size       = 1;
      mgr.level[0].f_dofs.data[0]    = 0;
      mgr.level[0].f_relaxation.type = 7;
      mgr.level[0].g_relaxation.type = -1;
      IntArray *dofmap               = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 1}, &dofmap);
      hypredrv_MGRSetDofmap(&mgr, dofmap);

      mgr.interp_sweeps   = 0;
      mgr.interp_weight   = 0.0;
      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_MGRDestroy(precon);
      hypredrv_MGRDestroyCachedSolvers(&mgr, 1);
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;

      mgr.num_levels         = 3;
      mgr.level[1].matched_q = 3;
      precon                 = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
#if HYPREDRV_HAS_MGR_DEV_FEATURES
      for (int type = 12; type <= 14; type++)
      {
         mgr.interp_sweeps              = 1;
         mgr.interp_weight              = 1.0;
         mgr.pmax                       = 1;
         mgr.level[0].prolongation_type = type;
         precon                         = NULL;
         hypredrv_ErrorCodeResetAll();
         hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
         ASSERT_TRUE(hypredrv_ErrorCodeActive());
         free(mgr.point_marker_data);
         mgr.point_marker_data = NULL;
      }
#endif
      hypredrv_IntArrayDestroy(&dofmap);
   }

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   const int vals[2] = {0, 1};
   IntArray *dofmap  = precon_test_intarray_plain_data_only(2, vals);

#if HYPREDRV_HAS_MGR_DEV_FEATURES
   /* 3. matched_f_backsolve mode 1 & mode 2 + nested detection + absent compaction */
   for (int mode = 1; mode <= 2; mode++)
   {
      int nvariants = (mode == 1) ? 8 : 6;
      for (int variant = 0; variant < nvariants; variant++)
      {
         MGR_args mgr;
         hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
         mgr.num_levels = 2;
         hypredrv_MGRSetDofmap(&mgr, dofmap);
         mgr.level[0].f_dofs.size                             = 1;
         mgr.level[0].f_dofs.data[0]                          = 0;
         mgr.level[0].prolongation_type                       = 2;
         mgr.level[0].restriction_type                        = 0;
         mgr.level[0].coarse_level_type                       = 0;
         mgr.level[0].matched_f_backsolve                     = mode;
         mgr.level[0].f_relaxation.type                       = 2;
         mgr.level[0].f_relaxation.num_sweeps                 = 1;
         mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 1;
         mgr.level[0].f_relaxation.amg.max_iter               = 1;
         mgr.level[0].f_relaxation.amg.tolerance              = 0.0;
         mgr.level[0].g_relaxation.type                       = -1;
         mgr.coarsest_level.type                              = 0;
         mgr.coarsest_level.amg.max_iter                      = 1;
         mgr.coarsest_level.amg.tolerance                     = 0.0;
         if (mode == 1)
         {
            switch (variant)
            {
               case 1:
                  mgr.cycle_smooth_pos = 3;
                  break;
               case 2:
                  mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 0;
                  break;
               case 3:
                  mgr.level[0].f_relaxation.amg.max_iter = 2;
                  break;
               case 4:
                  mgr.level[0].matched_q = 1;
                  break;
               case 5:
                  mgr.coarse_th = 1.0e-6;
                  break;
               case 6:
                  mgr.level[0].g_relaxation.type = 7;
                  break;
               case 7:
                  mgr.num_levels              = 3;
                  mgr.level[1].f_dofs.size    = 1;
                  mgr.level[1].f_dofs.data[0] = 1;
                  break;
            }
         }
         else
         {
            switch (variant)
            {
               case 1:
                  mgr.coarsest_level.type = 32;
                  break;
               case 2:
                  mgr.coarsest_level.amg.max_iter = 2;
                  break;
               case 3:
                  mgr.coarsest_level.amg.tolerance = 1.0e-6;
                  break;
               case 4:
                  mgr.coarsest_level.use_krylov = 1;
                  break;
               case 5:
                  mgr.coarsest_level.reuse.present = 1;
                  break;
            }
         }
         HYPRE_Solver precon = NULL;
         hypredrv_ErrorCodeResetAll();
         hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
         ASSERT_EQ(hypredrv_ErrorCodeActive() ? 1 : 0, variant == 0 ? 0 : 1);
         if (precon) HYPRE_MGRDestroy(precon);
         hypredrv_MGRDestroyCachedSolvers(&mgr, precon != NULL);
         free(mgr.point_marker_data);
      }
   }
   {
      MGR_args outer, nested;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &outer);
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &nested);
      outer.num_levels = nested.num_levels = 2;
      ASSERT_FALSE(hypredrv_MGRHasMatchedSchurGMRES1(&outer));
      nested.level[0].matched_f_backsolve = 2;
      outer.level[0].f_relaxation.mgr     = &nested;
      ASSERT_TRUE(hypredrv_MGRHasMatchedSchurGMRES1(&outer));
      outer.level[0].f_relaxation.mgr = NULL;
   }
#endif

   /* 4. matched_afsai validation & absent F-label compaction */
   for (int variant = 0; variant < 3; variant++)
   {
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels = 2;
      mgr.pmax       = (variant == 1) ? 3 : 4;
      hypredrv_MGRSetDofmap(&mgr, dofmap);
      mgr.level[0].f_dofs.size             = 1;
      mgr.level[0].f_dofs.data[0]          = 0;
      mgr.level[0].prolongation_type       = 2;
      mgr.level[0].restriction_type        = 0;
      mgr.level[0].coarse_level_type       = 0;
      mgr.level[0].matched_q               = (variant == 2) ? 3 : 2;
      mgr.level[0].f_relaxation.type       = 7;
      mgr.level[0].f_relaxation.num_sweeps = 1;
      mgr.level[0].g_relaxation.type       = -1;
      HYPRE_Solver precon                  = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
#if HYPREDRV_HAS_MGR_DEV_FEATURES && !defined(HYPRE_COMPLEX)
      ASSERT_EQ(hypredrv_ErrorCodeActive() ? 1 : 0, variant == 0 ? 0 : 1);
#else
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(precon);
#endif
      if (precon) HYPRE_MGRDestroy(precon);
      hypredrv_MGRDestroyCachedSolvers(&mgr, precon != NULL);
      free(mgr.point_marker_data);
   }

   for (int kind = 0; kind < 2; kind++)
   {
      const int absent_vals[1] = {1};
      IntArray *absent_dm      = precon_test_intarray_plain_data_only(1, absent_vals);
      MGR_args  mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels = 2;
      hypredrv_MGRSetDofmap(&mgr, absent_dm);
      mgr.level[0].f_dofs.size    = 1;
      mgr.level[0].f_dofs.data[0] = 0;
      if (kind == 0) mgr.level[0].matched_f_backsolve = 1;
      else mgr.level[0].matched_q = 2;
      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(precon);
      HYPRE_MGRDestroy(precon);
      hypredrv_MGRDestroyCachedSolvers(&mgr, 1);
      free(mgr.point_marker_data);
      hypredrv_IntArrayDestroy(&absent_dm);
   }
   hypredrv_IntArrayDestroy(&dofmap);
#endif
}

static HYPREDRV_MAYBE_UNUSED void
precon_test_configure_compacted_coarse_mgr(precon_args *args, HYPRE_Int coarse_type)
{
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, args);
   args->mgr.num_levels                 = 3;
   args->mgr.level[0].f_dofs.data[0]    = 99;
   args->mgr.level[0].f_dofs.size       = 1;
   args->mgr.level[0].f_relaxation.type = 0;
   args->mgr.level[1].f_dofs.data[0]    = 0;
   args->mgr.level[1].f_dofs.size       = 1;
   args->mgr.level[1].f_relaxation.type = 0;
   args->mgr.level[1].coarse_level_type = coarse_type;
}

static void
test_mgr_coarsest_level_and_yaml_edges(void)
{
   IntArray *dofmap1 = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, (int[]){0}, &dofmap1);

   /* 1. Unknown coarsest solver & out-of-range level count */
   {
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels          = 1;
      mgr.coarsest_level.type = 999;
      mgr.dofmap              = dofmap1;
      HYPRE_Solver solver     = NULL;
      hypredrv_ErrorStateReset();
      hypredrv_MGRCreate(MPI_COMM_SELF, &mgr, &solver, NULL, 0);
      ASSERT_NULL(solver);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
      ASSERT_NULL(mgr.csolver);

      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels = MAX_MGR_LEVELS + 8;
      hypredrv_MGRSetDofmap(&mgr, dofmap1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &solver, NULL, 0);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      int nf = -1, ng = -1, nc = -1;
      hypredrv_MGRCountCachedSolvers(&mgr, &nf, &ng, &nc);
      ASSERT_EQ(nf + ng + nc, 0);
      hypredrv_ErrorStateReset();
   }

   /* 2. MGRCoarseSolverAttach owns replacement across AMG/ILU/FSAI/Schwarz */
   {
      MGR_args args;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &args);
      args.num_levels                  = 1;
      args.coarsest_level.type         = -1;
      args.coarsest_level.amg.max_iter = 0;
      args.dofmap                      = dofmap1;
      HYPRE_Solver parent              = NULL;
      hypredrv_MGRCreate(MPI_COMM_SELF, &args, &parent, NULL, 0);
      ASSERT_EQ(args.coarsest_level.type, 0);
      ASSERT_EQ(args.coarsest_level.amg.max_iter, 1);
      HYPRE_Solver original = args.csolver;
      ASSERT_TRUE(hypredrv_MGRCoarseSolverAttach(&args, parent, 0, NULL, 0));
      ASSERT_PTR_EQ(args.csolver, original);

      args.coarsest_level.type = 999;
      ASSERT_FALSE(hypredrv_MGRCoarseSolverAttach(&args, parent, 1, NULL, 0));
      ASSERT_PTR_EQ(args.csolver, original);
      hypredrv_ErrorStateReset();
      args.coarsest_level.type = 0;

      HYPRE_IJMatrix matrix   = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJVector rhs      = create_test_ijvector_1x1(1.0);
      HYPRE_IJVector solution = create_test_ijvector_1x1(0.0);
      void          *A = NULL, *b = NULL, *x = NULL;
      ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &A), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(rhs, &b), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(solution, &x), 0);
      ASSERT_EQ(HYPRE_MGRSetup(parent, A, b, x), 0);
      ASSERT_EQ(hypredrv_MGRSolve(&args, parent, A, b, x), 0);
      HYPRE_BigInt  row   = 0;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(solution, 1, &row, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-12);

      const HYPRE_Int methods[] = {
         0,
         32,
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
         33,
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
         MGR_SOLVER_TYPE_SCHWARZ,
#endif
      };
      for (size_t i = 0; i < sizeof(methods) / sizeof(*methods); i++)
      {
         ASSERT_EQ(HYPRE_MGRDestroy(parent), 0);
         parent = NULL;
         hypredrv_MGRCreate(MPI_COMM_SELF, &args, &parent, NULL, 0);
         HYPRE_Solver previous    = args.csolver;
         args.coarsest_level.type = methods[i];
         switch (methods[i])
         {
            case 0:
               hypredrv_FieldDefaults(&hypredrv_AMGSchema, &args.coarsest_level.amg);
               args.coarsest_level.amg.max_iter = 0;
               break;
            case 32:
               hypredrv_FieldDefaults(&hypredrv_ILUSchema, &args.coarsest_level.ilu);
               args.coarsest_level.ilu.max_iter = 0;
               break;
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
            case 33:
               hypredrv_FieldDefaults(&hypredrv_FSAISchema, &args.coarsest_level.fsai);
               break;
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
            case MGR_SOLVER_TYPE_SCHWARZ:
               hypredrv_FieldDefaults(&hypredrv_SchwarzSchema,
                                      &args.coarsest_level.schwarz);
               args.coarsest_level.schwarz.max_iter = 0;
               break;
#endif
         }
         ASSERT_TRUE(hypredrv_MGRCoarseSolverAttach(&args, parent, 1, NULL, 0));
         ASSERT_TRUE(args.csolver != previous);
         ASSERT_EQ(args.csolver_type, methods[i]);
         ASSERT_EQ(HYPRE_ParVectorSetConstantValues(x, 0.0), 0);
         ASSERT_EQ(HYPRE_MGRSetup(parent, A, b, x), 0);
         ASSERT_EQ(hypredrv_MGRSolve(&args, parent, A, b, x), 0);
         ASSERT_EQ(HYPRE_IJVectorGetValues(solution, 1, &row, &value), 0);
         ASSERT_EQ_DOUBLE(value, 0.25, 1e-12);
      }
      NestedKrylov_args staged;
      hypredrv_NestedKrylovSetDefaultArgs(&staged);
      args.coarsest_level.type       = 999;
      args.coarsest_level.use_krylov = 1;
      args.coarsest_level.krylov     = &staged;
      hypredrv_MGRDestroy(&args, &parent, 1);
      ASSERT_NULL(args.csolver);
      ASSERT_EQ(args.csolver_type, -1);
      HYPRE_IJMatrixDestroy(matrix);
      HYPRE_IJVectorDestroy(rhs);
      HYPRE_IJVectorDestroy(solution);
   }

   /* 3. Coarsest level type replacement & FSAI destroy via MGRCreate */
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
   {
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels = 1;
      hypredrv_MGRSetDofmap(&mgr, dofmap1);
      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_EQ(mgr.csolver_type, 0);
      HYPRE_MGRDestroy(precon);
      free(mgr.point_marker_data);
      mgr.point_marker_data   = NULL;
      mgr.coarsest_level.type = 33;
      hypredrv_FieldDefaults(&hypredrv_FSAISchema, &mgr.coarsest_level.fsai);
      precon = NULL;
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_EQ(mgr.csolver_type, 33);
      HYPRE_MGRDestroy(precon);
      hypredrv_MGRDestroyCachedSolvers(&mgr, 1);
      ASSERT_NULL(mgr.csolver);
      free(mgr.point_marker_data);
   }
#endif

   /* 4. MGRSetArgsFromYAML: wrapped level index, num_levels > max, key order */
   {
      MGR_args  mgr;
      YAMLnode *root   = hypredrv_YAMLnodeCreate("mgr", "", 0);
      YAMLnode *levels = add_child(root, "level", "", 1);
      add_child(levels, "4294967296", "", 2);
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      hypredrv_ErrorCodeResetAll();
      hypredrv_FieldParse(&hypredrv_MGRSchema, &mgr, root, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(mgr.num_levels, 0);
      hypredrv_YAMLnodeDestroy(root);

      root = hypredrv_YAMLnodeCreate("mgr", "", 0);
      add_child(root, "num_levels", "40", 1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_FieldParse(&hypredrv_MGRSchema, &mgr, root, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_YAMLnodeDestroy(root);

      for (int before = 0; before < 2; before++)
      {
         for (int consistent = 0; consistent < 2; consistent++)
         {
            hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
            root                = hypredrv_YAMLnodeCreate("mgr", "", 0);
            const char *nlevels = consistent ? "2" : "3";
            if (before) add_child(root, "num_levels", nlevels, 1);
            levels = add_child(root, "level", "", 1);
            add_child(levels, "0", "", 2);
            add_child(root, "coarsest_level", "amg", 1);
            if (!before) add_child(root, "num_levels", nlevels, 1);
            hypredrv_ErrorCodeResetAll();
            hypredrv_FieldParse(&hypredrv_MGRSchema, &mgr, root, NULL);
            ASSERT_EQ(hypredrv_ErrorCodeActive() ? 1 : 0, consistent ? 0 : 1);
            ASSERT_EQ(mgr.num_levels, 2);
            hypredrv_YAMLnodeDestroy(root);
         }
      }
      hypredrv_ErrorCodeResetAll();
   }

   /* 5. User coarse matrix validation & compaction */
#if HYPRE_CHECK_MIN_VERSION(30100, 77)
   {
      IntArray *dofmap3 = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, (int[]){0, 1, 2}, &dofmap3);
      HYPRE_IJMatrix assembled   = precon_test_ij_matrix_2x2();
      HYPRE_IJMatrix unassembled = NULL;
      ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 1, 0, 1, &unassembled), 0);
      ASSERT_EQ(HYPRE_IJMatrixSetObjectType(unassembled, HYPRE_PARCSR), 0);
      hypredrv_MatrixSlot slots[MAX_MGR_LEVELS - 1] = {0};
      PreconOperators     ops                       = {0};
      ops.coarse_schur                              = slots;
      precon_args  args;
      HYPRE_Precon precon = NULL;

      precon_test_configure_compacted_coarse_mgr(&args, 6);
      slots[1].handle = (HYPRE_Matrix)assembled;
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap3, NULL, &precon, NULL, 0, &ops);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconDestroy(&precon, NULL, 0);

      precon_test_configure_compacted_coarse_mgr(&args, 6);
      slots[1].handle = (HYPRE_Matrix)unassembled;
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap3, NULL, &precon, NULL, 0, &ops);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);

      precon_test_configure_compacted_coarse_mgr(&args, 0);
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap3, NULL, &precon, NULL, 0, &ops);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconDestroy(&precon, NULL, 0);

      HYPRE_IJMatrixDestroy(unassembled);
      HYPRE_IJMatrixDestroy(assembled);
      hypredrv_IntArrayDestroy(&dofmap3);
   }
#endif

   hypredrv_IntArrayDestroy(&dofmap1);
}

static void
test_mgr_nested_solvers_and_destroy_variants(void)
{
   IntArray *dofmap1 = NULL, *dofmap3 = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, (int[]){0}, &dofmap1);
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, (int[]){0, 1, 2}, &dofmap3);

   /* 1. Coarsest solver destroy variants (AMG, ILU, SuperLU, use_krylov without ptr,
    *    near-null vector) */
   {
      precon_args     args;
      HYPRE_Precon    precon   = NULL;
      const HYPRE_Int ctypes[] = {
         0,
         32,
#ifdef HYPRE_USING_DSUPERLU
         29,
#endif
      };
      for (size_t i = 0; i < sizeof(ctypes) / sizeof(ctypes[0]); i++)
      {
         hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
         args.mgr.num_levels          = 1;
         args.mgr.coarsest_level.type = ctypes[i];
         if (ctypes[i] == 0)
            hypredrv_FieldDefaults(&hypredrv_AMGSchema, &args.mgr.coarsest_level.amg);
         else if (ctypes[i] == 32)
            hypredrv_FieldDefaults(&hypredrv_ILUSchema, &args.mgr.coarsest_level.ilu);
         hypredrv_ErrorCodeResetAll();
         hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap1, NULL, &precon, NULL, 0,
                               NULL);
         ASSERT_NOT_NULL(precon);
         hypredrv_PreconDestroy(&precon, NULL, 0);
         ASSERT_NULL(precon);
      }

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                = 1;
      args.mgr.coarsest_level.use_krylov = 1;
      args.mgr.coarsest_level.krylov     = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap1, NULL, &precon, NULL, 0, NULL);
      ASSERT_NOT_NULL(precon);
      hypredrv_PreconDestroy(&precon, NULL, 0);

      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels   = 1;
      HYPRE_IJVector vec_nn = create_test_ijvector_1x1(1.0);
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap1, vec_nn, &precon, NULL, 0,
                            NULL);
      ASSERT_NOT_NULL(precon);
      hypredrv_PreconDestroy(&precon, NULL, 0);
      HYPRE_IJVectorDestroy(vec_nn);
#endif
   }

   /* 2. MGRForgetCachedSolvers destroys projected RBMs */
   {
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels                         = 2;
      mgr.level[0].f_relaxation.type         = 2;
      mgr.level[0].f_relaxation.amg.num_rbms = 1;
      ASSERT_EQ(HYPRE_ParVectorCreate(MPI_COMM_SELF, 1, NULL,
                                      &mgr.level[0].f_relaxation.amg.rbms[0]),
                0);
      ASSERT_EQ(HYPRE_ParVectorInitialize(mgr.level[0].f_relaxation.amg.rbms[0]), 0);
      mgr.csolver = mgr.frelax[0] = mgr.grelax[0] = (HYPRE_Solver)(uintptr_t)1;
      hypredrv_MGRForgetCachedSolvers(&mgr);
      ASSERT_EQ(mgr.level[0].f_relaxation.amg.num_rbms, 0);
      ASSERT_NULL(mgr.csolver);
      ASSERT_NULL(mgr.frelax[0]);
      ASSERT_NULL(mgr.grelax[0]);
   }

   /* 3. Coarsest Krylov nested + F-relax Krylov nested + G-relax Krylov nested */
#if HYPRE_CHECK_MIN_VERSION(30100, 2)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                 = 2;
      args.mgr.level[0].f_dofs.data[0]    = 0;
      args.mgr.level[0].f_dofs.size       = 1;
      args.mgr.level[0].f_relaxation.type = 0;
      IntArray *dofmap2                   = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){0, 1}, &dofmap2);
      static const HYPRE_Complex vals2[6][2] = {
         {0, 0}, {0, 0}, {0, 0}, {1, 0}, {2, 0}, {3, 0},
      };
      HYPRE_IJVector vec_nn              = precon_test_ij_multivector(2, 6, &vals2[0][0]);
      args.mgr.coarsest_level.use_krylov = 1;
      NestedKrylov_args *nk              = malloc(sizeof(*nk));
      hypredrv_NestedKrylovSetDefaultArgs(nk);
      nk->is_set        = 1;
      nk->solver.method = SOLVER_GMRES;
      hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_GMRES, &nk->solver);
      nk->solver.max_iter = 2;
      nk->has_precon      = 1;
      nk->precon.method   = PRECON_BOOMERAMG;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &nk->precon);
      nk->precon.amg.max_iter         = 1;
      nk->precon.amg.coarsening.nodal = 1;
      args.mgr.coarsest_level.krylov  = nk;
      HYPRE_Precon precon             = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap2, vec_nn, &precon, NULL, 0,
                            NULL);
      ASSERT_NOT_NULL(precon);
      ASSERT_EQ(nk->precon.amg.interp_vec_variant, 1);
      ASSERT_EQ(nk->precon.amg.num_rbms, 0);
      hypredrv_PreconDestroy(&precon, NULL, 0);
      hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
      HYPRE_IJVectorDestroy(vec_nn);
      hypredrv_IntArrayDestroy(&dofmap2);
   }
#endif

#if HYPRE_CHECK_MIN_VERSION(23100, 9)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      static const HYPRE_Complex vals3[6][3] = {
         {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0},
      };
      HYPRE_IJVector vec_nn            = precon_test_ij_multivector(3, 6, &vals3[0][0]);
      args.mgr.num_levels              = 2;
      args.mgr.level[0].f_dofs.size    = 1;
      args.mgr.level[0].f_dofs.data[0] = 0;
      args.mgr.level[0].f_relaxation.type       = 7;
      args.mgr.level[0].f_relaxation.use_krylov = 1;
      NestedKrylov_args *nk                     = malloc(sizeof(*nk));
      hypredrv_NestedKrylovSetDefaultArgs(nk);
      nk->is_set        = 1;
      nk->solver.method = SOLVER_GMRES;
      hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_GMRES, &nk->solver);
      nk->solver.max_iter = 2;
      nk->has_precon      = 1;
      nk->precon.method   = PRECON_BOOMERAMG;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &nk->precon);
      nk->precon.amg.max_iter               = 1;
      nk->precon.amg.coarsening.nodal       = 1;
      args.mgr.level[0].f_relaxation.krylov = nk;
      HYPRE_Precon precon                   = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap3, vec_nn, &precon, NULL, 0,
                            NULL);
      ASSERT_NOT_NULL(precon);
      AMG_args *amg = &nk->precon.amg;
      ASSERT_EQ(amg->num_rbms, 3);
      HYPRE_ParVector proj[3] = {amg->rbms[0], amg->rbms[1], amg->rbms[2]};
      hypredrv_MGRRefreshComponentsForSetup(&args.mgr, precon->main, NULL, NULL, 1);
      for (int i = 0; i < 3; i++) ASSERT_TRUE(amg->rbms[i] == proj[i]);
      hypredrv_PreconDestroy(&precon, NULL, 0);
      hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
      HYPRE_IJVectorDestroy(vec_nn);
   }
#endif

#if HYPRE_CHECK_MIN_VERSION(23100, 8)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                       = 2;
      args.mgr.level[0].f_dofs.size             = 1;
      args.mgr.level[0].f_dofs.data[0]          = 0;
      args.mgr.level[0].f_relaxation.type       = 7;
      args.mgr.level[0].g_relaxation.use_krylov = 1;
      NestedKrylov_args *nk                     = malloc(sizeof(*nk));
      hypredrv_NestedKrylovSetDefaultArgs(nk);
      nk->is_set        = 1;
      nk->solver.method = SOLVER_GMRES;
      hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_GMRES, &nk->solver);
      nk->solver.max_iter = 2;
      nk->has_precon      = 1;
      nk->precon.method   = PRECON_BOOMERAMG;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &nk->precon);
      nk->precon.amg.max_iter               = 1;
      args.mgr.level[0].g_relaxation.krylov = nk;
      HYPRE_Precon precon                   = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap3, NULL, &precon, NULL, 0, NULL);
      ASSERT_NOT_NULL(precon);
      hypredrv_PreconDestroy(&precon, NULL, 0);
      hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
   }
#endif

   /* 4. F-relax AMG/ILU/SuperLU, G-relax AMG/ILU, non-first-level ILU reclaim, columped
    */
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                 = 2;
      args.mgr.level[0].f_dofs.size       = 1;
      args.mgr.level[0].f_dofs.data[0]    = 0;
      args.mgr.level[0].f_relaxation.type = 2;
      HYPRE_Precon precon                 = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap3, NULL, &precon, NULL, 0, NULL);
      hypredrv_PreconDestroy(&precon, NULL, 0);
   }
#endif

#if HYPRE_CHECK_MIN_VERSION(23200, 14)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                 = 2;
      args.mgr.level[0].f_dofs.size       = 1;
      args.mgr.level[0].f_dofs.data[0]    = 0;
      args.mgr.level[0].f_relaxation.type = 32;
      hypredrv_FieldDefaults(&hypredrv_ILUSchema, &args.mgr.level[0].f_relaxation.ilu);
      HYPRE_Precon precon = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap3, NULL, &precon, NULL, 0, NULL);
      hypredrv_PreconDestroy(&precon, NULL, 0);

      /* Level 1 F-relax ILU reclaim after HYPRE destroy */
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                 = 3;
      args.mgr.level[0].f_dofs.size       = 1;
      args.mgr.level[0].f_dofs.data[0]    = 0;
      args.mgr.level[0].f_relaxation.type = 7;
      args.mgr.level[1].f_dofs.size       = 1;
      args.mgr.level[1].f_dofs.data[0]    = 1;
      args.mgr.level[1].f_relaxation.type = 32;
      args.mgr.level[0].g_relaxation.type = -1;
      args.mgr.level[1].g_relaxation.type = -1;
      hypredrv_FieldDefaults(&hypredrv_ILUSchema, &args.mgr.level[1].f_relaxation.ilu);
      IntArray *dm4 = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 4, (int[]){0, 1, 2, 3}, &dm4);
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dm4, NULL, &precon, NULL, 0, NULL);
      ASSERT_NOT_NULL(args.mgr.frelax[1]);
      HYPRE_IJMatrix mat4 = precon_test_ij_matrix_4x4();
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat4, NULL, NULL);
      hypredrv_PreconDestroy(&precon, NULL, 0);
      ASSERT_NULL(args.mgr.frelax[1]);
      HYPRE_IJMatrixDestroy(mat4);
      hypredrv_IntArrayDestroy(&dm4);
   }
#endif

#if defined(HYPRE_USING_DSUPERLU) && HYPRE_CHECK_MIN_VERSION(23100, 9)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                 = 2;
      args.mgr.level[0].f_dofs.size       = 1;
      args.mgr.level[0].f_dofs.data[0]    = 0;
      args.mgr.level[0].f_relaxation.type = 29;
      HYPRE_Precon precon                 = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap3, NULL, &precon, NULL, 0, NULL);
      hypredrv_PreconDestroy(&precon, NULL, 0);
   }
#endif

#if HYPRE_CHECK_MIN_VERSION(23100, 8)
   {
      const HYPRE_Int gtypes[2] = {20, 16};
      HYPRE_IJMatrix  mat1      = create_test_ijmatrix_1x1(1.0);
      for (int i = 0; i < 2; i++)
      {
         precon_args args;
         hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
         args.mgr.num_levels                 = 2;
         args.mgr.level[0].f_dofs.size       = 1;
         args.mgr.level[0].f_dofs.data[0]    = 0;
         args.mgr.level[0].f_relaxation.type = 7;
         args.mgr.level[0].g_relaxation.type = gtypes[i];
         if (gtypes[i] == 20)
            hypredrv_FieldDefaults(&hypredrv_AMGSchema,
                                   &args.mgr.level[0].g_relaxation.amg);
         else
            hypredrv_FieldDefaults(&hypredrv_ILUSchema,
                                   &args.mgr.level[0].g_relaxation.ilu);
         HYPRE_Precon precon = NULL;
         hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap3, NULL, &precon, NULL, 0,
                               NULL);
         hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat1, NULL, NULL);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         hypredrv_PreconDestroy(&precon, NULL, 0);
      }
      HYPRE_IJMatrixDestroy(mat1);
   }
#endif

#if HYPRE_CHECK_MIN_VERSION(30200, 1)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                  = 2;
      args.mgr.level[0].f_dofs.size        = 1;
      args.mgr.level[0].f_dofs.data[0]     = 0;
      args.mgr.level[0].restriction_type   = 15;
      args.mgr.level[0].prolongation_type  = 0;
      args.mgr.level[0].coarse_level_type  = 0;
      args.mgr.level[0].f_relaxation.type  = 7;
      args.mgr.level[0].g_relaxation.type  = -1;
      args.mgr.coarsest_level.type         = 0;
      args.mgr.coarsest_level.amg.max_iter = 1;
      IntArray *dm4                        = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 4, (int[]){0, 1, 2, 3}, &dm4);
      HYPRE_Precon precon = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dm4, NULL, &precon, NULL, 0, NULL);
      HYPRE_IJMatrix mat4 = precon_test_ij_matrix_4x4();
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat4, NULL, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconDestroy(&precon, NULL, 0);
      HYPRE_IJMatrixDestroy(mat4);
      hypredrv_IntArrayDestroy(&dm4);
   }
#endif

   /* 5. Nested MGR F-relax dof labels & body-split labels + Nested Krylov inner MGR
    * recreate */
#if HYPRE_CHECK_MIN_VERSION(30100, 5)
   for (int kind = 0; kind < 2; kind++)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                 = 2;
      args.mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      MGR_args *inner                     = malloc(sizeof(*inner));
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, inner);
      inner->num_levels                  = 2;
      inner->level[0].g_relaxation.type  = -1;
      inner->level[0].f_relaxation.type  = 7;
      args.mgr.level[0].f_relaxation.mgr = inner;

      int       n  = (kind == 0) ? 3 : 8;
      IntArray *dm = NULL;
      if (kind == 0)
      {
         args.mgr.level[0].f_dofs = (StackIntArray){.data = {0, 2}, .size = 2};
         inner->level[0].f_dofs   = (StackIntArray){.data = {2}, .size = 1};
         hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, (int[]){0, 1, 2}, &dm);
      }
      else
      {
         args.mgr.level[0].f_dofs =
            (StackIntArray){.data = {0, 1, 2, 3, 4, 5}, .size = 6};
         inner->level[0].f_dofs = (StackIntArray){.data = {0, 1, 2}, .size = 3};
         hypredrv_IntArrayBuild(MPI_COMM_SELF, 8, (int[]){0, 1, 2, 3, 4, 5, 6, 7}, &dm);
      }
      HYPRE_Precon precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dm, NULL, &precon, NULL, 0, NULL);
      HYPRE_IJMatrix mat = precon_test_ij_matrix_diag(n, 1.0);
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat, NULL, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconDestroy(&precon, NULL, 0);
      HYPRE_IJMatrixDestroy(mat);
      hypredrv_IntArrayDestroy(&dm);
      hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
   }
#endif

#if HYPRE_CHECK_MIN_VERSION(23100, 9)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels      = 2;
      args.mgr.level[0].f_dofs = (StackIntArray){.data = {0, 1, 2, 3, 4, 5}, .size = 6};
      args.mgr.level[0].f_relaxation.use_krylov = 1;
      NestedKrylov_args *nk                     = malloc(sizeof(*nk));
      hypredrv_NestedKrylovSetDefaultArgs(nk);
      nk->is_set        = 1;
      nk->solver.method = SOLVER_FGMRES;
      hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_FGMRES, &nk->solver);
      nk->solver.max_iter   = 1;
      nk->solver.krylov_dim = 1;
      nk->has_precon        = 1;
      nk->precon.method     = PRECON_MGR;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &nk->precon);
      MGR_args *inner                   = &nk->precon.mgr;
      inner->num_levels                 = 2;
      inner->level[0].f_dofs            = (StackIntArray){.data = {0, 1, 2}, .size = 3};
      inner->level[0].f_relaxation.type = 2;
      inner->level[0].f_relaxation.amg.max_iter = 1;
      inner->level[0].g_relaxation.type         = -1;
      inner->coarsest_level.type                = 0;
      inner->coarsest_level.amg.max_iter        = 1;
      args.mgr.level[0].f_relaxation.krylov     = nk;
      args.mgr.coarsest_level.type              = 0;
      args.mgr.coarsest_level.amg.max_iter      = 1;
      IntArray *dm8                             = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 8, (int[]){0, 1, 2, 3, 4, 5, 6, 7}, &dm8);
      HYPRE_Precon precon = NULL;
      for (int rep = 0; rep < 2; rep++)
      {
         hypredrv_ErrorCodeResetAll();
         hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dm8, NULL, &precon, NULL, 0, NULL);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_NOT_NULL(inner->frelax[0]);
         ASSERT_NOT_NULL(inner->csolver);
         hypredrv_PreconDestroy(&precon, NULL, 0);
         ASSERT_NULL(precon);
      }
      hypredrv_IntArrayDestroy(&dm8);
      hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
   }
#endif

   hypredrv_IntArrayDestroy(&dofmap3);
   hypredrv_IntArrayDestroy(&dofmap1);
}

/* A component whose hypre solve reads the matrix of its setup is never kept. */
static void
test_mgr_component_reuse_needs_no_setup_matrix(void)
{
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
   for (int c = 0; c < 10; c++)
   {
      bool     reads = (bool)(c % 2);
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels          = 2;
      mgr.num_active_levels   = 1;
      mgr.active_level_map[0] = 0;
      MGRcls_args *coarse     = &mgr.coarsest_level;
      precon_test_set_static_mgr_component_reuse(&coarse->reuse, 100);
      NestedKrylov_args *krylov = NULL;
      if (c / 2 >= 2)
      {
         krylov = (NestedKrylov_args *)calloc(1, sizeof(*krylov));
         hypredrv_NestedKrylovSetDefaultArgs(krylov);
         krylov->has_precon = 1;
         coarse->use_krylov = 1;
         coarse->krylov     = krylov;
      }
      switch (c / 2)
      {
         case 0: /* ILU */
            coarse->type = 32;
            hypredrv_FieldDefaults(&hypredrv_ILUSchema, &coarse->ilu);
            coarse->ilu.type = reads ? 50 : 0;
            break;
         case 1: /* AMG with an ILU smoother */
            coarse->type = 0;
            hypredrv_FieldDefaults(&hypredrv_AMGSchema, &coarse->amg);
            coarse->amg.smoother.type       = 5;
            coarse->amg.smoother.num_levels = 1;
            coarse->amg.smoother.ilu.type   = reads ? 50 : 0;
            break;
         case 2: /* the same two under a nested Krylov solver */
            hypredrv_PreconArgsSetDefaultsForMethod(PRECON_ILU, &krylov->precon);
            krylov->precon.ilu.type = reads ? 50 : 0;
            break;
         case 3:
            hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &krylov->precon);
            krylov->precon.amg.smoother.type       = 5;
            krylov->precon.amg.smoother.num_levels = 1;
            krylov->precon.amg.smoother.ilu.type   = reads ? 50 : 0;
            break;
         default: /* nested MGR with v(1,0) F-relaxation */
            hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &krylov->precon);
            krylov->precon.mgr.num_levels                 = 2;
            krylov->precon.mgr.level[0].f_relaxation.type = reads ? 1 : 7;
            break;
      }
      ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 1);
      ASSERT_EQ(coarse->reuse.warned_type_unsupported, reads);
      hypredrv_MGRSelectCachedSolversToKeep(&mgr, NULL, NULL, 1);
      ASSERT_EQ(mgr.keep_csolver != 0, !reads);
      coarse->krylov     = NULL;
      coarse->use_krylov = 0;
      free(krylov);
   }
#endif
}

static void
test_mgr_component_reuse_refresh_and_failed_setup(void)
{
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   /* 1. Policy, shape, selector, and nested-shape unsupported paths */
   {
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels                 = 2;
      mgr.num_active_levels          = 1;
      mgr.active_level_map[0]        = 0;
      mgr.level[0].f_relaxation.type = 2;
      mgr.level[0].g_relaxation.type = -1;
      mgr.coarsest_level.type        = 0;
      precon_test_set_static_mgr_component_reuse(&mgr.level[0].f_relaxation.reuse, 1);
#if !HYPRE_CHECK_MIN_VERSION(30100, 50)
      ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 0);
      ASSERT_EQ(mgr.level[0].f_relaxation.reuse.warned_runtime_unsupported, 1);
#else
      ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 1);
      mgr.level[0].f_relaxation.reuse.args.policy = PRECON_REUSE_POLICY_ADAPTIVE;
      ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 0);
      ASSERT_EQ(mgr.level[0].f_relaxation.reuse.warned_policy_unsupported, 1);

      mgr.level[0].f_relaxation.reuse.args.policy = PRECON_REUSE_POLICY_STATIC;
      mgr.level[0].f_relaxation.type              = 7;
      ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 0);
      ASSERT_EQ(mgr.level[0].f_relaxation.reuse.warned_type_unsupported, 1);

      mgr.level[0].f_relaxation.reuse.present = 0;
      mgr.level[0].g_relaxation.type          = 16;
      precon_test_set_static_mgr_component_reuse(&mgr.level[0].g_relaxation.reuse, 1);
      ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 1);

      mgr.level[0].g_relaxation.reuse.present = 0;
      mgr.coarsest_level.type                 = 7;
      precon_test_set_static_mgr_component_reuse(&mgr.coarsest_level.reuse, 1);
      ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 0);
      ASSERT_EQ(mgr.coarsest_level.reuse.warned_type_unsupported, 1);

      mgr.coarsest_level.type = 32;
      ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 1);
      mgr.coarsest_level.reuse.present = 0;
      ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 0);
#endif

      /* Nested MGR shape unsupported */
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels                 = 2;
      mgr.num_active_levels          = 1;
      mgr.active_level_map[0]        = 0;
      mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      precon_test_set_static_mgr_component_reuse(&mgr.level[0].f_relaxation.reuse, 1);
      ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 0);
      mgr.keep_frelax[0] = mgr.keep_grelax[0] = mgr.keep_csolver = 1;
      hypredrv_MGRSelectCachedSolversToKeep(&mgr, NULL, NULL, 1);
      ASSERT_EQ(mgr.keep_frelax[0] + mgr.keep_grelax[0] + mgr.keep_csolver, 0);

      /* Static schedule keep selection + CountKeepFlags */
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels                 = 2;
      mgr.num_active_levels          = 1;
      mgr.active_level_map[0]        = 0;
      mgr.level[0].f_relaxation.type = 2;
      mgr.level[0].g_relaxation.type = 16;
      mgr.coarsest_level.type        = 33;
      precon_test_set_static_mgr_component_reuse(&mgr.level[0].f_relaxation.reuse, 1);
      precon_test_set_static_mgr_component_reuse(&mgr.level[0].g_relaxation.reuse, 1);
      precon_test_set_static_mgr_component_reuse(&mgr.coarsest_level.reuse, 1);
      hypredrv_MGRSelectCachedSolversToKeep(&mgr, NULL, NULL, 1);
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
      int kf = -1, kg = -1, kc = -1;
      hypredrv_MGRCountKeepFlags(&mgr, &kf, &kg, &kc);
      ASSERT_EQ(kf, 1);
      ASSERT_EQ(kg, 1);
      ASSERT_EQ(kc, 1);
      hypredrv_MGRSelectCachedSolversToKeep(&mgr, NULL, NULL, 2);
      ASSERT_EQ(mgr.keep_frelax[0] + mgr.keep_grelax[0] + mgr.keep_csolver, 0);
#else
      ASSERT_EQ(mgr.keep_frelax[0] + mgr.keep_grelax[0] + mgr.keep_csolver, 0);
#endif
   }
#endif

#if HYPRE_CHECK_MIN_VERSION(23100, 9) && HYPRE_CHECK_MIN_VERSION(22500, 0)
   /* 2. MGRRefreshComponentsForSetup reuses and rebuilds FSAI handles */
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      IntArray *dofmap = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, (int[]){0, 1, 2}, &dofmap);
      args.mgr.num_levels                 = 2;
      args.mgr.level[0].f_dofs.size       = 1;
      args.mgr.level[0].f_dofs.data[0]    = 0;
      args.mgr.level[0].f_relaxation.type = 33;
      args.mgr.level[0].g_relaxation.type = 33;
      args.mgr.coarsest_level.type        = 33;
      hypredrv_FieldDefaults(&hypredrv_FSAISchema, &args.mgr.level[0].f_relaxation.fsai);
      hypredrv_FieldDefaults(&hypredrv_FSAISchema, &args.mgr.level[0].g_relaxation.fsai);
      hypredrv_FieldDefaults(&hypredrv_FSAISchema, &args.mgr.coarsest_level.fsai);
      HYPRE_Precon precon = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap, NULL, &precon, NULL, 0, NULL);
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
      HYPRE_Solver of = args.mgr.frelax[0], og = args.mgr.grelax[0],
                   oc = args.mgr.csolver;
      hypre_SolverSetIsSetup((hypre_Solver *)of);
      hypre_SolverSetIsSetup((hypre_Solver *)og);
      hypre_SolverSetIsSetup((hypre_Solver *)oc);
      precon_test_set_static_mgr_component_reuse(&args.mgr.level[0].f_relaxation.reuse,
                                                 1);
      precon_test_set_static_mgr_component_reuse(&args.mgr.level[0].g_relaxation.reuse,
                                                 1);
      precon_test_set_static_mgr_component_reuse(&args.mgr.coarsest_level.reuse, 1);
      hypredrv_MGRRefreshComponentsForSetup(&args.mgr, precon->main, NULL, NULL, 1);
      ASSERT_PTR_EQ(args.mgr.frelax[0], of);
      ASSERT_PTR_EQ(args.mgr.grelax[0], og);
      ASSERT_PTR_EQ(args.mgr.csolver, oc);
      ASSERT_TRUE(hypre_SolverSetupReuseRequested((hypre_Solver *)of));
#endif
      precon_test_set_static_mgr_component_reuse(&args.mgr.level[0].f_relaxation.reuse,
                                                 0);
      precon_test_set_static_mgr_component_reuse(&args.mgr.level[0].g_relaxation.reuse,
                                                 0);
      precon_test_set_static_mgr_component_reuse(&args.mgr.coarsest_level.reuse, 0);
      hypredrv_MGRRefreshComponentsForSetup(&args.mgr, precon->main, NULL, NULL, 1);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconDestroy(&precon, NULL, 0);
      hypredrv_IntArrayDestroy(&dofmap);
   }
#endif

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   /* 3. Repeated MGR setup & injected failure preserves native ownership */
   {
      hypredrv_ErrorStateReset();
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
      args.mgr.num_levels                         = 2;
      args.mgr.level[0].f_dofs.size               = 1;
      args.mgr.level[0].f_dofs.data[0]            = 0;
      args.mgr.level[0].f_relaxation.type         = 2;
      args.mgr.level[0].f_relaxation.amg.max_iter = 1;
      IntArray *dofmap                            = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 4, (int[]){0, 1, 0, 1}, &dofmap);
      HYPRE_IJMatrix A      = precon_test_ij_matrix_4x4();
      HYPRE_Precon   precon = NULL;
      hypredrv_PreconCreate(MPI_COMM_SELF, &args, dofmap, NULL, &precon, NULL, 0, NULL);
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)A, NULL, NULL);
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)A, NULL, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, "Injected repeated MGR setup failure");
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)A, NULL, NULL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_HYPRE_INTERNAL);
      hypredrv_ErrorStateReset();
      HYPRE_ClearAllErrors();
      hypredrv_PreconDestroy(&precon, NULL, 0);
      ASSERT_NULL(args.mgr.frelax[0]);
      ASSERT_NULL(args.mgr.csolver);
      HYPRE_IJMatrixDestroy(A);
      hypredrv_IntArrayDestroy(&dofmap);
   }
#endif
}

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
static void
run_mgr_dofmap_case(MGR_args *mgr, IntArray *dofmap, int expect_ok)
{
   mgr->dofmap         = dofmap;
   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, mgr, &precon, NULL, 0);
   if (expect_ok)
   {
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(precon);
      HYPRE_MGRDestroy(precon);
      free(mgr->point_marker_data);
      mgr->point_marker_data = NULL;
      if (mgr->csolver)
      {
         HYPRE_BoomerAMGDestroy(mgr->csolver);
         mgr->csolver = NULL;
      }
   }
   else
   {
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(precon);
   }
   hypredrv_ErrorCodeResetAll();
}

static void
test_mgr_dofmap_resolution_and_validation(void)
{
   MGR_args mgr;

   /* Missing dofmap, empty dofmap, negative label */
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
   mgr.num_levels = 1;
   run_mgr_dofmap_case(&mgr, NULL, 0);

   IntArray *dm = hypredrv_IntArrayCreate(0);
   run_mgr_dofmap_case(&mgr, dm, 0);
   hypredrv_IntArrayDestroy(&dm);

   dm = precon_test_intarray_plain_data_only(1, (int[]){-1});
   run_mgr_dofmap_case(&mgr, dm, 0);
   hypredrv_IntArrayDestroy(&dm);

   /* Plain data-only, unique_data, unsorted g_unique_data fallback */
   dm = precon_test_intarray_plain_data_only(3, (int[]){0, 1, 2});
   run_mgr_dofmap_case(&mgr, dm, 1);
   dm->unique_size = 3;
   dm->unique_data = malloc(3 * sizeof(int));
   memcpy(dm->unique_data, (int[]){0, 1, 2}, 3 * sizeof(int));
   run_mgr_dofmap_case(&mgr, dm, 1);
   free(dm->unique_data);
   dm->unique_data   = NULL;
   dm->unique_size   = 0;
   dm->g_unique_size = 3;
   dm->g_unique_data = malloc(3 * sizeof(int));
   memcpy(dm->g_unique_data, (int[]){0, 2, 1}, 3 * sizeof(int));
   run_mgr_dofmap_case(&mgr, dm, 1);
   hypredrv_IntArrayDestroy(&dm);

   /* 2-level label resolution: local over dense global, compact global, global unique,
    * sparse dense remap, missing f_dofs ignored, out-of-range & duplicate errors */
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
   mgr.num_levels                 = 2;
   mgr.level[0].f_dofs.size       = 1;
   mgr.level[0].f_dofs.data[0]    = 3;
   mgr.level[0].f_relaxation.type = 7;

   dm                = precon_test_intarray_plain_data_only(4, (int[]){0, 3, 3, 0});
   dm->g_unique_size = 2;
   run_mgr_dofmap_case(&mgr, dm, 1);
   hypredrv_IntArrayDestroy(&dm);

   dm                = hypredrv_IntArrayCreate(0);
   dm->g_unique_size = 3;
   run_mgr_dofmap_case(&mgr, dm, 1);
   hypredrv_IntArrayDestroy(&dm);

   dm                = precon_test_intarray_plain_data_only(6, (int[]){0, 1, 2, 0, 1, 2});
   dm->g_unique_size = 3;
   run_mgr_dofmap_case(&mgr, dm, 1);
   hypredrv_IntArrayDestroy(&dm);

   mgr.level[0].f_dofs.data[0] = 0;
   dm = precon_test_intarray_plain_data_only(4, (int[]){0, 3, 3, 0});
   run_mgr_dofmap_case(&mgr, dm, 1);
   hypredrv_IntArrayDestroy(&dm);

   mgr.level[0].f_dofs.data[0] = 1;
   dm = precon_test_intarray_plain_data_only(4, (int[]){0, 2, 2, 0});
   run_mgr_dofmap_case(&mgr, dm, 1);
   hypredrv_IntArrayDestroy(&dm);

   mgr.level[0].f_dofs.data[0] = 9;
   dm = precon_test_intarray_plain_data_only(3, (int[]){0, 1, 2});
   run_mgr_dofmap_case(&mgr, dm, 0);

   mgr.level[0].f_dofs.size    = 2;
   mgr.level[0].f_dofs.data[0] = 0;
   mgr.level[0].f_dofs.data[1] = 0;
   run_mgr_dofmap_case(&mgr, dm, 0);
   hypredrv_IntArrayDestroy(&dm);
}
#endif

#if HYPRE_CHECK_MIN_VERSION(30100, 5)
static void
test_mgr_nested_validation_errors(void)
{
   IntArray *dm3 = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, (int[]){0, 1, 2}, &dm3);
   MGR_args inner;
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &inner);
   inner.num_levels = 1;

   /* 1. Nested MGR at level 1 -> error */
   {
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels                 = 3;
      mgr.level[0].f_dofs            = (StackIntArray){.data = {0}, .size = 1};
      mgr.level[0].f_relaxation.type = 7;
      mgr.level[1].f_dofs            = (StackIntArray){.data = {1}, .size = 1};
      mgr.level[1].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      mgr.level[1].f_relaxation.mgr  = &inner;
      run_mgr_dofmap_case(&mgr, dm3, 0);
   }

   /* 2. Missing nested mgr pointer -> error */
   {
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels                 = 2;
      mgr.level[0].f_dofs            = (StackIntArray){.data = {0}, .size = 1};
      mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      mgr.level[0].f_relaxation.mgr  = NULL;
      run_mgr_dofmap_case(&mgr, dm3, 0);
   }

   /* 3. Empty parent f_dofs -> level compacts away (no-op ok) */
   {
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels                 = 2;
      mgr.level[0].f_dofs.size       = 0;
      mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      mgr.level[0].f_relaxation.mgr  = &inner;
      run_mgr_dofmap_case(&mgr, dm3, 1);
   }

   /* 4. Absent parent f_dofs label -> level compacts away (no-op ok) */
   {
      IntArray *dm4 = precon_test_intarray_plain_data_only(4, (int[]){0, 2, 2, 0});
      MGR_args  mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels                 = 2;
      mgr.level[0].f_dofs            = (StackIntArray){.data = {1}, .size = 1};
      mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      mgr.level[0].f_relaxation.mgr  = &inner;
      run_mgr_dofmap_case(&mgr, dm4, 1);
      hypredrv_IntArrayDestroy(&dm4);
   }

   /* 5. Duplicate parent f_dofs labels -> error */
   {
      MGR_args mgr;
      hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
      mgr.num_levels                 = 2;
      mgr.level[0].f_dofs            = (StackIntArray){.data = {0, 0}, .size = 2};
      mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      mgr.level[0].f_relaxation.mgr  = &inner;
      run_mgr_dofmap_case(&mgr, dm3, 0);
   }

   hypredrv_IntArrayDestroy(&dm3);
}
#endif

/*-----------------------------------------------------------------------------
 * 21-22. ILU, FSAI, Schwarz, and AMG subblock YAML args & schema tests
 *-----------------------------------------------------------------------------*/

static void
apply_kv_list(const FieldSchema *schema, void *args, const kv_pair *pairs, size_t n)
{
   for (size_t i = 0; i < n; i++)
   {
      YAMLnode *node   = hypredrv_YAMLnodeCreate(pairs[i].key, pairs[i].value, 0);
      YAMLnode  method = {.children = node};
      hypredrv_FieldParse(schema, args, &method, NULL);
      ASSERT_EQ(node->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(node);
   }
}

static void
check_unknown_key_rejected(const FieldSchema *schema, void *args)
{
   YAMLnode *unk    = hypredrv_YAMLnodeCreate("unknown_key", "value", 0);
   YAMLnode  method = {.children = unk};
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldParse(schema, args, &method, NULL);
   ASSERT_EQ(unk->valid, YAML_NODE_INVALID_KEY);
   hypredrv_YAMLnodeDestroy(unk);
   hypredrv_ErrorCodeResetAll();
}

static void
test_ilu_fsai_schwarz_args_and_schema(void)
{
   /* ILU */
   {
      static const kv_pair pairs[] = {
         {"max_iter", "3"},        {"print_level", "2"},     {"type", "1"},
         {"fill_level", "2"},      {"reordering", "1"},      {"tri_solve", "0"},
         {"lower_jac_iters", "3"}, {"upper_jac_iters", "4"}, {"max_row_nnz", "300"},
         {"schur_max_iter", "5"},  {"droptol", "1.0e-3"},    {"nsh_droptol", "1.0e-4"},
         {"tolerance", "1.0e-5"},
      };
      ILU_args args;
      hypredrv_FieldDefaults(&hypredrv_ILUSchema, &args);
      apply_kv_list(&hypredrv_ILUSchema, &args, pairs, sizeof(pairs) / sizeof(pairs[0]));
      ASSERT_EQ(args.max_iter, 3);
      ASSERT_EQ(args.type, 1);
      ASSERT_EQ(args.max_row_nnz, 300);
      ASSERT_EQ(args.droptol, (HYPRE_Real)1.0e-3L);
      check_unknown_key_rejected(&hypredrv_ILUSchema, &args);
      StrIntMapArray m = hypredrv_ILUGetValidValues("type");
      ASSERT_MAP_VALUE(m, "bj-iluk", 0);
      ASSERT_MAP_VALUE(m, "bj-ilut", 1);
      ASSERT_MAP_VALUE(m, "gmres-iluk", 10);
      ASSERT_MAP_VALUE(m, "rap-mod-ilu0", 50);
      ASSERT_EQ(hypredrv_ILUGetValidValues("unknown_key").size, 0);
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
      hypredrv_FieldDefaults(&hypredrv_ILUSchema, &args);
      args.type           = 21;
      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_ILUCreate(&args, &precon);
      ASSERT_NOT_NULL(precon);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_ILUDestroy(precon);
#endif
   }

   /* FSAI */
   {
      static const kv_pair pairs[] = {
         {"max_iter", "2"},       {"print_level", "1"},        {"algo_type", "2"},
         {"ls_type", "2"},        {"max_steps", "6"},          {"max_step_size", "4"},
         {"max_nnz_row", "20"},   {"num_levels", "2"},         {"eig_max_iters", "6"},
         {"threshold", "1.0e-4"}, {"kap_tolerance", "1.0e-4"}, {"tolerance", "1.0e-6"},
      };
      FSAI_args args;
      hypredrv_FieldDefaults(&hypredrv_FSAISchema, &args);
      apply_kv_list(&hypredrv_FSAISchema, &args, pairs, sizeof(pairs) / sizeof(pairs[0]));
      ASSERT_EQ(args.max_iter, 2);
      ASSERT_EQ(args.algo_type, 2);
      ASSERT_EQ(args.max_nnz_row, 20);
      ASSERT_EQ(args.tolerance, (HYPRE_Real)1.0e-6L);
      check_unknown_key_rejected(&hypredrv_FSAISchema, &args);
      StrIntMapArray m = hypredrv_FSAIGetValidValues("algo_type");
      ASSERT_MAP_VALUE(m, "bj-afsai", 1);
      ASSERT_MAP_VALUE(m, "bj-afsai-omp", 2);
      ASSERT_MAP_VALUE(m, "bj-sfsai", 3);
      ASSERT_EQ(hypredrv_FSAIGetValidValues("unknown_key").size, 0);
   }

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   /* Schwarz */
   {
      Schwarz_args args;
      hypredrv_FieldDefaults(&hypredrv_SchwarzSchema, &args);
      ASSERT_EQ(args.variant, 10);
      ASSERT_EQ(args.overlap, 1);
      ASSERT_EQ(args.local_solver_type, 0);
      ASSERT_EQ(args.max_iter, 1);
      static const kv_pair pairs[] = {
         {"variant", "20"},
         {"overlap", "2"},
         {"domain_type", "1"},
         {"num_functions", "3"},
         {"use_nonsymm", "1"},
         {"local_solver_type", "1"},
         {"iluk_level_of_fill", "2"},
         {"ilut_max_nnz_row", "500"},
         {"max_iter", "2"},
         {"print_level", "1"},
         {"logging", "1"},
         {"relax_weight", "0.75"},
         {"ilut_droptol", "1.0e-3"},
         {"tolerance", "1.0e-8"},
      };
      apply_kv_list(&hypredrv_SchwarzSchema, &args, pairs,
                    sizeof(pairs) / sizeof(pairs[0]));
      ASSERT_EQ(args.variant, 20);
      ASSERT_EQ(args.ilut_max_nnz_row, 500);
      ASSERT_EQ_DOUBLE(args.relax_weight, 0.75, 1e-12);
      StrIntMapArray v = hypredrv_SchwarzGetValidValues("variant");
      ASSERT_MAP_VALUE(v, "ras-iluk", 10);
      ASSERT_MAP_VALUE(v, "as-amg", 31);
      ASSERT_MAP_VALUE(v, "ras-spdirect", 40);
      StrIntMapArray ls = hypredrv_SchwarzGetValidValues("local_solver_type");
      ASSERT_MAP_VALUE(ls, "iluk", 0);
      ASSERT_MAP_VALUE(ls, "ilut", 1);
      ASSERT_MAP_VALUE(ls, "amg", 2);
      ASSERT_MAP_VALUE(ls, "spdirect", 3);
      ASSERT_MAP_VALUE(ls, "superlu", 3);
      ASSERT_EQ(hypredrv_SchwarzGetValidValues("unknown_key").size, 0);
   }
#endif
}

static void
test_amg_subblock_args_and_schema(void)
{
   /* Top-level AMG */
   {
      static const kv_pair pairs[] = {
         {"max_iter", "5"},
         {"print_level", "2"},
         {"tolerance", "1.0e-6"},
      };
      AMG_args args;
      hypredrv_FieldDefaults(&hypredrv_AMGSchema, &args);
      apply_kv_list(&hypredrv_AMGSchema, &args, pairs, sizeof(pairs) / sizeof(pairs[0]));
      ASSERT_EQ(args.max_iter, 5);
      ASSERT_EQ(args.print_level, 2);
      ASSERT_EQ(args.tolerance, (HYPRE_Real)1.0e-6L);
      check_unknown_key_rejected(&hypredrv_AMGSchema, &args);
   }

   /* AMGint */
   {
      static const kv_pair pairs[] = {
         {"prolongation_type", "8"},    {"restriction_type", "1"},
         {"max_nnz_row", "6"},          {"trunc_factor", "0.5"},
         {"restrict_strong_th", "0.1"}, {"restrict_filter_th", "0.01"},
      };
      AMGint_args args;
      hypredrv_FieldDefaults(&hypredrv_AMGintSchema, &args);
      apply_kv_list(&hypredrv_AMGintSchema, &args, pairs,
                    sizeof(pairs) / sizeof(pairs[0]));
      ASSERT_EQ(args.prolongation_type, 8);
      ASSERT_EQ_DOUBLE(args.trunc_factor, 0.5, 1e-12);
      ASSERT_MAP_VALUE(hypredrv_AMGintGetValidValues("prolongation_type"), "extended+i",
                       6);
      ASSERT_MAP_VALUE(hypredrv_AMGintGetValidValues("restriction_type"), "air_1.5", 15);
      ASSERT_EQ(hypredrv_AMGintGetValidValues("unknown_key").size, 0);
   }

   /* AMGrlx */
   {
      static const kv_pair pairs[] = {
         {"down_type", "10"},  {"up_type", "7"},        {"coarse_type", "9"},
         {"down_sweeps", "0"}, {"up_sweeps", "3"},      {"coarse_sweeps", "2"},
         {"num_sweeps", "2"},  {"order", "1"},          {"points", "1"},
         {"weight", "0.8"},    {"outer_weight", "0.9"},
      };
      AMGrlx_args args;
      hypredrv_FieldDefaults(&hypredrv_AMGrlxSchema, &args);
      ASSERT_EQ(args.points, 0);
      apply_kv_list(&hypredrv_AMGrlxSchema, &args, pairs,
                    sizeof(pairs) / sizeof(pairs[0]));
      ASSERT_EQ(args.down_type, 10);
      ASSERT_EQ(args.points, 1);
      ASSERT_MAP_VALUE(hypredrv_AMGrlxGetValidValues("points"), "air", 1);
      ASSERT_MAP_VALUE(hypredrv_AMGrlxGetValidValues("down_type"), "chebyshev", 16);
      ASSERT_MAP_VALUE(hypredrv_AMGrlxGetValidValues("down_type"), "forward-solve", 10);
      ASSERT_MAP_VALUE(hypredrv_AMGrlxGetValidValues("up_type"), "cg", 15);
      ASSERT_MAP_VALUE(hypredrv_AMGrlxGetValidValues("coarse_type"), "lu_piv", 99);
      ASSERT_EQ(hypredrv_AMGrlxGetValidValues("unknown_key").size, 0);
   }

   /* AMGcsn, AMGagg, AMGsmt */
   {
      static const kv_pair pairs[] = {
         {"type", "8"},
         {"rap2", "1"},
         {"mod_rap2", "0"},
         {"keep_transpose", "1"},
         {"num_functions", "2"},
         {"filter_functions", "1"},
         {"nodal", "0"},
         {"seq_amg_th", "1"},
         {"min_coarse_size", "10"},
         {"max_coarse_size", "100"},
         {"max_levels", "15"},
         {"max_row_sum", "0.8"},
         {"strong_th", "0.3"},
      };
      AMGcsn_args args;
      hypredrv_FieldDefaults(&hypredrv_AMGcsnSchema, &args);
      apply_kv_list(&hypredrv_AMGcsnSchema, &args, pairs,
                    sizeof(pairs) / sizeof(pairs[0]));
      ASSERT_EQ(args.type, 8);
      ASSERT_EQ(args.max_levels, 15);
      ASSERT_MAP_VALUE(hypredrv_AMGcsnGetValidValues("type"), "hmis", 10);
      ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(
         hypredrv_AMGcsnGetValidValues("filter_functions"), "on", NULL));
      ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(hypredrv_AMGcsnGetValidValues("nodal"),
                                                "off", NULL));
      ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(hypredrv_AMGcsnGetValidValues("rap2"),
                                                "on", NULL));
      ASSERT_EQ(hypredrv_AMGcsnGetValidValues("unknown_key").size, 0);

      ASSERT_MAP_VALUE(hypredrv_AMGaggGetValidValues("prolongation_type"), "multipass",
                       4);
      ASSERT_EQ(hypredrv_AMGaggGetValidValues("unknown_key").size, 0);

      ASSERT_MAP_VALUE(hypredrv_AMGsmtGetValidValues("type"), "fsai", 4);
      ASSERT_MAP_VALUE(hypredrv_AMGsmtGetValidValues("type"), "ilu", 5);
      ASSERT_MAP_VALUE(hypredrv_AMGsmtGetValidValues("type"), "euclid", 9);
      ASSERT_EQ(hypredrv_AMGsmtGetValidValues("unknown_key").size, 0);
   }
}

static void
test_PreconPrecision_valid_values_and_defaults(void)
{
   /* The map lists the precisions this build can run. */
   StrIntMapArray map   = hypredrv_PrecisionMap;
   int            value = -1;
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   ASSERT_EQ(map.size, 3);
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "single", &value));
   ASSERT_EQ(value, HYPRE_REAL_SINGLE);
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "double", &value));
   ASSERT_EQ(value, HYPRE_REAL_DOUBLE);
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "longdouble", &value));
   ASSERT_EQ(value, HYPRE_REAL_LONGDOUBLE);
#else
   ASSERT_EQ(map.size, 1);
   ASSERT_EQ(map.data[0].num, HYPRE_OBJECT_PRECISION);
#endif
   ASSERT_FALSE(hypredrv_StrIntMapArrayLookup(map, "half", &value));

   AMG_args  amg;
   ILU_args  ilu;
   FSAI_args fsai;
   MGR_args  mgr;
   AMS_args  ams;
   ADS_args  ads;
   hypredrv_FieldDefaults(&hypredrv_AMGSchema, &amg);
   hypredrv_FieldDefaults(&hypredrv_ILUSchema, &ilu);
   hypredrv_FieldDefaults(&hypredrv_FSAISchema, &fsai);
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);
   hypredrv_FieldDefaults(&hypredrv_AMSSchema, &ams);
   hypredrv_FieldDefaults(&hypredrv_ADSSchema, &ads);
   ASSERT_EQ(amg.precision, HYPRE_OBJECT_PRECISION);
   ASSERT_EQ(ilu.precision, HYPRE_OBJECT_PRECISION);
   ASSERT_EQ(fsai.precision, HYPRE_OBJECT_PRECISION);
   ASSERT_EQ(mgr.precision, HYPRE_OBJECT_PRECISION);
   ASSERT_EQ(ams.precision, HYPRE_OBJECT_PRECISION);
   ASSERT_EQ(ads.precision, HYPRE_OBJECT_PRECISION);
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   Schwarz_args schwarz;
   hypredrv_FieldDefaults(&hypredrv_SchwarzSchema, &schwarz);
   ASSERT_EQ(schwarz.precision, HYPRE_OBJECT_PRECISION);
#endif
   hypredrv_MGRDestroyNestedSolverArgs(&mgr);
}

static void
test_PreconSetArgsFromYAML_precision_rejects_invalid_value(void)
{
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);

   YAMLnode *parent         = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *amg_node       = add_child(parent, "amg", "", 1);
   YAMLnode *precision_node = add_child(amg_node, "precision", "half", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_BOOMERAMG, &args, amg_node);

   ASSERT_EQ(precision_node->valid, YAML_NODE_INVALID_VAL);
   ASSERT_EQ(args.amg.precision, HYPRE_OBJECT_PRECISION);

   hypredrv_YAMLnodeDestroy(parent);
}

#ifndef HYPREDRV_HAVE_MIXED_PRECISION
/* Name of the precision this hypre build creates objects at; the only value a
 * build without runtime-precision support accepts. */
static const char *
precon_test_object_precision_name(void)
{
   return HYPRE_OBJECT_PRECISION == HYPRE_REAL_SINGLE       ? "single"
          : HYPRE_OBJECT_PRECISION == HYPRE_REAL_LONGDOUBLE ? "longdouble"
                                                            : "double";
}
#endif

/* A nested component keeps the precision it was given at parse time (it is
 * coerced to the hierarchy precision later, by hypredrv_MGRCreate). With
 * runtime-precision support the parent and the nested value both differ from
 * the default and from each other, so neither assertion holds by accident. */
static void
test_PreconSetArgsFromYAML_mgr_nested_precision(void)
{
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);

#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   const char     *mgr_name = "single", *ilu_name = "longdouble";
   HYPRE_Precision mgr_precision = HYPRE_REAL_SINGLE;
   HYPRE_Precision ilu_precision = HYPRE_REAL_LONGDOUBLE;
   if (HYPRE_OBJECT_PRECISION != HYPRE_REAL_DOUBLE)
   {
      mgr_name      = "double";
      mgr_precision = HYPRE_REAL_DOUBLE;
      ilu_name = HYPRE_OBJECT_PRECISION == HYPRE_REAL_SINGLE ? "longdouble" : "single";
      ilu_precision = HYPRE_OBJECT_PRECISION == HYPRE_REAL_SINGLE ? HYPRE_REAL_LONGDOUBLE
                                                                  : HYPRE_REAL_SINGLE;
   }
#else
   const char     *mgr_name = precon_test_object_precision_name(), *ilu_name = mgr_name;
   HYPRE_Precision mgr_precision = HYPRE_OBJECT_PRECISION;
   HYPRE_Precision ilu_precision = HYPRE_OBJECT_PRECISION;
#endif

   YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *mgr_node = add_child(parent, "mgr", "", 1);
   add_child(mgr_node, "precision", mgr_name, 2);
   YAMLnode *levels = add_child(mgr_node, "level", "", 2);
   YAMLnode *lvl0   = add_child(levels, "0", "", 3);
   add_child(lvl0, "f_dofs", "[0]", 4);
   YAMLnode *frelax = add_child(lvl0, "f_relaxation", "", 4);
   YAMLnode *ilu    = add_child(frelax, "ilu", "", 5);
   add_child(ilu, "precision", ilu_name, 6);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.mgr.precision, mgr_precision);
   ASSERT_EQ(args.mgr.level[0].f_relaxation.ilu.precision, ilu_precision);

   hypredrv_YAMLnodeDestroy(parent);
}

/* Without runtime-precision support, any precision other than the build's own
 * is rejected at parse time instead of being silently ignored. */
static void
test_PreconSetArgsFromYAML_precision_requires_mixed_build(void)
{
#ifndef HYPREDRV_HAVE_MIXED_PRECISION
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);

   YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *amg_node = add_child(parent, "amg", "", 1);
   YAMLnode *node =
      add_child(amg_node, "precision",
                HYPRE_OBJECT_PRECISION == HYPRE_REAL_SINGLE ? "double" : "single", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_BOOMERAMG, &args, amg_node);
   ASSERT_EQ(node->valid, YAML_NODE_INVALID_VAL);
   ASSERT_EQ(args.amg.precision, HYPRE_OBJECT_PRECISION);
   hypredrv_ErrorCodeResetAll();

   hypredrv_YAMLnodeDestroy(parent);
#endif
}

/* hypre runs a solver hierarchy at a single precision; a nested solver created at
 * a different precision than its enclosing solver segfaults at solve time. Verify
 * hypredrv_MGRArgsForcePrecision (invoked by hypredrv_MGRCreate) coerces every
 * nested component -- F/G-relaxation, coarsest solver, and a nested MGR -- to the
 * top-level precision. HYPRE_REAL_* exist in all builds, so this runs regardless
 * of HYPREDRV_HAVE_MIXED_PRECISION. */
static void
test_MGRArgsForcePrecision_coerces_nested_components(void)
{
   MGR_args mgr;
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, &mgr);

   MGR_args *nested = (MGR_args *)malloc(sizeof(MGR_args));
   hypredrv_FieldDefaults(&hypredrv_MGRSchema, nested);

   /* A hierarchy that deliberately mixes precisions everywhere. */
   mgr.precision                               = HYPRE_REAL_SINGLE;
   mgr.level[0].f_relaxation.amg.precision     = HYPRE_REAL_DOUBLE;
   mgr.level[0].g_relaxation.amg.precision     = HYPRE_REAL_LONGDOUBLE;
   mgr.level[1].f_relaxation.mgr               = nested; /* nested MGR F-relaxation */
   nested->precision                           = HYPRE_REAL_DOUBLE;
   nested->level[0].f_relaxation.amg.precision = HYPRE_REAL_DOUBLE;
   nested->coarsest_level.amg.precision        = HYPRE_REAL_LONGDOUBLE;
   mgr.coarsest_level.amg.precision            = HYPRE_REAL_DOUBLE;

   hypredrv_MGRArgsForcePrecision(&mgr, mgr.precision);

   ASSERT_EQ(mgr.precision, HYPRE_REAL_SINGLE);
   ASSERT_EQ(mgr.level[0].f_relaxation.amg.precision, HYPRE_REAL_SINGLE);
   ASSERT_EQ(mgr.level[0].g_relaxation.amg.precision, HYPRE_REAL_SINGLE);
   ASSERT_EQ(mgr.coarsest_level.amg.precision, HYPRE_REAL_SINGLE);
   /* Recursion reaches the nested MGR and its components. */
   ASSERT_EQ(nested->precision, HYPRE_REAL_SINGLE);
   ASSERT_EQ(nested->level[0].f_relaxation.amg.precision, HYPRE_REAL_SINGLE);
   ASSERT_EQ(nested->coarsest_level.amg.precision, HYPRE_REAL_SINGLE);

   mgr.level[1].f_relaxation.mgr = NULL;
   free(nested);
}

/* A standalone setup+apply on a single-precision preconditioner must convert its
 * operands (hypredrv_PreconApply does not go through a Krylov solver). A 1x1
 * block diagonal system is solved exactly by AMG's coarsest-level solve, so the
 * single-precision result matches b/diag to single-precision accuracy. */
static void
test_PreconApply_single_precision_standalone(void)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   args.amg.precision = HYPRE_REAL_SINGLE;

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);
   ASSERT_EQ(precon->precision, HYPRE_REAL_SINGLE);

   const HYPRE_Int n   = 6;
   HYPRE_IJMatrix  mat = precon_test_ij_matrix_diag(n, 2.0);
   HYPRE_IJVector  b = NULL, x = NULL;
   HYPRE_IJVector *vecs[2] = {&b, &x};
   for (int v = 0; v < 2; v++)
   {
      ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, n - 1, vecs[v]), 0);
      ASSERT_EQ(HYPRE_IJVectorSetObjectType(*vecs[v], HYPRE_PARCSR), 0);
      ASSERT_EQ(HYPRE_IJVectorInitialize(*vecs[v]), 0);
      for (HYPRE_Int i = 0; i < n; i++)
      {
         HYPRE_BigInt row   = (HYPRE_BigInt)i;
         double       value = (v == 0) ? 1.0 : 0.0;
         ASSERT_EQ(HYPRE_IJVectorSetValues(*vecs[v], 1, &row, &value), 0);
      }
      ASSERT_EQ(HYPRE_IJVectorAssemble(*vecs[v]), 0);
   }

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat, NULL, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_PreconApply(precon, (HYPRE_Matrix)mat, (HYPRE_Vector)b, (HYPRE_Vector)x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   for (HYPRE_Int i = 0; i < n; i++)
   {
      HYPRE_BigInt  row   = (HYPRE_BigInt)i;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(x, 1, &row, &value), 0);
      ASSERT_EQ_DOUBLE((double)value, 0.5, 1e-5);
   }

   ASSERT_EQ(HYPRE_IJMatrixDestroy(mat), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
   hypredrv_PreconDestroy(&precon, NULL, 0);
   TEST_HYPRE_FINALIZE();
#endif
}

#ifdef HYPREDRV_HAVE_MIXED_PRECISION
/* Assemble a constant ParCSR IJ vector of `n` entries. */
static HYPRE_IJVector
precon_test_ij_vector_constant(HYPRE_Int n, double value)
{
   HYPRE_IJVector vec = NULL;
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, n - 1, &vec), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(vec, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize(vec), 0);
   for (HYPRE_Int i = 0; i < n; i++)
   {
      HYPRE_BigInt  row   = (HYPRE_BigInt)i;
      HYPRE_Complex entry = (HYPRE_Complex)value;
      ASSERT_EQ(HYPRE_IJVectorSetValues(vec, 1, &row, &entry), 0);
   }
   ASSERT_EQ(HYPRE_IJVectorAssemble(vec), 0);
   return vec;
}

static void
precon_test_assert_ij_vector_constant(HYPRE_IJVector vec, HYPRE_Int n, double expected)
{
   for (HYPRE_Int i = 0; i < n; i++)
   {
      HYPRE_BigInt  row   = (HYPRE_BigInt)i;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(vec, 1, &row, &value), 0);
      ASSERT_EQ_DOUBLE((double)value, expected, 1e-5);
   }
}
#endif

/* A benign error left in hypre's sticky global flag (here the convergence code
 * an inner solver raises at max_iter) must not make the precision adapter skip
 * the apply: the converted-operand copies report that flag as their status. */
static void
test_PreconApply_non_double_ignores_stale_hypre_error(void)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   args.amg.precision = HYPRE_REAL_SINGLE;

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   const HYPRE_Int n   = 6;
   HYPRE_IJMatrix  mat = precon_test_ij_matrix_diag(n, 2.0);
   HYPRE_IJVector  b   = precon_test_ij_vector_constant(n, 1.0);
   HYPRE_IJVector  x   = precon_test_ij_vector_constant(n, 0.0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat, NULL, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   /* Two applies: the first also builds the cached work vectors, the second
    * goes through the per-apply copy. */
   for (int apply = 0; apply < 2; apply++)
   {
      ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
      x = precon_test_ij_vector_constant(n, 0.0);
      hypre_error(HYPRE_ERROR_CONV);
      ASSERT_TRUE(HYPRE_GetError() != 0);
      hypredrv_PreconApply(precon, (HYPRE_Matrix)mat, (HYPRE_Vector)b, (HYPRE_Vector)x);
      /* hypre's getters report the sticky flag too; clear it before reading. */
      HYPRE_ClearAllErrors();
      precon_test_assert_ij_vector_constant(x, n, 0.5);
   }
   hypredrv_ErrorCodeResetAll();

   ASSERT_EQ(HYPRE_IJMatrixDestroy(mat), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
   hypredrv_PreconDestroy(&precon, NULL, 0);
   TEST_HYPRE_FINALIZE();
#endif
}

/* Systems AMG installs its dof_func after the preconditioner is created, i.e.
 * outside the precision guard used to create it; the setter must still reach
 * the object at its own precision or setup crashes on a mislaid pointer. */
static void
test_AMGSetDofFunc_non_double_precision(void)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   TEST_HYPRE_INIT();
   const HYPRE_Precision precisions[] = {HYPRE_REAL_SINGLE, HYPRE_REAL_LONGDOUBLE};

   for (size_t p = 0; p < sizeof(precisions) / sizeof(precisions[0]); p++)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
      args.amg.precision                = precisions[p];
      args.amg.coarsening.num_functions = 2;

      HYPRE_Precon precon = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
      ASSERT_NOT_NULL(precon);

      const HYPRE_Int n      = 6;
      HYPRE_IJMatrix  mat    = precon_test_ij_matrix_diag(n, 2.0);
      HYPRE_IJVector  b      = precon_test_ij_vector_constant(n, 1.0);
      HYPRE_IJVector  x      = precon_test_ij_vector_constant(n, 0.0);
      IntArray       *dofmap = NULL;
      hypredrv_IntArrayBuildPattern(MPI_COMM_SELF, 3, 2, false, &dofmap);

      hypredrv_ErrorCodeResetAll();
      hypredrv_AMGSetDofFunc(&args.amg, dofmap, precon->main, mat);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat, NULL, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_PreconApply(precon, (HYPRE_Matrix)mat, (HYPRE_Vector)b, (HYPRE_Vector)x);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      precon_test_assert_ij_vector_constant(x, n, 0.5);

      hypredrv_IntArrayDestroy(&dofmap);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(mat), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
      hypredrv_PreconDestroy(&precon, NULL, 0);
   }
   TEST_HYPRE_FINALIZE();
#endif
}

/* hypre setup routines keep the b/x handles they are given (hypre_ILUSolve even
 * writes to the stored x), so the converted setup vectors must stay alive after
 * setup returns, stay separate from the per-apply cache, and be replaced by the
 * next setup. */
static void
test_PreconKrylovSetup_keeps_converted_setup_vectors(void)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_ILU, &args);
   args.ilu.precision = HYPRE_REAL_SINGLE;

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   const HYPRE_Int n     = 6;
   HYPRE_IJMatrix  mat   = precon_test_ij_matrix_diag(n, 2.0);
   HYPRE_IJVector  b     = precon_test_ij_vector_constant(n, 1.0);
   HYPRE_IJVector  x     = precon_test_ij_vector_constant(n, 0.0);
   void           *par_A = NULL, *par_b = NULL, *par_x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(mat, &par_A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(b, &par_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(x, &par_x), 0);

   for (int setup = 0; setup < 2; setup++)
   {
      hypredrv_ErrorCodeResetAll();
      ASSERT_EQ(hypredrv_PreconKrylovSetup((HYPRE_Solver)precon, (HYPRE_Matrix)par_A,
                                           (HYPRE_Vector)par_b, (HYPRE_Vector)par_x),
                0);
      ASSERT_NOT_NULL(precon->copies.A);
      ASSERT_NOT_NULL(precon->copies.setup_b);
      ASSERT_NOT_NULL(precon->copies.setup_x);
      ASSERT_EQ(hypre_ParVectorPrecision((hypre_ParVector *)precon->copies.setup_x),
                HYPRE_REAL_SINGLE);
      /* Setup invalidates the per-apply cache; the first apply rebuilds it. */
      ASSERT_NULL(precon->copies.b);
      ASSERT_NULL(precon->copies.x);

      ASSERT_EQ(hypredrv_PreconKrylovSolve((HYPRE_Solver)precon, (HYPRE_Matrix)par_A,
                                           (HYPRE_Vector)par_b, (HYPRE_Vector)par_x),
                0);
      ASSERT_NOT_NULL(precon->copies.x);
      ASSERT_TRUE(precon->copies.x != precon->copies.setup_x);
      ASSERT_TRUE(precon->copies.b != precon->copies.setup_b);
      precon_test_assert_ij_vector_constant(x, n, 0.5);
   }

   ASSERT_EQ(HYPRE_IJMatrixDestroy(mat), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
   hypredrv_PreconDestroy(&precon, NULL, 0);
   TEST_HYPRE_FINALIZE();
#endif
}

/* Operands that already match the preconditioner precision are used as they
 * are: no converted matrix and no work vectors. */
static void
test_PreconApply_matching_precision_makes_no_copies(void)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   ASSERT_EQ(args.amg.precision, HYPRE_OBJECT_PRECISION);

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   const HYPRE_Int n   = 6;
   HYPRE_IJMatrix  mat = precon_test_ij_matrix_diag(n, 2.0);
   HYPRE_IJVector  b   = precon_test_ij_vector_constant(n, 1.0);
   HYPRE_IJVector  x   = precon_test_ij_vector_constant(n, 0.0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat, NULL, NULL);
   hypredrv_PreconApply(precon, (HYPRE_Matrix)mat, (HYPRE_Vector)b, (HYPRE_Vector)x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon->copies.A);
   ASSERT_NULL(precon->copies.b);
   ASSERT_NULL(precon->copies.x);
   ASSERT_NULL(precon->copies.setup_b);
   ASSERT_NULL(precon->copies.setup_x);
   precon_test_assert_ij_vector_constant(x, n, 0.5);

   ASSERT_EQ(HYPRE_IJMatrixDestroy(mat), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
   hypredrv_PreconDestroy(&precon, NULL, 0);
   TEST_HYPRE_FINALIZE();
#endif
}

/* The copy hypre was set up on outlives any number of sparsity changes, until the next
 * setup replaces it. A matrix that comes back after another one took its place is
 * converted again: its address says nothing about its entries. */
static void
test_PreconKrylovReuse_converted_matrix_lifetime(void)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   TEST_HYPRE_INIT();
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   args.amg.precision  = HYPRE_REAL_SINGLE;
   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_SELF, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mats[3] = {precon_test_ij_matrix_diag(2, 2.0),
                             precon_test_ij_matrix_2x2(),
                             precon_test_ij_matrix_diag(2, 4.0)};
   HYPRE_IJVector b       = precon_test_ij_vector_constant(2, 1.0);
   HYPRE_IJVector x       = precon_test_ij_vector_constant(2, 0.0);
   void          *par[3] = {NULL}, *par_b = NULL, *par_x = NULL;
   for (int i = 0; i < 3; i++) ASSERT_EQ(HYPRE_IJMatrixGetObject(mats[i], &par[i]), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(b, &par_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(x, &par_x), 0);
   HYPRE_Solver  solver = (HYPRE_Solver)precon;
   HYPRE_Vector  vb = (HYPRE_Vector)par_b, vx = (HYPRE_Vector)par_x;
   PreconCopies *c = &precon->copies;

   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(hypredrv_PreconKrylovSetup(solver, (HYPRE_Matrix)par[0], vb, vx), 0);
   HYPRE_ParCSRMatrix setup_copy = c->A;
   ASSERT_NOT_NULL(setup_copy);
   for (int i = 1; i < 3; i++)
   {
      /* A matrix of another sparsity at the address of the freed setup matrix. */
      c->A_source = (HYPRE_ParCSRMatrix)par[i];
      ASSERT_EQ(hypredrv_PreconKrylovReuse(solver, (HYPRE_Matrix)par[i], vb, vx), 0);
      ASSERT_TRUE(c->A != setup_copy);
      ASSERT_PTR_EQ(c->A_retired, setup_copy);
   }
   ASSERT_EQ(hypredrv_PreconKrylovSetup(solver, (HYPRE_Matrix)par[1], vb, vx), 0);
   ASSERT_NULL(c->A_retired);
   ASSERT_PTR_EQ(c->A_source, par[1]);

   /* Another matrix, then the setup one with new entries. */
   ASSERT_EQ(hypredrv_PreconKrylovReuse(solver, (HYPRE_Matrix)par[0], vb, vx), 0);
   ASSERT_EQ(hypredrv_PreconKrylovSolve(solver, (HYPRE_Matrix)par[0], vb, vx), 0);
   hypre_CSRMatrix *diag        = hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)par[1]);
   hypre_CSRMatrixData(diag)[0] = 7.0;
   ASSERT_EQ(hypredrv_PreconKrylovReuse(solver, (HYPRE_Matrix)par[1], vb, vx), 0);
   ASSERT_EQ(hypredrv_PreconKrylovSolve(solver, (HYPRE_Matrix)par[1], vb, vx), 0);
   ASSERT_NOT_NULL(c->apply_A);
   hypre_ParCSRMatrix *used = (hypre_ParCSRMatrix *)c->apply_A;
   ASSERT_EQ_DOUBLE(
      (double)((float *)hypre_CSRMatrixData(hypre_ParCSRMatrixDiag(used)))[0], 7.0, 1e-6);
   ASSERT_NOT_NULL(hypre_ParCSRMatrixCommPkg(used));

   hypredrv_PreconDestroy(&precon, NULL, 0);
   for (int i = 0; i < 3; i++) ASSERT_EQ(HYPRE_IJMatrixDestroy(mats[i]), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
   TEST_HYPRE_FINALIZE();
#endif
}

/* hypre hands the apply the matrix of the linear system. When that is not the
 * matrix the preconditioner was set up with, it gets its own converted copy,
 * which the next Krylov setup drops. */
static void
test_PreconApply_converts_apply_time_matrix(void)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   args.amg.precision = HYPRE_REAL_SINGLE;

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   const HYPRE_Int n     = 6;
   HYPRE_IJMatrix  mat_M = precon_test_ij_matrix_diag(n, 2.0);
   HYPRE_IJMatrix  mat_A = precon_test_ij_matrix_diag(n, 4.0);
   HYPRE_IJVector  b     = precon_test_ij_vector_constant(n, 1.0);
   HYPRE_IJVector  x     = precon_test_ij_vector_constant(n, 0.0);
   void           *par_M = NULL, *par_A = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(mat_M, &par_M), 0);
   ASSERT_EQ(HYPRE_IJMatrixGetObject(mat_A, &par_A), 0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat_M, NULL, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon->copies.A);
   ASSERT_PTR_EQ(precon->copies.A_source, par_M);
   ASSERT_NULL(precon->copies.apply_A);

   /* Same matrix as the setup: the setup copy serves the apply */
   hypredrv_PreconApply(precon, (HYPRE_Matrix)mat_M, (HYPRE_Vector)b, (HYPRE_Vector)x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon->copies.apply_A);

   /* Another matrix: converted on first use, then cached */
   hypredrv_PreconApply(precon, (HYPRE_Matrix)mat_A, (HYPRE_Vector)b, (HYPRE_Vector)x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon->copies.apply_A);
   ASSERT_PTR_EQ(precon->copies.apply_A_source, par_A);
   ASSERT_EQ(hypre_ParCSRMatrixPrecision((hypre_ParCSRMatrix *)precon->copies.apply_A),
             HYPRE_REAL_SINGLE);
   ASSERT_EQ_DOUBLE((double)((float *)hypre_CSRMatrixData(hypre_ParCSRMatrixDiag(
                       (hypre_ParCSRMatrix *)precon->copies.apply_A)))[0],
                    4.0, 1e-6);
   HYPRE_ParCSRMatrix apply_copy = precon->copies.apply_A;
   void              *par_b = NULL, *par_x = NULL;
   ASSERT_EQ(HYPRE_IJVectorGetObject(b, &par_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(x, &par_x), 0);
   ASSERT_EQ(hypredrv_PreconKrylovSolve((HYPRE_Solver)precon, (HYPRE_Matrix)par_A,
                                        (HYPRE_Vector)par_b, (HYPRE_Vector)par_x),
             0);
   ASSERT_PTR_EQ(precon->copies.apply_A, apply_copy);
   ASSERT_NULL(precon->copies.A_source); /* until the next setup */

   /* A second setup keeps the setup copy's address (kept MGR components still
    * read it) and refreshes its entries */
   HYPRE_ParCSRMatrix setup_copy = precon->copies.A;
   {
      HYPRE_Int    ncols = 1;
      HYPRE_BigInt row   = 0;
      double       value = 8.0;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(mat_M, 1, &ncols, &row, &row, &value), 0);
      ASSERT_EQ(HYPRE_IJMatrixAssemble(mat_M), 0);
   }
   hypredrv_PreconSetup(precon, (HYPRE_Matrix)mat_M, NULL, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_PTR_EQ(precon->copies.A, setup_copy);
   ASSERT_EQ_DOUBLE((double)((float *)hypre_CSRMatrixData(hypre_ParCSRMatrixDiag(
                       (hypre_ParCSRMatrix *)precon->copies.A)))[0],
                    8.0, 1e-6);

   /* Standalone apply sees entries changed since the setup */
   {
      HYPRE_Int    ncols = 1;
      HYPRE_BigInt row   = 0;
      double       value = 16.0;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(mat_M, 1, &ncols, &row, &row, &value), 0);
      ASSERT_EQ(HYPRE_IJMatrixAssemble(mat_M), 0);
   }
   hypredrv_PreconApply(precon, (HYPRE_Matrix)mat_M, (HYPRE_Vector)b, (HYPRE_Vector)x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_PTR_EQ(precon->copies.A, setup_copy);
   ASSERT_EQ_DOUBLE((double)((float *)hypre_CSRMatrixData(hypre_ParCSRMatrixDiag(
                       (hypre_ParCSRMatrix *)precon->copies.A)))[0],
                    16.0, 1e-6);

   /* The next linear system may change the entries behind the same handle */
   ASSERT_EQ(
      hypredrv_PreconKrylovReuse((HYPRE_Solver)precon, (HYPRE_Matrix)par_M, NULL, NULL),
      0);
   ASSERT_NULL(precon->copies.apply_A);
   ASSERT_NOT_NULL(precon->copies.A);

   ASSERT_EQ(HYPRE_IJMatrixDestroy(mat_M), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(mat_A), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
   hypredrv_PreconDestroy(&precon, NULL, 0);
   TEST_HYPRE_FINALIZE();
#endif
}

#ifdef HYPREDRV_HAVE_MIXED_PRECISION
/* Assemble a 3x3 ParCSR IJ matrix with a full diagonal of `diag` and one extra
 * entry of 1 at (extra_row, extra_col). */
static HYPRE_IJMatrix
precon_test_ij_matrix_diag_plus_one(double diag, HYPRE_BigInt extra_row,
                                    HYPRE_BigInt extra_col)
{
   HYPRE_IJMatrix mat = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 2, 0, 2, &mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(mat), 0);
   for (HYPRE_BigInt i = 0; i < 3; i++)
   {
      HYPRE_Int ncols = 1;
      double    value = diag;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(mat, 1, &ncols, &i, &i, &value), 0);
   }
   {
      HYPRE_Int ncols = 1;
      double    value = 1.0;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(mat, 1, &ncols, &extra_row, &extra_col, &value),
                0);
   }
   ASSERT_EQ(HYPRE_IJMatrixAssemble(mat), 0);
   return mat;
}

static HYPRE_ParCSRMatrix
precon_test_par_object(HYPRE_IJMatrix mat)
{
   void *object = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(mat, &object), 0);
   return (HYPRE_ParCSRMatrix)object;
}

static void
precon_test_destroy_single_matrix(HYPRE_ParCSRMatrix matrix)
{
   HYPRE_Precision previous = hypredrv_PrecisionPush(HYPRE_REAL_SINGLE);
   HYPRE_ParCSRMatrixDestroy(matrix);
   hypredrv_PrecisionPop(previous);
}
#endif

/* Refreshing a converted copy keeps the object only when the sparsity pattern
 * is the same. Equal row, column and nonzero counts are not enough: hypre's
 * copy overwrites the index arrays without rebuilding what depends on them. */
static void
test_PreconMatrixRefresh_replaces_copy_on_new_pattern(void)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   TEST_HYPRE_INIT();

   HYPRE_IJMatrix first      = precon_test_ij_matrix_diag_plus_one(2.0, 0, 1);
   HYPRE_IJMatrix new_values = precon_test_ij_matrix_diag_plus_one(5.0, 0, 1);
   HYPRE_IJMatrix new_column = precon_test_ij_matrix_diag_plus_one(2.0, 0, 2);
   HYPRE_IJMatrix new_row    = precon_test_ij_matrix_diag_plus_one(2.0, 1, 2);

   HYPRE_ParCSRMatrix copy =
      HYPRE_ParCSRMatrixClone_mp(precon_test_par_object(first), HYPRE_REAL_SINGLE);
   HYPRE_ParCSRMatrix original = copy, retired = NULL;
   ASSERT_NOT_NULL(copy);

   /* Same pattern: entries copied into the same object */
   ASSERT_EQ(hypredrv_PrecisionMatrixRefresh(
                MPI_COMM_SELF, precon_test_par_object(new_values), &copy, &retired),
             PRECISION_REFRESH_COPIED);
   ASSERT_PTR_EQ(copy, original);
   ASSERT_NULL(retired);
   ASSERT_EQ_DOUBLE((double)((float *)hypre_CSRMatrixData(
                       hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)copy)))[0],
                    5.0, 1e-6);

   /* Same counts and row pointers, other column: a new object, the old one is
    * handed back because hypre may still reference it */
   ASSERT_EQ(hypredrv_PrecisionMatrixRefresh(
                MPI_COMM_SELF, precon_test_par_object(new_column), &copy, &retired),
             PRECISION_REFRESH_REBUILT);
   ASSERT_TRUE(copy != original);
   ASSERT_PTR_EQ(retired, original);
   ASSERT_EQ(hypre_ParCSRMatrixPrecision((hypre_ParCSRMatrix *)copy), HYPRE_REAL_SINGLE);
   ASSERT_EQ(hypre_CSRMatrixJ(hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)copy))[1], 2);

   /* Same counts, other row pointers: the copy in the retired slot is the one hypre was
    * set up on, so it stays and the one replaced now is released */
   ASSERT_EQ(hypredrv_PrecisionMatrixRefresh(
                MPI_COMM_SELF, precon_test_par_object(new_row), &copy, &retired),
             PRECISION_REFRESH_REBUILT);
   ASSERT_PTR_EQ(retired, original);
   ASSERT_EQ(hypre_CSRMatrixI(hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)copy))[1], 1);

   /* Without a retired slot the object is kept and takes the new contents */
   HYPRE_ParCSRMatrix kept = copy;
   ASSERT_EQ(hypredrv_PrecisionMatrixRefresh(
                MPI_COMM_SELF, precon_test_par_object(new_column), &copy, NULL),
             PRECISION_REFRESH_REBUILT);
   ASSERT_PTR_EQ(copy, kept);
   ASSERT_EQ(hypre_ParCSRMatrixPrecision((hypre_ParCSRMatrix *)copy), HYPRE_REAL_SINGLE);
   ASSERT_EQ(hypre_CSRMatrixJ(hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)copy))[1], 2);

   /* A missing source changes nothing */
   HYPRE_ParCSRMatrix before = copy;
   ASSERT_EQ(hypredrv_PrecisionMatrixRefresh(MPI_COMM_SELF, NULL, &copy, &retired),
             PRECISION_REFRESH_FAILED);
   ASSERT_PTR_EQ(copy, before);

   precon_test_destroy_single_matrix(copy);
   precon_test_destroy_single_matrix(retired);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(first), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(new_values), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(new_column), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(new_row), 0);
   TEST_HYPRE_FINALIZE();
#endif
}

/* hypre prints unusable statistics for long double objects, so the print level
 * handed to it is zero there and unchanged at the other precisions. */
static void
test_PreconPrintLevel_off_for_long_double(void)
{
   ASSERT_EQ(hypredrv_PrecisionPrintLevel(3), 3);
   ASSERT_EQ(hypredrv_PrecisionActive(), HYPRE_OBJECT_PRECISION);
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   TEST_HYPRE_INIT();
   HYPRE_Precision previous = hypredrv_PrecisionPush(HYPRE_REAL_SINGLE);
   ASSERT_EQ(hypredrv_PrecisionActive(), HYPRE_REAL_SINGLE);
   ASSERT_EQ(hypredrv_PrecisionPrintLevel(3), 3);
   hypredrv_PrecisionPop(previous);

   previous = hypredrv_PrecisionPush(HYPRE_REAL_LONGDOUBLE);
   ASSERT_EQ(hypredrv_PrecisionPrintLevel(3), 0);
   ASSERT_EQ(hypredrv_PrecisionPrintLevel(0), 0);
   hypredrv_PrecisionPop(previous);
   ASSERT_EQ(hypredrv_PrecisionPrintLevel(3), 3);
   TEST_HYPRE_FINALIZE();
#endif
}

/* Rigid-body modes are filled as HYPRE_Complex data and must reach hypre at the
 * AMG precision: tagged and stored at that precision, with the source values. */
static void
test_AMGSetRBMs_converted_to_amg_precision(void)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   static const HYPRE_Complex values[6][4] = {
      {0.0, 1.0, 2.0, 3.0},     {10.0, 11.0, 12.0, 13.0}, {20.0, 21.0, 22.0, 23.0},
      {30.0, 31.0, 32.0, 33.0}, {40.0, 41.0, 42.0, 43.0}, {50.0, 51.0, 52.0, 53.0},
   };

   TEST_HYPRE_INIT();
   HYPRE_IJVector vec_nn = precon_test_ij_multivector(4, 6, &values[0][0]);

   AMG_args args;
   hypredrv_FieldDefaults(&hypredrv_AMGSchema, &args);
   args.coarsening.nodal = 4;
   args.precision        = HYPRE_REAL_SINGLE;

   /* Callers create the modes under the AMG precision guard. */
   HYPRE_Precision previous = hypredrv_PrecisionPush(args.precision);
   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetRBMs(&args, vec_nn);
   hypredrv_PrecisionPop(previous);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.num_rbms, 3);

   for (int mode = 0; mode < 3; mode++)
   {
      hypre_ParVector *rbm = (hypre_ParVector *)args.rbms[mode];
      ASSERT_NOT_NULL(rbm);
      ASSERT_EQ(hypre_ParVectorPrecision(rbm), HYPRE_REAL_SINGLE);
      const float *data =
         (const float *)hypre_VectorData(hypre_ParVectorLocalVector(rbm));
      for (int i = 0; i < 4; i++)
      {
         ASSERT_EQ_DOUBLE((double)data[i], (double)values[3 + mode][i], 1e-6);
      }
   }

   /* Destroyed from outside the guard, under each vector's own precision. */
   hypredrv_AMGDestroyRBMs(&args);
   ASSERT_EQ(args.num_rbms, 0);
   HYPRE_IJVectorDestroy(vec_nn);
   TEST_HYPRE_FINALIZE();
#endif
}

/* A single-precision MGR works on a converted copy of the application coarse
 * matrix. A setup after the application changed that matrix's sparsity replaces
 * the copy; a setup that cannot run keeps the vectors hypre still references. */
static void
test_PreconSetup_mgr_user_coarse_matrix_refresh_at_single_precision(void)
{
#if defined(HYPREDRV_HAVE_MIXED_PRECISION) && HYPRE_CHECK_MIN_VERSION(30100, 77)
   TEST_HYPRE_INIT();

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_IJMatrix mat_A  = precon_test_ij_matrix_diag(3, 2.0);
   HYPRE_IJMatrix dense  = precon_test_ij_matrix_2x2();
   HYPRE_IJMatrix sparse = precon_test_ij_matrix_diag(2, 3.0);
   HYPRE_IJVector b      = precon_test_ij_vector_constant(3, 1.0);
   HYPRE_IJVector x      = precon_test_ij_vector_constant(3, 0.0);
   void          *par_A = NULL, *par_b = NULL, *par_x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(mat_A, &par_A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(b, &par_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(x, &par_x), 0);

   hypredrv_MatrixSlot slots[MAX_MGR_LEVELS - 1] = {0};
   PreconOperators     ops                       = {0};
   ops.coarse_schur                              = slots;
   precon_args  args;
   HYPRE_Precon precon = NULL;

   precon_test_configure_compacted_coarse_mgr(&args, 6);
   args.mgr.precision = HYPRE_REAL_SINGLE;
   slots[1].handle    = (HYPRE_Matrix)dense;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, &args, dofmap, NULL, &precon, NULL, 0, &ops);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   HYPRE_ParCSRMatrix first_copy = args.mgr.coarse_schur_copy[1];
   ASSERT_NOT_NULL(first_copy);

   hypredrv_PreconKrylovSetup((HYPRE_Solver)precon, (HYPRE_Matrix)par_A,
                              (HYPRE_Vector)par_b, (HYPRE_Vector)par_x);
   HYPRE_ClearAllErrors();
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_PTR_EQ(args.mgr.coarse_schur_copy[1], first_copy);
   HYPRE_ParVector setup_b = precon->copies.setup_b;
   HYPRE_ParVector setup_x = precon->copies.setup_x;
   ASSERT_NOT_NULL(setup_b);
   ASSERT_NOT_NULL(setup_x);

   /* The coarse matrix is gone: the native setup does not run, so hypre still
    * holds the vectors of the previous setup and they must survive */
   slots[1].handle = NULL;
   ASSERT_TRUE(hypredrv_PreconKrylovSetup((HYPRE_Solver)precon, (HYPRE_Matrix)par_A,
                                          (HYPRE_Vector)par_b, (HYPRE_Vector)par_x) != 0);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
   ASSERT_PTR_EQ(precon->copies.setup_b, setup_b);
   ASSERT_PTR_EQ(precon->copies.setup_x, setup_x);
   ASSERT_PTR_EQ(args.mgr.coarse_schur_copy[1], first_copy);

   /* Same slot, another sparsity pattern: the copy takes the new contents but
    * keeps its address, which is how hypre recognises it as borrowed */
   slots[1].handle = (HYPRE_Matrix)sparse;
   hypredrv_ErrorCodeResetAll();
   HYPRE_ClearAllErrors();
   hypredrv_PreconKrylovSetup((HYPRE_Solver)precon, (HYPRE_Matrix)par_A,
                              (HYPRE_Vector)par_b, (HYPRE_Vector)par_x);
   HYPRE_ClearAllErrors();
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_PTR_EQ(args.mgr.coarse_schur_copy[1], first_copy);
   ASSERT_EQ(hypre_CSRMatrixNumNonzeros(hypre_ParCSRMatrixDiag(
                (hypre_ParCSRMatrix *)args.mgr.coarse_schur_copy[1])),
             2);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   HYPRE_IJMatrixDestroy(mat_A);
   HYPRE_IJMatrixDestroy(dense);
   HYPRE_IJMatrixDestroy(sparse);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJVectorDestroy(x);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
#endif
}

static void
test_mgr_grelax_rejects_mixed_case_direct_solver_and_null_reuse(void)
{
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);

   YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *mgr_node = hypredrv_YAMLnodeCreate("mgr", "", 1);
   YAMLnode *levels   = hypredrv_YAMLnodeCreate("level", "", 2);
   YAMLnode *lvl0     = hypredrv_YAMLnodeCreate("0", "", 3);
   YAMLnode *fdofs    = hypredrv_YAMLnodeCreate("f_dofs", "[0]", 4);
   YAMLnode *grelax   = hypredrv_YAMLnodeCreate("g_relaxation", "", 4);
   YAMLnode *direct   = hypredrv_YAMLnodeCreate("MUMPS", "", 5);
   hypredrv_YAMLnodeAddChild(parent, mgr_node);
   hypredrv_YAMLnodeAddChild(mgr_node, levels);
   hypredrv_YAMLnodeAddChild(levels, lvl0);
   hypredrv_YAMLnodeAddChild(lvl0, fdofs);
   hypredrv_YAMLnodeAddChild(lvl0, grelax);
   hypredrv_YAMLnodeAddChild(grelax, direct);

   hypredrv_ErrorStateReset();
   hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
   ASSERT_EQ(args.mgr.level[0].g_relaxation.use_krylov, 0);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_PreconArgsDestroyOwnedConfig(&args);

   ASSERT_EQ(hypredrv_PreconKrylovReuse(NULL, NULL, NULL, NULL), 0);
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   fprintf(stderr, "SKIP: preconditioner tests require hypre >= 2.21.0\n");
   MPI_Finalize();
   return 0;
#endif

   TEST_HYPRE_INIT();

   RUN_TEST(test_precon_schema_defaults_and_method_args);
   RUN_TEST(test_precon_reuse_yaml_parsing);
   RUN_TEST(test_precon_reuse_yaml_validation_errors);
   RUN_TEST(test_precon_reuse_static_and_lifecycle);
   RUN_TEST(test_precon_reuse_adaptive_guards_and_scopes);
   RUN_TEST(test_precon_reuse_adaptive_means_transforms_and_history);

   RUN_TEST(test_precon_create_setup_destroy_errors_and_none);
   RUN_TEST(test_precon_lifecycles_core_methods);
   RUN_TEST(test_amg_dof_func_air_rbms_and_destroy_paths);
   RUN_TEST(test_amg_negative_air_sweeps_are_rejected);
   RUN_TEST(test_ams_ads_args_lifecycles_and_operator_checks);
   RUN_TEST(test_precon_supports_device);

   RUN_TEST(test_mgr_frelax_ownership_binding_and_dispatch);
   RUN_TEST(test_mgr_grelax_runtime_and_cleanup);
   RUN_TEST(test_mgr_scaled_frelax_and_minimal_apply);
   RUN_TEST(test_mgr_feature_requirements);
   RUN_TEST(test_mgr_matched_schur_and_interp_validation);
   RUN_TEST(test_mgr_coarsest_level_and_yaml_edges);
   RUN_TEST(test_mgr_nested_solvers_and_destroy_variants);
   RUN_TEST(test_mgr_component_reuse_refresh_and_failed_setup);
   RUN_TEST(test_mgr_component_reuse_needs_no_setup_matrix);
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   RUN_TEST(test_mgr_dofmap_resolution_and_validation);
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 5)
   RUN_TEST(test_mgr_nested_validation_errors);
#endif

   RUN_TEST(test_ilu_fsai_schwarz_args_and_schema);
   RUN_TEST(test_amg_subblock_args_and_schema);

   RUN_TEST(test_PreconPrecision_valid_values_and_defaults);
   RUN_TEST(test_PreconSetArgsFromYAML_precision_rejects_invalid_value);
   RUN_TEST(test_PreconSetArgsFromYAML_mgr_nested_precision);
   RUN_TEST(test_PreconSetArgsFromYAML_precision_requires_mixed_build);
   RUN_TEST(test_MGRArgsForcePrecision_coerces_nested_components);
   RUN_TEST(test_PreconApply_single_precision_standalone);
   RUN_TEST(test_PreconApply_non_double_ignores_stale_hypre_error);
   RUN_TEST(test_AMGSetDofFunc_non_double_precision);
   RUN_TEST(test_PreconKrylovSetup_keeps_converted_setup_vectors);
   RUN_TEST(test_PreconApply_matching_precision_makes_no_copies);
   RUN_TEST(test_PreconApply_converts_apply_time_matrix);
   RUN_TEST(test_PreconKrylovReuse_converted_matrix_lifetime);
   RUN_TEST(test_PreconMatrixRefresh_replaces_copy_on_new_pattern);
   RUN_TEST(test_PreconPrintLevel_off_for_long_double);
   RUN_TEST(test_AMGSetRBMs_converted_to_amg_precision);
   RUN_TEST(test_PreconSetup_mgr_user_coarse_matrix_refresh_at_single_precision);
   RUN_TEST(test_mgr_grelax_rejects_mixed_case_direct_solver_and_null_reuse);

   TEST_HYPRE_FINALIZE();
   MPI_Finalize();
   return 0;
}
