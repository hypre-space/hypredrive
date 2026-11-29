#include <mpi.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "HYPRE.h"
#include "_hypre_parcsr_ls.h" // for hypre_ParAMGDataDofFunc
#include "_hypre_utilities.h"
#include "internal/amg.h"
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/fsai.h"
#include "internal/gen_macros.h"
#include "internal/ilu.h"
#include "internal/solver.h"
#include "internal/mgr.h"
#include "internal/mgr_internal.h"
#include "internal/precon.h"
#include "internal/yaml.h"
#include "logging.h"
#include "test_helpers.h"
#include "test_ij_helpers.h"

/* Forward declarations for internal AMG functions */
void           hypredrv_AMGintSetDefaultArgs(AMGint_args *);
void           hypredrv_AMGcsnSetDefaultArgs(AMGcsn_args *);
void           hypredrv_AMGrlxSetDefaultArgs(AMGrlx_args *);

static HYPRE_IJMatrix precon_test_ij_matrix_4x4(void);

static YAMLnode *
add_child(YAMLnode *parent, const char *key, const char *val, int level)
{
   YAMLnode *child = hypredrv_YAMLnodeCreate(key, val, level);
   hypredrv_YAMLnodeAddChild(parent, child);
   return child;
}

static YAMLnode *
make_scalar_node(const char *key, const char *value)
{
   YAMLnode *node   = hypredrv_YAMLnodeCreate(key, "", 0);
   node->mapped_val = strdup(value);
   return node;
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

/* Invalid preconditioner enum for checking method validation at creation. */
static const precon_t PRECON_INVALID = (precon_t)9999;

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
static HYPRE_IJVector
precon_test_ij_multivector_comm(MPI_Comm comm, HYPRE_Int num_entries,
                                HYPRE_Int num_components,
                                const HYPRE_Complex *values)
{
   HYPRE_IJVector vec = NULL;
   ASSERT_GT(num_entries, 0);
   ASSERT_GT(num_components, 0);
   ASSERT_NOT_NULL(values);

   int rank = 0;
   MPI_Comm_rank(comm, &rank);
   HYPRE_BigInt jlower = (HYPRE_BigInt)rank * num_entries;
   ASSERT_EQ(HYPRE_IJVectorCreate(comm, jlower, jlower + num_entries - 1, &vec), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(vec, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorSetNumComponents(vec, num_components), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize_v2(vec, HYPRE_MEMORY_HOST), 0);

   HYPRE_BigInt *indices = malloc((size_t)num_entries * sizeof(*indices));
   ASSERT_NOT_NULL(indices);
   for (HYPRE_Int i = 0; i < num_entries; i++)
   {
      indices[i] = jlower + i;
   }

   for (HYPRE_Int component = 0; component < num_components; component++)
   {
      ASSERT_EQ(HYPRE_IJVectorSetComponent(vec, component), 0);
      ASSERT_EQ(
         HYPRE_IJVectorSetValues(vec, num_entries, indices,
                                 values + ((size_t)component * (size_t)num_entries)),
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
      {
         ASSERT_TRUE(data[i] == expected[mode][i]);
      }
   }
}
#endif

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

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
static void
test_AMGSetRBMs_full_and_projected_modes(void)
{
   static const HYPRE_Complex values[6][4] = {
      {0.0, 0.0, 0.0, 0.0},     {1.0, 1.0, 1.0, 1.0},     {2.0, 2.0, 2.0, 2.0},
      {30.0, 31.0, 32.0, 33.0}, {40.0, 41.0, 42.0, 43.0}, {50.0, 51.0, 52.0, 53.0},
   };
   static const HYPRE_Complex expected_full[3][4] = {
      {30.0, 31.0, 32.0, 33.0},
      {40.0, 41.0, 42.0, 43.0},
      {50.0, 51.0, 52.0, 53.0},
   };
   static const HYPRE_Complex expected_projected[3][4] = {
      {30.0, 32.0, 33.0, 0.0},
      {40.0, 42.0, 43.0, 0.0},
      {50.0, 52.0, 53.0, 0.0},
   };

   TEST_HYPRE_INIT();
   HYPRE_IJVector vec_nn = precon_test_ij_multivector(4, 6, &values[0][0]);

   AMG_args args;
   hypredrv_AMGSetDefaultArgs(&args);
   args.coarsening.nodal = 4;

   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetRBMs(&args, vec_nn);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.interp_vec_variant, 2);
   assert_amg_rbm_values(&args, 4, expected_full);

   /* A component refresh must replace full-system modes with current F modes. */
   int           labels[4] = {2, 1, 2, 0};
   IntArray      dofmap    = {.data = labels, .size = 4};
   StackIntArray f_dofs    = STACK_INTARRAY_CREATE();
   f_dofs.data[0]          = 2;
   f_dofs.data[1]          = 0;
   f_dofs.size             = 2;
   hypredrv_AMGSetProjectedRBMs(&args, vec_nn, &dofmap, 1, f_dofs.data,
                                f_dofs.size);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.interp_vec_variant, 1);
   assert_amg_rbm_values(&args, 3, expected_projected);

   HYPRE_ParVector projected_rbms[3] = {args.rbms[0], args.rbms[1], args.rbms[2]};
   hypredrv_AMGSetProjectedRBMs(&args, vec_nn, &dofmap, 1, f_dofs.data,
                                f_dofs.size);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   for (int i = 0; i < 3; i++)
   {
      ASSERT_TRUE(args.rbms[i] == projected_rbms[i]);
   }

   /* A setter generation change invalidates the cache even if allocator reuse
      leaves both input handles numerically unchanged. */
   hypredrv_AMGSetProjectedRBMs(&args, vec_nn, &dofmap, 2, f_dofs.data,
                                f_dofs.size);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.rbm_source_generation, 2);
   assert_amg_rbm_values(&args, 3, expected_projected);

   /* Rebuilding in the other direction also replaces the cached vectors. */
   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetRBMs(&args, vec_nn);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.interp_vec_variant, 2);
   assert_amg_rbm_values(&args, 4, expected_full);

   hypredrv_AMGDestroyRBMs(&args);
   ASSERT_EQ(args.interp_vec_variant, 2);
   HYPRE_IJVectorDestroy(vec_nn);
   TEST_HYPRE_FINALIZE();
}

static void
test_AMGSetRBMs_validation_paths(void)
{
   static const HYPRE_Complex values[6][4] = {
      {0.0, 0.0, 0.0, 0.0}, {1.0, 1.0, 1.0, 1.0}, {2.0, 2.0, 2.0, 2.0},
      {3.0, 3.0, 3.0, 3.0}, {4.0, 4.0, 4.0, 4.0}, {5.0, 5.0, 5.0, 5.0},
   };

   TEST_HYPRE_INIT();
   HYPRE_IJVector vec_nn = precon_test_ij_multivector(4, 6, &values[0][0]);
   AMG_args       args;
   hypredrv_AMGSetDefaultArgs(&args);

   /* Nodal coarsening is the only configuration that consumes these modes. */
   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetRBMs(&args, vec_nn);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.num_rbms, 0);
   hypredrv_AMGSetProjectedRBMs(&args, vec_nn, NULL, 1, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   args.coarsening.nodal = 4;
   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetRBMs(&args, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.num_rbms, 0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetProjectedRBMs(&args, NULL, NULL, 1, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.num_rbms, 0);

   int           labels[4] = {0, 1, 0, 1};
   IntArray      dofmap    = {.data = labels, .size = 4};
   StackIntArray f_dofs    = STACK_INTARRAY_CREATE();
   f_dofs.data[0]          = 99;
   f_dofs.size             = 1;

   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetProjectedRBMs(&args, vec_nn, &dofmap, 1, f_dofs.data,
                                f_dofs.size);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.num_rbms, 0);

   HYPRE_IJVector short_vec = precon_test_ij_multivector(4, 1, &values[0][0]);
   f_dofs.data[0]           = 0;
   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetProjectedRBMs(&args, short_vec, &dofmap, 2, f_dofs.data,
                                f_dofs.size);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.num_rbms, 0);

   hypredrv_AMGDestroyRBMs(NULL);
   HYPRE_IJVectorDestroy(short_vec);
   HYPRE_IJVectorDestroy(vec_nn);
   TEST_HYPRE_FINALIZE();
}

static void
test_AMGSetProjectedRBMs_collective_cache_miss(void)
{
   static const HYPRE_Complex values[6][4] = {
      {0.0, 0.0, 0.0, 0.0},     {1.0, 1.0, 1.0, 1.0},     {2.0, 2.0, 2.0, 2.0},
      {30.0, 31.0, 32.0, 33.0}, {40.0, 41.0, 42.0, 43.0}, {50.0, 51.0, 52.0, 53.0},
   };
   static const HYPRE_Complex expected[3][4] = {
      {30.0, 32.0, 33.0, 0.0},
      {40.0, 42.0, 43.0, 0.0},
      {50.0, 52.0, 53.0, 0.0},
   };

   TEST_HYPRE_INIT();
   HYPRE_IJVector vec_nn =
      precon_test_ij_multivector_comm(MPI_COMM_WORLD, 4, 6, &values[0][0]);
   int labels[4] = {2, 1, 2, 0};
   int selected[2] = {2, 0};
   IntArray dofmap = {.data = labels, .size = 4};
   AMG_args args;
   hypredrv_AMGSetDefaultArgs(&args);
   args.coarsening.nodal = 4;

   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetProjectedRBMs(&args, vec_nn, &dofmap, 1, selected, 2);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   if (rank == 0)
   {
      hypredrv_AMGDestroyRBMs(&args);
   }
   MPI_Barrier(MPI_COMM_WORLD);

   /* Rank zero misses while its peers hit. The collective decision makes every
      rank rebuild instead of letting the peers skip the reductions below. */
   hypredrv_AMGSetProjectedRBMs(&args, vec_nn, &dofmap, 1, selected, 2);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.rbm_source_generation, 1);
   assert_amg_rbm_values(&args, 3, expected);

   hypredrv_AMGDestroyRBMs(&args);
   HYPRE_IJVectorDestroy(vec_nn);
   TEST_HYPRE_FINALIZE();
}
#endif

static void
test_PreconGetValidKeys_contains_expected(void)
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
}

static void
test_PreconGetValidTypeIntMap_contains_known_types(void)
{
   StrIntMapArray map = hypredrv_PreconGetValidTypeIntMap();

   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "amg", NULL));
   ASSERT_MAP_VALUE(map, "amg", PRECON_BOOMERAMG);

   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "jacobi", NULL));
   ASSERT_MAP_VALUE(map, "jacobi", PRECON_BOOMERAMG);

   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "gauss-seidel", NULL));
   ASSERT_MAP_VALUE(map, "gauss-seidel", PRECON_BOOMERAMG);

   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "mgr", NULL));
   ASSERT_MAP_VALUE(map, "mgr", PRECON_MGR);

   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "ams", NULL));
   ASSERT_MAP_VALUE(map, "ams", PRECON_AMS);

   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "ads", NULL));
   ASSERT_MAP_VALUE(map, "ads", PRECON_ADS);
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "schwarz", NULL));
   ASSERT_MAP_VALUE(map, "schwarz", PRECON_SCHWARZ);
#endif
}

static void
test_PreconSetDefaultArgs_resets_reuse(void)
{
   precon_args args;
   args.reuse = 42;

   hypredrv_PreconSetDefaultArgs(&args);

   ASSERT_EQ(args.reuse, 0);
}

static void
test_PreconSetMethodArgs_sets_fields(void)
{
   precon_args args;

   hypredrv_PreconSetDefaultArgs(&args);
   args.amg.max_iter = 1; /* default */

   YAMLnode *parent     = hypredrv_YAMLnodeCreate("preconditioner", "", 0);

   YAMLnode *amg_node = add_child(parent, "amg", "", 1);
   add_child(amg_node, "max_iter", "5", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_BOOMERAMG, &args, amg_node);

   ASSERT_EQ(amg_node->valid, YAML_NODE_VALID);
   ASSERT_EQ(args.reuse, 0);
   ASSERT_EQ(args.amg.max_iter, 5);

   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconSetMethodArgs_empty_body_defaults(void)
{
   precon_args args;
   args.reuse = 7;
   YAMLnode *body = hypredrv_YAMLnodeCreate("amg", "", 0);
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_BOOMERAMG, &args, body);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.reuse, 0);
   ASSERT_EQ(args.amg.max_iter, 1);
   ASSERT_EQ(body->valid, YAML_NODE_VALID);
   hypredrv_YAMLnodeDestroy(body);
}

static void
test_PreconSetMethodArgs_mgr_coarsest_level_spdirect_flat(void)
{
   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *mgr_node = add_child(parent, "mgr", "", 1);
   add_child(mgr_node, "coarsest_level", "spdirect", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);

   /* Flat value must map to type=29 (spdirect) */
   ASSERT_EQ(args.mgr.coarsest_level.type, 29);

   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconSetMethodArgs_mgr_coarsest_level_ilu_flat_sets_type(void)
{
   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *mgr_node = add_child(parent, "mgr", "", 1);
   add_child(mgr_node, "coarsest_level", "ilu", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);

   /* Flat value must map to MGR coarsest ILU type=32 */
   ASSERT_EQ(args.mgr.coarsest_level.type, 32);

   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconSetMethodArgs_mgr_coarsest_level_ilu_nested_sets_type_and_args(void)
{
   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *mgr_node = add_child(parent, "mgr", "", 1);
   YAMLnode *cls_node = add_child(mgr_node, "coarsest_level", "", 2);
   YAMLnode *ilu_node = add_child(cls_node, "ilu", "", 3);
   add_child(ilu_node, "type", "bj-ilut", 4);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_MGR, &args, mgr_node);

   ASSERT_EQ(args.mgr.coarsest_level.type, 32);
   /* ILU type bj-ilut should map to 1 */
   ASSERT_EQ(args.mgr.coarsest_level.ilu.type, 1);

   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconSetMethodArgs_rejects_unknown_key(void)
{
   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);

   YAMLnode *parent       = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *unknown_node = add_child(parent, "unknown", "value", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_BOOMERAMG, &args, unknown_node);

   ASSERT_EQ(unknown_node->valid, YAML_NODE_INVALID_KEY);
   ASSERT_EQ(args.reuse, 0); /* remains default */

   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuse_null_args_noop(void)
{
   hypredrv_PreconReuseSetDefaultArgs(NULL);
   hypredrv_PreconReuseDestroyArgs(NULL);
   hypredrv_PreconReuseStateDestroy(NULL);
   hypredrv_PreconReuseStateRecordObservation(NULL, NULL);
}

#if HYPRE_CHECK_MIN_VERSION(30100, 0)
static void
test_mgr_nested_frelax_native_dispatch(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   MGR_args args, parent;
   hypredrv_MGRSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&parent);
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
   HYPRE_Solver wrapper             = hypredrv_MGRNestedFRelaxCreate(&parent, 0, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(wrapper);
   ASSERT_PTR_EQ(args.dofmap, dofmap);
   hypredrv_IntArrayDestroy(&dofmap);
   args.dofmap = parent.dofmap = NULL;
   hypre_Solver  *base     = (hypre_Solver *)wrapper;
   HYPRE_IJMatrix matrix   = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector rhs      = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector solution = create_test_ijvector_1x1(0.0);
   void          *A = NULL, *b = NULL, *x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(rhs, &b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(solution, &x), 0);
   ASSERT_EQ(
      hypre_SolverSetup(base)(wrapper, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x),
      0);
   ASSERT_EQ(
      hypre_SolverSolve(base)(wrapper, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x),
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
   ASSERT_EQ(HYPRE_IJMatrixDestroy(matrix), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(rhs), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(solution), 0);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

static void
test_mgr_nested_frelax_release_unowned_handles(void)
{
   hypredrv_MGRNestedFRelaxDestroy(NULL);
   HYPRE_Solver solver = NULL;
   hypredrv_MGRNestedFRelaxDestroy(&solver);
   ASSERT_NULL(solver);
   solver = (HYPRE_Solver)(uintptr_t)1;
   hypredrv_MGRNestedFRelaxDestroy(&solver);
   ASSERT_NULL(solver);
}

static void
test_mgr_nested_frelax_owns_creation(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   ASSERT_NULL(hypredrv_MGRNestedFRelaxCreate(NULL, 0, NULL, 0));
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   for (int path = 0; path < 11; path++)
   {
      hypredrv_ErrorStateReset();
      MGR_args parent, child;
      hypredrv_MGRSetDefaultArgs(&parent);
      hypredrv_MGRSetDefaultArgs(&child);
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

      /* Recover with the same configuration objects and release the source
       * inputs before the hierarchy. The projected sparse labels still select
       * the configured child F-points; native markers preserve row order. */
      hypredrv_ErrorStateReset();
      parent.dofmap                    = dofmap;
      parent.level[0].f_relaxation.mgr = &child;
      parent.level[0].f_dofs           = (StackIntArray){.data = {7, 2}, .size = 2};
      child.num_levels                 = 2;
      child.coarsest_level.type        = 0;
      solver = hypredrv_MGRNestedFRelaxCreate(&parent, 0, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(solver);
      ASSERT_PTR_EQ(child.dofmap, dofmap);
      ASSERT_PTR_EQ(child.vec_nn, saved_rhs);
      ASSERT_EQ_SIZE(child.point_marker_size, 3);
      ASSERT_EQ(child.level[0].f_dofs.data[0], 7);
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
      ASSERT_EQ_SIZE(child.point_marker_size, 0);
      hypredrv_MGRNestedFRelaxDestroy(&alias);
      ASSERT_NULL(alias);
   }
   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_PreconArgsSetDefaultsForMethod_and_type_map(void)
{
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, NULL);

   StrIntMapArray types = hypredrv_PreconGetValidTypeIntMap();
   ASSERT_TRUE(types.size > 0);
   ASSERT_MAP_VALUE(types, "mgr", (int)PRECON_MGR);

   precon_args args;
   memset(&args, 0, sizeof(args));
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_ILU, &args);
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_FSAI, &args);
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_AMS, &args);
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_ADS, &args);
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_NONE, &args);
   hypredrv_PreconArgsSetDefaultsForMethod((precon_t)999, &args);
}

static void
test_PreconReuseSetArgsFromYAML_adaptive_type_parses_components(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "enabled", "yes", 1);
   add_child(parent, "type", "adaptive", 1);

   YAMLnode *guards = add_child(parent, "guards", "", 1);
   add_child(guards, "min_reuse_solves", "1", 2);
   add_child(guards, "max_reuse_solves", "7", 2);
   add_child(guards, "min_history_points", "2", 2);
   add_child(guards, "bad_decisions_to_rebuild", "3", 2);
   add_child(guards, "max_iteration_ratio", "2.25", 2);
   add_child(guards, "max_solve_time_ratio", "1.75", 2);
   add_child(guards, "rebuild_on_new_timestep", "yes", 2);
   add_child(guards, "rebuild_on_solver_failure", "no", 2);

   YAMLnode *adaptive = add_child(parent, "adaptive", "", 1);
   add_child(adaptive, "rebuild_threshold", "0.75", 2);
   YAMLnode *components = add_child(adaptive, "components", "", 2);
   YAMLnode *item       = add_child(components, "-", "", 3);
   add_child(item, "name", "iters-rms", 4);
   add_child(item, "metric", "iterations", 4);
   add_child(item, "weight", "2.0", 4);
   add_child(item, "target", "1.5", 4);
   add_child(item, "scale", "0.25", 4);
   YAMLnode *mean = add_child(item, "mean", "", 4);
   add_child(mean, "kind", "rms", 5);
   YAMLnode *transform = add_child(item, "transform", "", 4);
   add_child(transform, "kind", "ratio_to_baseline", 5);
   add_child(transform, "baseline", "rebuild", 5);
   YAMLnode *history = add_child(item, "history", "", 4);
   add_child(history, "source", "active_level", 5);
   add_child(history, "level", "0", 5);
   add_child(history, "max_points", "3", 5);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_EQ(args.guards.min_reuse_solves, 1);
   ASSERT_EQ(args.guards.max_reuse_solves, 7);
   ASSERT_EQ(args.guards.min_history_points, 2);
   ASSERT_EQ(args.guards.bad_decisions_to_rebuild, 3);
   ASSERT_EQ_DOUBLE(args.guards.max_iteration_ratio, 2.25, 1.0e-12);
   ASSERT_EQ_DOUBLE(args.guards.max_solve_time_ratio, 1.75, 1.0e-12);
   ASSERT_EQ(args.guards.rebuild_on_new_timestep, 1);
   ASSERT_EQ(args.guards.rebuild_on_solver_failure, 0);
   ASSERT_EQ_DOUBLE(args.adaptive.rebuild_threshold, 0.75, 1.0e-12);
   ASSERT_EQ_SIZE(args.adaptive.num_components, 1);
   ASSERT_STREQ(args.adaptive.components[0].name, "iters-rms");
   ASSERT_EQ(args.adaptive.components[0].metric, PRECON_REUSE_METRIC_ITERATIONS);
   ASSERT_EQ_DOUBLE(args.adaptive.components[0].weight, 2.0, 1.0e-12);
   ASSERT_EQ(args.adaptive.components[0].mean.kind, PRECON_REUSE_MEAN_RMS);
   ASSERT_EQ(args.adaptive.components[0].history.source,
             PRECON_REUSE_HISTORY_ACTIVE_LEVEL);
   ASSERT_EQ(args.adaptive.components[0].history.level, 0);
   ASSERT_EQ(args.adaptive.components[0].history.max_points, 3);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_adaptive_scalar_installs_default_components(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "adaptive", 0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_EQ(args.guards.min_history_points, 3);
   ASSERT_EQ(args.guards.bad_decisions_to_rebuild, 2);
   ASSERT_EQ_DOUBLE(args.guards.max_iteration_ratio, 3.0, 1.0e-12);
   ASSERT_EQ_SIZE(args.adaptive.num_components, 2);

   ASSERT_STREQ(args.adaptive.components[0].name, "efficiency");
   ASSERT_EQ(args.adaptive.components[0].metric,
             PRECON_REUSE_METRIC_SOLVE_OVERHEAD_VS_SETUP);
   ASSERT_EQ(args.adaptive.components[0].transform.kind, PRECON_REUSE_TRANSFORM_RAW);
   ASSERT_EQ(args.adaptive.components[0].history.source,
             PRECON_REUSE_HISTORY_LINEAR_SOLVES);

   ASSERT_STREQ(args.adaptive.components[1].name, "stability");
   ASSERT_EQ(args.adaptive.components[1].metric, PRECON_REUSE_METRIC_ITERATIONS);
   ASSERT_EQ(args.adaptive.components[1].mean.kind, PRECON_REUSE_MEAN_RMS);
   ASSERT_EQ(args.adaptive.components[1].transform.kind,
             PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_adaptive_allows_disabled_hard_guards(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "enabled", "yes", 1);
   add_child(parent, "type", "adaptive", 1);

   YAMLnode *guards = add_child(parent, "guards", "", 1);
   add_child(guards, "max_iteration_ratio", "-1", 2);
   add_child(guards, "max_solve_time_ratio", "-1", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_EQ_DOUBLE(args.guards.max_iteration_ratio, -1.0, 1.0e-12);
   ASSERT_EQ_DOUBLE(args.guards.max_solve_time_ratio, -1.0, 1.0e-12);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_adaptive_rebuild_on_new_level_block_sequence(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "enabled", "yes", 1);
   add_child(parent, "type", "adaptive", 1);

   YAMLnode *guards = add_child(parent, "guards", "", 1);
   YAMLnode *levels = add_child(guards, "rebuild_on_new_level", "", 2);
   add_child(levels, "-", "0", 3);
   add_child(levels, "-", "2", 3);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_NOT_NULL(args.guards.rebuild_on_new_level);
   ASSERT_EQ_SIZE(args.guards.rebuild_on_new_level->size, 2);
   ASSERT_EQ(args.guards.rebuild_on_new_level->data[0], 0);
   ASSERT_EQ(args.guards.rebuild_on_new_level->data[1], 2);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_linear_solver_ids_alias(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "enabled", "yes", 1);
   add_child(parent, "linear_solver_ids", "[0, 2]", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_NOT_NULL(args.linear_system_ids);
   ASSERT_EQ_SIZE(args.linear_system_ids->size, 2);
   ASSERT_EQ(args.linear_system_ids->data[0], 0);
   ASSERT_EQ(args.linear_system_ids->data[1], 2);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_adaptive_rebuild_on_new_level_rejects_out_of_range(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "enabled", "yes", 1);
   add_child(parent, "type", "adaptive", 1);

   YAMLnode *guards = add_child(parent, "guards", "", 1);
   add_child(guards, "rebuild_on_new_level", "[99]", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_NE(hypredrv_ErrorCodeGet(), ERROR_NONE);
   ASSERT_NULL(args.guards.rebuild_on_new_level);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_ErrorCodeResetAll();
}

static void
test_PreconReuseSetArgsFromYAML_adaptive_type_without_components_uses_defaults(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "type", "adaptive", 1);

   YAMLnode *adaptive = add_child(parent, "adaptive", "", 1);
   add_child(adaptive, "rebuild_threshold", "2.5", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_EQ(args.guards.min_history_points, 3);
   ASSERT_EQ(args.guards.bad_decisions_to_rebuild, 2);
   ASSERT_EQ_DOUBLE(args.guards.max_iteration_ratio, 3.0, 1.0e-12);
   ASSERT_EQ_DOUBLE(args.adaptive.rebuild_threshold, 2.5, 1.0e-12);
   ASSERT_EQ_SIZE(args.adaptive.num_components, 2);
   ASSERT_STREQ(args.adaptive.components[0].name, "efficiency");
   ASSERT_STREQ(args.adaptive.components[1].name, "stability");

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_adaptive_scalar_and_explicit_type_share_defaults(void)
{
   PreconReuse_args scalar_args, explicit_args;
   hypredrv_PreconReuseSetDefaultArgs(&scalar_args);
   hypredrv_PreconReuseSetDefaultArgs(&explicit_args);

   YAMLnode *scalar_parent = hypredrv_YAMLnodeCreate("reuse", "adaptive", 0);

   YAMLnode *explicit_parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(explicit_parent, "enabled", "on", 1);
   add_child(explicit_parent, "type", "adaptive", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&scalar_args, scalar_parent);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&explicit_args, explicit_parent);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   ASSERT_EQ(scalar_args.enabled, explicit_args.enabled);
   ASSERT_EQ(scalar_args.policy, explicit_args.policy);
   ASSERT_EQ(scalar_args.guards.min_reuse_solves, explicit_args.guards.min_reuse_solves);
   ASSERT_EQ(scalar_args.guards.max_reuse_solves, explicit_args.guards.max_reuse_solves);
   ASSERT_EQ(scalar_args.guards.min_history_points,
             explicit_args.guards.min_history_points);
   ASSERT_EQ(scalar_args.guards.bad_decisions_to_rebuild,
             explicit_args.guards.bad_decisions_to_rebuild);
   ASSERT_EQ_DOUBLE(scalar_args.guards.max_iteration_ratio,
                    explicit_args.guards.max_iteration_ratio, 1.0e-12);
   ASSERT_EQ_DOUBLE(scalar_args.adaptive.rebuild_threshold,
                    explicit_args.adaptive.rebuild_threshold, 1.0e-12);
   ASSERT_EQ_DOUBLE(scalar_args.adaptive.positive_floor,
                    explicit_args.adaptive.positive_floor, 1.0e-12);
   ASSERT_EQ_SIZE(scalar_args.adaptive.num_components,
                  explicit_args.adaptive.num_components);

   for (size_t i = 0; i < scalar_args.adaptive.num_components; i++)
   {
      const PreconReuseScoreComponent_args *lhs = &scalar_args.adaptive.components[i];
      const PreconReuseScoreComponent_args *rhs = &explicit_args.adaptive.components[i];
      ASSERT_STREQ(lhs->name, rhs->name);
      ASSERT_EQ(lhs->enabled, rhs->enabled);
      ASSERT_EQ(lhs->metric, rhs->metric);
      ASSERT_EQ_DOUBLE(lhs->weight, rhs->weight, 1.0e-12);
      ASSERT_EQ(lhs->direction, rhs->direction);
      ASSERT_EQ_DOUBLE(lhs->target, rhs->target, 1.0e-12);
      ASSERT_EQ_DOUBLE(lhs->scale, rhs->scale, 1.0e-12);
      ASSERT_EQ(lhs->mean.kind, rhs->mean.kind);
      ASSERT_EQ_DOUBLE(lhs->mean.power, rhs->mean.power, 1.0e-12);
      ASSERT_EQ(lhs->transform.kind, rhs->transform.kind);
      ASSERT_EQ(lhs->transform.baseline, rhs->transform.baseline);
      ASSERT_EQ(lhs->transform.amortization_window, rhs->transform.amortization_window);
      ASSERT_EQ(lhs->history.source, rhs->history.source);
      ASSERT_EQ(lhs->history.level, rhs->history.level);
      ASSERT_EQ(lhs->history.max_points, rhs->history.max_points);
      ASSERT_EQ(lhs->history.reduction, rhs->history.reduction);
   }

   hypredrv_PreconReuseDestroyArgs(&scalar_args);
   hypredrv_PreconReuseDestroyArgs(&explicit_args);
   hypredrv_YAMLnodeDestroy(scalar_parent);
   hypredrv_YAMLnodeDestroy(explicit_parent);
}

static void
test_PreconReuseSetArgsFromYAML_adaptive_rejects_negative_component_weight(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "enabled", "yes", 1);
   add_child(parent, "type", "adaptive", 1);

   YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
   YAMLnode *components = add_child(adaptive, "components", "", 2);
   YAMLnode *item       = add_child(components, "-", "", 3);
   YAMLnode *weight     = add_child(item, "weight", "-1.0", 4);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_EQ(weight->valid, YAML_NODE_INVALID_VAL);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseShouldRebuild_adaptive_iterations_rms(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 2;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *component = &args.adaptive.components[0];
   snprintf(component->name, sizeof(component->name), "%s", "iters-rms");
   component->enabled                       = 1;
   component->metric                        = PRECON_REUSE_METRIC_ITERATIONS;
   component->weight                        = 1.0;
   component->direction                     = PRECON_REUSE_DIRECTION_ABOVE;
   component->target                        = 1.5;
   component->scale                         = 0.25;
   component->mean.kind                     = PRECON_REUSE_MEAN_RMS;
   component->transform.kind                = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   component->transform.baseline            = PRECON_REUSE_BASELINE_REBUILD;
   component->transform.amortization_window = 10;
   component->history.source                = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   component->history.level                 = -1;
   component->history.max_points            = 2;
   component->history.reduction             = PRECON_REUSE_REDUCTION_NONE;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   PreconReuseObservation obs = make_reuse_observation(3, 0, 25, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);
   obs.system_index = 4;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_TRUE(decision.score >= args.adaptive.rebuild_threshold);
   ASSERT_TRUE(strstr(decision.summary, "iters-rms") != NULL);
   ASSERT_TRUE(strstr(decision.summary, "status=rebuild") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_max_reuse_solves_guard(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.max_reuse_solves    = 4;
   args.adaptive.rebuild_threshold = 100.0; /* high threshold so only the guard fires */

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 5, 1.0, 1.0);

   PreconReuseObservation obs = make_reuse_observation(3, 0, 5, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_EQ(decision.age, 4);
   ASSERT_EQ(decision.should_rebuild, 1);
   ASSERT_TRUE(strstr(decision.summary, "max_reuse_solves") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_rebuild_on_new_level_guard(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;
   Stats              *stats = hypredrv_StatsCreate();

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.adaptive.rebuild_threshold = 100.0; /* high threshold so only the guard fires */

   const int level_list[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, level_list,
                          &args.guards.rebuild_on_new_level);
   ASSERT_NOT_NULL(args.guards.rebuild_on_new_level);

   /* level_current_id is 1-based; PreconReuseCurrentLevelID returns it minus 1 */
   stats->level_active |= (1 << 0);
   stats->level_current_id[0] = 4; /* capture the previous level at creation */

   state = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 5, 1.0, 1.0);
   stats->level_current_id[0] = 5; /* advancing the level requests a rebuild */

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 1, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_EQ(decision.should_rebuild, 1);
   ASSERT_TRUE(strstr(decision.summary, "guard=new_level") != NULL);

   hypredrv_StatsDestroy(&stats);
   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_active_level_scope(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;
   Stats              *stats = hypredrv_StatsCreate();

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 2;
   args.adaptive.rebuild_threshold = 1.0;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *component = &args.adaptive.components[0];
   snprintf(component->name, sizeof(component->name), "%s", "active-level");
   component->enabled            = 1;
   component->metric             = PRECON_REUSE_METRIC_ITERATIONS;
   component->weight             = 1.0;
   component->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   component->target             = 2.0;
   component->scale              = 1.0;
   component->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
   component->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   component->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   component->history.source     = PRECON_REUSE_HISTORY_ACTIVE_LEVEL;
   component->history.level      = 0;
   component->history.max_points = 2;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
   obs.level_ids[0]           = 1;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);
   obs.system_index = 4;
   obs.iters        = 40;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   stats->level_active |= (1 << 0);
   stats->level_current_id[0] = 2;

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
   ASSERT_TRUE(strstr(decision.summary, "active-level") != NULL);

   hypredrv_StatsDestroy(&stats);
   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_completed_level_scope(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;
   Stats              *stats = hypredrv_StatsCreate();

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 2;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *component = &args.adaptive.components[0];
   snprintf(component->name, sizeof(component->name), "%s", "completed-level");
   component->enabled            = 1;
   component->metric             = PRECON_REUSE_METRIC_SOLVE_TIME;
   component->weight             = 1.0;
   component->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   component->target             = 1.5;
   component->scale              = 0.5;
   component->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
   component->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   component->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   component->history.source     = PRECON_REUSE_HISTORY_COMPLETED_LEVEL;
   component->history.level      = 0;
   component->history.max_points = 2;
   component->history.reduction  = PRECON_REUSE_REDUCTION_MEAN;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   stats->counter             = 1;
   stats->ls_counter          = 2;
   stats->solve[0]            = 3.0;
   stats->solve[1]            = 4.0;
   stats->prec[0]             = 1.0;
   stats->prec[1]             = 1.0;
   stats->iters[0]            = 10;
   stats->iters[1]            = 12;
   stats->level_count[0]      = 2;
   stats->level_entries[0][0] = (LevelEntry){.id = 1, .solve_start = 0, .solve_end = 1};
   stats->level_entries[0][1] = (LevelEntry){.id = 2, .solve_start = 1, .solve_end = 2};

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
   ASSERT_TRUE(strstr(decision.summary, "completed-level") != NULL);

   hypredrv_StatsDestroy(&stats);
   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_completed_level_scope_excludes_pre_rebuild_history(
   void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;
   Stats              *stats = hypredrv_StatsCreate();

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 1;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *component = &args.adaptive.components[0];
   snprintf(component->name, sizeof(component->name), "%s", "completed-level-window");
   component->enabled            = 1;
   component->metric             = PRECON_REUSE_METRIC_SOLVE_TIME;
   component->weight             = 1.0;
   component->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   component->target             = 1.5;
   component->scale              = 0.5;
   component->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
   component->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   component->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   component->history.source     = PRECON_REUSE_HISTORY_COMPLETED_LEVEL;
   component->history.level      = 0;
   component->history.max_points = 2;
   component->history.reduction  = PRECON_REUSE_REDUCTION_MEAN;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
   ASSERT_NOT_NULL(state);
   for (int i = 0; i < 3; i++)
   {
      PreconReuseObservation obs = make_reuse_observation(2 + i, 0, 10, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
   }

   stats->counter             = 3;
   stats->ls_counter          = 4;
   stats->solve[0]            = 100.0;
   stats->solve[1]            = 100.0;
   stats->solve[2]            = 1.0;
   stats->solve[3]            = 1.0;
   stats->prec[0]             = 1.0;
   stats->prec[1]             = 1.0;
   stats->prec[2]             = 1.0;
   stats->prec[3]             = 1.0;
   stats->iters[0]            = 10;
   stats->iters[1]            = 10;
   stats->iters[2]            = 10;
   stats->iters[3]            = 10;
   stats->level_count[0]      = 2;
   stats->level_entries[0][0] = (LevelEntry){.id = 1, .solve_start = 0, .solve_end = 2};
   stats->level_entries[0][1] = (LevelEntry){.id = 2, .solve_start = 2, .solve_end = 4};

   ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_EQ(decision.should_rebuild, 0);
   ASSERT_TRUE(strstr(decision.summary, "completed-level-window") != NULL);

   hypredrv_StatsDestroy(&stats);
   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_completed_level_solve_overhead_honors_mean_reduction(
   void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;
   Stats              *stats = hypredrv_StatsCreate();

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 1;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *component = &args.adaptive.components[0];
   snprintf(component->name, sizeof(component->name), "%s", "completed-overhead-mean");
   component->enabled                       = 1;
   component->metric                        = PRECON_REUSE_METRIC_SOLVE_OVERHEAD_VS_SETUP;
   component->weight                        = 1.0;
   component->direction                     = PRECON_REUSE_DIRECTION_ABOVE;
   component->target                        = 1.0;
   component->scale                         = 0.25;
   component->mean.kind                     = PRECON_REUSE_MEAN_ARITHMETIC;
   component->transform.kind                = PRECON_REUSE_TRANSFORM_RAW;
   component->transform.baseline            = PRECON_REUSE_BASELINE_REBUILD;
   component->transform.amortization_window = 2;
   component->history.source                = PRECON_REUSE_HISTORY_COMPLETED_LEVEL;
   component->history.level                 = 0;
   component->history.max_points            = 1;
   component->history.reduction             = PRECON_REUSE_REDUCTION_MEAN;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 4.0, 1.0);

   stats->counter             = 3;
   stats->ls_counter          = 4;
   stats->solve[0]            = 2.0;
   stats->solve[1]            = 2.0;
   stats->solve[2]            = 2.0;
   stats->solve[3]            = 2.0;
   stats->prec[0]             = 0.0;
   stats->prec[1]             = 0.0;
   stats->prec[2]             = 0.0;
   stats->prec[3]             = 0.0;
   stats->iters[0]            = 10;
   stats->iters[1]            = 10;
   stats->iters[2]            = 10;
   stats->iters[3]            = 10;
   stats->level_count[0]      = 1;
   stats->level_entries[0][0] = (LevelEntry){.id = 1, .solve_start = 0, .solve_end = 4};

   ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_EQ(decision.should_rebuild, 0);
   ASSERT_TRUE(strstr(decision.summary, "completed-overhead-mean") != NULL);

   hypredrv_StatsDestroy(&stats);
   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_bootstrap_defers_scoring(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.adaptive.rebuild_threshold = 0.0;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   snprintf(args.adaptive.components[0].name, sizeof(args.adaptive.components[0].name),
            "%s", "bootstrap");
   args.adaptive.components[0].enabled        = 1;
   args.adaptive.components[0].metric         = PRECON_REUSE_METRIC_ITERATIONS;
   args.adaptive.components[0].weight         = 1.0;
   args.adaptive.components[0].direction      = PRECON_REUSE_DIRECTION_ABOVE;
   args.adaptive.components[0].target         = 1.5;
   args.adaptive.components[0].scale          = 0.25;
   args.adaptive.components[0].mean.kind      = PRECON_REUSE_MEAN_ARITHMETIC;
   args.adaptive.components[0].transform.kind = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   args.adaptive.components[0].transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   args.adaptive.components[0].history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   args.adaptive.components[0].history.max_points = 2;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);

   PreconReuseObservation obs = make_reuse_observation(0, 0, 10, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);
   obs.system_index = 1;
   obs.iters        = 50;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 2, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_EQ(decision.should_rebuild, 0);
   ASSERT_TRUE(strstr(decision.summary, "mode=bootstrap") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_bad_decision_streak(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                         = 1;
   args.policy                          = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points       = 1;
   args.guards.bad_decisions_to_rebuild = 2;
   args.adaptive.rebuild_threshold      = 0.5;
   args.adaptive.num_components         = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);

   PreconReuseScoreComponent_args *component = &args.adaptive.components[0];
   snprintf(component->name, sizeof(component->name), "%s", "iters-streak");
   component->enabled            = 1;
   component->metric             = PRECON_REUSE_METRIC_ITERATIONS;
   component->weight             = 1.0;
   component->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   component->target             = 1.5;
   component->scale              = 0.25;
   component->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
   component->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   component->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   component->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   component->history.max_points = 1;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));

   ASSERT_TRUE(strstr(decision.summary, "status=hold") != NULL);

   ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));

   obs.system_index = 4;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));

   ASSERT_TRUE(strstr(decision.summary, "status=rebuild") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_default_max_iteration_ratio_guard(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "adaptive", 0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ_DOUBLE(args.guards.max_iteration_ratio, 3.0, 1.0e-12);

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   PreconReuseObservation obs = make_reuse_observation(3, 0, 31, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
   ASSERT_TRUE(strstr(decision.summary, "max_iteration_ratio") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseShouldRebuild_adaptive_max_iteration_ratio_guard(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.max_iteration_ratio = 2.0;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   PreconReuseObservation obs = make_reuse_observation(3, 0, 25, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
   ASSERT_TRUE(strstr(decision.summary, "max_iteration_ratio") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_max_solve_time_ratio_guard(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                     = 1;
   args.policy                      = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.max_solve_time_ratio = 2.0;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   PreconReuseObservation obs = make_reuse_observation(3, 0, 10, 1.0, 2.5);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
   ASSERT_TRUE(strstr(decision.summary, "max_solve_time_ratio") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_rebuild_on_new_timestep_guard(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;
   IntArray           *timestep_starts = NULL;
   int                 starts[2]       = {0, 3};

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                        = 1;
   args.policy                         = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.rebuild_on_new_timestep = 1;

   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, starts, &timestep_starts);
   ASSERT_NOT_NULL(timestep_starts);

   state = hypredrv_PreconReuseStateCreate(&args, timestep_starts, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 3, &decision));
   ASSERT_TRUE(strstr(decision.summary, "new_timestep") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_IntArrayDestroy(&timestep_starts);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_solver_failure_guard(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                          = 1;
   args.policy                           = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.rebuild_on_solver_failure = 1;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   PreconReuseObservation obs = make_reuse_observation(3, 0, 0, 1.0, 1.0);
   obs.solve_succeeded        = 0;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
   ASSERT_TRUE(strstr(decision.summary, "solver_failure") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_setup_time_metric(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 1;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *comp = &args.adaptive.components[0];
   snprintf(comp->name, sizeof(comp->name), "%s", "setup-time");
   comp->enabled            = 1;
   comp->metric             = PRECON_REUSE_METRIC_SETUP_TIME;
   comp->weight             = 1.0;
   comp->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   comp->target             = 1.5;
   comp->scale              = 0.5;
   comp->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
   comp->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   comp->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   comp->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   comp->history.level      = -1;
   comp->history.max_points = 2;
   comp->history.reduction  = PRECON_REUSE_REDUCTION_NONE;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   /* setup_time=3.0 → ratio=3.0, arith mean=3.0, dist=(3-1.5)/0.5=3.0 > threshold=0.5 */
   PreconReuseObservation obs = make_reuse_observation(3, 0, 10, 3.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);
   obs.system_index = 4;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_TRUE(decision.score >= args.adaptive.rebuild_threshold);
   ASSERT_TRUE(strstr(decision.summary, "setup-time") != NULL);
   ASSERT_TRUE(strstr(decision.summary, "status=rebuild") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_geometric_mean(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 1;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *comp = &args.adaptive.components[0];
   snprintf(comp->name, sizeof(comp->name), "%s", "iters-geometric");
   comp->enabled            = 1;
   comp->metric             = PRECON_REUSE_METRIC_ITERATIONS;
   comp->weight             = 1.0;
   comp->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   comp->target             = 1.5;
   comp->scale              = 0.5;
   comp->mean.kind          = PRECON_REUSE_MEAN_GEOMETRIC;
   comp->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   comp->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   comp->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   comp->history.level      = -1;
   comp->history.max_points = 2;
   comp->history.reduction  = PRECON_REUSE_REDUCTION_NONE;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   /* iters=30 → ratio=3.0; geom_mean([3,3])=3.0, dist=(3-1.5)/0.5=3.0 > threshold=0.5 */
   PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);
   obs.system_index = 4;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_TRUE(decision.score >= args.adaptive.rebuild_threshold);
   ASSERT_TRUE(strstr(decision.summary, "iters-geometric") != NULL);
   ASSERT_TRUE(strstr(decision.summary, "status=rebuild") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_harmonic_mean(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 1;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *comp = &args.adaptive.components[0];
   snprintf(comp->name, sizeof(comp->name), "%s", "solve-time-harmonic");
   comp->enabled            = 1;
   comp->metric             = PRECON_REUSE_METRIC_SOLVE_TIME;
   comp->weight             = 1.0;
   comp->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   comp->target             = 1.5;
   comp->scale              = 0.5;
   comp->mean.kind          = PRECON_REUSE_MEAN_HARMONIC;
   comp->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   comp->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   comp->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   comp->history.level      = -1;
   comp->history.max_points = 2;
   comp->history.reduction  = PRECON_REUSE_REDUCTION_NONE;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   /* solve_time=4.0 → ratio=4.0; harm_mean([4,4])=4.0, dist=(4-1.5)/0.5=5.0 >
    * threshold=0.5 */
   PreconReuseObservation obs = make_reuse_observation(3, 0, 10, 1.0, 4.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);
   obs.system_index = 4;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_TRUE(decision.score >= args.adaptive.rebuild_threshold);
   ASSERT_TRUE(strstr(decision.summary, "solve-time-harmonic") != NULL);
   ASSERT_TRUE(strstr(decision.summary, "status=rebuild") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseStateCreate_requires_arguments(void)
{
   hypredrv_ErrorStateReset();
   PreconReuseState *state = hypredrv_PreconReuseStateCreate(NULL, NULL, NULL);
   ASSERT_NULL(state);
   ASSERT_EQ(hypredrv_ErrorCodeGet(), ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();

   PreconReuseDecision decision;
   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(NULL, 0, &decision));
   ASSERT_EQ(decision.should_rebuild, 1);
   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(NULL, 0, NULL));
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);
   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 0, NULL));
   hypredrv_PreconReuseStateDestroy(&state);
   ASSERT_NULL(state);
}

static void
test_PreconReuseShouldRebuild_adaptive_min_max_mean_iterations(void)
{
   /* MIN over per-solve iteration ratios (exercises min loop in
    * PreconReuseGeneralizedMean) */
   {
      PreconReuse_args    args;
      PreconReuseState   *state = NULL;
      PreconReuseDecision decision;

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points  = 1;
      args.adaptive.rebuild_threshold = 0.5;
      args.adaptive.num_components    = 1;
      args.adaptive.components        = (PreconReuseScoreComponent_args *)calloc(
         1, sizeof(PreconReuseScoreComponent_args));
      ASSERT_NOT_NULL(args.adaptive.components);
      PreconReuseScoreComponent_args *comp = &args.adaptive.components[0];
      snprintf(comp->name, sizeof(comp->name), "%s", "iters-min");
      comp->enabled            = 1;
      comp->metric             = PRECON_REUSE_METRIC_ITERATIONS;
      comp->weight             = 1.0;
      comp->direction          = PRECON_REUSE_DIRECTION_ABOVE;
      comp->target             = 1.0;
      comp->scale              = 0.5;
      comp->mean.kind          = PRECON_REUSE_MEAN_MIN;
      comp->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
      comp->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
      comp->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
      comp->history.level      = -1;
      comp->history.max_points = 2;
      comp->history.reduction  = PRECON_REUSE_REDUCTION_NONE;

      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);

      PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      obs.system_index = 4;
      obs.iters        = 15;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);

      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_EQ(decision.used_adaptive, 1);
      ASSERT_TRUE(strstr(decision.summary, "iters-min") != NULL);

      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   /* MAX over per-solve iteration ratios */
   {
      PreconReuse_args    args;
      PreconReuseState   *state = NULL;
      PreconReuseDecision decision;

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points  = 1;
      args.adaptive.rebuild_threshold = 0.5;
      args.adaptive.num_components    = 1;
      args.adaptive.components        = (PreconReuseScoreComponent_args *)calloc(
         1, sizeof(PreconReuseScoreComponent_args));
      ASSERT_NOT_NULL(args.adaptive.components);
      PreconReuseScoreComponent_args *comp = &args.adaptive.components[0];
      snprintf(comp->name, sizeof(comp->name), "%s", "iters-max");
      comp->enabled            = 1;
      comp->metric             = PRECON_REUSE_METRIC_ITERATIONS;
      comp->weight             = 1.0;
      comp->direction          = PRECON_REUSE_DIRECTION_ABOVE;
      comp->target             = 1.0;
      comp->scale              = 0.5;
      comp->mean.kind          = PRECON_REUSE_MEAN_MAX;
      comp->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
      comp->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
      comp->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
      comp->history.level      = -1;
      comp->history.max_points = 2;
      comp->history.reduction  = PRECON_REUSE_REDUCTION_NONE;

      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);

      PreconReuseObservation obs = make_reuse_observation(3, 0, 15, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      obs.system_index = 4;
      obs.iters        = 30;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);

      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_EQ(decision.used_adaptive, 1);
      ASSERT_TRUE(strstr(decision.summary, "iters-max") != NULL);

      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }
}

static void
test_PreconReuseShouldRebuild_adaptive_power_mean_near_zero(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 1;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *comp = &args.adaptive.components[0];
   snprintf(comp->name, sizeof(comp->name), "%s", "iters-power");
   comp->enabled            = 1;
   comp->metric             = PRECON_REUSE_METRIC_ITERATIONS;
   comp->weight             = 1.0;
   comp->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   comp->target             = 1.5;
   comp->scale              = 0.5;
   comp->mean.kind          = PRECON_REUSE_MEAN_POWER;
   comp->mean.power         = 0.0;
   comp->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   comp->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   comp->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   comp->history.level      = -1;
   comp->history.max_points = 2;
   comp->history.reduction  = PRECON_REUSE_REDUCTION_NONE;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);
   obs.system_index = 4;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_TRUE(strstr(decision.summary, "iters-power") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_delta_from_baseline_transform(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 1;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *comp = &args.adaptive.components[0];
   snprintf(comp->name, sizeof(comp->name), "%s", "iters-delta");
   comp->enabled            = 1;
   comp->metric             = PRECON_REUSE_METRIC_ITERATIONS;
   comp->weight             = 1.0;
   comp->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   comp->target             = 5.0;
   comp->scale              = 1.0;
   comp->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
   comp->transform.kind     = PRECON_REUSE_TRANSFORM_DELTA_FROM_BASELINE;
   comp->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   comp->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   comp->history.level      = -1;
   comp->history.max_points = 2;
   comp->history.reduction  = PRECON_REUSE_REDUCTION_NONE;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   /* iters=20 → delta=fmax(20-10,0)=10; arith_mean([10,10])=10, dist=(10-5)/1=5 >
    * threshold=0.5 */
   PreconReuseObservation obs = make_reuse_observation(3, 0, 20, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);
   obs.system_index = 4;
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
   ASSERT_EQ(decision.used_adaptive, 1);
   ASSERT_TRUE(decision.score >= args.adaptive.rebuild_threshold);
   ASSERT_TRUE(strstr(decision.summary, "iters-delta") != NULL);
   ASSERT_TRUE(strstr(decision.summary, "status=rebuild") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_min_reuse_solves_guard(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_reuse_solves    = 4;
   args.guards.min_history_points  = 1;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *comp = &args.adaptive.components[0];
   snprintf(comp->name, sizeof(comp->name), "%s", "iters-arith");
   comp->enabled            = 1;
   comp->metric             = PRECON_REUSE_METRIC_ITERATIONS;
   comp->weight             = 1.0;
   comp->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   comp->target             = 1.5;
   comp->scale              = 0.5;
   comp->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
   comp->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   comp->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   comp->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   comp->history.level      = -1;
   comp->history.max_points = 2;
   comp->history.reduction  = PRECON_REUSE_REDUCTION_NONE;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 3, &decision));
   ASSERT_EQ(decision.age, 3);
   ASSERT_EQ(decision.should_rebuild, 0);
   ASSERT_TRUE(strstr(decision.summary, "min_reuse_solves") != NULL);

   /* Each observation has iters=30 (ratio=3.0, score >> threshold) so the scoring
    * path would always fire once the age guard is satisfied. */
   PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);
   ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
   ASSERT_EQ(decision.age, 4);
   ASSERT_EQ(decision.should_rebuild, 1);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseSetArgsFromYAML_scalar_static_frequency_shorthand(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "2", 0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_STATIC);
   ASSERT_EQ(args.frequency, 2);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_scalar_always_shorthand(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "always", 0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_STATIC);
   ASSERT_EQ(args.frequency, 0);
   ASSERT_NOT_NULL(args.linear_system_ids);
   ASSERT_EQ_SIZE(args.linear_system_ids->size, 1);
   ASSERT_EQ(args.linear_system_ids->data[0], 0);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_type_always_alias(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "type", "always", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_STATIC);
   ASSERT_EQ(args.frequency, 0);
   ASSERT_NOT_NULL(args.linear_system_ids);
   ASSERT_EQ_SIZE(args.linear_system_ids->size, 1);
   ASSERT_EQ(args.linear_system_ids->data[0], 0);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_always_key_rejected(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent      = hypredrv_YAMLnodeCreate("reuse", "", 0);
   YAMLnode *always_node = add_child(parent, "always", "yes", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_KEY);
   ASSERT_EQ(always_node->valid, YAML_NODE_INVALID_KEY);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_ErrorCodeResetAll();
}

static void
test_PreconReuseSetArgsFromYAML_scalar_invalid_value(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "not-a-number-or-policy", 0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_EQ(parent->valid, YAML_NODE_INVALID_VAL);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_ErrorCodeResetAll();
}

static void
test_PreconReuseSetArgsFromYAML_enabled_off_clears_static_fields(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "enabled", "off", 1);
   add_child(parent, "frequency", "5", 1);
   add_child(parent, "per_timestep", "on", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_EQ(args.enabled, 0);
   ASSERT_EQ(args.frequency, 0);
   ASSERT_EQ(args.per_timestep, 0);
   ASSERT_NULL(args.linear_system_ids);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_static_conflict_requires_explicit_adaptive(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "enabled", "yes", 1);
   add_child(parent, "type", "static", 1);
   YAMLnode *adaptive = add_child(parent, "adaptive", "", 1);
   add_child(adaptive, "rebuild_threshold", "1.0", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_EQ(parent->valid, YAML_NODE_INVALID_VAL);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_ErrorCodeResetAll();
}

static void
test_PreconReuseSetArgsFromYAML_adaptive_conflict_with_frequency(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "enabled", "yes", 1);
   add_child(parent, "frequency", "2", 1);
   YAMLnode *adaptive = add_child(parent, "adaptive", "", 1);
   add_child(adaptive, "rebuild_threshold", "1.0", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_EQ(parent->valid, YAML_NODE_INVALID_VAL);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_ErrorCodeResetAll();
}

static void
test_PreconReuseSetArgsFromYAML_static_conflict_linear_system_ids_with_frequency(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   add_child(parent, "enabled", "yes", 1);
   add_child(parent, "type", "static", 1);
   add_child(parent, "linear_system_ids", "[0]", 1);
   add_child(parent, "frequency", "1", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_EQ(parent->valid, YAML_NODE_INVALID_VAL);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_ErrorCodeResetAll();
}

static void
test_PreconReuseSetArgsFromYAML_infer_adaptive_policy_from_adaptive_block(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent   = hypredrv_YAMLnodeCreate("reuse", "", 0);
   YAMLnode *adaptive = add_child(parent, "adaptive", "", 1);
   add_child(adaptive, "rebuild_threshold", "1.25", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(args.policy, PRECON_REUSE_POLICY_ADAPTIVE);
   ASSERT_EQ(args.enabled, 1);
   ASSERT_EQ_DOUBLE(args.adaptive.rebuild_threshold, 1.25, 1.0e-12);
   ASSERT_EQ_SIZE(args.adaptive.num_components, 2u);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconReuseSetArgsFromYAML_unknown_root_key(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
   YAMLnode *bad    = add_child(parent, "not_a_valid_reuse_key", "1", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconReuseSetArgsFromYAML(&args, parent);

   ASSERT_EQ(bad->valid, YAML_NODE_INVALID_KEY);

   hypredrv_PreconReuseDestroyArgs(&args);
   hypredrv_YAMLnodeDestroy(parent);
   hypredrv_ErrorCodeResetAll();
}

static void
test_PreconReuseSetArgsFromYAML_parse_mean_transform_history_errors(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      add_child(item, "mean", "not-a-mean-kind", 4);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      YAMLnode *mean       = add_child(item, "mean", "", 4);
      add_child(mean, "kind", "power", 5);
      add_child(mean, "power", "not-a-double", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      YAMLnode *mean       = add_child(item, "mean", "", 4);
      add_child(mean, "kind", "arithmetic", 5);
      add_child(mean, "bogus_child", "1", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_KEY);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      add_child(item, "transform", "not-a-transform", 4);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      YAMLnode *transform  = add_child(item, "transform", "", 4);
      add_child(transform, "kind", "raw", 5);
      add_child(transform, "baseline", "not-a-baseline", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      YAMLnode *transform  = add_child(item, "transform", "", 4);
      add_child(transform, "kind", "raw", 5);
      add_child(transform, "amortization_window", "0", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      YAMLnode *transform  = add_child(item, "transform", "", 4);
      add_child(transform, "kind", "raw", 5);
      add_child(transform, "extra_key", "1", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_KEY);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      YAMLnode *history    = add_child(item, "history", "", 4);
      add_child(history, "source", "not-a-source", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      YAMLnode *history    = add_child(item, "history", "", 4);
      add_child(history, "source", "active_level", 5);
      add_child(history, "level", "-2", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      YAMLnode *history    = add_child(item, "history", "", 4);
      add_child(history, "source", "linear_solves", 5);
      add_child(history, "max_points", "0", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      YAMLnode *history    = add_child(item, "history", "", 4);
      add_child(history, "source", "linear_solves", 5);
      add_child(history, "reduction", "not-a-reduction", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      YAMLnode *history    = add_child(item, "history", "", 4);
      add_child(history, "source", "linear_solves", 5);
      add_child(history, "typo_key", "1", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_KEY);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }
}

static void
test_PreconReuseSetArgsFromYAML_parse_component_guards_adaptive_errors(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      add_child(item, "metric", "not-a-metric", 4);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      add_child(item, "enabled", "maybe", 4);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      add_child(item, "scale", "0", 4);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      add_child(item, "metric", "solve_overhead_vs_setup", 4);
      YAMLnode *transform = add_child(item, "transform", "", 4);
      add_child(transform, "kind", "raw", 5);
      add_child(transform, "amortization_window", "0", 5);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);
      YAMLnode *item       = add_child(components, "-", "", 3);
      add_child(item, "not_a_component_key", "1", 4);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_KEY);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *guards = add_child(parent, "guards", "", 1);
      add_child(guards, "min_reuse_solves", "-1", 2);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *guards = add_child(parent, "guards", "", 1);
      add_child(guards, "bad_decisions_to_rebuild", "0", 2);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *guards = add_child(parent, "guards", "", 1);
      add_child(guards, "rebuild_on_new_timestep", "maybe", 2);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *guards = add_child(parent, "guards", "", 1);
      add_child(guards, "bogus_guard", "1", 2);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_KEY);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive   = add_child(parent, "adaptive", "", 1);
      YAMLnode *components = add_child(adaptive, "components", "", 2);

      (void)components;

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *adaptive = add_child(parent, "adaptive", "", 1);
      add_child(adaptive, "unknown_adaptive_key", "1", 2);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_KEY);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *guards = add_child(parent, "guards", "", 1);
      YAMLnode *levels = add_child(guards, "rebuild_on_new_level", "", 2);
      YAMLnode *item   = add_child(levels, "-", "", 3);
      add_child(item, "level", "not-int", 4);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
      hypredrv_ErrorCodeResetAll();
   }

   {
      YAMLnode *parent = hypredrv_YAMLnodeCreate("reuse", "", 0);
      add_child(parent, "enabled", "yes", 1);
      add_child(parent, "type", "adaptive", 1);
      YAMLnode *guards = add_child(parent, "guards", "", 1);
      add_child(guards, "rebuild_on_new_level", "[0, 1]", 2);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconReuseSetArgsFromYAML(&args, parent);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(args.guards.rebuild_on_new_level);
      ASSERT_EQ_SIZE(args.guards.rebuild_on_new_level->size, 2u);

      hypredrv_PreconReuseDestroyArgs(&args);
      hypredrv_YAMLnodeDestroy(parent);
   }
}

static void
test_PreconReuseShouldRebuild_static_frequency_and_linear_system_ids(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled   = 1;
   args.policy    = PRECON_REUSE_POLICY_STATIC;
   args.frequency = 2;
   state          = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);

   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 5, &decision), 0);
   ASSERT_EQ(decision.should_rebuild, 0);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 6, &decision), 1);
   ASSERT_EQ(decision.should_rebuild, 1);

   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, (int[]){1, 3}, &args.linear_system_ids);
   ASSERT_NOT_NULL(args.linear_system_ids);

   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 2, &decision), 0);
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 1, &decision), 1);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_static_per_timestep_with_starts(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;
   IntArray           *starts  = NULL;
   int                 data[2] = {0, 10};

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled      = 1;
   args.policy       = PRECON_REUSE_POLICY_STATIC;
   args.per_timestep = 1;
   args.frequency    = 2;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, data, &starts);
   ASSERT_NOT_NULL(starts);

   state = hypredrv_PreconReuseStateCreate(&args, starts, NULL);
   ASSERT_NOT_NULL(state);

   /* Timestep index 1 with period 2 -> no rebuild on first solve of that timestep. */
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 10, &decision), 0);
   /* Timestep index 0 matches (0 % 2) == 0. */
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 0, &decision), 1);

   hypredrv_IntArrayDestroy(&starts);
   hypredrv_PreconReuseStateDestroy(&state);
}

static void
test_PreconReuseShouldRebuild_static_per_timestep_missing_context_returns_hold(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled      = 1;
   args.policy       = PRECON_REUSE_POLICY_STATIC;
   args.per_timestep = 1;
   args.frequency    = 1;
   state             = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);

   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 5, &decision), 0);
   ASSERT_EQ(decision.should_rebuild, 0);

   hypredrv_PreconReuseStateDestroy(&state);
}

static void
test_PreconReuseShouldRebuild_static_disabled_always_rebuilds(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled   = 0;
   args.policy    = PRECON_REUSE_POLICY_STATIC;
   args.frequency = 5;
   state          = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);

   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 7, &decision), 1);
   ASSERT_EQ(decision.should_rebuild, 1);

   hypredrv_PreconReuseStateDestroy(&state);
}

static void
test_PreconReuseShouldRebuild_adaptive_null_state_requests_rebuild(void)
{
   PreconReuse_args    args;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled = 1;
   args.policy  = PRECON_REUSE_POLICY_ADAPTIVE;

   /* An absent runtime reports that an initial build is required. */
   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(NULL, 1, &decision), 1);

   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_initial_build_next_ls_id_nonpositive(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled = 1;
   args.policy  = PRECON_REUSE_POLICY_ADAPTIVE;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);

   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 0, &decision), 1);
   ASSERT_TRUE(strstr(decision.summary, "initial build") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
}

static void
test_PreconReuseShouldRebuild_adaptive_status_good_and_insufficient_history(void)
{
   {
      PreconReuse_args    args;
      PreconReuseState   *state = NULL;
      PreconReuseDecision decision;

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points  = 1;
      args.adaptive.rebuild_threshold = 1.0e9;
      args.adaptive.num_components    = 1;
      args.adaptive.components        = (PreconReuseScoreComponent_args *)calloc(
         1, sizeof(PreconReuseScoreComponent_args));
      ASSERT_NOT_NULL(args.adaptive.components);
      PreconReuseScoreComponent_args *c = &args.adaptive.components[0];
      snprintf(c->name, sizeof(c->name), "%s", "low-score");
      c->enabled            = 1;
      c->metric             = PRECON_REUSE_METRIC_ITERATIONS;
      c->weight             = 1.0;
      c->direction          = PRECON_REUSE_DIRECTION_ABOVE;
      c->target             = 1.0e9;
      c->scale              = 1.0;
      c->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
      c->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
      c->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
      c->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
      c->history.max_points = 2;

      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);

      PreconReuseObservation obs = make_reuse_observation(3, 0, 10, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      obs.system_index = 4;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);

      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_TRUE(strstr(decision.summary, "status=good") != NULL);

      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   {
      PreconReuse_args    args;
      PreconReuseState   *state = NULL;
      PreconReuseDecision decision;

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points  = 50;
      args.adaptive.rebuild_threshold = 0.0;
      args.adaptive.num_components    = 1;
      args.adaptive.components        = (PreconReuseScoreComponent_args *)calloc(
         1, sizeof(PreconReuseScoreComponent_args));
      ASSERT_NOT_NULL(args.adaptive.components);
      PreconReuseScoreComponent_args *c = &args.adaptive.components[0];
      snprintf(c->name, sizeof(c->name), "%s", "need-more-points");
      c->enabled            = 1;
      c->metric             = PRECON_REUSE_METRIC_ITERATIONS;
      c->weight             = 1.0;
      c->direction          = PRECON_REUSE_DIRECTION_ABOVE;
      c->target             = 0.0;
      c->scale              = 1.0;
      c->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
      c->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
      c->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
      c->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
      c->history.max_points = 2;

      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);

      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_TRUE(strstr(decision.summary, "history=insufficient") != NULL);

      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }
}

static void
test_PreconReuseShouldRebuild_adaptive_relative_increase_total_time_below_direction(void)
{
   {
      PreconReuse_args    args;
      PreconReuseState   *state = NULL;
      PreconReuseDecision decision;

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points  = 1;
      args.adaptive.rebuild_threshold = 0.5;
      args.adaptive.num_components    = 1;
      args.adaptive.components        = (PreconReuseScoreComponent_args *)calloc(
         1, sizeof(PreconReuseScoreComponent_args));
      ASSERT_NOT_NULL(args.adaptive.components);
      PreconReuseScoreComponent_args *c = &args.adaptive.components[0];
      snprintf(c->name, sizeof(c->name), "%s", "rel-inc");
      c->enabled            = 1;
      c->metric             = PRECON_REUSE_METRIC_ITERATIONS;
      c->weight             = 1.0;
      c->direction          = PRECON_REUSE_DIRECTION_ABOVE;
      c->target             = 1.0;
      c->scale              = 1.0;
      c->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
      c->transform.kind     = PRECON_REUSE_TRANSFORM_RELATIVE_INCREASE;
      c->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
      c->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
      c->history.max_points = 2;

      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);

      PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      obs.system_index = 4;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);

      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_TRUE(strstr(decision.summary, "rel-inc") != NULL);

      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   {
      PreconReuse_args    args;
      PreconReuseState   *state = NULL;
      PreconReuseDecision decision;

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points  = 1;
      args.adaptive.rebuild_threshold = 0.5;
      args.adaptive.num_components    = 1;
      args.adaptive.components        = (PreconReuseScoreComponent_args *)calloc(
         1, sizeof(PreconReuseScoreComponent_args));
      ASSERT_NOT_NULL(args.adaptive.components);
      PreconReuseScoreComponent_args *c = &args.adaptive.components[0];
      snprintf(c->name, sizeof(c->name), "%s", "total-time");
      c->enabled            = 1;
      c->metric             = PRECON_REUSE_METRIC_TOTAL_TIME;
      c->weight             = 1.0;
      c->direction          = PRECON_REUSE_DIRECTION_ABOVE;
      c->target             = 1.0;
      c->scale              = 1.0;
      c->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
      c->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
      c->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
      c->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
      c->history.max_points = 2;

      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);

      PreconReuseObservation obs = make_reuse_observation(3, 0, 10, 3.0, 4.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      obs.system_index = 4;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);

      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_TRUE(strstr(decision.summary, "total-time") != NULL);

      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   {
      PreconReuse_args    args;
      PreconReuseState   *state = NULL;
      PreconReuseDecision decision;

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points  = 1;
      args.adaptive.rebuild_threshold = 0.5;
      args.adaptive.num_components    = 1;
      args.adaptive.components        = (PreconReuseScoreComponent_args *)calloc(
         1, sizeof(PreconReuseScoreComponent_args));
      ASSERT_NOT_NULL(args.adaptive.components);
      PreconReuseScoreComponent_args *c = &args.adaptive.components[0];
      snprintf(c->name, sizeof(c->name), "%s", "below-dir");
      c->enabled   = 1;
      c->metric    = PRECON_REUSE_METRIC_ITERATIONS;
      c->weight    = 1.0;
      c->direction = PRECON_REUSE_DIRECTION_BELOW;
      /* Keep aggregate near baseline ratio 1.0 so (target-aggregate) <= 0 for
       * direction=below. */
      c->target             = 1.0;
      c->scale              = 1.0;
      c->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
      c->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
      c->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
      c->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
      c->history.max_points = 2;

      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);

      PreconReuseObservation obs = make_reuse_observation(3, 0, 10, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      obs.system_index = 4;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);

      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_TRUE(strstr(decision.summary, "below-dir") != NULL);

      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   {
      PreconReuse_args    args;
      PreconReuseState   *state = NULL;
      PreconReuseDecision decision;
      Stats              *stats = hypredrv_StatsCreate();

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points  = 1;
      args.adaptive.rebuild_threshold = 0.5;
      args.adaptive.num_components    = 1;
      args.adaptive.components        = (PreconReuseScoreComponent_args *)calloc(
         1, sizeof(PreconReuseScoreComponent_args));
      ASSERT_NOT_NULL(args.adaptive.components);
      PreconReuseScoreComponent_args *c = &args.adaptive.components[0];
      snprintf(c->name, sizeof(c->name), "%s", "active-miss");
      c->enabled            = 1;
      c->metric             = PRECON_REUSE_METRIC_ITERATIONS;
      c->weight             = 1.0;
      c->direction          = PRECON_REUSE_DIRECTION_ABOVE;
      c->target             = 0.0;
      c->scale              = 1.0;
      c->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
      c->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
      c->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
      c->history.source     = PRECON_REUSE_HISTORY_ACTIVE_LEVEL;
      c->history.level      = 0;
      c->history.max_points = 2;

      state = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);

      /* No active level in stats -> sample_count == 0 -> insufficient history. */
      ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_TRUE(strstr(decision.summary, "history=insufficient") != NULL);

      hypredrv_StatsDestroy(&stats);
      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }
}

static void
test_PreconReuseShouldRebuild_adaptive_power_mean_negative_p_and_summary_truncation(void)
{
   {
      PreconReuse_args    args;
      PreconReuseState   *state = NULL;
      PreconReuseDecision decision;

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                    = 1;
      args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points  = 1;
      args.adaptive.rebuild_threshold = 0.5;
      args.adaptive.num_components    = 1;
      args.adaptive.components        = (PreconReuseScoreComponent_args *)calloc(
         1, sizeof(PreconReuseScoreComponent_args));
      ASSERT_NOT_NULL(args.adaptive.components);
      PreconReuseScoreComponent_args *c = &args.adaptive.components[0];
      snprintf(c->name, sizeof(c->name), "%s", "power-neg");
      c->enabled            = 1;
      c->metric             = PRECON_REUSE_METRIC_ITERATIONS;
      c->weight             = 1.0;
      c->direction          = PRECON_REUSE_DIRECTION_ABOVE;
      c->target             = 1.0;
      c->scale              = 1.0;
      c->mean.kind          = PRECON_REUSE_MEAN_POWER;
      c->mean.power         = -1.0;
      c->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
      c->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
      c->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
      c->history.max_points = 2;

      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);

      PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
      obs.system_index = 4;
      hypredrv_PreconReuseStateRecordObservation(state, &obs);

      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 5, &decision));
      ASSERT_TRUE(strstr(decision.summary, "power-neg") != NULL);

      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }

   {
      PreconReuse_args    args;
      PreconReuseState   *state = NULL;
      PreconReuseDecision decision;

      hypredrv_PreconReuseSetDefaultArgs(&args);
      args.enabled                         = 1;
      args.policy                          = PRECON_REUSE_POLICY_ADAPTIVE;
      args.guards.min_history_points       = 1;
      args.guards.bad_decisions_to_rebuild = 1;
      args.adaptive.rebuild_threshold      = 0.1;
      args.adaptive.num_components         = 24;
      args.adaptive.components             = (PreconReuseScoreComponent_args *)calloc(
         args.adaptive.num_components, sizeof(PreconReuseScoreComponent_args));
      ASSERT_NOT_NULL(args.adaptive.components);

      for (size_t i = 0; i < args.adaptive.num_components; i++)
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

      state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
      ASSERT_NOT_NULL(state);
      seed_post_bootstrap_state(state, 10, 1.0, 1.0);

      PreconReuseObservation obs = make_reuse_observation(3, 0, 50, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);

      ASSERT_TRUE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));
      ASSERT_TRUE(strstr(decision.summary, "...") != NULL);

      hypredrv_PreconReuseStateDestroy(&state);
      hypredrv_PreconReuseDestroyArgs(&args);
   }
}

static void
test_PreconReuseStateRecordObservation_realloc_and_cap_drop_oldest(void)
{
   PreconReuse_args args;
   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.adaptive.rebuild_threshold = 100.0;
   args.adaptive.num_components    = 1;
   args.adaptive.components        = calloc(1, sizeof(*args.adaptive.components));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *component = args.adaptive.components;
   component->enabled                        = 1;
   component->weight                         = 1.0;
   component->scale                          = 1.0;
   component->metric                         = PRECON_REUSE_METRIC_ITERATIONS;
   component->mean.kind                      = PRECON_REUSE_MEAN_ARITHMETIC;
   component->transform.kind                 = PRECON_REUSE_TRANSFORM_RAW;
   component->history.source                 = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   component->history.max_points             = 256;
   PreconReuseState *state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);

   for (int i = 0; i < 256; i++)
   {
      PreconReuseObservation obs = make_reuse_observation(i, 0, i ? 1 : 1000, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &obs);
   }
   PreconReuseDecision decision;
   ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 256, &decision));
   ASSERT_EQ(decision.age, 256);
   ASSERT_EQ_DOUBLE(decision.score, 1255.0 / 256.0, 1e-12);

   PreconReuseObservation extra = make_reuse_observation(256, 0, 1, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &extra);
   ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 257, &decision));
   ASSERT_EQ(decision.age, 256);
   ASSERT_EQ_DOUBLE(decision.score, 1.0, 1e-12);

   hypredrv_PreconReuseStateDestroy(&state);
   ASSERT_NULL(state);
   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_adaptive_window_mean_baseline_warns_and_scores(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                    = 1;
   args.policy                     = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points  = 1;
   args.adaptive.rebuild_threshold = 0.5;
   args.adaptive.num_components    = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);
   PreconReuseScoreComponent_args *c = &args.adaptive.components[0];
   snprintf(c->name, sizeof(c->name), "%s", "window-mean");
   c->enabled            = 1;
   c->metric             = PRECON_REUSE_METRIC_ITERATIONS;
   c->weight             = 1.0;
   c->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   c->target             = 1.0;
   c->scale              = 10.0;
   c->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
   c->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   c->transform.baseline = PRECON_REUSE_BASELINE_WINDOW_MEAN;
   c->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   c->history.max_points = 200;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   /* Oldest window (first 128 samples for baseline) stays low; recent history is high so
    * ratio_to_baseline triggers a rebuild while exercising window_mean > 128. */
   for (int i = 0; i < 128; i++)
   {
      PreconReuseObservation o = make_reuse_observation(3 + i, 0, 10, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &o);
   }
   for (int i = 0; i < 23; i++)
   {
      PreconReuseObservation o = make_reuse_observation(200 + i, 0, 100, 1.0, 1.0);
      hypredrv_PreconReuseStateRecordObservation(state, &o);
   }

   PreconReuseObservation obs = make_reuse_observation(500, 0, 100, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   (void)hypredrv_PreconReuseShouldRebuild(state, 501, &decision);
   ASSERT_TRUE(strstr(decision.summary, "window-mean") != NULL);

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_duplicate_ls_id_skips_bad_streak_increment(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled                         = 1;
   args.policy                          = PRECON_REUSE_POLICY_ADAPTIVE;
   args.guards.min_history_points       = 1;
   args.guards.bad_decisions_to_rebuild = 2;
   args.adaptive.rebuild_threshold      = 0.5;
   args.adaptive.num_components         = 1;
   args.adaptive.components =
      (PreconReuseScoreComponent_args *)calloc(1, sizeof(PreconReuseScoreComponent_args));
   ASSERT_NOT_NULL(args.adaptive.components);

   PreconReuseScoreComponent_args *c = &args.adaptive.components[0];
   snprintf(c->name, sizeof(c->name), "%s", "streak-dup");
   c->enabled            = 1;
   c->metric             = PRECON_REUSE_METRIC_ITERATIONS;
   c->weight             = 1.0;
   c->direction          = PRECON_REUSE_DIRECTION_ABOVE;
   c->target             = 1.0;
   c->scale              = 0.25;
   c->mean.kind          = PRECON_REUSE_MEAN_ARITHMETIC;
   c->transform.kind     = PRECON_REUSE_TRANSFORM_RATIO_TO_BASELINE;
   c->transform.baseline = PRECON_REUSE_BASELINE_REBUILD;
   c->history.source     = PRECON_REUSE_HISTORY_LINEAR_SOLVES;
   c->history.max_points = 1;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, NULL);
   ASSERT_NOT_NULL(state);
   seed_post_bootstrap_state(state, 10, 1.0, 1.0);

   PreconReuseObservation obs = make_reuse_observation(3, 0, 30, 1.0, 1.0);
   hypredrv_PreconReuseStateRecordObservation(state, &obs);

   ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));

   ASSERT_FALSE(hypredrv_PreconReuseShouldRebuild(state, 4, &decision));

   hypredrv_PreconReuseStateDestroy(&state);
   hypredrv_PreconReuseDestroyArgs(&args);
}

static void
test_PreconReuseShouldRebuild_static_per_timestep_embedded_stats(void)
{
   PreconReuse_args    args;
   PreconReuseState   *state = NULL;
   PreconReuseDecision decision;
   Stats              *stats = hypredrv_StatsCreate();

   hypredrv_PreconReuseSetDefaultArgs(&args);
   args.enabled      = 1;
   args.policy       = PRECON_REUSE_POLICY_STATIC;
   args.per_timestep = 1;
   args.frequency    = 1;

   stats->level_active |= (1u << 0);
   stats->level_solve_start[0] = 5;
   stats->level_current_id[0]  = 2;

   state = hypredrv_PreconReuseStateCreate(&args, NULL, stats);
   ASSERT_NOT_NULL(state);

   ASSERT_EQ(hypredrv_PreconReuseShouldRebuild(state, 5, &decision), 1);

   hypredrv_StatsDestroy(&stats);
   hypredrv_PreconReuseStateDestroy(&state);
}

static void
test_PreconDestroy_null_precon(void)
{
   setenv("HYPREDRV_LOG_LEVEL", "3", 1);
   hypredrv_LogInitializeFromEnv();

   HYPRE_Precon precon = NULL;
   precon_args  args;
   hypredrv_PreconSetDefaultArgs(&args);

   /* hypredrv_PreconDestroy with NULL should not crash */
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   unsetenv("HYPREDRV_LOG_LEVEL");
   hypredrv_LogInitializeFromEnv();
}

/* Partial creation can leave markers and cached components without a parent.
 * Every owner must release both, and a repeated release must be harmless. */
static void
test_mgr_partial_runtime_release(void)
{
   TEST_HYPRE_INIT();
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
         hypredrv_PreconArgsDestroyRuntimeState(PRECON_MGR, &args);
      }
      ASSERT_NULL(args.mgr.point_marker_data);
      ASSERT_EQ_SIZE(args.mgr.point_marker_size, 0);
      ASSERT_NULL(args.mgr.csolver);
      hypredrv_MGRDestroy(&args.mgr, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
   }
   TEST_HYPRE_FINALIZE();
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
      HYPRE_Int    ncols = 1;
      HYPRE_BigInt row   = (HYPRE_BigInt)i;
      HYPRE_BigInt col   = (HYPRE_BigInt)i;
      double       value = diag;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(mat, 1, &ncols, &row, &col, &value), 0);
   }
   ASSERT_EQ(HYPRE_IJMatrixAssemble(mat), 0);
   return mat;
}

static void
test_AMGSetDofFunc_labels(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_AMGSetDefaultArgs(&args.amg);
   args.amg.coarsening.num_functions = 2;

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_BOOMERAMG, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat = precon_test_ij_matrix_diag(6, 2.0);

   /* Valid labels: contiguous dofmap [0 0 0 1 1 1] is installed as dof_func */
   IntArray *dofmap = NULL;
   hypredrv_IntArrayBuildPattern(MPI_COMM_SELF, 3, 2, false, &dofmap);
   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetDofFunc(&args.amg, dofmap, precon->main, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypre_ParAMGData *amg_data = (hypre_ParAMGData *)precon->main;
#if HYPRE_CHECK_MIN_VERSION(22300, 0)
   /* dof_func is a hypre_IntArray from hypre 2.23.0 onward */
   hypre_IntArray *dof_func = hypre_ParAMGDataDofFunc(amg_data);
   ASSERT_NOT_NULL(dof_func);
   HYPRE_Int *dof_func_data = hypre_IntArrayData(dof_func);
#else
   HYPRE_Int *dof_func_data = hypre_ParAMGDataDofFunc(amg_data);
#endif
   ASSERT_NOT_NULL(dof_func_data);
   ASSERT_EQ(dof_func_data[0], 0);
   ASSERT_EQ(dof_func_data[2], 0);
   ASSERT_EQ(dof_func_data[3], 1);
   ASSERT_EQ(dof_func_data[5], 1);
   hypredrv_IntArrayDestroy(&dofmap);

   /* Out-of-range labels (max label 2 >= num_functions 2): skipped without
      error, leaving no dof_func on a freshly created preconditioner */
   hypredrv_PreconDestroy(&precon, NULL, 0);
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_BOOMERAMG, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   int       bad_labels[6] = {0, 1, 2, 0, 1, 2};
   IntArray *bad           = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 6, bad_labels, &bad);
   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetDofFunc(&args.amg, bad, precon->main, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   amg_data = (hypre_ParAMGData *)precon->main;
   ASSERT_NULL(hypre_ParAMGDataDofFunc(amg_data));
   hypredrv_IntArrayDestroy(&bad);

   /* Size mismatch with the local number of rows is an error */
   IntArray *short_dofmap = NULL;
   hypredrv_IntArrayBuildPattern(MPI_COMM_SELF, 2, 2, false, &short_dofmap);
   hypredrv_ErrorCodeResetAll();
   hypredrv_AMGSetDofFunc(&args.amg, short_dofmap, precon->main, mat);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_IntArrayDestroy(&short_dofmap);
   hypredrv_ErrorCodeResetAll();

   hypredrv_PreconDestroy(&precon, NULL, 0);
   HYPRE_IJMatrixDestroy(mat);
   TEST_HYPRE_FINALIZE();
}

static void
test_AMGCreate_grid_relax_points_air(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_AMGSetDefaultArgs(&args.amg);
   args.amg.coarsening.nodal       = 4;
   args.amg.relaxation.points      = 1;
   args.amg.relaxation.down_sweeps = 1;
   args.amg.relaxation.up_sweeps   = 3;

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_BOOMERAMG, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypre_ParAMGData *amg_data = (hypre_ParAMGData *)precon->main;
   ASSERT_EQ(hypre_ParAMGInterpVecVariant(amg_data), 2);
   ASSERT_EQ(hypre_ParAMGInterpVecQMax(amg_data), 4);
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   ASSERT_EQ(hypre_ParAMGSmoothInterpVectors(amg_data), 1);
#endif
   HYPRE_Int **points = hypre_ParAMGDataGridRelaxPoints(amg_data);
   ASSERT_NOT_NULL(points);
   ASSERT_EQ(points[1][0], 0);  /* down cycle: all points */
   ASSERT_EQ(points[2][0], -1); /* up cycle: F, F, C */
   ASSERT_EQ(points[2][1], -1);
   ASSERT_EQ(points[2][2], 1);
   ASSERT_EQ(points[3][0], 0);  /* coarsest level: all points */

   hypredrv_PreconDestroy(&precon, NULL, 0);

   /* With up to two up sweeps, every up sweep stays on the F-points */
   args.amg.interp_vec_variant    = 1;
   args.amg.relaxation.up_sweeps = 2;
   HYPRE_Solver amg = NULL;
   hypredrv_AMGCreate(&args.amg, &amg);
   ASSERT_NOT_NULL(amg);

   amg_data = (hypre_ParAMGData *)amg;
   ASSERT_EQ(hypre_ParAMGInterpVecVariant(amg_data), 1);
   ASSERT_EQ(hypre_ParAMGInterpVecQMax(amg_data), 0);
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   ASSERT_EQ(hypre_ParAMGSmoothInterpVectors(amg_data), 0);
#endif
   points   = hypre_ParAMGDataGridRelaxPoints(amg_data);
   ASSERT_NOT_NULL(points);
   ASSERT_EQ(points[2][0], -1);
   ASSERT_EQ(points[2][1], -1);

   HYPRE_BoomerAMGDestroy(amg);
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconApply_precon_none(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_NONE, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat   = create_test_ijmatrix_1x1(1.0);
   HYPRE_IJVector vec_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector vec_x = create_test_ijvector_1x1(0.0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconApply(precon, mat, vec_b, vec_x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJVectorDestroy(vec_x);
   HYPRE_IJVectorDestroy(vec_b);
   HYPRE_IJMatrixDestroy(mat);
   TEST_HYPRE_FINALIZE();
}

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
static void
test_PreconApply_mgr_minimal(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);
   args.mgr.num_levels = 1;

   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);
   HYPRE_IJMatrix mat   = create_test_ijmatrix_1x1(1.0);
   HYPRE_IJVector vec_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector vec_x = create_test_ijvector_1x1(0.0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconApply(precon, mat, vec_b, vec_x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJVectorDestroy(vec_x);
   HYPRE_IJVectorDestroy(vec_b);
   HYPRE_IJMatrixDestroy(mat);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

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

static void
test_MGR_scaled_frelax_factory_admission(void)
{
   TEST_HYPRE_INIT();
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
   TEST_HYPRE_FINALIZE();
}

static void
test_MGR_scaled_frelax_owns_failed_setup_inputs(void)
{
   TEST_HYPRE_INIT();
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
      void *native_A = NULL, *native_next_A = NULL, *native_b = NULL, *native_x = NULL;
      ASSERT_EQ(HYPRE_IJMatrixGetObject(A, &native_A), 0);
      ASSERT_EQ(HYPRE_IJMatrixGetObject(next_A, &native_next_A), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(b, &native_b), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(x, &native_x), 0);
      ASSERT_EQ(hypre_SolverSetup(base)(wrapper, (HYPRE_Matrix)native_A, NULL, NULL), 0);
      hypre_ParCSRMatrix *first = hypre_ParAMGDataAArray((hypre_ParAMGData *)inner)[0];
      equil_setup_failure_mode  = failure;
      ASSERT_NE(hypre_SolverSetup(base)(wrapper, (HYPRE_Matrix)native_next_A, NULL, NULL),
                0);
      hypre_ParCSRMatrix *retained = hypre_ParAMGDataAArray((hypre_ParAMGData *)inner)[0];
      if (failure == 1) ASSERT_PTR_EQ(retained, first);
      else ASSERT_TRUE(retained != first);
      ASSERT_EQ_DOUBLE(hypre_CSRMatrixData(hypre_ParCSRMatrixDiag(retained))[0], 1.0,
                       1e-12);
      HYPRE_ClearAllErrors();
      ASSERT_NE(hypre_SolverSolve(base)(wrapper, NULL, (HYPRE_Vector)native_b,
                                        (HYPRE_Vector)native_x),
                0);
      HYPRE_ClearAllErrors();
      if (failure == 1)
      {
         equil_setup_failure_mode = 0;
         ASSERT_EQ(
            hypre_SolverSetup(base)(wrapper, (HYPRE_Matrix)native_next_A, NULL, NULL), 0);
      }
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(next_A), 0);
      if (failure == 1)
      {
         ASSERT_EQ(hypre_SolverSolve(base)(wrapper, NULL, (HYPRE_Vector)native_b,
                                           (HYPRE_Vector)native_x),
                   0);
         HYPRE_BigInt  row   = 0;
         HYPRE_Complex value = 0.0;
         ASSERT_EQ(HYPRE_IJVectorGetValues(x, 1, &row, &value), 0);
         ASSERT_EQ_DOUBLE(value, 2.0 / 9.0, 1e-12);
      }
      ASSERT_EQ(hypredrv_MGRFRelaxEquilWrapperDestroy(wrapper), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
   }
   TEST_HYPRE_FINALIZE();
}
#endif

#if HYPRE_CHECK_MIN_VERSION(30100, 5)
static void
test_PreconSetup_mgr_scaled_frelax_repeated(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);
   args.mgr.num_levels = 2;
   args.mgr.level[0].f_dofs.size = 1;
   args.mgr.level[0].f_dofs.data[0] = 0;
   args.mgr.level[0].f_relaxation.type = 2;
   args.mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 1;
   args.mgr.level[0].f_relaxation.amg.max_iter = 1;
   args.mgr.level[0].g_relaxation.type = -1;
   args.mgr.coarsest_level.type = 0;
   args.mgr.coarsest_level.amg.max_iter = 1;
   precon_test_set_static_mgr_component_reuse(&args.mgr.coarsest_level.reuse, 1);

   IntArray *dofmap = NULL;
   const int map[4] = {0, 1, 0, 1};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 4, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat = precon_test_ij_matrix_4x4();
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);
   HYPRE_IJMatrixDestroy(mat);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

#if HYPRE_CHECK_MIN_VERSION(30100, 5)
/* Applies MGR with one managed AMG F sweep, with or without symmetric diagonal
 * scaling, to a 4x4 SPD system with a non-uniform diagonal; x gets the result. */
static void
precon_test_apply_scaled_frelax(int scaled, double x[4])
{
   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);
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
   const int map[4] = {0, 1, 0, 1};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 4, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_IJMatrix mat = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 3, 0, 3, &mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(mat), 0);
   HYPRE_Int    ncols[4]   = {4, 4, 4, 4};
   HYPRE_BigInt rows[4]    = {0, 1, 2, 3};
   HYPRE_BigInt cols[16]   = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
   double       values[16] = {4.0, 1.0, 1.0, 1.0, 1.0, 9.0, 1.0, 1.0,
                              1.0, 1.0, 16.0, 1.0, 1.0, 1.0, 1.0, 25.0};
   ASSERT_EQ(HYPRE_IJMatrixSetValues(mat, 4, ncols, rows, cols, values), 0);
   ASSERT_EQ(HYPRE_IJMatrixAssemble(mat), 0);

   HYPRE_IJVector vec[2] = {NULL, NULL};
   const double   init[2][4] = {{1.0, 2.0, 3.0, 4.0}, {0.0, 0.0, 0.0, 0.0}};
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
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_PreconApply(precon, mat, vec[0], vec[1]);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(HYPRE_IJVectorGetValues(vec[1], 4, rows, x), 0);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   for (int v = 0; v < 2; v++)
   {
      HYPRE_IJVectorDestroy(vec[v]);
   }
   HYPRE_IJMatrixDestroy(mat);
   hypredrv_IntArrayDestroy(&dofmap);
}

/* Here AMG solves the 2x2 F block exactly, so the symmetric diagonal scaling
 * must map the right-hand side and correction back to the unscaled result. */
static void
test_PreconApply_mgr_scaled_frelax_matches_unscaled(void)
{
   TEST_HYPRE_INIT();

   double x_plain[4]  = {0.0, 0.0, 0.0, 0.0};
   double x_scaled[4] = {0.0, 0.0, 0.0, 0.0};
   precon_test_apply_scaled_frelax(0, x_plain);
   precon_test_apply_scaled_frelax(1, x_scaled);
   for (int i = 0; i < 4; i++)
   {
      ASSERT_TRUE(x_plain[i] != 0.0);
      ASSERT_EQ_DOUBLE(x_scaled[i], x_plain[i], 1.0e-12 * fabs(x_plain[i]));
   }

   TEST_HYPRE_FINALIZE();
}
#endif

static void
test_MGRMatchedSchur_depth_cap(void)
{
   MGR_args *chain = calloc(MAX_MGR_LEVELS + 1, sizeof(*chain));
   ASSERT_NOT_NULL(chain);
   for (int i = 0; i <= MAX_MGR_LEVELS; i++)
   {
      hypredrv_MGRSetDefaultArgs(&chain[i]);
      chain[i].num_levels = 2;
      if (i < MAX_MGR_LEVELS)
      {
         chain[i].level[0].f_relaxation.mgr = &chain[i + 1];
      }
   }

   ASSERT_FALSE(hypredrv_MGRHasMatchedSchurGMRES1(&chain[0]));
   chain[MAX_MGR_LEVELS - 1].level[0].matched_f_backsolve = 2;
   ASSERT_TRUE(hypredrv_MGRHasMatchedSchurGMRES1(&chain[0]));
   free(chain);
}

static void
test_MGRCreate_interp_weight_and_block_interp_validation(void)
{
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = 2;
   mgr.level[0].f_dofs.size = 1;
   mgr.level[0].f_dofs.data[0] = 0;
   mgr.level[0].f_relaxation.type = 7;
   mgr.level[0].g_relaxation.type = -1;

   const int map[2] = {0, 1};
   IntArray *dofmap = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   /* interp_weight is ignored while refinement is disabled. */
   mgr.interp_sweeps = 0;
   mgr.interp_weight = 0.0;
   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   hypredrv_MGRDestroyCachedSolvers(&mgr, 1);
   free(mgr.point_marker_data);
   mgr.point_marker_data = NULL;

   /* Validate configured levels that collapse out of the active hierarchy too. */
   mgr.num_levels               = 3;
   mgr.level[1].matched_q       = 3;
   precon                      = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);
   free(mgr.point_marker_data);
   mgr.point_marker_data = NULL;

#if HYPREDRV_HAS_MGR_DEV_FEATURES
   for (int type = 12; type <= 14; type++)
   {
      mgr.interp_sweeps = 1;
      mgr.interp_weight = 1.0;
      mgr.pmax = 1;
      mgr.level[0].prolongation_type = type;
      precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(precon);
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }
#endif

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconDestroy_amg_log_dispatch_no_rbms(void)
{
   TEST_HYPRE_INIT();

   setenv("HYPREDRV_LOG_LEVEL", "3", 1);
   hypredrv_LogInitializeFromEnv();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_AMGSetDefaultArgs(&args.amg);
   args.amg.max_iter = 1;
   args.amg.num_rbms = 0;

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_BOOMERAMG, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   unsetenv("HYPREDRV_LOG_LEVEL");
   hypredrv_LogInitializeFromEnv();
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconCreate_invalid_method(void)
{
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   const precon_t invalid[] = {PRECON_INVALID, (precon_t)-1};
   for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++)
   {
      HYPRE_Precon precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconCreate(MPI_COMM_WORLD, invalid[i], &args, NULL, NULL, &precon, NULL,
                            0, NULL);
      ASSERT_NULL(precon);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
   }
}

static void
test_PreconCreate_missing_arguments(void)
{
   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_SELF, PRECON_BOOMERAMG, NULL, NULL, NULL, &precon, NULL,
                         0, NULL);
   ASSERT_NULL(precon);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_SELF, PRECON_NONE, NULL, NULL, NULL, NULL, NULL, 0,
                         NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
}

#if !HYPRE_CHECK_MIN_VERSION(22500, 0)
static void
test_PreconCreate_unavailable_method(void)
{
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_FSAI, &args);
   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_SELF, PRECON_FSAI, &args, NULL, NULL, &precon, NULL, 0,
                         NULL);
   ASSERT_NULL(precon);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
}
#endif

static void
test_PreconCreate_precon_none(void)
{
   TEST_HYPRE_INIT();

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_NONE, NULL, NULL, NULL, &precon, NULL, 0,
                         NULL);
   ASSERT_NOT_NULL(precon);
   ASSERT_NULL(precon->main);
   hypredrv_PreconSetup(precon, NULL);
   hypredrv_PreconApply(precon, NULL, NULL, NULL);
   ASSERT_EQ(hypredrv_PreconKrylovSetup((HYPRE_Solver)precon, NULL, NULL, NULL), 0);
   ASSERT_EQ(hypredrv_PreconKrylovSolve((HYPRE_Solver)precon, NULL, NULL, NULL), 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   TEST_HYPRE_FINALIZE();
}

static void
test_PreconSetup_null_precon(void)
{
   TEST_HYPRE_INIT();

   HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(1.0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(NULL, mat);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);

   HYPRE_IJMatrixDestroy(mat);
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconSetup_null_A(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_AMGSetDefaultArgs(&args.amg);

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_BOOMERAMG, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconDestroy_amg_smoother_without_setup(void)
{
   TEST_HYPRE_INIT();
   const int smoother_types[] = {4, 5};
   for (size_t i = 0; i < sizeof(smoother_types) / sizeof(smoother_types[0]); i++)
   {
      precon_args args;
      hypredrv_PreconSetDefaultArgs(&args);
      hypredrv_AMGSetDefaultArgs(&args.amg);
      args.amg.smoother.type       = smoother_types[i];
      args.amg.smoother.num_levels = 1;
      HYPRE_Precon precon          = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_BOOMERAMG, &args, NULL, NULL, &precon,
                            NULL, 0, NULL);
      ASSERT_NOT_NULL(precon);
      hypredrv_PreconDestroy(&precon, NULL, 0);
      ASSERT_NULL(precon);
   }
   TEST_HYPRE_FINALIZE();
}

static void
test_Precon_lifecycle_boomeramg_1x1(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_AMGSetDefaultArgs(&args.amg);
   args.amg.max_iter = 1;

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_BOOMERAMG, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat   = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector vec_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector vec_x = create_test_ijvector_1x1(0.0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconApply(precon, mat, vec_b, vec_x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJVectorDestroy(vec_x);
   HYPRE_IJVectorDestroy(vec_b);
   HYPRE_IJMatrixDestroy(mat);
   TEST_HYPRE_FINALIZE();
}

static HYPRE_IJMatrix
precon_test_ij_matrix_2x2(void)
{
   HYPRE_IJMatrix mat = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 1, 0, 1, &mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(mat), 0);
   HYPRE_Int    ncols[2]  = {2, 2};
   HYPRE_BigInt rows[2]   = {0, 1};
   HYPRE_BigInt cols[4]   = {0, 1, 0, 1};
   double       values[4] = {4.0, 1.0, 1.0, 3.0};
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

   HYPRE_Int    ncols[4]  = {4, 4, 4, 4};
   HYPRE_BigInt rows[4]   = {0, 1, 2, 3};
   HYPRE_BigInt cols[16]  = {0, 1, 2, 3, 0, 1, 2, 3,
                             0, 1, 2, 3, 0, 1, 2, 3};
   double       values[16] = {4.0, 1.0, 1.0, 1.0,
                              1.0, 4.0, 1.0, 1.0,
                              1.0, 1.0, 4.0, 1.0,
                              1.0, 1.0, 1.0, 4.0};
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
   HYPRE_BigInt indices[2] = {0, 1};
   double       values[2]  = {value0, value1};
   ASSERT_EQ(HYPRE_IJVectorSetValues(vec, 2, indices, values), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(vec), 0);
   return vec;
}

static void
test_Precon_lifecycle_stationary_2x2(void)
{
   struct
   {
      const char *name;
      double      expected0;
      double      expected1;
   } cases[] = {{"jacobi", 0.25, 2.0 / 3.0}, {"gauss-seidel", 0.25, 7.0 / 12.0}};

   TEST_HYPRE_INIT();

   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      precon_args args;
      hypredrv_PreconArgsSetDefaultsForName(PRECON_BOOMERAMG, cases[i].name, &args);

      HYPRE_Precon precon = NULL;
      hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_BOOMERAMG, &args, NULL, NULL, &precon, NULL, 0, NULL);
      ASSERT_NOT_NULL(precon);

      HYPRE_Int max_levels  = 0;
      HYPRE_Int down_sweeps = -1;
      HYPRE_Int up_sweeps   = -1;
      ASSERT_EQ(HYPRE_BoomerAMGGetMaxLevels(precon->main, &max_levels), 0);
      ASSERT_EQ(HYPRE_BoomerAMGGetCycleNumSweeps(precon->main, &down_sweeps, 1), 0);
      ASSERT_EQ(HYPRE_BoomerAMGGetCycleNumSweeps(precon->main, &up_sweeps, 2), 0);
      ASSERT_EQ(max_levels, 1);
      ASSERT_EQ(down_sweeps, 1);
      ASSERT_EQ(up_sweeps, 0);

      HYPRE_IJMatrix mat   = precon_test_ij_matrix_2x2();
      HYPRE_IJVector vec_b = precon_test_ij_vector_2(1.0, 2.0);
      HYPRE_IJVector vec_x = precon_test_ij_vector_2(0.0, 0.0);

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconSetup(precon, mat);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());

      hypredrv_ErrorCodeResetAll();
      hypredrv_PreconApply(precon, mat, vec_b, vec_x);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());

      HYPRE_BigInt indices[2] = {0, 1};
      double       values[2]  = {0.0, 0.0};
      ASSERT_EQ(HYPRE_IJVectorGetValues(vec_x, 2, indices, values), 0);
      ASSERT_EQ_DOUBLE(values[0], cases[i].expected0, 1.0e-12);
      ASSERT_EQ_DOUBLE(values[1], cases[i].expected1, 1.0e-12);

      hypredrv_PreconDestroy(&precon, NULL, 0);
      ASSERT_NULL(precon);
      HYPRE_IJVectorDestroy(vec_x);
      HYPRE_IJVectorDestroy(vec_b);
      HYPRE_IJMatrixDestroy(mat);
   }

   TEST_HYPRE_FINALIZE();
}

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
static void
test_Precon_lifecycle_ilu_1x1(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_ILUSetDefaultArgs(&args.ilu);
   args.ilu.max_iter = 1;

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_ILU, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat   = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector vec_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector vec_x = create_test_ijvector_1x1(0.0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconApply(precon, mat, vec_b, vec_x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJVectorDestroy(vec_x);
   HYPRE_IJVectorDestroy(vec_b);
   HYPRE_IJMatrixDestroy(mat);
   TEST_HYPRE_FINALIZE();
}
#endif

#if HYPRE_CHECK_MIN_VERSION(22500, 0)
static void
test_Precon_lifecycle_fsai_1x1(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_FSAISetDefaultArgs(&args.fsai);

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_FSAI, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat   = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector vec_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector vec_x = create_test_ijvector_1x1(0.0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconApply(precon, mat, vec_b, vec_x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJVectorDestroy(vec_x);
   HYPRE_IJVectorDestroy(vec_b);
   HYPRE_IJMatrixDestroy(mat);
   TEST_HYPRE_FINALIZE();
}
#endif

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
static void
test_Precon_lifecycle_schwarz_1x1(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_SchwarzSetDefaultArgs(&args.schwarz);

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_SCHWARZ, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat   = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector vec_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector vec_x = create_test_ijvector_1x1(0.0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconApply(precon, mat, vec_b, vec_x);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJVectorDestroy(vec_x);
   HYPRE_IJVectorDestroy(vec_b);
   HYPRE_IJMatrixDestroy(mat);
   TEST_HYPRE_FINALIZE();
}
#endif

static void
test_AMSSetArgs_defaults_and_yaml(void)
{
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_AMS, &args);

   /* Preconditioner-oriented defaults */
   ASSERT_EQ(args.ams.dimension, 3);
   ASSERT_EQ(args.ams.max_iter, 1);
   ASSERT_EQ(args.ams.print_level, 0);
   ASSERT_EQ(args.ams.cycle_type, 1);
   ASSERT_EQ_DOUBLE(args.ams.tolerance, 0.0, 1.0e-12);
#ifdef HYPRE_USING_GPU
   /* Match hypre's device AMS driver defaults. */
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
   /* Defaults mirror hypre's internal alpha/beta AMG defaults */
   ASSERT_EQ(args.ams.alpha_coarsen_type, 10);
   ASSERT_EQ(args.ams.alpha_relax_type, 3);
   ASSERT_EQ(args.ams.alpha_interp_type, 0);
   ASSERT_EQ(args.ams.alpha_coarse_relax_type, 8);
   ASSERT_EQ(args.ams.beta_relax_type, 3);
#endif
   ASSERT_EQ(args.ams.proj_freq, 5);
   ASSERT_EQ_DOUBLE(args.ams.beta_strength_threshold, 0.25, 1.0e-12);

   /* GetValidValues accepts raw hypre integers (void map) */
   StrIntMapArray vv = hypredrv_AMSGetValidValues("cycle_type");
   ASSERT_EQ(vv.size, 0);

   /* YAML overrides are applied */
   YAMLnode *node = hypredrv_YAMLnodeCreate("ams", "", 0);
   add_child(node, "cycle_type", "7", 1);
   add_child(node, "dimension", "2", 1);
   add_child(node, "relax_type", "16", 1);
   add_child(node, "alpha_coarsen_type", "8", 1);
   add_child(node, "beta_strength_threshold", "0.5", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_AMS, &args, node);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(node->valid, YAML_NODE_VALID);

   ASSERT_EQ(args.ams.cycle_type, 7);
   ASSERT_EQ(args.ams.dimension, 2);
   ASSERT_EQ(args.ams.relax_type, 16);
   ASSERT_EQ(args.ams.alpha_coarsen_type, 8);
   ASSERT_EQ_DOUBLE(args.ams.beta_strength_threshold, 0.5, 1.0e-12);

   hypredrv_YAMLnodeDestroy(node);
}

static void
test_ADSSetArgs_defaults_and_yaml(void)
{
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_ADS, &args);

   ASSERT_EQ(args.ads.max_iter, 1);
   ASSERT_EQ(args.ads.print_level, 0);
   ASSERT_EQ(args.ads.cycle_type, 1);
   ASSERT_EQ_DOUBLE(args.ads.tolerance, 0.0, 1.0e-12);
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
   /* AMS/AMG block defaults mirror hypre's internal ADS defaults */
   ASSERT_EQ(args.ads.ams_relax_type, 3);
   ASSERT_EQ(args.ads.amg_coarsen_type, 10);
   ASSERT_EQ(args.ads.amg_relax_type, 3);
   ASSERT_EQ(args.ads.amg_interp_type, 0);
#endif
   ASSERT_EQ(args.ads.cheby_order, 2);
   ASSERT_EQ_DOUBLE(args.ads.cheby_fraction, 0.3, 1.0e-12);
   ASSERT_EQ(args.ads.ams_cycle_type, 11);

   StrIntMapArray vv = hypredrv_ADSGetValidValues("cycle_type");
   ASSERT_EQ(vv.size, 0);

   YAMLnode *node = hypredrv_YAMLnodeCreate("ads", "", 0);
   add_child(node, "cycle_type", "14", 1);
   add_child(node, "ams_relax_type", "2", 1);
   add_child(node, "amg_coarsen_type", "8", 1);
   add_child(node, "cheby_order", "3", 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_ADS, &args, node);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(node->valid, YAML_NODE_VALID);

   ASSERT_EQ(args.ads.cycle_type, 14);
   ASSERT_EQ(args.ads.ams_relax_type, 2);
   ASSERT_EQ(args.ads.amg_coarsen_type, 8);
   ASSERT_EQ(args.ads.cheby_order, 3);

   hypredrv_YAMLnodeDestroy(node);
}

static void
test_PreconSetMethodArgs_ams_ads_dispatch(void)
{
   /* Method construction selects the corresponding args union member. */
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_AMS, &args);

   YAMLnode *parent   = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *ams_node = add_child(parent, "ams", "", 1);
   add_child(ams_node, "cycle_type", "5", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_AMS, &args, ams_node);
   ASSERT_EQ(ams_node->valid, YAML_NODE_VALID);
   ASSERT_EQ(args.ams.cycle_type, 5);
   hypredrv_YAMLnodeDestroy(parent);

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_ADS, &args);

   parent             = hypredrv_YAMLnodeCreate("preconditioner", "", 0);
   YAMLnode *ads_node = add_child(parent, "ads", "", 1);
   add_child(ads_node, "ams_cycle_type", "13", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetMethodArgs(PRECON_ADS, &args, ads_node);
   ASSERT_EQ(ads_node->valid, YAML_NODE_VALID);
   ASSERT_EQ(args.ads.ams_cycle_type, 13);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_PreconSupportsDevice(void)
{
   precon_args args;
   char        reason[160];

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   ASSERT_TRUE(
      hypredrv_PreconSupportsDevice(PRECON_BOOMERAMG, &args, reason, sizeof(reason)));

   args.amg.interpolation.prolongation_type = 8;
   ASSERT_FALSE(
      hypredrv_PreconSupportsDevice(PRECON_BOOMERAMG, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "interpolation type 8"));

   /* hypre runs the down, up and coarsest cycle types; the global type does not
    * mask a host-only one among them. */
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &args);
   args.amg.relaxation.type      = 7;
   args.amg.relaxation.down_type = 0;
   ASSERT_FALSE(
      hypredrv_PreconSupportsDevice(PRECON_BOOMERAMG, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "down-cycle relaxation type 0"));
   args.amg.relaxation.down_type = 18;
   args.amg.relaxation.up_type   = 10;
   ASSERT_FALSE(
      hypredrv_PreconSupportsDevice(PRECON_BOOMERAMG, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "up-cycle relaxation type 10"));
   args.amg.relaxation.up_type     = 18;
   args.amg.relaxation.coarse_type = 5;
   ASSERT_FALSE(
      hypredrv_PreconSupportsDevice(PRECON_BOOMERAMG, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "coarsest relaxation type 5"));
   args.amg.relaxation.coarse_type = 9;
   args.amg.relaxation.type        = 0; /* only seeds the cycle types */
   ASSERT_TRUE(
      hypredrv_PreconSupportsDevice(PRECON_BOOMERAMG, &args, reason, sizeof(reason)));

   /* AMG nested in MGR (F-relaxation, global relaxation, coarsest level) and in a
    * nested Krylov preconditioner is checked with the same rules. */
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels                       = 2;
   args.mgr.level[0].f_relaxation.type       = 2;
   args.mgr.level[0].f_relaxation.use_krylov = 0;
   hypredrv_AMGSetDefaultArgs(&args.mgr.level[0].f_relaxation.amg);
   args.mgr.level[0].f_relaxation.amg.relaxation.down_type = 0;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "down-cycle relaxation type 0"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels                = 2;
   args.mgr.coarsest_level.type       = 0;
   args.mgr.coarsest_level.use_krylov = 0;
   hypredrv_AMGSetDefaultArgs(&args.mgr.coarsest_level.amg);
   args.mgr.coarsest_level.amg.relaxation.coarse_type = 10;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "coarsest relaxation type 10"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.interp_sweeps = 1;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "P2 interpolation refinement"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels              = 2;
   args.mgr.level[0].matched_q      = 1;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "matched sparse Q"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels              = 2;
   args.mgr.level[0].matched_q      = 2;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "matched adaptive FSAI Q"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels                         = 2;
   args.mgr.level[0].matched_f_backsolve       = 1;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason,
                                               sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "matched F backsolve"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels                         = 2;
   args.mgr.level[0].matched_f_backsolve       = 2;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason,
                                               sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "matched Schur GMRES(1)"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels = 2;
   args.mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 1;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "symmetric diagonal"));

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels                 = 2;
   args.mgr.level[0].f_relaxation.type = MGR_SOLVER_TYPE_SCHWARZ;
   args.mgr.level[0].g_relaxation.type = -1;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "Schwarz F-relaxation"));

   args.mgr.level[0].f_relaxation.type = 7;
   args.mgr.level[0].g_relaxation.type = MGR_SOLVER_TYPE_SCHWARZ;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "Schwarz global relaxation"));
#endif

   /* Device eligibility must recurse through nested MGR and nested Krylov
    * preconditioners, not only inspect the outer level array. */
   MGR_args nested_mgr;
   hypredrv_MGRSetDefaultArgs(&nested_mgr);
   nested_mgr.num_levels = 2;
   nested_mgr.level[0].matched_q = 1;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels = 2;
   args.mgr.level[0].f_relaxation.mgr = &nested_mgr;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason,
                                               sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "matched sparse Q"));

   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   NestedKrylov_args nested_krylov;
   hypredrv_NestedKrylovSetDefaultArgs(&nested_krylov);
   nested_krylov.has_precon = 1;
   nested_krylov.precon_method = PRECON_MGR;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &nested_krylov.precon);
   nested_krylov.precon.mgr.num_levels = 2;
   nested_krylov.precon.mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 1;
   args.mgr.num_levels = 2;
   args.mgr.level[0].f_relaxation.krylov = &nested_krylov;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason,
                                               sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "symmetric diagonal"));

   nested_krylov.precon_method = PRECON_BOOMERAMG;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &nested_krylov.precon);
   nested_krylov.precon.amg.relaxation.up_type = 5;
   ASSERT_FALSE(hypredrv_PreconSupportsDevice(PRECON_MGR, &args, reason, sizeof(reason)));
   ASSERT_NOT_NULL(strstr(reason, "up-cycle relaxation type 5"));
}

/* AMS create + operator injection + destroy (no setup: a 1x1 system has no
 * meaningful auxiliary-space hierarchy, but this exercises the PreconCreate
 * creation, operator injection, and destruction). */
static void
test_Precon_lifecycle_ams_1x1(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_AMS, &args);

   HYPRE_IJMatrix  G   = create_test_ijmatrix_1x1(1.0);
   HYPRE_IJVector  cx  = create_test_ijvector_1x1(0.0);
   HYPRE_IJVector  cy  = create_test_ijvector_1x1(0.0);
   HYPRE_IJVector  cz  = create_test_ijvector_1x1(0.0);
   PreconOperators ops = {G, NULL, {cx, cy, cz}, NULL};

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_AMS, &args, NULL, NULL, &precon, NULL, 0, &ops);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   ASSERT_NOT_NULL(precon->main);
   ASSERT_EQ(precon->method, PRECON_AMS);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJVectorDestroy(cx);
   HYPRE_IJVectorDestroy(cy);
   HYPRE_IJVectorDestroy(cz);
   HYPRE_IJMatrixDestroy(G);
   TEST_HYPRE_FINALIZE();
}

/* AMS create with NULL operators must remain a no-op (covers the NULL guards). */
static void
test_Precon_create_ams_null_operators(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_AMS, &args);

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_AMS, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);
   TEST_HYPRE_FINALIZE();
}

/* ADS create + operator injection (gradient, curl, coordinates) + destroy. */
static void
test_Precon_lifecycle_ads_1x1(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_ADS, &args);

   HYPRE_IJMatrix  G   = create_test_ijmatrix_1x1(1.0);
   HYPRE_IJMatrix  C   = create_test_ijmatrix_1x1(1.0);
   HYPRE_IJVector  cx  = create_test_ijvector_1x1(0.0);
   HYPRE_IJVector  cy  = create_test_ijvector_1x1(0.0);
   HYPRE_IJVector  cz  = create_test_ijvector_1x1(0.0);
   PreconOperators ops = {G, C, {cx, cy, cz}, NULL};

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_ADS, &args, NULL, NULL, &precon, NULL, 0, &ops);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   ASSERT_NOT_NULL(precon->main);
   ASSERT_EQ(precon->method, PRECON_ADS);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJVectorDestroy(cx);
   HYPRE_IJVectorDestroy(cy);
   HYPRE_IJVectorDestroy(cz);
   HYPRE_IJMatrixDestroy(C);
   HYPRE_IJMatrixDestroy(G);
   TEST_HYPRE_FINALIZE();
}

/* IJ shells are non-NULL handles but have no native objects. Validate the
 * complete object set without entering AMS/ADS setup on this tiny system. */
static void
test_Precon_operator_objects_required(void)
{
   TEST_HYPRE_INIT();
   HYPRE_IJMatrix matrix       = create_test_ijmatrix_1x1(1.0);
   HYPRE_IJVector vector       = create_test_ijvector_1x1(0.0);
   HYPRE_IJMatrix matrix_shell = NULL;
   HYPRE_IJVector vector_shell = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 0, 0, 0, &matrix_shell), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(matrix_shell, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 0, &vector_shell), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(vector_shell, HYPRE_PARCSR), 0);
   void *native_matrix = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &native_matrix), 0);
   const precon_t methods[] = {PRECON_AMS, PRECON_ADS};
   for (size_t m = 0; m < sizeof(methods) / sizeof(methods[0]); m++)
   {
      for (int missing = -1; missing < 5; missing++)
      {
         if (methods[m] == PRECON_AMS && missing == 1)
         {
            continue; /* AMS needs no curl. */
         }
         PreconOperators operators = {matrix, matrix, {vector, vector, vector}, NULL};
         if (missing == 0)
         {
            operators.G = matrix_shell;
         }
         else if (missing == 1)
         {
            operators.C = matrix_shell;
         }
         else if (missing >= 2)
         {
            operators.coord[missing - 2] = vector_shell;
         }
         precon_args args;
         hypredrv_PreconArgsSetDefaultsForMethod(methods[m], &args);
         HYPRE_Precon precon = NULL;
         hypredrv_ErrorCodeResetAll();
         hypredrv_PreconCreate(MPI_COMM_SELF, methods[m], &args, NULL, NULL, &precon,
                               NULL, 0, &operators);
         ASSERT_NOT_NULL(precon);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_EQ(hypredrv_PreconValidateSetup(precon, native_matrix), missing == -1);
         if (missing >= 0)
         {
            ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_PRECON);
            ASSERT_FALSE(precon->setup_called);
         }
         hypredrv_PreconDestroy(&precon, NULL, 0);
      }
   }
   HYPRE_IJVectorDestroy(vector_shell);
   HYPRE_IJMatrixDestroy(matrix_shell);
   HYPRE_IJVectorDestroy(vector);
   HYPRE_IJMatrixDestroy(matrix);
   hypredrv_ErrorCodeResetAll();
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconDestroy_amg_rbms_loop(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_AMGSetDefaultArgs(&args.amg);
   args.amg.max_iter = 1;

   HYPRE_ParVector pv = NULL;
   ASSERT_EQ(HYPRE_ParVectorCreate(MPI_COMM_SELF, 1, NULL, &pv), 0);
   ASSERT_EQ(HYPRE_ParVectorInitialize(pv), 0);

   args.amg.num_rbms = 1;
   args.amg.rbms[0]  = pv;
   args.amg.interp_vec_variant = 1; /* Preserve the supplied projected mode. */

   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_BOOMERAMG, &args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);
   ASSERT_EQ(args.amg.num_rbms, 1);
   ASSERT_PTR_EQ(args.amg.rbms[0], pv);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);
   ASSERT_EQ(args.amg.num_rbms, 0);
   ASSERT_NULL(args.amg.rbms[0]);

   TEST_HYPRE_FINALIZE();
}

static void
test_mgr_frelax_binding_preserves_native_handles(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);
   args.num_levels           = 3;
   args.level[0].f_dofs.size = 0;
   args.level[1].f_dofs      = (StackIntArray){.data = {0}, .size = 1};
   MGRfrlx_args *config      = &args.level[1].f_relaxation;
   config->type              = 2;
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
   args.level[1].g_relaxation.type = 20;
#endif
   const int labels[] = {0, 1};
   IntArray *dofmap   = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, labels, &dofmap);
   args.dofmap         = dofmap;
   HYPRE_Solver parent = NULL;
   hypredrv_MGRCreate(MPI_COMM_SELF, &args, &parent, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(parent);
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
   /* Change only the scaling mode. Its former native handle still needs the
    * destructor bound at creation, rather than the new configuration's one. */
   config->symmetric_diagonal_scaling = 1;
   ASSERT_TRUE(hypredrv_MGRFRelaxAttach(&args, parent, 0, 1, NULL, 0));
   ASSERT_TRUE(args.frelax[1] != original);
   HYPRE_Solver         scaled = args.frelax[1];
   hypredrv_SolverBase *base   = (hypredrv_SolverBase *)scaled;
   ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)x, 0.0), 0);
   ASSERT_EQ(base->setup(scaled, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x), 0);
   ASSERT_EQ(base->solve(scaled, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x), 0);
   ASSERT_EQ(HYPRE_IJVectorGetValues(solution, 1, &row, &value), 0);
   ASSERT_EQ_DOUBLE(value, 0.25, 1e-12);
   config->symmetric_diagonal_scaling = 0;
   ASSERT_TRUE(hypredrv_MGRFRelaxAttach(&args, parent, 0, 1, NULL, 0));
   ASSERT_TRUE(args.frelax[1] != scaled);
#endif
   original     = args.frelax[1];
   config->type = 32;
   hypredrv_ILUSetDefaultArgs(&config->ilu);
   ASSERT_FALSE(hypredrv_MGRFRelaxAttach(&args, parent, 0, 1, NULL, 0));
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_PTR_EQ(args.frelax[1], original);
   hypredrv_ErrorStateReset();
   args.frelax[1] = NULL;
   ASSERT_FALSE(hypredrv_MGRFRelaxAttach(&args, parent, 0, 1, NULL, 0));
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(args.frelax[1]);
   args.frelax[1] = original;
   hypredrv_ErrorStateReset();
   config->type = 2;

   /* The prospective layout and method do not describe the old live caches. */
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
   ASSERT_NULL(parent);
   ASSERT_NULL(args.frelax[1]);
   ASSERT_NULL(args.grelax[1]);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(matrix), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(rhs), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(solution), 0);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_mgr_grelax_runtime_callbacks_and_retirement(void)
{
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
   TEST_HYPRE_INIT();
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
   for (size_t i = 0; i < sizeof(methods) / sizeof(*methods); i++)
   {
      hypredrv_ErrorStateReset();
      MGR_args args;
      hypredrv_MGRSetDefaultArgs(&args);
      args.num_levels                 = 3;
      args.level[0].f_dofs.size       = 0;
      args.level[1].f_dofs            = (StackIntArray){.data = {0}, .size = 1};
      args.level[1].f_relaxation.type = 7;
      MGRgrlx_args *config            = &args.level[1].g_relaxation;
      config->type                    = methods[i];
      switch (methods[i])
      {
         case 20:
            hypredrv_AMGSetDefaultArgs(&config->amg);
            break;
         case 16:
            hypredrv_ILUSetDefaultArgs(&config->ilu);
            break;
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
         case 33:
            hypredrv_FSAISetDefaultArgs(&config->fsai);
            break;
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
         case MGR_SOLVER_TYPE_SCHWARZ:
            hypredrv_SchwarzSetDefaultArgs(&config->schwarz);
            break;
#endif
      }
      const int labels[] = {0, 1};
      IntArray *dofmap   = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, labels, &dofmap);
      args.dofmap         = dofmap;
      HYPRE_Solver parent = NULL;
      hypredrv_MGRCreate(MPI_COMM_SELF, &args, &parent, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(parent);
      ASSERT_EQ(args.num_active_levels, 1);
      ASSERT_EQ(args.active_level_map[0], 1);
      ASSERT_NULL(args.grelax[0]);
      HYPRE_Solver original = args.grelax[1];
      ASSERT_NOT_NULL(original);
      ASSERT_TRUE(hypredrv_MGRGRelaxAttach(&args, parent, 0, 0, NULL, 0));
      ASSERT_PTR_EQ(args.grelax[1], original);
      HYPRE_IJMatrix matrix   = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJVector rhs      = create_test_ijvector_1x1(1.0);
      HYPRE_IJVector solution = create_test_ijvector_1x1(0.0);
      void          *A = NULL, *b = NULL, *x = NULL;
      ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &A), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(rhs, &b), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(solution, &x), 0);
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
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_PTR_EQ(args.grelax[1], original);
      hypredrv_ErrorStateReset();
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
      ASSERT_EQ(base->is_setup, 0);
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
      ASSERT_NULL(replacement);
      hypredrv_MGRDestroy(&args, &parent, 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(matrix), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(rhs), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(solution), 0);
      hypredrv_IntArrayDestroy(&dofmap);
   }
   TEST_HYPRE_FINALIZE();
#endif
}

static void
test_mgr_grelax_cleanup_uses_created_method(void)
{
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);
   args.num_levels                 = 2;
   args.level[0].f_dofs            = (StackIntArray){.data = {0}, .size = 1};
   args.level[0].f_relaxation.type = 7;
   args.level[0].g_relaxation.type = 20;
   hypredrv_AMGSetDefaultArgs(&args.level[0].g_relaxation.amg);
   const int labels[] = {0, 1};
   IntArray *dofmap   = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, labels, &dofmap);
   args.dofmap         = dofmap;
   HYPRE_Solver parent = NULL;
   hypredrv_MGRCreate(MPI_COMM_SELF, &args, &parent, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(parent);
   ASSERT_NOT_NULL(args.grelax[0]);
   NestedKrylov_args staged;
   hypredrv_NestedKrylovSetDefaultArgs(&staged);
   args.level[0].g_relaxation.type       = 999;
   args.level[0].g_relaxation.use_krylov = 1;
   args.level[0].g_relaxation.krylov     = &staged;
   hypredrv_MGRDestroy(&args, &parent, 0);
   ASSERT_NULL(parent);
   ASSERT_NULL(args.grelax[0]);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
#endif
}

static void
test_MGRCreate_rejects_unknown_coarsest_solver(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);
   args.num_levels          = 1;
   args.coarsest_level.type = 999;
   const int label          = 0;
   IntArray *dofmap         = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, &label, &dofmap);
   args.dofmap         = dofmap;
   HYPRE_Solver solver = NULL;
   hypredrv_MGRCreate(MPI_COMM_SELF, &args, &solver, NULL, 0);
   ASSERT_NULL(solver);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
   ASSERT_NULL(args.csolver);
   ASSERT_NULL(args.point_marker_data);
   hypredrv_IntArrayDestroy(&dofmap);
   hypredrv_ErrorStateReset();
   TEST_HYPRE_FINALIZE();
}

static void
test_mgr_coarse_attachment_owns_replacement(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   MGR_args args;
   hypredrv_MGRSetDefaultArgs(&args);
   args.num_levels                  = 1;
   args.coarsest_level.type         = -1;
   args.coarsest_level.amg.max_iter = 0;
   const int label                  = 0;
   IntArray *dofmap                 = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, &label, &dofmap);
   args.dofmap         = dofmap;
   HYPRE_Solver parent = NULL;
   hypredrv_MGRCreate(MPI_COMM_SELF, &args, &parent, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(parent);
   ASSERT_EQ(args.coarsest_level.type, 0);
   ASSERT_EQ(args.coarsest_level.amg.max_iter, 1);
   HYPRE_Solver original = args.csolver;
   ASSERT_NOT_NULL(original);
   ASSERT_TRUE(hypredrv_MGRCoarseSolverAttach(&args, parent, 0, NULL, 0));
   ASSERT_PTR_EQ(args.csolver, original);

   args.coarsest_level.type = 999;
   ASSERT_FALSE(hypredrv_MGRCoarseSolverAttach(&args, parent, 1, NULL, 0));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
   ASSERT_PTR_EQ(args.csolver, original);
   ASSERT_EQ(args.csolver_type, 0);
   hypredrv_ErrorStateReset();
   args.coarsest_level.type = 0;
   HYPRE_IJMatrix matrix    = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector rhs       = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector solution  = create_test_ijvector_1x1(0.0);
   void          *A = NULL, *b = NULL, *x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(rhs, &b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(solution, &x), 0);
   ASSERT_EQ(HYPRE_MGRSetup(parent, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                            (HYPRE_ParVector)x),
             0);
   ASSERT_EQ(hypredrv_MGRSolve(&args, parent, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                               (HYPRE_ParVector)x),
             0);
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
      /* Retire the parent hierarchy while retaining the caller-owned coarse
       * handle, then replace that handle before setting up the new parent. */
      ASSERT_EQ(HYPRE_MGRDestroy(parent), 0);
      parent = NULL;
      hypredrv_MGRCreate(MPI_COMM_SELF, &args, &parent, NULL, 0);
      ASSERT_NOT_NULL(parent);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_Solver previous    = args.csolver;
      args.coarsest_level.type = methods[i];
      switch (methods[i])
      {
         case 0:
            hypredrv_AMGSetDefaultArgs(&args.coarsest_level.amg);
            args.coarsest_level.amg.max_iter = 0;
            break;
         case 32:
            hypredrv_ILUSetDefaultArgs(&args.coarsest_level.ilu);
            args.coarsest_level.ilu.max_iter = 0;
            break;
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
         case 33:
            hypredrv_FSAISetDefaultArgs(&args.coarsest_level.fsai);
            break;
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
         case MGR_SOLVER_TYPE_SCHWARZ:
            hypredrv_SchwarzSetDefaultArgs(&args.coarsest_level.schwarz);
            args.coarsest_level.schwarz.max_iter = 0;
            break;
#endif
      }
      ASSERT_TRUE(hypredrv_MGRCoarseSolverAttach(&args, parent, 1, NULL, 0));
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(args.csolver);
      ASSERT_TRUE(args.csolver != previous);
      ASSERT_EQ(args.csolver_type, methods[i]);
      ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)x, 0.0), 0);
      ASSERT_EQ(HYPRE_MGRSetup(parent, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                               (HYPRE_ParVector)x),
                0);
      ASSERT_EQ(hypredrv_MGRSolve(&args, parent, (HYPRE_ParCSRMatrix)A,
                                  (HYPRE_ParVector)b, (HYPRE_ParVector)x),
                0);
      ASSERT_EQ(HYPRE_IJVectorGetValues(solution, 1, &row, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-12);
   }
   /* A staged configuration can describe a different method already. Cleanup
    * still owns the native solver bound to the cached handle. */
   NestedKrylov_args staged;
   hypredrv_NestedKrylovSetDefaultArgs(&staged);
   args.coarsest_level.type       = 999;
   args.coarsest_level.use_krylov = 1;
   args.coarsest_level.krylov     = &staged;
   hypredrv_MGRDestroy(&args, &parent, 1);
   ASSERT_NULL(parent);
   ASSERT_NULL(args.csolver);
   ASSERT_EQ(args.csolver_type, -1);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(matrix), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(rhs), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(solution), 0);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_coarsest_level_branches(void)
{
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = 1; /* minimal valid MGR setup (num_levels-1 == 0) */

   /* Minimal dofmap with global unique size set */
   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   fprintf(stderr, "SKIP: MGR tests require hypre >= 2.21.0\n");
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
   return;
#endif

   /* 1) Explicit ILU coarsest solver type */
   mgr.coarsest_level.type = 32;
   hypredrv_ILUSetDefaultArgs(&mgr.coarsest_level.ilu);
   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   /* Clean up coarsest solver (explicit ILU) */
   if (mgr.csolver)
   {
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
      HYPRE_ILUDestroy(mgr.csolver);
#endif
      mgr.csolver      = NULL;
      mgr.csolver_type = -1;
   }

   /* 2) Default selection uses AMG's member of the configuration union. */
   mgr.coarsest_level.type = -1;
   hypredrv_AMGSetDefaultArgs(&mgr.coarsest_level.amg);
   precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   /* Clean up coarsest solver (inferred as AMG) */
   if (mgr.csolver)
   {
      HYPRE_BoomerAMGDestroy(mgr.csolver);
      mgr.csolver      = NULL;
      mgr.csolver_type = -1;
   }

   /* 3) Explicit AMG coarsest solver type */
   mgr.coarsest_level.type = 0;
   hypredrv_AMGSetDefaultArgs(&mgr.coarsest_level.amg);
   precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   /* Clean up coarsest solver (explicit AMG) */
   if (mgr.csolver)
   {
      HYPRE_BoomerAMGDestroy(mgr.csolver);
      mgr.csolver      = NULL;
      mgr.csolver_type = -1;
   }

   /* 4) Explicit ILU coarsest solver type (repeat to cover reuse) */
   mgr.coarsest_level.type = 32;
   hypredrv_ILUSetDefaultArgs(&mgr.coarsest_level.ilu);
   precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   if (mgr.point_marker_data)
   {
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }
   if (mgr.csolver)
   {
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
      HYPRE_ILUDestroy(mgr.csolver);
#endif
      mgr.csolver      = NULL;
      mgr.csolver_type = -1;
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_coarsest_level_fsai_destroyed(void)
{
   TEST_HYPRE_INIT();

#if !HYPRE_CHECK_MIN_VERSION(22500, 0)
   fprintf(stderr, "SKIP: FSAI coarsest solver requires hypre >= 2.25.0\n");
#else
   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = 1; /* minimal valid MGR setup (num_levels-1 == 0) */

   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   mgr.coarsest_level.type = 33;
   hypredrv_FSAISetDefaultArgs(&mgr.coarsest_level.fsai);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_NOT_NULL(precon);
   ASSERT_NOT_NULL(mgr.csolver);
   ASSERT_EQ(mgr.csolver_type, 33);
   HYPRE_MGRDestroy(precon);

   /* hypre never destroys user-installed coarse solvers, so dropping the
    * cached handle must reclaim the FSAI solver (leaked before the fix). */
   hypredrv_MGRDestroyCachedSolvers(&mgr, 1);
   ASSERT_NULL(mgr.csolver);
   ASSERT_EQ(mgr.csolver_type, -1);

   free(mgr.point_marker_data);
   mgr.point_marker_data = NULL;
   hypredrv_IntArrayDestroy(&dofmap);
#endif

   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_rejects_out_of_range_level_count(void)
{
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = MAX_MGR_LEVELS + 8;
   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);

   int num_frelax = -1, num_grelax = -1, num_coarse = -1;
   hypredrv_MGRCountCachedSolvers(&mgr, &num_frelax, &num_grelax, &num_coarse);
   ASSERT_EQ(num_frelax, 0);
   ASSERT_EQ(num_grelax, 0);
   ASSERT_EQ(num_coarse, 0);
   hypredrv_ErrorCodeResetAll();
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRSetArgsFromYAML_rejects_wrapped_level_index(void)
{
   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   YAMLnode *root = hypredrv_YAMLnodeCreate("mgr", "", 0);
   YAMLnode *levels = add_child(root, "level", "", 1);
   add_child(levels, "4294967296", "", 2);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRSetArgsFromYAML(&mgr, root);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(mgr.num_levels, 0);
   hypredrv_ErrorCodeResetAll();
   hypredrv_YAMLnodeDestroy(root);

   root = hypredrv_YAMLnodeCreate("mgr", "", 0);
   add_child(root, "num_levels", "40", 1);
   hypredrv_MGRSetArgsFromYAML(&mgr, root);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorCodeResetAll();
   hypredrv_YAMLnodeDestroy(root);
}

/* num_levels derives from level/coarsest_level entries regardless of key
 * order; an explicit num_levels may only restate that count. */
static void
test_MGRSetArgsFromYAML_num_levels_independent_of_key_order(void)
{
   for (int before = 0; before < 2; before++)
   {
      for (int consistent = 0; consistent < 2; consistent++)
      {
         MGR_args mgr;
         hypredrv_MGRSetDefaultArgs(&mgr);
         YAMLnode   *root    = hypredrv_YAMLnodeCreate("mgr", "", 0);
         const char *nlevels = consistent ? "2" : "3";
         if (before)
         {
            add_child(root, "num_levels", nlevels, 1);
         }
         YAMLnode *levels = add_child(root, "level", "", 1);
         add_child(levels, "0", "", 2);
         add_child(root, "coarsest_level", "amg", 1);
         if (!before)
         {
            add_child(root, "num_levels", nlevels, 1);
         }

         hypredrv_ErrorCodeResetAll();
         hypredrv_MGRSetArgsFromYAML(&mgr, root);
         ASSERT_EQ(hypredrv_ErrorCodeActive() ? 1 : 0, consistent ? 0 : 1);
         ASSERT_EQ(mgr.num_levels, 2);
         hypredrv_ErrorCodeResetAll();
         hypredrv_YAMLnodeDestroy(root);
      }
   }
}

#if HYPRE_CHECK_MIN_VERSION(22500, 0)
static void
test_MGRCreate_replaces_cached_coarse_solver_type(void)
{
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = 1;
   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   ASSERT_NOT_NULL(mgr.csolver);
   ASSERT_EQ(mgr.csolver_type, 0);
   HYPRE_MGRDestroy(precon);
   free(mgr.point_marker_data);
   mgr.point_marker_data = NULL;

   mgr.coarsest_level.type = 33;
   hypredrv_FSAISetDefaultArgs(&mgr.coarsest_level.fsai);
   precon = NULL;
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   ASSERT_NOT_NULL(mgr.csolver);
   ASSERT_EQ(mgr.csolver_type, 33);
   HYPRE_MGRDestroy(precon);
   hypredrv_MGRDestroyCachedSolvers(&mgr, 1);
   free(mgr.point_marker_data);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

#if HYPRE_CHECK_MIN_VERSION(23200, 14)
static void
test_PreconDestroy_mgr_frelax_ilu_reclaims_after_hypre_destroy(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   args.mgr.num_levels                 = 3;
   args.mgr.level[0].f_dofs.size       = 1;
   args.mgr.level[0].f_dofs.data[0]    = 0;
   args.mgr.level[0].f_relaxation.type = 7;
   args.mgr.level[1].f_dofs.size       = 1;
   args.mgr.level[1].f_dofs.data[0]    = 1;
   args.mgr.level[1].f_relaxation.type = 32;
   args.mgr.level[0].g_relaxation.type = -1;
   args.mgr.level[1].g_relaxation.type = -1;
   hypredrv_AMGSetDefaultArgs(&args.mgr.level[0].f_relaxation.amg);
   args.mgr.level[0].f_relaxation.amg.max_iter = 1;
   hypredrv_ILUSetDefaultArgs(&args.mgr.level[1].f_relaxation.ilu);
   args.mgr.level[1].f_relaxation.ilu.max_iter = 1;

   IntArray *dofmap = NULL;
   const int map[4] = {0, 1, 2, 3};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 4, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   ASSERT_NOT_NULL(args.mgr.frelax[1]);

   HYPRE_IJMatrix mat = precon_test_ij_matrix_4x4();
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   /* HYPRE leaves user-installed non-first-level F-solvers detached from the
    * parent on destroy. This call must reclaim the detached ILU handle. */
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);
   ASSERT_NULL(args.mgr.frelax[0]);
   ASSERT_NULL(args.mgr.frelax[1]);

   HYPRE_IJMatrixDestroy(mat);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

/* hypre_MGRColLumpedRestrict frees its temporary B_CF only after v3.2.0 (#1610). */
#if HYPRE_CHECK_MIN_VERSION(30200, 1)
static void
test_PreconSetup_mgr_columped_partial_reclaims_block_column_sum(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   /* One F point and three C points make block_dim=3 in hypre's partial
    * column-lumped restriction path, which constructs the temporary B_CF. */
   args.mgr.num_levels                      = 2;
   args.mgr.level[0].f_dofs.size            = 1;
   args.mgr.level[0].f_dofs.data[0]         = 0;
   args.mgr.level[0].restriction_type       = 15;
   args.mgr.level[0].prolongation_type      = 0;
   args.mgr.level[0].coarse_level_type      = 0;
   args.mgr.level[0].f_relaxation.type      = 7;
   args.mgr.level[0].g_relaxation.type      = -1;
   args.mgr.coarsest_level.type              = 0;
   args.mgr.coarsest_level.amg.max_iter     = 1;

   IntArray *dofmap = NULL;
   const int map[4] = {0, 1, 2, 3};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 4, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat = precon_test_ij_matrix_4x4();
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);

   HYPRE_IJMatrixDestroy(mat);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

static void
test_MGRForgetCachedSolvers_destroys_projected_rbms(void)
{
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels                         = 2;
   mgr.level[0].f_relaxation.type         = 2;
   mgr.level[0].f_relaxation.amg.num_rbms = 1;

   ASSERT_EQ(HYPRE_ParVectorCreate(MPI_COMM_SELF, 1, NULL,
                                   &mgr.level[0].f_relaxation.amg.rbms[0]),
             0);
   ASSERT_EQ(HYPRE_ParVectorInitialize(mgr.level[0].f_relaxation.amg.rbms[0]), 0);

   mgr.csolver   = (HYPRE_Solver)(uintptr_t)1;
   mgr.frelax[0] = (HYPRE_Solver)(uintptr_t)1;
   mgr.grelax[0] = (HYPRE_Solver)(uintptr_t)1;
   hypredrv_MGRForgetCachedSolvers(&mgr);

   ASSERT_EQ(mgr.level[0].f_relaxation.amg.num_rbms, 0);
   ASSERT_NULL(mgr.level[0].f_relaxation.amg.rbms[0]);
   ASSERT_NULL(mgr.csolver);
   ASSERT_NULL(mgr.frelax[0]);
   ASSERT_NULL(mgr.grelax[0]);

   TEST_HYPRE_FINALIZE();
}

static void
test_PreconCreate_mgr_coarsest_level_krylov_nested(void)
{
#if !HYPRE_CHECK_MIN_VERSION(30100, 2)
   return;
#else
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   args.mgr.num_levels                         = 2;
   args.mgr.level[0].f_dofs.data[0]            = 0;
   args.mgr.level[0].f_dofs.size               = 1;
   args.mgr.level[0].f_relaxation.type         = 0;

   /* The coarse operator retains only label 1, where every rigid-body mode is zero. */
   IntArray *dofmap = NULL;
   const int map[2] = {0, 1};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);
   static const HYPRE_Complex values[6][2] = {
      {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0},
   };
   HYPRE_IJVector vec_nn = precon_test_ij_multivector(2, 6, &values[0][0]);

   args.mgr.coarsest_level.use_krylov = 1;
   args.mgr.coarsest_level.krylov =
      (NestedKrylov_args *)malloc(sizeof(NestedKrylov_args));
   ASSERT_NOT_NULL(args.mgr.coarsest_level.krylov);
   hypredrv_NestedKrylovSetDefaultArgs(args.mgr.coarsest_level.krylov);
   args.mgr.coarsest_level.krylov->is_set        = 1;
   args.mgr.coarsest_level.krylov->solver_method = SOLVER_GMRES;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_GMRES,
                                           &args.mgr.coarsest_level.krylov->solver);
   args.mgr.coarsest_level.krylov->solver.gmres.max_iter = 2;
   args.mgr.coarsest_level.krylov->has_precon            = 1;
   args.mgr.coarsest_level.krylov->precon_method         = PRECON_BOOMERAMG;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG,
                                           &args.mgr.coarsest_level.krylov->precon);
   args.mgr.coarsest_level.krylov->precon.amg.max_iter          = 1;
   args.mgr.coarsest_level.krylov->precon.amg.coarsening.nodal = 1;

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, vec_nn, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);
   ASSERT_EQ(args.mgr.coarsest_level.krylov->precon.amg.interp_vec_variant, 1);
   ASSERT_EQ(args.mgr.coarsest_level.krylov->precon.amg.num_rbms, 0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
   HYPRE_IJVectorDestroy(vec_nn);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
#endif
}

static HYPREDRV_MAYBE_UNUSED void
precon_test_configure_compacted_coarse_mgr(precon_args *args, HYPRE_Int coarse_type)
{
   hypredrv_PreconSetDefaultArgs(args);
   hypredrv_MGRSetDefaultArgs(&args->mgr);
   args->mgr.num_levels                  = 3;
   args->mgr.level[0].f_dofs.data[0]     = 99; /* absent, so this level is compacted */
   args->mgr.level[0].f_dofs.size        = 1;
   args->mgr.level[0].f_relaxation.type  = 0;
   args->mgr.level[1].f_dofs.data[0]     = 0;
   args->mgr.level[1].f_dofs.size        = 1;
   args->mgr.level[1].f_relaxation.type  = 0;
   args->mgr.level[1].coarse_level_type  = coarse_type;
}

static void
test_PreconCreate_mgr_user_coarse_matrix_validation_and_compaction(void)
{
#if !HYPRE_CHECK_MIN_VERSION(30100, 77)
   return;
#else
   TEST_HYPRE_INIT();

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_IJMatrix assembled = precon_test_ij_matrix_2x2();
   HYPRE_IJMatrix unassembled = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 1, 0, 1, &unassembled), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(unassembled, HYPRE_PARCSR), 0);

   hypredrv_MatrixSlot slots[MAX_MGR_LEVELS - 1] = {0};
   PreconOperators ops                       = {0};
   ops.coarse_schur                          = slots;
   precon_args args;
   HYPRE_Precon precon = NULL;

   precon_test_configure_compacted_coarse_mgr(&args, 6);
   slots[1].handle = (HYPRE_Matrix)assembled;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, &ops);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   hypredrv_PreconDestroy(&precon, NULL, 0);

   precon_test_configure_compacted_coarse_mgr(&args, 6);
   slots[1].handle = (HYPRE_Matrix)unassembled;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, &ops);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_PRECON);
   ASSERT_NULL(precon);

   precon_test_configure_compacted_coarse_mgr(&args, 0);
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, &ops);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   hypredrv_PreconDestroy(&precon, NULL, 0);

   HYPRE_IJMatrixDestroy(unassembled);
   HYPRE_IJMatrixDestroy(assembled);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
#endif
}

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
static void
test_PreconDestroy_mgr_coarsest_use_krylov_without_krylov_ptr(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);
   args.mgr.num_levels = 1;

   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   /* use_krylov true, krylov NULL: short-circuit in cached coarse-solver cleanup
    */
   args.mgr.coarsest_level.use_krylov = 1;
   args.mgr.coarsest_level.krylov     = NULL;

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

static void
test_PreconSetup_mgr_frelax_nested_mgr_dof_labels(void)
{
#if !HYPRE_CHECK_MIN_VERSION(30100, 5)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   args.mgr.num_levels              = 2; /* one MGR level + coarsest */
   args.mgr.level[0].f_dofs.size    = 2;
   args.mgr.level[0].f_dofs.data[0] = 0;
   args.mgr.level[0].f_dofs.data[1] = 2; /* non-contiguous labels to force projection */
   args.mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
   args.mgr.level[0].f_relaxation.mgr  = (MGR_args *)malloc(sizeof(MGR_args));
   ASSERT_NOT_NULL(args.mgr.level[0].f_relaxation.mgr);
   hypredrv_MGRSetDefaultArgs(args.mgr.level[0].f_relaxation.mgr);

   MGR_args *inner                   = args.mgr.level[0].f_relaxation.mgr;
   inner->num_levels                 = 2; /* one inner level + coarsest */
   inner->level[0].f_dofs.size       = 1;
   inner->level[0].f_dofs.data[0]    = 2; /* preserved parent label (no relabeling) */
   inner->level[0].g_relaxation.type = -1;
   inner->level[0].f_relaxation.type = 7;

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat = NULL;
   HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 2, 0, 2, &mat);
   HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR);
   HYPRE_IJMatrixInitialize(mat);
   for (int row = 0; row < 3; row++)
   {
      HYPRE_Int    ncols = 1;
      HYPRE_BigInt irow  = row;
      HYPRE_BigInt col   = row;
      HYPRE_Real   val   = 1.0;
      HYPRE_IJMatrixSetValues(mat, 1, &ncols, &irow, &col, &val);
   }
   HYPRE_IJMatrixAssemble(mat);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJMatrixDestroy(mat);
   hypredrv_IntArrayDestroy(&dofmap);
   hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconSetup_mgr_frelax_nested_mgr_body_split_labels(void)
{
#if !HYPRE_CHECK_MIN_VERSION(30100, 5)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   args.mgr.num_levels                 = 2; /* one MGR level + coarsest */
   args.mgr.level[0].f_dofs.size       = 6;
   args.mgr.level[0].f_dofs.data[0]    = 0;
   args.mgr.level[0].f_dofs.data[1]    = 1;
   args.mgr.level[0].f_dofs.data[2]    = 2;
   args.mgr.level[0].f_dofs.data[3]    = 3;
   args.mgr.level[0].f_dofs.data[4]    = 4;
   args.mgr.level[0].f_dofs.data[5]    = 5;
   args.mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
   args.mgr.level[0].f_relaxation.mgr  = (MGR_args *)malloc(sizeof(MGR_args));
   ASSERT_NOT_NULL(args.mgr.level[0].f_relaxation.mgr);
   hypredrv_MGRSetDefaultArgs(args.mgr.level[0].f_relaxation.mgr);

   MGR_args *inner                   = args.mgr.level[0].f_relaxation.mgr;
   inner->num_levels                 = 2; /* one inner level + coarsest */
   inner->level[0].f_dofs.size       = 3;
   inner->level[0].f_dofs.data[0]    = 0;
   inner->level[0].f_dofs.data[1]    = 1;
   inner->level[0].f_dofs.data[2]    = 2;
   inner->level[0].g_relaxation.type = -1;
   inner->level[0].f_relaxation.type = 7;

   IntArray *dofmap = NULL;
   const int map[8] = {0, 1, 2, 3, 4, 5, 6, 7};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 8, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat = NULL;
   HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 7, 0, 7, &mat);
   HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR);
   HYPRE_IJMatrixInitialize(mat);
   for (int row = 0; row < 8; row++)
   {
      HYPRE_Int    ncols = 1;
      HYPRE_BigInt irow  = row;
      HYPRE_BigInt col   = row;
      HYPRE_Real   val   = 1.0;
      HYPRE_IJMatrixSetValues(mat, 1, &ncols, &irow, &col, &val);
   }
   HYPRE_IJMatrixAssemble(mat);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJMatrixDestroy(mat);
   hypredrv_IntArrayDestroy(&dofmap);
   hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconCreate_mgr_nested_krylov_inner_mgr_recreate_without_reuse(void)
{
#if !HYPRE_CHECK_MIN_VERSION(23100, 9)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   args.mgr.num_levels                       = 2;
   args.mgr.level[0].f_dofs.size             = 6;
   args.mgr.level[0].f_dofs.data[0]          = 0;
   args.mgr.level[0].f_dofs.data[1]          = 1;
   args.mgr.level[0].f_dofs.data[2]          = 2;
   args.mgr.level[0].f_dofs.data[3]          = 3;
   args.mgr.level[0].f_dofs.data[4]          = 4;
   args.mgr.level[0].f_dofs.data[5]          = 5;
   args.mgr.level[0].f_relaxation.use_krylov = 1;
   args.mgr.level[0].f_relaxation.krylov =
      (NestedKrylov_args *)malloc(sizeof(NestedKrylov_args));
   ASSERT_NOT_NULL(args.mgr.level[0].f_relaxation.krylov);
   hypredrv_NestedKrylovSetDefaultArgs(args.mgr.level[0].f_relaxation.krylov);

   NestedKrylov_args *nested = args.mgr.level[0].f_relaxation.krylov;
   nested->is_set            = 1;
   nested->solver_method     = SOLVER_FGMRES;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_FGMRES, &nested->solver);
   nested->solver.fgmres.max_iter   = 1;
   nested->solver.fgmres.krylov_dim = 1;
   nested->has_precon               = 1;
   nested->precon_method            = PRECON_MGR;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &nested->precon);

   MGR_args *inner                           = &nested->precon.mgr;
   inner->num_levels                         = 2;
   inner->level[0].f_dofs.size               = 3;
   inner->level[0].f_dofs.data[0]            = 0;
   inner->level[0].f_dofs.data[1]            = 1;
   inner->level[0].f_dofs.data[2]            = 2;
   inner->level[0].f_relaxation.type         = 2;
   inner->level[0].f_relaxation.amg.max_iter = 1;
   inner->level[0].g_relaxation.type         = -1;
   inner->coarsest_level.type                = 0;
   inner->coarsest_level.amg.max_iter        = 1;

   args.mgr.coarsest_level.type         = 0;
   args.mgr.coarsest_level.amg.max_iter = 1;

   IntArray *dofmap = NULL;
   const int map[8] = {0, 1, 2, 3, 4, 5, 6, 7};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 8, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   ASSERT_NOT_NULL(inner->frelax[0]);
   ASSERT_NOT_NULL(inner->csolver);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);

   hypredrv_IntArrayDestroy(&dofmap);
   hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconDestroy_mgr_csolver_destroy_branches(void)
{
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   /* Minimal dofmap required by MGR */
   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   args.mgr.num_levels = 1;

   HYPRE_Precon precon = NULL;

   /* Coarsest explicit AMG (csolver_type == 0) */
   args.mgr.coarsest_level.type = 0;
   hypredrv_AMGSetDefaultArgs(&args.mgr.coarsest_level.amg);
   args.mgr.coarsest_level.amg.max_iter = 1;

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   /* Coarsest level ILU -> expect hypredrv_PreconDestroy to hit
    * HYPRE_ILUDestroy(args.mgr.csolver) */
   args.mgr.coarsest_level.type = 32;
   hypredrv_ILUSetDefaultArgs(&args.mgr.coarsest_level.ilu);
   args.mgr.coarsest_level.ilu.max_iter = 1;

   precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

#if defined(HYPRE_USING_DSUPERLU)
   /* Coarsest level direct solver -> cover HYPRE_MGRDirectSolverDestroy branch when
    * available */
   args.mgr.coarsest_level.type = 29;
   precon                       = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);
#endif

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRComponentReuseSetupMode_policy_shape_and_selector_paths(void)
{
#if !HYPRE_CHECK_MIN_VERSION(21900, 0)
   return;
#else
   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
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
   return;
#endif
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
}

static void
test_MGRComponentReuseSetupMode_nested_shape_unsupported(void)
{
#if !HYPRE_CHECK_MIN_VERSION(21900, 0)
   return;
#else
   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels                 = 2;
   mgr.num_active_levels          = 1;
   mgr.active_level_map[0]        = 0;
   mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;

   precon_test_set_static_mgr_component_reuse(&mgr.level[0].f_relaxation.reuse, 1);
   ASSERT_EQ(hypredrv_MGRComponentReuseSetupMode(&mgr, NULL, 1), 0);
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
   ASSERT_EQ(mgr.level[0].f_relaxation.reuse.warned_type_unsupported, 1);
#else
   ASSERT_EQ(mgr.level[0].f_relaxation.reuse.warned_runtime_unsupported, 1);
#endif

   mgr.keep_frelax[0] = 1;
   mgr.keep_grelax[0] = 1;
   mgr.keep_csolver   = 1;
   hypredrv_MGRSelectCachedSolversToKeep(&mgr, NULL, NULL, 1);
   ASSERT_EQ(mgr.keep_frelax[0], 0);
   ASSERT_EQ(mgr.keep_grelax[0], 0);
   ASSERT_EQ(mgr.keep_csolver, 0);
#endif
}

static void
test_MGRSelectCachedSolversToKeep_static_schedule(void)
{
#if !HYPRE_CHECK_MIN_VERSION(21900, 0)
   return;
#else
   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels                 = 2;
   mgr.num_active_levels          = 1;
   mgr.active_level_map[0]        = 0;
   mgr.level[0].f_relaxation.type = 2;
   mgr.level[0].g_relaxation.type = 16;
   mgr.coarsest_level.type        = 33;

   precon_test_set_static_mgr_component_reuse(&mgr.level[0].f_relaxation.reuse, 1);
   precon_test_set_static_mgr_component_reuse(&mgr.level[0].g_relaxation.reuse, 1);
   precon_test_set_static_mgr_component_reuse(&mgr.coarsest_level.reuse, 1);

#if !HYPRE_CHECK_MIN_VERSION(30100, 50)
   hypredrv_MGRSelectCachedSolversToKeep(&mgr, NULL, NULL, 1);
   ASSERT_EQ(mgr.keep_frelax[0], 0);
   ASSERT_EQ(mgr.keep_grelax[0], 0);
   ASSERT_EQ(mgr.keep_csolver, 0);
   return;
#endif

   hypredrv_MGRSelectCachedSolversToKeep(&mgr, NULL, NULL, 1);
   ASSERT_EQ(mgr.keep_frelax[0], 1);
   ASSERT_EQ(mgr.keep_grelax[0], 1);
   ASSERT_EQ(mgr.keep_csolver, 1);

   int keep_f = -1, keep_g = -1, keep_c = -1;
   hypredrv_MGRCountKeepFlags(&mgr, &keep_f, &keep_g, &keep_c);
   ASSERT_EQ(keep_f, 1);
   ASSERT_EQ(keep_g, 1);
   ASSERT_EQ(keep_c, 1);

   hypredrv_MGRSelectCachedSolversToKeep(&mgr, NULL, NULL, 2);
   ASSERT_EQ(mgr.keep_frelax[0], 0);
   ASSERT_EQ(mgr.keep_grelax[0], 0);
   ASSERT_EQ(mgr.keep_csolver, 0);
#endif
}

#if HYPRE_CHECK_MIN_VERSION(23100, 9)
static void
test_MGRRefreshComponentsForSetup_rebuilds_fsai_handles(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22500, 0)
   return;
#else
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   args.mgr.num_levels                 = 2;
   args.mgr.level[0].f_dofs.size       = 1;
   args.mgr.level[0].f_dofs.data[0]    = 0;
   args.mgr.level[0].f_relaxation.type = 33;
   args.mgr.level[0].g_relaxation.type = 33;
   args.mgr.coarsest_level.type        = 33;
   hypredrv_FSAISetDefaultArgs(&args.mgr.level[0].f_relaxation.fsai);
   hypredrv_FSAISetDefaultArgs(&args.mgr.level[0].g_relaxation.fsai);
   hypredrv_FSAISetDefaultArgs(&args.mgr.coarsest_level.fsai);
   args.mgr.level[0].f_relaxation.fsai.max_iter = 1;
   args.mgr.level[0].g_relaxation.fsai.max_iter = 1;
   args.mgr.coarsest_level.fsai.max_iter        = 1;

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   ASSERT_NOT_NULL(args.mgr.frelax[0]);
   ASSERT_NOT_NULL(args.mgr.grelax[0]);
   ASSERT_NOT_NULL(args.mgr.csolver);

#if HYPRE_CHECK_MIN_VERSION(30100, 50)
   HYPRE_Solver old_frelax = args.mgr.frelax[0];
   HYPRE_Solver old_grelax = args.mgr.grelax[0];
   HYPRE_Solver old_coarse = args.mgr.csolver;

   hypre_SolverSetIsSetup((hypre_Solver *)old_frelax);
   hypre_SolverSetIsSetup((hypre_Solver *)old_grelax);
   hypre_SolverSetIsSetup((hypre_Solver *)old_coarse);

   precon_test_set_static_mgr_component_reuse(&args.mgr.level[0].f_relaxation.reuse, 1);
   precon_test_set_static_mgr_component_reuse(&args.mgr.level[0].g_relaxation.reuse, 1);
   precon_test_set_static_mgr_component_reuse(&args.mgr.coarsest_level.reuse, 1);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRRefreshComponentsForSetup(&args.mgr, precon->main, NULL, NULL, 1);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE(args.mgr.frelax[0] == old_frelax);
   ASSERT_TRUE(args.mgr.grelax[0] == old_grelax);
   ASSERT_TRUE(args.mgr.csolver == old_coarse);
   ASSERT_TRUE(hypre_SolverSetupReuseRequested((hypre_Solver *)args.mgr.frelax[0]));
   ASSERT_TRUE(hypre_SolverSetupReuseRequested((hypre_Solver *)args.mgr.grelax[0]));
   ASSERT_TRUE(hypre_SolverSetupReuseRequested((hypre_Solver *)args.mgr.csolver));
#endif

   precon_test_set_static_mgr_component_reuse(&args.mgr.level[0].f_relaxation.reuse, 0);
   precon_test_set_static_mgr_component_reuse(&args.mgr.level[0].g_relaxation.reuse, 0);
   precon_test_set_static_mgr_component_reuse(&args.mgr.coarsest_level.reuse, 0);

   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRRefreshComponentsForSetup(&args.mgr, precon->main, NULL, NULL, 1);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(args.mgr.frelax[0]);
   ASSERT_NOT_NULL(args.mgr.grelax[0]);
   ASSERT_NOT_NULL(args.mgr.csolver);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
#endif
}
#endif

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
static void
test_PreconSetup_failed_mgr_preserves_native_ownership(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   precon_args args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels                         = 2;
   args.mgr.level[0].f_dofs.size               = 1;
   args.mgr.level[0].f_dofs.data[0]            = 0;
   args.mgr.level[0].f_relaxation.type         = 2;
   args.mgr.level[0].f_relaxation.amg.max_iter = 1;

   const int labels[4] = {0, 1, 0, 1};
   IntArray *dofmap    = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 4, labels, &dofmap);
   HYPRE_IJMatrix A      = precon_test_ij_matrix_4x4();
   HYPRE_Precon   precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_SELF, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0,
                         NULL);
   ASSERT_NOT_NULL(precon);
   hypredrv_PreconSetup(precon, A);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   /* Repeated setup must remain safe behind the stable preconditioner adapter,
    * including old hypre releases that require a fresh native hierarchy. */
   hypredrv_PreconSetup(precon, A);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   /* Admission rejects an existing native error before re-entering MGR.
    * Teardown still owns the children installed by the preceding setup. */
   hypre_error_w_msg(HYPRE_ERROR_GENERIC, "Injected repeated MGR setup failure");
   hypredrv_PreconSetup(precon, A);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_HYPRE_INTERNAL);
   hypredrv_ErrorStateReset();
   HYPRE_ClearAllErrors();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);
   ASSERT_NULL(args.mgr.frelax[0]);
   ASSERT_NULL(args.mgr.csolver);
   HYPRE_IJMatrixDestroy(A);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconDestroy_mgr_frelax_amg_type2(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   args.mgr.num_levels                 = 2;
   args.mgr.level[0].f_dofs.size       = 1;
   args.mgr.level[0].f_dofs.data[0]    = 0;
   args.mgr.level[0].f_relaxation.type = 2;
   hypredrv_AMGSetDefaultArgs(&args.mgr.level[0].f_relaxation.amg);
   args.mgr.level[0].f_relaxation.amg.max_iter = 1;

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

#if HYPRE_CHECK_MIN_VERSION(23100, 8)
static void
test_PreconDestroy_mgr_grelax_krylov_nested(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   args.mgr.num_levels                 = 2;
   args.mgr.level[0].f_dofs.size       = 1;
   args.mgr.level[0].f_dofs.data[0]    = 0;
   args.mgr.level[0].f_relaxation.type = 7;

   args.mgr.level[0].g_relaxation.use_krylov = 1;
   args.mgr.level[0].g_relaxation.krylov =
      (NestedKrylov_args *)malloc(sizeof(NestedKrylov_args));
   ASSERT_NOT_NULL(args.mgr.level[0].g_relaxation.krylov);
   hypredrv_NestedKrylovSetDefaultArgs(args.mgr.level[0].g_relaxation.krylov);
   args.mgr.level[0].g_relaxation.krylov->is_set        = 1;
   args.mgr.level[0].g_relaxation.krylov->solver_method = SOLVER_GMRES;
   hypredrv_SolverArgsSetDefaultsForMethod(
      SOLVER_GMRES, &args.mgr.level[0].g_relaxation.krylov->solver);
   args.mgr.level[0].g_relaxation.krylov->solver.gmres.max_iter = 2;
   args.mgr.level[0].g_relaxation.krylov->has_precon            = 1;
   args.mgr.level[0].g_relaxation.krylov->precon_method         = PRECON_BOOMERAMG;
   hypredrv_PreconArgsSetDefaultsForMethod(
      PRECON_BOOMERAMG, &args.mgr.level[0].g_relaxation.krylov->precon);
   args.mgr.level[0].g_relaxation.krylov->precon.amg.max_iter = 1;

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
/* IntArray with only data/size (no unique / g_unique): exercises mgr.c plain-dofmap
 * branch */
static IntArray *
precon_test_intarray_plain_data_only(int n, const int *vals)
{
   IntArray *a = hypredrv_IntArrayCreate((size_t)n);
   memcpy(a->data, vals, (size_t)n * sizeof(int));
   return a;
}

static void
test_MGRCreate_matched_f_backsolve_validation(void)
{
#if !HYPREDRV_HAS_MGR_DEV_FEATURES
   return;
#else
   TEST_HYPRE_INIT();

   const int vals[2] = {0, 1};
   IntArray *dofmap = precon_test_intarray_plain_data_only(2, vals);

   /* Variant zero is the exact supported contract. The remaining variants
    * each violate one independent guard and must fail before publication. */
   for (int variant = 0; variant < 8; variant++)
   {
      MGR_args mgr;
      hypredrv_MGRSetDefaultArgs(&mgr);
      mgr.num_levels = 2;
      hypredrv_MGRSetDofmap(&mgr, dofmap);
      mgr.level[0].f_dofs.size = 1;
      mgr.level[0].f_dofs.data[0] = 0;
      mgr.level[0].prolongation_type = 2;
      mgr.level[0].restriction_type = 0;
      mgr.level[0].coarse_level_type = 0;
      mgr.level[0].matched_f_backsolve = 1;
      mgr.level[0].f_relaxation.type = 2;
      mgr.level[0].f_relaxation.num_sweeps = 1;
      mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 1;
      mgr.level[0].f_relaxation.amg.max_iter = 1;
      mgr.level[0].f_relaxation.amg.tolerance = 0.0;
      mgr.level[0].g_relaxation.type = -1;

      if (variant == 1)
      {
         mgr.cycle_smooth_pos = 3;
      }
      else if (variant == 2)
      {
         mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 0;
      }
      else if (variant == 3)
      {
         mgr.level[0].f_relaxation.amg.max_iter = 2;
      }
      else if (variant == 4)
      {
         mgr.level[0].matched_q = 1;
      }
      else if (variant == 5)
      {
         mgr.coarse_th = 1.0e-6;
      }
      else if (variant == 6)
      {
         mgr.level[0].g_relaxation.type = 7;
      }
      else if (variant == 7)
      {
         mgr.num_levels = 3;
         mgr.level[1].f_dofs.size = 1;
         mgr.level[1].f_dofs.data[0] = 1;
      }

      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      if (variant == 0)
      {
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_NOT_NULL(precon);
      }
      else
      {
         ASSERT_TRUE(hypredrv_ErrorCodeActive());
         ASSERT_NULL(precon);
      }

      if (precon)
      {
         HYPRE_MGRDestroy(precon);
      }
      hypredrv_MGRDestroyCachedSolvers(&mgr, precon != NULL);
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }

#if HYPREDRV_HAS_MGR_DEV_FEATURES
   /* Mode 2 additionally fixes the coarse direction to one managed AMG
    * application. Each nonzero variant violates one independent condition. */
   for (int variant = 0; variant < 6; variant++)
   {
      MGR_args mgr;
      hypredrv_MGRSetDefaultArgs(&mgr);
      mgr.num_levels = 2;
      hypredrv_MGRSetDofmap(&mgr, dofmap);
      mgr.level[0].f_dofs.size = 1;
      mgr.level[0].f_dofs.data[0] = 0;
      mgr.level[0].prolongation_type = 2;
      mgr.level[0].restriction_type = 0;
      mgr.level[0].coarse_level_type = 0;
      mgr.level[0].matched_f_backsolve = 2;
      mgr.level[0].f_relaxation.type = 2;
      mgr.level[0].f_relaxation.num_sweeps = 1;
      mgr.level[0].f_relaxation.symmetric_diagonal_scaling = 1;
      mgr.level[0].f_relaxation.amg.max_iter = 1;
      mgr.level[0].f_relaxation.amg.tolerance = 0.0;
      mgr.level[0].g_relaxation.type = -1;
      mgr.coarsest_level.type = 0;
      mgr.coarsest_level.amg.max_iter = 1;
      mgr.coarsest_level.amg.tolerance = 0.0;

      if (variant == 1)
      {
         mgr.coarsest_level.type = 32;
      }
      else if (variant == 2)
      {
         mgr.coarsest_level.amg.max_iter = 2;
      }
      else if (variant == 3)
      {
         mgr.coarsest_level.amg.tolerance = 1.0e-6;
      }
      else if (variant == 4)
      {
         mgr.coarsest_level.use_krylov = 1;
      }
      else if (variant == 5)
      {
         mgr.coarsest_level.reuse.present = 1;
      }

      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      if (variant == 0)
      {
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_NOT_NULL(precon);
      }
      else
      {
         ASSERT_TRUE(hypredrv_ErrorCodeActive());
         ASSERT_NULL(precon);
      }
      if (precon)
      {
         HYPRE_MGRDestroy(precon);
      }
      hypredrv_MGRDestroyCachedSolvers(&mgr, precon != NULL);
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }

   /* Flexible-outer detection must see mode 2 below a nested MGR too. */
   {
      MGR_args outer;
      MGR_args nested;
      hypredrv_MGRSetDefaultArgs(&outer);
      hypredrv_MGRSetDefaultArgs(&nested);
      outer.num_levels = 2;
      nested.num_levels = 2;
      ASSERT_FALSE(hypredrv_MGRHasMatchedSchurGMRES1(&outer));
      nested.level[0].matched_f_backsolve = 2;
      outer.level[0].f_relaxation.mgr = &nested;
      ASSERT_TRUE(hypredrv_MGRHasMatchedSchurGMRES1(&outer));
      outer.level[0].f_relaxation.mgr = NULL;
   }
#endif

   /* A selected configured level with no active F label compacts away and is
    * deliberately a no-op for that system. */
   {
      const int absent_vals[1] = {1};
      IntArray *absent_dofmap = precon_test_intarray_plain_data_only(1, absent_vals);
      MGR_args mgr;
      hypredrv_MGRSetDefaultArgs(&mgr);
      mgr.num_levels = 2;
      hypredrv_MGRSetDofmap(&mgr, absent_dofmap);
      mgr.level[0].f_dofs.size = 1;
      mgr.level[0].f_dofs.data[0] = 0;
      mgr.level[0].matched_f_backsolve = 1;

      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(precon);
      HYPRE_MGRDestroy(precon);
      hypredrv_MGRDestroyCachedSolvers(&mgr, 1);
      free(mgr.point_marker_data);
      hypredrv_IntArrayDestroy(&absent_dofmap);
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
#endif
}

static void
test_MGRCreate_matched_afsai_validation(void)
{
   TEST_HYPRE_INIT();

   const int vals[2] = {0, 1};
   IntArray *dofmap = precon_test_intarray_plain_data_only(2, vals);

   for (int variant = 0; variant < 3; variant++)
   {
      MGR_args mgr;
      hypredrv_MGRSetDefaultArgs(&mgr);
      mgr.num_levels = 2;
      mgr.pmax = variant == 1 ? 3 : 4;
      hypredrv_MGRSetDofmap(&mgr, dofmap);
      mgr.level[0].f_dofs.size = 1;
      mgr.level[0].f_dofs.data[0] = 0;
      mgr.level[0].prolongation_type = 2;
      mgr.level[0].restriction_type = 0;
      mgr.level[0].coarse_level_type = 0;
      mgr.level[0].matched_q = variant == 2 ? 3 : 2;
      mgr.level[0].f_relaxation.type = 7;
      mgr.level[0].f_relaxation.num_sweeps = 1;
      mgr.level[0].g_relaxation.type = -1;

      /* Leave polynomial-only sweeps at their default zero. */
      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      if (variant == 0)
      {
#if HYPREDRV_HAS_MGR_DEV_FEATURES && !defined(HYPRE_COMPLEX)
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_NOT_NULL(precon);
#else
         /* Older, device-only, or complex hypre builds must reject an active
          * afsai selection before calling an unavailable setter/mode. */
         ASSERT_TRUE(hypredrv_ErrorCodeActive());
         ASSERT_NULL(precon);
#endif
      }
      else
      {
         ASSERT_TRUE(hypredrv_ErrorCodeActive());
         ASSERT_NULL(precon);
      }
      if (precon)
      {
         HYPRE_MGRDestroy(precon);
      }
      hypredrv_MGRDestroyCachedSolvers(&mgr, precon != NULL);
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }

   /* A configured mode-2 level whose F label is absent compacts away before
    * feature and construction checks, and is intentionally a no-op even for a
    * hypre build that does not advertise matched aFSAI Q. */
   {
      const int absent_vals[1] = {1};
      IntArray *absent_dofmap = precon_test_intarray_plain_data_only(1, absent_vals);
      MGR_args mgr;
      hypredrv_MGRSetDefaultArgs(&mgr);
      mgr.num_levels = 2;
      hypredrv_MGRSetDofmap(&mgr, absent_dofmap);
      mgr.level[0].f_dofs.size = 1;
      mgr.level[0].f_dofs.data[0] = 0;
      mgr.level[0].matched_q = 2;

      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(precon);
      HYPRE_MGRDestroy(precon);
      hypredrv_MGRDestroyCachedSolvers(&mgr, 1);
      free(mgr.point_marker_data);
      hypredrv_IntArrayDestroy(&absent_dofmap);
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_missing_dofmap(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = 1;
   mgr.dofmap     = NULL;

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);

   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_plain_dofmap_data_only_branch(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = 1;

   const int vals[3] = {0, 1, 2};
   IntArray *dofmap  = precon_test_intarray_plain_data_only(3, vals);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   if (mgr.point_marker_data)
   {
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }
   if (mgr.csolver)
   {
      HYPRE_BoomerAMGDestroy(mgr.csolver);
      mgr.csolver = NULL;
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_unique_data_dofmap_branch(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = 1;

   IntArray *dofmap       = hypredrv_IntArrayCreate(3);
   dofmap->data[0]        = 0;
   dofmap->data[1]        = 1;
   dofmap->data[2]        = 2;
   dofmap->unique_size    = 3;
   dofmap->unique_data    = (int *)malloc(3U * sizeof(int));
   dofmap->unique_data[0] = 0;
   dofmap->unique_data[1] = 1;
   dofmap->unique_data[2] = 2;

   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   if (mgr.point_marker_data)
   {
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }
   if (mgr.csolver)
   {
      HYPRE_BoomerAMGDestroy(mgr.csolver);
      mgr.csolver = NULL;
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_g_unique_unsorted_dense_fallback(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = 1;

   IntArray *dofmap      = hypredrv_IntArrayCreate(3);
   dofmap->data[0]       = 0;
   dofmap->data[1]       = 1;
   dofmap->data[2]       = 2;
   dofmap->g_unique_size = 3;
   dofmap->g_unique_data = (int *)malloc(3U * sizeof(int));
   ASSERT_NOT_NULL(dofmap->g_unique_data);
   /* Not strictly increasing -> first branch clears labels -> dense g_unique_size path */
   dofmap->g_unique_data[0] = 0;
   dofmap->g_unique_data[1] = 2;
   dofmap->g_unique_data[2] = 1;

   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   if (mgr.point_marker_data)
   {
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }
   if (mgr.csolver)
   {
      HYPRE_BoomerAMGDestroy(mgr.csolver);
      mgr.csolver = NULL;
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_prefers_local_dof_labels_over_dense_global_fallback(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels                 = 2;
   mgr.level[0].f_dofs.size       = 1;
   mgr.level[0].f_dofs.data[0]    = 3;
   mgr.level[0].f_relaxation.type = 7;

   IntArray *dofmap = hypredrv_IntArrayCreate(4);
   ASSERT_NOT_NULL(dofmap);
   dofmap->data[0] = 0;
   dofmap->data[1] = 3;
   dofmap->data[2] = 3;
   dofmap->data[3] = 0;
   /* Simulate distributed metadata that only reports a coarse global count.
    * MGRCreate should prefer the explicit local labels over this dense fallback. */
   dofmap->g_unique_size = 2;

   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   if (mgr.point_marker_data)
   {
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }
   if (mgr.csolver)
   {
      HYPRE_BoomerAMGDestroy(mgr.csolver);
      mgr.csolver = NULL;
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_compact_global_labels_ignore_missing_f_dofs(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels                 = 2;
   mgr.level[0].f_dofs.size       = 1;
   mgr.level[0].f_dofs.data[0]    = 3;
   mgr.level[0].f_relaxation.type = 7;

   IntArray *dofmap = hypredrv_IntArrayCreate(0);
   ASSERT_NOT_NULL(dofmap);
   dofmap->g_unique_size = 3;

   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   if (mgr.point_marker_data)
   {
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }
   if (mgr.csolver)
   {
      HYPRE_BoomerAMGDestroy(mgr.csolver);
      mgr.csolver = NULL;
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_global_unique_metadata_ignore_missing_f_dofs(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels                 = 2;
   mgr.level[0].f_dofs.size       = 1;
   mgr.level[0].f_dofs.data[0]    = 3;
   mgr.level[0].f_relaxation.type = 7;

   IntArray *dofmap = hypredrv_IntArrayCreate(6);
   ASSERT_NOT_NULL(dofmap);
   dofmap->data[0]       = 0;
   dofmap->data[1]       = 1;
   dofmap->data[2]       = 2;
   dofmap->data[3]       = 0;
   dofmap->data[4]       = 1;
   dofmap->data[5]       = 2;
   dofmap->g_unique_size = 3;

   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   if (mgr.point_marker_data)
   {
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }
   if (mgr.csolver)
   {
      HYPRE_BoomerAMGDestroy(mgr.csolver);
      mgr.csolver = NULL;
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_dense_remap_sparse_labels(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels                 = 2;
   mgr.level[0].f_dofs.size       = 1;
   mgr.level[0].f_dofs.data[0]    = 0;
   mgr.level[0].f_relaxation.type = 7;

   const int vals[4] = {0, 3, 3, 0};
   IntArray *dofmap  = precon_test_intarray_plain_data_only(4, vals);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   if (mgr.point_marker_data)
   {
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }
   if (mgr.csolver)
   {
      HYPRE_BoomerAMGDestroy(mgr.csolver);
      mgr.csolver = NULL;
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_f_dofs_out_of_range(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels                 = 2;
   mgr.level[0].f_dofs.size       = 1;
   mgr.level[0].f_dofs.data[0]    = 9;
   mgr.level[0].f_relaxation.type = 7;

   const int vals[3] = {0, 1, 2};
   IntArray *dofmap  = precon_test_intarray_plain_data_only(3, vals);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_f_dofs_label_not_in_dofmap_is_ignored(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels                 = 2;
   mgr.level[0].f_dofs.size       = 1;
   mgr.level[0].f_dofs.data[0]    = 1;
   mgr.level[0].f_relaxation.type = 7;

   const int vals[4] = {0, 2, 2, 0};
   IntArray *dofmap  = precon_test_intarray_plain_data_only(4, vals);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(precon);
   HYPRE_MGRDestroy(precon);
   if (mgr.point_marker_data)
   {
      free(mgr.point_marker_data);
      mgr.point_marker_data = NULL;
   }
   if (mgr.csolver)
   {
      HYPRE_BoomerAMGDestroy(mgr.csolver);
      mgr.csolver = NULL;
   }

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_f_dofs_duplicate_label(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels                 = 2;
   mgr.level[0].f_dofs.size       = 2;
   mgr.level[0].f_dofs.data[0]    = 0;
   mgr.level[0].f_dofs.data[1]    = 0;
   mgr.level[0].f_relaxation.type = 7;

   const int vals[3] = {0, 1, 2};
   IntArray *dofmap  = precon_test_intarray_plain_data_only(3, vals);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_empty_dofmap(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = 1;

   IntArray *dofmap = hypredrv_IntArrayCreate(0);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_MGRCreate_dofmap_negative_label(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   MGR_args mgr;
   hypredrv_MGRSetDefaultArgs(&mgr);
   mgr.num_levels = 1;

   const int v      = -1;
   IntArray *dofmap = precon_test_intarray_plain_data_only(1, &v);
   hypredrv_MGRSetDofmap(&mgr, dofmap);

   HYPRE_Solver precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(precon);

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

#if HYPRE_CHECK_MIN_VERSION(30100, 5)
static void
test_MGRCreate_nested_mgr_validation_errors(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   /* Nested MGR F-relaxation only supported at outer level 0 */
   {
      MGR_args mgr;
      hypredrv_MGRSetDefaultArgs(&mgr);
      mgr.num_levels = 3;

      IntArray *dofmap = NULL;
      const int map[3] = {0, 1, 2};
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
      ASSERT_NOT_NULL(dofmap);
      hypredrv_MGRSetDofmap(&mgr, dofmap);

      mgr.level[0].f_dofs.size       = 1;
      mgr.level[0].f_dofs.data[0]    = 0;
      mgr.level[0].f_relaxation.type = 7;

      mgr.level[1].f_dofs.size       = 1;
      mgr.level[1].f_dofs.data[0]    = 1;
      mgr.level[1].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      MGR_args *inner                = (MGR_args *)malloc(sizeof(MGR_args));
      ASSERT_NOT_NULL(inner);
      hypredrv_MGRSetDefaultArgs(inner);
      inner->num_levels             = 1;
      mgr.level[1].f_relaxation.mgr = inner;

      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(precon);

      free(inner);
      hypredrv_IntArrayDestroy(&dofmap);
   }

   /* Missing nested mgr: block */
   {
      MGR_args mgr;
      hypredrv_MGRSetDefaultArgs(&mgr);
      mgr.num_levels = 2;

      IntArray *dofmap = NULL;
      const int map[3] = {0, 1, 2};
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
      ASSERT_NOT_NULL(dofmap);
      hypredrv_MGRSetDofmap(&mgr, dofmap);

      mgr.level[0].f_dofs.size       = 1;
      mgr.level[0].f_dofs.data[0]    = 0;
      mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      mgr.level[0].f_relaxation.mgr  = NULL;

      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(precon);

      hypredrv_IntArrayDestroy(&dofmap);
   }

   /* Empty parent f_dofs leaves the outer level inactive, so nested projection
    * validation is not reached. Keep this case as a no-op regression check. */
   {
      MGR_args mgr;
      hypredrv_MGRSetDefaultArgs(&mgr);
      mgr.num_levels = 2;

      IntArray *dofmap = NULL;
      const int map[3] = {0, 1, 2};
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
      ASSERT_NOT_NULL(dofmap);
      hypredrv_MGRSetDofmap(&mgr, dofmap);

      mgr.level[0].f_dofs.size       = 0;
      mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      MGR_args *inner                = (MGR_args *)malloc(sizeof(MGR_args));
      ASSERT_NOT_NULL(inner);
      hypredrv_MGRSetDefaultArgs(inner);
      inner->num_levels             = 1;
      mgr.level[0].f_relaxation.mgr = inner;

      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      if (precon)
      {
         HYPRE_MGRDestroy(precon);
      }
      if (mgr.point_marker_data)
      {
         free(mgr.point_marker_data);
         mgr.point_marker_data = NULL;
      }
      if (mgr.csolver)
      {
         HYPRE_BoomerAMGDestroy(mgr.csolver);
         mgr.csolver      = NULL;
         mgr.csolver_type = -1;
      }

      free(inner);
      hypredrv_IntArrayDestroy(&dofmap);
   }

   /* A parent f_dofs label that is absent from the dofmap leaves the level
    * inactive before nested projection validation runs. Keep this as a no-op
    * regression check. */
   {
      MGR_args mgr;
      hypredrv_MGRSetDefaultArgs(&mgr);
      mgr.num_levels = 2;

      const int vals[4] = {0, 2, 2, 0};
      IntArray *dofmap  = precon_test_intarray_plain_data_only(4, vals);
      hypredrv_MGRSetDofmap(&mgr, dofmap);

      mgr.level[0].f_dofs.size       = 1;
      mgr.level[0].f_dofs.data[0]    = 1;
      mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      MGR_args *inner                = (MGR_args *)malloc(sizeof(MGR_args));
      ASSERT_NOT_NULL(inner);
      hypredrv_MGRSetDefaultArgs(inner);
      inner->num_levels             = 1;
      mgr.level[0].f_relaxation.mgr = inner;

      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      if (precon)
      {
         HYPRE_MGRDestroy(precon);
      }
      if (mgr.point_marker_data)
      {
         free(mgr.point_marker_data);
         mgr.point_marker_data = NULL;
      }
      if (mgr.csolver)
      {
         HYPRE_BoomerAMGDestroy(mgr.csolver);
         mgr.csolver      = NULL;
         mgr.csolver_type = -1;
      }

      free(inner);
      hypredrv_IntArrayDestroy(&dofmap);
   }

   /* Nested projection: duplicate parent f_dofs labels */
   {
      MGR_args mgr;
      hypredrv_MGRSetDefaultArgs(&mgr);
      mgr.num_levels = 2;

      IntArray *dofmap = NULL;
      const int map[3] = {0, 1, 2};
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
      ASSERT_NOT_NULL(dofmap);
      hypredrv_MGRSetDofmap(&mgr, dofmap);

      mgr.level[0].f_dofs.size       = 2;
      mgr.level[0].f_dofs.data[0]    = 0;
      mgr.level[0].f_dofs.data[1]    = 0;
      mgr.level[0].f_relaxation.type = MGR_FRLX_TYPE_NESTED_MGR;
      MGR_args *inner                = (MGR_args *)malloc(sizeof(MGR_args));
      ASSERT_NOT_NULL(inner);
      hypredrv_MGRSetDefaultArgs(inner);
      inner->num_levels             = 1;
      mgr.level[0].f_relaxation.mgr = inner;

      HYPRE_Solver precon = NULL;
      hypredrv_ErrorCodeResetAll();
      hypredrv_MGRCreate(MPI_COMM_WORLD, &mgr, &precon, NULL, 0);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(precon);

      free(inner);
      hypredrv_IntArrayDestroy(&dofmap);
   }

   TEST_HYPRE_FINALIZE();
}
#endif /* HYPRE_CHECK_MIN_VERSION(30100, 5) */

static void
test_PreconCreate_mgr_with_near_null_vector(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);
   args.mgr.num_levels = 1;

   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   HYPRE_IJVector vec_nn = create_test_ijvector_1x1(1.0);

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, vec_nn, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   HYPRE_IJVectorDestroy(vec_nn);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif /* HYPRE_CHECK_MIN_VERSION(21900, 0) */

#if HYPRE_CHECK_MIN_VERSION(23100, 9)
static void
test_PreconDestroy_mgr_frelax_krylov_nested(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);
   static const HYPRE_Complex values[6][3] = {
      {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
      {1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {3.0, 0.0, 0.0},
   };
   HYPRE_IJVector vec_nn = precon_test_ij_multivector(3, 6, &values[0][0]);

   args.mgr.num_levels                 = 2;
   args.mgr.level[0].f_dofs.size       = 1;
   args.mgr.level[0].f_dofs.data[0]    = 0;
   args.mgr.level[0].f_relaxation.type = 7;

   args.mgr.level[0].f_relaxation.use_krylov = 1;
   args.mgr.level[0].f_relaxation.krylov =
      (NestedKrylov_args *)malloc(sizeof(NestedKrylov_args));
   ASSERT_NOT_NULL(args.mgr.level[0].f_relaxation.krylov);
   hypredrv_NestedKrylovSetDefaultArgs(args.mgr.level[0].f_relaxation.krylov);
   args.mgr.level[0].f_relaxation.krylov->is_set        = 1;
   args.mgr.level[0].f_relaxation.krylov->solver_method = SOLVER_GMRES;
   hypredrv_SolverArgsSetDefaultsForMethod(
      SOLVER_GMRES, &args.mgr.level[0].f_relaxation.krylov->solver);
   args.mgr.level[0].f_relaxation.krylov->solver.gmres.max_iter = 2;
   args.mgr.level[0].f_relaxation.krylov->has_precon            = 1;
   args.mgr.level[0].f_relaxation.krylov->precon_method         = PRECON_BOOMERAMG;
   hypredrv_PreconArgsSetDefaultsForMethod(
      PRECON_BOOMERAMG, &args.mgr.level[0].f_relaxation.krylov->precon);
   args.mgr.level[0].f_relaxation.krylov->precon.amg.max_iter          = 1;
   args.mgr.level[0].f_relaxation.krylov->precon.amg.coarsening.nodal = 1;

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, vec_nn, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);
   AMG_args *amg = &args.mgr.level[0].f_relaxation.krylov->precon.amg;
   ASSERT_EQ(amg->num_rbms, 3);
   HYPRE_ParVector projected_rbms[3] = {amg->rbms[0], amg->rbms[1], amg->rbms[2]};

   hypredrv_MGRRefreshComponentsForSetup(&args.mgr, precon->main, NULL, NULL, 1);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(amg->num_rbms, 3);
   for (int i = 0; i < 3; i++)
   {
      ASSERT_TRUE(amg->rbms[i] == projected_rbms[i]);
   }

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   hypredrv_MGRDestroyNestedSolverArgs(&args.mgr);
   HYPRE_IJVectorDestroy(vec_nn);
   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

#if HYPRE_CHECK_MIN_VERSION(23200, 14)
static void
test_PreconDestroy_mgr_frelax_ilu_type32(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   args.mgr.num_levels                 = 2;
   args.mgr.level[0].f_dofs.size       = 1;
   args.mgr.level[0].f_dofs.data[0]    = 0;
   args.mgr.level[0].f_relaxation.type = 32;
   hypredrv_ILUSetDefaultArgs(&args.mgr.level[0].f_relaxation.ilu);
   args.mgr.level[0].f_relaxation.ilu.max_iter = 1;

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

#if defined(HYPRE_USING_DSUPERLU) && HYPRE_CHECK_MIN_VERSION(23100, 9)
static void
test_PreconDestroy_mgr_frelax_spdirect_type29(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   args.mgr.num_levels                 = 2;
   args.mgr.level[0].f_dofs.size       = 1;
   args.mgr.level[0].f_dofs.data[0]    = 0;
   args.mgr.level[0].f_relaxation.type = 29;

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

#if HYPRE_CHECK_MIN_VERSION(23100, 8)
static void
test_PreconDestroy_mgr_grelax_amg_type20(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   args.mgr.num_levels                 = 2;
   args.mgr.level[0].f_dofs.size       = 1;
   args.mgr.level[0].f_dofs.data[0]    = 0;
   args.mgr.level[0].f_relaxation.type = 7;
   args.mgr.level[0].g_relaxation.type = 20;
   hypredrv_AMGSetDefaultArgs(&args.mgr.level[0].g_relaxation.amg);
   args.mgr.level[0].g_relaxation.amg.max_iter = 1;

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(1.0);
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);
   HYPRE_IJMatrixDestroy(mat);

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}

static void
test_PreconDestroy_mgr_grelax_ilu_type16(void)
{
#if !HYPRE_CHECK_MIN_VERSION(22100, 0)
   return;
#endif
   TEST_HYPRE_INIT();

   precon_args args;
   hypredrv_PreconSetDefaultArgs(&args);
   hypredrv_MGRSetDefaultArgs(&args.mgr);

   IntArray *dofmap = NULL;
   const int map[3] = {0, 1, 2};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 3, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   args.mgr.num_levels                 = 2;
   args.mgr.level[0].f_dofs.size       = 1;
   args.mgr.level[0].f_dofs.data[0]    = 0;
   args.mgr.level[0].f_relaxation.type = 7;
   args.mgr.level[0].g_relaxation.type = 16;
   hypredrv_ILUSetDefaultArgs(&args.mgr.level[0].g_relaxation.ilu);
   args.mgr.level[0].g_relaxation.ilu.max_iter = 1;

   HYPRE_Precon precon = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconCreate(MPI_COMM_WORLD, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(1.0);
   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconSetup(precon, mat);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_PreconDestroy(&precon, NULL, 0);
   ASSERT_NULL(precon);
   HYPRE_IJMatrixDestroy(mat);

   hypredrv_IntArrayDestroy(&dofmap);
   TEST_HYPRE_FINALIZE();
}
#endif

static void
test_hypredrv_ILUSetArgsFromYAML_all_fields(void)
{
   static const struct
   {
      const char *key;
      const char *value;
   } updates[] = {
      {.key = "max_iter", .value = "3"},
      {.key = "print_level", .value = "2"},
      {.key = "type", .value = "1"},
      {.key = "fill_level", .value = "2"},
      {.key = "reordering", .value = "1"},
      {.key = "tri_solve", .value = "0"},
      {.key = "lower_jac_iters", .value = "3"},
      {.key = "upper_jac_iters", .value = "4"},
      {.key = "max_row_nnz", .value = "300"},
      {.key = "schur_max_iter", .value = "5"},
      {.key = "droptol", .value = "1.0e-3"},
      {.key = "nsh_droptol", .value = "1.0e-4"},
      {.key = "tolerance", .value = "1.0e-5"},
   };

   ILU_args args;
   hypredrv_ILUSetDefaultArgs(&args);

   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node   = hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0);
      YAMLnode  method = {.children = node};
      hypredrv_ILUSetArgsFromYAML(&args, &method);
      ASSERT_EQ(node->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(node);
   }

   ASSERT_EQ(args.max_iter, 3);
   ASSERT_EQ(args.print_level, 2);
   ASSERT_EQ(args.type, 1);
   ASSERT_EQ(args.fill_level, 2);
   ASSERT_EQ(args.reordering, 1);
   ASSERT_EQ(args.tri_solve, 0);
   ASSERT_EQ(args.lower_jac_iters, 3);
   ASSERT_EQ(args.upper_jac_iters, 4);
   ASSERT_EQ(args.max_row_nnz, 300);
   ASSERT_EQ(args.schur_max_iter, 5);
   ASSERT_EQ_DOUBLE(args.droptol, 1.0e-3, 1e-12);
   ASSERT_EQ_DOUBLE(args.nsh_droptol, 1.0e-4, 1e-12);
   ASSERT_EQ_DOUBLE(args.tolerance, 1.0e-5, 1e-12);
}

static void
test_hypredrv_ILUSetArgsFromYAML_unknown_key(void)
{
   ILU_args args;
   hypredrv_ILUSetDefaultArgs(&args);
   int original_max_iter = args.max_iter;

   YAMLnode *unknown_node = hypredrv_YAMLnodeCreate("unknown_key", "value", 0);
   hypredrv_ErrorCodeResetAll();
   YAMLnode method = {.children = unknown_node};
   hypredrv_ILUSetArgsFromYAML(&args, &method);

   /* Rejected fields preserve existing arguments. */
   ASSERT_EQ(unknown_node->valid, YAML_NODE_INVALID_KEY);
   ASSERT_EQ(args.max_iter, original_max_iter);
   hypredrv_YAMLnodeDestroy(unknown_node);
}

static void
test_hypredrv_ILUGetValidValues_type(void)
{
   StrIntMapArray map = hypredrv_ILUGetValidValues("type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "bj-iluk", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "bj-ilut", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "gmres-iluk", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "rap-mod-ilu0", NULL));
   ASSERT_MAP_VALUE(map, "bj-iluk", 0);
   ASSERT_MAP_VALUE(map, "bj-ilut", 1);
   ASSERT_MAP_VALUE(map, "gmres-iluk", 10);
   ASSERT_MAP_VALUE(map, "rap-mod-ilu0", 50);
}

static void
test_hypredrv_ILUGetValidValues_unknown_key(void)
{
   StrIntMapArray map = hypredrv_ILUGetValidValues("unknown_key");
   ASSERT_EQ(map.size, 0);
}

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
static void
test_hypredrv_ILUCreate_hits_schur_and_nsh_branches(void)
{
   ILU_args     args;
   HYPRE_Solver precon = NULL;

   hypredrv_ILUSetDefaultArgs(&args);
   /* nsh-ilut (21): Schur coarse solve + NSH drop threshold paths in hypredrv_ILUCreate
    */
   args.type = 21;

   hypredrv_ErrorCodeResetAll();
   hypredrv_ILUCreate(&args, &precon);
   ASSERT_NOT_NULL(precon);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_ILUDestroy(precon);
}
#endif

static void
test_hypredrv_FSAISetArgsFromYAML_all_fields(void)
{
   static const struct
   {
      const char *key;
      const char *value;
   } updates[] = {
      {.key = "max_iter", .value = "2"},
      {.key = "print_level", .value = "1"},
      {.key = "algo_type", .value = "2"},
      {.key = "ls_type", .value = "2"},
      {.key = "max_steps", .value = "6"},
      {.key = "max_step_size", .value = "4"},
      {.key = "max_nnz_row", .value = "20"},
      {.key = "num_levels", .value = "2"},
      {.key = "eig_max_iters", .value = "6"},
      {.key = "threshold", .value = "1.0e-4"},
      {.key = "kap_tolerance", .value = "1.0e-4"},
      {.key = "tolerance", .value = "1.0e-6"},
   };

   FSAI_args args;
   hypredrv_FSAISetDefaultArgs(&args);

   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node   = hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0);
      YAMLnode  method = {.children = node};
      hypredrv_FSAISetArgsFromYAML(&args, &method);
      ASSERT_EQ(node->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(node);
   }

   ASSERT_EQ(args.max_iter, 2);
   ASSERT_EQ(args.print_level, 1);
   ASSERT_EQ(args.algo_type, 2);
   ASSERT_EQ(args.ls_type, 2);
   ASSERT_EQ(args.max_steps, 6);
   ASSERT_EQ(args.max_step_size, 4);
   ASSERT_EQ(args.max_nnz_row, 20);
   ASSERT_EQ(args.num_levels, 2);
   ASSERT_EQ(args.eig_max_iters, 6);
   ASSERT_EQ_DOUBLE(args.threshold, 1.0e-4, 1e-12);
   ASSERT_EQ_DOUBLE(args.kap_tolerance, 1.0e-4, 1e-12);
   ASSERT_EQ_DOUBLE(args.tolerance, 1.0e-6, 1e-12);
}

static void
test_hypredrv_FSAISetArgsFromYAML_unknown_key(void)
{
   FSAI_args args;
   hypredrv_FSAISetDefaultArgs(&args);
   int original_max_iter = args.max_iter;

   YAMLnode *unknown_node = hypredrv_YAMLnodeCreate("unknown_key", "value", 0);
   hypredrv_ErrorCodeResetAll();
   YAMLnode method = {.children = unknown_node};
   hypredrv_FSAISetArgsFromYAML(&args, &method);

   /* Rejected fields preserve existing arguments. */
   ASSERT_EQ(unknown_node->valid, YAML_NODE_INVALID_KEY);
   ASSERT_EQ(args.max_iter, original_max_iter);
   hypredrv_YAMLnodeDestroy(unknown_node);
}

static void
test_hypredrv_FSAIGetValidValues_algo_type(void)
{
   StrIntMapArray map = hypredrv_FSAIGetValidValues("algo_type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "bj-afsai", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "bj-afsai-omp", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "bj-sfsai", NULL));
   ASSERT_MAP_VALUE(map, "bj-afsai", 1);
   ASSERT_MAP_VALUE(map, "bj-afsai-omp", 2);
   ASSERT_MAP_VALUE(map, "bj-sfsai", 3);
}

static void
test_hypredrv_FSAIGetValidValues_unknown_key(void)
{
   StrIntMapArray map = hypredrv_FSAIGetValidValues("unknown_key");
   ASSERT_EQ(map.size, 0);
}

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
static void
test_hypredrv_SchwarzSetDefaultArgs(void)
{
   Schwarz_args args;
   hypredrv_SchwarzSetDefaultArgs(&args);

   ASSERT_EQ(args.variant, 10);
   ASSERT_EQ(args.overlap, 1);
   ASSERT_EQ(args.local_solver_type, 0);
   ASSERT_EQ(args.iluk_level_of_fill, 0);
   ASSERT_EQ(args.max_iter, 1);
   ASSERT_EQ_DOUBLE(args.tolerance, 0.0, 1e-12);
}

static void
test_hypredrv_SchwarzSetArgsFromYAML_all_fields(void)
{
   static const struct
   {
      const char *key;
      const char *value;
   } updates[] = {
      {.key = "variant", .value = "20"},
      {.key = "overlap", .value = "2"},
      {.key = "domain_type", .value = "1"},
      {.key = "num_functions", .value = "3"},
      {.key = "use_nonsymm", .value = "1"},
      {.key = "local_solver_type", .value = "1"},
      {.key = "iluk_level_of_fill", .value = "2"},
      {.key = "ilut_max_nnz_row", .value = "500"},
      {.key = "max_iter", .value = "2"},
      {.key = "print_level", .value = "1"},
      {.key = "logging", .value = "1"},
      {.key = "relax_weight", .value = "0.75"},
      {.key = "ilut_droptol", .value = "1.0e-3"},
      {.key = "tolerance", .value = "1.0e-8"},
   };

   Schwarz_args args;
   hypredrv_SchwarzSetDefaultArgs(&args);

   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node   = hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0);
      YAMLnode  method = {.children = node};
      hypredrv_SchwarzSetArgsFromYAML(&args, &method);
      ASSERT_EQ(node->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(node);
   }

   ASSERT_EQ(args.variant, 20);
   ASSERT_EQ(args.overlap, 2);
   ASSERT_EQ(args.domain_type, 1);
   ASSERT_EQ(args.num_functions, 3);
   ASSERT_EQ(args.use_nonsymm, 1);
   ASSERT_EQ(args.local_solver_type, 1);
   ASSERT_EQ(args.iluk_level_of_fill, 2);
   ASSERT_EQ(args.ilut_max_nnz_row, 500);
   ASSERT_EQ(args.max_iter, 2);
   ASSERT_EQ(args.print_level, 1);
   ASSERT_EQ(args.logging, 1);
   ASSERT_EQ_DOUBLE(args.relax_weight, 0.75, 1e-12);
   ASSERT_EQ_DOUBLE(args.ilut_droptol, 1.0e-3, 1e-12);
   ASSERT_EQ_DOUBLE(args.tolerance, 1.0e-8, 1e-12);
}

static void
test_hypredrv_SchwarzGetValidValues(void)
{
   StrIntMapArray variants = hypredrv_SchwarzGetValidValues("variant");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(variants, "ras-iluk", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(variants, "as-amg", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(variants, "ras-spdirect", NULL));
   ASSERT_MAP_VALUE(variants, "ras-iluk", 10);
   ASSERT_MAP_VALUE(variants, "as-amg", 31);
   ASSERT_MAP_VALUE(variants, "ras-spdirect", 40);

   StrIntMapArray local_solvers = hypredrv_SchwarzGetValidValues("local_solver_type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(local_solvers, "iluk", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(local_solvers, "ilut", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(local_solvers, "amg", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(local_solvers, "spdirect", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(local_solvers, "superlu", NULL));
   ASSERT_MAP_VALUE(local_solvers, "iluk", 0);
   ASSERT_MAP_VALUE(local_solvers, "ilut", 1);
   ASSERT_MAP_VALUE(local_solvers, "amg", 2);
   ASSERT_MAP_VALUE(local_solvers, "spdirect", 3);
   ASSERT_MAP_VALUE(local_solvers, "superlu", 3);

   StrIntMapArray unknown = hypredrv_SchwarzGetValidValues("unknown_key");
   ASSERT_EQ(unknown.size, 0);
}
#endif

/* AMG argument tests (merged from test_amg_args.c) */
static void
test_hypredrv_AMGSetArgsFromYAML_all_fields(void)
{
   AMG_args args;
   hypredrv_AMGSetDefaultArgs(&args);

   static const struct
   {
      const char *key;
      const char *value;
   } updates[] = {
      {.key = "max_iter", .value = "5"},
      {.key = "print_level", .value = "2"},
      {.key = "tolerance", .value = "1.0e-6"},
   };

   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node   = hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0);
      YAMLnode  method = {.children = node};
      hypredrv_AMGSetArgsFromYAML(&args, &method);
      ASSERT_EQ(node->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(node);
   }

   ASSERT_EQ(args.max_iter, 5);
   ASSERT_EQ(args.print_level, 2);
   ASSERT_EQ_DOUBLE(args.tolerance, 1.0e-6, 1e-12);
}

static void
test_hypredrv_AMGSetArgsFromYAML_unknown_key(void)
{
   AMG_args args;
   hypredrv_AMGSetDefaultArgs(&args);
   int original_max_iter = args.max_iter;

   YAMLnode *unknown_node = hypredrv_YAMLnodeCreate("unknown_key", "value", 0);
   hypredrv_ErrorCodeResetAll();
   YAMLnode method = {.children = unknown_node};
   hypredrv_AMGSetArgsFromYAML(&args, &method);

   /* Unknown fields are rejected before assignment. */
   ASSERT_EQ(unknown_node->valid, YAML_NODE_INVALID_KEY);
   /* Verify args weren't modified */
   ASSERT_EQ(args.max_iter, original_max_iter);
   hypredrv_YAMLnodeDestroy(unknown_node);
}

static void
test_hypredrv_AMGintGetValidValues_prolongation_type(void)
{
   StrIntMapArray map = hypredrv_AMGintGetValidValues("prolongation_type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "mod_classical", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "extended+i", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "one_point", NULL));
   ASSERT_MAP_VALUE(map, "mod_classical", 0);
   ASSERT_MAP_VALUE(map, "extended+i", 6);
   ASSERT_MAP_VALUE(map, "one_point", 100);
}

static void
test_hypredrv_AMGintGetValidValues_restriction_type(void)
{
   StrIntMapArray map = hypredrv_AMGintGetValidValues("restriction_type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "p_transpose", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "air_1", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "air_1.5", NULL));
   ASSERT_MAP_VALUE(map, "p_transpose", 0);
   ASSERT_MAP_VALUE(map, "air_1", 1);
   ASSERT_MAP_VALUE(map, "air_1.5", 15);
}

static void
test_hypredrv_AMGrlxGetValidValues_points(void)
{
   StrIntMapArray map = hypredrv_AMGrlxGetValidValues("points");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "all", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "air", NULL));
   ASSERT_MAP_VALUE(map, "all", 0);
   ASSERT_MAP_VALUE(map, "air", 1);

   StrIntMapArray down = hypredrv_AMGrlxGetValidValues("down_type");
   StrIntMapArray up   = hypredrv_AMGrlxGetValidValues("up_type");
   ASSERT_MAP_VALUE(down, "forward-solve", 10);
   ASSERT_MAP_VALUE(up, "forward-solve", 10);
}

static void
test_hypredrv_AMGintGetValidValues_unknown_key(void)
{
   StrIntMapArray map = hypredrv_AMGintGetValidValues("unknown_key");
   ASSERT_EQ(map.size, 0);
}

static void
test_hypredrv_AMGcsnGetValidValues_type(void)
{
   StrIntMapArray map = hypredrv_AMGcsnGetValidValues("type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "cljp", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "falgout", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "hmis", NULL));
   ASSERT_MAP_VALUE(map, "cljp", 0);
   ASSERT_MAP_VALUE(map, "falgout", 6);
   ASSERT_MAP_VALUE(map, "hmis", 10);
}

static void
test_hypredrv_AMGcsnGetValidValues_on_off_keys(void)
{
   StrIntMapArray map1 = hypredrv_AMGcsnGetValidValues("filter_functions");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map1, "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map1, "off", NULL));

   StrIntMapArray map2 = hypredrv_AMGcsnGetValidValues("nodal");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map2, "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map2, "off", NULL));

   StrIntMapArray map3 = hypredrv_AMGcsnGetValidValues("rap2");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map3, "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map3, "off", NULL));
}

static void
test_hypredrv_AMGcsnGetValidValues_unknown_key(void)
{
   StrIntMapArray map = hypredrv_AMGcsnGetValidValues("unknown_key");
   ASSERT_EQ(map.size, 0);
}

static void
test_hypredrv_AMGaggGetValidValues_prolongation_type(void)
{
   StrIntMapArray map = hypredrv_AMGaggGetValidValues("prolongation_type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "2_stage_extended+i", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "multipass", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "mm_extended+e", NULL));
   ASSERT_MAP_VALUE(map, "2_stage_extended+i", 1);
   ASSERT_MAP_VALUE(map, "multipass", 4);
   ASSERT_MAP_VALUE(map, "mm_extended+e", 7);
}

static void
test_hypredrv_AMGaggGetValidValues_unknown_key(void)
{
   StrIntMapArray map = hypredrv_AMGaggGetValidValues("unknown_key");
   ASSERT_EQ(map.size, 0);
}

static void
test_hypredrv_AMGrlxGetValidValues_down_type(void)
{
   StrIntMapArray map = hypredrv_AMGrlxGetValidValues("down_type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "jacobi_non_mv", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "chebyshev", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "l1sym-hgs", NULL));
   ASSERT_MAP_VALUE(map, "jacobi_non_mv", 0);
   ASSERT_MAP_VALUE(map, "chebyshev", 16);
   ASSERT_MAP_VALUE(map, "l1sym-hgs", 89);
}

static void
test_hypredrv_AMGrlxGetValidValues_up_type(void)
{
   StrIntMapArray map = hypredrv_AMGrlxGetValidValues("up_type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "backward-hgs", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "cg", NULL));
   ASSERT_MAP_VALUE(map, "backward-hgs", 4);
   ASSERT_MAP_VALUE(map, "cg", 15);
}

static void
test_hypredrv_AMGrlxGetValidValues_coarse_type(void)
{
   StrIntMapArray map = hypredrv_AMGrlxGetValidValues("coarse_type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "lu_piv", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "lu_inv", NULL));
   ASSERT_MAP_VALUE(map, "lu_piv", 99);
   ASSERT_MAP_VALUE(map, "lu_inv", 199);
}

static void
test_hypredrv_AMGrlxGetValidValues_unknown_key(void)
{
   StrIntMapArray map = hypredrv_AMGrlxGetValidValues("unknown_key");
   ASSERT_EQ(map.size, 0);
}

static void
test_hypredrv_AMGsmtGetValidValues_type(void)
{
   StrIntMapArray map = hypredrv_AMGsmtGetValidValues("type");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "fsai", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "ilu", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(map, "euclid", NULL));
   ASSERT_MAP_VALUE(map, "fsai", 4);
   ASSERT_MAP_VALUE(map, "ilu", 5);
   ASSERT_MAP_VALUE(map, "euclid", 9);
}

static void
test_hypredrv_AMGsmtGetValidValues_unknown_key(void)
{
   StrIntMapArray map = hypredrv_AMGsmtGetValidValues("unknown_key");
   ASSERT_EQ(map.size, 0);
}

static void
test_hypredrv_AMGintSetArgsFromYAML_all_fields(void)
{
   AMGint_args args;
   hypredrv_AMGintSetDefaultArgs(&args);

   static const struct
   {
      const char *key;
      const char *value;
   } updates[] = {
      {.key = "prolongation_type", .value = "8"},
      {.key = "restriction_type", .value = "1"},
      {.key = "max_nnz_row", .value = "6"},
      {.key = "trunc_factor", .value = "0.5"},
      {.key = "restrict_strong_th", .value = "0.1"},
      {.key = "restrict_filter_th", .value = "0.01"},
   };

   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node   = hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0);
      YAMLnode  method = {.children = node};
      hypredrv_AMGintSetArgsFromYAML(&args, &method);
      ASSERT_EQ(node->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(node);
   }

   ASSERT_EQ(args.prolongation_type, 8);
   ASSERT_EQ(args.restriction_type, 1);
   ASSERT_EQ(args.max_nnz_row, 6);
   ASSERT_EQ_DOUBLE(args.trunc_factor, 0.5, 1e-12);
   ASSERT_EQ_DOUBLE(args.restrict_strong_th, 0.1, 1e-12);
   ASSERT_EQ_DOUBLE(args.restrict_filter_th, 0.01, 1e-12);
}

static void
test_hypredrv_AMGrlxSetArgsFromYAML_all_fields(void)
{
   AMGrlx_args args;
   hypredrv_AMGrlxSetDefaultArgs(&args);

   /* Defaults of the fields not overwritten below */
   ASSERT_EQ(args.points, 0);

   static const struct
   {
      const char *key;
      const char *value;
   } updates[] = {
      {.key = "down_type", .value = "10"},
      {.key = "up_type", .value = "7"},
      {.key = "coarse_type", .value = "9"},
      {.key = "down_sweeps", .value = "0"},
      {.key = "up_sweeps", .value = "3"},
      {.key = "coarse_sweeps", .value = "2"},
      {.key = "num_sweeps", .value = "2"},
      {.key = "order", .value = "1"},
      {.key = "points", .value = "1"},
      {.key = "weight", .value = "0.8"},
      {.key = "outer_weight", .value = "0.9"},
   };

   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node   = hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0);
      YAMLnode  method = {.children = node};
      hypredrv_AMGrlxSetArgsFromYAML(&args, &method);
      ASSERT_EQ(node->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(node);
   }

   ASSERT_EQ(args.down_type, 10);
   ASSERT_EQ(args.up_type, 7);
   ASSERT_EQ(args.coarse_type, 9);
   ASSERT_EQ(args.down_sweeps, 0);
   ASSERT_EQ(args.up_sweeps, 3);
   ASSERT_EQ(args.coarse_sweeps, 2);
   ASSERT_EQ(args.num_sweeps, 2);
   ASSERT_EQ(args.order, 1);
   ASSERT_EQ(args.points, 1);
   ASSERT_EQ_DOUBLE(args.weight, 0.8, 1e-12);
   ASSERT_EQ_DOUBLE(args.outer_weight, 0.9, 1e-12);
}

static void
test_hypredrv_AMGcsnSetArgsFromYAML_all_fields(void)
{
   AMGcsn_args args;
   hypredrv_AMGcsnSetDefaultArgs(&args);

   static const struct
   {
      const char *key;
      const char *value;
   } updates[] = {
      {.key = "type", .value = "8"},
      {.key = "rap2", .value = "1"},
      {.key = "mod_rap2", .value = "0"},
      {.key = "keep_transpose", .value = "1"},
      {.key = "num_functions", .value = "2"},
      {.key = "filter_functions", .value = "1"},
      {.key = "nodal", .value = "0"},
      {.key = "seq_amg_th", .value = "1"},
      {.key = "min_coarse_size", .value = "10"},
      {.key = "max_coarse_size", .value = "100"},
      {.key = "max_levels", .value = "15"},
      {.key = "max_row_sum", .value = "0.8"},
      {.key = "strong_th", .value = "0.3"},
   };

   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node   = hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0);
      YAMLnode  method = {.children = node};
      hypredrv_AMGcsnSetArgsFromYAML(&args, &method);
      ASSERT_EQ(node->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(node);
   }

   ASSERT_EQ(args.type, 8);
   ASSERT_EQ(args.rap2, 1);
   ASSERT_EQ(args.mod_rap2, 0);
   ASSERT_EQ(args.keep_transpose, 1);
   ASSERT_EQ(args.num_functions, 2);
   ASSERT_EQ(args.filter_functions, 1);
   ASSERT_EQ(args.nodal, 0);
   ASSERT_EQ(args.seq_amg_th, 1);
   ASSERT_EQ(args.min_coarse_size, 10);
   ASSERT_EQ(args.max_coarse_size, 100);
   ASSERT_EQ(args.max_levels, 15);
   ASSERT_EQ_DOUBLE(args.max_row_sum, 0.8, 1e-12);
   ASSERT_EQ_DOUBLE(args.strong_th, 0.3, 1e-12);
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

   RUN_TEST(test_PreconGetValidKeys_contains_expected);
   RUN_TEST(test_PreconGetValidTypeIntMap_contains_known_types);
   RUN_TEST(test_PreconSetDefaultArgs_resets_reuse);
   RUN_TEST(test_PreconSetMethodArgs_sets_fields);
   RUN_TEST(test_PreconSetMethodArgs_empty_body_defaults);
   RUN_TEST(test_PreconSetMethodArgs_rejects_unknown_key);
   RUN_TEST(test_PreconReuse_null_args_noop);
   RUN_TEST(test_PreconReuseStateCreate_requires_arguments);
   RUN_TEST(test_mgr_nested_frelax_release_unowned_handles);
   RUN_TEST(test_mgr_nested_frelax_owns_creation);
#if HYPRE_CHECK_MIN_VERSION(30100, 0)
   RUN_TEST(test_mgr_nested_frelax_native_dispatch);
#endif
   RUN_TEST(test_hypredrv_PreconArgsSetDefaultsForMethod_and_type_map);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_adaptive_type_parses_components);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_adaptive_scalar_installs_default_components);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_adaptive_allows_disabled_hard_guards);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_adaptive_rebuild_on_new_level_block_sequence);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_linear_solver_ids_alias);
   RUN_TEST(
      test_PreconReuseSetArgsFromYAML_adaptive_rebuild_on_new_level_rejects_out_of_range);
   RUN_TEST(
      test_PreconReuseSetArgsFromYAML_adaptive_type_without_components_uses_defaults);
   RUN_TEST(
      test_PreconReuseSetArgsFromYAML_adaptive_scalar_and_explicit_type_share_defaults);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_adaptive_rejects_negative_component_weight);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_bootstrap_defers_scoring);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_iterations_rms);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_bad_decision_streak);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_max_reuse_solves_guard);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_default_max_iteration_ratio_guard);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_max_iteration_ratio_guard);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_max_solve_time_ratio_guard);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_rebuild_on_new_timestep_guard);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_solver_failure_guard);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_rebuild_on_new_level_guard);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_active_level_scope);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_completed_level_scope);
   RUN_TEST(
      test_PreconReuseShouldRebuild_adaptive_completed_level_scope_excludes_pre_rebuild_history);
   RUN_TEST(
      test_PreconReuseShouldRebuild_adaptive_completed_level_solve_overhead_honors_mean_reduction);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_setup_time_metric);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_geometric_mean);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_harmonic_mean);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_min_max_mean_iterations);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_power_mean_near_zero);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_delta_from_baseline_transform);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_min_reuse_solves_guard);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_scalar_static_frequency_shorthand);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_scalar_always_shorthand);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_type_always_alias);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_always_key_rejected);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_scalar_invalid_value);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_enabled_off_clears_static_fields);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_static_conflict_requires_explicit_adaptive);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_adaptive_conflict_with_frequency);
   RUN_TEST(
      test_PreconReuseSetArgsFromYAML_static_conflict_linear_system_ids_with_frequency);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_infer_adaptive_policy_from_adaptive_block);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_unknown_root_key);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_parse_mean_transform_history_errors);
   RUN_TEST(test_PreconReuseSetArgsFromYAML_parse_component_guards_adaptive_errors);
   RUN_TEST(test_PreconReuseShouldRebuild_static_frequency_and_linear_system_ids);
   RUN_TEST(test_PreconReuseShouldRebuild_static_per_timestep_with_starts);
   RUN_TEST(
      test_PreconReuseShouldRebuild_static_per_timestep_missing_context_returns_hold);
   RUN_TEST(test_PreconReuseShouldRebuild_static_disabled_always_rebuilds);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_null_state_requests_rebuild);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_initial_build_next_ls_id_nonpositive);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_status_good_and_insufficient_history);
   RUN_TEST(
      test_PreconReuseShouldRebuild_adaptive_relative_increase_total_time_below_direction);
   RUN_TEST(
      test_PreconReuseShouldRebuild_adaptive_power_mean_negative_p_and_summary_truncation);
   RUN_TEST(test_PreconReuseStateRecordObservation_realloc_and_cap_drop_oldest);
   RUN_TEST(test_PreconReuseShouldRebuild_adaptive_window_mean_baseline_warns_and_scores);
   RUN_TEST(test_PreconReuseShouldRebuild_duplicate_ls_id_skips_bad_streak_increment);
   RUN_TEST(test_PreconReuseShouldRebuild_static_per_timestep_embedded_stats);
   RUN_TEST(test_PreconSetMethodArgs_mgr_coarsest_level_spdirect_flat);
   RUN_TEST(test_PreconSetMethodArgs_mgr_coarsest_level_ilu_flat_sets_type);
   RUN_TEST(test_PreconSetMethodArgs_mgr_coarsest_level_ilu_nested_sets_type_and_args);
   RUN_TEST(test_PreconDestroy_null_precon);
   RUN_TEST(test_mgr_partial_runtime_release);
   RUN_TEST(test_PreconCreate_invalid_method);
   RUN_TEST(test_PreconCreate_missing_arguments);
#if !HYPRE_CHECK_MIN_VERSION(22500, 0)
   RUN_TEST(test_PreconCreate_unavailable_method);
#endif
   RUN_TEST(test_PreconCreate_precon_none);
   RUN_TEST(test_PreconSetup_null_precon);
   RUN_TEST(test_PreconSetup_null_A);
   RUN_TEST(test_PreconDestroy_amg_smoother_without_setup);
   RUN_TEST(test_Precon_lifecycle_boomeramg_1x1);
   RUN_TEST(test_Precon_lifecycle_stationary_2x2);
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   RUN_TEST(test_Precon_lifecycle_ilu_1x1);
#endif
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
   RUN_TEST(test_Precon_lifecycle_fsai_1x1);
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   RUN_TEST(test_Precon_lifecycle_schwarz_1x1);
#endif
   RUN_TEST(test_AMSSetArgs_defaults_and_yaml);
   RUN_TEST(test_ADSSetArgs_defaults_and_yaml);
   RUN_TEST(test_PreconSetMethodArgs_ams_ads_dispatch);
   RUN_TEST(test_PreconSupportsDevice);
   RUN_TEST(test_Precon_lifecycle_ams_1x1);
   RUN_TEST(test_Precon_create_ams_null_operators);
   RUN_TEST(test_Precon_lifecycle_ads_1x1);
   RUN_TEST(test_Precon_operator_objects_required);
   RUN_TEST(test_PreconDestroy_amg_rbms_loop);
   RUN_TEST(test_AMGSetDofFunc_labels);
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   RUN_TEST(test_AMGSetRBMs_full_and_projected_modes);
   RUN_TEST(test_AMGSetRBMs_validation_paths);
   RUN_TEST(test_AMGSetProjectedRBMs_collective_cache_miss);
#endif
   RUN_TEST(test_AMGCreate_grid_relax_points_air);
   RUN_TEST(test_PreconApply_precon_none);
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   RUN_TEST(test_PreconApply_mgr_minimal);
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 0)
   RUN_TEST(test_MGR_scaled_frelax_factory_admission);
   RUN_TEST(test_MGR_scaled_frelax_owns_failed_setup_inputs);
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 5)
   RUN_TEST(test_PreconSetup_mgr_scaled_frelax_repeated);
   RUN_TEST(test_PreconApply_mgr_scaled_frelax_matches_unscaled);
#endif
   RUN_TEST(test_MGRMatchedSchur_depth_cap);
   RUN_TEST(test_MGRCreate_interp_weight_and_block_interp_validation);
   RUN_TEST(test_PreconDestroy_amg_log_dispatch_no_rbms);
   RUN_TEST(test_mgr_frelax_binding_preserves_native_handles);
   RUN_TEST(test_mgr_grelax_runtime_callbacks_and_retirement);
   RUN_TEST(test_mgr_grelax_cleanup_uses_created_method);
   RUN_TEST(test_MGRCreate_rejects_unknown_coarsest_solver);
   RUN_TEST(test_mgr_coarse_attachment_owns_replacement);
   RUN_TEST(test_MGRCreate_coarsest_level_branches);
   RUN_TEST(test_MGRCreate_coarsest_level_fsai_destroyed);
   RUN_TEST(test_MGRCreate_rejects_out_of_range_level_count);
   RUN_TEST(test_MGRSetArgsFromYAML_rejects_wrapped_level_index);
   RUN_TEST(test_MGRSetArgsFromYAML_num_levels_independent_of_key_order);
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
   RUN_TEST(test_MGRCreate_replaces_cached_coarse_solver_type);
#endif
#if HYPRE_CHECK_MIN_VERSION(23200, 14)
   RUN_TEST(test_PreconDestroy_mgr_frelax_ilu_reclaims_after_hypre_destroy);
#endif
#if HYPRE_CHECK_MIN_VERSION(30200, 1)
   RUN_TEST(test_PreconSetup_mgr_columped_partial_reclaims_block_column_sum);
#endif
   RUN_TEST(test_MGRForgetCachedSolvers_destroys_projected_rbms);
   RUN_TEST(test_PreconCreate_mgr_coarsest_level_krylov_nested);
   RUN_TEST(test_PreconCreate_mgr_user_coarse_matrix_validation_and_compaction);
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   RUN_TEST(test_PreconDestroy_mgr_coarsest_use_krylov_without_krylov_ptr);
#endif
   RUN_TEST(test_PreconSetup_mgr_frelax_nested_mgr_dof_labels);
   RUN_TEST(test_PreconSetup_mgr_frelax_nested_mgr_body_split_labels);
   RUN_TEST(test_PreconCreate_mgr_nested_krylov_inner_mgr_recreate_without_reuse);
   RUN_TEST(test_PreconDestroy_mgr_csolver_destroy_branches);
   RUN_TEST(test_MGRComponentReuseSetupMode_policy_shape_and_selector_paths);
   RUN_TEST(test_MGRComponentReuseSetupMode_nested_shape_unsupported);
   RUN_TEST(test_MGRSelectCachedSolversToKeep_static_schedule);
#if HYPRE_CHECK_MIN_VERSION(23100, 9)
   RUN_TEST(test_MGRRefreshComponentsForSetup_rebuilds_fsai_handles);
#endif
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   RUN_TEST(test_PreconSetup_failed_mgr_preserves_native_ownership);
   RUN_TEST(test_PreconDestroy_mgr_frelax_amg_type2);
#endif
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
   RUN_TEST(test_PreconDestroy_mgr_grelax_krylov_nested);
#endif
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   RUN_TEST(test_MGRCreate_missing_dofmap);
   RUN_TEST(test_MGRCreate_matched_f_backsolve_validation);
   RUN_TEST(test_MGRCreate_matched_afsai_validation);
   RUN_TEST(test_MGRCreate_plain_dofmap_data_only_branch);
   RUN_TEST(test_MGRCreate_unique_data_dofmap_branch);
   RUN_TEST(test_MGRCreate_g_unique_unsorted_dense_fallback);
   RUN_TEST(test_MGRCreate_prefers_local_dof_labels_over_dense_global_fallback);
   RUN_TEST(test_MGRCreate_compact_global_labels_ignore_missing_f_dofs);
   RUN_TEST(test_MGRCreate_global_unique_metadata_ignore_missing_f_dofs);
   RUN_TEST(test_MGRCreate_dense_remap_sparse_labels);
   RUN_TEST(test_MGRCreate_f_dofs_out_of_range);
   RUN_TEST(test_MGRCreate_f_dofs_label_not_in_dofmap_is_ignored);
   RUN_TEST(test_MGRCreate_f_dofs_duplicate_label);
   RUN_TEST(test_MGRCreate_empty_dofmap);
   RUN_TEST(test_MGRCreate_dofmap_negative_label);
#if HYPRE_CHECK_MIN_VERSION(30100, 5)
   RUN_TEST(test_MGRCreate_nested_mgr_validation_errors);
#endif
   RUN_TEST(test_PreconCreate_mgr_with_near_null_vector);
#endif
#if HYPRE_CHECK_MIN_VERSION(23100, 9)
   RUN_TEST(test_PreconDestroy_mgr_frelax_krylov_nested);
#endif
#if HYPRE_CHECK_MIN_VERSION(23200, 14)
   RUN_TEST(test_PreconDestroy_mgr_frelax_ilu_type32);
#endif
#if defined(HYPRE_USING_DSUPERLU) && HYPRE_CHECK_MIN_VERSION(23100, 9)
   RUN_TEST(test_PreconDestroy_mgr_frelax_spdirect_type29);
#endif
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
   RUN_TEST(test_PreconDestroy_mgr_grelax_amg_type20);
   RUN_TEST(test_PreconDestroy_mgr_grelax_ilu_type16);
#endif
   RUN_TEST(test_hypredrv_ILUSetArgsFromYAML_all_fields);
   RUN_TEST(test_hypredrv_ILUSetArgsFromYAML_unknown_key);
   RUN_TEST(test_hypredrv_ILUGetValidValues_type);
   RUN_TEST(test_hypredrv_ILUGetValidValues_unknown_key);
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   RUN_TEST(test_hypredrv_ILUCreate_hits_schur_and_nsh_branches);
#endif
   RUN_TEST(test_hypredrv_FSAISetArgsFromYAML_all_fields);
   RUN_TEST(test_hypredrv_FSAISetArgsFromYAML_unknown_key);
   RUN_TEST(test_hypredrv_FSAIGetValidValues_algo_type);
   RUN_TEST(test_hypredrv_FSAIGetValidValues_unknown_key);
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   RUN_TEST(test_hypredrv_SchwarzSetDefaultArgs);
   RUN_TEST(test_hypredrv_SchwarzSetArgsFromYAML_all_fields);
   RUN_TEST(test_hypredrv_SchwarzGetValidValues);
#endif
   RUN_TEST(test_hypredrv_AMGSetArgsFromYAML_all_fields);
   RUN_TEST(test_hypredrv_AMGSetArgsFromYAML_unknown_key);
   RUN_TEST(test_hypredrv_AMGintGetValidValues_prolongation_type);
   RUN_TEST(test_hypredrv_AMGintGetValidValues_restriction_type);
   RUN_TEST(test_hypredrv_AMGrlxGetValidValues_points);
   RUN_TEST(test_hypredrv_AMGintGetValidValues_unknown_key);
   RUN_TEST(test_hypredrv_AMGcsnGetValidValues_type);
   RUN_TEST(test_hypredrv_AMGcsnGetValidValues_on_off_keys);
   RUN_TEST(test_hypredrv_AMGcsnGetValidValues_unknown_key);
   RUN_TEST(test_hypredrv_AMGaggGetValidValues_prolongation_type);
   RUN_TEST(test_hypredrv_AMGaggGetValidValues_unknown_key);
   RUN_TEST(test_hypredrv_AMGrlxGetValidValues_down_type);
   RUN_TEST(test_hypredrv_AMGrlxGetValidValues_up_type);
   RUN_TEST(test_hypredrv_AMGrlxGetValidValues_coarse_type);
   RUN_TEST(test_hypredrv_AMGrlxGetValidValues_unknown_key);
   RUN_TEST(test_hypredrv_AMGsmtGetValidValues_type);
   RUN_TEST(test_hypredrv_AMGsmtGetValidValues_unknown_key);
   RUN_TEST(test_hypredrv_AMGintSetArgsFromYAML_all_fields);
   RUN_TEST(test_hypredrv_AMGrlxSetArgsFromYAML_all_fields);
   RUN_TEST(test_hypredrv_AMGcsnSetArgsFromYAML_all_fields);

   MPI_Finalize();
   return 0;
}
