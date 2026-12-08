#include <limits.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif

#include "HYPRE.h"
#include "HYPREDRV.h"
#include "internal/cheby.h"
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/precon.h"
#include "internal/solver.h"
#include "internal/stats.h"
#include "internal/yaml.h"
#include "logging.h"
#include "test_helpers.h"
#include "test_ij_helpers.h"

#ifndef HYPREDRIVE_SOURCE_DIR
#define HYPREDRIVE_SOURCE_DIR "."
#endif

typedef struct
{
   const char *key;
   const char *value;
} keyval_pair;

static YAMLnode *
make_scalar_node(const char *key, const char *value)
{
   YAMLnode *node   = hypredrv_YAMLnodeCreate(key, value, 0);
   node->mapped_val = strdup(value);
   return node;
}

typedef void (*CapturedStreamFn)(void *);

static void
capture_stderr_output(CapturedStreamFn fn, void *context, char *buffer, size_t buf_len)
{
   FILE *tmp = tmpfile();
   ASSERT_NOT_NULL(tmp);

   int tmp_fd    = fileno(tmp);
   int saved_err = dup(fileno(stderr));
   ASSERT_TRUE(saved_err != -1);

   fflush(stderr);
   ASSERT_TRUE(dup2(tmp_fd, fileno(stderr)) != -1);

   fn(context);
   fflush(stderr);

   fseek(tmp, 0, SEEK_SET);
   size_t read_bytes  = fread(buffer, 1, buf_len - 1, tmp);
   buffer[read_bytes] = '\0';

   fflush(tmp);
   ASSERT_TRUE(dup2(saved_err, fileno(stderr)) != -1);
   close(saved_err);
   fclose(tmp);
}

static void
test_gmres_method_args_all_fields(void)
{
   static const keyval_pair updates[] = {
      {.key = "min_iter", .value = "2"},
      {.key = "max_iter", .value = "75"},
      {.key = "stop_crit", .value = "1"},
      {.key = "skip_real_res_check", .value = "1"},
      {.key = "krylov_dim", .value = "40"},
      {.key = "rel_change", .value = "1"},
      {.key = "logging", .value = "0"},
      {.key = "print_level", .value = "3"},
      {.key = "relative_tol", .value = "1.0e-7"},
      {.key = "absolute_tol", .value = "0.5"},
      {.key = "conv_fac_tol", .value = "0.25"},
   };

   solver_args args;

   YAMLnode *parent = hypredrv_YAMLnodeCreate("gmres", "", 0);
   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node = make_scalar_node(updates[i].key, updates[i].value);
      hypredrv_YAMLnodeAddChild(parent, node);
   }

   hypredrv_ErrorCodeResetAll();
   solver_t method = SOLVER_GMRES;
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&method, &args, parent, NULL));
   ASSERT_EQ(method, SOLVER_GMRES);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   for (YAMLnode *child = parent->children; child; child = child->next)
   {
      ASSERT_EQ(child->valid, YAML_NODE_VALID);
   }
   hypredrv_YAMLnodeDestroy(parent);

   ASSERT_EQ(args.gmres.min_iter, 2);
   ASSERT_EQ(args.gmres.max_iter, 75);
   ASSERT_EQ(args.gmres.stop_crit, 1);
   ASSERT_EQ(args.gmres.skip_real_res_check, 1);
   ASSERT_EQ(args.gmres.krylov_dim, 40);
   ASSERT_EQ(args.gmres.rel_change, 1);
   ASSERT_EQ(args.gmres.logging, 0);
   ASSERT_EQ(args.gmres.print_level, 3);
   ASSERT_EQ(args.gmres.relative_tol, (HYPRE_Real)1.0e-7L);
   ASSERT_EQ_DOUBLE(args.gmres.absolute_tol, 0.5, 1e-12);
   ASSERT_EQ_DOUBLE(args.gmres.conv_fac_tol, 0.25, 1e-12);

   StrArray keys = hypredrv_GMRESGetValidKeys();
   ASSERT_EQ_SIZE(keys.size, sizeof(updates) / sizeof(updates[0]));
   for (size_t i = 0; i < keys.size; i++)
   {
      ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, updates[i].key));
   }

   StrIntMapArray bool_map = hypredrv_GMRESGetValidValues("skip_real_res_check");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(bool_map, "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(bool_map, "off", NULL));

   StrIntMapArray rel_change_map = hypredrv_GMRESGetValidValues("rel_change");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(rel_change_map, "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(rel_change_map, "off", NULL));

   /* Test else branch - key that doesn't match any condition */
   StrIntMapArray void_map = hypredrv_GMRESGetValidValues("unknown_key");
   ASSERT_EQ(void_map.size, 0);

   /* Test else branch with another non-matching key */
   StrIntMapArray void_map2 = hypredrv_GMRESGetValidValues("max_iter");
   ASSERT_EQ(void_map2.size, 0);
}

/* MGR reads a nested solver's arguments past the active union member, so
 * parsing defines every byte of the union. */
static void
test_solver_args_clear_inactive_union_bytes(void)
{
   solver_args args;
   memset(&args, 0xA5, sizeof(args));
   YAMLnode *parent = hypredrv_YAMLnodeCreate("gmres", "", 0);
   hypredrv_YAMLnodeAddChild(parent, make_scalar_node("max_iter", "7"));
   hypredrv_ErrorCodeResetAll();
   solver_t method = SOLVER_PCG;
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&method, &args, parent, NULL));
   ASSERT_EQ(method, SOLVER_GMRES);
   ASSERT_EQ(args.gmres.max_iter, 7);
   const unsigned char *bytes = (const unsigned char *)&args;
   for (size_t i = sizeof(args.gmres); i < sizeof(args); i++) ASSERT_EQ(bytes[i], 0);
   hypredrv_YAMLnodeDestroy(parent);
}

static void
print_error_messages(void *context)
{
   (void)context;
   hypredrv_ErrorMsgPrint();
}

/* Parallel symbolic factorization works only with the orderings for which
 * SuperLU_DIST builds its separator tree. */
static void
test_dsuperlu_parallel_symbolic_requires_tree_ordering(void)
{
   YAMLnode *parent = hypredrv_YAMLnodeCreate("dsuperlu", "", 0);
   hypredrv_YAMLnodeAddChild(parent,
                             hypredrv_YAMLnodeCreate("parallel_symbolic", "on", 1));
   hypredrv_YAMLnodeAddChild(
      parent, hypredrv_YAMLnodeCreate("column_permutation", "mmd_at_plus_a", 1));
   hypredrv_ErrorStateReset();
   solver_t    method = SOLVER_PCG;
   solver_args args;
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&method, &args, parent, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   char output[4096];
   capture_stderr_output(print_error_messages, NULL, output, sizeof(output));
   ASSERT_NOT_NULL(strstr(
      output, "parallel_symbolic requires column_permutation: natural or parmetis"));
   hypredrv_ErrorStateReset();
   hypredrv_YAMLnodeDestroy(parent);
}

static void
test_pcg_method_args_all_fields(void)
{
   static const keyval_pair updates[] = {
      {.key = "max_iter", .value = "150"},
      {.key = "two_norm", .value = "0"},
      {.key = "stop_crit", .value = "1"},
      {.key = "rel_change", .value = "1"},
      {.key = "print_level", .value = "2"},
      {.key = "recompute_res", .value = "1"},
      {.key = "relative_tol", .value = "9.0e-8"},
      {.key = "absolute_tol", .value = "0.75"},
      {.key = "residual_tol", .value = "0.33"},
      {.key = "conv_fac_tol", .value = "0.12"},
   };

   solver_args args;

   YAMLnode *parent = hypredrv_YAMLnodeCreate("pcg", "", 0);
   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node = make_scalar_node(updates[i].key, updates[i].value);
      hypredrv_YAMLnodeAddChild(parent, node);
   }

   hypredrv_ErrorCodeResetAll();
   solver_t method = SOLVER_PCG;
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&method, &args, parent, NULL));
   ASSERT_EQ(method, SOLVER_PCG);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   for (YAMLnode *child = parent->children; child; child = child->next)
   {
      ASSERT_EQ(child->valid, YAML_NODE_VALID);
   }
   hypredrv_YAMLnodeDestroy(parent);

   ASSERT_EQ(args.pcg.max_iter, 150);
   ASSERT_EQ(args.pcg.two_norm, 0);
   ASSERT_EQ(args.pcg.stop_crit, 1);
   ASSERT_EQ(args.pcg.rel_change, 1);
   ASSERT_EQ(args.pcg.print_level, 2);
   ASSERT_EQ(args.pcg.recompute_res, 1);
   ASSERT_EQ(args.pcg.relative_tol, (HYPRE_Real)9.0e-8L);
   ASSERT_EQ_DOUBLE(args.pcg.absolute_tol, 0.75, 1e-12);
   ASSERT_EQ(args.pcg.residual_tol, (HYPRE_Real)0.33L);
   ASSERT_EQ(args.pcg.conv_fac_tol, (HYPRE_Real)0.12L);

   StrIntMapArray bool_map = hypredrv_PCGGetValidValues("two_norm");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(bool_map, "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(bool_map, "off", NULL));

   StrIntMapArray stop_crit_map = hypredrv_PCGGetValidValues("stop_crit");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(stop_crit_map, "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(stop_crit_map, "off", NULL));

   StrIntMapArray rel_change_map = hypredrv_PCGGetValidValues("rel_change");
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(rel_change_map, "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(rel_change_map, "off", NULL));

   /* Test else branch - key that doesn't match any condition */
   StrIntMapArray void_map = hypredrv_PCGGetValidValues("unknown_key");
   ASSERT_EQ(void_map.size, 0);

   /* Test else branch with another non-matching key */
   StrIntMapArray void_map2 = hypredrv_PCGGetValidValues("max_iter");
   ASSERT_EQ(void_map2.size, 0);

   StrIntMapArray void_map3 = hypredrv_PCGGetValidValues("relative_tol");
   ASSERT_EQ(void_map3.size, 0);
}

static void
test_bicgstab_method_args_all_fields(void)
{
   static const keyval_pair updates[] = {
      {.key = "min_iter", .value = "3"},
      {.key = "max_iter", .value = "120"},
      {.key = "stop_crit", .value = "1"},
      {.key = "logging", .value = "0"},
      {.key = "print_level", .value = "4"},
      {.key = "relative_tol", .value = "5.0e-7"},
      {.key = "absolute_tol", .value = "0.21"},
      {.key = "conv_fac_tol", .value = "0.09"},
   };

   solver_args args;

   YAMLnode *parent = hypredrv_YAMLnodeCreate("bicgstab", "", 0);
   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node = make_scalar_node(updates[i].key, updates[i].value);
      hypredrv_YAMLnodeAddChild(parent, node);
   }

   hypredrv_ErrorCodeResetAll();
   solver_t method = SOLVER_BICGSTAB;
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&method, &args, parent, NULL));
   ASSERT_EQ(method, SOLVER_BICGSTAB);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   for (YAMLnode *child = parent->children; child; child = child->next)
   {
      ASSERT_EQ(child->valid, YAML_NODE_VALID);
   }
   hypredrv_YAMLnodeDestroy(parent);

   ASSERT_EQ(args.bicgstab.min_iter, 3);
   ASSERT_EQ(args.bicgstab.max_iter, 120);
   ASSERT_EQ(args.bicgstab.stop_crit, 1);
   ASSERT_EQ(args.bicgstab.logging, 0);
   ASSERT_EQ(args.bicgstab.print_level, 4);
   ASSERT_EQ(args.bicgstab.relative_tol, (HYPRE_Real)5.0e-7L);
   ASSERT_EQ(args.bicgstab.absolute_tol, (HYPRE_Real)0.21L);
   ASSERT_EQ(args.bicgstab.conv_fac_tol, (HYPRE_Real)0.09L);
}

static void
test_BiCGSTABGetValidValues_void_branch(void)
{
   /* BiCGSTAB uses hypredrv_DEFINE_VOID_GET_VALID_VALUES_FUNC, so all keys return void */
   StrIntMapArray void_map1 = hypredrv_BiCGSTABGetValidValues("unknown_key");
   ASSERT_EQ(void_map1.size, 0);

   StrIntMapArray void_map2 = hypredrv_BiCGSTABGetValidValues("max_iter");
   ASSERT_EQ(void_map2.size, 0);
}

static void
test_FGMRESGetValidValues_void_branch(void)
{
   /* FGMRES uses hypredrv_DEFINE_VOID_GET_VALID_VALUES_FUNC, so all keys return void */
   StrIntMapArray void_map1 = hypredrv_FGMRESGetValidValues("unknown_key");
   ASSERT_EQ(void_map1.size, 0);

   StrIntMapArray void_map2 = hypredrv_FGMRESGetValidValues("max_iter");
   ASSERT_EQ(void_map2.size, 0);
}

static void
test_hypredrv_ChebyGetValidValues_void_branch(void)
{
   /* Cheby uses hypredrv_DEFINE_VOID_GET_VALID_VALUES_FUNC, so all keys return void */
   StrIntMapArray void_map1 = hypredrv_ChebyGetValidValues("unknown_key");
   ASSERT_EQ(void_map1.size, 0);

   StrIntMapArray void_map2 = hypredrv_ChebyGetValidValues("order");
   ASSERT_EQ(void_map2.size, 0);
}

static void
test_fgmres_method_args_all_fields(void)
{
   static const keyval_pair updates[] = {
      {.key = "min_iter", .value = "1"},       {.key = "max_iter", .value = "200"},
      {.key = "krylov_dim", .value = "25"},    {.key = "logging", .value = "1"},
      {.key = "print_level", .value = "2"},    {.key = "relative_tol", .value = "1.0e-8"},
      {.key = "absolute_tol", .value = "0.1"},
   };

   solver_args args;

   YAMLnode *parent = hypredrv_YAMLnodeCreate("fgmres", "", 0);
   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node = make_scalar_node(updates[i].key, updates[i].value);
      hypredrv_YAMLnodeAddChild(parent, node);
   }

   hypredrv_ErrorCodeResetAll();
   solver_t method = SOLVER_FGMRES;
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&method, &args, parent, NULL));
   ASSERT_EQ(method, SOLVER_FGMRES);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   for (YAMLnode *child = parent->children; child; child = child->next)
   {
      ASSERT_EQ(child->valid, YAML_NODE_VALID);
   }
   hypredrv_YAMLnodeDestroy(parent);

   ASSERT_EQ(args.fgmres.min_iter, 1);
   ASSERT_EQ(args.fgmres.max_iter, 200);
   ASSERT_EQ(args.fgmres.krylov_dim, 25);
   ASSERT_EQ(args.fgmres.logging, 1);
   ASSERT_EQ(args.fgmres.print_level, 2);
   ASSERT_EQ(args.fgmres.relative_tol, (HYPRE_Real)1.0e-8L);
   ASSERT_EQ(args.fgmres.absolute_tol, (HYPRE_Real)0.1L);

   StrArray keys = hypredrv_FGMRESGetValidKeys();
   ASSERT_EQ_SIZE(keys.size, sizeof(updates) / sizeof(updates[0]));
   for (size_t i = 0; i < keys.size; i++)
   {
      ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, updates[i].key));
   }
}

static void
test_hypredrv_ChebySetArgsFromYAML_all_fields(void)
{
   static const keyval_pair updates[] = {
      {.key = "order", .value = "3"},      {.key = "eig_est", .value = "15"},
      {.key = "variant", .value = "1"},    {.key = "scale", .value = "2"},
      {.key = "fraction", .value = "0.4"},
   };

   Cheby_args args;
   hypredrv_ChebySetDefaultArgs(&args);

   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node   = hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0);
      YAMLnode  method = {.children = node};
      hypredrv_ChebySetArgsFromYAML(&args, &method);
      ASSERT_EQ(node->valid, YAML_NODE_VALID);
      hypredrv_YAMLnodeDestroy(node);
   }

   ASSERT_EQ(args.order, 3);
   ASSERT_EQ(args.eig_est, 15);
   ASSERT_EQ(args.variant, 1);
   ASSERT_EQ(args.scale, 2);
   ASSERT_EQ(args.fraction, (HYPRE_Real)0.4L);

   StrArray keys = hypredrv_ChebyGetValidKeys();
   ASSERT_EQ_SIZE(keys.size, sizeof(updates) / sizeof(updates[0]));
   for (size_t i = 0; i < keys.size; i++)
   {
      ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, updates[i].key));
   }

   YAMLnode *parent = hypredrv_YAMLnodeCreate("cheby", "", 0);
   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *child = hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0);
      hypredrv_YAMLnodeAddChild(parent, child);
   }

   Cheby_args args_from_yaml;
   hypredrv_ChebySetDefaultArgs(&args_from_yaml);
   hypredrv_ChebySetArgs(&args_from_yaml, parent);
   hypredrv_YAMLnodeDestroy(parent);

   ASSERT_EQ(args_from_yaml.order, 3);
   ASSERT_EQ(args_from_yaml.fraction, (HYPRE_Real)0.4L);
}

static void
test_solver_method_args_reject_unknown_keys(void)
{
   const solver_t methods[] = {SOLVER_PCG, SOLVER_GMRES, SOLVER_FGMRES, SOLVER_BICGSTAB};
   const char    *names[]   = {"pcg", "gmres", "fgmres", "bicgstab"};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      solver_args args    = {0};
      solver_args before  = args;
      solver_t    method  = SOLVER_BICGSTAB;
      YAMLnode   *body    = hypredrv_YAMLnodeCreate(names[i], "", 0);
      YAMLnode   *known   = make_scalar_node("max_iter", "17");
      YAMLnode   *unknown = make_scalar_node("unknown_key", "value");
      hypredrv_YAMLnodeAddChild(body, known);
      hypredrv_YAMLnodeAddChild(body, unknown);
      hypredrv_ErrorCodeResetAll();
      ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&method, &args, body, NULL));
      ASSERT_EQ(method, SOLVER_BICGSTAB);
      ASSERT_EQ(known->valid, YAML_NODE_VALID);
      ASSERT_EQ(unknown->valid, YAML_NODE_INVALID_KEY);
      ASSERT_TRUE(hypredrv_StrArrayEntryExists(unknown->avail_keys, "max_iter"));
      ASSERT_FALSE(hypredrv_StrArrayEntryExists(unknown->avail_keys, "unknown_key"));
      ASSERT_EQ(memcmp(&args, &before, sizeof(args)), 0);
      hypredrv_YAMLnodeDestroy(body);
   }
}

static void
test_hypredrv_ChebySetArgsFromYAML_unknown_key(void)
{
   Cheby_args args;
   hypredrv_ChebySetDefaultArgs(&args);
   int original_order = args.order;

   YAMLnode *unknown_node = hypredrv_YAMLnodeCreate("unknown_key", "value", 0);
   hypredrv_ErrorCodeResetAll();
   YAMLnode method = {.children = unknown_node};
   hypredrv_ChebySetArgsFromYAML(&args, &method);

   /* Rejected fields preserve existing arguments. */
   ASSERT_EQ(unknown_node->valid, YAML_NODE_INVALID_KEY);
   ASSERT_EQ(args.order, original_order);
   hypredrv_YAMLnodeDestroy(unknown_node);
}

/*-----------------------------------------------------------------------------
 * Solver dispatch tests (from test_solver_dispatch.c)
 *-----------------------------------------------------------------------------*/

static void
test_hypredrv_SolverCreate_all_cases(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   HYPRE_IJMatrix A         = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector b         = create_test_ijvector_1x1(2.0);
   const solver_t methods[] = {SOLVER_PCG, SOLVER_GMRES, SOLVER_FGMRES, SOLVER_BICGSTAB};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      solver_args args;
      hypredrv_SolverArgsSetDefaultsForMethod(methods[i], &args);
      hypredrv_Solver *solver = NULL;
      hypredrv_SolverCreate(MPI_COMM_SELF, methods[i], &args, &solver);
      ASSERT_NOT_NULL(solver);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());

      /* Configuration storage can change once the native runtime is created. */
      memset(&args, 0, sizeof(args));
      HYPRE_IJVector x = create_test_ijvector_1x1(0.0);
      hypredrv_SolverSetupWithReuse(solver, NULL, A, b, x, NULL, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, A, b, x, NULL) >= 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_Int  converged = 0;
      HYPRE_Real norm      = -1.0;
      hypredrv_SolverGetConverged(solver, &converged);
      hypredrv_SolverGetFinalRelativeResidualNorm(solver, &norm);
      ASSERT_EQ(converged, 1);
      ASSERT_EQ_DOUBLE(norm, 0.0, 1e-12);
      HYPRE_BigInt  row   = 0;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(x, 1, &row, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.5, 1e-12);

      hypredrv_SolverDestroy(&solver);
      ASSERT_NULL(solver);
      hypredrv_SolverDestroy(&solver);
      ASSERT_NULL(solver);
      HYPRE_IJVectorDestroy(x);
   }
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);
   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverGetConverged_warm_start(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   HYPRE_IJMatrix A         = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector b         = create_test_ijvector_1x1(2.0);
   const solver_t methods[] = {SOLVER_PCG, SOLVER_GMRES, SOLVER_FGMRES, SOLVER_BICGSTAB};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      solver_args args;
      hypredrv_SolverArgsSetDefaultsForMethod(methods[i], &args);
      hypredrv_Solver *solver = NULL;
      hypredrv_SolverCreate(MPI_COMM_SELF, methods[i], &args, &solver);
      ASSERT_NOT_NULL(solver);

      /* The second solve starts at the exact solution. */
      HYPRE_IJVector x = create_test_ijvector_1x1(0.0);
      hypredrv_SolverSetupWithReuse(solver, NULL, A, b, x, NULL, NULL, 0);
      /* Nothing has been solved yet, so nothing can be reported as converged. */
      HYPRE_Int unsolved = 1;
      hypredrv_SolverGetConverged(solver, &unsolved);
      ASSERT_EQ(unsolved, 0);
      for (int repetition = 0; repetition < 2; repetition++)
      {
         ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, A, b, x, NULL) >= 0);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         HYPRE_Int  converged = 0;
         HYPRE_Real norm      = -1.0;
         hypredrv_SolverGetConverged(solver, &converged);
         hypredrv_SolverGetFinalRelativeResidualNorm(solver, &norm);
         ASSERT_EQ(converged, 1);
         ASSERT_EQ_DOUBLE(norm, 0.0, 1e-12);
      }

      hypredrv_SolverDestroy(&solver);
      HYPRE_IJVectorDestroy(x);
   }
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);

   /* PCG breakdown on an indefinite matrix with print_level=0 leaves hypre's
    * reported rel_residual_norm at 0.0; verify it is not reported as converged. */
   {
      HYPRE_IJMatrix A_neg = create_test_ijmatrix_1x1(-4.0);
      HYPRE_IJVector b_neg = create_test_ijvector_1x1(2.0);
      HYPRE_IJVector x_neg = create_test_ijvector_1x1(0.0);
      solver_args    args;
      hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
      args.pcg.print_level    = 0;
      hypredrv_Solver *solver = NULL;
      hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, &solver);
      ASSERT_NOT_NULL(solver);
      hypredrv_SolverSetupWithReuse(solver, NULL, A_neg, b_neg, x_neg, NULL, NULL, 0);
      ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, A_neg, b_neg, x_neg, NULL) >= 0);
      HYPRE_Int converged = 1;
      hypredrv_SolverGetConverged(solver, &converged);
      ASSERT_EQ(converged, 0);
      hypredrv_SolverDestroy(&solver);
      HYPRE_IJVectorDestroy(x_neg);
      HYPRE_IJVectorDestroy(b_neg);
      HYPRE_IJMatrixDestroy(A_neg);
   }

   /* A zero RHS with an exact zero initial guess converges cleanly. */
   {
      HYPRE_IJMatrix A_zero = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJVector b_zero = create_test_ijvector_1x1(0.0);
      HYPRE_IJVector x_zero = create_test_ijvector_1x1(0.0);
      solver_args    args;
      hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_GMRES, &args);
      hypredrv_Solver *solver = NULL;
      hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_GMRES, &args, &solver);
      ASSERT_NOT_NULL(solver);
      hypredrv_SolverSetupWithReuse(solver, NULL, A_zero, b_zero, x_zero, NULL, NULL, 0);
      ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, A_zero, b_zero, x_zero, NULL) >= 0);
      HYPRE_Int converged = 0;
      hypredrv_SolverGetConverged(solver, &converged);
      ASSERT_EQ(converged, 1);
      hypredrv_SolverDestroy(&solver);
      HYPRE_IJVectorDestroy(x_zero);
      HYPRE_IJVectorDestroy(b_zero);
      HYPRE_IJMatrixDestroy(A_zero);
   }
   TEST_HYPRE_FINALIZE();
}

static HYPRE_IJMatrix
create_test_diag_2x2(double d0, double d1)
{
   HYPRE_IJMatrix mat = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 1, 0, 1, &mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(mat), 0);
   HYPRE_Int    ncols[2]  = {1, 1};
   HYPRE_BigInt rows[2]   = {0, 1};
   HYPRE_Complex values[2] = {d0, d1};
   ASSERT_EQ(HYPRE_IJMatrixSetValues(mat, 2, ncols, rows, rows, values), 0);
   ASSERT_EQ(HYPRE_IJMatrixAssemble(mat), 0);
   return mat;
}

static HYPRE_IJVector
create_test_vector_2(double v0, double v1)
{
   HYPRE_IJVector vec = NULL;
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 1, &vec), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(vec, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize(vec), 0);
   HYPRE_BigInt idx[2] = {0, 1};
   HYPRE_Complex val[2] = {v0, v1};
   ASSERT_EQ(HYPRE_IJVectorSetValues(vec, 2, idx, val), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(vec), 0);
   return vec;
}

/* A reused solver must not trust counters left behind by the previous solve:
 * Krylov solvers that return early (exact start, zero RHS) keep the previous
 * iteration count, flag and final norm. A=diag(1,2), b=(1,2), max_iter=1. */
static void
test_hypredrv_SolverGetConverged_reuse_after_unconverged(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   HYPRE_IJMatrix A         = create_test_diag_2x2(1.0, 2.0);
   HYPRE_IJVector b         = create_test_vector_2(1.0, 2.0);
   HYPRE_IJVector b_zero    = create_test_vector_2(0.0, 0.0);
   const solver_t methods[] = {SOLVER_PCG, SOLVER_GMRES, SOLVER_FGMRES, SOLVER_BICGSTAB};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      solver_args args;
      hypredrv_SolverArgsSetDefaultsForMethod(methods[i], &args);
      switch (methods[i]) /* solver_args is a union: set the active member only */
      {
         case SOLVER_PCG:
            args.pcg.max_iter = 1;
            break;
         case SOLVER_GMRES:
            args.gmres.max_iter = 1;
            break;
         case SOLVER_FGMRES:
            args.fgmres.max_iter = 1;
            break;
         default:
            args.bicgstab.max_iter = 1;
            break;
      }
      hypredrv_Solver *solver = NULL;
      hypredrv_SolverCreate(MPI_COMM_SELF, methods[i], &args, &solver);
      ASSERT_NOT_NULL(solver);

      HYPRE_IJVector x = create_test_vector_2(0.0, 0.0);
      hypredrv_SolverSetupWithReuse(solver, NULL, A, b, x, NULL, NULL, 0);
      HYPRE_Int  converged = 1;
      HYPRE_Real norm      = -1.0;
      if (methods[i] != SOLVER_BICGSTAB) /* BiCGSTAB may finish in one step */
      {
         ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, A, b, x, NULL) >= 0);
         hypredrv_SolverGetConverged(solver, &converged);
         ASSERT_EQ(converged, 0);
      }

      /* Exact start: reported converged, with the verified (zero) norm. */
      HYPRE_IJVectorDestroy(x);
      x = create_test_vector_2(1.0, 1.0);
      ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, A, b, x, NULL) >= 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_SolverGetConverged(solver, &converged);
      hypredrv_SolverGetFinalRelativeResidualNorm(solver, &norm);
      ASSERT_EQ(converged, 1);
      ASSERT_EQ_DOUBLE(norm, 0.0, 1e-12);

      /* Zero RHS from a zero start also converges. */
      HYPRE_IJVectorDestroy(x);
      x = create_test_vector_2(0.0, 0.0);
      ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, A, b_zero, x, NULL) >= 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      converged = 0;
      hypredrv_SolverGetConverged(solver, &converged);
      ASSERT_EQ(converged, 1);

      hypredrv_SolverDestroy(&solver);
      HYPRE_IJVectorDestroy(x);
   }
   HYPRE_IJVectorDestroy(b_zero);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);
   TEST_HYPRE_FINALIZE();
}

/* A live solver picks up a new relative tolerance without being recreated:
 * unpreconditioned PCG on diag(1..n) stops much earlier at a loose tolerance. */
static void
test_hypredrv_SolverSetRelativeTol_live_solver(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   enum
   {
      n = 20
   };
   HYPRE_IJMatrix A = NULL;
   HYPRE_IJVector b = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, n - 1, 0, n - 1, &A), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(A), 0);
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, n - 1, &b), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize(b), 0);
   for (HYPRE_BigInt i = 0; i < n; i++)
   {
      HYPRE_Int ncols = 1;
      HYPRE_Complex diag = (HYPRE_Complex)(i + 1), one = 1.0;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(A, 1, &ncols, &i, &i, &diag), 0);
      ASSERT_EQ(HYPRE_IJVectorSetValues(b, 1, &i, &one), 0);
   }
   ASSERT_EQ(HYPRE_IJMatrixAssemble(A), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(b), 0);

   solver_args args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   args.pcg.relative_tol   = 0.5;
   args.pcg.max_iter       = 100;
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, &solver);
   ASSERT_NOT_NULL(solver);
   HYPRE_IJVector x = NULL;
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, n - 1, &x), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(x, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize(x), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(x), 0);
   hypredrv_SolverSetupWithReuse(solver, NULL, A, b, x, NULL, NULL, 0);

   HYPRE_Int loose_iters = hypredrv_SolverSolveOnly(solver, A, b, x, NULL);
   ASSERT_TRUE(loose_iters > 0);

   hypredrv_SolverSetRelativeTol(solver, 1e-10);
   void *x_par = NULL;
   ASSERT_EQ(HYPRE_IJVectorGetObject(x, &x_par), 0);
   ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)x_par, 0.0), 0);
   HYPRE_Int tight_iters = hypredrv_SolverSolveOnly(solver, A, b, x, NULL);
   ASSERT_TRUE(tight_iters > loose_iters);
   HYPRE_Int  converged = 0;
   HYPRE_Real norm      = 1.0;
   hypredrv_SolverGetConverged(solver, &converged);
   hypredrv_SolverGetFinalRelativeResidualNorm(solver, &norm);
   ASSERT_EQ(converged, 1);
   ASSERT_TRUE(norm <= 1e-10);

   hypredrv_SolverDestroy(&solver);
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);
   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverCreate_default_case(void)
{
   TEST_HYPRE_INIT();

   solver_args  args;
   hypredrv_Solver *solver = NULL;

   /* Test default case with invalid enum value */
   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverCreate(MPI_COMM_SELF, (solver_t)999, &args, &solver);
   ASSERT_NULL(solver);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);
   hypredrv_ErrorStateReset();

   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverDestroy_all_cases(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();

   solver_args  args;
   hypredrv_Solver *solver = NULL;

   /* Test PCG destroy */
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, &solver);
   ASSERT_NOT_NULL(solver);
   hypredrv_SolverDestroy(&solver);
   ASSERT_NULL(solver);

   /* Test GMRES destroy */
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_GMRES, &args);
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_GMRES, &args, &solver);
   ASSERT_NOT_NULL(solver);
   hypredrv_SolverDestroy(&solver);
   ASSERT_NULL(solver);

   /* Test FGMRES destroy */
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_FGMRES, &args);
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_FGMRES, &args, &solver);
   ASSERT_NOT_NULL(solver);
   hypredrv_SolverDestroy(&solver);
   ASSERT_NULL(solver);

   /* Test BiCGSTAB destroy */
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_BICGSTAB, &args);
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_BICGSTAB, &args, &solver);
   ASSERT_NOT_NULL(solver);
   hypredrv_SolverDestroy(&solver);
   ASSERT_NULL(solver);

   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverDestroy_null_solver(void)
{
   hypredrv_Solver *solver = NULL;

   /* Destroy with NULL should not crash */
   hypredrv_SolverDestroy(&solver);
   ASSERT_NULL(solver);
}

static void
test_hypredrv_SolverDestroy_null_solver_ptr(void)
{
   /* NULL solver pointer: log and return (hypredrv_SolverDestroy) */
   hypredrv_SolverDestroy(NULL);
}

static void
test_hypredrv_SolverSolveOnly_null_solver_and_null_matrix(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   solver_args args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, &solver);
   ASSERT_NOT_NULL(solver);

   ASSERT_EQ(hypredrv_SolverSolveOnly(NULL, NULL, NULL, NULL, NULL), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_SolverSolveOnly(solver, NULL, NULL, NULL, NULL), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_SolverDestroy(&solver);
   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverArgsSetDefaultsForMethod_and_schema(void)
{
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, NULL);

   StrIntMapArray type_map = hypredrv_SolverGetValidTypeIntMap();
   ASSERT_TRUE(type_map.size > 0);
   ASSERT_MAP_VALUE(type_map, "fgmres", (int)SOLVER_FGMRES);
   StrArray keys = hypredrv_SolverGetValidKeys();
   ASSERT_EQ(keys.size, type_map.size);

   solver_args args;
   memset(&args, 0, sizeof(args));
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_GMRES, &args);
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_FGMRES, &args);
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_BICGSTAB, &args);
   hypredrv_SolverArgsSetDefaultsForMethod((solver_t)999, &args);
}


static void
test_hypredrv_SolverCreate_default_case_comprehensive(void)
{
   TEST_HYPRE_INIT();

   solver_args args;

   /* Test multiple invalid solver types to exercise default case */
   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverCreate(MPI_COMM_SELF, (solver_t)999, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive()); /* Should set error for invalid solver */

   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverCreate(MPI_COMM_SELF, (solver_t)-1, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive()); /* Should set error for invalid solver */

   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverApply_error_cases(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x = create_test_ijvector_1x1(0.0);
   solver_args    args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, &solver);
   ASSERT_NOT_NULL(solver);

   hypredrv_ErrorStateReset();
   hypredrv_SolverApply(NULL, A, b, x, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorStateReset();
   hypredrv_SolverApply(solver, NULL, b, x, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorStateReset();
   hypredrv_SolverApply(solver, A, NULL, x, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorStateReset();
   hypredrv_SolverApply(solver, A, b, NULL, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_SolverDestroy(&solver);
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);
   TEST_HYPRE_FINALIZE();
}

/* The caller opens the "solve" annotation and SolverSolveTimed closes it, also
 * when it rejects its arguments. An open timer holds a negative start time. */
static void
test_hypredrv_SolverSolveTimed_closes_solve_annotation_on_rejection(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x = create_test_ijvector_1x1(0.0);
   solver_args    args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, &solver);
   ASSERT_NOT_NULL(solver);

   hypredrv_Solver *solvers[]  = {NULL, solver};
   HYPRE_IJMatrix   matrices[] = {A, NULL};
   for (size_t i = 0; i < sizeof(solvers) / sizeof(solvers[0]); i++)
   {
      Stats *stats = hypredrv_StatsCreate();
      ASSERT_NOT_NULL(stats);
      hypredrv_ErrorStateReset();
      hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_BEGIN, "solve");
      ASSERT_TRUE(hypredrv_StatsGetLastSolveTime(stats) < 0.0);
      ASSERT_EQ(hypredrv_SolverSolveTimed(solvers[i], matrices[i], b, x, NULL, stats),
                -1);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE(hypredrv_StatsGetLastSolveTime(stats) >= 0.0);
      hypredrv_StatsDestroy(&stats);
   }

   hypredrv_ErrorStateReset();
   hypredrv_SolverDestroy(&solver);
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);
   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverSetup_error_cases(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x = create_test_ijvector_1x1(0.0);
   solver_args    args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, &solver);
   ASSERT_NOT_NULL(solver);

   hypredrv_ErrorStateReset();
   hypredrv_SolverSetupWithReuse(NULL, NULL, A, b, x, NULL, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorStateReset();
   hypredrv_SolverSetupWithReuse(solver, NULL, NULL, b, x, NULL, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorStateReset();
   hypredrv_SolverSetupWithReuse(solver, NULL, A, NULL, x, NULL, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorStateReset();
   hypredrv_SolverSetupWithReuse(solver, NULL, A, b, NULL, NULL, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_SolverDestroy(&solver);
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);
   TEST_HYPRE_FINALIZE();
}

struct SolverLogContext
{
   hypredrv_Solver *solver;
   HYPRE_IJMatrix A;
   HYPRE_IJVector b;
   HYPRE_IJVector x;
};

static void
run_solver_failure_logging_capture(void *context)
{
   struct SolverLogContext *log_context = (struct SolverLogContext *)context;

   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverSetupWithReuse(log_context->solver, NULL, log_context->A,
                                 log_context->b, log_context->x, NULL, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(hypredrv_SolverSolveOnly(log_context->solver, log_context->A, log_context->b,
                                      log_context->x, NULL),
             -1);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   solver_args args;
   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_hypredrv_solver_failure_paths_emit_logs(void)
{
   TEST_HYPRE_INIT();

   setenv("HYPREDRV_LOG_LEVEL", "2", 1);
   hypredrv_LogInitializeFromEnv();

   HYPRE_IJMatrix A = NULL;
   HYPRE_IJVector b = NULL, x = NULL;
   HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 0, 0, 0, &A);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPRE_IJMatrixInitialize(A);
   HYPRE_IJMatrixAssemble(A);

   HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 0, &b);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);
   HYPRE_IJVectorInitialize(b);
   HYPRE_IJVectorAssemble(b);

   HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 0, &x);
   HYPRE_IJVectorSetObjectType(x, HYPRE_PARCSR);
   HYPRE_IJVectorInitialize(x);
   HYPRE_IJVectorAssemble(x);

   struct SolverLogContext context = {NULL, A, b, x};
   char                    output[16384];
   capture_stderr_output(run_solver_failure_logging_capture, &context, output,
                         sizeof(output));

   ASSERT_NOT_NULL(strstr(output, "solver setup failed: solver is NULL"));
   ASSERT_NOT_NULL(strstr(output, "solver solve failed: solver is NULL"));
   ASSERT_NOT_NULL(strstr(output, "solver create failed: solver_ptr is NULL"));

   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);

   hypredrv_LogReset();
   unsetenv("HYPREDRV_LOG_LEVEL");
   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverApply_zero_rhs_and_runtime_object_name(void)
{
   TEST_HYPRE_INIT();

   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(1.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(0.0);
   HYPRE_IJVector x = create_test_ijvector_1x1(0.0);

   Stats *st = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(st);
   st->ls_counter        = 2; /* hypredrv_StatsGetLinearSystemID -> 1 */
   st->object_name[0]    = '\0';
   st->runtime_object_id = 9;

   solver_args args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   args.pcg.max_iter = 10;

   hypredrv_Solver *solver = NULL;
   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, &solver);
   ASSERT_NOT_NULL(solver);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverSetupWithReuse(solver, NULL, A, b, x, NULL, st, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverApply(solver, A, b, x, NULL, st);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_SolverDestroy(&solver);
   hypredrv_StatsDestroy(&st);
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);
   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverSetupWithReuse_skip_precon_setup_detaches_stats(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();

   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x = create_test_ijvector_1x1(0.0);

   precon_args pc_args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &pc_args);
   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_SELF, PRECON_BOOMERAMG, &pc_args, NULL, NULL, &precon,
                         NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   Stats *st = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(st);
   st->ls_counter = 1;

   solver_args args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   args.pcg.max_iter = 5;

   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, &solver);
   ASSERT_NOT_NULL(solver);

   setenv("HYPREDRV_LOG_LEVEL", "3", 1);
   setenv("HYPREDRV_LOG_STREAM", "stderr", 1);
   hypredrv_LogInitializeFromEnv();

   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverSetupWithReuse(solver, precon, A, b, x, NULL, st, 1);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_SolverDestroy(&solver);
   hypredrv_StatsDestroy(&st);
   hypredrv_PreconDestroy(&precon, NULL, 0);

   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);

   hypredrv_LogReset();
   unsetenv("HYPREDRV_LOG_LEVEL");
   unsetenv("HYPREDRV_LOG_STREAM");
   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverDestroy_skipped_already_null_with_verbose_log(void)
{
   TEST_HYPRE_INIT();
   setenv("HYPREDRV_LOG_LEVEL", "3", 1);
   hypredrv_LogInitializeFromEnv();
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverDestroy(&solver);
   hypredrv_LogReset();
   unsetenv("HYPREDRV_LOG_LEVEL");
   TEST_HYPRE_FINALIZE();
}

static void
test_hypredrv_SolverApply_comm_resolve_uses_vector_when_matrix_null(void)
{
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();

   HYPRE_IJVector b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x = create_test_ijvector_1x1(0.0);
   solver_args    args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, SOLVER_PCG, &args, &solver);
   ASSERT_NOT_NULL(solver);

   Stats *st = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(st);

   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverApply(solver, NULL, b, x, NULL, st);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_SolverDestroy(&solver);
   hypredrv_StatsDestroy(&st);
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   TEST_HYPRE_FINALIZE();
}

/*-----------------------------------------------------------------------------
 * Solver-precon integration tests (from test_solver_precon_integration.c)
 *-----------------------------------------------------------------------------*/

static void
setup_ps3d10pt7_paths(char matrix_path[PATH_MAX], char rhs_path[PATH_MAX])
{
   char matrix_check[PATH_MAX];
   char rhs_check[PATH_MAX];

   snprintf(matrix_path, PATH_MAX, "%s/data/ps3d10pt7/np1/IJ.out.A",
            HYPREDRIVE_SOURCE_DIR);
   snprintf(rhs_path, PATH_MAX, "%s/data/ps3d10pt7/np1/IJ.out.b", HYPREDRIVE_SOURCE_DIR);
   snprintf(matrix_check, PATH_MAX, "%s/data/ps3d10pt7/np1/IJ.out.A.00000",
            HYPREDRIVE_SOURCE_DIR);
   snprintf(rhs_check, PATH_MAX, "%s/data/ps3d10pt7/np1/IJ.out.b.00000",
            HYPREDRIVE_SOURCE_DIR);
   TEST_REQUIRE_FILE(matrix_check);
   TEST_REQUIRE_FILE(rhs_check);
}

static void
test_solver_precon_combination(const char *solver_name, const char *precon_name)
{
   char matrix_path[PATH_MAX];
   char rhs_path[PATH_MAX];
   setup_ps3d10pt7_paths(matrix_path, rhs_path);

   HYPREDRV_Initialize();

   HYPREDRV_t obj = NULL;
   HYPREDRV_Create(MPI_COMM_SELF, &obj);

   char yaml_config[2 * PATH_MAX + 512];
   snprintf(yaml_config, sizeof(yaml_config),
            "general:\n"
            "  statistics: off\n"
            "linear_system:\n"
            "  matrix_filename: %s\n"
            "  rhs_filename: %s\n"
            "solver: %s\n"
            "preconditioner: %s\n",
            matrix_path, rhs_path, solver_name, precon_name);

   char *argv[] = {yaml_config};
   hypredrv_ErrorCodeResetAll();
   HYPREDRV_InputArgsParse(1, argv, obj);

   if (hypredrv_ErrorCodeActive())
   {
      HYPREDRV_Destroy(&obj);
      HYPREDRV_Finalize();
      return; /* Skip invalid combinations */
   }

   HYPREDRV_LinearSystemBuild(obj);

   /* Test create/setup/apply/destroy cycle */
   HYPREDRV_PreconCreate(obj);
   HYPREDRV_LinearSolverCreate(obj);
   HYPREDRV_LinearSolverSetup(obj);
   HYPREDRV_LinearSolverApply(obj);
   HYPREDRV_PreconDestroy(obj);
   HYPREDRV_LinearSolverDestroy(obj);

   HYPREDRV_Destroy(&obj);
   HYPREDRV_Finalize();
}

static void
test_all_solver_precon_combinations(void)
{
   const char *solvers[] = {"pcg", "gmres", "fgmres", "bicgstab"};
   const char *precons[] = {
      "amg",
      "ilu",
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      "fsai",
#endif
   };

   for (size_t i = 0; i < sizeof(solvers) / sizeof(solvers[0]); i++)
   {
      for (size_t j = 0; j < sizeof(precons) / sizeof(precons[0]); j++)
      {
         test_solver_precon_combination(solvers[i], precons[j]);
      }
   }
}

static void
test_solver_configuration_forms_and_quiet_defaults(void)
{
   const struct
   {
      const char *name;
      solver_t    method;
      size_t      print_offset;
   } methods[] = {
      {"pcg", SOLVER_PCG, offsetof(solver_args, pcg.print_level)},
      {"gmres", SOLVER_GMRES, offsetof(solver_args, gmres.print_level)},
      {"fgmres", SOLVER_FGMRES, offsetof(solver_args, fgmres.print_level)},
      {"bicgstab", SOLVER_BICGSTAB, offsetof(solver_args, bicgstab.print_level)},
   };
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      for (int form = 0; form < 3; form++)
      {
         YAMLnode *node = hypredrv_YAMLnodeCreate(form == 2 ? methods[i].name : "solver",
                                                  form == 0 ? methods[i].name : "", 0);
         if (form == 1)
            hypredrv_YAMLnodeAddChild(node,
                                      hypredrv_YAMLnodeCreate(methods[i].name, "", 1));
         solver_t    method = SOLVER_PCG;
         solver_args args;
         hypredrv_ErrorStateReset();
         ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&method, &args, node, NULL));
         ASSERT_EQ(method, methods[i].method);
         HYPRE_Int print_level;
         memcpy(&print_level, (const char *)&args + methods[i].print_offset,
                sizeof(print_level));
         ASSERT_EQ(print_level, form == 0 ? 0 : 1);
         hypredrv_YAMLnodeDestroy(node);
      }
   }
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

   /* Solver argument parsing tests */
   RUN_TEST(test_gmres_method_args_all_fields);
   RUN_TEST(test_solver_args_clear_inactive_union_bytes);
   RUN_TEST(test_dsuperlu_parallel_symbolic_requires_tree_ordering);
   RUN_TEST(test_pcg_method_args_all_fields);
   RUN_TEST(test_bicgstab_method_args_all_fields);
   RUN_TEST(test_fgmres_method_args_all_fields);
   RUN_TEST(test_hypredrv_ChebySetArgsFromYAML_all_fields);
   RUN_TEST(test_solver_method_args_reject_unknown_keys);
   RUN_TEST(test_solver_configuration_forms_and_quiet_defaults);
   RUN_TEST(test_hypredrv_ChebySetArgsFromYAML_unknown_key);
   RUN_TEST(test_BiCGSTABGetValidValues_void_branch);
   RUN_TEST(test_FGMRESGetValidValues_void_branch);
   RUN_TEST(test_hypredrv_ChebyGetValidValues_void_branch);

   /* Solver dispatch tests */
   RUN_TEST(test_hypredrv_SolverCreate_all_cases);
   RUN_TEST(test_hypredrv_SolverGetConverged_warm_start);
   RUN_TEST(test_hypredrv_SolverGetConverged_reuse_after_unconverged);
   RUN_TEST(test_hypredrv_SolverSetRelativeTol_live_solver);
   RUN_TEST(test_hypredrv_SolverCreate_default_case);
   RUN_TEST(test_hypredrv_SolverDestroy_all_cases);
   RUN_TEST(test_hypredrv_SolverDestroy_null_solver);
   RUN_TEST(test_hypredrv_SolverDestroy_null_solver_ptr);
   RUN_TEST(test_hypredrv_SolverSolveOnly_null_solver_and_null_matrix);
   RUN_TEST(test_hypredrv_SolverArgsSetDefaultsForMethod_and_schema);
   RUN_TEST(test_hypredrv_SolverCreate_default_case_comprehensive);
   RUN_TEST(test_hypredrv_SolverApply_error_cases);
   RUN_TEST(test_hypredrv_SolverSolveTimed_closes_solve_annotation_on_rejection);
   RUN_TEST(test_hypredrv_SolverSetup_error_cases);
   RUN_TEST(test_hypredrv_solver_failure_paths_emit_logs);
   RUN_TEST(test_hypredrv_SolverApply_zero_rhs_and_runtime_object_name);
   RUN_TEST(test_hypredrv_SolverSetupWithReuse_skip_precon_setup_detaches_stats);
   RUN_TEST(test_hypredrv_SolverDestroy_skipped_already_null_with_verbose_log);
   RUN_TEST(test_hypredrv_SolverApply_comm_resolve_uses_vector_when_matrix_null);

   /* Solver-precon integration tests */
   RUN_TEST(test_all_solver_precon_combinations);

   MPI_Finalize();
   return 0;
}
