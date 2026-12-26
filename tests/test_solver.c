#include <limits.h>
#include <mpi.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif

#include "HYPRE.h"
#include "HYPREDRV.h"
#include "_hypre_utilities.h"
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

static void
parse_solver_yaml_fields(const char *name, solver_t expected_method,
                         const keyval_pair *updates, size_t nupdates, solver_args *args)
{
   YAMLnode *parent = hypredrv_YAMLnodeCreate(name, "", 0);
   for (size_t i = 0; i < nupdates; i++)
   {
      hypredrv_YAMLnodeAddChild(parent,
                                make_scalar_node(updates[i].key, updates[i].value));
   }

   hypredrv_ErrorCodeResetAll();
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(args, parent, NULL));
   ASSERT_EQ(args->method, expected_method);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   for (YAMLnode *child = parent->children; child; child = child->next)
   {
      ASSERT_EQ(child->valid, YAML_NODE_VALID);
   }
   hypredrv_YAMLnodeDestroy(parent);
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
   ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
   ASSERT_EQ(args.method, SOLVER_GMRES);
   ASSERT_EQ(args.max_iter, 7);
   const unsigned char *bytes = (const unsigned char *)&args;
   for (size_t i = offsetof(solver_args, conv_fac_tol) + sizeof(args.conv_fac_tol);
        i < sizeof(args); i++)
      ASSERT_EQ(bytes[i], 0);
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
   solver_args args;
   ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&args, parent, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   char output[4096];
   capture_stderr_output(print_error_messages, NULL, output, sizeof(output));
   ASSERT_NOT_NULL(strstr(
      output, "parallel_symbolic requires column_permutation: natural or parmetis"));
   hypredrv_ErrorStateReset();
   hypredrv_YAMLnodeDestroy(parent);
}

static HYPRE_IJMatrix
create_test_diag_2x2(double d0, double d1)
{
   HYPRE_IJMatrix mat = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 1, 0, 1, &mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(mat), 0);
   HYPRE_Int     ncols[2]  = {1, 1};
   HYPRE_BigInt  rows[2]   = {0, 1};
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
   HYPRE_BigInt  idx[2] = {0, 1};
   HYPRE_Complex val[2] = {v0, v1};
   ASSERT_EQ(HYPRE_IJVectorSetValues(vec, 2, idx, val), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(vec), 0);
   return vec;
}

/*-----------------------------------------------------------------------------
 * Solver & Chebyshev argument parsing and schema tests
 *-----------------------------------------------------------------------------*/

static void
test_solver_method_args_and_schema(void)
{
   solver_args args;

   /* GMRES */
   static const keyval_pair gmres_updates[] = {
      {"min_iter", "2"},          {"max_iter", "75"},
      {"stop_crit", "1"},         {"skip_real_res_check", "1"},
      {"krylov_dim", "40"},       {"rel_change", "1"},
      {"logging", "0"},           {"print_level", "3"},
      {"relative_tol", "1.0e-7"}, {"absolute_tol", "0.5"},
      {"conv_fac_tol", "0.25"},
   };
   parse_solver_yaml_fields("gmres", SOLVER_GMRES, gmres_updates,
                            sizeof(gmres_updates) / sizeof(gmres_updates[0]), &args);
   ASSERT_EQ(args.min_iter, 2);
   ASSERT_EQ(args.max_iter, 75);
   ASSERT_EQ(args.stop_crit, 1);
   ASSERT_EQ(args.skip_real_res_check, 1);
   ASSERT_EQ(args.krylov_dim, 40);
   ASSERT_EQ(args.rel_change, 1);
   ASSERT_EQ(args.logging, 0);
   ASSERT_EQ(args.print_level, 3);
   ASSERT_EQ(args.relative_tol, (HYPRE_Real)1.0e-7L);
   ASSERT_EQ_DOUBLE(args.absolute_tol, 0.5, 1e-12);
   ASSERT_EQ_DOUBLE(args.conv_fac_tol, 0.25, 1e-12);

   StrArray gmres_keys = hypredrv_GMRESGetValidKeys();
   ASSERT_EQ_SIZE(gmres_keys.size, sizeof(gmres_updates) / sizeof(gmres_updates[0]));
   for (size_t i = 0; i < gmres_keys.size; i++)
      ASSERT_TRUE(hypredrv_StrArrayEntryExists(gmres_keys, gmres_updates[i].key));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(
      hypredrv_GMRESGetValidValues("skip_real_res_check"), "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(hypredrv_GMRESGetValidValues("rel_change"),
                                             "off", NULL));
   ASSERT_EQ(hypredrv_GMRESGetValidValues("unknown_key").size, 0);
   ASSERT_EQ(hypredrv_GMRESGetValidValues("max_iter").size, 0);

   /* PCG */
   static const keyval_pair pcg_updates[] = {
      {"max_iter", "150"},        {"two_norm", "0"},        {"stop_crit", "1"},
      {"rel_change", "1"},        {"print_level", "2"},     {"recompute_res", "1"},
      {"relative_tol", "9.0e-8"}, {"absolute_tol", "0.75"}, {"residual_tol", "0.33"},
      {"conv_fac_tol", "0.12"},
   };
   parse_solver_yaml_fields("pcg", SOLVER_PCG, pcg_updates,
                            sizeof(pcg_updates) / sizeof(pcg_updates[0]), &args);
   ASSERT_EQ(args.max_iter, 150);
   ASSERT_EQ(args.two_norm, 0);
   ASSERT_EQ(args.stop_crit, 1);
   ASSERT_EQ(args.rel_change, 1);
   ASSERT_EQ(args.print_level, 2);
   ASSERT_EQ(args.recompute_res, 1);
   ASSERT_EQ(args.relative_tol, (HYPRE_Real)9.0e-8L);
   ASSERT_EQ_DOUBLE(args.absolute_tol, 0.75, 1e-12);
   ASSERT_EQ(args.residual_tol, (HYPRE_Real)0.33L);
   ASSERT_EQ(args.conv_fac_tol, (HYPRE_Real)0.12L);

   ASSERT_TRUE(
      hypredrv_StrIntMapArrayLookup(hypredrv_PCGGetValidValues("two_norm"), "on", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(hypredrv_PCGGetValidValues("stop_crit"),
                                             "off", NULL));
   ASSERT_TRUE(hypredrv_StrIntMapArrayLookup(hypredrv_PCGGetValidValues("rel_change"),
                                             "on", NULL));
   ASSERT_EQ(hypredrv_PCGGetValidValues("unknown_key").size, 0);
   ASSERT_EQ(hypredrv_PCGGetValidValues("max_iter").size, 0);

   /* BiCGSTAB */
   static const keyval_pair bicg_updates[] = {
      {"min_iter", "3"},        {"max_iter", "120"},      {"stop_crit", "1"},
      {"logging", "0"},         {"print_level", "4"},     {"relative_tol", "5.0e-7"},
      {"absolute_tol", "0.21"}, {"conv_fac_tol", "0.09"},
   };
   parse_solver_yaml_fields("bicgstab", SOLVER_BICGSTAB, bicg_updates,
                            sizeof(bicg_updates) / sizeof(bicg_updates[0]), &args);
   ASSERT_EQ(args.min_iter, 3);
   ASSERT_EQ(args.max_iter, 120);
   ASSERT_EQ(args.stop_crit, 1);
   ASSERT_EQ(args.logging, 0);
   ASSERT_EQ(args.print_level, 4);
   ASSERT_EQ(args.relative_tol, (HYPRE_Real)5.0e-7L);
   ASSERT_EQ(args.absolute_tol, (HYPRE_Real)0.21L);
   ASSERT_EQ(args.conv_fac_tol, (HYPRE_Real)0.09L);
   ASSERT_EQ(hypredrv_BiCGSTABGetValidValues("unknown_key").size, 0);
   ASSERT_EQ(hypredrv_BiCGSTABGetValidValues("max_iter").size, 0);

   /* FGMRES */
   static const keyval_pair fgmres_updates[] = {
      {"min_iter", "1"},       {"max_iter", "200"},  {"krylov_dim", "25"},
      {"logging", "1"},        {"print_level", "2"}, {"relative_tol", "1.0e-8"},
      {"absolute_tol", "0.1"},
   };
   parse_solver_yaml_fields("fgmres", SOLVER_FGMRES, fgmres_updates,
                            sizeof(fgmres_updates) / sizeof(fgmres_updates[0]), &args);
   ASSERT_EQ(args.min_iter, 1);
   ASSERT_EQ(args.max_iter, 200);
   ASSERT_EQ(args.krylov_dim, 25);
   ASSERT_EQ(args.logging, 1);
   ASSERT_EQ(args.print_level, 2);
   ASSERT_EQ(args.relative_tol, (HYPRE_Real)1.0e-8L);
   ASSERT_EQ(args.absolute_tol, (HYPRE_Real)0.1L);
   StrArray fgmres_keys = hypredrv_FGMRESGetValidKeys();
   ASSERT_EQ_SIZE(fgmres_keys.size, sizeof(fgmres_updates) / sizeof(fgmres_updates[0]));
   for (size_t i = 0; i < fgmres_keys.size; i++)
      ASSERT_TRUE(hypredrv_StrArrayEntryExists(fgmres_keys, fgmres_updates[i].key));
   ASSERT_EQ(hypredrv_FGMRESGetValidValues("unknown_key").size, 0);

   /* Unknown key rejection + YAML configuration forms & quiet defaults */
   const struct
   {
      const char *name;
      solver_t    method;
   } methods[] = {
      {"pcg", SOLVER_PCG},
      {"gmres", SOLVER_GMRES},
      {"fgmres", SOLVER_FGMRES},
      {"bicgstab", SOLVER_BICGSTAB},
   };
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      solver_args original = {.method = SOLVER_BICGSTAB};
      solver_args before   = original;
      YAMLnode   *body     = hypredrv_YAMLnodeCreate(methods[i].name, "", 0);
      YAMLnode   *known    = make_scalar_node("max_iter", "17");
      YAMLnode   *unk      = make_scalar_node("unknown_key", "value");
      hypredrv_YAMLnodeAddChild(body, known);
      hypredrv_YAMLnodeAddChild(body, unk);
      hypredrv_ErrorCodeResetAll();
      ASSERT_FALSE(hypredrv_SolverSetArgsFromYAML(&original, body, NULL));
      ASSERT_EQ(original.method, SOLVER_BICGSTAB);
      ASSERT_EQ(known->valid, YAML_NODE_VALID);
      ASSERT_EQ(unk->valid, YAML_NODE_INVALID_KEY);
      ASSERT_TRUE(hypredrv_StrArrayEntryExists(unk->avail_keys, "max_iter"));
      ASSERT_FALSE(hypredrv_StrArrayEntryExists(unk->avail_keys, "unknown_key"));
      ASSERT_EQ(memcmp(&original, &before, sizeof(original)), 0);
      hypredrv_YAMLnodeDestroy(body);

      for (int form = 0; form < 3; form++)
      {
         YAMLnode *node = hypredrv_YAMLnodeCreate(form == 2 ? methods[i].name : "solver",
                                                  form == 0 ? methods[i].name : "", 0);
         if (form == 1)
         {
            hypredrv_YAMLnodeAddChild(node,
                                      hypredrv_YAMLnodeCreate(methods[i].name, "", 1));
         }
         hypredrv_ErrorStateReset();
         ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&args, node, NULL));
         ASSERT_EQ(args.method, methods[i].method);
         ASSERT_EQ(args.print_level, (form == 0) ? 0 : 1);
         hypredrv_YAMLnodeDestroy(node);
      }
   }

   /* Solver schema & defaults */
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, NULL);
   StrIntMapArray type_map = hypredrv_SolverGetValidTypeIntMap();
   ASSERT_TRUE(type_map.size > 0);
   ASSERT_MAP_VALUE(type_map, "fgmres", (int)SOLVER_FGMRES);
   ASSERT_EQ(hypredrv_SolverGetValidKeys().size, type_map.size);
   memset(&args, 0, sizeof(args));
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_GMRES, &args);
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_FGMRES, &args);
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_BICGSTAB, &args);
   hypredrv_SolverArgsSetDefaultsForMethod((solver_t)999, &args);
}

static void
test_cheby_args_and_schema(void)
{
   static const keyval_pair updates[] = {
      {"order", "3"}, {"eig_est", "15"},   {"variant", "1"},
      {"scale", "2"}, {"fraction", "0.4"},
   };
   Cheby_args args;
   hypredrv_FieldDefaults(&hypredrv_ChebySchema, &args);

   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      YAMLnode *node   = hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0);
      YAMLnode  method = {.children = node};
      hypredrv_FieldParse(&hypredrv_ChebySchema, &args, &method, NULL);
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
      ASSERT_TRUE(hypredrv_StrArrayEntryExists(keys, updates[i].key));
   ASSERT_EQ(hypredrv_ChebyGetValidValues("unknown_key").size, 0);
   ASSERT_EQ(hypredrv_ChebyGetValidValues("order").size, 0);

   YAMLnode *parent = hypredrv_YAMLnodeCreate("cheby", "", 0);
   for (size_t i = 0; i < sizeof(updates) / sizeof(updates[0]); i++)
   {
      hypredrv_YAMLnodeAddChild(
         parent, hypredrv_YAMLnodeCreate(updates[i].key, updates[i].value, 0));
   }
   Cheby_args args_from_yaml;
   hypredrv_FieldDefaults(&hypredrv_ChebySchema, &args_from_yaml);
   hypredrv_FieldSetNested(&hypredrv_ChebySchema, &args_from_yaml, parent);
   hypredrv_YAMLnodeDestroy(parent);
   ASSERT_EQ(args_from_yaml.order, 3);
   ASSERT_EQ(args_from_yaml.fraction, (HYPRE_Real)0.4L);

   int       original_order = args.order;
   YAMLnode *unknown_node   = hypredrv_YAMLnodeCreate("unknown_key", "value", 0);
   YAMLnode  method         = {.children = unknown_node};
   hypredrv_ErrorCodeResetAll();
   hypredrv_FieldParse(&hypredrv_ChebySchema, &args, &method, NULL);
   ASSERT_EQ(unknown_node->valid, YAML_NODE_INVALID_KEY);
   ASSERT_EQ(args.order, original_order);
   hypredrv_YAMLnodeDestroy(unknown_node);
}

/*-----------------------------------------------------------------------------
 * Solver lifecycle, convergence, reuse, and live tolerance tests
 *-----------------------------------------------------------------------------*/

static void
test_solver_create_solve_destroy_all_methods(void)
{
   hypredrv_ErrorStateReset();
   HYPRE_IJMatrix A         = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector b         = create_test_ijvector_1x1(2.0);
   const solver_t methods[] = {SOLVER_PCG, SOLVER_GMRES, SOLVER_FGMRES, SOLVER_BICGSTAB};

   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      solver_args args;
      hypredrv_SolverArgsSetDefaultsForMethod(methods[i], &args);
      hypredrv_Solver *solver = NULL;
      hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, &solver);
      ASSERT_NOT_NULL(solver);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());

      /* Configuration storage can change once the native runtime is created. */
      memset(&args, 0, sizeof(args));
      HYPRE_IJVector x = create_test_ijvector_1x1(0.0);
      hypredrv_SolverSetupWithReuse(solver, NULL, (HYPRE_Matrix)A, (HYPRE_Matrix)A,
                                    (HYPRE_Vector)b, (HYPRE_Vector)x, NULL, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());

      /* Unsolved solver must report converged == 0. */
      HYPRE_Int unsolved = 1;
      hypredrv_SolverGetConverged(solver, &unsolved);
      ASSERT_EQ(unsolved, 0);

      /* First solve from zero; second solve starts at the exact solution. */
      for (int rep = 0; rep < 2; rep++)
      {
         ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, (HYPRE_Matrix)A, (HYPRE_Vector)b,
                                              (HYPRE_Vector)x, NULL) >= 0);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         HYPRE_Int  converged = 0;
         HYPRE_Real norm      = -1.0;
         hypredrv_SolverGetConverged(solver, &converged);
         hypredrv_SolverGetFinalRelativeResidualNorm(solver, &norm);
         ASSERT_EQ(converged, 1);
         ASSERT_EQ_DOUBLE(norm, 0.0, 1e-12);
      }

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

   /* PCG breakdown on an indefinite matrix with print_level=0 must not report converged.
    */
   {
      HYPRE_IJMatrix A_neg = create_test_ijmatrix_1x1(-4.0);
      HYPRE_IJVector x_neg = create_test_ijvector_1x1(0.0);
      solver_args    args;
      hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
      args.print_level        = 0;
      hypredrv_Solver *solver = NULL;
      hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, &solver);
      ASSERT_NOT_NULL(solver);
      hypredrv_SolverSetupWithReuse(solver, NULL, (HYPRE_Matrix)A_neg,
                                    (HYPRE_Matrix)A_neg, (HYPRE_Vector)b,
                                    (HYPRE_Vector)x_neg, NULL, NULL, 0);
      ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, (HYPRE_Matrix)A_neg, (HYPRE_Vector)b,
                                           (HYPRE_Vector)x_neg, NULL) >= 0);
      HYPRE_Int converged = 1;
      hypredrv_SolverGetConverged(solver, &converged);
      ASSERT_EQ(converged, 0);
      hypredrv_SolverDestroy(&solver);
      HYPRE_IJVectorDestroy(x_neg);
      HYPRE_IJMatrixDestroy(A_neg);
   }

   /* Zero RHS with zero initial guess converges cleanly. */
   {
      HYPRE_IJVector b_zero = create_test_ijvector_1x1(0.0);
      HYPRE_IJVector x_zero = create_test_ijvector_1x1(0.0);
      solver_args    args;
      hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_GMRES, &args);
      hypredrv_Solver *solver = NULL;
      hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, &solver);
      ASSERT_NOT_NULL(solver);
      hypredrv_SolverSetupWithReuse(solver, NULL, (HYPRE_Matrix)A, (HYPRE_Matrix)A,
                                    (HYPRE_Vector)b_zero, (HYPRE_Vector)x_zero, NULL,
                                    NULL, 0);
      ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, (HYPRE_Matrix)A, (HYPRE_Vector)b_zero,
                                           (HYPRE_Vector)x_zero, NULL) >= 0);
      HYPRE_Int converged = 0;
      hypredrv_SolverGetConverged(solver, &converged);
      ASSERT_EQ(converged, 1);
      hypredrv_SolverDestroy(&solver);
      HYPRE_IJVectorDestroy(x_zero);
      HYPRE_IJVectorDestroy(b_zero);
   }

   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);
}

static void
test_solver_reuse_and_live_relative_tol(void)
{
   hypredrv_ErrorStateReset();

   /* Reused solver must not trust stale counters left by a previous unconverged solve. */
   HYPRE_IJMatrix A         = create_test_diag_2x2(1.0, 2.0);
   HYPRE_IJVector b         = create_test_vector_2(1.0, 2.0);
   HYPRE_IJVector b_zero    = create_test_vector_2(0.0, 0.0);
   const solver_t methods[] = {SOLVER_PCG, SOLVER_GMRES, SOLVER_FGMRES, SOLVER_BICGSTAB};

   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      solver_args args;
      hypredrv_SolverArgsSetDefaultsForMethod(methods[i], &args);
      args.max_iter           = 1;
      hypredrv_Solver *solver = NULL;
      hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, &solver);
      ASSERT_NOT_NULL(solver);

      HYPRE_IJVector x = create_test_vector_2(0.0, 0.0);
      hypredrv_SolverSetupWithReuse(solver, NULL, (HYPRE_Matrix)A, (HYPRE_Matrix)A,
                                    (HYPRE_Vector)b, (HYPRE_Vector)x, NULL, NULL, 0);
      HYPRE_Int  converged = 1;
      HYPRE_Real norm      = -1.0;
      if (methods[i] != SOLVER_BICGSTAB)
      {
         ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, (HYPRE_Matrix)A, (HYPRE_Vector)b,
                                              (HYPRE_Vector)x, NULL) >= 0);
         hypredrv_SolverGetConverged(solver, &converged);
         ASSERT_EQ(converged, 0);
      }

      HYPRE_IJVectorDestroy(x);
      x = create_test_vector_2(1.0, 1.0);
      ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, (HYPRE_Matrix)A, (HYPRE_Vector)b,
                                           (HYPRE_Vector)x, NULL) >= 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_SolverGetConverged(solver, &converged);
      hypredrv_SolverGetFinalRelativeResidualNorm(solver, &norm);
      ASSERT_EQ(converged, 1);
      ASSERT_EQ_DOUBLE(norm, 0.0, 1e-12);

      HYPRE_IJVectorDestroy(x);
      x = create_test_vector_2(0.0, 0.0);
      ASSERT_TRUE(hypredrv_SolverSolveOnly(solver, (HYPRE_Matrix)A, (HYPRE_Vector)b_zero,
                                           (HYPRE_Vector)x, NULL) >= 0);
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

   /* Live solver picks up a tighter relative tolerance without recreation. */
   enum
   {
      n = 20
   };
   HYPRE_IJMatrix A20 = NULL;
   HYPRE_IJVector b20 = NULL, x20 = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, n - 1, 0, n - 1, &A20), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(A20, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(A20), 0);
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, n - 1, &b20), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(b20, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize(b20), 0);
   for (HYPRE_BigInt i = 0; i < n; i++)
   {
      HYPRE_Int     ncols = 1;
      HYPRE_Complex diag = (HYPRE_Complex)(i + 1), one = 1.0;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(A20, 1, &ncols, &i, &i, &diag), 0);
      ASSERT_EQ(HYPRE_IJVectorSetValues(b20, 1, &i, &one), 0);
   }
   ASSERT_EQ(HYPRE_IJMatrixAssemble(A20), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(b20), 0);
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, n - 1, &x20), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(x20, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize(x20), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(x20), 0);

   solver_args args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   args.relative_tol       = 0.5;
   args.max_iter           = 100;
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, &solver);
   ASSERT_NOT_NULL(solver);
   hypredrv_SolverSetupWithReuse(solver, NULL, (HYPRE_Matrix)A20, (HYPRE_Matrix)A20,
                                 (HYPRE_Vector)b20, (HYPRE_Vector)x20, NULL, NULL, 0);

   HYPRE_Int loose_iters = hypredrv_SolverSolveOnly(
      solver, (HYPRE_Matrix)A20, (HYPRE_Vector)b20, (HYPRE_Vector)x20, NULL);
   ASSERT_TRUE(loose_iters > 0);

   hypredrv_SolverSetRelativeTol(solver, 1e-10);
   void *x_par = NULL;
   ASSERT_EQ(HYPRE_IJVectorGetObject(x20, &x_par), 0);
   ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)x_par, 0.0), 0);
   HYPRE_Int tight_iters = hypredrv_SolverSolveOnly(
      solver, (HYPRE_Matrix)A20, (HYPRE_Vector)b20, (HYPRE_Vector)x20, NULL);
   ASSERT_TRUE(tight_iters > loose_iters);
   HYPRE_Int  converged = 0;
   HYPRE_Real norm      = 1.0;
   hypredrv_SolverGetConverged(solver, &converged);
   hypredrv_SolverGetFinalRelativeResidualNorm(solver, &norm);
   ASSERT_EQ(converged, 1);
   ASSERT_TRUE(norm <= 1e-10);

   hypredrv_SolverDestroy(&solver);
   HYPRE_IJVectorDestroy(x20);
   HYPRE_IJVectorDestroy(b20);
   HYPRE_IJMatrixDestroy(A20);
}

struct SolverLogContext
{
   hypredrv_Solver *solver;
   HYPRE_IJMatrix   A;
   HYPRE_IJVector   b;
   HYPRE_IJVector   x;
};

static void
run_solver_failure_logging_capture(void *context)
{
   struct SolverLogContext *ctx = (struct SolverLogContext *)context;

   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverSetupWithReuse(ctx->solver, NULL, (HYPRE_Matrix)ctx->A,
                                 (HYPRE_Matrix)ctx->A, (HYPRE_Vector)ctx->b,
                                 (HYPRE_Vector)ctx->x, NULL, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(hypredrv_SolverSolveOnly(ctx->solver, (HYPRE_Matrix)ctx->A,
                                      (HYPRE_Vector)ctx->b, (HYPRE_Vector)ctx->x, NULL),
             -1);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   solver_args args;
   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
}

static void
test_solver_error_and_logging_paths(void)
{
   hypredrv_ErrorStateReset();
   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x = create_test_ijvector_1x1(0.0);

   /* Invalid enum + NULL solver_ptr on create; NULL destroy paths */
   solver_args      args   = {.method = (solver_t)999};
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, &solver);
   ASSERT_NULL(solver);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);

   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_SolverDestroy(NULL);
   hypredrv_SolverDestroy(&solver);

   hypredrv_ErrorStateReset();
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, &solver);
   ASSERT_NOT_NULL(solver);

   /* SolveOnly NULL checks */
   ASSERT_EQ(hypredrv_SolverSolveOnly(NULL, NULL, NULL, NULL, NULL), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_SolverSolveOnly(solver, NULL, NULL, NULL, NULL), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   /* SetupWithReuse NULL argument checks */
   hypredrv_ErrorStateReset();
   hypredrv_SolverSetupWithReuse(NULL, NULL, (HYPRE_Matrix)A, (HYPRE_Matrix)A,
                                 (HYPRE_Vector)b, (HYPRE_Vector)x, NULL, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_SolverSetupWithReuse(solver, NULL, NULL, NULL, (HYPRE_Vector)b,
                                 (HYPRE_Vector)x, NULL, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_SolverSetupWithReuse(solver, NULL, (HYPRE_Matrix)A, (HYPRE_Matrix)A, NULL,
                                 (HYPRE_Vector)x, NULL, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_SolverSetupWithReuse(solver, NULL, (HYPRE_Matrix)A, (HYPRE_Matrix)A,
                                 (HYPRE_Vector)b, NULL, NULL, NULL, 0);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   /* SolverApply NULL argument checks (with NULL stats and non-NULL stats) */
   hypredrv_ErrorStateReset();
   hypredrv_SolverApply(NULL, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x, NULL,
                        NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_SolverApply(solver, NULL, (HYPRE_Vector)b, (HYPRE_Vector)x, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_SolverApply(solver, (HYPRE_Matrix)A, NULL, (HYPRE_Vector)x, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_SolverApply(solver, (HYPRE_Matrix)A, (HYPRE_Vector)b, NULL, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   /* Failure logging + verbose destroy-when-already-NULL */
   setenv("HYPREDRV_LOG_LEVEL", "3", 1);
   hypredrv_LogInitializeFromEnv();

   struct SolverLogContext ctx = {NULL, A, b, x};
   char                    output[16384];
   capture_stderr_output(run_solver_failure_logging_capture, &ctx, output,
                         sizeof(output));
   ASSERT_NOT_NULL(strstr(output, "solver setup failed: solver is NULL"));
   ASSERT_NOT_NULL(strstr(output, "solver solve failed: solver is NULL"));
   ASSERT_NOT_NULL(strstr(output, "solver create failed: solver_ptr is NULL"));

   hypredrv_Solver *null_solver = NULL;
   hypredrv_SolverDestroy(&null_solver);

   hypredrv_LogReset();
   unsetenv("HYPREDRV_LOG_LEVEL");

   /* Also verify NULL-matrix SolverApply with stats while logging is disabled */
   Stats *st = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(st);
   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverApply(solver, NULL, (HYPRE_Vector)b, (HYPRE_Vector)x, NULL, st);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_StatsDestroy(&st);

   hypredrv_SolverDestroy(&solver);
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJMatrixDestroy(A);
}

static void
test_solver_stats_and_skip_precon_setup(void)
{
   hypredrv_ErrorStateReset();
   HYPRE_IJMatrix A      = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector b_zero = create_test_ijvector_1x1(0.0);
   HYPRE_IJVector b_one  = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x      = create_test_ijvector_1x1(0.0);

   /* Zero RHS with runtime_object_id fallback name in stats */
   Stats *st = hypredrv_StatsCreate();
   ASSERT_NOT_NULL(st);
   st->ls_counter        = 2;
   st->object_name[0]    = '\0';
   st->runtime_object_id = 9;

   solver_args args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   args.max_iter           = 10;
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, &solver);
   ASSERT_NOT_NULL(solver);

   hypredrv_SolverSetupWithReuse(solver, NULL, (HYPRE_Matrix)A, (HYPRE_Matrix)A,
                                 (HYPRE_Vector)b_zero, (HYPRE_Vector)x, NULL, st, 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_SolverApply(solver, (HYPRE_Matrix)A, (HYPRE_Vector)b_zero, (HYPRE_Vector)x,
                        NULL, st);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   /* skip_precon_setup=1 detaches stats with verbose logging */
   precon_args pc_args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &pc_args);
   HYPRE_Precon precon = NULL;
   hypredrv_PreconCreate(MPI_COMM_SELF, &pc_args, NULL, NULL, &precon, NULL, 0, NULL);
   ASSERT_NOT_NULL(precon);

   st->ls_counter = 1;
   setenv("HYPREDRV_LOG_LEVEL", "3", 1);
   setenv("HYPREDRV_LOG_STREAM", "stderr", 1);
   hypredrv_LogInitializeFromEnv();

   hypredrv_ErrorCodeResetAll();
   hypredrv_SolverSetupWithReuse(solver, precon, (HYPRE_Matrix)A, (HYPRE_Matrix)A,
                                 (HYPRE_Vector)b_one, (HYPRE_Vector)x, NULL, st, 1);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypredrv_LogReset();
   unsetenv("HYPREDRV_LOG_LEVEL");
   unsetenv("HYPREDRV_LOG_STREAM");

   hypredrv_SolverDestroy(&solver);
   hypredrv_PreconDestroy(&precon, NULL, 0);
   hypredrv_StatsDestroy(&st);
   HYPRE_IJVectorDestroy(x);
   HYPRE_IJVectorDestroy(b_one);
   HYPRE_IJVectorDestroy(b_zero);
   HYPRE_IJMatrixDestroy(A);
}

/*-----------------------------------------------------------------------------
 * Nested Krylov tests
 *-----------------------------------------------------------------------------*/

static YAMLnode *
add_nested_yaml_child(YAMLnode *parent, const char *key, const char *val, int level)
{
   YAMLnode *child = hypredrv_YAMLnodeCreate(key, val, level);
   hypredrv_YAMLnodeAddChild(parent, child);
   return child;
}

static void
configure_nested_solver(NestedKrylov_args *nk, solver_t method)
{
   hypredrv_NestedKrylovSetDefaultArgs(nk);
   nk->is_set = 1;
   hypredrv_SolverArgsSetDefaultsForMethod(method, &nk->solver);
   nk->solver.max_iter = 20;
}

static void
run_nested_lifecycle_variant(solver_t method, int has_precon, precon_t precon_method,
                             int check_full_contracts)
{
   NestedKrylov_args nk;
   configure_nested_solver(&nk, method);
   if (has_precon)
   {
      nk.has_precon    = 1;
      nk.precon.method = precon_method;
      hypredrv_PreconArgsSetDefaultsForMethod(precon_method, &nk.precon);
      if (precon_method == PRECON_BOOMERAMG) nk.precon.amg.max_iter = 1;
   }

   IntArray *dofmap       = NULL;
   int       build_dofmap = has_precon;
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   if (precon_method == PRECON_SCHWARZ) build_dofmap = 0;
#endif
   if (build_dofmap)
   {
      const int map[1] = {0};
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
      ASSERT_NOT_NULL(dofmap);
   }

   hypredrv_ErrorCodeResetAll();
   ASSERT_TRUE(hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL));
   if (hypredrv_ErrorCodeActive())
   {
      hypredrv_IntArrayDestroy(&dofmap);
      return;
   }
   ASSERT_NOT_NULL(nk.runtime);
   ASSERT_FALSE(nk.base.is_setup);

   HYPRE_PtrToSolverFcn setup = hypredrv_NestedKrylovSetup;
   HYPRE_PtrToSolverFcn solve = hypredrv_NestedKrylovSolve;
#if HYPRE_CHECK_MIN_VERSION(30100, 0)
   hypre_Solver *native = (hypre_Solver *)&nk;
   if (check_full_contracts)
   {
      setup = hypre_SolverSetup(native);
      solve = hypre_SolverSolve(native);
   }
#endif

   HYPRE_IJMatrix ij_A  = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector ij_b  = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector ij_x  = create_test_ijvector_1x1(0.0);
   void          *par_A = NULL, *par_b = NULL, *par_x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &par_A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_b, &par_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_x, &par_x), 0);

   if (check_full_contracts)
   {
      hypredrv_ErrorCodeResetAll();
      ASSERT_NE(solve((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A, (HYPRE_Vector)par_b,
                      (HYPRE_Vector)par_x),
                0);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      ASSERT_FALSE(nk.base.is_setup);
   }

   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(setup((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A, (HYPRE_Vector)par_b,
                   (HYPRE_Vector)par_x),
             0);
   ASSERT_TRUE(nk.base.is_setup);

   if (check_full_contracts)
   {
      const void *original_runtime = nk.runtime;
      ASSERT_TRUE(hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL));
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_PTR_EQ(nk.runtime, original_runtime);
      ASSERT_TRUE(nk.base.is_setup);

      hypredrv_ErrorCodeResetAll();
      ASSERT_EQ(solve((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A, (HYPRE_Vector)par_b,
                      (HYPRE_Vector)par_x),
                0);

      nk.solver.method = (solver_t)999;
      ASSERT_TRUE(hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL));
      ASSERT_PTR_EQ(nk.runtime, original_runtime);
      ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)par_x, 0.0), 0);
      ASSERT_EQ(solve((HYPRE_Solver)&nk, NULL, (HYPRE_Vector)par_b, (HYPRE_Vector)par_x),
                0);
      HYPRE_BigInt  index = 0;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(ij_x, 1, &index, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-10);
#if HYPRE_CHECK_MIN_VERSION(30100, 0)
      ASSERT_EQ(hypre_SolverDestroy(native)((HYPRE_Solver)&nk), 0);
#else
      hypredrv_NestedKrylovDestroy(&nk);
#endif
      ASSERT_NULL(nk.runtime);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_FALSE(hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);
      ASSERT_NULL(nk.runtime);
      hypredrv_ErrorCodeResetAll();
   }
   else
   {
      ASSERT_EQ(solve((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A, (HYPRE_Vector)par_b,
                      (HYPRE_Vector)par_x),
                0);
      hypredrv_NestedKrylovDestroy(&nk);
      ASSERT_NULL(nk.runtime);
   }

   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_x), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
   hypredrv_IntArrayDestroy(&dofmap);
}

static void
test_nested_krylov_null_invalid_and_setup_without_vectors(void)
{
   hypredrv_NestedKrylovSetDefaultArgs(NULL);
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("gmres", "", 0);
      add_nested_yaml_child(solver, "max_iter", "2", 1);
      hypredrv_NestedKrylovSetArgsFromYAML(NULL, solver);
      hypredrv_YAMLnodeDestroy(solver);
   }

   NestedKrylov_args nk;
   hypredrv_NestedKrylovSetDefaultArgs(&nk);

   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, NULL, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorCodeResetAll();

   nk.is_set = 0;
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, NULL, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(nk.runtime);

   configure_nested_solver(&nk, SOLVER_GMRES);
   hypredrv_ErrorCodeResetAll();
   ASSERT_NE(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, NULL, NULL, NULL), 0);
   hypredrv_ErrorCodeResetAll();
   ASSERT_NE(hypredrv_NestedKrylovSolve((HYPRE_Solver)&nk, NULL, NULL, NULL), 0);
   hypredrv_ErrorCodeResetAll();
   ASSERT_NE(hypredrv_NestedKrylovSetup(NULL, NULL, NULL, NULL), 0);
   hypredrv_ErrorCodeResetAll();
   ASSERT_NE(hypredrv_NestedKrylovSolve(NULL, NULL, NULL, NULL), 0);

   configure_nested_solver(&nk, SOLVER_GMRES);
   nk.solver.method = (solver_t)999;
   nk.has_precon    = 1;
   nk.precon.method = PRECON_BOOMERAMG;
   hypredrv_PreconArgsSetDefaultsForMethod(nk.precon.method, &nk.precon);
   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);
   ASSERT_NULL(nk.runtime);
   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovDestroy(NULL);

   configure_nested_solver(&nk, SOLVER_GMRES);
   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, NULL, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_IJMatrix ij_A  = create_test_ijmatrix_1x1(4.0);
   void          *par_A = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &par_A), 0);
   ASSERT_EQ(
      hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A, NULL, NULL), 0);
   ASSERT_TRUE(nk.base.is_setup);
   hypredrv_NestedKrylovDestroy(&nk);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
}

/* Nested runtimes are ParCSR-only: standalone Struct/SStruct solvers and Struct/SStruct
 * preconditioners are rejected at parse, leaving the arguments unset. */
static void
test_nested_krylov_rejects_structured_methods(void)
{
   const char *names[] = {"pfmg", "smg", "syspfmg", "split", "ssamg"};
   for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
   {
      for (int as_precon = 0; as_precon < 2; as_precon++)
      {
         NestedKrylov_args nk;
         hypredrv_NestedKrylovSetDefaultArgs(&nk);
         YAMLnode *node = hypredrv_YAMLnodeCreate(as_precon ? "gmres" : names[i], "", 0);
         if (as_precon) add_nested_yaml_child(node, "preconditioner", names[i], 1);
         hypredrv_ErrorCodeResetAll();
         hypredrv_NestedKrylovSetArgsFromYAML(&nk, node);
         ASSERT_TRUE(hypredrv_ErrorCodeActive());
         ASSERT_EQ(nk.is_set, 0);
         ASSERT_EQ(nk.has_precon, 0);
         hypredrv_NestedKrylovDestroy(&nk);
         hypredrv_YAMLnodeDestroy(node);
      }
   }
   hypredrv_ErrorCodeResetAll();
}

static void
test_nested_krylov_yaml_and_live_replacement(void)
{
   const char    *names[]   = {"pcg", "gmres", "fgmres", "bicgstab"};
   const solver_t methods[] = {SOLVER_PCG, SOLVER_GMRES, SOLVER_FGMRES, SOLVER_BICGSTAB};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      NestedKrylov_args nk;
      hypredrv_NestedKrylovSetDefaultArgs(&nk);
      YAMLnode *node = hypredrv_YAMLnodeCreate(names[i], "", 0);
      add_nested_yaml_child(node, "max_iter", "17", 1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&nk, node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(nk.solver.method, methods[i]);
      hypredrv_NestedKrylovDestroy(&nk);
      hypredrv_YAMLnodeDestroy(node);
   }

   for (int precon_pos = 0; precon_pos < 3; precon_pos++)
   {
      NestedKrylov_args nk;
      hypredrv_NestedKrylovSetDefaultArgs(&nk);
      YAMLnode *node = hypredrv_YAMLnodeCreate("gmres", "", 0);
      YAMLnode *children[3];
      for (int i = 0; i < 3; i++)
      {
         if (i == precon_pos)
            children[i] = add_nested_yaml_child(node, "preconditioner", "amg", 1);
         else if (i == (precon_pos + 1) % 3)
            children[i] = add_nested_yaml_child(node, "max_iter", "17", 1);
         else children[i] = add_nested_yaml_child(node, "print_level", "0", 1);
      }
      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&nk, node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(nk.solver.max_iter, 17);
      ASSERT_EQ(nk.precon.method, PRECON_BOOMERAMG);
      ASSERT_TRUE(node->children == children[0] && children[0]->next == children[1] &&
                  children[1]->next == children[2] && !children[2]->next);
      hypredrv_NestedKrylovDestroy(&nk);
      hypredrv_PreconArgsDestroyOwnedConfig(&nk.precon);
      hypredrv_YAMLnodeDestroy(node);
   }

   NestedKrylov_args nk;
   configure_nested_solver(&nk, SOLVER_GMRES);
   nk.has_precon    = 1;
   nk.precon.method = PRECON_BOOMERAMG;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &nk.precon);
   nk.precon.amg.max_iter = 1;

   IntArray *dofmap = NULL;
   const int map[]  = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   HYPRE_IJMatrix ij_A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector ij_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector ij_x = create_test_ijvector_1x1(0.0);
   void          *A = NULL, *b = NULL, *x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_b, &b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_x, &x), 0);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL);
   ASSERT_EQ(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, A, b, x), 0);
   const void *original_runtime = nk.runtime;

   const char *replacements[] = {
      "  preconditioner: unknown_precon\n",
      "  preconditioner:\n",
      "  preconditioner:\n    amg:\n    ilu:\n",
      "  preconditioner:\n    amg:\n      max_iter: invalid\n",
      "  preconditioner:\n    ilu:\n      type: unknown_ilu\n",
      "  preconditioner:\n    amg:\n      unknown_option: 1\n",
      "  preconditioner:\n    mgr:\n      level:\n        0:\n"
      "          f_dofs: [0]\n          f_relaxation:\n            gmres:\n"
      "              max_iter: 2\n      unknown_option: 1\n",
   };
   for (size_t i = 0; i < sizeof(replacements) / sizeof(replacements[0]); i++)
   {
      char text[1024];
      snprintf(text, sizeof(text), "fgmres:\n  max_iter: 3\n%s", replacements[i]);
      YAMLtree *tree = NULL;
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtreeBuild(2, text, &tree);
      ASSERT_NOT_NULL(tree);
      hypredrv_NestedKrylovSetArgsFromYAML(&nk, tree->root->children);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_PTR_EQ(nk.runtime, original_runtime);
      ASSERT_TRUE(nk.base.is_setup);
      ASSERT_EQ(nk.solver.method, SOLVER_GMRES);
      hypredrv_YAMLtreeDestroy(&tree);

      hypredrv_ErrorStateReset();
      HYPRE_ClearAllErrors();
      ASSERT_EQ(HYPRE_ParVectorSetConstantValues(x, 0.0), 0);
      ASSERT_EQ(hypredrv_NestedKrylovSolve((HYPRE_Solver)&nk, NULL, b, x), 0);
      HYPRE_BigInt  index = 0;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(ij_x, 1, &index, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-10);
   }

   YAMLnode *accepted = hypredrv_YAMLnodeCreate("fgmres", "", 0);
   add_nested_yaml_child(accepted, "max_iter", "3", 1);
   add_nested_yaml_child(accepted, "preconditioner", "ilu", 1);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&nk, accepted);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(nk.runtime);
   ASSERT_EQ(nk.solver.method, SOLVER_FGMRES);
   ASSERT_EQ(nk.precon.method, PRECON_ILU);
   hypredrv_YAMLnodeDestroy(accepted);

   hypredrv_NestedKrylovDestroy(&nk);
   hypredrv_PreconArgsDestroyOwnedConfig(&nk.precon);
   hypredrv_IntArrayDestroy(&dofmap);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_x), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
}

static void
test_nested_krylov_precon_lifecycles_and_mgr_checks(void)
{
   const solver_t solvers[] = {SOLVER_PCG, SOLVER_GMRES, SOLVER_FGMRES, SOLVER_BICGSTAB};
   for (size_t i = 0; i < sizeof(solvers) / sizeof(solvers[0]); i++)
   {
      run_nested_lifecycle_variant(solvers[i], 0, PRECON_BOOMERAMG, 1);
      run_nested_lifecycle_variant(solvers[i], 1, PRECON_BOOMERAMG, 1);
   }
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   run_nested_lifecycle_variant(SOLVER_GMRES, 1, PRECON_ILU, 0);
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 1)
   run_nested_lifecycle_variant(SOLVER_GMRES, 1, PRECON_FSAI, 0);
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   run_nested_lifecycle_variant(SOLVER_GMRES, 1, PRECON_SCHWARZ, 0);
#endif

   const precon_t op_methods[] = {PRECON_AMS, PRECON_ADS};
   for (size_t i = 0; i < sizeof(op_methods) / sizeof(op_methods[0]); i++)
   {
      NestedKrylov_args nk;
      configure_nested_solver(&nk, SOLVER_GMRES);
      nk.has_precon    = 1;
      nk.precon.method = op_methods[i];
      hypredrv_PreconArgsSetDefaultsForMethod(op_methods[i], &nk.precon);
      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, NULL, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NE(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, NULL, NULL, NULL), 0);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_PRECON);
      ASSERT_FALSE(nk.base.is_setup);
      hypredrv_NestedKrylovDestroy(&nk);
      hypredrv_ErrorCodeResetAll();
      HYPRE_ClearAllErrors();
   }

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   {
      NestedKrylov_args nk;
      configure_nested_solver(&nk, SOLVER_GMRES);
      nk.has_precon    = 1;
      nk.precon.method = PRECON_MGR;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &nk.precon);
      nk.precon.mgr.num_levels                 = 2;
      nk.precon.mgr.level[0].f_dofs.size       = 1;
      nk.precon.mgr.level[0].f_dofs.data[0]    = 0;
      nk.precon.mgr.level[0].f_relaxation.type = 7;
      nk.precon.mgr.level[0].g_relaxation.type = -1;
      nk.precon.mgr.coarsest_level.type        = 0;
      const int map[]                          = {0, 1};
      IntArray *dofmap                         = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, map, &dofmap);
      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_IJMatrix matrix = NULL;
      ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 2, 0, 2, &matrix), 0);
      ASSERT_EQ(HYPRE_IJMatrixSetObjectType(matrix, HYPRE_PARCSR), 0);
      ASSERT_EQ(HYPRE_IJMatrixInitialize(matrix), 0);
      HYPRE_Int    ncols[] = {1, 1, 1};
      HYPRE_BigInt rows[]  = {0, 1, 2};
      HYPRE_Real   vals[]  = {2.0, 2.0, 2.0};
      ASSERT_EQ(HYPRE_IJMatrixSetValues(matrix, 3, ncols, rows, rows, vals), 0);
      ASSERT_EQ(HYPRE_IJMatrixAssemble(matrix), 0);
      void *par_matrix = NULL;
      ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &par_matrix), 0);
      ASSERT_NE(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, (HYPRE_Matrix)par_matrix,
                                           NULL, NULL),
                0);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_NestedKrylovDestroy(&nk);
      ASSERT_NULL(nk.runtime);
      ASSERT_NULL(nk.precon.mgr.frelax[0]);
      ASSERT_NULL(nk.precon.mgr.csolver);
      ASSERT_EQ(nk.precon.mgr.csolver_type, -1);
      hypredrv_IntArrayDestroy(&dofmap);
      HYPRE_IJMatrixDestroy(matrix);
      hypredrv_ErrorCodeResetAll();
      HYPRE_ClearAllErrors();
   }
#endif

#if HYPREDRV_HAS_MGR_DEV_FEATURES
   {
      const int map[2] = {0, 1};
      IntArray *dofmap = NULL;
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, map, &dofmap);
      for (int use_fgmres = 0; use_fgmres < 2; use_fgmres++)
      {
         NestedKrylov_args nk;
         configure_nested_solver(&nk, use_fgmres ? SOLVER_FGMRES : SOLVER_GMRES);
         nk.has_precon    = 1;
         nk.precon.method = PRECON_MGR;
         hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &nk.precon);
         MGR_args *mgr                                         = &nk.precon.mgr;
         mgr->num_levels                                       = 2;
         mgr->level[0].f_dofs.size                             = 1;
         mgr->level[0].f_dofs.data[0]                          = 0;
         mgr->level[0].prolongation_type                       = 2;
         mgr->level[0].restriction_type                        = 0;
         mgr->level[0].coarse_level_type                       = 0;
         mgr->level[0].matched_f_backsolve                     = 2;
         mgr->level[0].f_relaxation.type                       = 2;
         mgr->level[0].f_relaxation.num_sweeps                 = 1;
         mgr->level[0].f_relaxation.symmetric_diagonal_scaling = 1;
         mgr->level[0].f_relaxation.amg.max_iter               = 1;
         mgr->level[0].f_relaxation.amg.tolerance              = 0.0;
         mgr->level[0].g_relaxation.type                       = -1;
         mgr->coarsest_level.type                              = 0;
         mgr->coarsest_level.amg.max_iter                      = 1;
         mgr->coarsest_level.amg.tolerance                     = 0.0;
         hypredrv_ErrorCodeResetAll();
         HYPRE_ClearAllErrors();
         hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL);
         if (use_fgmres)
         {
            ASSERT_FALSE(hypredrv_ErrorCodeActive());
            ASSERT_NOT_NULL(nk.runtime);
            hypredrv_NestedKrylovDestroy(&nk);
         }
         else
         {
            ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);
            ASSERT_NULL(nk.runtime);
         }
      }
      hypredrv_IntArrayDestroy(&dofmap);
   }
#endif
}

/*-----------------------------------------------------------------------------
 * Solver-precon integration test
 *-----------------------------------------------------------------------------*/

static void
test_solver_precon_integration(void)
{
   char matrix_path[PATH_MAX], rhs_path[PATH_MAX];
   char matrix_check[PATH_MAX], rhs_check[PATH_MAX];
   snprintf(matrix_path, sizeof(matrix_path), "%s/data/ps3d10pt7/np1/IJ.out.A",
            HYPREDRIVE_SOURCE_DIR);
   snprintf(rhs_path, sizeof(rhs_path), "%s/data/ps3d10pt7/np1/IJ.out.b",
            HYPREDRIVE_SOURCE_DIR);
   snprintf(matrix_check, sizeof(matrix_check), "%s/data/ps3d10pt7/np1/IJ.out.A.00000",
            HYPREDRIVE_SOURCE_DIR);
   snprintf(rhs_check, sizeof(rhs_check), "%s/data/ps3d10pt7/np1/IJ.out.b.00000",
            HYPREDRIVE_SOURCE_DIR);
   TEST_REQUIRE_FILE(matrix_check);
   TEST_REQUIRE_FILE(rhs_check);

   const struct
   {
      const char *solver;
      const char *precon;
   } pairs[] = {
      {"pcg", "amg"},
      {"gmres", "ilu"},
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      {"fgmres", "fsai"},
#else
      {"fgmres", "amg"},
#endif
      {"bicgstab", "amg"},
   };

   HYPREDRV_Initialize();
   for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); i++)
   {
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
               matrix_path, rhs_path, pairs[i].solver, pairs[i].precon);

      char *argv[] = {yaml_config};
      hypredrv_ErrorCodeResetAll();
      HYPREDRV_InputArgsParse(1, argv, obj);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());

      HYPREDRV_LinearSystemBuild(obj);
      HYPREDRV_PreconCreate(obj);
      HYPREDRV_LinearSolverCreate(obj);
      HYPREDRV_LinearSolverSetup(obj);
      HYPREDRV_LinearSolverApply(obj);
      HYPREDRV_PreconDestroy(obj);
      HYPREDRV_LinearSolverDestroy(obj);
      HYPREDRV_Destroy(&obj);
   }
   HYPREDRV_Finalize();
}

/* The caller opens the "solve" annotation and SolverSolveTimed closes it, also
 * when it rejects its arguments. An open timer holds a negative start time. */
static void
test_hypredrv_SolverSolveTimed_closes_solve_annotation_on_rejection(void)
{
   hypredrv_ErrorStateReset();
   HYPRE_IJMatrix A = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector x = create_test_ijvector_1x1(0.0);
   solver_args    args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_PCG, &args);
   hypredrv_Solver *solver = NULL;
   hypredrv_SolverCreate(MPI_COMM_SELF, HYPREDRV_INTERFACE_IJ, &args, &solver);
   ASSERT_NOT_NULL(solver);

   hypredrv_Solver *solvers[]  = {NULL, solver};
   HYPRE_IJMatrix   matrices[] = {A, NULL};
   for (size_t i = 0; i < sizeof(solvers) / sizeof(solvers[0]); i++)
   {
      Stats *stats = hypredrv_StatsCreate();
      ASSERT_NOT_NULL(stats);
      hypredrv_ErrorStateReset();
      /* Some MPI implementations return zero on the first call. */
      const double before = MPI_Wtime();
      const double tick   = MPI_Wtick();
      while (MPI_Wtime() <= before + tick)
      {
      }
      hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_BEGIN, "solve");
      ASSERT_TRUE(hypredrv_StatsGetLastSolveTime(stats) < 0.0);
      ASSERT_EQ(hypredrv_SolverSolveTimed(solvers[i], (HYPRE_Matrix)matrices[i],
                                          (HYPRE_Vector)b, (HYPRE_Vector)x, NULL, stats),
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
}

static void
test_solver_documented_default_yaml_blocks(void)
{
   const char *yamls[] = {
      "pcg:\n"
      "  max_iter: 100\n"
      "  two_norm: yes\n"
      "  stop_crit: no\n"
      "  rel_change: no\n"
      "  print_level: 1\n"
      "  recompute_res: no\n"
      "  relative_tol: 1.0e-6\n"
      "  absolute_tol: 0.0\n"
      "  residual_tol: 0.0\n"
      "  conv_fac_tol: 0.0\n",
      "bicgstab:\n"
      "  min_iter: 0\n"
      "  max_iter: 100\n"
      "  stop_crit: no\n"
      "  logging: yes\n"
      "  print_level: 1\n"
      "  relative_tol: 1.0e-6\n"
      "  absolute_tol: 0.0\n"
      "  conv_fac_tol: 0.0\n",
      "gmres:\n"
      "  min_iter: 0\n"
      "  max_iter: 300\n"
      "  stop_crit: no\n"
      "  skip_real_res_check: no\n"
      "  krylov_dim: 30\n"
      "  rel_change: no\n"
      "  logging: yes\n"
      "  print_level: 1\n"
      "  relative_tol: 1.0e-6\n"
      "  absolute_tol: 0.0\n"
      "  conv_fac_tol: 0.0\n",
      "fgmres:\n"
      "  min_iter: 0\n"
      "  max_iter: 300\n"
      "  krylov_dim: 30\n"
      "  logging: yes\n"
      "  print_level: 1\n"
      "  relative_tol: 1.0e-6\n"
      "  absolute_tol: 0.0\n",
   };
   for (size_t i = 0; i < sizeof(yamls) / sizeof(yamls[0]); i++)
   {
      YAMLtree   *tree = NULL;
      solver_args args;
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtreeBuild(2, yamls[i], &tree);
      ASSERT_NOT_NULL(tree);
      ASSERT_TRUE(hypredrv_SolverSetArgsFromYAML(&args, tree->root->children, NULL));
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      hypredrv_YAMLtreeDestroy(&tree);
   }
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   TEST_HYPRE_INIT();

   RUN_TEST(test_solver_method_args_and_schema);
   RUN_TEST(test_solver_documented_default_yaml_blocks);
   RUN_TEST(test_solver_args_clear_inactive_union_bytes);
   RUN_TEST(test_dsuperlu_parallel_symbolic_requires_tree_ordering);
   RUN_TEST(test_cheby_args_and_schema);
   RUN_TEST(test_solver_create_solve_destroy_all_methods);
   RUN_TEST(test_solver_reuse_and_live_relative_tol);
   RUN_TEST(test_solver_error_and_logging_paths);
   RUN_TEST(test_hypredrv_SolverSolveTimed_closes_solve_annotation_on_rejection);
   RUN_TEST(test_solver_stats_and_skip_precon_setup);

   HYPRE_ClearAllErrors();
   hypredrv_ErrorCodeResetAll();
   RUN_TEST(test_nested_krylov_null_invalid_and_setup_without_vectors);
   RUN_TEST(test_nested_krylov_rejects_structured_methods);
   RUN_TEST(test_nested_krylov_yaml_and_live_replacement);
   RUN_TEST(test_nested_krylov_precon_lifecycles_and_mgr_checks);

   TEST_HYPRE_FINALIZE();

   RUN_TEST(test_solver_precon_integration);

   MPI_Finalize();
   return TEST_EXIT_STATUS();
}
