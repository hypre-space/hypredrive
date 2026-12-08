/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <mpi.h>
#include <stdlib.h>

#include "HYPRE.h"
#include "_hypre_utilities.h"
#include "internal/containers.h"
#include "internal/direct_solver.h"
#include "internal/error.h"
#include "internal/precon.h"
#include "internal/solver.h"
#include "internal/yaml.h"
#include "test_helpers.h"
#include "test_ij_helpers.h"

static void
test_nested_direct_release_requires_setup(void)
{
   const char *methods[] = {
#if defined(HYPREDRV_ENABLE_DSUPERLU) && HYPREDRV_ENABLE_DSUPERLU
      "dsuperlu",
#endif
#if defined(HYPREDRV_ENABLE_MUMPS) && HYPREDRV_ENABLE_MUMPS
      "mumps",
#endif
      NULL};
   for (size_t i = 0; methods[i]; i++)
   {
      const char *policies[] = {"none", "symbolic", "factors"};
      for (size_t j = 0; j < sizeof(policies) / sizeof(policies[0]); j++)
      {
         NestedKrylov_args args;
         hypredrv_NestedKrylovSetDefaultArgs(&args);
         YAMLnode *method = hypredrv_YAMLnodeCreate(methods[i], "", 0);
         hypredrv_YAMLnodeAddChild(
            method, hypredrv_YAMLnodeCreate("reuse", policies[j], 1));
         hypredrv_ErrorStateReset();
         hypredrv_NestedKrylovSetArgsFromYAML(&args, method);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_TRUE(hypredrv_NestedKrylovCreate(MPI_COMM_WORLD, &args, NULL, NULL));
         const void    *runtime = args.runtime;
         HYPRE_IJMatrix ij_A    = create_test_ijmatrix_1x1(4.0);
         HYPRE_IJVector ij_b    = create_test_ijvector_1x1(1.0);
         HYPRE_IJVector ij_x    = create_test_ijvector_1x1(0.0);
         void          *A = NULL, *b = NULL, *x = NULL;
         ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &A), 0);
         ASSERT_EQ(HYPRE_IJVectorGetObject(ij_b, &b), 0);
         ASSERT_EQ(HYPRE_IJVectorGetObject(ij_x, &x), 0);
         /* A direct child setup accepts the matrix without temporary vectors. */
         ASSERT_EQ(hypredrv_NestedKrylovSetup((HYPRE_Solver)&args, A, NULL, NULL), 0);
         ASSERT_EQ(hypredrv_NestedKrylovSolve((HYPRE_Solver)&args, NULL, b, x), 0);
         HYPRE_BigInt  index = 0;
         HYPRE_Complex value = 0.0;
         ASSERT_EQ(HYPRE_IJVectorGetValues(ij_x, 1, &index, &value), 0);
         ASSERT_EQ_DOUBLE(value, 0.25, 1e-10);
         ASSERT_EQ(HYPRE_IJVectorGetValues(ij_b, 1, &index, &value), 0);
         ASSERT_EQ_DOUBLE(value, 1.0, 0.0);

         hypredrv_NestedKrylovRelease(&args);
         ASSERT_FALSE(args.base.is_setup);
         if (j == 0) ASSERT_NULL(args.runtime);
         else ASSERT_PTR_EQ(args.runtime, runtime);
         ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
         ij_A = create_test_ijmatrix_1x1(8.0);
         ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &A), 0);
         ASSERT_TRUE(hypredrv_NestedKrylovCreate(MPI_COMM_WORLD, &args, NULL, NULL));
         if (j != 0) ASSERT_PTR_EQ(args.runtime, runtime);
         ASSERT_NE(hypredrv_NestedKrylovSolve((HYPRE_Solver)&args, A, b, x), 0);
         ASSERT_EQ(HYPRE_IJVectorGetValues(ij_x, 1, &index, &value), 0);
         ASSERT_EQ_DOUBLE(value, 0.0, 0.0);
         hypredrv_ErrorStateReset();
         HYPRE_ClearAllErrors();
         ASSERT_EQ(hypredrv_NestedKrylovSetup((HYPRE_Solver)&args, A, NULL, NULL), 0);
         ASSERT_EQ(hypredrv_NestedKrylovSolve((HYPRE_Solver)&args, A, b, x), 0);
         ASSERT_EQ(HYPRE_IJVectorGetValues(ij_x, 1, &index, &value), 0);
         ASSERT_EQ_DOUBLE(value, 0.125, 1e-10);
         hypredrv_NestedKrylovDestroy(&args);
         hypredrv_YAMLnodeDestroy(method);
         ASSERT_EQ(HYPRE_IJVectorDestroy(ij_x), 0);
         ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
         ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
      }
   }
}

/* MGR component reuse can rebuild a child operator and skip the child setup:
 * the solve then applies the previous factors and must not read the matrix
 * that setup saw. */
static void
test_nested_direct_solve_after_skipped_setup(void)
{
   const char *methods[] = {
#if defined(HYPREDRV_ENABLE_DSUPERLU) && HYPREDRV_ENABLE_DSUPERLU
      "dsuperlu",
#endif
#if defined(HYPREDRV_ENABLE_MUMPS) && HYPREDRV_ENABLE_MUMPS
      "mumps",
#endif
      NULL};
   for (size_t i = 0; methods[i]; i++)
   {
      NestedKrylov_args args;
      hypredrv_NestedKrylovSetDefaultArgs(&args);
      YAMLnode *method = hypredrv_YAMLnodeCreate(methods[i], "", 0);
      hypredrv_ErrorStateReset();
      hypredrv_NestedKrylovSetArgsFromYAML(&args, method);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE(hypredrv_NestedKrylovCreate(MPI_COMM_WORLD, &args, NULL, NULL));
      HYPRE_IJMatrix ij_A = create_test_ijmatrix_1x1(4.0);
      HYPRE_IJVector ij_b = create_test_ijvector_1x1(1.0);
      HYPRE_IJVector ij_x = create_test_ijvector_1x1(0.0);
      void          *A = NULL, *b = NULL, *x = NULL;
      ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &A), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(ij_b, &b), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(ij_x, &x), 0);
      ASSERT_EQ(hypredrv_NestedKrylovSetup((HYPRE_Solver)&args, A, NULL, NULL), 0);

      /* Build the replacement first so it cannot reuse the freed storage. */
      HYPRE_IJMatrix ij_rebuilt = create_test_ijmatrix_1x1(8.0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
      ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_rebuilt, &A), 0);
      ASSERT_EQ(hypredrv_NestedKrylovSolve((HYPRE_Solver)&args, A, b, x), 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_BigInt  index = 0;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(ij_x, 1, &index, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-10);

      hypredrv_NestedKrylovDestroy(&args);
      hypredrv_YAMLnodeDestroy(method);
      ASSERT_EQ(HYPRE_IJVectorDestroy(ij_x), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_rebuilt), 0);
   }
}

/* A stand-in backend: the direct context logic is the same for every library. */
static bool
stub_direct_setup(void **state, MPI_Comm comm, const void *args,
                  const DirectMatrix *matrix, DirectAction action, bool device)
{
   (void)comm, (void)args, (void)matrix, (void)action, (void)device;
   if (!*state) *state = malloc(1);
   return *state != NULL;
}

static bool
stub_direct_solve(void *state, MPI_Comm comm, const double *rhs, double *solution)
{
   (void)state, (void)comm;
   solution[0] = rhs[0];
   return true;
}

static void
stub_direct_destroy(void **state)
{
   free(*state);
   *state = NULL;
}

/* An error raised before setup or apply stops them, but they must not describe
 * it as a matrix or right-hand side defect of their own. */
static void
test_direct_keeps_pending_error_message(void)
{
#if !defined(HYPRE_COMPLEX) && !defined(HYPRE_SINGLE) && !defined(HYPRE_LONG_DOUBLE)
   static const DirectBackend backend = {.name      = "Stub",
                                         .available = true,
                                         .setup     = stub_direct_setup,
                                         .solve     = stub_direct_solve,
                                         .destroy   = stub_direct_destroy};
   DirectOptions              options = DIRECT_DEFAULT_OPTIONS;
   int                        unused  = 0;
   HYPRE_Solver               solver  = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_DirectCreate(&backend, &options, &unused, sizeof(unused), &solver);
   ASSERT_NOT_NULL(solver);
   HYPRE_IJMatrix ij_A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector ij_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector ij_x = create_test_ijvector_1x1(0.0);
   void          *A = NULL, *b = NULL, *x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_b, &b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_x, &x), 0);

   hypredrv_ErrorCodeSet(ERROR_FILE_NOT_FOUND);
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
   ASSERT_FALSE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);

   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorCodeSet(ERROR_FILE_NOT_FOUND);
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND);
   ASSERT_FALSE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);

   /* The same system solves once the pending error is cleared. */
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), 0);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   HYPRE_BigInt  index = 0;
   HYPRE_Complex value = 0.0;
   ASSERT_EQ(HYPRE_IJVectorGetValues(ij_x, 1, &index, &value), 0);
   ASSERT_EQ_DOUBLE(value, 1.0, 1e-14);

   ASSERT_EQ(hypredrv_DirectDestroy(solver), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_x), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
#endif
}

#if HYPRE_CHECK_MIN_VERSION(30100, 5) &&                               \
   ((defined(HYPREDRV_ENABLE_DSUPERLU) && HYPREDRV_ENABLE_DSUPERLU) || \
    (defined(HYPREDRV_ENABLE_MUMPS) && HYPREDRV_ENABLE_MUMPS))
static void
run_mgr_direct_hierarchy(const char *method, bool active_levels)
{
   MPI_Comm comm = MPI_COMM_WORLD;
   int      rank, size;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &size);
   HYPRE_BigInt first = 6 * rank, last = first + 5;
   precon_args  args;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &args);
   args.mgr.num_levels = 3;
   YAMLnode *node      = hypredrv_YAMLnodeCreate(method, "", 0);
   hypredrv_YAMLnodeAddChild(node, hypredrv_YAMLnodeCreate("reuse", "symbolic", 1));
   NestedKrylov_args *children[3];
   for (int level = 0; level < 2; level++)
   {
      MGRlvl_args *entry             = &args.mgr.level[level];
      entry->f_dofs.size             = 1;
      entry->f_dofs.data[0]          = level;
      entry->f_relaxation.use_krylov = 1;
      entry->f_relaxation.krylov     = calloc(1, sizeof(NestedKrylov_args));
      ASSERT_NOT_NULL(entry->f_relaxation.krylov);
      children[level]          = entry->f_relaxation.krylov;
      entry->g_relaxation.type = -1;
   }
   args.mgr.coarsest_level.type       = -1;
   args.mgr.coarsest_level.use_krylov = 1;
   args.mgr.coarsest_level.krylov     = calloc(1, sizeof(NestedKrylov_args));
   children[2]                        = args.mgr.coarsest_level.krylov;
   ASSERT_NOT_NULL(children[2]);
   for (int i = 0; i < 3; i++)
   {
      hypredrv_NestedKrylovSetDefaultArgs(children[i]);
      hypredrv_NestedKrylovSetArgsFromYAML(children[i], node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
   }
   hypredrv_YAMLnodeDestroy(node);
   const int active_map[] = {0, 1, 2, 0, 1, 2};
   const int coarse_map[] = {2, 2, 2, 2, 2, 2};
   IntArray *dofmap       = NULL;
   hypredrv_IntArrayBuild(comm, 6, active_levels ? active_map : coarse_map, &dofmap);
   const void *runtimes[3] = {NULL, NULL, NULL};
   for (int cycle = 0; cycle < 3; cycle++)
   {
      HYPRE_IJMatrix A = NULL;
      HYPRE_IJVector b = NULL, x = NULL;
      HYPRE_BigInt   indices[6];
      for (int i = 0; i < 6; i++) indices[i] = first + i;
      HYPRE_Complex rhs[6], zero[6] = {0.0}, solution[6];
      double        diagonal = 10.0 + 2.0 * cycle;
      ASSERT_EQ(HYPRE_IJMatrixCreate(comm, first, last, first, last, &A), 0);
      ASSERT_EQ(HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR), 0);
      ASSERT_EQ(HYPRE_IJMatrixInitialize_v2(A, HYPRE_MEMORY_HOST), 0);
      for (int i = 0; i < 6; i++)
      {
         HYPRE_BigInt  row        = indices[i];
         HYPRE_Int     count      = 1;
         HYPRE_BigInt  columns[7] = {row};
         HYPRE_Complex values[7]  = {diagonal};
         rhs[i]                   = diagonal;
         if (cycle != 2)
         {
            for (int j = 0; j < 6; j++)
            {
               if (j == i) continue;
               columns[count]  = indices[j];
               values[count++] = -1.0;
            }
            rhs[i] -= 5.0;
            if (size > 1)
            {
               columns[count]  = 6 * ((rank + 1) % size) + i;
               values[count++] = -0.25;
               rhs[i] -= 0.25;
            }
         }
         ASSERT_EQ(HYPRE_IJMatrixSetValues(A, 1, &count, &row, columns, values), 0);
      }
      ASSERT_EQ(HYPRE_IJMatrixAssemble(A), 0);
      ASSERT_EQ(HYPRE_IJVectorCreate(comm, first, last, &b), 0);
      ASSERT_EQ(HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR), 0);
      ASSERT_EQ(HYPRE_IJVectorInitialize_v2(b, HYPRE_MEMORY_HOST), 0);
      ASSERT_EQ(HYPRE_IJVectorSetValues(b, 6, indices, rhs), 0);
      ASSERT_EQ(HYPRE_IJVectorAssemble(b), 0);
      ASSERT_EQ(HYPRE_IJVectorCreate(comm, first, last, &x), 0);
      ASSERT_EQ(HYPRE_IJVectorSetObjectType(x, HYPRE_PARCSR), 0);
      ASSERT_EQ(HYPRE_IJVectorInitialize_v2(x, HYPRE_MEMORY_HOST), 0);
      ASSERT_EQ(HYPRE_IJVectorSetValues(x, 6, indices, zero), 0);
      ASSERT_EQ(HYPRE_IJVectorAssemble(x), 0);
      HYPRE_Precon precon = NULL;
      hypredrv_PreconCreate(comm, PRECON_MGR, &args, dofmap, NULL, &precon, NULL, cycle,
                            NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(precon);
      solver_args outer_args;
      hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_FGMRES, &outer_args);
      outer_args.fgmres.relative_tol = 1.0e-10;
      outer_args.fgmres.print_level  = 0;
      hypredrv_Solver *outer         = NULL;
      hypredrv_SolverCreate(comm, SOLVER_FGMRES, &outer_args, &outer);
      hypredrv_SolverSetupWithReuse(outer, precon, A, b, x, NULL, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.mgr.num_active_levels, active_levels ? 2 : 0);
      for (int i = active_levels ? 0 : 2; i < 3; i++)
      {
         ASSERT_TRUE(children[i]->base.is_setup);
         if (cycle) ASSERT_PTR_EQ(children[i]->runtime, runtimes[i]);
         runtimes[i] = children[i]->runtime;
      }
      ASSERT_TRUE(hypredrv_SolverSolveOnly(outer, A, b, x, NULL) >= 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(HYPRE_IJVectorGetValues(x, 6, indices, solution), 0);
      for (int i = 0; i < 6; i++) ASSERT_EQ_DOUBLE(solution[i], 1.0, 1e-8);
      hypredrv_SolverDestroy(&outer);
      hypredrv_PreconDestroy(&precon, NULL, cycle);
      for (int i = active_levels ? 0 : 2; i < 3; i++)
      {
         ASSERT_FALSE(children[i]->base.is_setup);
         ASSERT_PTR_EQ(children[i]->runtime, runtimes[i]);
      }
      ASSERT_EQ(HYPRE_IJVectorDestroy(x), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(A), 0);
   }
   hypredrv_PreconArgsDestroyOwnedConfig(PRECON_MGR, &args);
   hypredrv_IntArrayDestroy(&dofmap);
}
#endif

static void
test_mgr_direct_coarse_and_f_hierarchy_rebuild(void)
{
   hypredrv_ErrorStateReset();
#if HYPRE_CHECK_MIN_VERSION(30100, 5)
#if defined(HYPREDRV_ENABLE_DSUPERLU) && HYPREDRV_ENABLE_DSUPERLU
   run_mgr_direct_hierarchy("dsuperlu", true);
   run_mgr_direct_hierarchy("dsuperlu", false);
#endif
#if defined(HYPREDRV_ENABLE_MUMPS) && HYPREDRV_ENABLE_MUMPS
   run_mgr_direct_hierarchy("mumps", true);
   run_mgr_direct_hierarchy("mumps", false);
#endif
#endif
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

   TEST_HYPRE_INIT();

   RUN_TEST(test_nested_direct_release_requires_setup);
   RUN_TEST(test_nested_direct_solve_after_skipped_setup);
   RUN_TEST(test_direct_keeps_pending_error_message);
   RUN_TEST(test_mgr_direct_coarse_and_f_hierarchy_rebuild);

   TEST_HYPRE_FINALIZE();

   MPI_Finalize();
   return 0;
}
