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
#include "internal/direct.h"
#include "internal/error.h"
#include "internal/precon.h"
#include "internal/solver.h"
#include "internal/yaml.h"
#include "test_helpers.h"
#include "test_ij_helpers.h"

static YAMLnode *
add_yaml_child(YAMLnode *parent, const char *key, const char *val, int level)
{
   YAMLnode *child = hypredrv_YAMLnodeCreate(key, val, level);
   hypredrv_YAMLnodeAddChild(parent, child);
   return child;
}

static void
configure_nested_solver(NestedKrylov_args *nk, solver_t method)
{
   hypredrv_NestedKrylovSetDefaultArgs(nk);
   nk->is_set        = 1;
   nk->solver_method = method;
   hypredrv_SolverArgsSetDefaultsForMethod(method, &nk->solver);
   switch (method)
   {
      case SOLVER_PCG:
         nk->solver.pcg.max_iter = 20;
         break;
      case SOLVER_GMRES:
         nk->solver.gmres.max_iter = 20;
         break;
      case SOLVER_FGMRES:
         nk->solver.fgmres.max_iter = 20;
         break;
      case SOLVER_BICGSTAB:
         nk->solver.bicgstab.max_iter = 20;
         break;
      default:
         break;
   }
}

static HYPREDRV_MAYBE_UNUSED void
configure_nested_matched_schur(NestedKrylov_args *nk, solver_t method)
{
   configure_nested_solver(nk, method);
   nk->has_precon    = 1;
   nk->precon_method = PRECON_MGR;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &nk->precon);

   MGR_args *mgr = &nk->precon.mgr;
   mgr->num_levels = 2;
   mgr->level[0].f_dofs.size = 1;
   mgr->level[0].f_dofs.data[0] = 0;
   mgr->level[0].prolongation_type = 2;
   mgr->level[0].restriction_type = 0;
   mgr->level[0].coarse_level_type = 0;
   mgr->level[0].matched_f_backsolve = 2;
   mgr->level[0].f_relaxation.type = 2;
   mgr->level[0].f_relaxation.num_sweeps = 1;
   mgr->level[0].f_relaxation.symmetric_diagonal_scaling = 1;
   mgr->level[0].f_relaxation.amg.max_iter = 1;
   mgr->level[0].f_relaxation.amg.tolerance = 0.0;
   mgr->level[0].g_relaxation.type = -1;
   mgr->coarsest_level.type = 0;
   mgr->coarsest_level.amg.max_iter = 1;
   mgr->coarsest_level.amg.tolerance = 0.0;
}

static void
run_nested_lifecycle(solver_t method, int use_precon_amg)
{
   NestedKrylov_args nk;
   configure_nested_solver(&nk, method);

   if (use_precon_amg)
   {
      nk.has_precon    = 1;
      nk.precon_method = PRECON_BOOMERAMG;
      hypredrv_PreconArgsSetDefaultsForMethod(PRECON_BOOMERAMG, &nk.precon);
      nk.precon.amg.max_iter = 1;
   }

   IntArray *dofmap = NULL;

   if (use_precon_amg)
   {
      const int map[1] = {0};
      hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
      ASSERT_NOT_NULL(dofmap);
   }

   hypredrv_ErrorCodeResetAll();
   ASSERT_TRUE(hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL));
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(nk.runtime);
   ASSERT_FALSE(nk.base.is_setup);
   HYPRE_PtrToSolverFcn setup = hypredrv_NestedKrylovSetup;
   HYPRE_PtrToSolverFcn solve = hypredrv_NestedKrylovSolve;
#if HYPRE_CHECK_MIN_VERSION(30100, 0)
   hypre_Solver *native = (hypre_Solver *)&nk;
   setup                = hypre_SolverSetup(native);
   solve                = hypre_SolverSolve(native);
#endif

   HYPRE_IJMatrix ij_A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector ij_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector ij_x = create_test_ijvector_1x1(0.0);

   void *par_A = NULL, *par_b = NULL, *par_x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &par_A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_b, &par_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_x, &par_x), 0);

   hypredrv_ErrorCodeResetAll();
   ASSERT_NE(solve((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A, (HYPRE_Vector)par_b,
                   (HYPRE_Vector)par_x),
             0);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_FALSE(nk.base.is_setup);
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(setup((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A, (HYPRE_Vector)par_b,
                   (HYPRE_Vector)par_x),
             0);
   ASSERT_TRUE(nk.base.is_setup);

   const void *original_runtime = nk.runtime;
   ASSERT_TRUE(hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL));
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_PTR_EQ(nk.runtime, original_runtime);
   ASSERT_TRUE(nk.base.is_setup);

   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(solve((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A, (HYPRE_Vector)par_b,
                   (HYPRE_Vector)par_x),
             0);

   /* Native execution and destruction use the operations bound at creation,
    * even if pending configuration no longer names that solver method. */
   nk.solver_method = (solver_t)999;
   ASSERT_TRUE(hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL));
   ASSERT_PTR_EQ(nk.runtime, original_runtime);
   ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)par_x, 0.0), 0);
   ASSERT_EQ(solve((HYPRE_Solver)&nk, NULL, (HYPRE_Vector)par_b, (HYPRE_Vector)par_x), 0);
   HYPRE_BigInt index = 0;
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

   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_x), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);

   hypredrv_IntArrayDestroy(&dofmap);
}

static void
test_nested_krylov_null_and_invalid_paths(void)
{
   hypredrv_NestedKrylovSetDefaultArgs(NULL);

   /* hypredrv_NestedKrylovSetArgsFromYAML(NULL, node): hits !args branch. */
   {
      YAMLnode *solver = hypredrv_YAMLnodeCreate("gmres", "", 0);
      add_yaml_child(solver, "max_iter", "2", 1);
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

   hypredrv_NestedKrylovSetDefaultArgs(&nk);
   nk.is_set = 1;
   nk.solver_method = SOLVER_GMRES;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_GMRES, &nk.solver);
   nk.solver.gmres.max_iter = 5;
   /* No runtime has been created. */
   hypredrv_ErrorCodeResetAll();
   ASSERT_NE(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, NULL, NULL, NULL), 0);
   hypredrv_ErrorCodeResetAll();
   ASSERT_NE(hypredrv_NestedKrylovSolve((HYPRE_Solver)&nk, NULL, NULL, NULL), 0);

   hypredrv_ErrorCodeResetAll();
   ASSERT_NE(hypredrv_NestedKrylovSetup(NULL, NULL, NULL, NULL), 0);
   hypredrv_ErrorCodeResetAll();
   ASSERT_NE(hypredrv_NestedKrylovSolve(NULL, NULL, NULL, NULL), 0);

   /* Reject an invalid method before creating its otherwise valid preconditioner. */
   configure_nested_solver(&nk, (solver_t)999);
   nk.has_precon    = 1;
   nk.precon_method = PRECON_BOOMERAMG;
   hypredrv_PreconArgsSetDefaultsForMethod(nk.precon_method, &nk.precon);
   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, NULL, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);
   ASSERT_NULL(nk.runtime);
   hypredrv_ErrorCodeResetAll();

   hypredrv_NestedKrylovDestroy(NULL);
}

#if HYPRE_CHECK_MIN_VERSION(21900, 0)
static void
run_nested_lifecycle_precon_ilu(solver_t method)
{
   NestedKrylov_args nk;
   configure_nested_solver(&nk, method);
   nk.has_precon    = 1;
   nk.precon_method = PRECON_ILU;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_ILU, &nk.precon);

   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL);
   if (hypredrv_ErrorCodeActive())
   {
      hypredrv_IntArrayDestroy(&dofmap);
      return;
   }
   ASSERT_NOT_NULL(nk.runtime);

   HYPRE_IJMatrix ij_A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector ij_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector ij_x = create_test_ijvector_1x1(0.0);

   void *par_A = NULL, *par_b = NULL, *par_x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &par_A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_b, &par_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_x, &par_x), 0);

   ASSERT_EQ(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A,
                                        (HYPRE_Vector)par_b, (HYPRE_Vector)par_x),
             0);
   ASSERT_EQ(hypredrv_NestedKrylovSolve((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A,
                                        (HYPRE_Vector)par_b, (HYPRE_Vector)par_x),
             0);

   hypredrv_NestedKrylovDestroy(&nk);

   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_x), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
   hypredrv_IntArrayDestroy(&dofmap);
}
#endif

#if HYPRE_CHECK_MIN_VERSION(30100, 1)
static void
run_nested_lifecycle_precon_fsai(solver_t method)
{
   NestedKrylov_args nk;
   configure_nested_solver(&nk, method);
   nk.has_precon    = 1;
   nk.precon_method = PRECON_FSAI;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_FSAI, &nk.precon);

   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL);
   if (hypredrv_ErrorCodeActive())
   {
      hypredrv_IntArrayDestroy(&dofmap);
      return;
   }
   ASSERT_NOT_NULL(nk.runtime);

   HYPRE_IJMatrix ij_A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector ij_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector ij_x = create_test_ijvector_1x1(0.0);

   void *par_A = NULL, *par_b = NULL, *par_x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &par_A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_b, &par_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_x, &par_x), 0);

   ASSERT_EQ(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A,
                                        (HYPRE_Vector)par_b, (HYPRE_Vector)par_x),
             0);
   ASSERT_EQ(hypredrv_NestedKrylovSolve((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A,
                                        (HYPRE_Vector)par_b, (HYPRE_Vector)par_x),
             0);

   hypredrv_NestedKrylovDestroy(&nk);

   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_x), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
   hypredrv_IntArrayDestroy(&dofmap);
}
#endif

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
static void
run_nested_lifecycle_precon_schwarz(solver_t method)
{
   NestedKrylov_args nk;
   configure_nested_solver(&nk, method);
   nk.has_precon    = 1;
   nk.precon_method = PRECON_SCHWARZ;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_SCHWARZ, &nk.precon);

   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, NULL, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(nk.runtime);

   HYPRE_IJMatrix ij_A = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector ij_b = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector ij_x = create_test_ijvector_1x1(0.0);

   void *par_A = NULL, *par_b = NULL, *par_x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &par_A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_b, &par_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ij_x, &par_x), 0);

   ASSERT_EQ(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A,
                                        (HYPRE_Vector)par_b, (HYPRE_Vector)par_x),
             0);
   ASSERT_EQ(hypredrv_NestedKrylovSolve((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A,
                                        (HYPRE_Vector)par_b, (HYPRE_Vector)par_x),
             0);

   hypredrv_NestedKrylovDestroy(&nk);
   ASSERT_NULL(nk.runtime);

   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_x), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
}
#endif

/* Every solver method must use its own YAML schema through the shared table. */
static void
test_nested_krylov_solver_method_parsing(void)
{
   const char *names[] = {"pcg", "gmres", "fgmres", "bicgstab"};
   const solver_t methods[] = {SOLVER_PCG, SOLVER_GMRES, SOLVER_FGMRES, SOLVER_BICGSTAB};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      NestedKrylov_args nk;
      hypredrv_NestedKrylovSetDefaultArgs(&nk);
      YAMLnode *node = hypredrv_YAMLnodeCreate(names[i], "", 0);
      add_yaml_child(node, "max_iter", "17", 1);
      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&nk, node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(nk.solver_method, methods[i]);
      switch (methods[i])
      {
         case SOLVER_PCG: ASSERT_EQ(nk.solver.pcg.max_iter, 17); break;
         case SOLVER_GMRES: ASSERT_EQ(nk.solver.gmres.max_iter, 17); break;
         case SOLVER_FGMRES: ASSERT_EQ(nk.solver.fgmres.max_iter, 17); break;
         case SOLVER_BICGSTAB: ASSERT_EQ(nk.solver.bicgstab.max_iter, 17); break;
      }
      hypredrv_NestedKrylovDestroy(&nk);
      hypredrv_YAMLnodeDestroy(node);
   }
}

/* The reserved preconditioner can appear anywhere without changing the tree. */
static void
test_nested_krylov_yaml_preserves_children(void)
{
   for (int precon_pos = 0; precon_pos < 3; precon_pos++)
   {
      NestedKrylov_args nk;
      hypredrv_NestedKrylovSetDefaultArgs(&nk);
      YAMLnode *node = hypredrv_YAMLnodeCreate("gmres", "", 0);
      YAMLnode *children[3];
      for (int i = 0; i < 3; i++)
      {
         if (i == precon_pos)
         {
            children[i] = add_yaml_child(node, "preconditioner", "amg", 1);
         }
         else if (i == (precon_pos + 1) % 3)
         {
            children[i] = add_yaml_child(node, "max_iter", "17", 1);
         }
         else
         {
            children[i] = add_yaml_child(node, "print_level", "0", 1);
         }
      }
      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovSetArgsFromYAML(&nk, node);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(nk.solver.gmres.max_iter, 17);
      ASSERT_EQ(nk.precon_method, PRECON_BOOMERAMG);
      ASSERT_TRUE(nk.has_precon);
      ASSERT_TRUE(node->children == children[0]);
      ASSERT_TRUE(children[0]->next == children[1]);
      ASSERT_TRUE(children[1]->next == children[2]);
      ASSERT_NULL(children[2]->next);
      for (int i = 0; i < 3; i++)
      {
         ASSERT_TRUE(children[i]->parent == node);
         ASSERT_EQ(children[i]->valid, YAML_NODE_VALID);
      }
      hypredrv_NestedKrylovDestroy(&nk);
      hypredrv_PreconArgsDestroyOwnedConfig(nk.precon_method, &nk.precon);
      hypredrv_YAMLnodeDestroy(node);
   }
}

/* MGR may set up a nested solver without vectors; the work vectors created for
 * that must follow the matrix row range and be released cleanly. */
static void
test_nested_krylov_setup_without_vectors(void)
{
   NestedKrylov_args nk;
   configure_nested_solver(&nk, SOLVER_GMRES);

   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, NULL, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(nk.runtime);

   HYPRE_IJMatrix ij_A  = create_test_ijmatrix_1x1(4.0);
   void          *par_A = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(ij_A, &par_A), 0);

   ASSERT_EQ(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, (HYPRE_Matrix)par_A, NULL, NULL),
             0);
   ASSERT_TRUE(nk.base.is_setup);

   hypredrv_NestedKrylovDestroy(&nk);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
}

/* Missing operators must be rejected before hypre can dereference them. */
static void
test_nested_krylov_precon_missing_operators(void)
{
   const precon_t methods[] = {PRECON_AMS, PRECON_ADS};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      NestedKrylov_args nk;
      configure_nested_solver(&nk, SOLVER_GMRES);
      nk.has_precon = 1;
      nk.precon_method = methods[i];
      hypredrv_PreconArgsSetDefaultsForMethod(methods[i], &nk.precon);
      hypredrv_ErrorCodeResetAll();
      hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, NULL, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(nk.runtime);
      ASSERT_FALSE(nk.base.is_setup);
      ASSERT_NE(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, NULL, NULL, NULL), 0);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_PRECON);
      ASSERT_FALSE(nk.base.is_setup);
      hypredrv_NestedKrylovDestroy(&nk);
      hypredrv_ErrorCodeResetAll();
      HYPRE_ClearAllErrors();
   }
}

/* A nested MGR receives its reduced operator only when setup is called. */
static void
test_nested_mgr_rejects_short_marker_storage(void)
{
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   NestedKrylov_args nk;
   configure_nested_solver(&nk, SOLVER_GMRES);
   nk.has_precon = 1;
   nk.precon_method = PRECON_MGR;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &nk.precon);
   nk.precon.mgr.num_levels = 2;
   nk.precon.mgr.level[0].f_dofs.size = 1;
   nk.precon.mgr.level[0].f_dofs.data[0] = 0;
   nk.precon.mgr.level[0].f_relaxation.type = 7;
   nk.precon.mgr.level[0].g_relaxation.type = -1;
   nk.precon.mgr.coarsest_level.type = 0;
   const int map[] = {0, 1};
   IntArray *dofmap = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, map, &dofmap);
   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(nk.runtime);
   HYPRE_IJMatrix matrix = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 2, 0, 2, &matrix), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(matrix, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(matrix), 0);
   HYPRE_Int ncols[] = {1, 1, 1};
   HYPRE_BigInt rows[] = {0, 1, 2};
   HYPRE_Real vals[] = {2.0, 2.0, 2.0};
   ASSERT_EQ(HYPRE_IJMatrixSetValues(matrix, 3, ncols, rows, rows, vals), 0);
   ASSERT_EQ(HYPRE_IJMatrixAssemble(matrix), 0);
   void *par_matrix = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &par_matrix), 0);
   ASSERT_NE(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, (HYPRE_Matrix)par_matrix,
                                        NULL, NULL), 0);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_FALSE(nk.base.is_setup);
   hypredrv_NestedKrylovDestroy(&nk);
   hypredrv_IntArrayDestroy(&dofmap);
   HYPRE_IJMatrixDestroy(matrix);
   hypredrv_ErrorCodeResetAll();
   HYPRE_ClearAllErrors();
#endif
}

static void
test_nested_krylov_solver_matrix_no_precon(void)
{
   run_nested_lifecycle(SOLVER_PCG, 0);
   run_nested_lifecycle(SOLVER_GMRES, 0);
   run_nested_lifecycle(SOLVER_FGMRES, 0);
   run_nested_lifecycle(SOLVER_BICGSTAB, 0);
}

static void
test_nested_krylov_solver_matrix_with_amg_precon(void)
{
   run_nested_lifecycle(SOLVER_PCG, 1);
   run_nested_lifecycle(SOLVER_GMRES, 1);
   run_nested_lifecycle(SOLVER_FGMRES, 1);
   run_nested_lifecycle(SOLVER_BICGSTAB, 1);
}

static void
test_nested_krylov_precon_ilu_matrix(void)
{
#if HYPRE_CHECK_MIN_VERSION(21900, 0)
   run_nested_lifecycle_precon_ilu(SOLVER_GMRES);
#endif
}

static void
test_nested_krylov_precon_fsai_matrix(void)
{
#if HYPRE_CHECK_MIN_VERSION(30100, 1)
   run_nested_lifecycle_precon_fsai(SOLVER_GMRES);
#endif
}

static void
test_nested_krylov_precon_schwarz_matrix(void)
{
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   run_nested_lifecycle_precon_schwarz(SOLVER_GMRES);
#endif
}

static void
test_nested_krylov_destroy_clears_mgr_runtime_state(void)
{
#if !HYPRE_CHECK_MIN_VERSION(21900, 0)
   return;
#endif
   NestedKrylov_args nk;
   configure_nested_solver(&nk, SOLVER_FGMRES);
   nk.has_precon    = 1;
   nk.precon_method = PRECON_MGR;
   hypredrv_PreconArgsSetDefaultsForMethod(PRECON_MGR, &nk.precon);

   nk.precon.mgr.num_levels = 2;
   nk.precon.mgr.level[0].f_dofs.size    = 1;
   nk.precon.mgr.level[0].f_dofs.data[0] = 0;
   nk.precon.mgr.level[0].f_relaxation.type = 2;
   nk.precon.mgr.level[0].g_relaxation.type = -1;
   nk.precon.mgr.coarsest_level.type = 0;
   nk.precon.mgr.coarsest_level.amg.max_iter = 1;
   nk.precon.mgr.level[0].f_relaxation.amg.max_iter = 1;

   IntArray *dofmap = NULL;
   const int map[1] = {0};
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 1, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(nk.runtime);

   hypredrv_NestedKrylovDestroy(&nk);
   ASSERT_NULL(nk.runtime);
   ASSERT_NULL(nk.precon.mgr.frelax[0]);
   ASSERT_NULL(nk.precon.mgr.csolver);
   ASSERT_EQ(nk.precon.mgr.csolver_type, -1);

   hypredrv_IntArrayDestroy(&dofmap);
}

static void
test_nested_krylov_matched_schur_requires_fgmres(void)
{
#if !HYPREDRV_HAS_MGR_DEV_FEATURES
   return;
#else
   const int map[2] = {0, 1};
   IntArray *dofmap = NULL;
   hypredrv_IntArrayBuild(MPI_COMM_SELF, 2, map, &dofmap);
   ASSERT_NOT_NULL(dofmap);

   NestedKrylov_args nk;

   configure_nested_matched_schur(&nk, SOLVER_GMRES);
   hypredrv_ErrorCodeResetAll();
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);
   ASSERT_NULL(nk.runtime);

   hypredrv_ErrorCodeResetAll();
   HYPRE_ClearAllErrors();
   configure_nested_matched_schur(&nk, SOLVER_FGMRES);
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(nk.runtime);

   hypredrv_NestedKrylovDestroy(&nk);
   hypredrv_IntArrayDestroy(&dofmap);
#endif
}

static void
test_nested_krylov_rejected_precon_keeps_live_solver(void)
{
   NestedKrylov_args nk;
   configure_nested_solver(&nk, SOLVER_GMRES);
   nk.has_precon    = 1;
   nk.precon_method = PRECON_BOOMERAMG;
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
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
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
      ASSERT_TRUE(nk.has_precon);
      ASSERT_EQ(nk.solver_method, SOLVER_GMRES);
      ASSERT_EQ(nk.solver.gmres.max_iter, 20);
      ASSERT_EQ(nk.precon_method, PRECON_BOOMERAMG);
      ASSERT_EQ(nk.precon.amg.max_iter, 1);
      hypredrv_YAMLtreeDestroy(&tree);

      hypredrv_ErrorStateReset();
      HYPRE_ClearAllErrors();
      ASSERT_EQ(HYPRE_ParVectorSetConstantValues(x, 0.0), 0);
      ASSERT_EQ(hypredrv_NestedKrylovSolve((HYPRE_Solver)&nk, NULL, b, x), 0);
      HYPRE_BigInt index = 0;
      HYPRE_Complex value = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(ij_x, 1, &index, &value), 0);
      ASSERT_EQ_DOUBLE(value, 0.25, 1e-10);
   }

   YAMLnode *accepted = hypredrv_YAMLnodeCreate("fgmres", "", 0);
   add_yaml_child(accepted, "max_iter", "3", 1);
   add_yaml_child(accepted, "preconditioner", "ilu", 1);
   hypredrv_ErrorStateReset();
   hypredrv_NestedKrylovSetArgsFromYAML(&nk, accepted);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(nk.runtime);
   ASSERT_FALSE(nk.base.is_setup);
   ASSERT_EQ(nk.solver_method, SOLVER_FGMRES);
   ASSERT_EQ(nk.precon_method, PRECON_ILU);
   hypredrv_NestedKrylovCreate(MPI_COMM_SELF, &nk, dofmap, NULL);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(hypredrv_NestedKrylovSetup((HYPRE_Solver)&nk, A, b, x), 0);
   ASSERT_EQ(HYPRE_ParVectorSetConstantValues(x, 0.0), 0);
   ASSERT_EQ(hypredrv_NestedKrylovSolve((HYPRE_Solver)&nk, NULL, b, x), 0);
   HYPRE_BigInt index = 0;
   HYPRE_Complex value = 0.0;
   ASSERT_EQ(HYPRE_IJVectorGetValues(ij_x, 1, &index, &value), 0);
   ASSERT_EQ_DOUBLE(value, 0.25, 1e-10);
   hypredrv_YAMLnodeDestroy(accepted);

   YAMLnode *solver_only = hypredrv_YAMLnodeCreate("gmres", "", 0);
   add_yaml_child(solver_only, "max_iter", "4", 1);
   hypredrv_NestedKrylovSetArgsFromYAML(&nk, solver_only);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(nk.precon_method, PRECON_ILU);
   ASSERT_TRUE(nk.has_precon);
   ASSERT_NULL(nk.runtime);
   hypredrv_YAMLnodeDestroy(solver_only);

   hypredrv_NestedKrylovDestroy(&nk);
   hypredrv_PreconArgsDestroyOwnedConfig(nk.precon_method, &nk.precon);
   hypredrv_IntArrayDestroy(&dofmap);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_x), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
}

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
         add_yaml_child(method, "reuse", policies[j], 1);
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
   add_yaml_child(node, "reuse", "symbolic", 1);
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
   if (argc < 2 || strcmp(argv[1], "--direct"))
   {
      RUN_TEST(test_nested_krylov_null_and_invalid_paths);
      RUN_TEST(test_nested_krylov_solver_matrix_no_precon);
      RUN_TEST(test_nested_krylov_solver_method_parsing);
      RUN_TEST(test_nested_krylov_yaml_preserves_children);
      RUN_TEST(test_nested_krylov_setup_without_vectors);
      RUN_TEST(test_nested_krylov_precon_missing_operators);
      RUN_TEST(test_nested_mgr_rejects_short_marker_storage);
      RUN_TEST(test_nested_krylov_solver_matrix_with_amg_precon);
      RUN_TEST(test_nested_krylov_rejected_precon_keeps_live_solver);
      RUN_TEST(test_nested_krylov_precon_ilu_matrix);
      RUN_TEST(test_nested_krylov_precon_fsai_matrix);
      RUN_TEST(test_nested_krylov_precon_schwarz_matrix);
      RUN_TEST(test_nested_krylov_destroy_clears_mgr_runtime_state);
      RUN_TEST(test_nested_krylov_matched_schur_requires_fgmres);
   }

   TEST_HYPRE_FINALIZE();

   MPI_Finalize();
   return 0;
}
