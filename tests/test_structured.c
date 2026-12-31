/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

/*-----------------------------------------------------------------------------
 * Struct/SStruct interfaces through the ordinary solve lifecycle.
 * Runs on any number of MPI ranks (registered for one and two).
 *-----------------------------------------------------------------------------*/

#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HYPRE.h"
#include "HYPREDRV.h"
#include "internal/algebra.h"
#include "internal/args.h"
#include "internal/bridge_interface.h"
#include "internal/compatibility.h"
#include "internal/error.h"
#include "object.h"
#include "test_helpers.h"

/* Single precision runs only the checks that need no solve: the solve tests stay
 * compiled but unused there. */
#if defined(HYPRE_SINGLE) && defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

#if HYPREDRV_HAVE_STRUCTURED
#include "_hypre_sstruct_mv.h"
#include "_hypre_struct_mv.h"
#include "test_structured_helpers.h"

static HYPREDRV_t
structured_create(const char *yaml)
{
   HYPREDRV_t obj     = NULL;
   char      *argv[1] = {(char *)yaml};
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   return obj;
}

/* Print the queued diagnostics of an unexpected failure before asserting. */
#define STRUCTURED_OK(call)                                                           \
   do                                                                                 \
   {                                                                                  \
      uint32_t structured_code = (call);                                              \
      if (structured_code != ERROR_NONE) HYPREDRV_ErrorCodeDescribe(structured_code); \
      ASSERT_EQ(structured_code, ERROR_NONE);                                         \
   } while (0)

static void
structured_solve(HYPREDRV_t obj)
{
   STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));
   STRUCTURED_OK(HYPREDRV_LinearSolverSetup(obj));
   STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
}

#define YAML_HEAD(_iface) \
   "general:\n  statistics: off\nlinear_system:\n  interface: " _iface "\n"
#define YAML_STRUCT(_rest) YAML_HEAD("struct") _rest
#define YAML_SSTRUCT(_rest) YAML_HEAD("sstruct") _rest

/* hypre's unstructured interpolation setup crashes on device objects. Kept out of the
 * YAML_* arguments: MSVC rejects preprocessor directives there. */
#ifdef HYPRE_USING_GPU
#define HOST_INTERP
#else
#define HOST_INTERP "    interp_type: unstructured\n"
#endif

typedef struct
{
   int    iters;
   int    converged;
   double norm;
   double setup_time;
   double solve_time;
} StructuredResult;

static StructuredResult
structured_query(HYPREDRV_t obj)
{
   StructuredResult r = {0, 0, -1.0, -1.0, -1.0};
   STRUCTURED_OK(HYPREDRV_LinearSolverGetNumIter(obj, &r.iters));
   STRUCTURED_OK(HYPREDRV_LinearSolverGetConverged(obj, &r.converged));
   STRUCTURED_OK(HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, &r.norm));
   STRUCTURED_OK(HYPREDRV_LinearSolverGetSetupTime(obj, &r.setup_time));
   STRUCTURED_OK(HYPREDRV_LinearSolverGetSolveTime(obj, &r.solve_time));
   return r;
}

static void
structured_destroy(HYPREDRV_t *obj)
{
   STRUCTURED_OK(HYPREDRV_LinearSolverDestroy(*obj));
   STRUCTURED_OK(HYPREDRV_Destroy(obj));
}

static void
struct_attach(HYPREDRV_t obj, TestStructSystem *sys, int with_solution)
{
   STRUCTURED_OK(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)sys->A));
   STRUCTURED_OK(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)sys->b));
   if (with_solution)
      STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)sys->x));
}

static void
sstruct_attach(HYPREDRV_t obj, TestSStructSystem *sys, int with_solution)
{
   STRUCTURED_OK(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)sys->A));
   STRUCTURED_OK(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)sys->b));
   if (with_solution)
      STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)sys->x));
}

/* A call that must fail on every rank; the next API call resets diagnostics. */
#define STRUCTURED_FAILS(call) ASSERT_TRUE((call) != ERROR_NONE)

/*-----------------------------------------------------------------------------
 * Direct hypre reference solves (nonzero-guess mode, like the solver role)
 *-----------------------------------------------------------------------------*/

static int
direct_struct(int use_smg, TestStructSystem *sys, HYPRE_StructVector x, double tol,
              int max_iter)
{
   HYPRE_StructSolver solver = NULL;
   HYPRE_Int          iters  = 0;
   if (use_smg)
   {
      HYPRE_StructSMGCreate(MPI_COMM_WORLD, &solver);
      HYPRE_StructSMGSetTol(solver, tol);
      HYPRE_StructSMGSetMaxIter(solver, max_iter);
      HYPRE_StructSMGSetNonZeroGuess(solver);
      HYPRE_StructSMGSetup(solver, sys->A, sys->b, x);
      HYPRE_StructSMGSolve(solver, sys->A, sys->b, x);
      HYPRE_StructSMGGetNumIterations(solver, &iters);
      HYPRE_StructSMGDestroy(solver);
   }
   else
   {
      HYPRE_StructPFMGCreate(MPI_COMM_WORLD, &solver);
      HYPRE_StructPFMGSetTol(solver, tol);
      HYPRE_StructPFMGSetMaxIter(solver, max_iter);
      HYPRE_StructPFMGSetNonZeroGuess(solver);
      HYPRE_StructPFMGSetup(solver, sys->A, sys->b, x);
      HYPRE_StructPFMGSolve(solver, sys->A, sys->b, x);
      HYPRE_StructPFMGGetNumIterations(solver, &iters);
      HYPRE_StructPFMGDestroy(solver);
   }
   ASSERT_EQ(HYPRE_GetError(), 0);
   return (int)iters;
}

typedef enum
{
   DIRECT_SYSPFMG,
   DIRECT_SPLIT,
   DIRECT_SSAMG
} DirectSStruct;

static int
direct_sstruct(DirectSStruct method, TestSStructSystem *sys, HYPRE_SStructVector x,
               double tol, int max_iter)
{
   HYPRE_SStructSolver solver = NULL;
   HYPRE_Int           iters  = 0;
   if (method == DIRECT_SYSPFMG)
   {
      HYPRE_SStructSysPFMGCreate(MPI_COMM_WORLD, &solver);
      HYPRE_SStructSysPFMGSetTol(solver, tol);
      HYPRE_SStructSysPFMGSetMaxIter(solver, max_iter);
      HYPRE_SStructSysPFMGSetNonZeroGuess(solver);
      HYPRE_SStructSysPFMGSetup(solver, sys->A, sys->b, x);
      HYPRE_SStructSysPFMGSolve(solver, sys->A, sys->b, x);
      HYPRE_SStructSysPFMGGetNumIterations(solver, &iters);
      HYPRE_SStructSysPFMGDestroy(solver);
   }
   else if (method == DIRECT_SPLIT)
   {
      HYPRE_SStructSplitCreate(MPI_COMM_WORLD, &solver);
      HYPRE_SStructSplitSetTol(solver, tol);
      HYPRE_SStructSplitSetMaxIter(solver, max_iter);
      HYPRE_SStructSplitSetNonZeroGuess(solver);
      HYPRE_SStructSplitSetup(solver, sys->A, sys->b, x);
      HYPRE_SStructSplitSolve(solver, sys->A, sys->b, x);
      HYPRE_SStructSplitGetNumIterations(solver, &iters);
      HYPRE_SStructSplitDestroy(solver);
   }
   else
   {
      HYPRE_SStructSSAMGCreate(MPI_COMM_WORLD, &solver);
      HYPRE_SStructSSAMGSetTol(solver, tol);
      HYPRE_SStructSSAMGSetMaxIter(solver, max_iter);
      HYPRE_SStructSSAMGSetNonZeroGuess(solver);
      HYPRE_SStructSSAMGSetInterpType(solver, -1); /* hypredrive's default */
      HYPRE_SStructSSAMGSetup(solver, sys->A, sys->b, x);
      HYPRE_SStructSSAMGSolve(solver, sys->A, sys->b, x);
      HYPRE_SStructSSAMGGetNumIterations(solver, &iters);
      HYPRE_SStructSSAMGDestroy(solver);
   }
   ASSERT_EQ(HYPRE_GetError(), 0);
   return (int)iters;
}

/*-----------------------------------------------------------------------------
 * Struct: standalone PFMG and SMG
 *-----------------------------------------------------------------------------*/

/* Mapped YAML with a caller-supplied solution, checked against a direct hypre
 * solve: same iteration count, same solution, verified residual and timings. */
static void
check_struct_standalone(const char *yaml, int use_smg)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPREDRV_t obj = structured_create(yaml);
   struct_attach(obj, &sys, 1);
   structured_solve(obj);
   StructuredResult r = structured_query(obj);
   ASSERT_TRUE(r.converged);
   ASSERT_TRUE(r.iters > 0);
   ASSERT_TRUE(r.norm >= 0.0 && r.norm <= 1.0e-8);
   ASSERT_TRUE(r.setup_time > 0.0 && r.solve_time > 0.0);
   ASSERT_EQ_DOUBLE(r.norm, test_struct_relative_residual(sys.A, sys.b, sys.x), 1.0e-12);

   HYPRE_StructVector reference = test_struct_vector_create(sys.grid, 0.0);
   ASSERT_EQ(direct_struct(use_smg, &sys, reference, 1.0e-8, 100), r.iters);
   ASSERT_TRUE(test_struct_distance(sys.x, reference) < 1.0e-12);
   HYPRE_StructVectorDestroy(reference);

   /* The handle getters return the original attachments. */
   HYPRE_Matrix A = NULL;
   HYPRE_Vector b = NULL, x = NULL;
   STRUCTURED_OK(HYPREDRV_LinearSystemGetMatrix(obj, &A));
   STRUCTURED_OK(HYPREDRV_LinearSystemGetRHS(obj, &b));
   STRUCTURED_OK(HYPREDRV_LinearSystemGetSolution(obj, &x));
   ASSERT_PTR_EQ(A, sys.A);
   ASSERT_PTR_EQ(b, sys.b);
   ASSERT_PTR_EQ(x, sys.x);
   double x_norm = 0.0;
   STRUCTURED_OK(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L2", &x_norm));
   ASSERT_EQ_DOUBLE(x_norm, (double)sys.n, 1.0e-4);

   structured_destroy(&obj);
   /* Caller-owned objects stay usable after the driver is destroyed. */
   ASSERT_TRUE(test_struct_relative_residual(sys.A, sys.b, sys.x) <= 1.0e-8);
   test_struct_system_destroy(&sys);
}

static void
test_struct_pfmg_mapped(void)
{
   check_struct_standalone(
      YAML_STRUCT("solver:\n  pfmg:\n    relative_tol: 1.0e-8\n    max_iter: 100\n"), 0);
}

static void
test_struct_smg_mapped(void)
{
   check_struct_standalone(YAML_STRUCT("solver:\n  smg:\n    relative_tol: 1.0e-8\n"), 1);
}

/* Scalar YAML (`solver: pfmg`) with standalone defaults and an internally
 * allocated solution; the omitted preconditioner resolves to `none`. */
static void
check_struct_scalar(const char *yaml, solver_t method)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPREDRV_t obj = structured_create(yaml);
   ASSERT_EQ((int)obj->iargs->solver.method, (int)method);
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method, (int)PRECON_NONE);
   struct_attach(obj, &sys, 0);
   structured_solve(obj);
   ASSERT_TRUE(!obj->precon || obj->precon->args->method == PRECON_NONE);
   StructuredResult r = structured_query(obj);
   ASSERT_TRUE(r.converged);
   ASSERT_TRUE(r.norm >= 0.0 && r.norm <= 1.0e-6);
   HYPRE_Vector x = NULL;
   STRUCTURED_OK(HYPREDRV_LinearSystemGetSolution(obj, &x));
   ASSERT_NOT_NULL(x);
   ASSERT_TRUE(x != (HYPRE_Vector)sys.x);
   ASSERT_TRUE(obj->vec_x.owned);
   ASSERT_TRUE(test_struct_relative_residual(sys.A, sys.b, (HYPRE_StructVector)x) <=
               1.0e-6);
   structured_destroy(&obj);
   test_struct_system_destroy(&sys);
}

static void
test_struct_scalar_yaml(void)
{
   check_struct_scalar(YAML_STRUCT("solver: pfmg\n"), SOLVER_PFMG);
   check_struct_scalar(YAML_STRUCT("solver: smg\n"), SOLVER_SMG);
}

/* Reaching max_iter is a clean hypre return and must report "not converged";
 * fixed-cycle mode (relative_tol: 0) never reports convergence. */
static void
test_struct_nonconvergence(void)
{
   const char *yamls[] = {
      YAML_STRUCT("solver:\n  pfmg:\n    relative_tol: 1.0e-12\n    max_iter: 2\n"),
      YAML_STRUCT("solver:\n  smg:\n    relative_tol: 1.0e-14\n    max_iter: 1\n"),
      YAML_STRUCT("solver:\n  pfmg:\n    relative_tol: 0.0\n    max_iter: 3\n"),
   };
   int expected_iters[] = {2, 1, 3};
   for (int i = 0; i < 3; i++)
   {
      TestStructSystem sys;
      test_struct_system_create(12, &sys);
      HYPREDRV_t obj = structured_create(yamls[i]);
      struct_attach(obj, &sys, 1);
      structured_solve(obj);
      StructuredResult r = structured_query(obj);
      ASSERT_EQ(r.iters, expected_iters[i]);
      ASSERT_FALSE(r.converged);
      ASSERT_TRUE(r.norm > 0.0 && r.norm < 1.0);
      ASSERT_EQ_DOUBLE(r.norm, test_struct_relative_residual(sys.A, sys.b, sys.x),
                       1.0e-12);
      structured_destroy(&obj);
      test_struct_system_destroy(&sys);
   }
}

/* A tolerance change reaches the live solver and survives a repeated setup,
 * which recreates the hierarchy without an intervening create. */
static void
test_struct_tolerance_and_resetup(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPREDRV_t obj = structured_create(YAML_STRUCT("solver:\n  pfmg:\n    logging: 0\n"));
   struct_attach(obj, &sys, 1);
   structured_solve(obj);
   StructuredResult loose = structured_query(obj);
   ASSERT_TRUE(loose.converged && loose.norm <= 1.0e-6);

   /* Live change, repeated apply from a fresh zero guess. */
   STRUCTURED_OK(HYPREDRV_LinearSolverSetRelativeTol(obj, 1.0e-10));
   ASSERT_EQ(HYPRE_StructVectorSetConstantValues(sys.x, 0.0), 0);
   STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
   StructuredResult tight = structured_query(obj);
   ASSERT_TRUE(tight.converged && tight.norm <= 1.0e-10);
   ASSERT_TRUE(tight.iters > loose.iters);

   /* Repeated setup without create: the recreated hierarchy keeps the tolerance. */
   ASSERT_EQ(HYPRE_StructVectorSetConstantValues(sys.x, 0.0), 0);
   STRUCTURED_OK(HYPREDRV_LinearSolverSetup(obj));
   STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
   StructuredResult again = structured_query(obj);
   ASSERT_TRUE(again.converged && again.norm <= 1.0e-10);
   ASSERT_EQ(again.iters, tight.iters);

   /* A new create also uses the persisted tolerance. */
   ASSERT_EQ(HYPRE_StructVectorSetConstantValues(sys.x, 0.0), 0);
   structured_solve(obj);
   StructuredResult recreated = structured_query(obj);
   ASSERT_EQ(recreated.iters, tight.iters);
   ASSERT_TRUE(recreated.setup_time > 0.0);
   structured_destroy(&obj);
   test_struct_system_destroy(&sys);
}

/* The solver role honors the supplied guess: one cycle from the exact solution
 * stays exact. A zero RHS returns x = 0 with no iterations (hypre's behavior),
 * measured against 1 and therefore converged. */
static void
test_struct_exact_start_and_zero_rhs(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPREDRV_t obj = structured_create(
      YAML_STRUCT("solver:\n  pfmg:\n    relative_tol: 1.0e-8\n    max_iter: 1\n"));
   struct_attach(obj, &sys, 0);
   STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)sys.xref));
   structured_solve(obj);
   StructuredResult exact = structured_query(obj);
   ASSERT_EQ(exact.iters, 1); /* multigrid always runs a cycle */
   ASSERT_TRUE(exact.converged);
   ASSERT_TRUE(exact.norm <= 1.0e-12);
   structured_destroy(&obj);

   HYPRE_StructVector zero = test_struct_vector_create(sys.grid, 0.0);
   HYPRE_StructVector x    = test_struct_vector_create(sys.grid, 3.0);
   obj                     = structured_create(YAML_STRUCT("solver: smg\n"));
   STRUCTURED_OK(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)sys.A));
   STRUCTURED_OK(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)zero));
   STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)x));
   structured_solve(obj);
   StructuredResult r = structured_query(obj);
   ASSERT_EQ(r.iters, 0);
   ASSERT_TRUE(r.converged);
   ASSERT_EQ_DOUBLE(r.norm, 0.0, 0.0);
   ASSERT_EQ_DOUBLE(test_struct_distance(x, zero), 0.0, 0.0);
   structured_destroy(&obj);
   HYPRE_StructVectorDestroy(zero);
   HYPRE_StructVectorDestroy(x);
   test_struct_system_destroy(&sys);
}

/* Supplied guess, reset, generated guesses, reference error and aliases. */
static void
test_struct_guess_reset_reference(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPRE_StructVector guess = test_struct_vector_create(sys.grid, 2.0);
   HYPREDRV_t         obj =
      structured_create(YAML_HEAD("struct") "  init_guess_mode: ones\nsolver: pfmg\n");
   ASSERT_EQ((int)obj->iface, (int)HYPREDRV_INTERFACE_STRUCT);
   struct_attach(obj, &sys, 0);
   STRUCTURED_OK(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)sys.xref));

   /* Supplied guess: borrowed in library mode, with an owned working solution. */
   STRUCTURED_OK(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)guess));
   ASSERT_PTR_EQ(obj->vec_x0.handle, guess);
   ASSERT_FALSE(obj->vec_x0.owned);
   ASSERT_TRUE(obj->vec_x.owned);
   STRUCTURED_OK(HYPREDRV_LinearSystemResetInitialGuess(obj));
   ASSERT_EQ_DOUBLE(test_struct_distance((HYPRE_StructVector)obj->vec_x.handle, guess),
                    0.0, 0.0);
   structured_solve(obj);
   ASSERT_TRUE(structured_query(obj).converged);
   ASSERT_TRUE(test_struct_distance((HYPRE_StructVector)obj->vec_x.handle, sys.xref) <
               1.0e-3);

   /* Reset restores the guess; the reference vector is aliased as a guess. */
   STRUCTURED_OK(HYPREDRV_LinearSystemResetInitialGuess(obj));
   ASSERT_EQ_DOUBLE(test_struct_distance((HYPRE_StructVector)obj->vec_x.handle, guess),
                    0.0, 0.0);
   STRUCTURED_OK(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)sys.xref));
   ASSERT_PTR_EQ(obj->vec_x0.handle, obj->vec_xref.handle);
   STRUCTURED_OK(HYPREDRV_LinearSystemResetInitialGuess(obj));
   STRUCTURED_OK(HYPREDRV_LinearSolverSetup(obj));
   STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
   ASSERT_TRUE(structured_query(obj).norm <= 1.0e-12);
   structured_destroy(&obj);
   /* Borrowed aliases survive the driver. */
   ASSERT_EQ_DOUBLE(test_struct_distance(sys.xref, sys.xref), 0.0, 0.0);
   HYPRE_StructVectorDestroy(guess);
   test_struct_system_destroy(&sys);
}

/* Generated guesses (ones, previous) and the rel_change stopping option. */
static void
test_struct_generated_guesses_and_rel_change(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPREDRV_t obj =
      structured_create(YAML_HEAD("struct") "  init_guess_mode: ones\nsolver: pfmg\n");
   struct_attach(obj, &sys, 0);
   STRUCTURED_OK(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL));
   ASSERT_TRUE(obj->vec_x0.owned && obj->vec_x.owned);
   ASSERT_EQ_DOUBLE(
      test_struct_distance((HYPRE_StructVector)obj->vec_x0.handle, sys.xref), 0.0, 0.0);
   STRUCTURED_OK(HYPREDRV_LinearSystemResetInitialGuess(obj));
   structured_solve(obj);
   ASSERT_TRUE(structured_query(obj).converged);

   /* `previous` copies the last solution; attachments survive the reparse. */
   char *previous[1] = {"general:\n  statistics: off\nlinear_system:\n"
                        "  init_guess_mode: previous\nsolver:\n  pfmg:\n"
                        "    rel_change: on\n"};
   STRUCTURED_OK(HYPREDRV_InputArgsParse(1, previous, obj));
   ASSERT_PTR_EQ(obj->vec_b.handle, sys.b);
   HYPRE_StructVector solved = NULL;
   ASSERT_EQ(HYPRE_StructVectorClone((HYPRE_StructVector)obj->vec_x.handle, &solved), 0);
   STRUCTURED_OK(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL));
   ASSERT_EQ_DOUBLE(test_struct_distance((HYPRE_StructVector)obj->vec_x0.handle, solved),
                    0.0, 0.0);
   HYPRE_StructVectorDestroy(solved);

   /* rel_change: converged when the hypre solver stops before max_iter. */
   STRUCTURED_OK(HYPREDRV_LinearSystemResetInitialGuess(obj));
   structured_solve(obj);
   StructuredResult r = structured_query(obj);
   ASSERT_TRUE(r.converged);
   ASSERT_TRUE(r.iters < 100);
   structured_destroy(&obj);

   /* Stopping at max_iter with rel_change is not convergence, even when the
    * residual already meets a loose tolerance. */
   obj = structured_create(YAML_STRUCT("solver:\n  pfmg:\n    rel_change: on\n"
                                       "    relative_tol: 0.5\n    max_iter: 1\n"));
   struct_attach(obj, &sys, 0);
   structured_solve(obj);
   r = structured_query(obj);
   ASSERT_EQ(r.iters, 1);
   ASSERT_TRUE(r.norm <= 0.5);
   ASSERT_FALSE(r.converged);
   structured_destroy(&obj);
   test_struct_system_destroy(&sys);
}

/* A == M by default; a distinct M is rejected for standalone multigrid.
 * Same-family replacement rebuilds against the new operator. */
static void
test_struct_matrices(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPRE_StructMatrix M =
      test_struct_matrix_create(sys.grid, sys.stencil, sys.n, 5.0, -1.0);
   HYPREDRV_t obj = structured_create(YAML_STRUCT("solver: pfmg\n"));
   struct_attach(obj, &sys, 1);
   ASSERT_PTR_EQ(obj->mat_A.handle, obj->mat_M.handle);
   ASSERT_FALSE(obj->mat_M.owned);
   STRUCTURED_OK(HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)M));
   STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));
   STRUCTURED_FAILS(HYPREDRV_LinearSolverSetup(obj));

   /* Replace the system with the shifted operator (aliases M again). */
   STRUCTURED_OK(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)M));
   ASSERT_PTR_EQ(obj->mat_A.handle, obj->mat_M.handle);
   structured_solve(obj);
   ASSERT_TRUE(structured_query(obj).converged);
   ASSERT_TRUE(test_struct_relative_residual(M, sys.b, sys.x) <= 1.0e-6);
   structured_destroy(&obj);
   HYPRE_StructMatrixDestroy(M);
   test_struct_system_destroy(&sys);
}

/*-----------------------------------------------------------------------------
 * Struct: optional Krylov acceleration and Struct/SStruct preconditioning
 *-----------------------------------------------------------------------------*/

static void
test_struct_krylov(void)
{
   const char *yamls[] = {
      YAML_STRUCT("solver:\n  pcg:\n    relative_tol: 1.0e-8\n    print_level: 0\n"
                  "preconditioner: pfmg\n"),
      YAML_STRUCT("solver:\n  gmres:\n    relative_tol: 1.0e-8\n    print_level: 0\n"
                  "preconditioner:\n  smg:\n    num_pre_relax: 1\n"),
      YAML_STRUCT("solver:\n  fgmres:\n    relative_tol: 1.0e-8\n    print_level: 0\n"
                  "preconditioner: pfmg\n"),
      YAML_STRUCT("solver:\n  bicgstab:\n    relative_tol: 1.0e-8\n    print_level: 0\n"
                  "preconditioner:\n  pfmg:\n    relax_type: jacobi\n"),
      /* Omitted and explicit `none`: unpreconditioned Krylov. */
      YAML_STRUCT("solver:\n  pcg:\n    relative_tol: 1.0e-8\n    max_iter: 500\n"
                  "    print_level: 0\n"),
      YAML_STRUCT("solver:\n  gmres:\n    relative_tol: 1.0e-8\n    max_iter: 500\n"
                  "    krylov_dim: 100\n    print_level: 0\npreconditioner: none\n"),
   };
   for (size_t i = 0; i < sizeof(yamls) / sizeof(yamls[0]); i++)
   {
      TestStructSystem sys;
      test_struct_system_create(12, &sys);
      HYPREDRV_t obj = structured_create(yamls[i]);
      if (i >= 4)
         ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method,
                   (int)PRECON_NONE);
      struct_attach(obj, &sys, 1);
      structured_solve(obj);
      StructuredResult r = structured_query(obj);
      ASSERT_TRUE(r.converged);
      ASSERT_TRUE(test_struct_relative_residual(sys.A, sys.b, sys.x) <= 1.0e-7);
      if (i < 4)
      {
         /* Multigrid preconditioning: far fewer iterations than unknowns. */
         ASSERT_TRUE(r.iters < 40);
         ASSERT_TRUE(r.setup_time > 0.0);
      }
      /* Repeated apply reuses the setup. */
      ASSERT_EQ(HYPRE_StructVectorSetConstantValues(sys.x, 0.0), 0);
      STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
      ASSERT_EQ(structured_query(obj).iters, r.iters);
      structured_destroy(&obj);
      test_struct_system_destroy(&sys);
   }
}

/* hypre's GMRES, FlexGMRES and BiCGSTAB keep the matvec of their first setup. A new
 * setup must follow a matrix whose stencil grows or shrinks, and keep the tolerance. */
static void
test_struct_krylov_new_stencil(void)
{
   const char *yamls[] = {
      YAML_STRUCT("solver:\n  pcg:\n    print_level: 0\n"),
      YAML_STRUCT("solver:\n  gmres:\n    print_level: 0\n"),
      YAML_STRUCT("solver:\n  fgmres:\n    print_level: 0\n"),
      YAML_STRUCT("solver:\n  bicgstab:\n    print_level: 0\n"),
   };
   TestStructSystem sys;
   test_struct_system_create(16, &sys);
   HYPRE_Int           center[2] = {0, 0}, entry[1] = {0};
   HYPRE_StructStencil stencil  = NULL;
   HYPRE_StructMatrix  diagonal = NULL;
   int                 lo, hi;
   test_structured_strip(16, &lo, &hi);
   ASSERT_EQ(HYPRE_StructStencilCreate(2, 1, &stencil), 0);
   ASSERT_EQ(HYPRE_StructStencilSetElement(stencil, 0, center), 0);
   ASSERT_EQ(HYPRE_StructMatrixCreate(MPI_COMM_WORLD, sys.grid, stencil, &diagonal), 0);
   ASSERT_EQ(HYPRE_StructMatrixInitialize(diagonal), 0);
   if (lo <= hi)
   {
      HYPRE_Int      ilo[2] = {1, lo}, ihi[2] = {16, hi};
      size_t         count  = (size_t)16 * (size_t)(hi - lo + 1);
      HYPRE_Complex *values = (HYPRE_Complex *)malloc(count * sizeof(HYPRE_Complex));
      ASSERT_NOT_NULL(values);
      for (size_t k = 0; k < count; k++) values[k] = 4.0;
      values = test_structured_values_stage(values, count);
      ASSERT_EQ(HYPRE_StructMatrixSetBoxValues(diagonal, ilo, ihi, 1, entry, values), 0);
      test_structured_values_free(values);
   }
   ASSERT_EQ(HYPRE_StructMatrixAssemble(diagonal), 0);

   for (size_t i = 0; i < sizeof(yamls) / sizeof(yamls[0]); i++)
   {
      HYPREDRV_t         obj         = structured_create(yamls[i]);
      HYPRE_StructMatrix matrices[3] = {diagonal, sys.A, diagonal};
      struct_attach(obj, &sys, 1);
      STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));
      STRUCTURED_OK(HYPREDRV_LinearSolverSetRelativeTol(obj, 1.0e-9));
      for (int k = 0; k < 3; k++)
      {
         ASSERT_EQ(HYPRE_StructVectorSetConstantValues(sys.x, 0.0), 0);
         STRUCTURED_OK(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)matrices[k]));
         STRUCTURED_OK(HYPREDRV_LinearSolverSetup(obj));
         STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
         ASSERT_TRUE(structured_query(obj).converged);
         ASSERT_TRUE(test_struct_relative_residual(matrices[k], sys.b, sys.x) <= 1.0e-8);
      }
      structured_destroy(&obj);
   }
   HYPRE_StructMatrixDestroy(diagonal);
   HYPRE_StructStencilDestroy(stencil);
   test_struct_system_destroy(&sys);
}

/* An apply without a setup, or after the matrix is replaced, is an error. */
static void
test_struct_apply_needs_setup(void)
{
   const char *yamls[] = {YAML_STRUCT("solver: pfmg\n"), YAML_STRUCT("solver: smg\n"),
                          YAML_STRUCT("solver: pcg\npreconditioner: pfmg\n"),
                          YAML_STRUCT("solver: gmres\n")};
   for (size_t i = 0; i < sizeof(yamls) / sizeof(yamls[0]); i++)
   {
      TestStructSystem sys;
      test_struct_system_create(16, &sys);
      HYPREDRV_t obj = structured_create(yamls[i]);
      struct_attach(obj, &sys, 1);
      STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));
      STRUCTURED_FAILS(HYPREDRV_LinearSolverApply(obj));
      STRUCTURED_OK(HYPREDRV_LinearSolverSetup(obj));
      STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
      STRUCTURED_OK(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)sys.A));
      STRUCTURED_FAILS(HYPREDRV_LinearSolverApply(obj));
      STRUCTURED_OK(HYPREDRV_LinearSolverSetup(obj));
      STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
      ASSERT_TRUE(structured_query(obj).converged);
      structured_destroy(&obj);
      test_struct_system_destroy(&sys);
   }
}

/* One object solves systems on different grids: the guess and solution it created for
 * the first are replaced, and a caller's mismatched solution is still an error. */
static void
test_struct_new_grid(void)
{
   for (int with_solution = 0; with_solution < 2; with_solution++)
   {
      TestStructSystem first, second;
      test_struct_system_create(12, &first);
      test_struct_system_create(16, &second);
      HYPREDRV_t obj = structured_create(
         YAML_STRUCT("solver:\n  pcg:\n    print_level: 0\npreconditioner: pfmg\n"));
      struct_attach(obj, &first, 0);
      structured_solve(obj);
      STRUCTURED_OK(HYPREDRV_LinearSolverDestroy(obj));

      struct_attach(obj, &second, with_solution);
      structured_solve(obj);
      ASSERT_TRUE(structured_query(obj).converged);
      HYPRE_Vector x = NULL;
      STRUCTURED_OK(HYPREDRV_LinearSystemGetSolution(obj, &x));
      ASSERT_TRUE(!with_solution || x == (HYPRE_Vector)second.x);
      ASSERT_TRUE(test_struct_relative_residual(second.A, second.b,
                                                (HYPRE_StructVector)x) <= 1.0e-5);

      STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)first.x));
      STRUCTURED_FAILS(HYPREDRV_LinearSolverSetup(obj));
      ASSERT_PTR_EQ(obj->vec_x.handle, (HYPRE_Vector)first.x);
      structured_destroy(&obj);
      test_struct_system_destroy(&second);
      test_struct_system_destroy(&first);
   }
}

/* Static reuse with a Struct/SStruct preconditioner: the second system skips the
 * hierarchy setup and still converges with the retained multigrid. */
static void
test_struct_precon_reuse(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   /* Reuse schedules follow the statistics' linear-system counter. */
   HYPREDRV_t obj = structured_create(
      "general:\n  statistics: on\nlinear_system:\n  interface: struct\n"
      "solver:\n  pcg:\n    relative_tol: 1.0e-8\n    print_level: 0\n"
      "preconditioner:\n  pfmg:\n    num_pre_relax: 1\n  reuse: always\n");
   struct_attach(obj, &sys, 1);
   /* A library caller marks each new system; the schedule counts them. */
   STRUCTURED_OK(HYPREDRV_AnnotateBegin(obj, "system", -1));
   STRUCTURED_OK(HYPREDRV_AnnotateEnd(obj, "system", -1));
   structured_solve(obj);
   StructuredResult first = structured_query(obj);
   ASSERT_TRUE(first.converged);
   ASSERT_TRUE(obj->precon_is_setup);
   HYPRE_Precon retained = obj->precon;
   STRUCTURED_OK(HYPREDRV_LinearSolverDestroy(obj));
   ASSERT_PTR_EQ(obj->precon, retained);

   ASSERT_EQ(HYPRE_StructVectorSetConstantValues(sys.x, 0.0), 0);
   STRUCTURED_OK(HYPREDRV_AnnotateBegin(obj, "system", -1));
   STRUCTURED_OK(HYPREDRV_AnnotateEnd(obj, "system", -1));
   structured_solve(obj);
   StructuredResult second = structured_query(obj);
   ASSERT_PTR_EQ(obj->precon, retained);
   ASSERT_TRUE(second.converged);
   ASSERT_EQ(second.iters, first.iters);
   ASSERT_TRUE(test_struct_relative_residual(sys.A, sys.b, sys.x) <= 1.0e-7);

   /* An adaptive policy inspects IJ-oriented history and is rejected. */
   char *adaptive[1] = {
      YAML_STRUCT("solver: pcg\npreconditioner:\n  pfmg:\n    num_pre_relax: 1\n"
                  "  reuse:\n    policy: adaptive\n")};
   STRUCTURED_FAILS(HYPREDRV_InputArgsParse(1, adaptive, obj));
   structured_destroy(&obj);
   test_struct_system_destroy(&sys);
}

static HYPRE_Int
direct_pfmg_precond_setup(HYPRE_StructSolver solver, HYPRE_StructMatrix A,
                          HYPRE_StructVector b, HYPRE_StructVector x)
{
   (void)solver;
   (void)A;
   (void)b;
   (void)x;
   return 0;
}

/* A != M: PCG builds its matvec from A while PFMG is built from and applied
 * with M. The result matches a direct hypre solve preconditioned with M. */
static HYPRE_StructMatrix g_direct_M = NULL;

static HYPRE_Int
direct_pfmg_precond_solve(HYPRE_StructSolver solver, HYPRE_StructMatrix A,
                          HYPRE_StructVector b, HYPRE_StructVector x)
{
   (void)A;
   return HYPRE_StructPFMGSolve(solver, g_direct_M, b, x);
}

static void
test_struct_distinct_precmat(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   /* Same layout, different coefficients. */
   HYPRE_StructMatrix M =
      test_struct_matrix_create(sys.grid, sys.stencil, sys.n, 4.5, -1.0);
   HYPREDRV_t obj = structured_create(
      YAML_STRUCT("solver:\n  pcg:\n    relative_tol: 1.0e-10\n    print_level: 0\n"
                  "preconditioner: pfmg\n"));
   struct_attach(obj, &sys, 1);
   STRUCTURED_OK(HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)M));
   ASSERT_TRUE(obj->mat_A.handle != obj->mat_M.handle);
   structured_solve(obj);
   StructuredResult r = structured_query(obj);
   ASSERT_TRUE(r.converged);
   ASSERT_TRUE(test_struct_relative_residual(sys.A, sys.b, sys.x) <= 1.0e-9);

   HYPRE_StructVector reference = test_struct_vector_create(sys.grid, 0.0);
   HYPRE_StructSolver pcg = NULL, pfmg = NULL;
   HYPRE_Int          iters = 0;
   HYPRE_StructPFMGCreate(MPI_COMM_WORLD, &pfmg);
   HYPRE_StructPFMGSetTol(pfmg, 0.0);
   HYPRE_StructPFMGSetMaxIter(pfmg, 1);
   HYPRE_StructPFMGSetZeroGuess(pfmg);
   HYPRE_StructPFMGSetup(pfmg, M, sys.b, reference);
   g_direct_M = M;
   HYPRE_StructPCGCreate(MPI_COMM_WORLD, &pcg);
   HYPRE_StructPCGSetTol(pcg, 1.0e-10);
   HYPRE_StructPCGSetMaxIter(pcg, 100);
   HYPRE_StructPCGSetTwoNorm(pcg, 1);
   HYPRE_StructPCGSetPrecond(pcg, direct_pfmg_precond_solve, direct_pfmg_precond_setup,
                             pfmg);
   HYPRE_StructPCGSetup(pcg, sys.A, sys.b, reference);
   HYPRE_StructPCGSolve(pcg, sys.A, sys.b, reference);
   HYPRE_StructPCGGetNumIterations(pcg, &iters);
   HYPRE_StructPCGDestroy(pcg);
   HYPRE_StructPFMGDestroy(pfmg);
   ASSERT_EQ(HYPRE_GetError(), 0);
   ASSERT_EQ((int)iters, r.iters);
   ASSERT_TRUE(test_struct_distance(sys.x, reference) < 1.0e-10);
   HYPRE_StructVectorDestroy(reference);

   structured_destroy(&obj);
   HYPRE_StructMatrixDestroy(M);
   test_struct_system_destroy(&sys);
}

/* Standalone PreconCreate/Setup/Apply equals one zero-guess PFMG cycle. */
static void
test_struct_precon_standalone(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPRE_StructVector out = test_struct_vector_create(sys.grid, 7.0);
   HYPREDRV_t obj = structured_create(YAML_STRUCT("solver: pcg\npreconditioner: pfmg\n"));
   struct_attach(obj, &sys, 0);
   STRUCTURED_OK(HYPREDRV_PreconCreate(obj));
   /* Setup allocates the omitted solution it needs for layouts. */
   STRUCTURED_OK(HYPREDRV_PreconSetup(obj));
   ASSERT_NOT_NULL(obj->vec_x.handle);
   STRUCTURED_OK(HYPREDRV_PreconApply(obj, (HYPRE_Vector)sys.b, (HYPRE_Vector)out));

   HYPRE_StructVector reference = test_struct_vector_create(sys.grid, 0.0);
   HYPRE_StructSolver pfmg      = NULL;
   HYPRE_StructPFMGCreate(MPI_COMM_WORLD, &pfmg);
   HYPRE_StructPFMGSetTol(pfmg, 0.0);
   HYPRE_StructPFMGSetMaxIter(pfmg, 1);
   HYPRE_StructPFMGSetZeroGuess(pfmg);
   HYPRE_StructPFMGSetup(pfmg, sys.A, sys.b, reference);
   HYPRE_StructPFMGSolve(pfmg, sys.A, sys.b, reference);
   HYPRE_StructPFMGDestroy(pfmg);
   ASSERT_TRUE(test_struct_distance(out, reference) < 1.0e-12);
   ASSERT_TRUE(test_struct_distance(out, sys.xref) < (double)sys.n);

   /* A preconditioning matrix is what the setup and the apply use: M = 2 A. */
   HYPRE_StructMatrix M =
      test_struct_matrix_create(sys.grid, sys.stencil, sys.n, 8.0, -2.0);
   STRUCTURED_OK(HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)M));
   STRUCTURED_OK(HYPREDRV_PreconSetup(obj));
   STRUCTURED_OK(HYPREDRV_PreconApply(obj, (HYPRE_Vector)sys.b, (HYPRE_Vector)out));
   ASSERT_EQ(HYPRE_StructVectorScaleValues(out, 2.0), 0);
   ASSERT_TRUE(test_struct_distance(out, reference) < 1.0e-12);
   STRUCTURED_OK(HYPREDRV_LinearSystemSetPrecMatrix(obj, NULL));
   HYPRE_StructMatrixDestroy(M);
   STRUCTURED_OK(HYPREDRV_PreconSetup(obj));
   HYPRE_StructVectorDestroy(reference);

   /* Apply vectors must be laid out like the setup vectors. */
   HYPRE_StructGrid   other_grid = test_struct_grid_create(8);
   HYPRE_StructVector other      = test_struct_vector_create(other_grid, 0.0);
   STRUCTURED_FAILS(HYPREDRV_PreconApply(obj, (HYPRE_Vector)sys.b, (HYPRE_Vector)other));
   HYPRE_StructVectorDestroy(other);
   HYPRE_StructGridDestroy(other_grid);

   STRUCTURED_OK(HYPREDRV_PreconDestroy(obj));
   STRUCTURED_OK(HYPREDRV_Destroy(&obj));
   HYPRE_StructVectorDestroy(out);
   test_struct_system_destroy(&sys);
}

/*-----------------------------------------------------------------------------
 * Configuration: combination table, transactional rejection, inheritance
 *-----------------------------------------------------------------------------*/

static void
test_config_rejections(void)
{
   const char *valid     = YAML_STRUCT("solver: pfmg\n");
   const char *invalid[] = {
      /* An explicit incompatible preconditioner. */
      YAML_STRUCT("solver: pcg\npreconditioner: amg\n"),
      YAML_STRUCT("solver: pcg\npreconditioner: ssamg\n"),
      /* A standalone method takes no preconditioner. */
      YAML_STRUCT("solver: pfmg\npreconditioner: smg\n"),
      /* Struct/SStruct solver names need their own interface. */
      "general:\n  statistics: off\nsolver: pfmg\npreconditioner: amg\n",
      YAML_HEAD("ij") "solver: ssamg\npreconditioner: amg\n",
      YAML_STRUCT("solver: syspfmg\n"),
      YAML_SSTRUCT("solver: smg\n"),
      YAML_SSTRUCT("solver: gmres\npreconditioner: pfmg\n"),
      /* Standalone max_iter: 0 and invalid options. */
      YAML_STRUCT("solver:\n  pfmg:\n    max_iter: 0\n"),
      YAML_SSTRUCT("solver:\n  ssamg:\n    max_iter: 0\n"),
      YAML_STRUCT("solver:\n  pfmg:\n    jacobi_weight: 3.0\n"),
      YAML_STRUCT("solver:\n  pfmg:\n    relax_type: bogus\n"),
      YAML_STRUCT("solver:\n  smg:\n    unknown_key: 1\n"),
      YAML_SSTRUCT("solver:\n  split:\n    struct_solver: amg\n"),
      /* IJ-only features requested explicitly. */
      YAML_STRUCT("solver:\n  pcg:\n    max_iter: 10\n  scaling:\n    enabled: on\n"),
      YAML_HEAD("struct") "  init_guess_mode: random\nsolver: pfmg\n",
      YAML_HEAD("struct") "  matrix_filename: A.out\nsolver: pcg\n",
      YAML_HEAD("struct") "  rhs_filename: b.out\nsolver: pcg\n",
      YAML_HEAD("struct") "  precmat_filename: M.out\nsolver: pcg\n",
      YAML_HEAD("struct") "  precmat_basename: M\nsolver: pcg\n",
      YAML_HEAD("struct") "  xref_filename: x.out\nsolver: pcg\n",
      YAML_HEAD("struct") "  dof_labels: {u: 0, p: 1}\nsolver: pcg\n",
      /* A list of options: only the preconditioner section takes variants. */
      YAML_STRUCT("solver:\n  smg:\n    - max_iter: 5\n    - max_iter: 6\n"),
#ifdef HYPRE_USING_GPU
      /* hypre's unstructured SSAMG interpolation setup crashes on device objects. */
      YAML_SSTRUCT("solver:\n  ssamg:\n    interp_type: unstructured\n"),
      YAML_SSTRUCT("solver: pcg\npreconditioner:\n  ssamg:\n"
                   "    interp_type: unstructured\n"),
#endif
      YAML_HEAD("bogus") "solver: pcg\npreconditioner: amg\n",
   };
   HYPREDRV_t        obj       = structured_create(valid);
   const input_args *installed = obj->iargs;
   for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++)
   {
      char *argv[1] = {(char *)invalid[i]};
      if (HYPREDRV_InputArgsParse(1, argv, obj) == ERROR_NONE)
      {
         fprintf(stderr, "configuration %zu was accepted:\n%s\n", i, invalid[i]);
         ASSERT_TRUE(0);
      }
      /* Rejected input leaves the installed configuration untouched. */
      ASSERT_PTR_EQ(obj->iargs, installed);
      ASSERT_EQ((int)obj->iargs->solver.method, (int)SOLVER_PFMG);
      ASSERT_EQ((int)obj->iface, (int)HYPREDRV_INTERFACE_STRUCT);
   }
   STRUCTURED_OK(HYPREDRV_Destroy(&obj));
}

#ifdef HYPRE_USING_GPU
/* hypredrive never migrates Struct/SStruct objects: they must live where
 * general.exec_policy runs, and a host run needs host-built objects. */
static void
test_struct_residency(void)
{
   const char *device_yaml = YAML_STRUCT("solver: pfmg\n");
   const char *host_yaml   = "general:\n  statistics: off\n  exec_policy: host\n"
                             "linear_system:\n  interface: struct\nsolver: pfmg\n";
   const char *yamls[2]    = {device_yaml, host_yaml};
   for (int host_objects = 0; host_objects < 2; host_objects++)
   {
      TestStructSystem sys;
      if (host_objects)
      {
         ASSERT_EQ(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), 0);
         ASSERT_EQ(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), 0);
      }
      test_struct_system_create(12, &sys);
      for (int host_policy = 0; host_policy < 2; host_policy++)
      {
         HYPREDRV_t obj = structured_create(yamls[host_policy]);
         struct_attach(obj, &sys, 1);
         uint32_t code = HYPREDRV_LinearSolverCreate(obj);
         if (code == ERROR_NONE) code = HYPREDRV_LinearSolverSetup(obj);
         if (host_objects == host_policy)
         {
            ASSERT_EQ_U32(code, ERROR_NONE);
            STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
            StructuredResult r = structured_query(obj);
            ASSERT_TRUE(r.converged && r.norm <= 1.0e-6);
            ASSERT_TRUE(test_struct_relative_residual(sys.A, sys.b, sys.x) <= 1.0e-6);
            ASSERT_EQ(HYPRE_StructVectorSetConstantValues(sys.x, 0.0), 0);
         }
         else
         {
            ASSERT_TRUE(code != ERROR_NONE);
            HYPREDRV_ErrorCodeClear();
         }
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      }
      test_struct_system_destroy(&sys);
      if (host_objects)
      {
         ASSERT_EQ(HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE), 0);
         ASSERT_EQ(HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE), 0);
      }
   }
}
#endif

/* An omitted interface inherits the bound one; an explicit change is rejected
 * while attachments exist, and compatible/incompatible presets follow suit. */
static void
test_config_interface_binding(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPREDRV_t obj = structured_create(YAML_STRUCT("solver: pfmg\n"));
   struct_attach(obj, &sys, 1);
   structured_solve(obj);

   /* Reparse without the key: still struct, attachments preserved. */
   char *inherit[1] = {"general:\n  statistics: off\nsolver: smg\n"};
   STRUCTURED_OK(HYPREDRV_InputArgsParse(1, inherit, obj));
   ASSERT_EQ((int)obj->iface, (int)HYPREDRV_INTERFACE_STRUCT);
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method, (int)PRECON_NONE);
   ASSERT_PTR_EQ(obj->mat_A.handle, sys.A);
   ASSERT_EQ((int)obj->mat_A.kind, (int)HYPREDRV_INTERFACE_STRUCT);
   ASSERT_EQ(HYPRE_StructVectorSetConstantValues(sys.x, 0.0), 0);
   structured_solve(obj);
   ASSERT_TRUE(structured_query(obj).converged);

   /* Changing the interface of attached objects is rejected transactionally. */
   const input_args *installed = obj->iargs;
   char             *change[2] = {YAML_HEAD("ij") "solver: pcg\npreconditioner: amg\n",
                                  YAML_SSTRUCT("solver: ssamg\n")};
   for (int i = 0; i < 2; i++)
   {
      STRUCTURED_FAILS(HYPREDRV_InputArgsParse(1, &change[i], obj));
      ASSERT_PTR_EQ(obj->iargs, installed);
      ASSERT_NOT_NULL(obj->solver);
      ASSERT_EQ((int)obj->iface, (int)HYPREDRV_INTERFACE_STRUCT);
   }

   /* Presets: a Krylov solver is compatible; an ij preconditioner, a solver of
    * another interface and a preconditioner under a standalone solver are not. */
   STRUCTURED_FAILS(HYPREDRV_InputArgsSetPreconPreset(obj, "poisson"));
   STRUCTURED_FAILS(HYPREDRV_InputArgsSetSolverPreset(obj, "ssamg"));
   STRUCTURED_FAILS(HYPREDRV_InputArgsSetPreconPreset(obj, "structured_pfmg"));
   ASSERT_EQ((int)obj->iargs->solver.method, (int)SOLVER_SMG);
   ASSERT_NOT_NULL(obj->solver);
   STRUCTURED_OK(HYPREDRV_InputArgsSetSolverPreset(obj, "gmres"));
   ASSERT_EQ((int)obj->iargs->solver.method, (int)SOLVER_GMRES);
   STRUCTURED_OK(HYPREDRV_InputArgsSetPreconPreset(obj, "structured_pfmg"));
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method, (int)PRECON_PFMG);
   STRUCTURED_FAILS(HYPREDRV_InputArgsSetSolverPreset(obj, "pfmg"));
   ASSERT_EQ(HYPRE_StructVectorSetConstantValues(sys.x, 0.0), 0);
   structured_solve(obj);
   ASSERT_TRUE(structured_query(obj).converged);
   structured_destroy(&obj);

   /* A fresh object accepts the other interface. */
   obj = structured_create(YAML_SSTRUCT("solver: ssamg\n"));
   ASSERT_EQ((int)obj->iface, (int)HYPREDRV_INTERFACE_SSTRUCT);
   STRUCTURED_OK(HYPREDRV_Destroy(&obj));
   test_struct_system_destroy(&sys);
}

/* Preconditioner variants: a compatible sequence switches; an incompatible
 * variant is rejected when the configuration is parsed. */
static void
test_config_variants(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPREDRV_t obj = structured_create(
      YAML_STRUCT("solver:\n  pcg:\n    relative_tol: 1.0e-8\n    print_level: 0\n"
                  "preconditioner:\n  variants:\n    - pfmg:\n        num_pre_relax: 1\n"
                  "    - smg:\n        num_pre_relax: 1\n"));
   int variants = 0;
   STRUCTURED_OK(HYPREDRV_InputArgsGetNumPreconVariants(obj, &variants));
   ASSERT_EQ(variants, 2);
   struct_attach(obj, &sys, 1);
   for (int v = 0; v < 2; v++)
   {
      STRUCTURED_OK(HYPREDRV_InputArgsSetPreconVariant(obj, v));
      ASSERT_EQ(HYPRE_StructVectorSetConstantValues(sys.x, 0.0), 0);
      structured_solve(obj);
      ASSERT_TRUE(structured_query(obj).converged);
   }
   char *mixed[1] = {YAML_STRUCT(
      "solver: pcg\npreconditioner:\n  variants:\n    - pfmg:\n        num_pre_relax: 1\n"
      "    - amg:\n        print_level: 0\n")};
   STRUCTURED_FAILS(HYPREDRV_InputArgsParse(1, mixed, obj));
   ASSERT_EQ(obj->iargs->num_precon_variants, 2);
   structured_destroy(&obj);
   test_struct_system_destroy(&sys);
}

/* IJ/ParCSR-only entry points fail with an error instead of casting. */
static void
test_unsupported_entry_points(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   HYPREDRV_t obj = structured_create(YAML_STRUCT("solver: pfmg\n"));
   struct_attach(obj, &sys, 1);
   HYPRE_Complex       *values   = NULL;
   HYPRE_MemoryLocation location = HYPRE_MEMORY_UNDEFINED;
   HYPRE_BigInt         length = 0, indptr[2] = {0, 0};
   HYPRE_Complex        buffer[1] = {0.0};
   int                  dofmap[1] = {0};
   double               norm      = 0.0;
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetRHS(obj, NULL));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemGetSolutionValues(obj, &values, &location));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemCopySolutionValues(obj, 0, buffer));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemGetSolutionLength(obj, &length));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemGetRHSValues(obj, &values));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L1", &norm));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetDofmap(obj, 1, dofmap));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetInterleavedDofmap(obj, 1, 1));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetAuxVectorFromArray(
      obj, HYPREDRV_AUX_VEC_NULLSPACE, 1, 1, buffer));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetAuxVectorFromArray(
      obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 1, 1, buffer));
   STRUCTURED_FAILS(
      HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, -1, indptr, NULL, NULL));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, -1, NULL));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetAuxMatrix(
      obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT, (HYPRE_Matrix)sys.A));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                                      (HYPRE_Vector)sys.b));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                                                      (HYPRE_Matrix)sys.A));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemBuild(obj));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemReadMatrix(obj));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemPrint(obj));
   STRUCTURED_FAILS(HYPREDRV_StateVectorUpdateAll(obj));
   STRUCTURED_FAILS(HYPREDRV_StateVectorApplyCorrection(obj, 0));
   /* The language bridges recognize the rejection by its dedicated bit before
    * they read a driver handle as an IJ object. */
   uint32_t rejected = HYPREDRV_LinearSystemCopySolutionValues(obj, 0, NULL);
   ASSERT_TRUE((rejected & HYPREDRV_BRIDGE_STRUCTURED_INTERFACE_BIT) != 0u);
   ASSERT_EQ_U32(hypredrv_BridgeRequireIJ(rejected, HYPREDRV_ErrorCodeClear), rejected);
   /* Nothing was disturbed: the system still solves. */
   ASSERT_PTR_EQ(obj->mat_A.handle, sys.A);
   structured_solve(obj);
   ASSERT_TRUE(structured_query(obj).converged);
   structured_destroy(&obj);
   test_struct_system_destroy(&sys);
}

/*-----------------------------------------------------------------------------
 * Layout compatibility, including a failure on one rank only
 *-----------------------------------------------------------------------------*/

static void
test_struct_incompatible_layouts(void)
{
   TestStructSystem sys;
   test_struct_system_create(12, &sys);
   int rank = 0, size = 1;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);

   /* A vector on another grid. */
   HYPRE_StructGrid   other_grid = test_struct_grid_create(8);
   HYPRE_StructVector other      = test_struct_vector_create(other_grid, 0.0);
   /* A vector on the same grid with a different ghost layout. */
   HYPRE_Int          ghosts[4] = {3, 3, 3, 3};
   HYPRE_StructVector wide      = NULL;
   ASSERT_EQ(HYPRE_StructVectorCreate(MPI_COMM_WORLD, sys.grid, &wide), 0);
   ASSERT_EQ(HYPRE_StructVectorSetNumGhost(wide, ghosts), 0);
   ASSERT_EQ(HYPRE_StructVectorInitialize(wide), 0);
   ASSERT_EQ(HYPRE_StructVectorAssemble(wide), 0);

   HYPREDRV_t obj = structured_create(YAML_STRUCT("solver: pfmg\n"));
   struct_attach(obj, &sys, 0);
   STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));

   HYPRE_StructVector bad[2] = {other, wide};
   for (int i = 0; i < 2; i++)
   {
      /* Attachment is rank-local and succeeds; the collective check rejects. */
      STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)bad[i]));
      STRUCTURED_FAILS(HYPREDRV_LinearSolverSetup(obj));
      STRUCTURED_FAILS(HYPREDRV_LinearSolverApply(obj));
      STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)sys.x));
      STRUCTURED_FAILS(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)bad[i]));
   }

   /* The same problem on the last rank only: every rank must fail together,
    * before any hypre collective is entered. */
   STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(
      obj, (HYPRE_Vector)(rank == size - 1 ? wide : sys.x)));
   STRUCTURED_FAILS(HYPREDRV_LinearSolverSetup(obj));
   /* A missing right-hand side on one rank only. */
   STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)sys.x));
   HYPRE_Vector saved = obj->vec_b.handle;
   if (rank == size - 1) obj->vec_b.handle = NULL;
   STRUCTURED_FAILS(HYPREDRV_LinearSolverSetup(obj));
   obj->vec_b.handle = saved;

   /* The valid system still works afterwards. */
   structured_solve(obj);
   ASSERT_TRUE(structured_query(obj).converged);
   structured_destroy(&obj);
   HYPRE_StructVectorDestroy(wide);
   HYPRE_StructVectorDestroy(other);
   HYPRE_StructGridDestroy(other_grid);
   test_struct_system_destroy(&sys);
}

/*-----------------------------------------------------------------------------
 * SStruct: standalone SysPFMG, Split and SSAMG
 *-----------------------------------------------------------------------------*/

static void
check_sstruct_standalone(const char *yaml, DirectSStruct method, int coupled_vars, int n,
                         double tol, int max_iter)
{
   TestSStructSystem sys;
   if (coupled_vars) test_sstruct_coupled_create(n, &sys);
   else test_sstruct_two_part_create(n, HYPRE_SSTRUCT, &sys);
   HYPREDRV_t obj = structured_create(yaml);
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method, (int)PRECON_NONE);
   sstruct_attach(obj, &sys, 1);
   structured_solve(obj);
   ASSERT_TRUE(!obj->precon || obj->precon->args->method == PRECON_NONE);
   StructuredResult r = structured_query(obj);
   ASSERT_TRUE(r.converged);
   ASSERT_TRUE(r.iters > 0 && r.iters < max_iter);
   ASSERT_TRUE(r.norm >= 0.0 && r.norm <= tol);
   ASSERT_TRUE(r.setup_time > 0.0 && r.solve_time > 0.0);
   ASSERT_EQ_DOUBLE(r.norm, test_sstruct_relative_residual(&sys, sys.b, sys.x), 1.0e-12);

   HYPRE_SStructVector reference = test_sstruct_vector_create(&sys, 0.0);
   ASSERT_EQ(direct_sstruct(method, &sys, reference, tol, max_iter), r.iters);
   ASSERT_TRUE(test_sstruct_distance(&sys, sys.x, reference) < 1.0e-12);
   HYPRE_SStructVectorDestroy(reference);

   /* Repeated apply, then a repeated setup without create. */
   ASSERT_EQ(HYPRE_SStructVectorSetConstantValues(sys.x, 0.0), 0);
   STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
   ASSERT_EQ(structured_query(obj).iters, r.iters);
   ASSERT_EQ(HYPRE_SStructVectorSetConstantValues(sys.x, 0.0), 0);
   STRUCTURED_OK(HYPREDRV_LinearSolverSetup(obj));
   STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
   ASSERT_EQ(structured_query(obj).iters, r.iters);
   ASSERT_TRUE(structured_query(obj).converged);

   /* Iteration-limit nonconvergence is reported, not inferred from success. */
   if (method != DIRECT_SPLIT)
   {
      STRUCTURED_OK(HYPREDRV_LinearSolverSetRelativeTol(obj, 1.0e-15));
      ASSERT_EQ(HYPRE_SStructVectorSetConstantValues(sys.x, 0.0), 0);
      STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
      StructuredResult limited = structured_query(obj);
      ASSERT_TRUE(limited.iters >= r.iters);
      ASSERT_EQ(limited.converged, limited.norm <= 1.0e-15);
   }
   structured_destroy(&obj);
   ASSERT_TRUE(test_sstruct_relative_residual(&sys, sys.b, sys.x) <= tol);
   test_sstruct_system_destroy(&sys);
}

static void
test_sstruct_syspfmg(void)
{
   check_sstruct_standalone(
      YAML_SSTRUCT("solver:\n  syspfmg:\n    relative_tol: 1.0e-8\n"), DIRECT_SYSPFMG, 1,
      12, 1.0e-8, 100);
}

/* Split is a block-Jacobi splitting over the parts: the problem is small and
 * max_iter generous so the iteration can actually reach the tolerance. */
static void
test_sstruct_split(void)
{
   check_sstruct_standalone(
      YAML_SSTRUCT("solver:\n  split:\n    relative_tol: 1.0e-8\n    max_iter: 500\n"),
      DIRECT_SPLIT, 0, 6, 1.0e-8, 500);
}

/* hypre's Split builds the residual workspace of its stopping test only for a
 * positive tolerance, so raising a zero tolerance takes effect at the next setup. */
static void
test_sstruct_split_zero_tolerance_raised(void)
{
   TestSStructSystem sys;
   test_sstruct_two_part_create(6, HYPRE_SSTRUCT, &sys);
   HYPREDRV_t obj = structured_create(
      YAML_SSTRUCT("solver:\n  split:\n    relative_tol: 0.0\n    max_iter: 150\n"));
   sstruct_attach(obj, &sys, 1);
   structured_solve(obj);
   ASSERT_EQ(structured_query(obj).iters, 150);

   /* A second change before the apply must not reach the live object either. */
   STRUCTURED_OK(HYPREDRV_LinearSolverSetRelativeTol(obj, 1.0e-4));
   STRUCTURED_OK(HYPREDRV_LinearSolverSetRelativeTol(obj, 1.0e-6));
   ASSERT_EQ(HYPRE_SStructVectorSetConstantValues(sys.x, 0.0), 0);
   STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
   StructuredResult kept = structured_query(obj);
   ASSERT_EQ(kept.iters, 150);
   ASSERT_TRUE(kept.converged && kept.norm <= 1.0e-6);

   ASSERT_EQ(HYPRE_SStructVectorSetConstantValues(sys.x, 0.0), 0);
   STRUCTURED_OK(HYPREDRV_LinearSolverSetup(obj));
   STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
   StructuredResult stopped = structured_query(obj);
   ASSERT_TRUE(stopped.iters > 0 && stopped.iters < 150);
   ASSERT_TRUE(stopped.converged && stopped.norm <= 1.0e-6);
   structured_destroy(&obj);
   test_sstruct_system_destroy(&sys);
}

#ifdef HYPRE_USING_GPU
/* A preset is checked like parsed input: an unstructured SSAMG interpolation is
 * rejected on device before the live solver is retired. */
static void
test_sstruct_preset_device_check(void)
{
   ASSERT_EQ(HYPREDRV_SolverPresetRegister("ssamg-unstructured-device",
                                           "ssamg:\n  interp_type: unstructured\n", NULL),
             ERROR_NONE);
   TestSStructSystem sys;
   test_sstruct_two_part_create(8, HYPRE_SSTRUCT, &sys);
   HYPREDRV_t obj = structured_create(YAML_SSTRUCT("solver: ssamg\n"));
   sstruct_attach(obj, &sys, 1);
   STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));
   STRUCTURED_FAILS(HYPREDRV_InputArgsSetSolverPreset(obj, "ssamg-unstructured-device"));
   ASSERT_NOT_NULL(obj->solver); /* untouched by the rejected preset */
   STRUCTURED_OK(HYPREDRV_LinearSolverSetup(obj));
   STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
   ASSERT_TRUE(structured_query(obj).converged);
   structured_destroy(&obj);
   test_sstruct_system_destroy(&sys);
}
#endif

/* Layout checks that look inside the SStruct objects: vectors on the same boxes
 * with different ghost widths, and a matrix coupling only different variables
 * (no diagonal blocks), whose memory location still follows from its blocks. */
static HYPRE_SStructGrid
layout_grid(int ghost_width)
{
   HYPRE_Int lo[2] = {0, 0}, hi[2] = {3, 3};
   HYPRE_Int ghosts[6] = {ghost_width, ghost_width, ghost_width, ghost_width, 0, 0};
   HYPRE_SStructVariable vars[2] = {HYPRE_SSTRUCT_VARIABLE_CELL,
                                    HYPRE_SSTRUCT_VARIABLE_CELL};
   HYPRE_SStructGrid     grid    = NULL;
   ASSERT_EQ(HYPRE_SStructGridCreate(MPI_COMM_WORLD, 2, 1, &grid), 0);
   ASSERT_EQ(HYPRE_SStructGridSetExtents(grid, 0, lo, hi), 0);
   ASSERT_EQ(HYPRE_SStructGridSetVariables(grid, 0, 2, vars), 0);
   ASSERT_EQ(HYPRE_SStructGridSetNumGhost(grid, ghosts), 0);
   ASSERT_EQ(HYPRE_SStructGridAssemble(grid), 0);
   return grid;
}

static HYPRE_SStructVector
layout_vector(HYPRE_SStructGrid grid)
{
   HYPRE_SStructVector vector = NULL;
   ASSERT_EQ(HYPRE_SStructVectorCreate(MPI_COMM_WORLD, grid, &vector), 0);
   ASSERT_EQ(HYPRE_SStructVectorSetObjectType(vector, HYPRE_SSTRUCT), 0);
   ASSERT_EQ(HYPRE_SStructVectorInitialize(vector), 0);
   ASSERT_EQ(HYPRE_SStructVectorSetConstantValues(vector, 1.0), 0);
   ASSERT_EQ(HYPRE_SStructVectorAssemble(vector), 0);
   return vector;
}

static void
test_sstruct_layout_checks(void)
{
   int size = 1;
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   if (size != 1) return; /* one box on one rank keeps the layout explicit */

   HYPRE_SStructGrid   narrow_grid = layout_grid(1), wide_grid = layout_grid(3);
   HYPRE_SStructVector b = layout_vector(narrow_grid), x = layout_vector(narrow_grid);
   HYPRE_SStructVector wide = layout_vector(wide_grid);
   ASSERT_TRUE(hypredrv_AlgebraVectorsMismatch(HYPREDRV_INTERFACE_SSTRUCT,
                                               (HYPRE_Vector)b, (HYPRE_Vector)x) == NULL);
   const char *problem = hypredrv_AlgebraVectorsMismatch(
      HYPREDRV_INTERFACE_SSTRUCT, (HYPRE_Vector)b, (HYPRE_Vector)wide);
   ASSERT_NOT_NULL(problem);
   ASSERT_NOT_NULL(strstr(problem, "ghost"));

   /* Variable i couples to variable 1 - i only. */
   HYPRE_Int            lo[2] = {0, 0}, hi[2] = {3, 3}, offset[2] = {0, 0}, entry = 0;
   HYPRE_Complex        values[16];
   HYPRE_SStructGraph   graph = NULL;
   HYPRE_SStructMatrix  A     = NULL;
   HYPRE_SStructStencil stencil[2];
   for (int i = 0; i < 16; i++) values[i] = 1.0;
   ASSERT_EQ(HYPRE_SStructGraphCreate(MPI_COMM_WORLD, narrow_grid, &graph), 0);
   ASSERT_EQ(HYPRE_SStructGraphSetObjectType(graph, HYPRE_SSTRUCT), 0);
   for (int var = 0; var < 2; var++)
   {
      ASSERT_EQ(HYPRE_SStructStencilCreate(2, 1, &stencil[var]), 0);
      ASSERT_EQ(HYPRE_SStructStencilSetEntry(stencil[var], 0, offset, 1 - var), 0);
      ASSERT_EQ(HYPRE_SStructGraphSetStencil(graph, 0, var, stencil[var]), 0);
   }
   ASSERT_EQ(HYPRE_SStructGraphAssemble(graph), 0);
   ASSERT_EQ(HYPRE_SStructMatrixCreate(MPI_COMM_WORLD, graph, &A), 0);
   ASSERT_EQ(HYPRE_SStructMatrixSetObjectType(A, HYPRE_SSTRUCT), 0);
   ASSERT_EQ(HYPRE_SStructMatrixInitialize(A), 0);
   for (int var = 0; var < 2; var++)
      ASSERT_EQ(HYPRE_SStructMatrixSetBoxValues(A, 0, lo, hi, var, 1, &entry, values), 0);
   ASSERT_EQ(HYPRE_SStructMatrixAssemble(A), 0);
   ASSERT_TRUE(hypredrv_AlgebraMatrixVectorMismatch(
                  HYPREDRV_INTERFACE_SSTRUCT, (HYPRE_Matrix)A, (HYPRE_Vector)b) == NULL);

   HYPRE_SStructMatrixDestroy(A);
   HYPRE_SStructGraphDestroy(graph);
   for (int var = 0; var < 2; var++) HYPRE_SStructStencilDestroy(stencil[var]);
   HYPRE_SStructVectorDestroy(wide);
   HYPRE_SStructVectorDestroy(x);
   HYPRE_SStructVectorDestroy(b);
   HYPRE_SStructGridDestroy(wide_grid);
   HYPRE_SStructGridDestroy(narrow_grid);
}

/* Admission and layout checks on Struct objects: missing handles, and objects that
 * lack a communicator, grid or data. Fields are put back after each check. */
#define PROBLEM_HAS(call, text)                \
   do                                          \
   {                                           \
      const char *problem_ = (call);           \
      ASSERT_NOT_NULL(problem_);               \
      ASSERT_NOT_NULL(strstr(problem_, text)); \
   } while (0)

static void
test_algebra_missing_handles(void)
{
   TestStructSystem    sys;
   HYPRE_SStructVector ss;
   TestSStructSystem   two;
   test_struct_system_create(8, &sys);
   test_sstruct_two_part_create(8, HYPRE_SSTRUCT, &two);
   ss = two.b;
   ASSERT_STREQ(hypredrv_InterfaceName((hypredrv_Interface)99), "ij");
   const struct
   {
      hypredrv_Interface kind;
      HYPRE_Matrix       A;
      HYPRE_Vector       v;
   } objects[] = {{HYPREDRV_INTERFACE_IJ, (HYPRE_Matrix)sys.A, (HYPRE_Vector)sys.b},
                  {HYPREDRV_INTERFACE_STRUCT, (HYPRE_Matrix)sys.A, (HYPRE_Vector)sys.b},
                  {HYPREDRV_INTERFACE_SSTRUCT, (HYPRE_Matrix)two.A, (HYPRE_Vector)ss}};
   for (size_t i = 0; i < sizeof(objects) / sizeof(objects[0]); i++)
   {
      hypredrv_Interface kind = objects[i].kind;
      HYPRE_Matrix       A    = objects[i].A;
      HYPRE_Vector       v    = objects[i].v;
      ASSERT_NULL(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, NULL));
      ASSERT_NULL(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, A));
      ASSERT_NULL(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_NULL, A));
      ASSERT_NULL(hypredrv_AlgebraVectorProblem(kind, MPI_COMM_WORLD, NULL));
      ASSERT_NULL(hypredrv_AlgebraVectorProblem(kind, MPI_COMM_WORLD, v));
      ASSERT_NULL(hypredrv_AlgebraVectorsMismatch(kind, NULL, v));
      ASSERT_NULL(hypredrv_AlgebraVectorsMismatch(kind, v, NULL));
      ASSERT_NULL(hypredrv_AlgebraVectorsMismatch(kind, v, v));
      ASSERT_NULL(hypredrv_AlgebraMatrixVectorMismatch(kind, NULL, v));
      ASSERT_NULL(hypredrv_AlgebraMatrixVectorMismatch(kind, A, NULL));
      ASSERT_NULL(hypredrv_AlgebraMatrixVectorMismatch(kind, A, v));
      ASSERT_NULL(hypredrv_AlgebraMatricesMismatch(kind, NULL, A));
      ASSERT_NULL(hypredrv_AlgebraMatricesMismatch(kind, A, NULL));
      ASSERT_NULL(hypredrv_AlgebraMatricesMismatch(kind, A, A));
      ASSERT_EQ(hypredrv_AlgebraVectorMemoryLocation(kind, NULL), HYPRE_MEMORY_UNDEFINED);
      ASSERT_EQ(hypredrv_AlgebraMatrixMemoryLocation(kind, NULL), HYPRE_MEMORY_UNDEFINED);
      ASSERT_EQ(hypredrv_AlgebraVectorCopy(kind, v, v), 0);
      hypredrv_AlgebraVectorDestroy(kind, NULL);
      hypredrv_AlgebraMatrixDestroy(kind, NULL);
   }

   /* The Struct/SStruct operations refuse IJ handles. */
   HYPRE_Vector created = (HYPRE_Vector)sys.b;
   ASSERT_NE(
      hypredrv_AlgebraVectorCreateLike(HYPREDRV_INTERFACE_IJ, objects[0].v, &created), 0);
   ASSERT_NULL(created);
   ASSERT_NE(hypredrv_AlgebraVectorFill(HYPREDRV_INTERFACE_IJ, objects[0].v, 1.0), 0);
   ASSERT_NE(hypredrv_AlgebraVectorCopy(HYPREDRV_INTERFACE_IJ, objects[0].v,
                                        (HYPRE_Vector)sys.x),
             0);

   double norm = 0.0;
   hypredrv_ErrorStateReset();
   hypredrv_AlgebraVectorNormL2(HYPREDRV_INTERFACE_STRUCT, NULL, &norm);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_HYPRE_INTERNAL);
   ASSERT_EQ_DOUBLE(norm, -1.0, 0.0);
   hypredrv_ErrorStateReset();
   test_sstruct_system_destroy(&two);
   test_struct_system_destroy(&sys);
}

/* Calls that need an IJ system say so on a Struct object. */
static void
test_struct_rejects_ij_calls(void)
{
   HYPREDRV_t     obj  = structured_create(YAML_STRUCT("solver:\n  pfmg:\n"));
   HYPRE_Complex *data = NULL, value = 0.0;
   HYPRE_BigInt   length = 0;
   double         norm   = 0.0;
#define NEEDS_IJ(call)                            \
   do                                             \
   {                                              \
      ASSERT_TRUE((call) & ERROR_UNEXPECTED_VAL); \
      ASSERT_TRUE(hypredrv_ErrorCodeActive());    \
   } while (0)
   NEEDS_IJ(HYPREDRV_StateVectorSet(obj, 0, NULL));
   NEEDS_IJ(HYPREDRV_StateVectorGetValues(obj, 0, &data));
   NEEDS_IJ(HYPREDRV_StateVectorCopy(obj, 0, 0));
   NEEDS_IJ(HYPREDRV_StateVectorUpdateAll(obj));
   NEEDS_IJ(
      HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT, NULL));
   NEEDS_IJ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_CURL, NULL));
   NEEDS_IJ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X, NULL));
   NEEDS_IJ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 1, 1));
   NEEDS_IJ(HYPREDRV_LinearSystemSetInterleavedDofmap(obj, 1, 1));
   NEEDS_IJ(HYPREDRV_LinearSystemReadDofmap(obj));
   NEEDS_IJ(HYPREDRV_LinearSystemPrintDofmap(obj, "unused"));
   NEEDS_IJ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
      obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 1, 1, &value));
   NEEDS_IJ(HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, HYPREDRV_AUX_VEC_NULLSPACE, 1,
                                                       1, &value));
   NEEDS_IJ(HYPREDRV_LinearSystemCopySolutionValues(obj, 1, &value));
   NEEDS_IJ(HYPREDRV_LinearSystemGetSolutionLength(obj, &length));
#undef NEEDS_IJ
   /* No solution is installed yet, and only the L2 norm exists for one. */
   STRUCTURED_FAILS(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L2", &norm));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L1", &norm));
   structured_destroy(&obj);
}

static void
test_struct_object_checks(void)
{
   const hypredrv_Interface kind = HYPREDRV_INTERFACE_STRUCT;
   TestStructSystem         sys, same, other;
   test_struct_system_create(8, &sys);
   test_struct_system_create(8, &same);
   test_struct_system_create(12, &other);
   HYPRE_Matrix        A = (HYPRE_Matrix)sys.A;
   HYPRE_Vector        v = (HYPRE_Vector)sys.b;
   hypre_StructMatrix *M = sys.A;
   hypre_StructVector *b = sys.b;

   /* Equal boxes in separate grid objects match; other extents do not. */
   ASSERT_NULL(hypredrv_AlgebraMatricesMismatch(kind, A, (HYPRE_Matrix)same.A));
   ASSERT_NULL(hypredrv_AlgebraVectorsMismatch(kind, v, (HYPRE_Vector)same.b));
   PROBLEM_HAS(hypredrv_AlgebraMatricesMismatch(kind, A, (HYPRE_Matrix)other.A),
               "different grids");
   PROBLEM_HAS(hypredrv_AlgebraMatrixVectorMismatch(kind, A, (HYPRE_Vector)other.b),
               "different grids");

   hypre_StructGrid *grid           = hypre_StructMatrixGrid(M);
   HYPRE_BigInt      rows           = hypre_StructGridGlobalSize(grid);
   hypre_StructGridGlobalSize(grid) = rows + 1;
   PROBLEM_HAS(hypredrv_AlgebraMatricesMismatch(kind, A, (HYPRE_Matrix)same.A),
               "different grids");
   hypre_StructGridGlobalSize(grid)                = rows;
   hypre_IndexD(hypre_StructGridPeriodic(grid), 0) = 8;
   PROBLEM_HAS(hypredrv_AlgebraMatricesMismatch(kind, A, (HYPRE_Matrix)same.A),
               "different grids");
   hypre_IndexD(hypre_StructGridPeriodic(grid), 0) = 0;

   MPI_Comm comm             = hypre_StructMatrixComm(M);
   hypre_StructMatrixComm(M) = MPI_COMM_NULL;
   PROBLEM_HAS(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, A), "communicator");
   hypre_StructMatrixComm(M) = comm;
   hypre_StructMatrixGrid(M) = NULL;
   PROBLEM_HAS(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, A), "no grid");
   PROBLEM_HAS(hypredrv_AlgebraMatricesMismatch(kind, A, (HYPRE_Matrix)same.A),
               "different grids");
   PROBLEM_HAS(hypredrv_AlgebraMatricesMismatch(kind, (HYPRE_Matrix)same.A, A),
               "different grids");
   hypre_StructMatrixGrid(M) = grid;
   for (int d = 0; d < 2; d++)
   {
      /* A coarse range or domain grid makes the operator rectangular. */
      HYPRE_Int *stride =
         d ? hypre_StructMatrixDomStride(M) : hypre_StructMatrixRanStride(M);
      HYPRE_Int saved = stride[0];
      stride[0]       = 2;
      PROBLEM_HAS(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, A), "square");
      stride[0] = saved;
   }
   ASSERT_NULL(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, A));

   comm                      = hypre_StructVectorComm(b);
   hypre_StructVectorComm(b) = MPI_COMM_NULL;
   PROBLEM_HAS(hypredrv_AlgebraVectorProblem(kind, MPI_COMM_WORLD, v), "communicator");
   hypre_StructVectorComm(b) = comm;
   grid                      = hypre_StructVectorGrid(b);
   hypre_StructVectorGrid(b) = NULL;
   PROBLEM_HAS(hypredrv_AlgebraVectorProblem(kind, MPI_COMM_WORLD, v), "no grid");
   hypre_StructVectorGrid(b) = grid;
   HYPRE_Complex *data       = hypre_StructVectorData(b);
   hypre_StructVectorData(b) = NULL;
   PROBLEM_HAS(hypredrv_AlgebraVectorProblem(kind, MPI_COMM_WORLD, v), "initialized");
   hypre_StructVectorData(b) = data;
   ASSERT_NULL(hypredrv_AlgebraVectorProblem(kind, MPI_COMM_WORLD, v));

   /* Owned Struct matrices are released through the same entry point as IJ ones. */
   hypre_StructMatrix *extra = hypre_StructMatrixRef(M);
   hypredrv_AlgebraMatrixDestroy(kind, (HYPRE_Matrix)extra);
   test_struct_system_destroy(&other);
   test_struct_system_destroy(&same);
   test_struct_system_destroy(&sys);
}

static void
test_sstruct_object_checks(void)
{
   const hypredrv_Interface kind = HYPREDRV_INTERFACE_SSTRUCT;
   TestSStructSystem        two, same, coupled;
   test_sstruct_two_part_create(8, HYPRE_SSTRUCT, &two);
   test_sstruct_two_part_create(8, HYPRE_SSTRUCT, &same);
   test_sstruct_coupled_create(8, &coupled);
   HYPRE_Matrix         A = (HYPRE_Matrix)two.A, C = (HYPRE_Matrix)coupled.A;
   HYPRE_Vector         v = (HYPRE_Vector)two.b, w = (HYPRE_Vector)same.b;
   hypre_SStructMatrix *M = two.A;
   hypre_SStructVector *b = two.b;

   ASSERT_NULL(hypredrv_AlgebraMatricesMismatch(kind, A, (HYPRE_Matrix)same.A));
   ASSERT_NULL(hypredrv_AlgebraVectorsMismatch(kind, v, w));
   PROBLEM_HAS(hypredrv_AlgebraMatricesMismatch(kind, A, C), "different grids");

   /* Grids that differ in one property: size, variable count, variable type. */
   hypre_SStructGrid  *grid  = hypre_SStructGraphGrid(hypre_SStructMatrixGraph(M));
   hypre_SStructPGrid *pgrid = hypre_SStructGridPGrid(grid, 0);
   HYPRE_BigInt        rows  = hypre_SStructGridGlobalSize(grid);
   hypre_SStructGridGlobalSize(grid) = rows + 1;
   PROBLEM_HAS(hypredrv_AlgebraVectorsMismatch(kind, v, w), "different grids");
   hypre_SStructGridGlobalSize(grid) = rows;
   hypre_SStructPGridNVars(pgrid)    = 0;
   PROBLEM_HAS(hypredrv_AlgebraVectorsMismatch(kind, v, w), "different grids");
   hypre_SStructPGridNVars(pgrid)      = 1;
   hypre_SStructPGridVarType(pgrid, 0) = HYPRE_SSTRUCT_VARIABLE_NODE;
   PROBLEM_HAS(hypredrv_AlgebraVectorsMismatch(kind, v, w), "different grids");
   PROBLEM_HAS(hypredrv_AlgebraSSAMGProblem(A), "cell-centered");
   hypre_SStructPGridVarType(pgrid, 0) = HYPRE_SSTRUCT_VARIABLE_CELL;
   ASSERT_NULL(hypredrv_AlgebraVectorsMismatch(kind, v, w));

   /* Method admission. */
   ASSERT_NULL(hypredrv_AlgebraSSAMGProblem(A));
   PROBLEM_HAS(hypredrv_AlgebraSSAMGProblem(C), "one variable");
   PROBLEM_HAS(hypredrv_AlgebraSysPFMGProblem(A), "single part");
   ASSERT_NULL(hypredrv_AlgebraSysPFMGProblem(C));
   pgrid                               = hypre_SStructGridPGrid(coupled.grid, 0);
   hypre_SStructPGridVarType(pgrid, 1) = HYPRE_SSTRUCT_VARIABLE_NODE;
   PROBLEM_HAS(hypredrv_AlgebraSysPFMGProblem(C), "cell-centered");
   hypre_SStructPGridVarType(pgrid, 1) = HYPRE_SSTRUCT_VARIABLE_CELL;

   /* Matrices without a communicator, graph or grid, and rectangular ones. */
   MPI_Comm comm              = hypre_SStructMatrixComm(M);
   hypre_SStructMatrixComm(M) = MPI_COMM_NULL;
   PROBLEM_HAS(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, A), "communicator");
   hypre_SStructMatrixComm(M)  = comm;
   hypre_SStructGraph *graph   = hypre_SStructMatrixGraph(M);
   hypre_SStructMatrixGraph(M) = NULL;
   PROBLEM_HAS(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, A), "no grid");
   PROBLEM_HAS(hypredrv_AlgebraMatrixVectorMismatch(kind, A, v), "different grids");
   PROBLEM_HAS(hypredrv_AlgebraMatricesMismatch(kind, (HYPRE_Matrix)same.A, A),
               "different grids");
   PROBLEM_HAS(hypredrv_AlgebraSSAMGProblem(A), "one variable");
   PROBLEM_HAS(hypredrv_AlgebraSysPFMGProblem(A), "single part");
   hypre_SStructMatrixGraph(M)   = graph;
   hypre_SStructGraphGrid(graph) = NULL;
   PROBLEM_HAS(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, A), "no grid");
   hypre_SStructGraphGrid(graph)    = grid;
   hypre_SStructGrid *domain        = hypre_SStructGraphDomGrid(graph);
   hypre_SStructGraphDomGrid(graph) = coupled.grid;
   PROBLEM_HAS(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, A), "square");
   hypre_SStructGraphDomGrid(graph) = domain;
   ASSERT_NULL(hypredrv_AlgebraMatrixProblem(kind, MPI_COMM_WORLD, A));

   /* Vectors without a communicator or grid, and other storage types. */
   comm                       = hypre_SStructVectorComm(b);
   hypre_SStructVectorComm(b) = MPI_COMM_NULL;
   PROBLEM_HAS(hypredrv_AlgebraVectorProblem(kind, MPI_COMM_WORLD, v), "communicator");
   hypre_SStructVectorComm(b) = comm;
   grid                       = hypre_SStructVectorGrid(b);
   hypre_SStructVectorGrid(b) = NULL;
   PROBLEM_HAS(hypredrv_AlgebraVectorProblem(kind, MPI_COMM_WORLD, v), "no grid");
   hypre_SStructVectorGrid(b)       = grid;
   hypre_SStructVectorObjectType(b) = HYPRE_PARCSR;
   hypre_SStructMatrixObjectType(M) = HYPRE_PARCSR;
   PROBLEM_HAS(hypredrv_AlgebraVectorProblem(kind, MPI_COMM_WORLD, v), "HYPRE_SSTRUCT");
   PROBLEM_HAS(hypredrv_AlgebraVectorsMismatch(kind, v, w), "HYPRE_SSTRUCT");
   PROBLEM_HAS(hypredrv_AlgebraVectorsMismatch(kind, w, v), "HYPRE_SSTRUCT");
   ASSERT_EQ(hypredrv_AlgebraVectorMemoryLocation(kind, v), HYPRE_MEMORY_UNDEFINED);
   ASSERT_EQ(hypredrv_AlgebraMatrixMemoryLocation(kind, A), HYPRE_MEMORY_UNDEFINED);
   PROBLEM_HAS(hypredrv_AlgebraMatrixVectorMismatch(kind, A, w), "memory locations");
   PROBLEM_HAS(hypredrv_AlgebraMatricesMismatch(kind, A, (HYPRE_Matrix)same.A),
               "memory locations");
   hypre_SStructMatrixObjectType(M) = HYPRE_SSTRUCT;
   hypre_SStructVectorObjectType(b) = HYPRE_SSTRUCT;

   /* A part this rank has no data for on either or on one of the vectors. */
   hypre_SStructPVector *mine = hypre_SStructVectorPVector(b, 0);
   hypre_SStructPVector *peer =
      hypre_SStructVectorPVector((hypre_SStructVector *)same.b, 0);
   hypre_SStructVectorPVector(b, 0) = NULL;
   PROBLEM_HAS(hypredrv_AlgebraVectorsMismatch(kind, v, w), "ghost");
   hypre_SStructVectorPVector((hypre_SStructVector *)same.b, 0) = NULL;
   ASSERT_NULL(hypredrv_AlgebraVectorsMismatch(kind, v, w));
   hypre_SStructVectorPVector(b, 0)                             = mine;
   hypre_SStructVectorPVector((hypre_SStructVector *)same.b, 0) = peer;
   HYPRE_Int nvars                 = hypre_SStructPVectorNVars(mine);
   hypre_SStructPVectorNVars(mine) = 0;
   PROBLEM_HAS(hypredrv_AlgebraVectorsMismatch(kind, v, w), "ghost");
   hypre_SStructPVectorNVars(mine) = nvars;
   ASSERT_NULL(hypredrv_AlgebraVectorsMismatch(kind, v, w));

   test_sstruct_system_destroy(&coupled);
   test_sstruct_system_destroy(&same);
   test_sstruct_system_destroy(&two);
}

static void
test_sstruct_ssamg(void)
{
   check_sstruct_standalone(YAML_SSTRUCT("solver:\n  ssamg:\n    relative_tol: 1.0e-8\n"),
                            DIRECT_SSAMG, 0, 12, 1.0e-8, 100);
}

static void
test_sstruct_scalar_and_options(void)
{
   const char *yamls[] = {
      YAML_SSTRUCT("solver: ssamg\n"),
      YAML_SSTRUCT("solver: split\n"),
      YAML_SSTRUCT("solver:\n  split:\n    struct_solver: pfmg\n    max_iter: 500\n"),
      YAML_SSTRUCT("solver:\n  ssamg:\n    relax_type: l1-jacobi\n    num_pre_relax: 2\n"
                   "    skip_relax: off\n" HOST_INTERP),
   };
   for (size_t i = 0; i < sizeof(yamls) / sizeof(yamls[0]); i++)
   {
      TestSStructSystem sys;
      test_sstruct_two_part_create(8, HYPRE_SSTRUCT, &sys);
      HYPREDRV_t obj = structured_create(yamls[i]);
      /* Internally allocated solution. */
      sstruct_attach(obj, &sys, 0);
      structured_solve(obj);
      StructuredResult r = structured_query(obj);
      ASSERT_TRUE(r.converged && r.norm <= 1.0e-6);
      HYPRE_Vector x = NULL;
      STRUCTURED_OK(HYPREDRV_LinearSystemGetSolution(obj, &x));
      ASSERT_TRUE(test_sstruct_relative_residual(&sys, sys.b, (HYPRE_SStructVector)x) <=
                  1.0e-6);
      structured_destroy(&obj);
      test_sstruct_system_destroy(&sys);
   }
}

/* Zero RHS: SSAMG keeps iterating against an absolute residual from a nonzero
 * guess, while Split and SysPFMG return x = 0 at once. Exact start: multigrid
 * runs a cycle; Split tests the true residual first. */
static void
test_sstruct_early_exits(void)
{
   TestSStructSystem sys;
   test_sstruct_two_part_create(8, HYPRE_SSTRUCT, &sys);
   HYPRE_SStructVector zero     = test_sstruct_vector_create(&sys, 0.0);
   const char         *names[2] = {"ssamg", "split"};
   for (int i = 0; i < 2; i++)
   {
      char yaml[256];
      snprintf(yaml, sizeof(yaml), YAML_SSTRUCT("solver: %s\n"), names[i]);
      HYPRE_SStructVector x   = test_sstruct_vector_create(&sys, 3.0);
      HYPREDRV_t          obj = structured_create(yaml);
      STRUCTURED_OK(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)sys.A));
      STRUCTURED_OK(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)zero));
      STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)x));
      structured_solve(obj);
      StructuredResult r = structured_query(obj);
      ASSERT_TRUE(r.converged);
      ASSERT_TRUE(r.norm <= 1.0e-6);
      if (i == 1)
      {
         ASSERT_EQ(r.iters, 0);
         ASSERT_EQ_DOUBLE(test_sstruct_distance(&sys, x, zero), 0.0, 0.0);
      }
      else
      {
         ASSERT_TRUE(r.iters > 0);
      }
      structured_destroy(&obj);

      /* Exact start. */
      obj = structured_create(yaml);
      sstruct_attach(obj, &sys, 0);
      STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)sys.xref));
      structured_solve(obj);
      r = structured_query(obj);
      ASSERT_TRUE(r.converged);
      ASSERT_TRUE(r.norm <= 1.0e-10);
      ASSERT_TRUE(i == 1 ? r.iters == 0 : r.iters >= 1);
      structured_destroy(&obj);
      HYPRE_SStructVectorDestroy(x);
   }
   HYPRE_SStructVectorDestroy(zero);
   test_sstruct_system_destroy(&sys);
}

/* Admission hypre leaves to the caller, and other SStruct storage. */
static void
test_sstruct_admission(void)
{
   TestSStructSystem two_part, coupled, parcsr;
   test_sstruct_two_part_create(8, HYPRE_SSTRUCT, &two_part);
   test_sstruct_coupled_create(8, &coupled);
   test_sstruct_two_part_create(8, HYPRE_PARCSR, &parcsr);

   /* SysPFMG reads part 0 only: a multipart system is rejected. */
   HYPREDRV_t obj = structured_create(YAML_SSTRUCT("solver: syspfmg\n"));
   sstruct_attach(obj, &two_part, 1);
   STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));
   STRUCTURED_FAILS(HYPREDRV_LinearSolverSetup(obj));
   structured_destroy(&obj);

   /* SSAMG is admitted for one variable per part. */
   obj = structured_create(YAML_SSTRUCT("solver: ssamg\n"));
   sstruct_attach(obj, &coupled, 1);
   STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));
   STRUCTURED_FAILS(HYPREDRV_LinearSolverSetup(obj));
   /* The same rule applies to the preconditioner role. */
   STRUCTURED_OK(HYPREDRV_InputArgsSetSolverPreset(obj, "gmres"));
   STRUCTURED_OK(HYPREDRV_InputArgsSetPreconPreset(obj, "structured_ssamg"));
   STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));
   STRUCTURED_FAILS(HYPREDRV_LinearSolverSetup(obj));
   structured_destroy(&obj);

   /* HYPRE_PARCSR storage is rejected at attachment; nothing is installed. */
   obj = structured_create(YAML_SSTRUCT("solver: ssamg\n"));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)parcsr.A));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)parcsr.b));
   STRUCTURED_FAILS(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)parcsr.x));
   ASSERT_NULL(obj->mat_A.handle);
   ASSERT_NULL(obj->vec_b.handle);
   /* A vector from another grid is rejected by the collective check. */
   sstruct_attach(obj, &two_part, 0);
   STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)coupled.x));
   STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));
   STRUCTURED_FAILS(HYPREDRV_LinearSolverSetup(obj));
   STRUCTURED_OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)two_part.x));
   structured_solve(obj);
   ASSERT_TRUE(structured_query(obj).converged);
   structured_destroy(&obj);

   test_sstruct_system_destroy(&parcsr);
   test_sstruct_system_destroy(&coupled);
   test_sstruct_system_destroy(&two_part);
}

/* One part with a node-centered variable, or with a cell-centered pair whose second
 * variable is coupled to the first only (a zero diagonal block). */
static void
sstruct_unsupported_create(int saddle, TestSStructSystem *sys)
{
   HYPRE_Int             center[2] = {0, 0}, entry[1] = {0}, second[1] = {1};
   HYPRE_SStructVariable vartypes[2] = {saddle ? HYPRE_SSTRUCT_VARIABLE_CELL
                                               : HYPRE_SSTRUCT_VARIABLE_NODE,
                                        HYPRE_SSTRUCT_VARIABLE_CELL};
   int lo, hi;
   *sys             = (TestSStructSystem){0};
   sys->n           = 8;
   sys->nparts      = 1;
   sys->nvars       = saddle ? 2 : 1;
   sys->object_type = HYPRE_SSTRUCT;
   test_structured_strip(sys->n, &lo, &hi);
   HYPRE_Int ilo[2] = {1, lo}, ihi[2] = {sys->n, hi};
   ASSERT_EQ(HYPRE_SStructGridCreate(MPI_COMM_WORLD, 2, 1, &sys->grid), 0);
   if (lo <= hi) ASSERT_EQ(HYPRE_SStructGridSetExtents(sys->grid, 0, ilo, ihi), 0);
   ASSERT_EQ(HYPRE_SStructGridSetVariables(sys->grid, 0, sys->nvars, vartypes), 0);
   ASSERT_EQ(HYPRE_SStructGridAssemble(sys->grid), 0);
   ASSERT_EQ(HYPRE_SStructGraphCreate(MPI_COMM_WORLD, sys->grid, &sys->graph), 0);
   ASSERT_EQ(HYPRE_SStructGraphSetObjectType(sys->graph, HYPRE_SSTRUCT), 0);
   for (int var = 0; var < sys->nvars; var++)
   {
      int size = saddle && var == 0 ? 2 : 1;
      ASSERT_EQ(HYPRE_SStructStencilCreate(2, size, &sys->stencils[var]), 0);
      ASSERT_EQ(HYPRE_SStructStencilSetEntry(sys->stencils[var], 0, center, 0), 0);
      if (size == 2)
         ASSERT_EQ(HYPRE_SStructStencilSetEntry(sys->stencils[var], 1, center, 1), 0);
      ASSERT_EQ(HYPRE_SStructGraphSetStencil(sys->graph, 0, var, sys->stencils[var]), 0);
   }
   ASSERT_EQ(HYPRE_SStructGraphAssemble(sys->graph), 0);
   ASSERT_EQ(HYPRE_SStructMatrixCreate(MPI_COMM_WORLD, sys->graph, &sys->A), 0);
   ASSERT_EQ(HYPRE_SStructMatrixSetObjectType(sys->A, HYPRE_SSTRUCT), 0);
   ASSERT_EQ(HYPRE_SStructMatrixInitialize(sys->A), 0);
   if (lo <= hi)
   {
      size_t         count  = (size_t)sys->n * (size_t)(hi - lo + 1);
      HYPRE_Complex *values = (HYPRE_Complex *)malloc(count * sizeof(HYPRE_Complex));
      ASSERT_NOT_NULL(values);
      for (size_t k = 0; k < count; k++) values[k] = 2.0;
      values = test_structured_values_stage(values, count);
      for (int var = 0; var < sys->nvars; var++)
         ASSERT_EQ(
            HYPRE_SStructMatrixSetBoxValues(sys->A, 0, ilo, ihi, var, 1, entry, values),
            0);
      if (saddle)
         ASSERT_EQ(
            HYPRE_SStructMatrixSetBoxValues(sys->A, 0, ilo, ihi, 0, 1, second, values),
            0);
      test_structured_values_free(values);
   }
   test_sstruct_finish(sys);
}

/* Operators that hypre's setups would crash on are rejected in both roles. */
static void
test_sstruct_unsupported_operators(void)
{
   const struct
   {
      int         saddle;
      const char *yaml;
   } cases[] = {
      {0, YAML_SSTRUCT("solver: ssamg\n")},
      {0, YAML_SSTRUCT("solver: gmres\npreconditioner: ssamg\n")},
      {1, YAML_SSTRUCT("solver: split\n")},
      {1, YAML_SSTRUCT("solver: gmres\npreconditioner: split\n")},
      {1, YAML_SSTRUCT("solver: syspfmg\n")},
      {1, YAML_SSTRUCT("solver: gmres\npreconditioner: syspfmg\n")},
   };
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      TestSStructSystem sys;
      sstruct_unsupported_create(cases[i].saddle, &sys);
      HYPREDRV_t obj = structured_create(cases[i].yaml);
      sstruct_attach(obj, &sys, 1);
      STRUCTURED_OK(HYPREDRV_LinearSolverCreate(obj));
      STRUCTURED_FAILS(HYPREDRV_LinearSolverSetup(obj));
      structured_destroy(&obj);
      test_sstruct_system_destroy(&sys);
   }
}

/* A small diagonal IJ matrix and right-hand side on the current memory location. */
static void
ij_system_create(HYPRE_IJMatrix *A, HYPRE_IJVector *b)
{
   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   HYPRE_BigInt lo = 4 * (HYPRE_BigInt)rank, hi = lo + 3;
   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_WORLD, lo, hi, lo, hi, A), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(*A, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_WORLD, lo, hi, b), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(*b, HYPRE_PARCSR), 0);
#if defined(HYPRE_USING_GPU)
   ASSERT_EQ(HYPRE_IJMatrixInitialize_v2(*A, HYPRE_MEMORY_HOST), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize_v2(*b, HYPRE_MEMORY_HOST), 0);
#else
   ASSERT_EQ(HYPRE_IJMatrixInitialize(*A), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize(*b), 0);
#endif
   for (HYPRE_BigInt i = lo; i <= hi; i++)
   {
      HYPRE_Int     one   = 1;
      HYPRE_Complex value = 2.0;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(*A, 1, &one, &i, &i, &value), 0);
      ASSERT_EQ(HYPRE_IJVectorSetValues(*b, 1, &i, &value), 0);
   }
   ASSERT_EQ(HYPRE_IJMatrixAssemble(*A), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(*b), 0);
}

/* An ij object that runs on the host moves hypre's global memory location, in between
 * the calls on a Struct object that lives elsewhere on GPU builds. */
static void
test_struct_after_ij_host(void)
{
   HYPRE_MemoryLocation  location = HYPRE_MEMORY_HOST;
   HYPRE_ExecutionPolicy policy   = HYPRE_EXEC_HOST;
   HYPRE_GetMemoryLocation(&location);
   HYPRE_GetExecutionPolicy(&policy);
   const char *yamls[] = {
      YAML_STRUCT("solver: pfmg\n"),
      YAML_STRUCT("solver:\n  pcg:\n    print_level: 0\n"),
      YAML_STRUCT("solver:\n  gmres:\n    print_level: 0\npreconditioner: smg\n"),
   };
   for (size_t i = 0; i < sizeof(yamls) / sizeof(yamls[0]); i++)
   {
      TestStructSystem sys;
      test_struct_system_create(16, &sys);
      HYPREDRV_t obj = structured_create(yamls[i]);
      HYPREDRV_t ij =
         structured_create("general:\n  statistics: off\n  exec_policy: host\n"
                           "solver:\n  pcg:\n    print_level: 0\npreconditioner: none\n");
      HYPRE_IJMatrix ij_A = NULL;
      HYPRE_IJVector ij_b = NULL;
      ij_system_create(&ij_A, &ij_b);
      STRUCTURED_OK(HYPREDRV_LinearSystemSetMatrix(ij, (HYPRE_Matrix)ij_A));
      STRUCTURED_OK(HYPREDRV_LinearSystemSetRHS(ij, (HYPRE_Vector)ij_b));
      struct_attach(obj, &sys, 0);

      structured_solve(ij);
      structured_solve(obj);
      ASSERT_TRUE(structured_query(obj).converged);
      int iters = structured_query(obj).iters;
      structured_solve(ij);
      STRUCTURED_OK(HYPREDRV_LinearSystemResetInitialGuess(obj));
      structured_solve(ij);
      STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
      ASSERT_EQ(structured_query(obj).iters, iters);
      structured_solve(ij);
      double norm = 0.0;
      STRUCTURED_OK(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L2", &norm));
      ASSERT_TRUE(fabs(norm - 16.0) < 1.0e-3); /* the solution is one everywhere */

      structured_destroy(&obj);
      structured_destroy(&ij);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
      HYPRE_SetMemoryLocation(location);
      HYPRE_SetExecutionPolicy(policy);
      test_struct_system_destroy(&sys);
   }
}

/* IJ null-space modes do not outlive a change to a Struct interface. */
static void
test_struct_drops_null_space(void)
{
   HYPRE_IJMatrix ij_A = NULL;
   HYPRE_IJVector ij_b = NULL;
   ij_system_create(&ij_A, &ij_b);
   HYPREDRV_t    obj     = structured_create("general:\n  statistics: off\n"
                                                    "solver: pcg\npreconditioner: amg\n");
   HYPRE_Complex mode[4] = {1.0, 1.0, 1.0, 1.0};
   STRUCTURED_OK(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)ij_A));
   STRUCTURED_OK(HYPREDRV_LinearSystemSetAuxVectorFromArray(
      obj, HYPREDRV_AUX_VEC_NULLSPACE, 4, 1, mode));
   STRUCTURED_OK(HYPREDRV_LinearSystemSetAuxVectorFromArray(
      obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 4, 1, mode));
   STRUCTURED_OK(HYPREDRV_LinearSystemSetMatrix(obj, NULL));
   ASSERT_NOT_NULL(obj->vec_ns);
   char *argv[1] = {YAML_STRUCT("solver: pcg\npreconditioner: pfmg\n")};
   STRUCTURED_OK(HYPREDRV_InputArgsParse(1, argv, obj));
   ASSERT_NULL(obj->vec_ns);
   ASSERT_NULL(obj->vec_nn.handle);
   ASSERT_EQ(obj->num_ns, 0);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(ij_A), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(ij_b), 0);
}

/* Standalone SStruct PreconCreate/Setup/Apply equals one zero-guess cycle. */
static void
test_sstruct_precon_standalone(void)
{
   TestSStructSystem sys;
   test_sstruct_two_part_create(16, HYPRE_SSTRUCT, &sys);
   HYPRE_SStructVector out = test_sstruct_vector_create(&sys, 5.0);
   HYPREDRV_t          obj =
      structured_create(YAML_SSTRUCT("solver: gmres\npreconditioner: ssamg\n"));
   sstruct_attach(obj, &sys, 0);
   STRUCTURED_OK(HYPREDRV_PreconCreate(obj));
   STRUCTURED_OK(HYPREDRV_PreconSetup(obj));
   STRUCTURED_OK(HYPREDRV_PreconApply(obj, (HYPRE_Vector)sys.b, (HYPRE_Vector)out));

   HYPRE_SStructVector reference = test_sstruct_vector_create(&sys, 0.0);
   HYPRE_SStructSolver ssamg     = NULL;
   HYPRE_SStructSSAMGCreate(MPI_COMM_WORLD, &ssamg);
   HYPRE_SStructSSAMGSetTol(ssamg, 0.0);
   HYPRE_SStructSSAMGSetMaxIter(ssamg, 1);
   HYPRE_SStructSSAMGSetInterpType(ssamg, -1);
   HYPRE_SStructSSAMGSetZeroGuess(ssamg);
   HYPRE_SStructSSAMGSetup(ssamg, sys.A, sys.b, reference);
   HYPRE_SStructSSAMGSolve(ssamg, sys.A, sys.b, reference);
   HYPRE_SStructSSAMGDestroy(ssamg);
   ASSERT_EQ(HYPRE_GetError(), 0);
   ASSERT_TRUE(test_sstruct_distance(&sys, out, reference) < 1.0e-12);
   HYPRE_SStructVectorDestroy(reference);

   STRUCTURED_OK(HYPREDRV_PreconDestroy(obj));
   STRUCTURED_OK(HYPREDRV_Destroy(&obj));
   HYPRE_SStructVectorDestroy(out);
   test_sstruct_system_destroy(&sys);
}

/* The matrix of a preconditioner setup may be destroyed once it is replaced: applies
 * fail until the next setup, which binds the new matrix even when it is reused. */
static void
test_sstruct_replaced_matrix(void)
{
   const char *yamls[] = {
      YAML_SSTRUCT("solver:\n  gmres:\n    print_level: 0\npreconditioner: split\n"),
      YAML_SSTRUCT("solver:\n  gmres:\n    print_level: 0\npreconditioner: syspfmg\n"),
      YAML_SSTRUCT("solver:\n  gmres:\n    print_level: 0\n"
                   "preconditioner:\n  syspfmg:\n    num_pre_relax: 1\n"
                   "  reuse: always\n"),
   };
   for (size_t i = 0; i < sizeof(yamls) / sizeof(yamls[0]); i++)
   {
      TestSStructSystem first, second;
      test_sstruct_coupled_create(12, &first);
      test_sstruct_coupled_create(12, &second);
      HYPREDRV_t obj = structured_create(yamls[i]);
      sstruct_attach(obj, &first, 1);
      structured_solve(obj);

      sstruct_attach(obj, &second, 1);
      test_sstruct_system_destroy(&first);
      STRUCTURED_FAILS(HYPREDRV_LinearSolverApply(obj));
      STRUCTURED_FAILS(
         HYPREDRV_PreconApply(obj, (HYPRE_Vector)second.b, (HYPRE_Vector)second.x));

      STRUCTURED_OK(HYPREDRV_LinearSolverSetup(obj));
      STRUCTURED_OK(HYPREDRV_LinearSolverApply(obj));
      ASSERT_TRUE(structured_query(obj).converged);
      ASSERT_TRUE(test_sstruct_relative_residual(&second, second.b, second.x) <= 1.0e-5);
      STRUCTURED_OK(
         HYPREDRV_PreconApply(obj, (HYPRE_Vector)second.b, (HYPRE_Vector)second.x));
      structured_destroy(&obj);
      test_sstruct_system_destroy(&second);
   }
}

static void
test_sstruct_krylov(void)
{
   const char *two_part[] = {
      YAML_SSTRUCT("solver:\n  pcg:\n    relative_tol: 1.0e-8\n    print_level: 0\n"
                   "preconditioner: ssamg\n"),
      YAML_SSTRUCT("solver:\n  gmres:\n    relative_tol: 1.0e-8\n    print_level: 0\n"
                   "preconditioner:\n  split:\n    struct_solver: pfmg\n"),
      YAML_SSTRUCT("solver:\n  bicgstab:\n    relative_tol: 1.0e-8\n    print_level: 0\n"
                   "preconditioner: ssamg\n"),
      YAML_SSTRUCT("solver:\n  fgmres:\n    relative_tol: 1.0e-8\n    max_iter: 500\n"
                   "    krylov_dim: 100\n    print_level: 0\n"),
   };
   for (size_t i = 0; i < sizeof(two_part) / sizeof(two_part[0]); i++)
   {
      TestSStructSystem sys;
      test_sstruct_two_part_create(8, HYPRE_SSTRUCT, &sys);
      HYPREDRV_t obj = structured_create(two_part[i]);
      sstruct_attach(obj, &sys, 1);
      STRUCTURED_OK(
         HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)sys.xref));
      structured_solve(obj);
      ASSERT_TRUE(structured_query(obj).converged);
      ASSERT_TRUE(test_sstruct_relative_residual(&sys, sys.b, sys.x) <= 1.0e-7);
      structured_destroy(&obj);
      test_sstruct_system_destroy(&sys);
   }
   TestSStructSystem sys;
   test_sstruct_coupled_create(12, &sys);
   HYPREDRV_t obj = structured_create(
      YAML_SSTRUCT("solver:\n  gmres:\n    relative_tol: 1.0e-8\n    print_level: 0\n"
                   "preconditioner: syspfmg\n"));
   sstruct_attach(obj, &sys, 1);
   structured_solve(obj);
   ASSERT_TRUE(structured_query(obj).converged);
   ASSERT_TRUE(structured_query(obj).iters < 20);
   structured_destroy(&obj);
   test_sstruct_system_destroy(&sys);
}
#endif /* HYPREDRV_HAVE_STRUCTURED */

/* The IJ interface is unaffected, and builds without Struct/SStruct support reject a
 * Struct/SStruct interface at parse time with an actionable message. */
static void
test_ij_default_and_old_hypre(void)
{
   HYPREDRV_t obj   = NULL;
   char      *ij[1] = {"general:\n  statistics: off\nsolver: pcg\npreconditioner: amg\n"};
   char      *none[1] = {"general:\n  statistics: off\nsolver: gmres\n"
                              "preconditioner: none\n"};
   char      *omit[1] = {"general:\n  statistics: off\nsolver: pcg\n"};
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, ij, obj), ERROR_NONE);
   ASSERT_EQ((int)obj->iface, (int)HYPREDRV_INTERFACE_IJ);
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method,
             (int)PRECON_BOOMERAMG);
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, none, obj), ERROR_NONE);
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method, (int)PRECON_NONE);
   /* Under ij the bridge check passes, even when its probe fails for an
    * unrelated reason (no solution is attached here). */
   uint32_t probe = HYPREDRV_LinearSystemCopySolutionValues(obj, 0, NULL);
   ASSERT_TRUE(probe != ERROR_NONE);
   ASSERT_TRUE((probe & HYPREDRV_BRIDGE_STRUCTURED_INTERFACE_BIT) == 0u);
   ASSERT_EQ_U32(hypredrv_BridgeRequireIJ(probe, HYPREDRV_ErrorCodeClear), 0u);
   /* The IJ preconditioner section stays required. */
   ASSERT_TRUE(HYPREDRV_InputArgsParse(1, omit, obj) != ERROR_NONE);
#if !HYPREDRV_HAVE_STRUCTURED
   char *structured[2] = {"linear_system:\n  interface: struct\nsolver: pfmg\n",
                          "linear_system:\n  interface: sstruct\nsolver: gmres\n"};
   for (int i = 0; i < 2; i++)
   {
      ASSERT_TRUE(HYPREDRV_InputArgsParse(1, &structured[i], obj) != ERROR_NONE);
      ASSERT_EQ((int)obj->iface, (int)HYPREDRV_INTERFACE_IJ);
      ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method,
                (int)PRECON_NONE);
   }
#endif
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
   RUN_TEST(test_ij_default_and_old_hypre);
#if HYPREDRV_HAVE_STRUCTURED
   ASSERT_EQ(HYPREDRV_PreconPresetRegister("structured_pfmg", "pfmg", "Struct PFMG"),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_PreconPresetRegister("structured_ssamg", "ssamg", "SStruct SSAMG"),
             ERROR_NONE);
   /* Configuration, admission and rejection checks hold in every precision. */
   RUN_TEST(test_config_rejections);
   RUN_TEST(test_config_interface_binding);
   RUN_TEST(test_config_variants);
   RUN_TEST(test_unsupported_entry_points);
   RUN_TEST(test_struct_incompatible_layouts);
   RUN_TEST(test_sstruct_layout_checks);
   RUN_TEST(test_algebra_missing_handles);
   RUN_TEST(test_struct_rejects_ij_calls);
   RUN_TEST(test_struct_object_checks);
   RUN_TEST(test_sstruct_object_checks);
   RUN_TEST(test_sstruct_admission);
   RUN_TEST(test_sstruct_unsupported_operators);
   RUN_TEST(test_struct_drops_null_space);
#ifdef HYPRE_USING_GPU
   RUN_TEST(test_struct_residency);
   RUN_TEST(test_sstruct_preset_device_check);
#endif
#ifndef HYPRE_SINGLE /* the solves check tolerances down to 1e-10 */
   RUN_TEST(test_struct_pfmg_mapped);
   RUN_TEST(test_struct_smg_mapped);
   RUN_TEST(test_struct_scalar_yaml);
   RUN_TEST(test_struct_nonconvergence);
   RUN_TEST(test_struct_tolerance_and_resetup);
   RUN_TEST(test_struct_exact_start_and_zero_rhs);
   RUN_TEST(test_struct_guess_reset_reference);
   RUN_TEST(test_struct_generated_guesses_and_rel_change);
   RUN_TEST(test_struct_matrices);
   RUN_TEST(test_struct_krylov);
   RUN_TEST(test_struct_krylov_new_stencil);
   RUN_TEST(test_struct_apply_needs_setup);
   RUN_TEST(test_struct_new_grid);
   RUN_TEST(test_struct_after_ij_host);
   RUN_TEST(test_struct_distinct_precmat);
   RUN_TEST(test_struct_precon_standalone);
   RUN_TEST(test_struct_precon_reuse);
   RUN_TEST(test_sstruct_syspfmg);
   RUN_TEST(test_sstruct_split);
   RUN_TEST(test_sstruct_split_zero_tolerance_raised);
   RUN_TEST(test_sstruct_ssamg);
   RUN_TEST(test_sstruct_scalar_and_options);
   RUN_TEST(test_sstruct_early_exits);
   RUN_TEST(test_sstruct_precon_standalone);
   RUN_TEST(test_sstruct_replaced_matrix);
   RUN_TEST(test_sstruct_krylov);
#endif
#endif
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
   MPI_Finalize();
   return 0;
}
