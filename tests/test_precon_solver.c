/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

/*-----------------------------------------------------------------------------
 * ParCSR preconditioner methods used as standalone solvers (`solver: amg`,
 * `solver: ilu`, ...). Runs on any number of MPI ranks (registered for one and
 * two).
 *-----------------------------------------------------------------------------*/

#include <math.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HYPRE.h"
#include "HYPREDRV.h"
#include "HYPRE_IJ_mv.h"
#include "HYPRE_parcsr_mv.h"
#include "_hypre_parcsr_mv.h"
#include "internal/args.h"
#include "internal/compatibility.h"
#include "internal/error.h"
#include "internal/linsys.h"
#include "logging.h"
#include "object.h"
#include "test_helpers.h"

/* Single precision runs only the checks that need no solve: the solve tests stay
 * compiled but unused there. */
#if defined(HYPRE_SINGLE) && defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

/* 5-point Laplacian on an n x n grid, rows split evenly across the ranks. The
 * right-hand side is A * ones, so the solution is the vector of ones. */
typedef struct
{
   HYPRE_IJMatrix A;
   HYPRE_IJVector b, x;
   HYPRE_BigInt   first, last;
   int            n;
} System;

static HYPRE_IJVector
vector_create(HYPRE_BigInt first, HYPRE_BigInt last, const HYPRE_Complex *values)
{
   HYPRE_IJVector vector = NULL;
   ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_WORLD, first, last, &vector), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(vector, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize_v2(vector, HYPRE_MEMORY_HOST), 0);
   for (HYPRE_BigInt row = first; row <= last; row++)
   {
      ASSERT_EQ(HYPRE_IJVectorSetValues(vector, 1, &row, &values[row - first]), 0);
   }
   ASSERT_EQ(HYPRE_IJVectorAssemble(vector), 0);
   return vector;
}

static void
system_create(int n, System *sys)
{
   int rank = 0, size = 1;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   HYPRE_BigInt total = (HYPRE_BigInt)n * n;
   sys->n             = n;
   sys->first         = total * rank / size;
   sys->last          = total * (rank + 1) / size - 1;

   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_WORLD, sys->first, sys->last, sys->first,
                                  sys->last, &sys->A),
             0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(sys->A, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize_v2(sys->A, HYPRE_MEMORY_HOST), 0);
   HYPRE_BigInt   count = sys->last - sys->first + 1;
   HYPRE_Complex *rhs   = (HYPRE_Complex *)malloc(sizeof(HYPRE_Complex) * (size_t)count);
   HYPRE_Complex *zeros = (HYPRE_Complex *)calloc((size_t)count, sizeof(HYPRE_Complex));
   ASSERT_TRUE(rhs && zeros);
   for (HYPRE_BigInt row = sys->first; row <= sys->last; row++)
   {
      int           i = (int)(row % n), j = (int)(row / n);
      HYPRE_BigInt  cols[5];
      HYPRE_Complex values[5];
      HYPRE_Int     nnz = 0;
      HYPRE_Complex sum = 0.0;
      cols[nnz]         = row;
      values[nnz++]     = 4.0;
      sum += 4.0;
      if (i > 0) cols[nnz] = row - 1, values[nnz++] = -1.0, sum -= 1.0;
      if (i < n - 1) cols[nnz] = row + 1, values[nnz++] = -1.0, sum -= 1.0;
      if (j > 0) cols[nnz] = row - n, values[nnz++] = -1.0, sum -= 1.0;
      if (j < n - 1) cols[nnz] = row + n, values[nnz++] = -1.0, sum -= 1.0;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(sys->A, 1, &nnz, &row, cols, values), 0);
      rhs[row - sys->first] = sum;
   }
   ASSERT_EQ(HYPRE_IJMatrixAssemble(sys->A), 0);
   sys->b = vector_create(sys->first, sys->last, rhs);
   sys->x = vector_create(sys->first, sys->last, zeros);
   free(rhs);
   free(zeros);
}

static void
system_destroy(System *sys)
{
   HYPRE_IJMatrixDestroy(sys->A);
   HYPRE_IJVectorDestroy(sys->b);
   HYPRE_IJVectorDestroy(sys->x);
}

/* A zero IJ vector with the row range of the system, in the memory of `like`
 * (hypredrive moves the attached objects to where the solve runs). */
static HYPRE_IJVector
work_vector(const System *sys, HYPRE_IJVector like)
{
   HYPRE_BigInt   count = sys->last - sys->first + 1;
   HYPRE_Complex *zeros = (HYPRE_Complex *)calloc((size_t)count, sizeof(HYPRE_Complex));
   ASSERT_NOT_NULL(zeros);
   HYPRE_IJVector vector = vector_create(sys->first, sys->last, zeros);
   free(zeros);
   void *object = NULL;
   ASSERT_EQ(HYPRE_IJVectorGetObject(like, &object), 0);
   ASSERT_EQ(hypredrv_IJVectorMigrate(
                vector, hypre_ParVectorMemoryLocation((hypre_ParVector *)object)),
             0);
   return vector;
}

/* ||b - A x|| / ||b|| computed with hypre directly on the attached objects. */
static double
system_residual(System *sys, HYPRE_IJVector x)
{
   void          *object_A = NULL, *object_b = NULL, *object_x = NULL, *object_r = NULL;
   HYPRE_IJVector r = work_vector(sys, x);
   ASSERT_EQ(HYPRE_IJMatrixGetObject(sys->A, &object_A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(sys->b, &object_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(x, &object_x), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(r, &object_r), 0);
   ASSERT_EQ(HYPRE_ParVectorCopy((HYPRE_ParVector)object_b, (HYPRE_ParVector)object_r),
             0);
   ASSERT_EQ(HYPRE_ParCSRMatrixMatvec(-1.0, (HYPRE_ParCSRMatrix)object_A,
                                      (HYPRE_ParVector)object_x, 1.0,
                                      (HYPRE_ParVector)object_r),
             0);
   HYPRE_Real rr = 0.0, bb = 0.0;
   ASSERT_EQ(
      HYPRE_ParVectorInnerProd((HYPRE_ParVector)object_r, (HYPRE_ParVector)object_r, &rr),
      0);
   ASSERT_EQ(
      HYPRE_ParVectorInnerProd((HYPRE_ParVector)object_b, (HYPRE_ParVector)object_b, &bb),
      0);
   HYPRE_IJVectorDestroy(r);
   return sqrt((double)(rr / bb));
}

/* ||x - y|| computed with hypre directly. */
static double
vector_distance(const System *sys, HYPRE_IJVector x, HYPRE_IJVector y)
{
   void          *object_x = NULL, *object_y = NULL, *object_d = NULL;
   HYPRE_IJVector d = work_vector(sys, x);
   ASSERT_EQ(HYPRE_IJVectorGetObject(x, &object_x), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(y, &object_y), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(d, &object_d), 0);
   ASSERT_EQ(HYPRE_ParVectorCopy((HYPRE_ParVector)object_x, (HYPRE_ParVector)object_d),
             0);
   ASSERT_EQ(
      HYPRE_ParVectorAxpy(-1.0, (HYPRE_ParVector)object_y, (HYPRE_ParVector)object_d), 0);
   HYPRE_Real dot = 0.0;
   ASSERT_EQ(HYPRE_ParVectorInnerProd((HYPRE_ParVector)object_d,
                                      (HYPRE_ParVector)object_d, &dot),
             0);
   HYPRE_IJVectorDestroy(d);
   return sqrt((double)dot);
}

static HYPREDRV_t
object_create(const char *yaml)
{
   HYPREDRV_t obj     = NULL;
   char      *argv[1] = {(char *)yaml};
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   uint32_t code = HYPREDRV_InputArgsParse(1, argv, obj);
   if (code != ERROR_NONE) HYPREDRV_ErrorCodeDescribe(code);
   ASSERT_EQ(code, ERROR_NONE);
   return obj;
}

/* Print the queued diagnostics of an unexpected failure before asserting. */
#define OK(call)                                                      \
   do                                                                 \
   {                                                                  \
      uint32_t ok_code = (call);                                      \
      if (ok_code != ERROR_NONE) HYPREDRV_ErrorCodeDescribe(ok_code); \
      ASSERT_EQ(ok_code, ERROR_NONE);                                 \
   } while (0)

/* A call that must fail on every rank; the next API call resets diagnostics. */
#define FAILS(call) ASSERT_TRUE((call) != ERROR_NONE)

#define YAML_HEAD "general:\n  statistics: off\n"

static void
attach(HYPREDRV_t obj, System *sys)
{
   OK(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)sys->A));
   OK(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)sys->b));
   OK(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)sys->x));
}

/* The solution vector the caller attached is the guess the solve starts from. */
static void
set_guess(System *sys, double value)
{
   void *object = NULL;
   ASSERT_EQ(HYPRE_IJVectorGetObject(sys->x, &object), 0);
   ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)object, value), 0);
}

static void
solve(HYPREDRV_t obj)
{
   OK(HYPREDRV_LinearSolverCreate(obj));
   OK(HYPREDRV_LinearSolverSetup(obj));
   OK(HYPREDRV_LinearSolverApply(obj));
}

typedef struct
{
   int    iters;
   int    converged;
   double norm;
} Result;

static Result
query(HYPREDRV_t obj)
{
   Result r = {0, 0, -1.0};
   OK(HYPREDRV_LinearSolverGetNumIter(obj, &r.iters));
   OK(HYPREDRV_LinearSolverGetConverged(obj, &r.converged));
   OK(HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, &r.norm));
   return r;
}

static void
finish(HYPREDRV_t *obj)
{
   OK(HYPREDRV_LinearSolverDestroy(*obj));
   OK(HYPREDRV_Destroy(obj));
}

/*-----------------------------------------------------------------------------
 * Parsing: forms, defaults and rejections
 *-----------------------------------------------------------------------------*/

static void
test_parse_forms(void)
{
   /* Scalar and typed forms select the method and use solver stopping defaults. */
   struct
   {
      const char *yaml;
      precon_t    method;
   } cases[] = {
      {YAML_HEAD "solver: amg\n", PRECON_BOOMERAMG},
      {YAML_HEAD "solver:\n  amg:\n    print_level: 0\n", PRECON_BOOMERAMG},
      {YAML_HEAD "solver: ilu\n", PRECON_ILU},
      {YAML_HEAD "solver:\n  mgr:\n    print_level: 0\n", PRECON_MGR},
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      {YAML_HEAD "solver: fsai\n", PRECON_FSAI},
#endif
      {YAML_HEAD "solver: ams\n", PRECON_AMS},
      {YAML_HEAD "solver: ads\n", PRECON_ADS},
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      {YAML_HEAD "solver: schwarz\n", PRECON_SCHWARZ},
#endif
   };
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      HYPREDRV_t obj = object_create(cases[i].yaml);
      ASSERT_EQ((int)obj->iargs->solver.method, (int)SOLVER_PRECON);
      ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method,
                (int)cases[i].method);
      ASSERT_EQ(obj->iargs->num_precon_variants, 1);
      HYPRE_Int  max_iter  = 0;
      HYPRE_Real tolerance = 0.0;
      switch (cases[i].method)
      {
         case PRECON_BOOMERAMG:
            max_iter  = hypredrv_InputArgsActivePrecon(obj->iargs)->amg.max_iter;
            tolerance = hypredrv_InputArgsActivePrecon(obj->iargs)->amg.tolerance;
            break;
         case PRECON_ILU:
            max_iter  = hypredrv_InputArgsActivePrecon(obj->iargs)->ilu.max_iter;
            tolerance = hypredrv_InputArgsActivePrecon(obj->iargs)->ilu.tolerance;
            break;
         case PRECON_MGR:
            max_iter  = hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.max_iter;
            tolerance = hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.tolerance;
            break;
         case PRECON_AMS:
            max_iter  = hypredrv_InputArgsActivePrecon(obj->iargs)->ams.max_iter;
            tolerance = hypredrv_InputArgsActivePrecon(obj->iargs)->ams.tolerance;
            break;
         case PRECON_ADS:
            max_iter  = hypredrv_InputArgsActivePrecon(obj->iargs)->ads.max_iter;
            tolerance = hypredrv_InputArgsActivePrecon(obj->iargs)->ads.tolerance;
            break;
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
         case PRECON_FSAI:
            max_iter  = hypredrv_InputArgsActivePrecon(obj->iargs)->fsai.max_iter;
            tolerance = hypredrv_InputArgsActivePrecon(obj->iargs)->fsai.tolerance;
            break;
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
         case PRECON_SCHWARZ:
            max_iter  = hypredrv_InputArgsActivePrecon(obj->iargs)->schwarz.max_iter;
            tolerance = hypredrv_InputArgsActivePrecon(obj->iargs)->schwarz.tolerance;
            break;
#endif
         default:
            ASSERT_TRUE(0);
      }
      ASSERT_EQ((int)max_iter, 100);
      ASSERT_EQ_DOUBLE(tolerance, (HYPRE_Real)1.0e-6, 0.0);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Explicit stopping options win over the solver defaults. */
   HYPREDRV_t obj =
      object_create(YAML_HEAD "solver:\n  amg:\n    max_iter: 7\n    tolerance: 1e-9\n");
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->amg.max_iter, 7);
   ASSERT_EQ_DOUBLE(hypredrv_InputArgsActivePrecon(obj->iargs)->amg.tolerance,
                    (HYPRE_Real)1.0e-9, 0.0);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

   /* As a preconditioner the same method keeps one application per call. */
   obj = object_create(YAML_HEAD "solver: pcg\npreconditioner: amg\n");
   ASSERT_EQ((int)obj->iargs->solver.method, (int)SOLVER_PCG);
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->amg.max_iter, 1);
   ASSERT_EQ_DOUBLE(hypredrv_InputArgsActivePrecon(obj->iargs)->amg.tolerance, 0.0, 0.0);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

   /* Scalar aliases are single-level relaxation solvers. */
   obj = object_create(YAML_HEAD "solver: jacobi\n");
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method,
             (int)PRECON_BOOMERAMG);
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->amg.coarsening.max_levels,
             1);
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->amg.max_iter, 100);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

   /* The solver section still takes scaling next to the method. */
   obj = object_create(YAML_HEAD "solver:\n  amg:\n    max_iter: 5\n  scaling:\n"
                                 "    enabled: on\n    type: rhs_l2\n");
   ASSERT_EQ((int)obj->iargs->solver.method, (int)SOLVER_PRECON);
   ASSERT_TRUE(obj->iargs->scaling.enabled);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
}

static void
test_parse_rejections(void)
{
   const char *invalid[] = {
      /* A solver that is a method takes no preconditioner section. */
      YAML_HEAD "solver: amg\npreconditioner: ilu\n",
      YAML_HEAD "solver:\n  ilu:\n    max_iter: 5\npreconditioner: none\n",
      /* Unknown names and keys of the method are reported, not ignored. */
      YAML_HEAD "solver: nothing\n",
      YAML_HEAD "solver:\n  amg:\n    bogus_key: 1\n",
      YAML_HEAD "solver:\n  ilu:\n    max_iter: 0\n",
      YAML_HEAD "solver:\n  ilu:\n    tolerance: -1.0\n",
      YAML_HEAD "solver:\n  amg:\n    tolerance: 1.0\n",
      /* A list: only the preconditioner section takes variants. */
      YAML_HEAD "solver:\n  amg:\n    - max_iter: 5\n    - max_iter: 6\n",
      /* A fixed setting of amg takes no options. */
      YAML_HEAD "solver:\n  jacobi:\n    max_iter: 5\n",
      /* Two methods in one section. */
      YAML_HEAD "solver:\n  amg:\n    max_iter: 5\n  ilu:\n    max_iter: 5\n",
#if HYPREDRV_HAVE_STRUCTURED
      /* The IJ methods need the ij interface. */
      YAML_HEAD "linear_system:\n  interface: struct\nsolver: amg\n",
      YAML_HEAD "linear_system:\n  interface: sstruct\nsolver: ilu\n",
#endif
   };
   HYPREDRV_t obj = object_create(YAML_HEAD "solver: pcg\npreconditioner: amg\n");
   for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++)
   {
      char *argv[1] = {(char *)invalid[i]};
      if (HYPREDRV_InputArgsParse(1, argv, obj) == ERROR_NONE)
      {
         fprintf(stderr, "configuration %zu was accepted:\n%s\n", i, invalid[i]);
         ASSERT_TRUE(0);
      }
      /* Rejected input leaves the installed configuration untouched. */
      ASSERT_EQ((int)obj->iargs->solver.method, (int)SOLVER_PCG);
      ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method,
                (int)PRECON_BOOMERAMG);
   }

   /* Presets do not replace a method that is the solver. */
   obj = object_create(YAML_HEAD "solver: amg\n");
   FAILS(HYPREDRV_InputArgsSetPreconPreset(obj, "ilu"));
   FAILS(HYPREDRV_InputArgsSetSolverPreset(obj, "pcg"));
   ASSERT_EQ((int)obj->iargs->solver.method, (int)SOLVER_PRECON);
   ASSERT_EQ((int)hypredrv_InputArgsActivePrecon(obj->iargs)->method,
             (int)PRECON_BOOMERAMG);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

   /* Krylov solvers still reject a missing preconditioner section on ij. */
   char *argv[1] = {YAML_HEAD "solver: pcg\n"};
   obj           = NULL;
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
   ASSERT_TRUE(HYPREDRV_InputArgsParse(1, argv, obj) != ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * Solves
 *-----------------------------------------------------------------------------*/

/* One iteration of the method from a zero guess is one application of the same
 * method as a preconditioner. */
static void
check_one_iteration_matches_preconditioner(const char *method, const char *options,
                                           bool same_setup)
{
   System sys;
   system_create(24, &sys);

   char yaml[512];
   snprintf(yaml, sizeof(yaml),
            YAML_HEAD "solver:\n  %s:\n    max_iter: 1\n    tolerance: 0.0\n%s", method,
            options);
   HYPREDRV_t obj = object_create(yaml);
   attach(obj, &sys);
   solve(obj);
   Result r = query(obj);
   ASSERT_EQ(r.iters, 1);
   ASSERT_EQ(r.converged, 0);
   ASSERT_TRUE(r.norm > 0.0 && r.norm < 1.0);
   ASSERT_EQ_DOUBLE(r.norm, system_residual(&sys, sys.x), 1.0e-10);

   snprintf(yaml, sizeof(yaml),
            YAML_HEAD "solver: pcg\npreconditioner:\n  %s:\n    max_iter: 1\n"
                      "    tolerance: 0.0\n%s",
            method, options);
   System ref;
   system_create(24, &ref);
   HYPREDRV_t pre = object_create(yaml);
   attach(pre, &ref);
   OK(HYPREDRV_PreconCreate(pre));
   OK(HYPREDRV_PreconSetup(pre));
   OK(HYPREDRV_PreconApply(pre, (HYPRE_Vector)ref.b, (HYPRE_Vector)ref.x));
   /* GPU setups of AMG and FSAI draw random numbers (coarsening weights, eigenvalue
    * estimates), so a second setup in the same process builds a different operator;
    * the iterations are then only comparable in size. */
   if (same_setup) ASSERT_TRUE(vector_distance(&sys, sys.x, ref.x) < 1.0e-10);
   else ASSERT_TRUE(system_residual(&ref, ref.x) < 2.0 * r.norm);
   OK(HYPREDRV_PreconDestroy(pre));
   ASSERT_EQ(HYPREDRV_Destroy(&pre), ERROR_NONE);
   system_destroy(&ref);

   finish(&obj);
   system_destroy(&sys);
}

static void
test_one_iteration_matches_preconditioner(void)
{
#ifdef HYPRE_USING_GPU
   const bool deterministic = false;
#else
   const bool deterministic = true;
#endif
   check_one_iteration_matches_preconditioner("amg", "", deterministic);
   check_one_iteration_matches_preconditioner("ilu", "", true);
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
   check_one_iteration_matches_preconditioner("fsai", "", deterministic);
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55) && !defined(HYPRE_USING_GPU)
   check_one_iteration_matches_preconditioner("schwarz", "", true);
#endif
}

/* Convergence is the verified relative residual: it matches an independent
 * computation, and the status follows relative_tol. */
static void
test_status_and_stopping(void)
{
   System sys;
   system_create(24, &sys);

   HYPREDRV_t obj = object_create(
      YAML_HEAD "solver:\n  amg:\n    max_iter: 50\n    tolerance: 1.0e-8\n");
   attach(obj, &sys);
   solve(obj);
   Result r = query(obj);
   ASSERT_TRUE(r.converged);
   ASSERT_TRUE(r.iters > 1 && r.iters < 30);
   ASSERT_TRUE(r.norm <= 1.0e-8);
   ASSERT_EQ_DOUBLE(r.norm, system_residual(&sys, sys.x), 1.0e-12);
   finish(&obj);

   /* A fixed number of iterations reports no convergence and counts them. */
   system_destroy(&sys);
   system_create(24, &sys);
   obj =
      object_create(YAML_HEAD "solver:\n  amg:\n    max_iter: 3\n    tolerance: 0.0\n");
   attach(obj, &sys);
   solve(obj);
   r = query(obj);
   ASSERT_EQ(r.iters, 3);
   ASSERT_FALSE(r.converged);
   finish(&obj);
   system_destroy(&sys);

   /* A method that does not reach the tolerance within max_iter is flagged. */
   system_create(24, &sys);
   obj =
      object_create(YAML_HEAD "solver:\n  ilu:\n    max_iter: 3\n    tolerance: 1e-12\n");
   attach(obj, &sys);
   solve(obj);
   r = query(obj);
   ASSERT_EQ(r.iters, 3);
   ASSERT_FALSE(r.converged);
   ASSERT_TRUE(r.norm > 1.0e-12);
   ASSERT_EQ_DOUBLE(r.norm, system_residual(&sys, sys.x), 1.0e-12);
   finish(&obj);
   system_destroy(&sys);

   /* Every method honors its stopping options and converges on this system. */
   struct
   {
      const char *yaml;
      int         max_iter;
   } methods[] = {
      {YAML_HEAD "solver:\n  ilu:\n    max_iter: 500\n    tolerance: 1e-6\n", 500},
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      {YAML_HEAD "solver:\n  fsai:\n    max_iter: 600\n    tolerance: 1e-3\n", 600},
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55) && !defined(HYPRE_USING_GPU)
      {YAML_HEAD "solver:\n  schwarz:\n    max_iter: 500\n    tolerance: 1e-6\n", 500},
#endif
   };
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      system_create(24, &sys);
      obj = object_create(methods[i].yaml);
      attach(obj, &sys);
      solve(obj);
      r = query(obj);
      ASSERT_TRUE(r.iters >= 1 && r.iters <= methods[i].max_iter);
#if HYPRE_CHECK_MIN_VERSION(22500, 0) && !defined(HYPRE_USING_GPU)
      /* FSAI never stops early: a counter stuck at one would pass the range above. */
      if (strstr(methods[i].yaml, "fsai")) ASSERT_EQ(r.iters, methods[i].max_iter);
#endif
      ASSERT_TRUE(r.converged);
      ASSERT_EQ_DOUBLE(r.norm, system_residual(&sys, sys.x), 1.0e-12);
      finish(&obj);
      system_destroy(&sys);
   }
}

static void
test_set_relative_tol(void)
{
   System sys;
   system_create(24, &sys);
   HYPREDRV_t obj = object_create(
      YAML_HEAD "solver:\n  amg:\n    max_iter: 100\n    tolerance: 1.0e-3\n");
   attach(obj, &sys);
   OK(HYPREDRV_LinearSolverCreate(obj));
   OK(HYPREDRV_LinearSolverSetup(obj));
   OK(HYPREDRV_LinearSolverApply(obj));
   Result loose = query(obj);
   ASSERT_TRUE(loose.converged && loose.norm <= 1.0e-3);

   OK(HYPREDRV_LinearSolverSetRelativeTol(obj, 1.0e-10));
   set_guess(&sys, 0.0);
   OK(HYPREDRV_LinearSolverApply(obj));
   Result tight = query(obj);
   ASSERT_TRUE(tight.converged && tight.norm <= 1.0e-10);
   ASSERT_TRUE(tight.iters > loose.iters);
   finish(&obj);
   system_destroy(&sys);
}

#ifdef HYPREDRV_HAVE_MIXED_PRECISION
static void
matrix_scale(HYPRE_IJMatrix matrix, HYPRE_Real factor)
{
   void *object = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &object), 0);
   hypre_CSRMatrix *blocks[] = {hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)object),
                                hypre_ParCSRMatrixOffd((hypre_ParCSRMatrix *)object)};
   for (int k = 0; k < 2; k++)
      for (HYPRE_Int i = 0; i < hypre_CSRMatrixNumNonzeros(blocks[k]); i++)
         hypre_CSRMatrixData(blocks[k])[i] *= factor;
}

/* A method at another precision than the system's: its options and counters go to the
 * object at that precision, the residual is verified at the system's, and an apply
 * reads the current entries of the matrix. */
static void
test_precision(void)
{
   const char *precisions[] = {"single", "double", "longdouble"};
   const char *methods[]    = {"amg", "ilu", "fsai", "schwarz"};
   for (size_t c = 0; c < 3 * sizeof(methods) / sizeof(methods[0]); c++)
   {
      const char *method = methods[c / 3];
      bool        fixed  = !strcmp(method, "fsai"); /* always runs max_iter iterations */
      char        yaml[192];
      snprintf(yaml, sizeof(yaml),
               YAML_HEAD "  exec_policy: host\n" /* hypre converts host matrices only */
                         "solver:\n  %s:\n    precision: %s\n    max_iter: 600\n"
                         "    tolerance: 1e-2\n",
               method, precisions[c % 3]);
      System sys;
      system_create(24, &sys);
      HYPREDRV_t obj = object_create(yaml);
      attach(obj, &sys);
      solve(obj);
      Result loose = query(obj);
      ASSERT_TRUE(loose.converged);
      ASSERT_TRUE(fixed ? loose.iters == 600 : loose.iters >= 1 && loose.iters < 600);
      ASSERT_EQ_DOUBLE(loose.norm, system_residual(&sys, sys.x), 1.0e-12);

      OK(HYPREDRV_LinearSolverSetRelativeTol(obj, 1.0e-4));
      set_guess(&sys, 0.0);
      OK(HYPREDRV_LinearSolverApply(obj));
      Result tight = query(obj);
      ASSERT_TRUE(tight.converged);
      ASSERT_TRUE(fixed ? tight.iters == 600 : tight.iters > loose.iters);

      /* New entries behind the same handle, with the setup kept. */
      matrix_scale(sys.A, (HYPRE_Real)0.95);
      set_guess(&sys, 0.0);
      OK(HYPREDRV_LinearSolverApply(obj));
      Result scaled = query(obj);
      ASSERT_TRUE(scaled.converged);
      ASSERT_EQ_DOUBLE(scaled.norm, system_residual(&sys, sys.x), 1.0e-12);
      finish(&obj);
      system_destroy(&sys);
   }
}
#endif

/* The method iterates from the caller's guess: the exact solution is accepted
 * at once, and a better guess does not need more iterations than a zero one. */
static void
test_initial_guess(void)
{
   const char *methods[] = {YAML_HEAD "solver:\n  amg:\n    tolerance: 1e-8\n",
                            YAML_HEAD "solver:\n  ilu:\n    max_iter: 500\n"
                                      "    tolerance: 1e-8\n"};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      /* The exact solution. */
      System sys;
      system_create(24, &sys);
      set_guess(&sys, 1.0);
      HYPREDRV_t obj = object_create(methods[i]);
      attach(obj, &sys);
      solve(obj);
      Result r = query(obj);
      ASSERT_TRUE(r.converged);
      ASSERT_TRUE(r.norm <= 1.0e-12);
      ASSERT_TRUE(r.iters <= 1);
      finish(&obj);

      /* A zero guess takes iterations, and a guess closer to the solution
       * takes fewer. */
      set_guess(&sys, 0.0);
      obj = object_create(methods[i]);
      attach(obj, &sys);
      solve(obj);
      Result zero = query(obj);
      ASSERT_TRUE(zero.converged && zero.iters > 1);
      finish(&obj);

      set_guess(&sys, 0.9);
      obj = object_create(methods[i]);
      attach(obj, &sys);
      solve(obj);
      Result close = query(obj);
      ASSERT_TRUE(close.converged);
      ASSERT_TRUE(close.iters < zero.iters);
      finish(&obj);
      system_destroy(&sys);
   }
}

/* Repeating create/setup/apply, and re-running setup with a new system, gives
 * the same result as the first solve. */
static void
test_repeated_setup(void)
{
   System sys;
   system_create(24, &sys);
   HYPREDRV_t obj = object_create(YAML_HEAD "solver:\n  amg:\n    tolerance: 1e-8\n");
   attach(obj, &sys);
   solve(obj);
   Result first = query(obj);
   ASSERT_TRUE(first.converged);

   set_guess(&sys, 0.0);
   solve(obj);
   Result second = query(obj);
   ASSERT_TRUE(second.converged);
   /* GPU setups draw random numbers: the hierarchies, and so the counts, differ
    * a little between setups. */
#ifdef HYPRE_USING_GPU
   ASSERT_TRUE(abs(second.iters - first.iters) <= 3);
#else
   ASSERT_EQ(second.iters, first.iters);
   ASSERT_EQ_DOUBLE(second.norm, first.norm, 1.0e-14);
#endif

   set_guess(&sys, 0.0);
   OK(HYPREDRV_LinearSolverSetup(obj));
   OK(HYPREDRV_LinearSolverApply(obj));
   Result third = query(obj);
   ASSERT_TRUE(third.converged);
#ifdef HYPRE_USING_GPU
   ASSERT_TRUE(abs(third.iters - first.iters) <= 3);
#else
   ASSERT_EQ(third.iters, first.iters);
#endif
   finish(&obj);
   system_destroy(&sys);
}

/* Single-level AMG with Jacobi relaxation is plain Jacobi: k iterations equal k
 * hand-written sweeps x += (b - A x) / 4 (the Laplacian has a constant diagonal of
 * 4). Both Jacobi implementations of BoomerAMG (0, and 7 through the matvec) must
 * give the same iterates. */
static void
check_jacobi_sweeps(const char *type, int sweeps)
{
   System sys;
   system_create(24, &sys);
   char yaml[640];
   snprintf(yaml, sizeof(yaml),
            YAML_HEAD
            "solver:\n  amg:\n    max_iter: %d\n    tolerance: 0.0\n"
            "    coarsening:\n      max_levels: 1\n    relaxation:\n"
            "      type: %s\n      down_type: %s\n      coarse_type: %s\n"
            "      down_sweeps: 1\n      up_sweeps: 0\n      coarse_sweeps: 1\n",
            sweeps, type, type, type);
   HYPREDRV_t obj = object_create(yaml);
   attach(obj, &sys);
   solve(obj);
   ASSERT_EQ(query(obj).iters, sweeps);

   /* The same sweeps with hypre vector operations. */
   System ref;
   system_create(24, &ref);
   void *object_A = NULL, *object_b = NULL, *object_x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(ref.A, &object_A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ref.b, &object_b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(ref.x, &object_x), 0);
   HYPRE_IJVector r        = work_vector(&ref, ref.x);
   void          *object_r = NULL;
   ASSERT_EQ(HYPRE_IJVectorGetObject(r, &object_r), 0);
   for (int k = 0; k < sweeps; k++)
   {
      ASSERT_EQ(HYPRE_ParVectorCopy((HYPRE_ParVector)object_b, (HYPRE_ParVector)object_r),
                0);
      ASSERT_EQ(HYPRE_ParCSRMatrixMatvec(-1.0, (HYPRE_ParCSRMatrix)object_A,
                                         (HYPRE_ParVector)object_x, 1.0,
                                         (HYPRE_ParVector)object_r),
                0);
      ASSERT_EQ(
         HYPRE_ParVectorAxpy(0.25, (HYPRE_ParVector)object_r, (HYPRE_ParVector)object_x),
         0);
   }
   ASSERT_TRUE(vector_distance(&sys, sys.x, ref.x) < 1.0e-12);
   HYPRE_IJVectorDestroy(r);
   finish(&obj);
   system_destroy(&ref);
   system_destroy(&sys);
}

static void
test_jacobi_sweeps(void)
{
   check_jacobi_sweeps("jacobi", 3);
#ifndef HYPRE_USING_GPU
   /* Weighted Jacobi without the matvec has no device implementation. */
   check_jacobi_sweeps("jacobi_non_mv", 3);
#endif
}

/* With scaling the solve takes another path; the status is still the verified
 * residual of the original system. */
static void
test_scaling(void)
{
   System sys;
   system_create(24, &sys);
   HYPREDRV_t obj =
      object_create(YAML_HEAD "solver:\n  amg:\n    max_iter: 50\n    tolerance: 1.0e-8\n"
                              "  scaling:\n    enabled: on\n    type: rhs_l2\n");
   attach(obj, &sys);
   solve(obj);
   Result r = query(obj);
   ASSERT_TRUE(r.converged);
   ASSERT_TRUE(r.iters > 1);
   ASSERT_TRUE(r.norm >= 0.0 && r.norm <= 1.0e-8);
   ASSERT_EQ_DOUBLE(r.norm, system_residual(&sys, sys.x), 1.0e-10);
   finish(&obj);

   /* A fixed number of iterations is still reported as not converged. */
   set_guess(&sys, 0.0);
   obj = object_create(YAML_HEAD "solver:\n  amg:\n    max_iter: 2\n    tolerance: 0.0\n"
                                 "  scaling:\n    enabled: on\n    type: rhs_l2\n");
   attach(obj, &sys);
   solve(obj);
   r = query(obj);
   ASSERT_EQ(r.iters, 2);
   ASSERT_FALSE(r.converged);
   ASSERT_TRUE(r.norm > 0.0);
   ASSERT_EQ_DOUBLE(r.norm, system_residual(&sys, sys.x), 1.0e-10);
   finish(&obj);
   system_destroy(&sys);
}

/* A tolerance set before the solver exists is the one the solve uses. */
static void
test_set_relative_tol_before_create(void)
{
   System sys;
   system_create(24, &sys);
   HYPREDRV_t obj = object_create(
      YAML_HEAD "solver:\n  amg:\n    max_iter: 100\n    tolerance: 1.0e-3\n");
   attach(obj, &sys);
   OK(HYPREDRV_LinearSolverSetRelativeTol(obj, 1.0e-10));
   solve(obj);
   Result r = query(obj);
   ASSERT_TRUE(r.converged && r.norm <= 1.0e-10);
   finish(&obj);
   system_destroy(&sys);
}

/* Destroying the preconditioner object the solver borrows must not leave the
 * solver pointing at freed memory, and a new one is bound when it is created. Run
 * under valgrind or a sanitizer to see a stale access. */
static void
test_precon_destroy_unbinds_solver(void)
{
   System sys;
   system_create(24, &sys);
   HYPREDRV_t obj = object_create(
      YAML_HEAD "solver:\n  amg:\n    max_iter: 100\n    tolerance: 1.0e-3\n");
   attach(obj, &sys);
   solve(obj);
   Result loose = query(obj);
   ASSERT_TRUE(loose.converged && loose.norm <= 1.0e-3);

   OK(HYPREDRV_PreconDestroy(obj));
   OK(HYPREDRV_LinearSolverSetRelativeTol(obj, 1.0e-10));
   /* No method object is bound: setup and apply say so instead of doing nothing. */
   FAILS(HYPREDRV_LinearSolverSetup(obj));
   FAILS(HYPREDRV_LinearSolverApply(obj));
   OK(HYPREDRV_PreconCreate(obj));
   set_guess(&sys, 0.0);
   OK(HYPREDRV_LinearSolverSetup(obj));
   OK(HYPREDRV_LinearSolverApply(obj));
   Result tight = query(obj);
   ASSERT_TRUE(tight.converged && tight.norm <= 1.0e-10);
   finish(&obj);
   system_destroy(&sys);
}

/* Without reduction levels MGR applies its coarsest-level solver once per solve:
 * the reported count is what ran, not hypre's unused outer count. */
static void
test_mgr_without_levels_reports_one_application(void)
{
   System sys;
   system_create(24, &sys);
   HYPREDRV_t obj =
      object_create(YAML_HEAD "solver:\n  mgr:\n    max_iter: 15\n    tolerance: 0.0\n"
                              "    coarsest_level:\n      ilu:\n        max_iter: 1\n");
   attach(obj, &sys);
   OK(HYPREDRV_LinearSystemSetInterleavedDofmap(obj, (int)(sys.last - sys.first + 1), 1));
   solve(obj);
   Result r = query(obj);
   ASSERT_EQ(r.iters, 1);
   ASSERT_FALSE(r.converged);
   ASSERT_EQ_DOUBLE(r.norm, system_residual(&sys, sys.x), 1.0e-12);
   finish(&obj);
   system_destroy(&sys);
}

/* With an AMG coarsest-level solver and no reduction levels the solve goes through
 * hypre, and its count is the one reported. */
static void
test_mgr_without_levels_amg_counts_iterations(void)
{
   System sys;
   system_create(24, &sys);
   HYPREDRV_t obj =
      object_create(YAML_HEAD "solver:\n  mgr:\n    max_iter: 5\n    tolerance: 0.0\n"
                              "    coarsest_level:\n      amg:\n        max_iter: 1\n");
   attach(obj, &sys);
   OK(HYPREDRV_LinearSystemSetInterleavedDofmap(obj, (int)(sys.last - sys.first + 1), 1));
   solve(obj);
   Result r = query(obj);
   finish(&obj);

   /* hypre reports one iteration: the result is that of one AMG cycle. */
   ASSERT_EQ(r.iters, 1);
#ifndef HYPRE_USING_GPU /* GPU setups draw random numbers */
   set_guess(&sys, 0.0);
   obj =
      object_create(YAML_HEAD "solver:\n  amg:\n    max_iter: 1\n    tolerance: 0.0\n");
   attach(obj, &sys);
   solve(obj);
   ASSERT_EQ_DOUBLE(query(obj).norm, r.norm, 1.0e-10);
   finish(&obj);
#endif
   system_destroy(&sys);
}

static void
test_rejected_inputs_at_setup(void)
{
   System sys;
   system_create(24, &sys);

   /* The method sets up and solves with the system matrix. */
   System other;
   system_create(24, &other);
   HYPREDRV_t obj = object_create(YAML_HEAD "solver: amg\n");
   attach(obj, &sys);
   OK(HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)other.A));
   OK(HYPREDRV_LinearSolverCreate(obj));
   FAILS(HYPREDRV_LinearSolverSetup(obj));
   OK(HYPREDRV_LinearSolverDestroy(obj));
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   system_destroy(&other);

   /* A distinct matrix on one rank is a collective failure, not an abort. */
   int rank = 0, size = 1;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   system_create(24, &other);
   obj = object_create(YAML_HEAD "solver: amg\n");
   attach(obj, &sys);
   if (rank == size - 1)
      OK(HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)other.A));
   OK(HYPREDRV_LinearSolverCreate(obj));
   FAILS(HYPREDRV_LinearSolverSetup(obj));
   OK(HYPREDRV_LinearSolverDestroy(obj));
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   system_destroy(&other);

   /* Methods that need extra inputs say so instead of crashing. */
   const char *needs[] = {YAML_HEAD "solver: ams\n", YAML_HEAD "solver: ads\n",
                          YAML_HEAD "solver: mgr\n"};
   /* Verbose logging (coverage builds) prints a failure banner that CTest rejects. */
   hypredrv_LogReset();
   for (size_t i = 0; i < sizeof(needs) / sizeof(needs[0]); i++)
   {
      obj = object_create(needs[i]);
      attach(obj, &sys);
      uint32_t code = HYPREDRV_LinearSolverCreate(obj);
      if (code == ERROR_NONE) code = HYPREDRV_LinearSolverSetup(obj);
      ASSERT_TRUE(code != ERROR_NONE);
      HYPREDRV_ErrorCodeClear();
      HYPREDRV_LinearSolverDestroy(obj);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
   hypredrv_LogInitializeFromEnv();
   system_destroy(&sys);
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
   RUN_TEST(test_parse_forms);
   RUN_TEST(test_parse_rejections);
   RUN_TEST(test_rejected_inputs_at_setup);
#ifndef HYPRE_SINGLE /* the solves check tolerances down to 1e-12 */
   RUN_TEST(test_one_iteration_matches_preconditioner);
   RUN_TEST(test_status_and_stopping);
   RUN_TEST(test_set_relative_tol);
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   RUN_TEST(test_precision);
#endif
   RUN_TEST(test_initial_guess);
   RUN_TEST(test_repeated_setup);
   RUN_TEST(test_scaling);
   RUN_TEST(test_jacobi_sweeps);
   RUN_TEST(test_set_relative_tol_before_create);
   RUN_TEST(test_precon_destroy_unbinds_solver);
   RUN_TEST(test_mgr_without_levels_reports_one_application);
   RUN_TEST(test_mgr_without_levels_amg_counts_iterations);
#endif
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
   MPI_Finalize();
   return 0;
}
