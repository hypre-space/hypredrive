/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "HYPREDRV.h"
#include "HYPREDRV_config.h"
#include "_hypre_IJ_mv.h"
#include "_hypre_parcsr_mv.h"
#include "object.h"

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define REQUIRE(condition)                                                     \
   do                                                                          \
   {                                                                           \
      if (!(condition))                                                        \
      {                                                                        \
         fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #condition); \
         hypredrv_ErrorMsgPrint();                                             \
         MPI_Abort(MPI_COMM_WORLD, 1);                                         \
      }                                                                        \
   } while (0)

static double
ExactSolution(HYPRE_BigInt row, int rhs_id)
{
   return 1.0 + 0.125 * (double)row + rhs_id;
}

/* Device-located IJ objects read their input arrays on the device. */
static void *
StageInput(const void *host, size_t bytes, HYPRE_MemoryLocation location)
{
   if (location != HYPRE_MEMORY_DEVICE || !bytes) return (void *)host;
   void *copy = hypre_TAlloc(char, bytes, HYPRE_MEMORY_DEVICE);
   hypre_TMemcpy(copy, host, char, bytes, HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);
   return copy;
}

static void
ReleaseInput(void *staged, const void *host)
{
   if (staged != host) hypre_TFree(staged, HYPRE_MEMORY_DEVICE);
}

static void
SetMatrixRow(HYPRE_IJMatrix matrix, HYPRE_Int count, HYPRE_BigInt row,
             const HYPRE_BigInt *columns, const HYPRE_Complex *values)
{
   HYPRE_MemoryLocation location = hypre_IJMatrixMemoryLocation((hypre_IJMatrix *)matrix);
   void                *counts   = StageInput(&count, sizeof(count), location);
   void                *rows     = StageInput(&row, sizeof(row), location);
   void *cols = StageInput(columns, (size_t)count * sizeof(*columns), location);
   void *vals = StageInput(values, (size_t)count * sizeof(*values), location);
   REQUIRE(!HYPRE_IJMatrixSetValues(matrix, 1, counts, rows, cols, vals));
   ReleaseInput(counts, &count);
   ReleaseInput(rows, &row);
   ReleaseInput(cols, columns);
   ReleaseInput(vals, values);
}

static void
SetVectorValue(HYPRE_IJVector vector, HYPRE_BigInt row, HYPRE_Complex value)
{
   HYPRE_MemoryLocation location = hypre_IJVectorMemoryLocation((hypre_IJVector *)vector);
   void                *index    = StageInput(&row, sizeof(row), location);
   void                *entry    = StageInput(&value, sizeof(value), location);
   REQUIRE(!HYPRE_IJVectorSetValues(vector, 1, index, entry));
   ReleaseInput(index, &row);
   ReleaseInput(entry, &value);
}

/* Device execution keeps the system vectors in device memory. */
static void
CopyToHost(HYPRE_IJVector vector, HYPRE_Int rows, HYPRE_Complex *host)
{
   void *object = NULL;
   REQUIRE(!HYPRE_IJVectorGetObject(vector, &object) && object);
   hypre_ParVector *par = (hypre_ParVector *)object;
   if (rows)
      hypre_TMemcpy(host, hypre_VectorData(hypre_ParVectorLocalVector(par)),
                    HYPRE_Complex, rows, HYPRE_MEMORY_HOST,
                    hypre_ParVectorMemoryLocation(par));
}

/* Direct solvers skip system scaling, so an apply returns the RHS unchanged
 * even when scaling is configured. */
static void
CheckSolve(HYPREDRV_t obj, HYPRE_BigInt first, HYPRE_Int rows, const HYPRE_Real *expected,
           int rhs_id)
{
   HYPRE_Complex       *x_data, *b_data, x[2], b[2];
   HYPRE_MemoryLocation location;
   int                  iterations = -1, converged = 0;
   double               residual = -1.0, setup_time = -1.0;

   REQUIRE(!HYPREDRV_LinearSolverApply(obj));
   REQUIRE(!HYPREDRV_LinearSystemGetSolutionValues(obj, &x_data, &location));
   REQUIRE(!HYPREDRV_LinearSystemGetRHSValues(obj, &b_data));
   REQUIRE(rows <= 2 && (!rows || (x_data && b_data)));
   CopyToHost(hypredrv_VectorSlotIJ(&obj->vec_x), rows, x);
   CopyToHost(hypredrv_VectorSlotIJ(&obj->vec_b), rows, b);
   REQUIRE(!HYPREDRV_LinearSolverGetNumIter(obj, &iterations));
   REQUIRE(!HYPREDRV_LinearSolverGetConverged(obj, &converged));
   REQUIRE(!HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, &residual));
   REQUIRE(!HYPREDRV_LinearSolverGetSetupTime(obj, &setup_time));
   REQUIRE(converged == 1 && iterations == 0);
   REQUIRE(residual >= 0.0 && residual < 1e-12 && setup_time > 0.0);
   for (HYPRE_Int i = 0; i < rows; i++)
   {
      REQUIRE(fabs((double)x[i] - ExactSolution(first + i, rhs_id)) < 1e-12);
      REQUIRE((double)b[i] == expected[i]);
   }
}

/* Execution policy for every cycle. Device runs exercise native accelerator
 * offload where the dependency supports it and host staging of operands. */
static const char *exec_policy = "host";

/* GPU builds default IJ objects to device memory, whose first allocation
 * reserves hypre's device pool on every rank. Host runs stay in host memory;
 * device runs request a small pool through dev_pool_size. */
static HYPRE_MemoryLocation
ObjectLocation(void)
{
   return strcmp(exec_policy, "device") ? HYPRE_MEMORY_HOST : HYPRE_MEMORY_DEVICE;
}

static void
RunCycles(MPI_Comm comm, const char *method, const char *reuse, bool symmetric,
          bool empty_partition)
{
   int rank, size;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &size);
   HYPRE_BigInt n     = empty_partition ? 2 : 2 * size;
   HYPRE_BigInt first = empty_partition && rank > 0 ? n : 2 * rank;
   HYPRE_Int    rows  = empty_partition && rank > 0 ? 0 : 2;
   HYPRE_BigInt last  = first + rows - 1;
   HYPREDRV_t   obj   = NULL;
   char         yaml[512];
   const char  *options = "";
   if (symmetric)
      options = "    matrix_type: spd\n  scaling:\n    enabled: yes\n    type: rhs_l2\n";
   else if (!strcmp(method, "dsuperlu")) options = "    iterative_refinement: double\n";
   snprintf(yaml, sizeof(yaml),
            "general:\n  exec_policy: %s\n  dev_pool_size: 0.25\nsolver:\n  %s:\n"
            "    reuse: %s\n%s",
            exec_policy, method, reuse, options);
   char *argv[] = {yaml};
   REQUIRE(!HYPREDRV_Create(comm, &obj));
   REQUIRE(!HYPREDRV_SetLibraryMode(obj));
   REQUIRE(!HYPREDRV_InputArgsParse(1, argv, obj));
   REQUIRE(hypredrv_InputArgsActivePrecon(obj->iargs)->method == PRECON_NONE);

   HYPRE_IJMatrix M;
   REQUIRE(!HYPRE_IJMatrixCreate(comm, first, last, first, last, &M));
   REQUIRE(!HYPRE_IJMatrixSetObjectType(M, HYPRE_PARCSR));
   REQUIRE(!HYPRE_IJMatrixInitialize_v2(M, ObjectLocation()));
   for (HYPRE_BigInt row = first; row <= last; row++)
   {
      HYPRE_Complex value = 100.0;
      SetMatrixRow(M, 1, row, &row, &value);
   }
   REQUIRE(!HYPRE_IJMatrixAssemble(M));
   for (int cycle = 0; cycle < (symmetric || empty_partition ? 4 : 6); cycle++)
   {
      const bool     singular = cycle == 4;
      HYPRE_IJMatrix A;
      HYPRE_IJVector b;
      HYPRE_BigInt   columns[2][4] = {{0}};
      HYPRE_Complex  values[2][4]  = {{0}};
      HYPRE_Int      widths[2]     = {0};
      REQUIRE(!HYPRE_IJMatrixCreate(comm, first, last, first, last, &A));
      REQUIRE(!HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR));
      REQUIRE(!HYPRE_IJMatrixInitialize_v2(A, ObjectLocation()));
      for (HYPRE_Int i = 0; i < rows; i++)
      {
         HYPRE_BigInt row   = first + i;
         HYPRE_Int    count = 0;
         if (row > 0)
         {
            columns[i][count]  = row - 1;
            values[i][count++] = -0.5;
         }
         columns[i][count]  = row;
         values[i][count++] = cycle < 2 ? 4.0 : 5.0;
         if (row < n - 1)
         {
            columns[i][count]  = row + 1;
            values[i][count++] = symmetric ? -0.5 : -1.0;
         }
         /* Change the graph on one rank only after changing numeric values. */
         if (cycle == 3 && !symmetric && row == 0 && n > 2)
         {
            columns[i][count]  = n - 1;
            values[i][count++] = 0.125;
         }
         if (singular)
         {
            count         = 2;
            columns[i][0] = first;
            columns[i][1] = first + 1;
            values[i][0] = values[i][1] = 1.0;
         }
         widths[i] = count;
         SetMatrixRow(A, count, row, columns[i], values[i]);
      }
      REQUIRE(!HYPRE_IJMatrixAssemble(A));
      REQUIRE(!HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)A));
      REQUIRE(!HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)M));
      REQUIRE(!HYPRE_IJVectorCreate(comm, first, last, &b));
      REQUIRE(!HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR));
      REQUIRE(!HYPRE_IJVectorInitialize_v2(b, ObjectLocation()));
      if (symmetric)
      {
         for (HYPRE_BigInt row = first; row <= last; row++)
         {
            HYPRE_Complex value = 1.0;
            SetVectorValue(b, row, value);
         }
      }
      REQUIRE(!HYPRE_IJVectorAssemble(b));
      REQUIRE(!HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b));
      REQUIRE(!HYPREDRV_LinearSystemSetInitialGuess(obj, NULL));

      hypredrv_Solver *kept = obj->kept_solver;
      REQUIRE(!HYPREDRV_LinearSolverCreate(obj));
      REQUIRE(!kept || obj->solver == kept);
      if (kept)
      {
         /* A kept solver returns from create without the last system's results,
          * as a new solver would. */
         int    converged = 1;
         double residual  = 0.0;
         REQUIRE(!HYPREDRV_LinearSolverGetConverged(obj, &converged) && converged == 0);
         REQUIRE(!HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, &residual));
         REQUIRE(residual == -1.0);
      }
      if (cycle > 0) REQUIRE(HYPREDRV_LinearSolverApply(obj) & ERROR_INVALID_SOLVER);
      if (cycle == 0)
      {
         REQUIRE(!HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)b));
         REQUIRE(HYPREDRV_LinearSolverSetup(obj) & ERROR_INVALID_VAL);
         REQUIRE(!HYPREDRV_LinearSystemSetSolution(obj, NULL));
#ifdef HYPRE_MIXED_PRECISION
         HYPRE_IJVector single_rhs;
         REQUIRE(!HYPRE_SetGlobalPrecision(HYPRE_REAL_SINGLE));
         REQUIRE(!HYPRE_IJVectorCreate(comm, first, last, &single_rhs));
         REQUIRE(!HYPRE_IJVectorSetObjectType(single_rhs, HYPRE_PARCSR));
         REQUIRE(!HYPRE_IJVectorInitialize_v2(single_rhs, ObjectLocation()));
         REQUIRE(!HYPRE_IJVectorAssemble(single_rhs));
         REQUIRE(!HYPRE_SetGlobalPrecision(HYPRE_REAL_DOUBLE));
         REQUIRE(!HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)single_rhs));
         REQUIRE(HYPREDRV_LinearSolverSetup(obj) & ERROR_INVALID_VAL);
         REQUIRE(!HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b));
         REQUIRE(!HYPRE_SetGlobalPrecision(HYPRE_REAL_SINGLE));
         REQUIRE(!HYPRE_IJVectorDestroy(single_rhs));
         REQUIRE(!HYPRE_SetGlobalPrecision(HYPRE_REAL_DOUBLE));
#endif
         if (size > 1)
         {
            /* Only rank zero attaches a matrix on the wrong communicator. */
            HYPRE_IJMatrix local = NULL;
            if (rank == 0)
            {
               REQUIRE(!HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 0, 0, 0, &local));
               REQUIRE(!HYPRE_IJMatrixSetObjectType(local, HYPRE_PARCSR));
               REQUIRE(!HYPRE_IJMatrixInitialize_v2(local, ObjectLocation()));
               REQUIRE(!HYPRE_IJMatrixAssemble(local));
               REQUIRE(!HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)local));
            }
            REQUIRE(HYPREDRV_LinearSolverSetup(obj) & ERROR_INVALID_VAL);
            if (rank == 0)
            {
               REQUIRE(!HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)A));
               REQUIRE(!HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)M));
               REQUIRE(!HYPRE_IJMatrixDestroy(local));
            }
         }
      }
      uint32_t setup = HYPREDRV_LinearSolverSetup(obj);
      if (singular)
      {
         int converged = 1;
         REQUIRE(setup & ERROR_INVALID_SOLVER);
         REQUIRE(HYPREDRV_LinearSolverApply(obj) & ERROR_INVALID_SOLVER);
         REQUIRE(!HYPREDRV_LinearSolverGetConverged(obj, &converged) && converged == 0);
      }
      else REQUIRE(!setup);
      /* A standalone preconditioner setup between solver setup and apply must
       * leave the factors consistent with the unscaled apply. */
      if (symmetric && !singular) REQUIRE(!HYPREDRV_PreconSetup(obj));
      if (cycle == 0 && size > 1)
      {
         const char *different =
            !strcmp(method, "mumps") ? "matrix_type: spd" : "print_statistics: yes";
         const char *changes[] = {rank == 0 ? "reuse: none" : "reuse: factors",
                                  rank == 0 ? different : ""};
         for (size_t i = 0; i < sizeof(changes) / sizeof(changes[0]); i++)
         {
            char invalid[256];
            snprintf(invalid, sizeof(invalid), "solver:\n  %s:\n    %s\n", method,
                     changes[i]);
            char            *candidate[] = {invalid};
            hypredrv_Solver *active      = obj->solver;
            REQUIRE(HYPREDRV_InputArgsParse(1, candidate, obj) & ERROR_INVALID_VAL);
            REQUIRE(obj->solver == active);
         }
      }
      for (int rhs = 0; !singular && rhs < 2; rhs++)
      {
         HYPRE_Real expected[2] = {0};
         /* Every rank re-initializes, sets and assembles: device IJ vectors apply
          * set values only at a collective assembly. */
         REQUIRE(!HYPRE_IJVectorInitialize_v2(b, ObjectLocation()));
         for (HYPRE_Int i = 0; i < rows; i++)
         {
            HYPRE_BigInt row = first + i;
            for (HYPRE_Int j = 0; j < widths[i]; j++)
               expected[i] += values[i][j] * ExactSolution(columns[i][j], rhs);
            HYPRE_Complex value = expected[i];
            SetVectorValue(b, row, value);
         }
         REQUIRE(!HYPRE_IJVectorAssemble(b));
         CheckSolve(obj, first, rows, expected, rhs);
      }
      if (cycle == 0)
      {
         REQUIRE(!HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)b));
         REQUIRE(HYPREDRV_LinearSolverApply(obj) & ERROR_INVALID_VAL);
         REQUIRE(!HYPREDRV_LinearSystemSetSolution(obj, NULL));
      }
      if (!singular && cycle > 0)
      {
         /* Attaching a matrix withdraws the factors but, as for Krylov solvers,
          * keeps the last solve's results queryable. */
         int    converged = 0;
         double residual  = -1.0;
         REQUIRE(!HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)A));
         REQUIRE(!HYPREDRV_LinearSolverGetConverged(obj, &converged) && converged == 1);
         REQUIRE(!HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, &residual));
         REQUIRE(residual >= 0.0 && residual < 1e-12);
      }
      REQUIRE(!HYPREDRV_LinearSolverDestroy(obj));
      REQUIRE(!obj->solver);
      REQUIRE((obj->kept_solver != NULL) == (strcmp(reuse, "none") != 0));
      if (cycle == 0)
      {
         kept = obj->kept_solver;
         REQUIRE(HYPREDRV_InputArgsSetPreconPreset(obj, "poisson") &
                 ERROR_INVALID_PRECON);
         REQUIRE(obj->kept_solver == kept);
      }
      REQUIRE(!HYPREDRV_LinearSystemSetMatrix(obj, NULL));
      REQUIRE(!HYPRE_IJMatrixDestroy(A));
      REQUIRE(!HYPRE_IJVectorDestroy(b));
   }
   REQUIRE(!HYPREDRV_InputArgsParse(1, argv, obj));
   REQUIRE(!obj->kept_solver);
   REQUIRE(!HYPREDRV_Destroy(&obj));
   REQUIRE(!HYPRE_IJMatrixDestroy(M));
}

/* A failed apply fails only that apply. The factors stay valid, so the next RHS
 * solves without another setup. */
static void
RunFailedApply(MPI_Comm comm, const char *method)
{
   int rank, size;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &size);
   HYPRE_BigInt first = 2 * rank, last = first + 1;
   HYPREDRV_t   obj = NULL;
   char         yaml[256];
   snprintf(yaml, sizeof(yaml),
            "general:\n  exec_policy: %s\n  dev_pool_size: 0.25\nsolver:\n  %s:\n"
            "    reuse: none\n",
            exec_policy, method);
   char *argv[] = {yaml};
   REQUIRE(!HYPREDRV_Create(comm, &obj));
   REQUIRE(!HYPREDRV_SetLibraryMode(obj));
   REQUIRE(!HYPREDRV_InputArgsParse(1, argv, obj));

   HYPRE_IJMatrix A;
   HYPRE_IJVector b;
   REQUIRE(!HYPRE_IJMatrixCreate(comm, first, last, first, last, &A));
   REQUIRE(!HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR));
   REQUIRE(!HYPRE_IJMatrixInitialize_v2(A, ObjectLocation()));
   for (HYPRE_BigInt row = first; row <= last; row++)
   {
      HYPRE_Complex value = 0.5;
      SetMatrixRow(A, 1, row, &row, &value);
   }
   REQUIRE(!HYPRE_IJMatrixAssemble(A));
   REQUIRE(!HYPRE_IJVectorCreate(comm, first, last, &b));
   REQUIRE(!HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR));
   REQUIRE(!HYPRE_IJVectorInitialize_v2(b, ObjectLocation()));
   REQUIRE(!HYPRE_IJVectorAssemble(b));
   REQUIRE(!HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)A));
   REQUIRE(!HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b));
   REQUIRE(!HYPREDRV_LinearSystemSetInitialGuess(obj, NULL));
   REQUIRE(!HYPREDRV_LinearSolverCreate(obj));
   REQUIRE(!HYPREDRV_LinearSolverSetup(obj));

   /* A finite RHS whose solution overflows makes the native solve fail. */
   const HYPRE_Complex rhs[] = {DBL_MAX, 1.0};
   for (int attempt = 0; attempt < 2; attempt++)
   {
      REQUIRE(!HYPRE_IJVectorInitialize_v2(b, ObjectLocation()));
      for (HYPRE_BigInt row = first; row <= last; row++)
         SetVectorValue(b, row, rhs[attempt]);
      REQUIRE(!HYPRE_IJVectorAssemble(b));
      /* Debug hypre builds trap floating-point exceptions; this overflow is wanted. */
      fenv_t env;
      REQUIRE(!feholdexcept(&env));
      uint32_t status = HYPREDRV_LinearSolverApply(obj);
      REQUIRE(!fesetenv(&env));
      if (attempt == 0)
      {
         REQUIRE(status & ERROR_INVALID_SOLVER);
         continue;
      }
      HYPRE_Complex       *x_data, x[2];
      HYPRE_MemoryLocation location;
      int                  converged = 0;
      REQUIRE(!status);
      REQUIRE(!HYPREDRV_LinearSolverGetConverged(obj, &converged) && converged == 1);
      REQUIRE(!HYPREDRV_LinearSystemGetSolutionValues(obj, &x_data, &location));
      CopyToHost(hypredrv_VectorSlotIJ(&obj->vec_x), 2, x);
      for (int i = 0; i < 2; i++) REQUIRE(fabs((double)x[i] - 2.0) < 1e-12);
   }
   REQUIRE(!HYPREDRV_LinearSolverDestroy(obj));
   REQUIRE(!HYPREDRV_LinearSystemSetMatrix(obj, NULL));
   REQUIRE(!HYPRE_IJMatrixDestroy(A));
   REQUIRE(!HYPRE_IJVectorDestroy(b));
   REQUIRE(!HYPREDRV_Destroy(&obj));
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   for (int i = 1; i < argc; i++)
      if (!strcmp(argv[i], "--device")) exec_policy = "device";
   REQUIRE(!HYPREDRV_Initialize());
   int rank, size;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   MPI_Comm split;
   MPI_Comm_split(MPI_COMM_WORLD, rank % 2, rank, &split);
#if HYPREDRV_ENABLE_DSUPERLU
   RunCycles(MPI_COMM_WORLD, "dsuperlu", "factors", false, false);
   RunCycles(split, "dsuperlu", "ordering", false, false);
   if (size > 1) RunCycles(MPI_COMM_WORLD, "dsuperlu", "symbolic", false, true);
   RunFailedApply(MPI_COMM_WORLD, "dsuperlu");
#endif
#if HYPREDRV_ENABLE_MUMPS
   RunCycles(MPI_COMM_WORLD, "mumps", "factors", false, false);
   RunCycles(split, "mumps", "none", true, false);
   if (size > 1) RunCycles(MPI_COMM_WORLD, "mumps", "symbolic", false, true);
   RunFailedApply(MPI_COMM_WORLD, "mumps");
#endif
   MPI_Comm_free(&split);
   REQUIRE(!HYPREDRV_Finalize());
   MPI_Finalize();
   return 0;
}
