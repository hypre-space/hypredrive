/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <math.h>
#include <mpi.h>
#include <stdlib.h>

#include "HYPRE.h"
#include "_hypre_parcsr_mv.h"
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
         hypredrv_YAMLnodeAddChild(method,
                                   hypredrv_YAMLnodeCreate("reuse", policies[j], 1));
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

#if !defined(HYPRE_COMPLEX) && !defined(HYPRE_SINGLE) && !defined(HYPRE_LONG_DOUBLE)
/* A stand-in backend runs the common adapter tests without native libraries. */
typedef struct
{
   DirectAction action;
   int          setup_calls;
   bool         refresh, fail_setup, fail_solve;
} DirectStubControl;

typedef struct
{
   DirectStubControl *control;
   HYPRE_Int          rows;
} DirectStub;

static bool
stub_direct_setup(void **state, MPI_Comm comm, const void *args,
                  const DirectMatrix *matrix, DirectAction action, bool device)
{
   (void)comm;
   (void)device;
   DirectStubControl *control = *(DirectStubControl *const *)args;
   control->action            = action;
   control->setup_calls++;
   if (control->fail_setup) return false;
   if (!*state) *state = malloc(sizeof(DirectStub));
   DirectStub *stub = *state;
   if (!stub) return false;
   *stub = (DirectStub){.control = control, .rows = matrix->rows};
   ASSERT_EQ_SIZE(matrix->rowptr[0], 0);
   ASSERT_EQ_SIZE(matrix->rowptr[matrix->rows], matrix->nnz);
   return true;
}

static bool
stub_direct_solve(void *state, MPI_Comm comm, const double *rhs, double *solution)
{
   (void)comm;
   const DirectStub *stub = state;
   for (HYPRE_Int row = 0; row < stub->rows; row++) solution[row] = rhs[row];
   return !stub->control->fail_solve;
}

static bool
stub_direct_refresh(const void *state)
{
   const DirectStub *stub = state;
   return stub->control->refresh;
}

static void
stub_direct_destroy(void **state)
{
   free(*state);
   *state = NULL;
}

static HYPRE_Solver
create_direct_stub(DirectReuse reuse, DirectStubControl *control)
{
   static const DirectBackend backend = {.name      = "Stub",
                                         .available = true,
                                         .setup     = stub_direct_setup,
                                         .solve     = stub_direct_solve,
                                         .destroy   = stub_direct_destroy,
                                         .refresh   = stub_direct_refresh};
   DirectOptions              options = DIRECT_DEFAULT_OPTIONS;
   options.reuse                      = reuse;
   HYPRE_Solver solver                = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_DirectCreate(&backend, &options, &control, sizeof(control), &solver);
   ASSERT_NOT_NULL(solver);
   return solver;
}
#endif

/* An error raised before setup or apply stops them, but they must not describe
 * it as a matrix or right-hand side defect of their own. */
static void
test_direct_keeps_pending_error_message(void)
{
#if !defined(HYPRE_COMPLEX) && !defined(HYPRE_SINGLE) && !defined(HYPRE_LONG_DOUBLE)
   DirectStubControl control = {0};
   HYPRE_Solver      solver  = create_direct_stub(DIRECT_REUSE_NONE, &control);
   HYPRE_IJMatrix    ij_A    = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector    ij_b    = create_test_ijvector_1x1(1.0);
   HYPRE_IJVector    ij_x    = create_test_ijvector_1x1(0.0);
   void             *A = NULL, *b = NULL, *x = NULL;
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

#if !defined(HYPRE_COMPLEX) && !defined(HYPRE_SINGLE) && !defined(HYPRE_LONG_DOUBLE)
static void
test_direct_stub_reuse_and_retries(void)
{
   HYPRE_IJMatrix original = create_test_ijmatrix_2x2(4.0, 1.0, 1.0, 4.0);
   HYPRE_IJMatrix updated  = create_test_ijmatrix_2x2(8.0, 1.0, 1.0, 8.0);
   HYPRE_IJMatrix smaller  = create_test_ijmatrix_1x1(4.0);
   HYPRE_IJVector input    = create_test_ijvector_2x1(1.0, 2.0);
   HYPRE_IJVector output   = create_test_ijvector_2x1(0.0, 0.0);
   void          *A = NULL, *B = NULL, *C = NULL, *b = NULL, *x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(original, &A), 0);
   ASSERT_EQ(HYPRE_IJMatrixGetObject(updated, &B), 0);
   ASSERT_EQ(HYPRE_IJMatrixGetObject(smaller, &C), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(input, &b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(output, &x), 0);

   const DirectReuse  reuse[]  = {DIRECT_REUSE_NONE, DIRECT_REUSE_ORDERING,
                                  DIRECT_REUSE_SYMBOLIC, DIRECT_REUSE_FACTORS};
   const DirectAction update[] = {DIRECT_FRESH, DIRECT_ORDERING, DIRECT_SYMBOLIC,
                                  DIRECT_SYMBOLIC};
   for (size_t i = 0; i < sizeof(reuse) / sizeof(reuse[0]); i++)
   {
      DirectStubControl control = {0};
      HYPRE_Solver      solver  = create_direct_stub(reuse[i], &control);
      ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), 0);
      ASSERT_EQ(control.action, DIRECT_FRESH);
      ASSERT_EQ(control.setup_calls, 1);
      ASSERT_EQ(hypredrv_DirectRelease(solver), reuse[i] != DIRECT_REUSE_NONE);
      ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), -1);
      hypredrv_ErrorStateReset();
      ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), 0);
      ASSERT_EQ(control.setup_calls, (reuse[i] == DIRECT_REUSE_FACTORS) ? 1 : 2);
      ASSERT_EQ(hypredrv_DirectSetup(solver, B, b, x), 0);
      ASSERT_EQ(control.action, update[i]);

      if (reuse[i] != DIRECT_REUSE_NONE)
      {
         control.refresh = true;
         ASSERT_EQ(hypredrv_DirectSetup(solver, B, b, x), 0);
         ASSERT_EQ(control.action, DIRECT_FRESH);
         control.refresh = false;
      }

      control.fail_solve = true;
      ASSERT_EQ(hypredrv_DirectSolve(solver, B, b, x), -1);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);
      hypredrv_ErrorStateReset();
      control.fail_solve = false;
      ASSERT_EQ(hypredrv_DirectSolve(solver, B, b, x), 0);
      HYPRE_BigInt  index  = 1;
      HYPRE_Complex actual = 0;
      ASSERT_EQ(get_test_ijvector_values(output, 1, &index, &actual), 0);
      ASSERT_EQ_DOUBLE(actual, 2.0, 0.0);

      /* Repartitioning invalidates every kind of retained factor. */
      control.fail_setup = true;
      ASSERT_EQ(hypredrv_DirectSetup(solver, C, NULL, NULL), -1);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_SOLVER);
      hypredrv_ErrorStateReset();
      control.fail_setup = false;
      ASSERT_EQ(hypredrv_DirectSetup(solver, C, NULL, NULL), 0);
      ASSERT_EQ(control.action, DIRECT_FRESH);
      ASSERT_EQ(hypredrv_DirectDestroy(solver), 0);
   }
   ASSERT_EQ(HYPRE_IJVectorDestroy(output), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(input), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(smaller), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(updated), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(original), 0);
}

static void
test_direct_stub_rejects_invalid_systems(void)
{
   DirectStubControl control     = {0};
   HYPRE_Solver      solver      = create_direct_stub(DIRECT_REUSE_FACTORS, &control);
   HYPRE_IJMatrix    matrix      = create_test_ijmatrix_2x2(4.0, 1.0, 1.0, 4.0);
   HYPRE_IJVector    input       = create_test_ijvector_2x1(1.0, 2.0);
   HYPRE_IJVector    output      = create_test_ijvector_2x1(0.0, 0.0);
   HYPRE_IJVector    short_input = create_test_ijvector_1x1(1.0);
   void             *A = NULL, *b = NULL, *x = NULL, *short_b = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(input, &b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(output, &x), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(short_input, &short_b), 0);

   ASSERT_EQ(hypredrv_DirectSolve(solver, NULL, b, x), -1);
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), -1);
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_DirectSetup(solver, NULL, b, x), -1);
   hypredrv_ErrorStateReset();
   ASSERT_TRUE(hypredrv_DirectValidateSystem(solver, MPI_COMM_SELF, A, b, NULL, false));
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), 0);

   const struct
   {
      HYPRE_ParCSRMatrix A;
      HYPRE_ParVector    b, x;
   } invalid[] = {{NULL, b, x}, {A, NULL, x},    {A, b, NULL},
                  {A, b, b},    {A, short_b, x}, {A, b, short_b}};
   for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++)
   {
      ASSERT_EQ(hypredrv_DirectSolve(solver, invalid[i].A, invalid[i].b, invalid[i].x),
                -1);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      hypredrv_ErrorStateReset();
   }

   hypre_Vector *local_b = hypre_ParVectorLocalVector((hypre_ParVector *)b);
   hypre_Vector *local_x = hypre_ParVectorLocalVector((hypre_ParVector *)x);
   const struct
   {
      HYPRE_Int *field;
      HYPRE_Int  value;
   } invalid_local[] = {{&hypre_VectorNumVectors(local_b), 2},
                        {&hypre_VectorSize(local_b), 1}};
   for (size_t i = 0; i < sizeof(invalid_local) / sizeof(invalid_local[0]); i++)
   {
      HYPRE_Int saved         = *invalid_local[i].field;
      *invalid_local[i].field = invalid_local[i].value;
      ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), -1);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      *invalid_local[i].field = saved;
      hypredrv_ErrorStateReset();
   }
   hypre_ParVector *par_rhs           = b;
   hypre_ParVectorFirstIndex(par_rhs) = 1;
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypre_ParVectorFirstIndex(par_rhs) = 0;
   hypredrv_ErrorStateReset();

   HYPRE_Complex *original_b = hypre_VectorData(local_b);
   hypre_VectorData(local_b) = NULL;
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypre_VectorData(local_b) = original_b;
   hypredrv_ErrorStateReset();
   HYPRE_Complex *original_x = hypre_VectorData(local_x);
   hypre_VectorData(local_x) = hypre_VectorData(local_b);
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   hypre_VectorData(local_x) = hypre_VectorData(local_b) + 1;
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypre_VectorData(local_x) = original_x;
   hypredrv_ErrorStateReset();

   hypre_VectorData(local_b)[0] = NAN;
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypre_VectorData(local_b)[0] = 1.0;
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), 0);

   hypre_CSRMatrix *diag         = hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)A);
   HYPRE_Int       *columns      = hypre_CSRMatrixJ(diag);
   HYPRE_Int        original_col = columns[1];
   columns[1]                    = columns[0];
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   columns[1] = original_col;
   hypredrv_ErrorStateReset();
   columns[1] = -1;
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   columns[1] = original_col;
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), 0);
   ASSERT_EQ(hypredrv_DirectDestroy(solver), 0);
   ASSERT_EQ(hypredrv_DirectDestroy(NULL), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(short_input), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(output), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(input), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(matrix), 0);
}

static void
test_direct_stub_rejects_invalid_storage(void)
{
   DirectStubControl control = {0};
   HYPRE_Solver      solver  = create_direct_stub(DIRECT_REUSE_NONE, &control);
   HYPRE_IJMatrix    matrix  = create_test_ijmatrix_2x2(4.0, 1.0, 1.0, 4.0);
   void             *object  = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &object), 0);
   hypre_ParCSRMatrix *A    = object;
   hypre_CSRMatrix    *diag = hypre_ParCSRMatrixDiag(A);
   const struct
   {
      HYPRE_BigInt *field;
      HYPRE_BigInt  value;
   } layout[] = {
      {&hypre_ParCSRMatrixGlobalNumRows(A), 0},  {&hypre_ParCSRMatrixGlobalNumCols(A), 3},
      {&hypre_ParCSRMatrixFirstRowIndex(A), -1}, {&hypre_ParCSRMatrixFirstRowIndex(A), 3},
      {&hypre_ParCSRMatrixLastRowIndex(A), -2},  {&hypre_ParCSRMatrixLastRowIndex(A), 2},
      {&hypre_ParCSRMatrixFirstColDiag(A), 1},   {&hypre_ParCSRMatrixLastColDiag(A), 0},
   };
   for (size_t i = 0; i < sizeof(layout) / sizeof(layout[0]); i++)
   {
      HYPRE_BigInt saved = *layout[i].field;
      *layout[i].field   = layout[i].value;
      ASSERT_EQ(hypredrv_DirectSetup(solver, A, NULL, NULL), -1);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      *layout[i].field = saved;
      hypredrv_ErrorStateReset();
   }

   HYPRE_Int *rowptr  = hypre_CSRMatrixI(diag);
   HYPRE_Int *columns = hypre_CSRMatrixJ(diag);
   HYPRE_Int  nnz     = hypre_CSRMatrixNumNonzeros(diag);
   const struct
   {
      HYPRE_Int *field;
      HYPRE_Int  value;
   } storage[] = {
      {&hypre_CSRMatrixNumRows(diag), 1},
      {&hypre_CSRMatrixNumCols(diag), 1},
      {&hypre_CSRMatrixNumNonzeros(diag), -1},
      {rowptr, 1},
      {rowptr + 1, -1},
      {rowptr + 1, nnz + 1},
      {rowptr + 2, nnz - 1},
      {columns, 2},
   };
   for (size_t i = 0; i < sizeof(storage) / sizeof(storage[0]); i++)
   {
      HYPRE_Int saved   = *storage[i].field;
      *storage[i].field = storage[i].value;
      ASSERT_EQ(hypredrv_DirectSetup(solver, A, NULL, NULL), -1);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      *storage[i].field = saved;
      hypredrv_ErrorStateReset();
   }
   HYPRE_Int *saved_columns = hypre_CSRMatrixJ(diag);
   hypre_CSRMatrixJ(diag)   = NULL;
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, NULL, NULL), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypre_CSRMatrixJ(diag) = saved_columns;
   hypredrv_ErrorStateReset();
   hypre_ParCSRMatrixDiag(A) = NULL;
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, NULL, NULL), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypre_ParCSRMatrixDiag(A) = diag;
   hypredrv_ErrorStateReset();

   hypre_CSRMatrix *offd        = hypre_ParCSRMatrixOffd(A);
   HYPRE_Int        saved_cols  = hypre_CSRMatrixNumCols(offd);
   hypre_CSRMatrixNumCols(offd) = -1;
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, NULL, NULL), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypre_CSRMatrixNumCols(offd) = saved_cols;
   hypredrv_ErrorStateReset();

   HYPRE_Complex      *values = hypre_CSRMatrixData(diag);
   const HYPRE_Complex saved  = values[0];
   values[0]                  = NAN;
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, NULL, NULL), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   values[0] = saved;
   hypredrv_ErrorStateReset();
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, NULL, NULL), 0);
   ASSERT_EQ(hypredrv_DirectDestroy(solver), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(matrix), 0);
}

/* Store two off-process columns on each owning rank, with an empty last rank. */
static void
test_direct_stub_distributed_partition(void)
{
   MPI_Comm comm = MPI_COMM_WORLD;
   int      rank, size;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &size);
   if (size < 3) return;
   const int          owners = size - 1;
   const HYPRE_Int    rows   = (rank < owners) ? 2 : 0;
   const HYPRE_BigInt first  = 2 * rank;
   const HYPRE_BigInt last   = first + rows - 1;
   const HYPRE_BigInt next   = 2 * ((rank + 1) % owners);
   HYPRE_IJMatrix     matrix = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(comm, first, last, first, last, &matrix), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(matrix, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize_v2(matrix, HYPRE_MEMORY_HOST), 0);
   for (HYPRE_Int i = 0; i < rows; i++)
   {
      HYPRE_Int     count     = 3;
      HYPRE_BigInt  row       = first + i;
      HYPRE_BigInt  columns[] = {row, next, next + 1};
      HYPRE_Complex values[]  = {3.0, -1.0, -1.0};
      ASSERT_EQ(HYPRE_IJMatrixSetValues(matrix, 1, &count, &row, columns, values), 0);
   }
   ASSERT_EQ(HYPRE_IJMatrixAssemble(matrix), 0);
   HYPRE_IJVector input = NULL, output = NULL;
   ASSERT_EQ(HYPRE_IJVectorCreate(comm, first, last, &input), 0);
   ASSERT_EQ(HYPRE_IJVectorCreate(comm, first, last, &output), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(input, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(output, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize_v2(input, HYPRE_MEMORY_HOST), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize_v2(output, HYPRE_MEMORY_HOST), 0);
   HYPRE_BigInt  indices[] = {first, first + 1};
   HYPRE_Complex values[]  = {1.0, 2.0};
   if (rows) ASSERT_EQ(HYPRE_IJVectorSetValues(input, rows, indices, values), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(input), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(output), 0);

   void *A = NULL, *b = NULL, *x = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &A), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(input, &b), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(output, &x), 0);
   DirectStubControl control     = {0};
   HYPRE_Solver      solver      = create_direct_stub(DIRECT_REUSE_FACTORS, &control);
   HYPRE_IJMatrix    self_matrix = create_test_ijmatrix_1x1(2.0);
   void             *self_A      = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(self_matrix, &self_A), 0);
   ASSERT_EQ(hypredrv_DirectSetup(solver, self_A, NULL, NULL), 0);
   ASSERT_FALSE(hypredrv_DirectValidateSystem(solver, comm, A, b, x, true));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_EQ(HYPRE_IJMatrixDestroy(self_matrix), 0);
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), 0);
   HYPRE_IJVector self_input = create_test_ijvector_1x1(1.0);
   void          *self_b     = NULL;
   ASSERT_EQ(HYPRE_IJVectorGetObject(self_input, &self_b), 0);
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, self_b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_EQ(HYPRE_IJVectorDestroy(self_input), 0);
   ASSERT_EQ(hypredrv_DirectSolve(solver, A, b, x), 0);
   if (rows)
   {
      HYPRE_Complex result[2];
      ASSERT_EQ(get_test_ijvector_values(output, rows, indices, result), 0);
      ASSERT_EQ_DOUBLE(result[0], values[0], 0.0);
      ASSERT_EQ_DOUBLE(result[1], values[1], 0.0);
   }

   hypre_ParCSRMatrix *par = A;
   /* Locally square ownership can still disagree between ranks. */
   if (rank == 0)
   {
      hypre_ParCSRMatrixGlobalNumRows(par)++;
      hypre_ParCSRMatrixGlobalNumCols(par)++;
   }
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), -1);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   if (rank == 0)
   {
      hypre_ParCSRMatrixGlobalNumRows(par)--;
      hypre_ParCSRMatrixGlobalNumCols(par)--;
   }
   /* A malformed off-process map on one rank must fail collectively. */
   HYPRE_BigInt *map = hypre_ParCSRMatrixColMapOffd(par);
   if (rank == 0) ASSERT_EQ(hypre_CSRMatrixNumCols(hypre_ParCSRMatrixOffd(par)), 2);
   const HYPRE_BigInt invalid[] = {-1, 2 * owners, first, next + 1};
   for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++)
   {
      if (rank == 0) map[0] = invalid[i];
      ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), -1);
      hypredrv_ErrorStateReset();
   }
   /* Out-of-order but unique global column IDs are accepted. */
   if (rank == 0)
   {
      map[0] = next + 1;
      map[1] = next;
   }
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), 0);
   if (rank == 0)
   {
      map[0] = next;
      map[1] = next + 1;
   }
   ASSERT_EQ(hypredrv_DirectSetup(solver, A, b, x), 0);
   ASSERT_EQ(control.action, DIRECT_FRESH);
   ASSERT_EQ(hypredrv_DirectDestroy(solver), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(output), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(input), 0);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(matrix), 0);
}
#endif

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
      hypredrv_PreconCreate(comm, &args, dofmap, NULL, &precon, NULL, cycle, NULL);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(precon);
      solver_args outer_args;
      hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_FGMRES, &outer_args);
      outer_args.relative_tol = 1.0e-10;
      outer_args.print_level  = 0;
      hypredrv_Solver *outer  = NULL;
      hypredrv_SolverCreate(comm, HYPREDRV_INTERFACE_IJ, &outer_args, &outer);
      hypredrv_SolverSetupWithReuse(outer, precon, (HYPRE_Matrix)A, (HYPRE_Matrix)A,
                                    (HYPRE_Vector)b, (HYPRE_Vector)x, NULL, NULL, 0);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ(args.mgr.num_active_levels, active_levels ? 2 : 0);
      for (int i = active_levels ? 0 : 2; i < 3; i++)
      {
         ASSERT_TRUE(children[i]->base.is_setup);
         if (cycle) ASSERT_PTR_EQ(children[i]->runtime, runtimes[i]);
         runtimes[i] = children[i]->runtime;
      }
      ASSERT_TRUE(hypredrv_SolverSolveOnly(outer, (HYPRE_Matrix)A, (HYPRE_Vector)b,
                                           (HYPRE_Vector)x, NULL) >= 0);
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
   hypredrv_PreconArgsDestroyOwnedConfig(&args);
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

static void
test_direct_disabled_backend_and_tolerance(void)
{
   const struct
   {
      solver_t             method;
      const DirectBackend *backend;
   } methods[] = {{SOLVER_DSUPERLU, &hypredrv_DSuperLUBackend},
                  {SOLVER_MUMPS, &hypredrv_MUMPSBackend}};
   for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++)
   {
      solver_t    method = methods[i].method;
      solver_args args;
      hypredrv_SolverArgsSetDefaultsForMethod(method, &args);
      *hypredrv_SolverArgsRelativeTol(&args) = 0.25;
      const DirectOptions *options =
         (method == SOLVER_DSUPERLU) ? &args.dsuperlu.common : &args.mumps.common;
      ASSERT_EQ_DOUBLE(options->relative_tol, 0.25, 0.0);

      if (!methods[i].backend->available)
      {
         HYPRE_Solver solver = NULL;
         hypredrv_DirectCreate(methods[i].backend, options, &args, sizeof(args), &solver);
         ASSERT_NULL(solver);
         ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_MISSING_LIB);
         hypredrv_ErrorStateReset();
      }
   }
}

static void
test_direct_collective_options(void)
{
   MPI_Comm comm = MPI_COMM_WORLD;
   int      rank, size;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &size);
   solver_args args;
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_DSUPERLU, &args);
   ASSERT_TRUE(hypredrv_SolverOptionsAgree(comm, &args));
   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_MUMPS, &args);
   ASSERT_TRUE(hypredrv_SolverOptionsAgree(comm, &args));
   if (size == 1) return;

   if (rank == 1) args.mumps.matrix_type = 1;
   ASSERT_FALSE(hypredrv_SolverOptionsAgree(comm, &args));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();

   hypredrv_SolverArgsSetDefaultsForMethod(SOLVER_DSUPERLU, &args);
   if (rank == 1) args.dsuperlu.nprow = 1;
   ASSERT_FALSE(hypredrv_SolverOptionsAgree(comm, &args));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   args.method = (rank == 1) ? SOLVER_PCG : SOLVER_DSUPERLU;
   ASSERT_FALSE(hypredrv_SolverOptionsAgree(comm, &args));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

   TEST_HYPRE_INIT();

   RUN_TEST(test_nested_direct_release_requires_setup);
   RUN_TEST(test_nested_direct_solve_after_skipped_setup);
   RUN_TEST(test_direct_keeps_pending_error_message);
#if !defined(HYPRE_COMPLEX) && !defined(HYPRE_SINGLE) && !defined(HYPRE_LONG_DOUBLE)
   RUN_TEST(test_direct_stub_reuse_and_retries);
   RUN_TEST(test_direct_stub_rejects_invalid_systems);
   RUN_TEST(test_direct_stub_rejects_invalid_storage);
   RUN_TEST(test_direct_stub_distributed_partition);
#endif
   RUN_TEST(test_mgr_direct_coarse_and_f_hierarchy_rebuild);
   RUN_TEST(test_direct_collective_options);
   RUN_TEST(test_direct_disabled_backend_and_tolerance);

   TEST_HYPRE_FINALIZE();

   MPI_Finalize();
   return 0;
}
