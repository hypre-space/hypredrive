/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

/*-----------------------------------------------------------------------------
 * Unit tests for HYPREDRV_LinearSystemSetMatrixFromCSR /
 * HYPREDRV_LinearSystemSetRHSFromArray (serial, MPI_COMM_SELF).
 *-----------------------------------------------------------------------------*/

#include <math.h>
#include <limits.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "HYPRE.h"
#include "HYPREDRV.h"
#include "HYPRE_IJ_mv.h"
#include "_hypre_parcsr_mv.h"
#include "internal/error.h"
#include "internal/linsys.h"
#include "object.h"
#include "test_helpers.h"
#include "test_ij_helpers.h"
#include "test_solution_helpers.h"

/* PCG + AMG with very low iteration counts; enough to demonstrate the API
 * round-trips through a real solve without depending on external data files. */
static const char *kBaseYAML =
   "general:\n"
   "  statistics: off\n"
   "  exec_policy: host\n"
   "linear_system:\n"
   "  init_guess_mode: zeros\n"
   "solver:\n"
   "  pcg:\n"
   "    max_iter: 50\n"
   "    relative_tol: 1.0e-8\n"
   "    print_level: 0\n"
   "preconditioner:\n"
   "  amg:\n"
   "    print_level: 0\n";

static HYPREDRV_t
create_lib_obj(void)
{
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
#if defined(HYPRE_USING_GPU) && HYPRE_CHECK_MIN_VERSION(22100, 0)
   ASSERT_EQ(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), 0);
   ASSERT_EQ(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), 0);
#endif
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
   ASSERT_NOT_NULL(obj);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);

   char *argv[] = {(char *)kBaseYAML};
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   return obj;
}

/* Build a 1D Laplacian (-1, 2, -1) of size n on a single rank, in CSR form. */
static void
build_laplacian_1d_csr(int n, HYPRE_BigInt **indptr_out, HYPRE_BigInt **cols_out,
                       HYPRE_Real **data_out, HYPRE_Real **rhs_out)
{
   /* Each interior row has 3 entries; the two boundary rows have 2 entries. */
   HYPRE_Int     nnz = 3 * n - 2;
   HYPRE_BigInt *indptr =
      (HYPRE_BigInt *)malloc(sizeof(HYPRE_BigInt) * (size_t)(n + 1));
   HYPRE_BigInt *cols = (HYPRE_BigInt *)malloc(sizeof(HYPRE_BigInt) * (size_t)nnz);
   HYPRE_Real   *data = (HYPRE_Real *)malloc(sizeof(HYPRE_Real) * (size_t)nnz);
   HYPRE_Real   *rhs  = (HYPRE_Real *)malloc(sizeof(HYPRE_Real) * (size_t)n);

   ASSERT_NOT_NULL(indptr);
   ASSERT_NOT_NULL(cols);
   ASSERT_NOT_NULL(data);
   ASSERT_NOT_NULL(rhs);

   HYPRE_Int k = 0;
   indptr[0]   = 0;
   for (int i = 0; i < n; i++)
   {
      if (i > 0)
      {
         cols[k] = (HYPRE_BigInt)(i - 1);
         data[k] = -1.0;
         k++;
      }
      cols[k] = (HYPRE_BigInt)i;
      data[k] = 2.0;
      k++;
      if (i < n - 1)
      {
         cols[k] = (HYPRE_BigInt)(i + 1);
         data[k] = -1.0;
         k++;
      }
      indptr[i + 1] = (HYPRE_BigInt)k;
      rhs[i]        = 1.0;
   }
   ASSERT_EQ(k, nnz);

   *indptr_out = indptr;
   *cols_out   = cols;
   *data_out   = data;
   *rhs_out    = rhs;
}

static void
free_csr(HYPRE_BigInt *indptr, HYPRE_BigInt *cols, HYPRE_Real *data, HYPRE_Real *rhs)
{
   free(indptr);
   free(cols);
   free(data);
   free(rhs);
}

static HYPRE_IJMatrix
build_identity_ijmatrix(HYPRE_BigInt row_start, HYPRE_BigInt row_end)
{
   HYPRE_BigInt nrows_big = row_end - row_start + 1;
   HYPRE_Int    nrows     = (HYPRE_Int)nrows_big;
   HYPRE_Int   *ncols     = (HYPRE_Int *)malloc(sizeof(HYPRE_Int) * (size_t)nrows);
   HYPRE_BigInt *rows     = (HYPRE_BigInt *)malloc(sizeof(HYPRE_BigInt) * (size_t)nrows);
   HYPRE_BigInt *cols     = (HYPRE_BigInt *)malloc(sizeof(HYPRE_BigInt) * (size_t)nrows);
   HYPRE_Real   *data     = (HYPRE_Real *)malloc(sizeof(HYPRE_Real) * (size_t)nrows);
   HYPRE_IJMatrix mat     = NULL;

   ASSERT_NOT_NULL(ncols);
   ASSERT_NOT_NULL(rows);
   ASSERT_NOT_NULL(cols);
   ASSERT_NOT_NULL(data);

   for (HYPRE_Int i = 0; i < nrows; i++)
   {
      rows[i]  = row_start + (HYPRE_BigInt)i;
      cols[i]  = rows[i];
      data[i]  = 1.0;
      ncols[i] = 1;
   }

   ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, row_start, row_end, row_start, row_end,
                                  &mat),
             0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize(mat), 0);
   ASSERT_EQ(HYPRE_IJMatrixSetValues(mat, nrows, ncols, rows, cols, data), 0);
   ASSERT_EQ(HYPRE_IJMatrixAssemble(mat), 0);

   free(ncols);
   free(rows);
   free(cols);
   free(data);

   return mat;
}

/*-----------------------------------------------------------------------------
 * test_setmatrix_from_csr_basic_solve
 *
 * Build a small SPD tridiagonal system from CSR + array, run a real solve,
 * and check that PCG converged. End-to-end coverage of the new public APIs.
 *-----------------------------------------------------------------------------*/

static void
test_setmatrix_from_csr_basic_solve(void)
{
   const int     n      = 16;
   HYPRE_BigInt *indptr = NULL;
   HYPRE_BigInt *cols   = NULL;
   HYPRE_Real   *data   = NULL;
   HYPRE_Real   *rhs    = NULL;
   build_laplacian_1d_csr(n, &indptr, &cols, &data, &rhs);

   HYPREDRV_t obj = create_lib_obj();

   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, (HYPRE_BigInt)(n - 1), indptr,
                                                   cols, data),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, (HYPRE_BigInt)(n - 1), rhs),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);

   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);

   /* The 1D Laplacian with all-ones RHS has a positive-definite solution.
    * Verify the solution norm is positive (i.e. solve actually wrote something). */
   double sol_norm = 0.0;
   ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionNorm(obj, "l2", &sol_norm), ERROR_NONE);
   ASSERT_GT(sol_norm, 0.0);
   HYPRE_BigInt sol_len = 0;
   ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionLength(obj, &sol_len), ERROR_NONE);
   ASSERT_EQ(sol_len, (HYPRE_BigInt)n);

   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_NULL(obj);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);

   free_csr(indptr, cols, data, rhs);
}

/*-----------------------------------------------------------------------------
 * test_setmatrix_from_csr_rebuild_no_leak
 *
 * Build the matrix twice in a row to exercise the "drop previously-owned
 * matrix" path. With sanitizers enabled, this catches double-frees and leaks.
 *-----------------------------------------------------------------------------*/

static void
test_setmatrix_from_csr_rebuild_no_leak(void)
{
   const int     n      = 8;
   HYPRE_BigInt *indptr = NULL;
   HYPRE_BigInt *cols   = NULL;
   HYPRE_Real   *data   = NULL;
   HYPRE_Real   *rhs    = NULL;
   build_laplacian_1d_csr(n, &indptr, &cols, &data, &rhs);

   HYPREDRV_t obj = create_lib_obj();

   /* Two builds in a row; the second must release the first. */
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, (HYPRE_BigInt)(n - 1), indptr,
                                                   cols, data),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, (HYPRE_BigInt)(n - 1), indptr,
                                                   cols, data),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, (HYPRE_BigInt)(n - 1), rhs),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, (HYPRE_BigInt)(n - 1), rhs),
             ERROR_NONE);

   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);

   free_csr(indptr, cols, data, rhs);
}

/*-----------------------------------------------------------------------------
 * test_setmatrix_from_csr_invalid_args
 *
 * Validate input checks: NULL pointers, inverted row range.
 *-----------------------------------------------------------------------------*/

static void
test_setmatrix_from_csr_invalid_args(void)
{
   HYPREDRV_t obj = create_lib_obj();

   /* NULL indptr */
   hypredrv_ErrorCodeResetAll();
   uint32_t code = HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 4, NULL, NULL, NULL);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* row_end < row_start */
   HYPRE_BigInt indptr_dummy[1] = {0};
   hypredrv_ErrorCodeResetAll();
   code =
      HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 5, 4, indptr_dummy, NULL, NULL);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* nnz > 0 but cols/data NULL */
   HYPRE_BigInt indptr2[2] = {0, 1};
   hypredrv_ErrorCodeResetAll();
   code = HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, indptr2, NULL, NULL);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* negative absolute indptr start */
   HYPRE_BigInt indptr_negative[2] = {-1, 0};
   HYPRE_BigInt cols_negative[1]   = {0};
   HYPRE_Real   data_negative[1]   = {1.0};
   hypredrv_ErrorCodeResetAll();
   code = HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, indptr_negative,
                                                cols_negative, data_negative);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* Reject invalid global column indices before native assembly. */
   HYPRE_BigInt indptr_col_negative[2] = {0, 1};
   HYPRE_BigInt cols_col_negative[1]   = {-1};
   HYPRE_Real   data_col_negative[1]   = {1.0};
   hypredrv_ErrorCodeResetAll();
   code = HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, indptr_col_negative,
                                                cols_col_negative, data_col_negative);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* A column beyond the global row count must be rejected before hypre sees it. */
   HYPRE_BigInt indptr_col_large[] = {0, 1}, cols_col_large[] = {1};
   HYPRE_Real   data_col_large[] = {1.0};
   code = HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, indptr_col_large,
                                                cols_col_large, data_col_large);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* non-monotonic indptr */
   HYPRE_BigInt indptr_bad[4] = {0, 2, 1, 3};
   HYPRE_BigInt cols_bad[3]   = {0, 1, 2};
   HYPRE_Real   data_bad[3]   = {1.0, 1.0, 1.0};
   hypredrv_ErrorCodeResetAll();
   code = HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 2, indptr_bad, cols_bad,
                                                data_bad);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* Reject an interior offset beyond the final offset before reading that row. */
   HYPRE_BigInt indptr_spike[] = {0, 4, 1}, cols_spike[] = {0};
   HYPRE_Real   data_spike[] = {1.0};
   code = HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, indptr_spike, cols_spike,
                                                data_spike);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* RHS: NULL values with nrows > 0 */
   hypredrv_ErrorCodeResetAll();
   code = HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 4, NULL);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* RHS: row_end < row_start */
   HYPRE_Real dummy_vals = 0.0;
   hypredrv_ErrorCodeResetAll();
   code = HYPREDRV_LinearSystemSetRHSFromArray(obj, 5, 4, &dummy_vals);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* RHS: row range must match the installed CSR matrix row range. */
   HYPRE_BigInt indptr_rhs_check[2] = {0, 1};
   HYPRE_BigInt cols_rhs_check[1]   = {0};
   HYPRE_Real   data_rhs_check[1]   = {1.0};
   HYPRE_Real   rhs_mismatch[1]     = {1.0};
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, indptr_rhs_check,
                                                   cols_rhs_check, data_rhs_check),
             ERROR_NONE);
   hypredrv_ErrorCodeResetAll();
   code = HYPREDRV_LinearSystemSetRHSFromArray(obj, 1, 1, rhs_mismatch);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* RHS: larger installed matrix range mismatch. */
   HYPRE_BigInt indptr10[11];
   HYPRE_BigInt cols10[10];
   HYPRE_Real   data10[10];
   HYPRE_Real   rhs_short[6] = {0.0};
   for (int i = 0; i < 10; i++)
   {
      indptr10[i] = (HYPRE_BigInt)i;
      cols10[i]   = (HYPRE_BigInt)i;
      data10[i]   = 1.0;
   }
   indptr10[10] = 10;
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 9, indptr10, cols10,
                                                   data10),
             ERROR_NONE);
   hypredrv_ErrorCodeResetAll();
   code = HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 5, rhs_short);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);

   /* Tear down — destroy must not be confused by failed builds. */
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * test_setmatrix_from_csr_hypre_int_range_validation
 *
 * The builder must reject row/nnz counts that cannot be represented by the
 * active HYPRE_Int type, without assuming HYPRE_Int is always C int.
 *-----------------------------------------------------------------------------*/

static void
test_setmatrix_from_csr_hypre_int_range_validation(void)
{
   HYPREDRV_t obj = create_lib_obj();

   if (sizeof(HYPRE_BigInt) > sizeof(HYPRE_Int) && sizeof(HYPRE_Int) == sizeof(int))
   {
      long long int_max_ll = INT_MAX;
      HYPRE_BigInt too_many = (HYPRE_BigInt)(int_max_ll + 1LL);
      HYPRE_BigInt indptr_dummy[2] = {0, 0};
      HYPRE_BigInt indptr_nnz[2] = {0, too_many};
      uint32_t code = 0;

      hypredrv_ErrorCodeResetAll();
      code = HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, too_many - 1,
                                                   indptr_dummy, NULL, NULL);
      ASSERT_TRUE(code & ERROR_INVALID_VAL);

      hypredrv_ErrorCodeResetAll();
      code = HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, indptr_nnz, NULL,
                                                   NULL);
      ASSERT_TRUE(code & ERROR_INVALID_VAL);
   }

   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * test_setmatrix_from_csr_nonzero_indptr_start
 *
 * Offset CSR slabs are supported: indptr[0] may point into larger col/data
 * buffers. The builder should consume [indptr[0], indptr[nrows]).
 *-----------------------------------------------------------------------------*/

static void
test_setmatrix_from_csr_nonzero_indptr_start(void)
{
   HYPRE_BigInt indptr[2] = {2, 3};
   HYPRE_BigInt cols[3]   = {99, 99, 0};
   HYPRE_Real   data[3]   = {-10.0, -10.0, 3.0};
   HYPRE_Real   rhs[1]    = {6.0};

   HYPREDRV_t obj = create_lib_obj();

   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, indptr, cols, data),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 0, rhs), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);

   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);

   double sol_norm = 0.0;
   ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionNorm(obj, "l2", &sol_norm), ERROR_NONE);
   ASSERT_EQ_DOUBLE(sol_norm, 2.0, 1e-6);

   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * test_setmatrix_from_csr_ownership_transitions
 *
 * Mix internally owned CSR matrices with a borrowed matrix installed through
 * SetMatrix. Sanitizer builds should catch leaks or double-destroys here.
 *-----------------------------------------------------------------------------*/

static void
test_setmatrix_from_csr_ownership_transitions(void)
{
   HYPRE_BigInt indptr10[11];
   HYPRE_BigInt cols10[10];
   HYPRE_Real   data10[10];
   HYPRE_Real   rhs_short[6] = {0.0};
   HYPRE_IJMatrix borrowed = NULL;

   for (int i = 0; i < 10; i++)
   {
      indptr10[i] = (HYPRE_BigInt)i;
      cols10[i]   = (HYPRE_BigInt)i;
      data10[i]   = 1.0;
   }
   indptr10[10] = 10;

   HYPREDRV_t obj = create_lib_obj();

   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 9, indptr10, cols10,
                                                   data10),
             ERROR_NONE);

   borrowed = build_identity_ijmatrix(0, 9);
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)borrowed), ERROR_NONE);

   hypredrv_ErrorCodeResetAll();
   uint32_t code = HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 5, rhs_short);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);
   hypredrv_ErrorCodeResetAll();

   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 9, indptr10, cols10,
                                                   data10),
             ERROR_NONE);
   ASSERT_EQ(HYPRE_IJMatrixDestroy(borrowed), 0);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * test_setmatrix_from_csr_all_empty_rows
 *
 * Valid CSR can have rows with no entries. The builder must not form pointer
 * arithmetic on NULL col/data buffers when the local nonzero count is zero.
 *-----------------------------------------------------------------------------*/

static void
test_setmatrix_from_csr_all_empty_rows(void)
{
   HYPRE_BigInt indptr[4] = {0, 0, 0, 0};

   HYPREDRV_t obj = create_lib_obj();

   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 2, indptr, NULL, NULL),
             ERROR_NONE);

   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/*-----------------------------------------------------------------------------
 * test_setmatrix_from_csr_zero_local_rows
 *
 * Edge case: a rank legitimately holds zero local rows. The function should
 * still assemble the (empty) IJMatrix successfully. We can't exercise the
 * full multi-rank empty-row case here, but we can at least confirm the
 * function tolerates an empty range without crashing.
 *
 * Since IJMatrix expects row_start <= row_end (inclusive), "zero rows" is
 * not actually expressible via this API on a single rank with the global
 * partition rooted at 0. The closest analog is row_end == row_start (one row).
 * Just check the single-row path works.
 *-----------------------------------------------------------------------------*/

static void
test_setmatrix_from_csr_single_row(void)
{
   HYPRE_BigInt indptr[2] = {0, 1};
   HYPRE_BigInt cols[1]   = {0};
   HYPRE_Real   data[1]   = {3.0};
   HYPRE_Real   rhs[1]    = {6.0};

   HYPREDRV_t obj = create_lib_obj();

   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, indptr, cols, data),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 0, rhs), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);

   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);

   /* Solution should be approximately 6/3 = 2 (in l2 norm). */
   double sol_norm = 0.0;
   ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionNorm(obj, "l2", &sol_norm), ERROR_NONE);
   ASSERT_EQ_DOUBLE(sol_norm, 2.0, 1e-6);

   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

/* Failed array updates preserve the old owned objects, including aliases.
 * A later successful update must still replace them and solve correctly. */
static void
test_array_updates_preserve_installed_system_on_failure(void)
{
   HYPREDRV_t   obj   = create_lib_obj();
   HYPRE_BigInt ptr[] = {0, 1, 2}, bad[] = {0, 2, 1}, cols[] = {0, 1};
   HYPRE_Real   values[] = {2.0, 2.0}, rhs[] = {1.0, 1.0};
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, ptr, cols, values),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, rhs), ERROR_NONE);
   HYPRE_IJMatrix old_matrix = obj->mat_A.handle;
   HYPRE_IJVector old_rhs    = obj->vec_b.handle;
   ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)old_rhs),
             ERROR_NONE);

   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, bad, cols, values) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(obj->mat_A.handle == old_matrix && obj->mat_A.owned);
   ASSERT_TRUE(obj->mat_M.handle == old_matrix && !obj->mat_M.owned);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, NULL) & ERROR_INVALID_VAL);
   ASSERT_TRUE(obj->vec_b.handle == old_rhs && obj->vec_b.owned);
   ASSERT_TRUE(obj->vec_xref.handle == old_rhs);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   HYPRE_Complex *solution = NULL;
   ASSERT_EQ(test_copy_solution_values(obj, &solution), ERROR_NONE);
   ASSERT_EQ_DOUBLE(solution[0], 0.5, 1e-10);
   ASSERT_EQ_DOUBLE(solution[1], 0.5, 1e-10);
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);

   values[0] = values[1] = 4.0;
   rhs[0] = rhs[1] = 2.0;
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, ptr, cols, values),
             ERROR_NONE);
   ASSERT_TRUE(obj->mat_A.handle == obj->mat_M.handle);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, rhs), ERROR_NONE);
   ASSERT_NULL(obj->vec_xref.handle);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   ASSERT_EQ(test_copy_solution_values(obj, &solution), ERROR_NONE);
   ASSERT_EQ_DOUBLE(solution[0], 0.5, 1e-10);
   ASSERT_EQ_DOUBLE(solution[1], 0.5, 1e-10);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
test_failed_array_updates_preserve_borrowed_handles(void)
{
   HYPREDRV_t     obj   = create_lib_obj();
   HYPRE_BigInt   col    = 0;
   HYPRE_Real     value  = 2.0;
   HYPRE_IJMatrix matrix = create_test_ijmatrix_1x1(value);
   HYPRE_IJVector rhs    = create_test_ijvector_1x1(value);
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)matrix), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)rhs), ERROR_NONE);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, NULL, NULL, NULL) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 0, NULL) & ERROR_INVALID_VAL);
   ASSERT_TRUE(obj->mat_A.handle == matrix && !obj->mat_A.owned);
   ASSERT_TRUE(obj->vec_b.handle == rhs && !obj->vec_b.owned);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   HYPRE_Complex actual = 0.0;
   ASSERT_EQ(HYPRE_IJVectorGetValues(rhs, 1, &col, &actual), 0);
   ASSERT_EQ(actual, (HYPRE_Complex)value);
   HYPRE_IJVectorDestroy(rhs);
   HYPRE_IJMatrixDestroy(matrix);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
test_device_array_ingress_preserves_storage(void)
{
#ifdef HYPRE_USING_GPU
   HYPREDRV_t obj    = create_lib_obj();
   char       yaml[] = "general:\n  statistics: off\n  exec_policy: device\n"
                       "solver: pcg\npreconditioner: amg\n";
   char      *argv[] = {yaml};
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   /* The leading entry is deliberately invalid padding outside this CSR slab. */
   HYPRE_BigInt rows[] = {1, 2, 3}, columns[] = {-99, 0, 1};
   HYPRE_Real   values[] = {-100.0, 2.0, 3.0}, rhs_values[] = {4.0, 9.0};
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, rows, columns, values),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, rhs_values), ERROR_NONE);
   HYPRE_IJMatrix matrix        = obj->mat_A.handle;
   HYPRE_IJVector rhs           = obj->vec_b.handle;
   void          *native_matrix = NULL, *native_rhs = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(matrix, &native_matrix), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(rhs, &native_rhs), 0);
   ASSERT_EQ(hypre_ParCSRMatrixMemoryLocation((hypre_ParCSRMatrix *)native_matrix),
             HYPRE_MEMORY_DEVICE);
   ASSERT_EQ(hypre_ParVectorMemoryLocation((hypre_ParVector *)native_rhs),
             HYPRE_MEMORY_DEVICE);
   HYPRE_BigInt bad_columns[] = {-99, 0, 2};
   ASSERT_TRUE(
      HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, rows, bad_columns, values) &
      ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, NULL) & ERROR_INVALID_VAL);
   ASSERT_PTR_EQ(obj->mat_A.handle, matrix);
   ASSERT_PTR_EQ(obj->mat_M.handle, matrix);
   ASSERT_PTR_EQ(obj->vec_b.handle, rhs);
   ASSERT_EQ(hypre_ParCSRMatrixMemoryLocation((hypre_ParCSRMatrix *)native_matrix),
             HYPRE_MEMORY_DEVICE);
   ASSERT_EQ(hypre_ParVectorMemoryLocation((hypre_ParVector *)native_rhs),
             HYPRE_MEMORY_DEVICE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   void *native_solution = NULL;
   ASSERT_EQ(HYPRE_IJVectorGetObject(obj->vec_x.handle, &native_solution), 0);
   hypre_Vector *local = hypre_ParVectorLocalVector((hypre_ParVector *)native_solution);
   HYPRE_Complex result[2];
   hypre_TMemcpy(result, hypre_VectorData(local), HYPRE_Complex, 2, HYPRE_MEMORY_HOST,
                 hypre_VectorMemoryLocation(local));
   ASSERT_EQ_DOUBLE((double)hypre_creal(result[0]), 2.0, 1e-12);
   ASSERT_EQ_DOUBLE((double)hypre_creal(result[1]), 3.0, 1e-12);
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
   HYPRE_BigInt empty_rows[] = {0, 0, 0};
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, empty_rows, NULL, NULL),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
#endif
}

static const char *kBaseMPIYAML =
   "general:\n"
   "  statistics: off\n"
   "  exec_policy: host\n"
   "linear_system:\n"
   "  init_guess_mode: zeros\n"
   "solver:\n"
   "  pcg:\n"
   "    max_iter: 100\n"
   "    relative_tol: 1.0e-8\n"
   "    print_level: 0\n"
#if defined(HYPRE_COMPLEX) && HYPREDRV_HYPRE_RELEASE_NUMBER == 23100
   "preconditioner: none\n";
#else
   "preconditioner:\n"
   "  amg:\n"
   "    print_level: 0\n";
#endif

static HYPREDRV_t
create_lib_obj_world(void)
{
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
#if defined(HYPRE_USING_GPU) && HYPRE_CHECK_MIN_VERSION(22100, 0)
   ASSERT_EQ(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), 0);
   ASSERT_EQ(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), 0);
#endif
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
   ASSERT_NOT_NULL(obj);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);

   char *argv[] = {(char *)kBaseMPIYAML};
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   return obj;
}

static void
partition_rows(int N, int nprocs, int rank, HYPRE_BigInt *row_start,
               HYPRE_BigInt *row_end)
{
   int base    = N / nprocs;
   int rem     = N % nprocs;
   int local_n = base + (rank < rem ? 1 : 0);
   int start   = rank * base + (rank < rem ? rank : rem);
   *row_start  = (HYPRE_BigInt)start;
   *row_end    = (HYPRE_BigInt)(start + local_n - 1);
}

static void
build_local_laplacian_csr(HYPRE_BigInt N, HYPRE_BigInt row_start, HYPRE_BigInt row_end,
                          HYPRE_BigInt **indptr_out, HYPRE_BigInt **cols_out,
                          HYPRE_Real **data_out, HYPRE_Real **rhs_out)
{
   HYPRE_BigInt  nrows   = row_end - row_start + 1;
   HYPRE_BigInt  max_nnz = 3 * nrows;
   HYPRE_BigInt *indptr =
      (HYPRE_BigInt *)malloc(sizeof(HYPRE_BigInt) * (size_t)(nrows + 1));
   HYPRE_BigInt *cols = (HYPRE_BigInt *)malloc(sizeof(HYPRE_BigInt) * (size_t)max_nnz);
   HYPRE_Real   *data = (HYPRE_Real *)malloc(sizeof(HYPRE_Real) * (size_t)max_nnz);
   HYPRE_Real   *rhs  = (HYPRE_Real *)malloc(sizeof(HYPRE_Real) * (size_t)nrows);

   ASSERT_NOT_NULL(indptr);
   ASSERT_NOT_NULL(cols);
   ASSERT_NOT_NULL(data);
   ASSERT_NOT_NULL(rhs);

   HYPRE_BigInt k = 0;
   indptr[0]      = 0;
   for (HYPRE_BigInt i = 0; i < nrows; i++)
   {
      HYPRE_BigInt grow = row_start + i;
      if (grow > 0)
      {
         cols[k] = grow - 1;
         data[k] = -1.0;
         k++;
      }
      cols[k] = grow;
      data[k] = 2.0;
      k++;
      if (grow < N - 1)
      {
         cols[k] = grow + 1;
         data[k] = -1.0;
         k++;
      }
      indptr[i + 1] = k;
      rhs[i]        = 1.0;
   }

   *indptr_out = indptr;
   *cols_out   = cols;
   *data_out   = data;
   *rhs_out    = rhs;
}

static void
test_distributed_laplacian_solve(void)
{
   int nprocs = 1, myid = 0;
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   if (nprocs < 2) return;

   const HYPRE_BigInt N         = 64;
   HYPRE_BigInt       row_start = 0, row_end = 0;
   partition_rows((int)N, nprocs, myid, &row_start, &row_end);

   HYPRE_BigInt *indptr = NULL, *cols = NULL;
   HYPRE_Real   *data = NULL, *rhs = NULL;
   build_local_laplacian_csr(N, row_start, row_end, &indptr, &cols, &data, &rhs);

   HYPREDRV_t obj = create_lib_obj_world();
   ASSERT_EQ(
      HYPREDRV_LinearSystemSetMatrixFromCSR(obj, row_start, row_end, indptr, cols, data),
      ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, row_start, row_end, rhs),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);

   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);

   double sol_norm = 0.0;
   ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionNorm(obj, "l2", &sol_norm), ERROR_NONE);
   ASSERT_GT(sol_norm, 0.0);

   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
   free_csr(indptr, cols, data, rhs);
}

static void
assert_collective_invalid_input(uint32_t code)
{
   uint32_t low = 0, high = 0;
   MPI_Allreduce(&code, &low, 1, MPI_UINT32_T, MPI_MIN, MPI_COMM_WORLD);
   MPI_Allreduce(&code, &high, 1, MPI_UINT32_T, MPI_MAX, MPI_COMM_WORLD);
   ASSERT_EQ_U32(low, high);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   HYPRE_ClearAllErrors();
}

static void
test_rank_local_array_errors_are_collective(void)
{
   int rank = 0, size = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   if (size < 2) return;

   HYPREDRV_t   obj    = create_lib_obj_world();
   HYPRE_BigInt first  = 2 * (HYPRE_BigInt)rank;
   HYPRE_BigInt good[] = {0, 1, 2}, bad[] = {0, 2, 1};
   HYPRE_BigInt cols[]   = {first, first + 1};
   HYPRE_Real   values[] = {2.0, 2.0};
   for (int failure = 0; failure < 4; failure++)
   {
      const HYPRE_BigInt *ptr =
         rank == 0 ? (failure == 0 ? NULL : failure == 1 ? bad : good) : good;
      HYPRE_BigInt lower = first, upper = first + 1;
      if (rank == 0 && failure == 3)
      {
         upper =
            (HYPRE_BigInt)((UINTMAX_C(1) << (sizeof(HYPRE_BigInt) * CHAR_BIT - 1)) - 1);
         lower = -upper;
      }
      uint32_t code = HYPREDRV_LinearSystemSetMatrixFromCSR(
         obj, lower, upper, ptr, cols, rank == 0 && failure == 2 ? NULL : values);
      assert_collective_invalid_input(code);
      ASSERT_NULL(obj->mat_A.handle);
   }
   ASSERT_EQ(
      HYPREDRV_LinearSystemSetMatrixFromCSR(obj, first, first + 1, good, cols, values),
      ERROR_NONE);
   HYPRE_Matrix old_matrix = NULL, current_matrix = NULL;
   HYPRE_Vector old_rhs = NULL, current_rhs = NULL;
   ASSERT_EQ(HYPREDRV_LinearSystemGetMatrix(obj, &old_matrix), ERROR_NONE);
   for (int shift = -1; shift <= 1; shift += 2)
   {
      HYPRE_BigInt lower = first + (rank == size / 2 ? shift : 0);
      HYPRE_BigInt upper = lower + 1;
      assert_collective_invalid_input(
         HYPREDRV_LinearSystemSetMatrixFromCSR(obj, lower, upper, good, cols, values));
      ASSERT_PTR_EQ(obj->mat_A.handle, old_matrix);
   }
   HYPRE_BigInt bad_columns[] = {first, rank == size - 1 ? 2 * size : first + 1};
   assert_collective_invalid_input(HYPREDRV_LinearSystemSetMatrixFromCSR(
      obj, first, first + 1, good, bad_columns, values));
   ASSERT_PTR_EQ(obj->mat_A.handle, old_matrix);
   assert_collective_invalid_input(HYPREDRV_LinearSystemSetMatrixFromCSR(
      obj, first + 1, first + 2, good, cols, values));
   ASSERT_PTR_EQ(obj->mat_A.handle, old_matrix);

   assert_collective_invalid_input(HYPREDRV_LinearSystemSetMatrixFromCSR(
      obj, first, first + 1, rank == 0 ? bad : good, cols, values));
   ASSERT_EQ(HYPREDRV_LinearSystemGetMatrix(obj, &current_matrix), ERROR_NONE);
   ASSERT_TRUE(current_matrix == old_matrix);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, first, first + 1, values),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemGetRHS(obj, &old_rhs), ERROR_NONE);
   assert_collective_invalid_input(HYPREDRV_LinearSystemSetRHSFromArray(
      obj, first + (rank == 0), first + 1 + (rank == 0), values));
   assert_collective_invalid_input(HYPREDRV_LinearSystemSetRHSFromArray(
      obj, first, first + 1, rank == 0 ? NULL : values));
   ASSERT_EQ(HYPREDRV_LinearSystemGetRHS(obj, &current_rhs), ERROR_NONE);
   ASSERT_TRUE(current_rhs == old_rhs);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, first, first + 1, values),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
test_mixed_empty_and_nonempty_csr_ranks(void)
{
   int rank = 0, size = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   if (size < 2) return;

   HYPREDRV_t   obj   = create_lib_obj_world();
   HYPRE_BigInt ptr[] = {0, rank ? 1 : 0};
   HYPRE_BigInt col   = rank;
   HYPRE_Real   value = 2.0;
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(
                obj, rank, rank, ptr, rank ? &col : NULL, rank ? &value : NULL),
             ERROR_NONE);
   HYPRE_Matrix matrix = NULL;
   ASSERT_EQ(HYPREDRV_LinearSystemGetMatrix(obj, &matrix), ERROR_NONE);
   HYPRE_Int     ncols  = 1;
   HYPRE_Complex actual = -1.0;
   ASSERT_EQ(
      HYPRE_IJMatrixGetValues((HYPRE_IJMatrix)matrix, 1, &ncols, &col, &col, &actual), 0);
   ASSERT_EQ(actual, (HYPRE_Complex)(rank ? 2.0 : 0.0));
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);

   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   if (rank == 0)
   {
      RUN_TEST(test_array_updates_preserve_installed_system_on_failure);
      RUN_TEST(test_device_array_ingress_preserves_storage);
      RUN_TEST(test_failed_array_updates_preserve_borrowed_handles);

      RUN_TEST(test_setmatrix_from_csr_basic_solve);
      RUN_TEST(test_setmatrix_from_csr_rebuild_no_leak);
      RUN_TEST(test_setmatrix_from_csr_invalid_args);
      RUN_TEST(test_setmatrix_from_csr_hypre_int_range_validation);
      RUN_TEST(test_setmatrix_from_csr_nonzero_indptr_start);
      RUN_TEST(test_setmatrix_from_csr_ownership_transitions);
      RUN_TEST(test_setmatrix_from_csr_all_empty_rows);
      RUN_TEST(test_setmatrix_from_csr_single_row);
   }
   MPI_Barrier(MPI_COMM_WORLD);

   RUN_TEST(test_rank_local_array_errors_are_collective);
   RUN_TEST(test_mixed_empty_and_nonempty_csr_ranks);
   RUN_TEST(test_distributed_laplacian_solve);

   MPI_Finalize();
   return 0;
}
