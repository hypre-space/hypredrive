/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <limits.h>
#include <math.h>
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

static const char *kBaseYAML =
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
create_lib_obj(MPI_Comm comm)
{
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
#if defined(HYPRE_USING_GPU) && HYPRE_CHECK_MIN_VERSION(22100, 0)
   ASSERT_EQ(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), 0);
   ASSERT_EQ(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), 0);
#endif
   ASSERT_EQ(HYPREDRV_Create(comm, &obj), ERROR_NONE);
   ASSERT_NOT_NULL(obj);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   char *argv[] = {(char *)kBaseYAML};
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   return obj;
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
free_csr(HYPRE_BigInt *indptr, HYPRE_BigInt *cols, HYPRE_Real *data, HYPRE_Real *rhs)
{
   free(indptr);
   free(cols);
   free(data);
   free(rhs);
}

static void
test_setmatrix_from_csr_solves_and_layouts(void)
{
   /* 16-row Laplacian solve + duplicate rebuilds without leaking */
   HYPRE_BigInt *indptr = NULL, *cols = NULL;
   HYPRE_Real   *data = NULL, *rhs = NULL;
   build_local_laplacian_csr(16, 0, 15, &indptr, &cols, &data, &rhs);

   HYPREDRV_t obj = create_lib_obj(MPI_COMM_SELF);
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 15, indptr, cols, data),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 15, indptr, cols, data),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 15, rhs), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 15, rhs), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);

   double       sol_norm = 0.0;
   HYPRE_BigInt sol_len  = 0;
   ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionNorm(obj, "l2", &sol_norm), ERROR_NONE);
   ASSERT_GT(sol_norm, 0.0);
   ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionLength(obj, &sol_len), ERROR_NONE);
   ASSERT_EQ(sol_len, 16);
   free_csr(indptr, cols, data, rhs);

   /* Single-row, nonzero indptr offset slab, and all-empty rows */
   HYPRE_BigInt off_ptr[2] = {2, 3}, off_cols[3] = {99, 99, 0};
   HYPRE_Real   off_data[3] = {-10.0, -10.0, 3.0}, rhs1[1] = {6.0};
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, off_ptr, off_cols, off_data),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 0, rhs1), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionNorm(obj, "l2", &sol_norm), ERROR_NONE);
   ASSERT_EQ_DOUBLE(sol_norm, 2.0, 1e-6);

   HYPRE_BigInt empty_ptr[4] = {0, 0, 0, 0};
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 2, empty_ptr, NULL, NULL),
             ERROR_NONE);

   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_NULL(obj);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
test_setmatrix_from_csr_invalid_args_and_range(void)
{
   HYPREDRV_t obj = create_lib_obj(MPI_COMM_SELF);

   HYPRE_BigInt p1[2] = {0, 1}, pneg[2] = {-1, 0}, cneg[1] = {-1}, coob[1] = {1};
   HYPRE_BigInt pbad[4] = {0, 2, 1, 3}, c3[3] = {0, 1, 2}, pspike[3] = {0, 4, 1};
   HYPRE_BigInt c0[1] = {0};
   HYPRE_Real   d3[3] = {1.0, 1.0, 1.0}, d1[1] = {1.0};

   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 4, NULL, NULL, NULL) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 5, 4, p1, NULL, NULL) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, p1, NULL, NULL) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, pneg, c0, d1) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, p1, cneg, d1) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, p1, coob, d1) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 2, pbad, c3, d3) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, pspike, c0, d1) &
               ERROR_INVALID_VAL);

   if (sizeof(HYPRE_BigInt) > sizeof(HYPRE_Int) && sizeof(HYPRE_Int) == sizeof(int))
   {
      HYPRE_BigInt too_many  = (HYPRE_BigInt)((long long)INT_MAX + 1LL);
      HYPRE_BigInt pdummy[2] = {0, 0}, pnnz[2] = {0, too_many};
      ASSERT_TRUE(
         HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, too_many - 1, pdummy, NULL, NULL) &
         ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, pnnz, NULL, NULL) &
                  ERROR_INVALID_VAL);
   }

   /* RHS validation and range mismatch against installed matrix */
   ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 4, NULL) & ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 5, 4, d1) & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, p1, c0, d1), ERROR_NONE);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 1, 1, d1) & ERROR_INVALID_VAL);

   HYPRE_BigInt p10[11], c10[10];
   HYPRE_Real   d10[10], rshort[6] = {0.0};
   for (int i = 0; i < 10; i++)
   {
      p10[i] = i;
      c10[i] = i;
      d10[i] = 1.0;
   }
   p10[10] = 10;
   hypredrv_ErrorStateReset();
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 9, p10, c10, d10), ERROR_NONE);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 5, rshort) &
               ERROR_INVALID_VAL);

   hypredrv_ErrorStateReset();
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
}

static void
test_setmatrix_from_csr_ownership_and_failure_preservation(void)
{
   /* Failed array updates preserve owned objects and aliases; later success replaces them */
   HYPREDRV_t   obj   = create_lib_obj(MPI_COMM_SELF);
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

   /* Borrowed handles survive failed array updates and ownership transitions */
   obj                   = create_lib_obj(MPI_COMM_SELF);
   HYPRE_BigInt   col    = 0;
   HYPRE_IJMatrix matrix = create_test_ijmatrix_1x1(2.0);
   HYPRE_IJVector bvec   = create_test_ijvector_1x1(2.0);
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)matrix), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)bvec), ERROR_NONE);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, NULL, NULL, NULL) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 0, NULL) & ERROR_INVALID_VAL);
   ASSERT_TRUE(obj->mat_A.handle == matrix && !obj->mat_A.owned);
   ASSERT_TRUE(obj->vec_b.handle == bvec && !obj->vec_b.owned);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   HYPRE_Complex actual = 0.0;
   ASSERT_EQ(HYPRE_IJVectorGetValues(bvec, 1, &col, &actual), 0);
   ASSERT_EQ(actual, (HYPRE_Complex)2.0);
   HYPRE_IJVectorDestroy(bvec);
   HYPRE_IJMatrixDestroy(matrix);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);

#ifdef HYPRE_USING_GPU
   obj               = create_lib_obj(MPI_COMM_SELF);
   char  yaml[]      = "general:\n  statistics: off\n  exec_policy: device\n"
                       "solver: pcg\npreconditioner: amg\n";
   char *argv[]      = {yaml};
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   HYPRE_BigInt drows[] = {1, 2, 3}, dcols[] = {-99, 0, 1};
   HYPRE_Real   dvals[] = {-100.0, 2.0, 3.0}, drhs[] = {4.0, 9.0};
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, drows, dcols, dvals),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, drhs), ERROR_NONE);
   HYPRE_IJMatrix dmat = obj->mat_A.handle;
   HYPRE_IJVector drhs_h = obj->vec_b.handle;
   void          *nat_m = NULL, *nat_b = NULL;
   ASSERT_EQ(HYPRE_IJMatrixGetObject(dmat, &nat_m), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(drhs_h, &nat_b), 0);
   ASSERT_EQ(hypre_ParCSRMatrixMemoryLocation((hypre_ParCSRMatrix *)nat_m),
             HYPRE_MEMORY_DEVICE);
   ASSERT_EQ(hypre_ParVectorMemoryLocation((hypre_ParVector *)nat_b),
             HYPRE_MEMORY_DEVICE);
   HYPRE_BigInt bad_dcols[] = {-99, 0, 2};
   ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, drows, bad_dcols, dvals) &
               ERROR_INVALID_VAL);
   ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, NULL) & ERROR_INVALID_VAL);
   ASSERT_PTR_EQ(obj->mat_A.handle, dmat);
   ASSERT_PTR_EQ(obj->vec_b.handle, drhs_h);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   void *nat_sol = NULL;
   ASSERT_EQ(HYPRE_IJVectorGetObject(obj->vec_x.handle, &nat_sol), 0);
   hypre_Vector *local = hypre_ParVectorLocalVector((hypre_ParVector *)nat_sol);
   HYPRE_Complex result[2];
   hypre_TMemcpy(result, hypre_VectorData(local), HYPRE_Complex, 2, HYPRE_MEMORY_HOST,
                 hypre_VectorMemoryLocation(local));
   ASSERT_EQ_DOUBLE((double)hypre_creal(result[0]), 2.0, 1e-12);
   ASSERT_EQ_DOUBLE((double)hypre_creal(result[1]), 3.0, 1e-12);
   ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
   HYPRE_BigInt empty_drows[] = {0, 0, 0};
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, empty_drows, NULL, NULL),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
#endif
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
test_distributed_laplacian_solve(void)
{
   int nprocs = 1, myid = 0;
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   if (nprocs < 2) return;

   HYPRE_BigInt  row_start = 0, row_end = 0;
   partition_rows(64, nprocs, myid, &row_start, &row_end);
   HYPRE_BigInt *indptr = NULL, *cols = NULL;
   HYPRE_Real   *data = NULL, *rhs = NULL;
   build_local_laplacian_csr(64, row_start, row_end, &indptr, &cols, &data, &rhs);

   HYPREDRV_t obj = create_lib_obj(MPI_COMM_WORLD);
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

   HYPREDRV_t   obj    = create_lib_obj(MPI_COMM_WORLD);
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

   HYPREDRV_t   obj   = create_lib_obj(MPI_COMM_WORLD);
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
      RUN_TEST(test_setmatrix_from_csr_solves_and_layouts);
      RUN_TEST(test_setmatrix_from_csr_invalid_args_and_range);
      RUN_TEST(test_setmatrix_from_csr_ownership_and_failure_preservation);
   }
   MPI_Barrier(MPI_COMM_WORLD);

   RUN_TEST(test_rank_local_array_errors_are_collective);
   RUN_TEST(test_mixed_empty_and_nonempty_csr_ranks);
   RUN_TEST(test_distributed_laplacian_solve);

   MPI_Finalize();
   return 0;
}
