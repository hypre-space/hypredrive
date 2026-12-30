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
#include <string.h>
#ifdef HYPRE_COMPLEX
#include <complex.h>
#endif

#include "HYPRE.h"
#include "HYPREDRV.h"
#include "HYPRE_IJ_mv.h"
#include "_hypre_parcsr_mv.h"
#include "_hypre_utilities.h"
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "object.h"
#include "test_helpers.h"
#include "test_ij_helpers.h"
#include "test_solution_helpers.h"

#ifdef HYPRE_SINGLE
#define WARM_START_RTOL "1.0e-4"
#else
#define WARM_START_RTOL "1.0e-8"
#endif

/*-----------------------------------------------------------------------------
 * Shared linear-system MPI test fixtures & helpers
 *-----------------------------------------------------------------------------*/

static const char *kCSRBaseYAML = "general:\n"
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

static void
clear_test_errors(void)
{
   hypredrv_ErrorStateReset();
   HYPRE_ClearAllErrors();
}

static HYPRE_IJVector
create_const_vector(MPI_Comm comm, HYPRE_BigInt first, int count, double value)
{
   HYPRE_IJVector vector = NULL;
   void          *object = NULL;
   ASSERT_EQ(HYPRE_IJVectorCreate(comm, first, first + count - 1, &vector), 0);
   ASSERT_EQ(HYPRE_IJVectorSetObjectType(vector, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJVectorInitialize_v2(vector, HYPRE_MEMORY_HOST), 0);
   ASSERT_EQ(HYPRE_IJVectorAssemble(vector), 0);
   ASSERT_EQ(HYPRE_IJVectorGetObject(vector, &object), 0);
   ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)object, value), 0);
   return vector;
}

static HYPRE_IJMatrix
create_diag_matrix(MPI_Comm comm, HYPRE_BigInt first, int count, double diag)
{
   HYPRE_IJMatrix matrix = NULL;
   ASSERT_EQ(HYPRE_IJMatrixCreate(comm, first, first + count - 1, first,
                                  first + count - 1, &matrix),
             0);
   ASSERT_EQ(HYPRE_IJMatrixSetObjectType(matrix, HYPRE_PARCSR), 0);
   ASSERT_EQ(HYPRE_IJMatrixInitialize_v2(matrix, HYPRE_MEMORY_HOST), 0);
   for (int i = 0; i < count; i++)
   {
      HYPRE_BigInt  row = first + i;
      HYPRE_Int     one = 1;
      HYPRE_Complex val = diag;
      ASSERT_EQ(HYPRE_IJMatrixSetValues(matrix, 1, &one, &row, &row, &val), 0);
   }
   ASSERT_EQ(HYPRE_IJMatrixAssemble(matrix), 0);
   return matrix;
}

static HYPREDRV_t
create_csr_lib_obj(MPI_Comm comm)
{
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Create(comm, &obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   char *argv[] = {(char *)kCSRBaseYAML};
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   return obj;
}

static HYPREDRV_t
create_solution_obj(MPI_Comm comm, int device, HYPRE_BigInt first, int count, int library)
{
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Create(comm, &obj), ERROR_NONE);
   if (library) ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   char yaml[256];
   snprintf(
      yaml, sizeof(yaml),
      "general:\n  statistics: off\n  exec_policy: %s\n"
      "linear_system:\n  init_guess_mode: previous\nsolver: gmres\npreconditioner: amg\n",
      device ? "device" : "host");
   char *argv[] = {yaml};
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   HYPRE_IJVector rhs = create_const_vector(comm, first, count, 2.0);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)rhs), ERROR_NONE);
   return obj;
}

static void
write_shifted_vector_fixture(const char *prefix, double value)
{
   char path[PATH_MAX];
   snprintf(path, sizeof(path), "%s.00000", prefix);
   FILE *file = fopen(path, "w");
   ASSERT_NOT_NULL(file);
   ASSERT_TRUE(fprintf(file, "1 2\n1 %.17g\n2 %.17g\n", value, value) > 0);
   ASSERT_EQ(fclose(file), 0);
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
   ASSERT_TRUE(indptr && cols && data && rhs);

   HYPRE_BigInt k = 0;
   indptr[0]      = 0;
   for (HYPRE_BigInt i = 0; i < nrows; i++)
   {
      HYPRE_BigInt grow = row_start + i;
      if (grow > 0)
      {
         cols[k]   = grow - 1;
         data[k++] = -1.0;
      }
      cols[k]   = grow;
      data[k++] = 2.0;
      if (grow < N - 1)
      {
         cols[k]   = grow + 1;
         data[k++] = -1.0;
      }
      indptr[i + 1] = k;
      rhs[i]        = 1.0;
   }
   *indptr_out = indptr;
   *cols_out   = cols;
   *data_out   = data;
   *rhs_out    = rhs;
}

static HYPREDRV_t
create_mode_object(MPI_Comm comm, int device, HYPRE_BigInt first, int count)
{
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Create(comm, &obj), ERROR_NONE);
   char yaml[256];
   snprintf(yaml, sizeof(yaml),
            "general:\n  statistics: off\n  exec_policy: %s\n"
            "solver: pcg\npreconditioner: amg\n",
            device ? "device" : "host");
   char *argv[] = {yaml};
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   HYPRE_IJMatrix matrix = create_diag_matrix(comm, first, count, 1.0);
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)matrix), ERROR_NONE);
   hypredrv_InputArgsActivePrecon(obj->iargs)->method = PRECON_MGR;
   hypredrv_FieldDefaults(&hypredrv_MGRSchema,
                          &hypredrv_InputArgsActivePrecon(obj->iargs)->mgr);
   return obj;
}

static HYPREDRV_t
create_operator_object(MPI_Comm comm, const char *method, int device)
{
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Create(comm, &obj), ERROR_NONE);
   char yaml[256];
   snprintf(yaml, sizeof(yaml),
            "general:\n  statistics: off\n  exec_policy: %s\n"
            "solver: gmres\npreconditioner: %s\n",
            device ? "device" : "host",
            !strcmp(method, "mgr") ? "\n  mgr:\n    coarsest_level: amg" : method);
   char *argv[] = {yaml};
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   int rank, size;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &size);
   int          count = size == 1 || rank != 0;
   HYPRE_BigInt first = size == 1 ? 0 : (rank ? rank - 1 : 0);
   if (!strcmp(method, "mgr"))
   {
      int labels[] = {0};
      ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, count, labels), ERROR_NONE);
   }
   HYPRE_IJMatrix mat_G = create_diag_matrix(comm, first, count, 0.0);
   HYPRE_IJMatrix mat_C = create_diag_matrix(comm, first, count, 0.0);
   HYPRE_IJMatrix mat_A = create_diag_matrix(comm, first, count, 2.0);
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)mat_A), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT,
                                               (HYPRE_Matrix)mat_G),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_CURL,
                                               (HYPRE_Matrix)mat_C),
             ERROR_NONE);
   HYPRE_IJVector coords = create_const_vector(comm, first, count, 1.0);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)coords), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                               (HYPRE_Vector)coords),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Y,
                                               (HYPRE_Vector)coords),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Z,
                                               (HYPRE_Vector)coords),
             ERROR_NONE);
   return obj;
}

static HYPREDRV_t
create_dofmap_object(MPI_Comm comm, const char *precon, int device)
{
   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Create(comm, &obj), ERROR_NONE);
   char yaml[512];
   snprintf(yaml, sizeof(yaml),
            "general:\n  statistics: off\n  exec_policy: %s\n"
            "solver: fgmres\npreconditioner:\n%s\n",
            device ? "device" : "host", precon);
   char *argv[] = {yaml};
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
   if (hypredrv_InputArgsActivePrecon(obj->iargs)->method == PRECON_MGR)
      hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.relax_type = 3;
#endif
   int rank;
   MPI_Comm_rank(comm, &rank);
   HYPRE_BigInt first     = 2 * rank;
   HYPRE_BigInt offsets[] = {0, 1, 2}, columns[] = {first, first + 1};
   HYPRE_Real   values[] = {2.0, 2.0}, rhs[] = {4.0, 4.0};
   ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, first, first + 1, offsets,
                                                   columns, values),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, first, first + 1, rhs),
             ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetInterleavedDofmap(obj, 1, 2), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
   return obj;
}

/*-----------------------------------------------------------------------------
 * 1. Serial CSR & array ingress: solves, validation, ownership, GPU
 *-----------------------------------------------------------------------------*/

static void
test_csr_solves_validation_and_ownership(void)
{
   /* 16-row Laplacian solve + duplicate rebuilds + nonzero offset slab + empty rows */
   {
      HYPRE_BigInt *indptr = NULL, *cols = NULL;
      HYPRE_Real   *data = NULL, *rhs = NULL;
      build_local_laplacian_csr(16, 0, 15, &indptr, &cols, &data, &rhs);

      HYPREDRV_t obj = create_csr_lib_obj(MPI_COMM_SELF);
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
      free(indptr);
      free(cols);
      free(data);
      free(rhs);

      HYPRE_BigInt off_ptr[2] = {2, 3}, off_cols[3] = {99, 99, 0};
      HYPRE_Real   off_data[3] = {-10.0, -10.0, 3.0}, rhs1[1] = {6.0};
      ASSERT_EQ(
         HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, off_ptr, off_cols, off_data),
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
   }

   /* Invalid args, non-monotone indptr, out-of-range cols, INT_MAX overflow, RHS mismatch
    */
   {
      HYPREDRV_t   obj   = create_csr_lib_obj(MPI_COMM_SELF);
      HYPRE_BigInt p1[2] = {0, 1}, pneg[2] = {-1, 0}, cneg[1] = {-1}, coob[1] = {1};
      HYPRE_BigInt pbad[4] = {0, 2, 1, 3}, c3[3] = {0, 1, 2}, pspike[3] = {0, 4, 1},
                   c0[1] = {0};
      HYPRE_Real d3[3] = {1.0, 1.0, 1.0}, d1[1] = {1.0};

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
         ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, too_many - 1, pdummy,
                                                           NULL, NULL) &
                     ERROR_INVALID_VAL);
         ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, pnnz, NULL, NULL) &
                     ERROR_INVALID_VAL);
      }

      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 4, NULL) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 5, 4, d1) &
                  ERROR_INVALID_VAL);
      clear_test_errors();
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, p1, c0, d1), ERROR_NONE);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 1, 1, d1) &
                  ERROR_INVALID_VAL);

      HYPRE_BigInt p10[11], c10[10];
      HYPRE_Real   d10[10], rshort[6] = {0.0};
      for (int i = 0; i < 10; i++)
      {
         p10[i] = i;
         c10[i] = i;
         d10[i] = 1.0;
      }
      p10[10] = 10;
      clear_test_errors();
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 9, p10, c10, d10),
                ERROR_NONE);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 5, rshort) &
                  ERROR_INVALID_VAL);
      clear_test_errors();
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Failed updates preserve owned/borrowed handles & aliases; GPU device path */
   {
      HYPREDRV_t   obj   = create_csr_lib_obj(MPI_COMM_SELF);
      HYPRE_BigInt ptr[] = {0, 1, 2}, bad[] = {0, 2, 1}, cols[] = {0, 1};
      HYPRE_Real   values[] = {2.0, 2.0}, rhs[] = {1.0, 1.0};
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, ptr, cols, values),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, rhs), ERROR_NONE);
      HYPRE_IJMatrix old_matrix = hypredrv_MatrixSlotIJ(&obj->mat_A);
      HYPRE_IJVector old_rhs    = hypredrv_VectorSlotIJ(&obj->vec_b);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)old_rhs),
                ERROR_NONE);

      ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, bad, cols, values) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(hypredrv_MatrixSlotIJ(&obj->mat_A) == old_matrix && obj->mat_A.owned);
      ASSERT_TRUE(hypredrv_MatrixSlotIJ(&obj->mat_M) == old_matrix && !obj->mat_M.owned);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, NULL) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(hypredrv_VectorSlotIJ(&obj->vec_b) == old_rhs && obj->vec_b.owned &&
                  hypredrv_VectorSlotIJ(&obj->vec_xref) == old_rhs);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      HYPRE_Complex *solution = NULL;
      ASSERT_EQ(test_copy_solution_values(obj, &solution), ERROR_NONE);
      ASSERT_EQ_DOUBLE(solution[0], 0.5, 1e-10);
      ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);

      values[0] = values[1] = 4.0;
      rhs[0] = rhs[1] = 2.0;
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, ptr, cols, values),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, rhs), ERROR_NONE);
      ASSERT_NULL(obj->vec_xref.handle);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      ASSERT_EQ(test_copy_solution_values(obj, &solution), ERROR_NONE);
      ASSERT_EQ_DOUBLE(solution[0], 0.5, 1e-10);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      obj                   = create_csr_lib_obj(MPI_COMM_SELF);
      HYPRE_BigInt   col    = 0;
      HYPRE_IJMatrix matrix = create_test_ijmatrix_1x1(2.0);
      HYPRE_IJVector bvec   = create_test_ijvector_1x1(2.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)matrix), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)bvec), ERROR_NONE);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, NULL, NULL, NULL) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 0, NULL) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(hypredrv_MatrixSlotIJ(&obj->mat_A) == matrix && !obj->mat_A.owned);
      ASSERT_TRUE(hypredrv_VectorSlotIJ(&obj->vec_b) == bvec && !obj->vec_b.owned);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      HYPRE_Complex actual = 0.0;
      ASSERT_EQ(HYPRE_IJVectorGetValues(bvec, 1, &col, &actual), 0);
      ASSERT_EQ(actual, (HYPRE_Complex)2.0);
      HYPRE_IJVectorDestroy(bvec);
      HYPRE_IJMatrixDestroy(matrix);

#ifdef HYPRE_USING_GPU
      obj          = create_csr_lib_obj(MPI_COMM_SELF);
      char  yaml[] = "general:\n  statistics: off\n  exec_policy: device\n"
                     "solver: pcg\npreconditioner: amg\n";
      char *argv[] = {yaml};
      ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
      HYPRE_BigInt drows[] = {1, 2, 3}, dcols[] = {-99, 0, 1};
      HYPRE_Real   dvals[] = {-100.0, 2.0, 3.0}, drhs[] = {4.0, 9.0};
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, drows, dcols, dvals),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, drhs), ERROR_NONE);
      HYPRE_IJMatrix dmat   = hypredrv_MatrixSlotIJ(&obj->mat_A);
      HYPRE_IJVector drhs_h = hypredrv_VectorSlotIJ(&obj->vec_b);
      void          *nat_m = NULL, *nat_b = NULL;
      ASSERT_EQ(HYPRE_IJMatrixGetObject(dmat, &nat_m), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(drhs_h, &nat_b), 0);
      ASSERT_EQ(hypre_ParCSRMatrixMemoryLocation((hypre_ParCSRMatrix *)nat_m),
                HYPRE_MEMORY_DEVICE);
      ASSERT_EQ(hypre_ParVectorMemoryLocation((hypre_ParVector *)nat_b),
                HYPRE_MEMORY_DEVICE);
      HYPRE_BigInt bad_dcols[] = {-99, 0, 2};
      ASSERT_TRUE(
         HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, drows, bad_dcols, dvals) &
         ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, NULL) &
                  ERROR_INVALID_VAL);
      ASSERT_PTR_EQ(obj->mat_A.handle, dmat);
      ASSERT_PTR_EQ(obj->vec_b.handle, drhs_h);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      void *nat_sol = NULL;
      ASSERT_EQ(HYPRE_IJVectorGetObject(hypredrv_VectorSlotIJ(&obj->vec_x), &nat_sol), 0);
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
      ASSERT_EQ(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), 0);
      ASSERT_EQ(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), 0);
#endif
   }
   clear_test_errors();
}

/*-----------------------------------------------------------------------------
 * 2. Serial solution/guess/RHS/ref ownership, aliasing, and validation
 *-----------------------------------------------------------------------------*/

static void
test_solution_ownership_aliases_and_validation(void)
{
   /* Failed default solution preserves borrowed buffer; configured vectors require iargs
    */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      HYPRE_IJVector vec = create_const_vector(MPI_COMM_SELF, 0, 2, 7.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)vec), ERROR_NONE);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetSolution(obj, NULL) & ERROR_INVALID_VAL);
      ASSERT_PTR_EQ(obj->vec_x.handle, vec);
      ASSERT_FALSE(obj->vec_x.owned);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(vec), 0);

      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      HYPRE_IJVector rhs = create_const_vector(MPI_COMM_SELF, 0, 2, 3.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)rhs), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)rhs), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)rhs),
                ERROR_NONE);
      HYPRE_IJVector sol = hypredrv_VectorSlotIJ(&obj->vec_x);
      uint32_t (*const setters[])(HYPREDRV_t, HYPRE_Vector) = {
         HYPREDRV_LinearSystemSetRHS, HYPREDRV_LinearSystemSetInitialGuess,
         HYPREDRV_LinearSystemSetReferenceSolution};
      for (size_t i = 0; i < 3; i++)
      {
         ASSERT_TRUE(setters[i](obj, NULL) & ERROR_INVALID_VAL);
         ASSERT_PTR_EQ(obj->vec_b.handle, rhs);
         ASSERT_PTR_EQ(obj->vec_x0.handle, rhs);
         ASSERT_PTR_EQ(obj->vec_xref.handle, rhs);
         ASSERT_PTR_EQ(obj->vec_x.handle, sol);
      }
      ASSERT_EQ_DOUBLE((double)hypredrv_IJVectorData(rhs, HYPRE_MEMORY_HOST)[0], 3.0,
                       0.0);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      /* Supplied guess before parsing */
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      rhs                  = create_const_vector(MPI_COMM_SELF, 0, 2, 2.0);
      HYPRE_IJVector guess = create_const_vector(MPI_COMM_SELF, 0, 2, 3.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)rhs), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)guess),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      HYPRE_Complex *data = NULL;
      ASSERT_EQ(test_copy_solution_values(obj, &data), ERROR_NONE);
      ASSERT_EQ_DOUBLE((double)data[0], 3.0, 0.0);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Failed guess preserves vectors & VectorTags; reference alias survives solution
    * replacement */
   {
      HYPREDRV_t obj = create_solution_obj(MPI_COMM_SELF, 0, 0, 2, 0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      HYPRE_IJVector old_x0 = hypredrv_VectorSlotIJ(&obj->vec_x0),
                     old_x  = hypredrv_VectorSlotIJ(&obj->vec_x);
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
      const int labels[] = {0, 0};
      ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 2, labels), ERROR_NONE);
      obj->iargs->solver.print_level = 3;
      ASSERT_EQ(hypredrv_VectorTagsSet(obj), ERROR_NONE);
      hypredrv_VectorTags *tags = obj->vector_tags;
#endif
      test_scratch_path(obj->iargs->ls.x0_filename, sizeof(obj->iargs->ls.x0_filename),
                        "unavailable-guess");
      ASSERT_TRUE(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL) & ERROR_FILE_NOT_FOUND);
      ASSERT_PTR_EQ(obj->vec_x0.handle, old_x0);
      ASSERT_PTR_EQ(obj->vec_x.handle, old_x);
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
      ASSERT_PTR_EQ(obj->vector_tags, tags);
#endif
      obj->iargs->ls.x0_filename[0] = '\0';
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);

      void *native = NULL;
      ASSERT_EQ(HYPRE_IJVectorGetObject(old_x, &native), 0);
      ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)native, 5.0), 0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)old_x),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, NULL), ERROR_NONE);
      ASSERT_PTR_EQ(obj->vec_xref.handle, old_x);
      ASSERT_EQ_DOUBLE((double)hypredrv_IJVectorData(old_x, HYPRE_MEMORY_HOST)[0], 5.0,
                       0.0);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Previous mode preserves borrowed vectors (host/device); alias ownership transfers */
   {
      const int locations[] = {
         0,
#ifdef HYPRE_USING_GPU
         1,
#endif
      };
      for (size_t p = 0; p < sizeof(locations) / sizeof(locations[0]); p++)
      {
         HYPREDRV_t     obj   = create_solution_obj(MPI_COMM_SELF, locations[p], 0, 2, 1);
         HYPRE_IJVector rhs   = hypredrv_VectorSlotIJ(&obj->vec_b);
         HYPRE_IJVector guess = create_const_vector(MPI_COMM_SELF, 0, 2, 3.0);
         HYPRE_IJVector solution = create_const_vector(MPI_COMM_SELF, 0, 2, 7.0);
         ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)guess),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)solution),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
         HYPRE_Complex *data = NULL;
         ASSERT_EQ(test_copy_solution_values(obj, &data), ERROR_NONE);
         ASSERT_EQ_DOUBLE((double)data[0], 7.0, 0.0);
         ASSERT_EQ_DOUBLE((double)hypredrv_IJVectorData(guess, HYPRE_MEMORY_HOST)[0], 3.0,
                          0.0);
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
         ASSERT_EQ(HYPRE_IJVectorDestroy(rhs), 0);
         ASSERT_EQ(HYPRE_IJVectorDestroy(guess), 0);
         ASSERT_EQ(HYPRE_IJVectorDestroy(solution), 0);
      }

      for (int library = 0; library < 2; library++)
      {
         HYPREDRV_t     obj = create_solution_obj(MPI_COMM_SELF, 0, 0, 2, library);
         HYPRE_IJVector rhs = hypredrv_VectorSlotIJ(&obj->vec_b);
         ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
         HYPRE_IJVector shared = hypredrv_VectorSlotIJ(&obj->vec_x0);
         ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)shared),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)shared),
                   ERROR_NONE);
         ASSERT_TRUE(obj->vec_x.owned && !obj->vec_x0.owned && !obj->vec_xref.owned);
         ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)shared),
                   ERROR_NONE);
         ASSERT_TRUE(obj->vec_x0.owned && !obj->vec_xref.owned);
         ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
         ASSERT_PTR_EQ(obj->vec_xref.handle, shared);
         ASSERT_TRUE(obj->vec_xref.owned);
         ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)obj->vec_b.handle),
                   ERROR_NONE);
         ASSERT_EQ(
            HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)obj->vec_b.handle),
            ERROR_NONE);
         ASSERT_EQ(obj->vec_b.owned, !library);
         ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
         HYPRE_Complex *data = NULL;
         ASSERT_EQ(test_copy_solution_values(obj, &data), ERROR_NONE);
         ASSERT_EQ_DOUBLE((double)data[0], 2.0, 0.0);
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
         if (library) ASSERT_EQ(HYPRE_IJVectorDestroy(rhs), 0);
      }
   }

   /* RHS replacement preserves retained aliases; known borrowed handles keep ownership */
   {
      for (int from_array = 0; from_array < 2; from_array++)
      {
         for (int share_sol = 0; share_sol < 2; share_sol++)
         {
            HYPREDRV_t     obj      = create_solution_obj(MPI_COMM_SELF, 0, 0, 2, 0);
            HYPRE_IJVector original = hypredrv_VectorSlotIJ(&obj->vec_b);
            ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)original),
                      ERROR_NONE);
            ASSERT_EQ(
               HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)original),
               ERROR_NONE);
            if (share_sol)
               ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)original),
                         ERROR_NONE);
            if (from_array)
            {
               HYPRE_BigInt offsets[] = {0, 1, 2}, columns[] = {0, 1};
               HYPRE_Real   diagonal[] = {1.0, 1.0}, rhs[] = {8.0, 8.0};
               ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, offsets,
                                                               columns, diagonal),
                         ERROR_NONE);
               ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 1, rhs),
                         ERROR_NONE);
            }
            else
            {
               HYPRE_IJVector rep = create_const_vector(MPI_COMM_SELF, 0, 2, 8.0);
               ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)rep), ERROR_NONE);
            }
            ASSERT_NULL(obj->vec_xref.handle);
            ASSERT_PTR_EQ(obj->vec_x0.handle, original);
            ASSERT_EQ(obj->vec_x0.owned, !share_sol);
            if (share_sol) ASSERT_TRUE(obj->vec_x.owned);
            ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
            ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
         }
      }

      HYPREDRV_t     obj      = create_solution_obj(MPI_COMM_SELF, 0, 0, 2, 0);
      HYPRE_IJVector borrowed = create_const_vector(MPI_COMM_SELF, 0, 2, 9.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)borrowed),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)borrowed),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)borrowed),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)borrowed), ERROR_NONE);
      ASSERT_FALSE(obj->vec_b.owned || obj->vec_x0.owned || obj->vec_xref.owned);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ_DOUBLE((double)hypredrv_IJVectorData(borrowed, HYPRE_MEMORY_HOST)[0], 9.0,
                       0.0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(borrowed), 0);
   }

   /* Input validation (uninitialized, shifted, multivector) & private error preservation
    */
   {
      HYPREDRV_t obj = create_solution_obj(MPI_COMM_SELF, 0, 0, 2, 0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      HYPRE_IJVector old_x0 = hypredrv_VectorSlotIJ(&obj->vec_x0),
                     old_x  = hypredrv_VectorSlotIJ(&obj->vec_x),
                     old_b  = hypredrv_VectorSlotIJ(&obj->vec_b);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)old_b),
                ERROR_NONE);

      HYPRE_IJVector invalid = NULL;
      ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 1, &invalid), 0);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)invalid) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)invalid) &
                  ERROR_INVALID_VAL);
      ASSERT_EQ(HYPRE_IJVectorSetObjectType(invalid, HYPRE_PARCSR), 0);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)invalid) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)invalid) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)invalid) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)invalid) &
                  ERROR_INVALID_VAL);
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
      ASSERT_EQ(HYPRE_IJVectorSetNumComponents(invalid, 2), 0);
      ASSERT_EQ(HYPRE_IJVectorInitialize_v2(invalid, HYPRE_MEMORY_HOST), 0);
      ASSERT_EQ(HYPRE_IJVectorAssemble(invalid), 0);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)invalid) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)invalid) &
                  ERROR_INVALID_VAL);
#endif
      ASSERT_PTR_EQ(obj->vec_x.handle, old_x);
      ASSERT_PTR_EQ(obj->vec_x0.handle, old_x0);
      ASSERT_PTR_EQ(obj->vec_b.handle, old_b);
      ASSERT_EQ(HYPRE_IJVectorDestroy(invalid), 0);

      HYPRE_IJVector shifted = create_const_vector(MPI_COMM_SELF, 1, 2, 6.0);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)shifted) &
                  ERROR_INVALID_VAL);
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)shifted), ERROR_NONE);
      ASSERT_TRUE(HYPREDRV_LinearSystemResetInitialGuess(obj) & ERROR_INVALID_VAL);
      ASSERT_EQ_DOUBLE((double)hypredrv_IJVectorData(shifted, HYPRE_MEMORY_HOST)[0], 6.0,
                       0.0);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(shifted), 0);

      /* Private solution operations preserve earlier diagnostics */
      obj = create_solution_obj(MPI_COMM_SELF, 0, 0, 2, 0);
      clear_test_errors();
      hypredrv_ErrorCodeSet(ERROR_MISSING_DOFMAP);
      hypredrv_ErrorMsgAdd("Earlier private diagnostic");
      ASSERT_EQ(hypredrv_LinearSystemSetSolution(obj, NULL), ERROR_NONE);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_DOFMAP);
      ASSERT_EQ(hypredrv_LinearSystemSetInitialGuess(obj, GUESS_REPLACE, NULL),
                ERROR_NONE);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_DOFMAP);
      ASSERT_EQ_U32(hypredrv_LinearSystemResetInitialGuess(obj), ERROR_MISSING_DOFMAP);
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
   clear_test_errors();
}

/*-----------------------------------------------------------------------------
 * 3. Serial generated/file guess/RHS/ref storage, Get/Copy values, warm start
 *-----------------------------------------------------------------------------*/

static void
test_solution_generated_file_storage_and_warm_start(void)
{
   const int locations[] = {
      0,
#ifdef HYPRE_USING_GPU
      1,
#endif
   };
   const int modes[] = {0, 1, 3, 4, 99};

   for (size_t p = 0; p < sizeof(locations) / sizeof(locations[0]); p++)
   {
      /* Generated & file initial guesses + shifted/corrupt file rejections */
      HYPREDRV_t obj = create_solution_obj(MPI_COMM_SELF, locations[p], 0, 2, 0);
      for (size_t m = 0; m < sizeof(modes) / sizeof(modes[0]); m++)
      {
         obj->iargs->ls.init_guess_mode = modes[m];
         ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
         void *native = NULL;
         ASSERT_EQ(HYPRE_IJVectorGetObject(hypredrv_VectorSlotIJ(&obj->vec_x0), &native),
                   0);
         ASSERT_EQ(hypre_ParVectorMemoryLocation((hypre_ParVector *)native),
                   locations[p] ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST);
         HYPRE_Complex *data =
            hypredrv_IJVectorData(hypredrv_VectorSlotIJ(&obj->vec_x0), HYPRE_MEMORY_HOST);
         for (int i = 0; i < 2; i++)
         {
            if (modes[m] == 3)
               ASSERT_TRUE(isfinite((double)data[i]) && fabs((double)data[i]) <= 1.0);
            else ASSERT_EQ_DOUBLE((double)data[i], modes[m] == 1 ? 1.0 : 0.0, 0.0);
         }
         ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, NULL), ERROR_NONE);
      }

      HYPRE_IJVector fvec   = create_const_vector(MPI_COMM_SELF, 0, 2, 4.0);
      char          *prefix = obj->iargs->ls.x0_filename;
      test_scratch_path(prefix, sizeof(obj->iargs->ls.x0_filename),
                        locations[p] ? "guess-device" : "guess-host");
      ASSERT_EQ(HYPRE_IJVectorPrint(fvec, prefix), 0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      HYPRE_Complex *data = NULL;
      ASSERT_EQ(test_copy_solution_values(obj, &data), ERROR_NONE);
      ASSERT_EQ_DOUBLE((double)data[0], 4.0, 0.0);
      HYPRE_IJVector saved = hypredrv_VectorSlotIJ(&obj->vec_x0);
      write_shifted_vector_fixture(prefix, 8.0);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL) & ERROR_INVALID_VAL);
      ASSERT_PTR_EQ(obj->vec_x0.handle, saved);
      test_scratch_path(prefix, sizeof(obj->iargs->ls.x0_filename),
                        locations[p] ? "bad-device" : "bad-host");
      char filename[PATH_MAX];
      snprintf(filename, sizeof(filename), "%s.00000.bin", prefix);
      FILE *fp = fopen(filename, "wb");
      ASSERT_NOT_NULL(fp);
      ASSERT_EQ(fclose(fp), 0);
      ASSERT_NE(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      ASSERT_PTR_EQ(obj->vec_x0.handle, saved);
      ASSERT_EQ(HYPRE_IJVectorDestroy(fvec), 0);

      /* Configured RHS & reference storage (generated modes + file + shifted rejection)
       */
      HYPRE_BigInt offsets[] = {0, 1, 2}, columns[] = {0, 1};
      HYPRE_Real   diagonal[] = {2.0, 3.0};
      ASSERT_EQ(
         HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 1, offsets, columns, diagonal),
         ERROR_NONE);
      ASSERT_EQ(
         hypredrv_IJMatrixMigrate(hypredrv_MatrixSlotIJ(&obj->mat_A), HYPRE_MEMORY_HOST),
         0);
      for (size_t m = 0; m < sizeof(modes) / sizeof(modes[0]); m++)
      {
         obj->iargs->ls.rhs_mode = modes[m];
         ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, NULL), ERROR_NONE);
         void *native = NULL;
         ASSERT_EQ(HYPRE_IJVectorGetObject(hypredrv_VectorSlotIJ(&obj->vec_b), &native),
                   0);
         ASSERT_EQ(hypre_ParVectorMemoryLocation((hypre_ParVector *)native),
                   locations[p] ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST);
         data =
            hypredrv_IJVectorData(hypredrv_VectorSlotIJ(&obj->vec_b), HYPRE_MEMORY_HOST);
         HYPRE_Complex *ref =
            modes[m] == 4 ? hypredrv_IJVectorData(hypredrv_VectorSlotIJ(&obj->vec_xref),
                                                  HYPRE_MEMORY_HOST)
                          : NULL;
         for (int i = 0; i < 2; i++)
         {
            if (modes[m] == 4)
               ASSERT_EQ_DOUBLE((double)data[i], (HYPRE_Real)(diagonal[i] * ref[i]), 0.0);
            else if (modes[m] == 3)
               ASSERT_TRUE(isfinite((double)data[i]) && fabs((double)data[i]) <= 1.0);
            else ASSERT_EQ_DOUBLE((double)data[i], modes[m] == 0 ? 0.0 : 1.0, 0.0);
         }
         ASSERT_EQ(HYPRE_IJMatrixGetObject(hypredrv_MatrixSlotIJ(&obj->mat_A), &native),
                   0);
         ASSERT_EQ(hypre_ParCSRMatrixMemoryLocation((hypre_ParCSRMatrix *)native),
                   HYPRE_MEMORY_HOST);
         HYPRE_IJVector saved_ref = hypredrv_VectorSlotIJ(&obj->vec_xref);
         ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, NULL), ERROR_NONE);
         ASSERT_PTR_EQ(obj->vec_xref.handle, saved_ref);
      }

      fvec   = create_const_vector(MPI_COMM_SELF, 0, 2, 8.0);
      prefix = obj->iargs->ls.rhs_filename;
      test_scratch_path(prefix, sizeof(obj->iargs->ls.rhs_filename),
                        locations[p] ? "rhs-device" : "rhs-host");
      ASSERT_EQ(HYPRE_IJVectorPrint(fvec, prefix), 0);
      obj->iargs->ls.rhs_mode = 2;
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, NULL), ERROR_NONE);
      HYPRE_IJVector saved_rhs = hypredrv_VectorSlotIJ(&obj->vec_b);
      write_shifted_vector_fixture(prefix, 3.0);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHS(obj, NULL) & ERROR_INVALID_VAL);
      ASSERT_PTR_EQ(obj->vec_b.handle, saved_rhs);
      ASSERT_EQ(HYPRE_IJVectorPrint(fvec, prefix), 0);
      snprintf(obj->iargs->ls.xref_filename, sizeof(obj->iargs->ls.xref_filename), "%s",
               prefix);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, NULL), ERROR_NONE);
      ASSERT_EQ_DOUBLE((double)hypredrv_IJVectorData(
                          hypredrv_VectorSlotIJ(&obj->vec_xref), HYPRE_MEMORY_HOST)[0],
                       8.0, 0.0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(fvec), 0);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      /* GetSolutionValues & CopySolutionValues preserve storage and validate args */
      const int counts[] = {2, 5, 1};
      obj                = create_solution_obj(MPI_COMM_SELF, locations[p], 0, 2, 1);
      HYPRE_IJVector rhs = hypredrv_VectorSlotIJ(&obj->vec_b), sol = NULL;
      for (size_t c = 0; c < 3; c++)
      {
         HYPRE_IJVector prev = sol;
         sol                 = create_const_vector(MPI_COMM_SELF, 0, counts[c], 7.0);
         ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)sol), ERROR_NONE);
         if (prev) ASSERT_EQ(HYPRE_IJVectorDestroy(prev), 0);
         void *native = NULL;
         ASSERT_EQ(HYPRE_IJVectorGetObject(sol, &native), 0);
         hypre_ParVector     *par         = (hypre_ParVector *)native;
         hypre_Vector        *local       = hypre_ParVectorLocalVector(par);
         HYPRE_Complex       *native_data = hypre_VectorData(local);
         HYPRE_MemoryLocation loc         = hypre_VectorMemoryLocation(local);
         for (int read = 0; read < 2; read++)
         {
            HYPRE_Complex       *ptr = NULL, host[5];
            HYPRE_MemoryLocation rep = HYPRE_MEMORY_UNDEFINED;
            ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionValues(obj, &ptr, &rep),
                      ERROR_NONE);
            ASSERT_PTR_EQ(ptr, native_data);
            ASSERT_EQ(rep, loc);
            ASSERT_EQ(HYPREDRV_LinearSystemCopySolutionValues(obj, counts[c], host),
                      ERROR_NONE);
            for (int i = 0; i < counts[c]; i++)
               ASSERT_EQ_DOUBLE((double)host[i], read ? 11.0 : 7.0, 0.0);
            if (!read)
               ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)par, 11.0), 0);
         }
         HYPRE_Complex host[6] = {0};
         ASSERT_EQ(HYPREDRV_LinearSystemCopySolutionValues(obj, 0, NULL), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemCopySolutionValues(obj, 1, host), ERROR_NONE);
         ASSERT_EQ_DOUBLE((double)host[0], 11.0, 0.0);
         ASSERT_EQ_DOUBLE((double)host[1], 0.0, 0.0);
         ASSERT_EQ_U32(HYPREDRV_LinearSystemCopySolutionValues(obj, counts[c] + 1, host),
                       ERROR_INVALID_VAL);
         ASSERT_EQ_U32(HYPREDRV_LinearSystemCopySolutionValues(obj, -1, host),
                       ERROR_INVALID_VAL);
         ASSERT_EQ_U32(HYPREDRV_LinearSystemCopySolutionValues(obj, 1, NULL),
                       ERROR_INVALID_VAL);
         HYPRE_Complex       *ptr = NULL;
         HYPRE_MemoryLocation rep;
         ASSERT_EQ_U32(HYPREDRV_LinearSystemGetSolutionValues(obj, &ptr, NULL),
                       ERROR_INVALID_VAL);
         ASSERT_EQ_U32(HYPREDRV_LinearSystemGetSolutionValues(obj, NULL, &rep),
                       ERROR_INVALID_VAL);
      }
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(sol), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(rhs), 0);
   }

   /* Warm start with init_guess_mode: previous and ones + handle self-reattachment */
   {
      const int     n      = 32;
      HYPRE_BigInt *indptr = NULL, *cols = NULL;
      HYPRE_Real   *data = NULL, *rhs_1 = NULL;
      build_local_laplacian_csr(n, 0, n - 1, &indptr, &cols, &data, &rhs_1);
      HYPRE_Real *rhs_a1 = (HYPRE_Real *)calloc((size_t)n, sizeof(HYPRE_Real));
      ASSERT_NOT_NULL(rhs_a1);
      rhs_a1[0] = rhs_a1[n - 1] = 1.0;

      const char *prev_yaml =
         "general:\n  statistics: off\n  exec_policy: host\n"
         "linear_system:\n  init_guess_mode: previous\n"
         "solver:\n  gmres:\n    max_iter: 100\n    relative_tol: " WARM_START_RTOL
         "\n    print_level: 0\npreconditioner:\n  amg:\n    print_level: 0\n";
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      char *argv[] = {(char *)prev_yaml};
      ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, n - 1, indptr, cols, data),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, n - 1, rhs_1), ERROR_NONE);
      int iters = -1;
      for (int pass = 0; pass < 3; pass++)
      {
         if (pass == 2)
         {
            HYPRE_Vector x = NULL;
            ASSERT_EQ(HYPREDRV_LinearSystemGetSolution(obj, &x), ERROR_NONE);
            ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, x), ERROR_NONE);
         }
         else
         {
            if (pass == 1)
               ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, n - 1, rhs_1),
                         ERROR_NONE);
            ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
         }
         ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverGetNumIter(obj, &iters), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
         if (pass == 0) ASSERT_GT(iters, 0);
         else ASSERT_EQ(iters, 0);
      }
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      const char *ones_yaml = "general:\n  statistics: off\n  exec_policy: host\n"
                              "linear_system:\n  init_guess_mode: ones\n"
                              "solver:\n  gmres:\n    max_iter: 100\n    relative_tol: "
                              "1.0e-8\n    print_level: 0\n"
                              "preconditioner:\n  amg:\n    print_level: 0\n";
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      char *ones_argv[] = {(char *)ones_yaml};
      ASSERT_EQ(HYPREDRV_InputArgsParse(1, ones_argv, obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, n - 1, indptr, cols, data),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, n - 1, rhs_a1), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      HYPRE_Vector x = NULL, x_after = NULL;
      ASSERT_EQ(HYPREDRV_LinearSystemGetSolution(obj, &x), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, x), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemGetSolution(obj, &x_after), ERROR_NONE);
      ASSERT_PTR_EQ(x_after, x);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverGetNumIter(obj, &iters), ERROR_NONE);
      ASSERT_EQ(iters, 0);
      ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
      double sol_norm = 0.0;
      ASSERT_EQ(HYPREDRV_LinearSystemGetSolutionNorm(obj, "l2", &sol_norm), ERROR_NONE);
      ASSERT_EQ_DOUBLE(sol_norm, sqrt((double)n), 1e-6);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);

      free(indptr);
      free(cols);
      free(data);
      free(rhs_1);
      free(rhs_a1);
   }
   clear_test_errors();
}

/*-----------------------------------------------------------------------------
 * 4. Serial state vectors: storage, rotation, replacement, validation, layouts
 *-----------------------------------------------------------------------------*/

static void
test_state_vectors_serial(void)
{
   /* Correction uses solution storage across host/device combinations */
   const int locations[][2] = {
      {0, 0},
#ifdef HYPRE_USING_GPU
      {1, 0},
      {0, 1},
      {1, 1},
#endif
   };
   for (size_t i = 0; i < sizeof(locations) / sizeof(locations[0]); i++)
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      HYPRE_IJVector state      = create_const_vector(MPI_COMM_SELF, 0, 1, 10.0);
      HYPRE_IJVector other      = create_const_vector(MPI_COMM_SELF, 0, 1, 20.0);
      HYPRE_IJVector correction = create_const_vector(MPI_COMM_SELF, 0, 1, 2.0);
      HYPRE_IJVector states[]   = {state, other};
#ifdef HYPRE_USING_GPU
      if (locations[i][0])
         ASSERT_EQ(hypredrv_IJVectorMigrate(state, HYPRE_MEMORY_DEVICE), 0);
      if (locations[i][1])
         ASSERT_EQ(hypredrv_IJVectorMigrate(correction, HYPRE_MEMORY_DEVICE), 0);
      ASSERT_EQ(hypredrv_IJVectorMigrate(other, HYPRE_MEMORY_DEVICE), 0);
#endif
      ASSERT_EQ(HYPREDRV_StateVectorSet(obj, 2, states), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)correction),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StateVectorApplyCorrection(obj, 0), ERROR_NONE);
      void *ns = NULL, *nc = NULL;
      ASSERT_EQ(HYPRE_IJVectorGetObject(state, &ns), 0);
      ASSERT_EQ(HYPRE_IJVectorGetObject(correction, &nc), 0);
      ASSERT_EQ(hypre_ParVectorMemoryLocation((hypre_ParVector *)ns),
                hypre_ParVectorMemoryLocation((hypre_ParVector *)nc));
      ASSERT_EQ(HYPREDRV_StateVectorCopy(obj, 0, 1), ERROR_NONE);
      HYPRE_Complex *data = NULL;
      ASSERT_EQ(HYPREDRV_StateVectorGetValues(obj, 0, &data), ERROR_NONE);
      ASSERT_EQ_DOUBLE((double)data[0], 12.0, 1e-12);
      ASSERT_EQ(HYPREDRV_StateVectorGetValues(obj, 1, &data), ERROR_NONE);
      ASSERT_EQ_DOUBLE((double)data[0], 12.0, 1e-12);
      ASSERT_EQ(test_copy_solution_values(obj, &data), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StateVectorApplyCorrection(obj, 0), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StateVectorGetValues(obj, 0, &data), ERROR_NONE);
      ASSERT_EQ_DOUBLE((double)data[0], 14.0, 1e-12);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(state), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(other), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(correction), 0);
   }

   /* Data access preserves requested storage (RHS vs StateVector) */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      HYPRE_IJVector vec = create_const_vector(MPI_COMM_SELF, 0, 1, 7.0);
#ifdef HYPRE_USING_GPU
      ASSERT_EQ(hypredrv_IJVectorMigrate(vec, HYPRE_MEMORY_DEVICE), 0);
#endif
      void *object = NULL;
      ASSERT_EQ(HYPRE_IJVectorGetObject(vec, &object), 0);
      hypre_ParVector     *par = (hypre_ParVector *)object;
      HYPRE_MemoryLocation loc = hypre_ParVectorMemoryLocation(par);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)vec), ERROR_NONE);
      HYPRE_Complex *data = NULL, *rhs_data = NULL;
      ASSERT_EQ(HYPREDRV_LinearSystemGetRHSValues(obj, &data), ERROR_NONE);
      ASSERT_PTR_EQ(data, hypre_VectorData(hypre_ParVectorLocalVector(par)));
      ASSERT_EQ(hypre_ParVectorMemoryLocation(par), loc);
      ASSERT_EQ(HYPREDRV_StateVectorSet(obj, 1, &vec), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StateVectorGetValues(obj, 0, &data), ERROR_NONE);
      ASSERT_EQ(hypre_ParVectorMemoryLocation(par), HYPRE_MEMORY_HOST);
      ASSERT_EQ_DOUBLE((double)data[0], 7.0, 0.0);
      ASSERT_EQ(HYPREDRV_LinearSystemGetRHSValues(obj, &rhs_data), ERROR_NONE);
      ASSERT_PTR_EQ(rhs_data, data);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(vec), 0);
   }

   /* Registration, rotation, replacement, uninitialized/incompatible rejections, private
    * diagnostics */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StateVectorUpdateAll(obj), ERROR_NONE);
      HYPRE_Complex *data = NULL;
      ASSERT_EQ_U32(HYPREDRV_StateVectorGetValues(obj, 0, &data), ERROR_INVALID_VAL);

      HYPRE_IJVector a        = create_const_vector(MPI_COMM_SELF, 0, 1, 1.0);
      HYPRE_IJVector b        = create_const_vector(MPI_COMM_SELF, 0, 1, 2.0);
      HYPRE_IJVector c        = create_const_vector(MPI_COMM_SELF, 0, 1, 3.0);
      HYPRE_IJVector states[] = {a, b, c};
      ASSERT_EQ(HYPREDRV_StateVectorSet(obj, 3, states), ERROR_NONE);
      states[0] = c;
      for (int rot = 0; rot < 7; rot++)
      {
         for (int idx = 0; idx < 3; idx++)
         {
            ASSERT_EQ(HYPREDRV_StateVectorGetValues(obj, idx, &data), ERROR_NONE);
            ASSERT_EQ_DOUBLE((double)data[0], (rot + idx) % 3 + 1.0, 0.0);
         }
         ASSERT_EQ(HYPREDRV_StateVectorUpdateAll(obj), ERROR_NONE);
      }
      ASSERT_EQ(HYPREDRV_StateVectorSet(obj, obj->nstates, obj->vec_s), ERROR_NONE);

      HYPRE_IJVector uninit = NULL;
      ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 0, &uninit), 0);
      ASSERT_EQ(HYPRE_IJVectorSetObjectType(uninit, HYPRE_PARCSR), 0);
      HYPRE_IJVector invalid[] = {a, NULL, c};
      ASSERT_EQ_U32(HYPREDRV_StateVectorSet(obj, 3, invalid), ERROR_INVALID_VAL);
      ASSERT_EQ_U32(HYPREDRV_StateVectorSet(obj, 0, states), ERROR_INVALID_VAL);
      ASSERT_EQ_U32(HYPREDRV_StateVectorSet(obj, 3, NULL), ERROR_INVALID_VAL);
      invalid[1] = uninit;
      ASSERT_EQ_U32(HYPREDRV_StateVectorSet(obj, 3, invalid), ERROR_INVALID_VAL);
      ASSERT_EQ_U32(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)uninit),
                    ERROR_INVALID_VAL);
      ASSERT_NULL(obj->vec_x.handle);
      HYPRE_MemoryLocation uloc = HYPRE_MEMORY_UNDEFINED;
      ASSERT_EQ_U32(HYPREDRV_LinearSystemGetSolutionValues(obj, &data, &uloc),
                    ERROR_INVALID_VAL);
      ASSERT_EQ_U32(HYPREDRV_StateVectorApplyCorrection(obj, 0), ERROR_INVALID_VAL);
      ASSERT_EQ_U32(HYPREDRV_StateVectorGetValues(obj, 3, &data), ERROR_INVALID_VAL);
      ASSERT_EQ_U32(HYPREDRV_StateVectorGetValues(obj, 0, NULL), ERROR_INVALID_VAL);
      ASSERT_EQ_U32(HYPREDRV_StateVectorCopy(obj, -1, 0), ERROR_INVALID_VAL);
      ASSERT_EQ(HYPRE_IJVectorDestroy(uninit), 0);

      HYPRE_IJVector rep[] = {c, a};
      ASSERT_EQ(HYPREDRV_StateVectorSet(obj, 2, rep), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StateVectorUpdateAll(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StateVectorCopy(obj, 1, 0), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StateVectorSet(obj, 1, &b), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StateVectorUpdateAll(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_StateVectorCopy(obj, 0, 0), ERROR_NONE);

      /* Incompatible layouts rejected without mutating data */
      HYPRE_IJVector shifted = create_const_vector(MPI_COMM_SELF, 1, 1, 20.0);
      HYPRE_IJVector longer  = create_const_vector(MPI_COMM_SELF, 0, 2, 2.0);
      HYPRE_IJVector mixed[] = {a, shifted, longer};
      ASSERT_EQ(HYPREDRV_StateVectorSet(obj, 3, mixed), ERROR_NONE);
      ASSERT_EQ_U32(HYPREDRV_StateVectorCopy(obj, 0, 1), ERROR_INVALID_VAL);
      ASSERT_EQ_U32(HYPREDRV_StateVectorCopy(obj, 0, 2), ERROR_INVALID_VAL);
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)longer), ERROR_NONE);
      ASSERT_EQ_U32(HYPREDRV_StateVectorApplyCorrection(obj, 0), ERROR_INVALID_VAL);
      ASSERT_EQ(HYPREDRV_StateVectorGetValues(obj, 0, &data), ERROR_NONE);
      ASSERT_EQ_DOUBLE((double)data[0], 3.0, 0.0);

      /* Private operations preserve diagnostics */
      HYPRE_IJVector corr   = create_const_vector(MPI_COMM_SELF, 0, 1, 3.0);
      HYPRE_IJVector pair[] = {a, b};
      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)corr), ERROR_NONE);
      clear_test_errors();
      hypredrv_ErrorCodeSet(ERROR_MISSING_DOFMAP);
      ASSERT_EQ_U32(hypredrv_ObjectSetStateVectors(obj, 2, pair), ERROR_MISSING_DOFMAP);
      ASSERT_EQ_U32(hypredrv_ObjectCopyStateVectors(obj, 1, 0), ERROR_MISSING_DOFMAP);
      ASSERT_EQ_U32(hypredrv_ObjectApplyStateCorrection(obj, 0), ERROR_MISSING_DOFMAP);
      ASSERT_EQ_DOUBLE((double)hypredrv_IJVectorData(a, HYPRE_MEMORY_HOST)[0], 5.0, 0.0);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_DOFMAP);

      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(corr), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(shifted), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(longer), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(a), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(b), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(c), 0);
   }
   clear_test_errors();
}

/*-----------------------------------------------------------------------------
 * 5. Serial nullspace & near-nullspace: validation, storage, copy, projection
 *-----------------------------------------------------------------------------*/

static void
test_nullspace_serial(void)
{
   /* Failed replacements preserve existing modes; extreme scaling; private error
    * preservation */
   {
      HYPREDRV_t    obj     = create_mode_object(MPI_COMM_SELF, 0, 7, 2);
      HYPRE_Complex modes[] = {1.0, 2.0, 2.0, 4.0};
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                   obj, HYPREDRV_AUX_VEC_NULLSPACE, 2, 1, modes),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                   obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 2, 1, modes),
                ERROR_NONE);
      HYPRE_IJVector exact = obj->vec_ns, near_m = hypredrv_VectorSlotIJ(&obj->vec_nn);
      uint64_t gen = hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.rbm_input_generation;

      HYPRE_Complex zero[] = {0.0, 0.0}, invalid[] = {NAN, 1.0};
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NULLSPACE, 2, 1, NULL) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NULLSPACE, 2, 2, modes) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 1, 1, modes) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 2, -1, modes) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(
         HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, "bad_key", 2, 1, modes) &
         ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NULLSPACE, -1, 1, modes) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NULLSPACE, 2, 1, zero) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NULLSPACE, 2, 1, invalid) &
                  ERROR_INVALID_VAL);
      invalid[0] = INFINITY;
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 2, 1, invalid) &
                  ERROR_INVALID_VAL);
      ASSERT_PTR_EQ(obj->vec_ns, exact);
      ASSERT_PTR_EQ(obj->vec_nn.handle, near_m);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.rbm_input_generation,
                gen);

      HYPRE_Complex *orth = hypredrv_IJVectorData(exact, HYPRE_MEMORY_HOST);
      ASSERT_EQ_DOUBLE((double)orth[0], 1.0 / sqrt(5.0), TEST_REAL_TOL);
      ASSERT_EQ_DOUBLE((double)orth[1], 2.0 / sqrt(5.0), TEST_REAL_TOL);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                   obj, HYPREDRV_AUX_VEC_NULLSPACE, 2, 1, orth),
                ERROR_NONE);
      HYPRE_Complex *existing = hypredrv_IJVectorData(near_m, HYPRE_MEMORY_HOST);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                   obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 2, 1, existing),
                ERROR_NONE);
      existing =
         hypredrv_IJVectorData(hypredrv_VectorSlotIJ(&obj->vec_nn), HYPRE_MEMORY_HOST);
      ASSERT_EQ_DOUBLE((double)existing[0], 1.0, 0.0);
      ASSERT_EQ_DOUBLE((double)existing[1], 2.0, 0.0);

      const HYPRE_Complex scales[] = {1e-30, 1e30};
      for (size_t i = 0; i < 2; i++)
      {
         HYPRE_Complex scaled[] = {scales[i], 3 * scales[i]};
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                      obj, HYPREDRV_AUX_VEC_NULLSPACE, 2, 1, scaled),
                   ERROR_NONE);
         orth = hypredrv_IJVectorData(obj->vec_ns, HYPRE_MEMORY_HOST);
         ASSERT_EQ_DOUBLE(orth[1], 3.0 / sqrt(10.0), TEST_REAL_TOL);
      }

      clear_test_errors();
      hypredrv_ErrorCodeSet(ERROR_MISSING_DOFMAP);
      ASSERT_EQ(hypredrv_LinearSystemSetNullSpaceModes(obj, true, 2, 1, modes),
                ERROR_NONE);
      ASSERT_EQ(hypredrv_LinearSystemSetNullSpaceModes(obj, false, 2, 1, modes),
                ERROR_NONE);
      ASSERT_EQ(hypredrv_LinearSystemSetNullSpaceModes(obj, true, 0, 0, NULL),
                ERROR_NONE);
      ASSERT_EQ(hypredrv_LinearSystemSetNullSpaceModes(obj, false, 0, 0, NULL),
                ERROR_NONE);
      ASSERT_NULL(obj->vec_nn.handle);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_DOFMAP);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Storage, deep copy, multi-component projection, complex Hermitian projection */
   {
      const int locations[] = {
         0,
#ifdef HYPRE_USING_GPU
         1,
#endif
      };
      for (size_t p = 0; p < sizeof(locations) / sizeof(locations[0]); p++)
      {
         HYPREDRV_t    obj        = create_mode_object(MPI_COMM_SELF, locations[p], 0, 2);
         HYPRE_Complex modes[]    = {1.0, 2.0, 3.0, 1.0};
         int           components = 1;
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
         components = 2;
#endif
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                      obj, HYPREDRV_AUX_VEC_NULLSPACE, 2, components, modes),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                      obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 2, components, modes),
                   ERROR_NONE);
         void *native = NULL;
         ASSERT_EQ(HYPRE_IJVectorGetObject(hypredrv_VectorSlotIJ(&obj->vec_nn), &native),
                   0);
         ASSERT_EQ(hypre_ParVectorMemoryLocation((hypre_ParVector *)native),
                   locations[p] ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST);
         ASSERT_EQ(HYPRE_IJVectorGetObject(obj->vec_ns, &native), 0);
         ASSERT_EQ(hypre_ParVectorMemoryLocation((hypre_ParVector *)native),
                   HYPRE_MEMORY_HOST);
         modes[0] = 99.0;
         HYPRE_Complex *copied =
            hypredrv_IJVectorData(hypredrv_VectorSlotIJ(&obj->vec_nn), HYPRE_MEMORY_HOST);
         ASSERT_EQ_DOUBLE((double)copied[0], 1.0, 0.0);
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
         ASSERT_EQ(HYPRE_IJVectorSetComponent(hypredrv_VectorSlotIJ(&obj->vec_nn), 1), 0);
         HYPRE_Complex actual[2];
         ASSERT_EQ(
            HYPRE_IJVectorGetValues(hypredrv_VectorSlotIJ(&obj->vec_nn), 2, NULL, actual),
            0);
         ASSERT_EQ_DOUBLE((double)actual[0], 3.0, 0.0);
         ASSERT_EQ_DOUBLE((double)actual[1], 1.0, 0.0);
#endif

         HYPRE_IJVector vector = create_const_vector(MPI_COMM_SELF, 0, 2, 3.0);
#ifdef HYPRE_USING_GPU
         if (locations[p])
            ASSERT_EQ(hypredrv_IJVectorMigrate(vector, HYPRE_MEMORY_DEVICE), 0);
#endif
         hypredrv_LinearSystemProjectOutNullSpace(obj->vec_ns, components, vector);
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         HYPRE_Complex *projected = hypredrv_IJVectorData(vector, HYPRE_MEMORY_HOST);
         ASSERT_EQ_DOUBLE((double)(projected[0] + 2.0 * projected[1]), 0.0,
                          TEST_REAL_TOL);
         if (components == 2)
            ASSERT_EQ_DOUBLE((double)(3.0 * projected[0] + projected[1]), 0.0,
                             TEST_REAL_TOL);
#ifdef HYPRE_COMPLEX
         const HYPRE_Complex complex_mode[] = {I, 1.0};
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                      obj, HYPREDRV_AUX_VEC_NULLSPACE, 2, 1, complex_mode),
                   ERROR_NONE);
         ASSERT_EQ(HYPRE_IJVectorGetObject(vector, &native), 0);
         ASSERT_EQ(HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)native, 1.0), 0);
         hypredrv_LinearSystemProjectOutNullSpace(obj->vec_ns, 1, vector);
         projected = hypredrv_IJVectorData(vector, HYPRE_MEMORY_HOST);
         ASSERT_EQ_DOUBLE(cabs(projected[0] - (0.5 - 0.5 * I)), 0.0, TEST_REAL_TOL);
         ASSERT_EQ_DOUBLE(cabs(projected[1] - (0.5 + 0.5 * I)), 0.0, TEST_REAL_TOL);
         double norm;
         hypredrv_LinearSystemComputeVectorNorm(vector, "L1", &norm);
         ASSERT_EQ_DOUBLE(norm, sqrt(2.0), TEST_REAL_TOL);
         hypredrv_LinearSystemComputeVectorNorm(vector, "Linf", &norm);
         ASSERT_EQ_DOUBLE(norm, sqrt(0.5), TEST_REAL_TOL);
#endif
         ASSERT_EQ(HYPRE_IJVectorDestroy(vector), 0);

         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                      obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 2, 1, NULL),
                   ERROR_NONE);
         ASSERT_EQ_DOUBLE((double)hypredrv_IJVectorData(
                             hypredrv_VectorSlotIJ(&obj->vec_nn), HYPRE_MEMORY_HOST)[0],
                          0.0, 0.0);
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                      obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, 2, 2, modes),
                   ERROR_NONE);
         ASSERT_EQ_DOUBLE((double)hypredrv_IJVectorData(
                             hypredrv_VectorSlotIJ(&obj->vec_nn), HYPRE_MEMORY_HOST)[0],
                          3.0, 0.0);
#endif
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                      obj, HYPREDRV_AUX_VEC_NULLSPACE, 0, 0, NULL),
                   ERROR_NONE);
         ASSERT_NULL(obj->vec_ns);
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      }
   }
   clear_test_errors();
}

/*-----------------------------------------------------------------------------
 * 6. Serial auxiliary operators: invalidation, validation, aliases, ownership
 *-----------------------------------------------------------------------------*/

/* AMS and ADS as the solver keep the matrix of their setup: an apply after another one
 * is attached asks for a new setup. */
static void
test_aux_solver_replaced_matrix(void)
{
   const char *methods[]    = {"ams", "ads"};
   const char *precisions[] = {"",
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
                               /* a new setup converts the operators again */
                               "\n    precision: single", "\n    precision: longdouble"
#endif
   };
   for (size_t c = 0; c < 2 * sizeof(precisions) / sizeof(precisions[0]); c++)
   {
      const char *method = methods[c % 2], *precision = precisions[c / 2];
      HYPREDRV_t  obj = create_operator_object(MPI_COMM_SELF, method, 0);
      char        yaml[128];
      snprintf(yaml, sizeof(yaml),
               "general:\n  statistics: off\n  exec_policy: host\nsolver:%s%s%s%s\n",
               precision[0] ? "\n  " : " ", method, precision[0] ? ":" : "", precision);
      char *argv[] = {yaml};
      ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
      /* Zero operators give the l1 smoothers of GPU builds a zero diagonal. */
      HYPRE_IJMatrix mat_G = create_diag_matrix(MPI_COMM_SELF, 0, 1, 1.0);
      HYPRE_IJMatrix mat_C = create_diag_matrix(MPI_COMM_SELF, 0, 1, 1.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT,
                                                  (HYPRE_Matrix)mat_G),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_CURL,
                                                  (HYPRE_Matrix)mat_C),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);

      HYPRE_IJMatrix next = create_diag_matrix(MPI_COMM_SELF, 0, 1, 4.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)next), ERROR_NONE);
      ASSERT_TRUE(HYPREDRV_LinearSolverApply(obj) & ERROR_INVALID_SOLVER);
      clear_test_errors();
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
      ASSERT_EQ(obj->precon->copies.G != NULL, precision[0] != '\0');
#endif
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
}

static void
test_aux_operators_serial(void)
{
   /* Changed operators selectively invalidate matching precon/solver consumers */
   const char *methods[] = {"ams", "ads", "amg", "mgr"};
   for (size_t m = 0; m < 4; m++)
   {
      for (int which = 0; which < 4; which++)
      {
         HYPREDRV_t obj = create_operator_object(MPI_COMM_SELF, methods[m], 0);
         ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
         HYPRE_Precon     precon = obj->precon;
         hypredrv_Solver *solver = obj->solver;
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj,
                                                     HYPREDRV_AUX_MAT_DISCRETE_GRADIENT,
                                                     (HYPRE_Matrix)obj->mat_G.handle),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_CURL,
                                                     (HYPRE_Matrix)obj->mat_C.handle),
                   ERROR_NONE);
         ASSERT_EQ(
            HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                              (HYPRE_Vector)obj->vec_coord[0].handle),
            ERROR_NONE);
         ASSERT_EQ(
            HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Y,
                                              (HYPRE_Vector)obj->vec_coord[1].handle),
            ERROR_NONE);
         ASSERT_EQ(
            HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Z,
                                              (HYPRE_Vector)obj->vec_coord[2].handle),
            ERROR_NONE);
         ASSERT_EQ(
            HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR, NULL),
            ERROR_NONE);
         ASSERT_PTR_EQ(obj->precon, precon);
         ASSERT_PTR_EQ(obj->solver, solver);

         if (which == 0)
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(
                         obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT,
                         (HYPRE_Matrix)create_test_ijmatrix_1x1(0.0)),
                      ERROR_NONE);
         else if (which == 1)
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(
                         obj, HYPREDRV_AUX_MAT_DISCRETE_CURL,
                         (HYPRE_Matrix)create_test_ijmatrix_1x1(0.0)),
                      ERROR_NONE);
         else if (which == 2)
         {
            HYPRE_IJVector rep = create_test_ijvector_1x1(2.0);
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                                        (HYPRE_Vector)rep),
                      ERROR_NONE);
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Y,
                                                        (HYPRE_Vector)rep),
                      ERROR_NONE);
            ASSERT_EQ(
               HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Z, NULL),
               ERROR_NONE);
         }
         else
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(
                         obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                         (HYPRE_Matrix)create_test_ijmatrix_1x1(1.0)),
                      ERROR_NONE);

         if ((m == 0 && (which == 0 || which == 2)) || (m == 1 && which < 3) ||
             (m == 3 && which == 3))
         {
            ASSERT_NULL(obj->precon);
            ASSERT_NULL(obj->solver);
         }
         else
         {
            ASSERT_PTR_EQ(obj->precon, precon);
            ASSERT_PTR_EQ(obj->solver, solver);
         }
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      }
   }

   /* Invalid replacements preserve registered handles & consumers */
   {
      HYPREDRV_t obj = create_operator_object(MPI_COMM_SELF, "ads", 0);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      HYPRE_Precon     precon   = obj->precon;
      hypredrv_Solver *solver   = obj->solver;
      HYPRE_IJMatrix   gradient = hypredrv_MatrixSlotIJ(&obj->mat_G),
                     system     = hypredrv_MatrixSlotIJ(&obj->mat_A);
      HYPRE_IJVector coords     = hypredrv_VectorSlotIJ(&obj->vec_coord[0]);

      HYPRE_IJMatrix matrix = NULL;
      ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, 0, 0, 0, &matrix), 0);
      ASSERT_EQ(HYPRE_IJMatrixSetObjectType(matrix, HYPRE_PARCSR), 0);
      for (int initialized = 0; initialized < 2; initialized++)
      {
         if (initialized)
            ASSERT_EQ(HYPRE_IJMatrixInitialize_v2(matrix, HYPRE_MEMORY_HOST), 0);
         ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxMatrix(
                        obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT, (HYPRE_Matrix)matrix) &
                     ERROR_INVALID_VAL);
         ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxMatrix(
                        obj, HYPREDRV_AUX_MAT_DISCRETE_CURL, (HYPRE_Matrix)matrix) &
                     ERROR_INVALID_VAL);
         ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                                                       (HYPRE_Matrix)matrix) &
                     ERROR_INVALID_VAL);
         ASSERT_TRUE(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)matrix) &
                     ERROR_INVALID_VAL);
         ASSERT_TRUE(HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)matrix) &
                     ERROR_INVALID_VAL);
         ASSERT_PTR_EQ(obj->mat_G.handle, gradient);
         ASSERT_PTR_EQ(obj->mat_A.handle, system);
      }
      HYPRE_IJVector vec = NULL;
      ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 0, &vec), 0);
      ASSERT_EQ(HYPRE_IJVectorSetObjectType(vec, HYPRE_PARCSR), 0);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                                    (HYPRE_Vector)vec) &
                  ERROR_INVALID_VAL);
      ASSERT_EQ(HYPRE_IJVectorDestroy(vec), 0);
      vec = create_test_ijvector_2x1(2.0, 3.0);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Y,
                                                    (HYPRE_Vector)vec) &
                  ERROR_INVALID_VAL);
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
      HYPRE_IJVector mv = NULL;
      ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, 0, &mv), 0);
      ASSERT_EQ(HYPRE_IJVectorSetObjectType(mv, HYPRE_PARCSR), 0);
      ASSERT_EQ(HYPRE_IJVectorSetNumComponents(mv, 2), 0);
      ASSERT_EQ(HYPRE_IJVectorInitialize_v2(mv, HYPRE_MEMORY_HOST), 0);
      ASSERT_EQ(HYPRE_IJVectorAssemble(mv), 0);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                                    (HYPRE_Vector)mv) &
                  ERROR_INVALID_VAL);
      ASSERT_EQ(HYPRE_IJVectorDestroy(mv), 0);
#endif
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxMatrix(obj, "coarse_schur:-1", NULL) &
                  ERROR_INVALID_VAL);
      ASSERT_PTR_EQ(obj->precon, precon);
      ASSERT_PTR_EQ(obj->solver, solver);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(matrix), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(vec), 0);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Coordinate/matrix alias ownership transfers, borrowed coordinates, private error
    * preservation */
   {
      for (int cf = 0; cf < 2; cf++)
      {
         HYPREDRV_t obj = NULL;
         ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
         HYPRE_IJVector shared = create_test_ijvector_1x1(4.0);
         if (cf)
         {
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                                        (HYPRE_Vector)shared),
                      ERROR_NONE);
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Y,
                                                        (HYPRE_Vector)shared),
                      ERROR_NONE);
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Z,
                                                        (HYPRE_Vector)shared),
                      ERROR_NONE);
         }
         ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)shared), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)shared),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)shared),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)shared),
                   ERROR_NONE);
         if (!cf)
         {
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                                        (HYPRE_Vector)shared),
                      ERROR_NONE);
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Y,
                                                        (HYPRE_Vector)shared),
                      ERROR_NONE);
            ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Z,
                                                        (HYPRE_Vector)shared),
                      ERROR_NONE);
         }
         char *argv[] = {"general:\n  statistics: off\n  exec_policy: host\n"
                         "solver: gmres\npreconditioner: amg\n"};
         ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(
                      obj, (HYPRE_Matrix)create_test_ijmatrix_1x1(2.0)),
                   ERROR_NONE);
         HYPRE_Real rhs[] = {8.0};
         ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, 0, rhs), ERROR_NONE);
         ASSERT_EQ(
            HYPREDRV_LinearSystemSetInitialGuess(obj, (HYPRE_Vector)obj->vec_b.handle),
            ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(
                      obj, (HYPRE_Vector)obj->vec_b.handle),
                   ERROR_NONE);
         ASSERT_PTR_EQ(obj->vec_coord[0].handle, shared);
         ASSERT_TRUE(obj->vec_coord[0].owned);

         HYPRE_IJVector second = create_test_ijvector_1x1(6.0);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                                     (HYPRE_Vector)second),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Y,
                                                     (HYPRE_Vector)shared),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Z,
                                                     (HYPRE_Vector)shared),
                   ERROR_NONE);
         ASSERT_TRUE(obj->vec_coord[0].owned && obj->vec_coord[1].owned &&
                     !obj->vec_coord[2].owned);
         ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)shared), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X, NULL),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Y, NULL),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Z, NULL),
                   ERROR_NONE);
         ASSERT_PTR_EQ(obj->vec_b.handle, shared);
         ASSERT_TRUE(obj->vec_b.owned);
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      }

      for (int library = 0; library < 2; library++)
      {
         HYPREDRV_t obj = NULL;
         ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
         if (library) ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
         HYPRE_IJVector shared = create_test_ijvector_1x1(9.0);
         ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)shared),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                                     (HYPRE_Vector)shared),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Y, NULL),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Z,
                                                     (HYPRE_Vector)shared),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)shared), ERROR_NONE);
         ASSERT_FALSE(obj->vec_b.owned || obj->vec_x.owned || obj->vec_coord[0].owned ||
                      obj->vec_coord[2].owned);
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
         ASSERT_EQ_DOUBLE(get_test_ijvector_1x1(shared), 9.0, 0.0);
         ASSERT_EQ(HYPRE_IJVectorDestroy(shared), 0);
      }

      for (int sf = 0; sf < 2; sf++)
      {
         HYPREDRV_t obj = NULL;
         ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
         HYPRE_IJMatrix shared = create_test_ijmatrix_1x1(3.0);
         if (sf)
            ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)shared),
                      ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(
                      obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT, (HYPRE_Matrix)shared),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_CURL,
                                                     (HYPRE_Matrix)shared),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                                                     (HYPRE_Matrix)shared),
                   ERROR_NONE);
         if (!sf)
            ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)shared),
                      ERROR_NONE);
         ASSERT_TRUE(obj->mat_A.owned && !obj->mat_M.owned && !obj->mat_G.owned &&
                     !obj->mat_C.owned && !obj->mat_coarse_schur[0].owned);
         char *argv[] = {"general:\n  statistics: off\n  exec_policy: host\n"
                         "solver: gmres\npreconditioner: amg\n"};
         ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
         HYPRE_BigInt offsets[] = {0, 1}, columns[] = {0};
         HYPRE_Real   values[] = {5.0};
         ASSERT_EQ(
            HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, 0, offsets, columns, values),
            ERROR_NONE);
         ASSERT_TRUE(obj->mat_G.owned);
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(
                      obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT, NULL),
                   ERROR_NONE);
         ASSERT_TRUE(obj->mat_C.owned);
         ASSERT_EQ(HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)shared),
                   ERROR_NONE);
         ASSERT_TRUE(obj->mat_M.owned && !obj->mat_C.owned);
         ASSERT_EQ(
            HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_CURL, NULL),
            ERROR_NONE);
         ASSERT_EQ(
            HYPREDRV_LinearSystemSetPrecMatrix(obj, (HYPRE_Matrix)obj->mat_A.handle),
            ERROR_NONE);
         ASSERT_TRUE(obj->mat_coarse_schur[0].owned);
         ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxMatrix(obj, "coarse_schur:1",
                                                       (HYPRE_Matrix)shared) &
                     ERROR_INVALID_VAL);
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      }

      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
      HYPRE_IJMatrix shared = create_test_ijmatrix_1x1(7.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)shared), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT,
                                                  (HYPRE_Matrix)shared),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_CURL,
                                                  (HYPRE_Matrix)shared),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                                                  (HYPRE_Matrix)shared),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ_DOUBLE(get_test_ijmatrix_1x1(shared), 7.0, 0.0);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(shared), 0);

      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_SELF, &obj), ERROR_NONE);
      HYPRE_IJMatrix mat = create_test_ijmatrix_1x1(2.0);
      HYPRE_IJVector vec = create_test_ijvector_1x1(3.0);
      clear_test_errors();
      hypredrv_ErrorCodeSet(ERROR_MISSING_DOFMAP);
      ASSERT_EQ(hypredrv_PreconSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT, mat),
                ERROR_NONE);
      ASSERT_EQ(hypredrv_PreconSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_CURL, mat),
                ERROR_NONE);
      ASSERT_EQ(hypredrv_PreconSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X, vec),
                ERROR_NONE);
      ASSERT_EQ(hypredrv_PreconSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Y, vec),
                ERROR_NONE);
      ASSERT_EQ(hypredrv_PreconSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Z, vec),
                ERROR_NONE);
      ASSERT_EQ(hypredrv_PreconSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR, mat),
                ERROR_NONE);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_DOFMAP);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
   clear_test_errors();
}

/*-----------------------------------------------------------------------------
 * 7. Serial dofmap: consumer invalidation, rejected inputs, ASCII/binary file
 *-----------------------------------------------------------------------------*/

static void
test_dofmap_serial(void)
{
   /* Changed labels invalidate MGR and multi-DOF AMG, keep scalar AMG */
   const char *methods[]   = {("  mgr:\n    level:\n      0:\n        f_dofs: [0]\n"
                               "    coarsest_level: amg"),
                              "  amg:\n    coarsening:\n      num_functions: 2",
                              "  amg: {}"};
   const int   locations[] = {
      0,
#ifdef HYPRE_USING_GPU
      1,
#endif
   };
   for (size_t p = 0; p < sizeof(locations) / sizeof(locations[0]); p++)
   {
      for (size_t m = 0; m < 3; m++)
      {
         HYPREDRV_t   obj = create_dofmap_object(MPI_COMM_SELF, methods[m], locations[p]);
         HYPRE_Precon precon     = obj->precon;
         hypredrv_Solver *solver = obj->solver;
         ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 2, obj->dofmap->data), ERROR_NONE);
         ASSERT_PTR_EQ(obj->precon, precon);
         ASSERT_PTR_EQ(obj->solver, solver);
         int changed[] = {1, 0};
         ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 2, changed), ERROR_NONE);
         if (m < 2)
         {
            ASSERT_NULL(obj->precon);
            ASSERT_NULL(obj->solver);
            ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
            ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
         }
         else
         {
            ASSERT_PTR_EQ(obj->precon, precon);
            ASSERT_PTR_EQ(obj->solver, solver);
         }
         ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
         HYPRE_Complex *solution = NULL;
         ASSERT_EQ(test_copy_solution_values(obj, &solution), ERROR_NONE);
         ASSERT_EQ_DOUBLE((double)solution[0], 2.0, 1.e-10);
         ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      }
   }

   /* Rejected inputs + file replacement (truncated ASCII, valid ASCII, binary, empty
    * reset) */
   {
      HYPREDRV_t obj = create_dofmap_object(
         MPI_COMM_SELF,
         "  mgr:\n    level:\n      0:\n        f_dofs: [0]\n    coarsest_level: amg", 0);
      IntArray        *map    = obj->dofmap;
      HYPRE_Precon     precon = obj->precon;
      hypredrv_Solver *solver = obj->solver;
      uint64_t gen = hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.rbm_input_generation;
      ASSERT_TRUE(HYPREDRV_LinearSystemSetDofmap(obj, 1, NULL) & ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetDofmap(obj, -1, map->data) & ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetInterleavedDofmap(obj, INT_MAX, 2) &
                  ERROR_OUT_OF_BOUNDS);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetContiguousDofmap(obj, -1, 2) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetContiguousDofmap(obj, 2, -1) &
                  ERROR_INVALID_VAL);
      clear_test_errors();
      hypredrv_ErrorCodeSet(ERROR_MISSING_DOFMAP);
      ASSERT_EQ_U32(
         hypredrv_LinearSystemSetDofmap(obj, DOFMAP_FROM_ARRAY, 2, 0, map->data),
         ERROR_MISSING_DOFMAP);
      ASSERT_PTR_EQ(obj->dofmap, map);
      ASSERT_EQ(hypredrv_InputArgsActivePrecon(obj->iargs)->mgr.rbm_input_generation,
                gen);
      ASSERT_PTR_EQ(obj->precon, precon);
      ASSERT_PTR_EQ(obj->solver, solver);
      clear_test_errors();

      char prefix[MAX_FILENAME_LENGTH], filename[MAX_FILENAME_LENGTH + 16];
      test_scratch_path(prefix, sizeof(prefix), "dofmap");
      snprintf(obj->iargs->ls.dofmap_filename, sizeof(obj->iargs->ls.dofmap_filename),
               "%s", prefix);
      snprintf(filename, sizeof(filename), "%s.00000", prefix);
      FILE *fp = fopen(filename, "w");
      ASSERT_NOT_NULL(fp);
      ASSERT_GT(fprintf(fp, "2\n1\n"), 0);
      ASSERT_EQ(fclose(fp), 0);
      ASSERT_TRUE(HYPREDRV_LinearSystemReadDofmap(obj) & ERROR_FILE_UNEXPECTED_ENTRY);
      ASSERT_PTR_EQ(obj->dofmap, map);

      fp = fopen(filename, "w");
      ASSERT_NOT_NULL(fp);
      ASSERT_GT(fprintf(fp, "2\n1\n0\n"), 0);
      ASSERT_EQ(fclose(fp), 0);
      ASSERT_EQ(HYPREDRV_LinearSystemReadDofmap(obj), ERROR_NONE);
      ASSERT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      precon = obj->precon;
      solver = obj->solver;

      test_scratch_path(prefix, sizeof(prefix), "dofmap-binary");
      snprintf(filename, sizeof(filename), "%s.00000.bin", prefix);
      fp = fopen(filename, "wb");
      ASSERT_NOT_NULL(fp);
      size_t count    = 2;
      int    labels[] = {1, 0};
      ASSERT_EQ_SIZE(fwrite(&count, sizeof(count), 1, fp), 1);
      ASSERT_EQ_SIZE(fwrite(labels, sizeof(int), 2, fp), 2);
      ASSERT_EQ(fclose(fp), 0);
      snprintf(obj->iargs->ls.dofmap_filename, sizeof(obj->iargs->ls.dofmap_filename),
               "%s", prefix);
      ASSERT_EQ(HYPREDRV_LinearSystemReadDofmap(obj), ERROR_NONE);
      ASSERT_PTR_EQ(obj->precon, precon);
      ASSERT_PTR_EQ(obj->solver, solver);

      obj->iargs->ls.dofmap_filename[0] = '\0';
      ASSERT_EQ(HYPREDRV_LinearSystemReadDofmap(obj), ERROR_NONE);
      ASSERT_EQ_SIZE(obj->dofmap->size, 0);
      ASSERT_NULL(obj->precon);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
   clear_test_errors();
}

/*-----------------------------------------------------------------------------
 * 8. MPI CSR: collective validation, empty/nonempty ranks, distributed solve
 *-----------------------------------------------------------------------------*/

static void
assert_collective_invalid_input(uint32_t code)
{
   uint32_t low = 0, high = 0;
   MPI_Allreduce(&code, &low, 1, MPI_UINT32_T, MPI_MIN, MPI_COMM_WORLD);
   MPI_Allreduce(&code, &high, 1, MPI_UINT32_T, MPI_MAX, MPI_COMM_WORLD);
   ASSERT_EQ_U32(low, high);
   ASSERT_TRUE(code & ERROR_INVALID_VAL);
   clear_test_errors();
}

static void
test_csr_mpi_collective_and_solve(void)
{
   int rank = 0, size = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   if (size < 2) return;

   /* Rank-local CSR/array errors synchronize across ranks and preserve existing handles
    */
   {
      HYPREDRV_t   obj    = create_csr_lib_obj(MPI_COMM_WORLD);
      HYPRE_BigInt first  = 2 * (HYPRE_BigInt)rank;
      HYPRE_BigInt good[] = {0, 1, 2}, bad[] = {0, 2, 1}, cols[] = {first, first + 1};
      HYPRE_Real   values[] = {2.0, 2.0};

      for (int f = 0; f < 4; f++)
      {
         const HYPRE_BigInt *ptr   = rank == 0 ? (f == 0   ? NULL
                                                  : f == 1 ? bad
                                                           : good)
                                               : good;
         HYPRE_BigInt        lower = first, upper = first + 1;
         if (rank == 0 && f == 3)
         {
            upper =
               (HYPRE_BigInt)((UINTMAX_C(1) << (sizeof(HYPRE_BigInt) * CHAR_BIT - 1)) -
                              1);
            lower = -upper;
         }
         assert_collective_invalid_input(HYPREDRV_LinearSystemSetMatrixFromCSR(
            obj, lower, upper, ptr, cols, rank == 0 && f == 2 ? NULL : values));
         ASSERT_NULL(obj->mat_A.handle);
      }

      ASSERT_EQ(
         HYPREDRV_LinearSystemSetMatrixFromCSR(obj, first, first + 1, good, cols, values),
         ERROR_NONE);
      HYPRE_Matrix old_matrix = NULL, cur_matrix = NULL;
      HYPRE_Vector old_rhs = NULL, cur_rhs = NULL;
      ASSERT_EQ(HYPREDRV_LinearSystemGetMatrix(obj, &old_matrix), ERROR_NONE);

      for (int shift = -1; shift <= 1; shift += 2)
      {
         HYPRE_BigInt lower = first + (rank == size / 2 ? shift : 0);
         assert_collective_invalid_input(HYPREDRV_LinearSystemSetMatrixFromCSR(
            obj, lower, lower + 1, good, cols, values));
         ASSERT_PTR_EQ(obj->mat_A.handle, old_matrix);
      }
      HYPRE_BigInt bad_cols[] = {first, rank == size - 1 ? 2 * size : first + 1};
      assert_collective_invalid_input(HYPREDRV_LinearSystemSetMatrixFromCSR(
         obj, first, first + 1, good, bad_cols, values));
      assert_collective_invalid_input(HYPREDRV_LinearSystemSetMatrixFromCSR(
         obj, first + 1, first + 2, good, cols, values));
      assert_collective_invalid_input(HYPREDRV_LinearSystemSetMatrixFromCSR(
         obj, first, first + 1, rank == 0 ? bad : good, cols, values));
      ASSERT_EQ(HYPREDRV_LinearSystemGetMatrix(obj, &cur_matrix), ERROR_NONE);
      ASSERT_PTR_EQ(cur_matrix, old_matrix);

      ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, first, first + 1, values),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemGetRHS(obj, &old_rhs), ERROR_NONE);
      assert_collective_invalid_input(HYPREDRV_LinearSystemSetRHSFromArray(
         obj, first + (rank == 0), first + 1 + (rank == 0), values));
      assert_collective_invalid_input(HYPREDRV_LinearSystemSetRHSFromArray(
         obj, first, first + 1, rank == 0 ? NULL : values));
      ASSERT_EQ(HYPREDRV_LinearSystemGetRHS(obj, &cur_rhs), ERROR_NONE);
      ASSERT_PTR_EQ(cur_rhs, old_rhs);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHSFromArray(obj, first, first + 1, values),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Mixed empty/nonempty CSR ranks */
   {
      HYPREDRV_t   obj   = create_csr_lib_obj(MPI_COMM_WORLD);
      HYPRE_BigInt ptr[] = {0, rank ? 1 : 0}, col = rank;
      HYPRE_Real   value = 2.0;
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(
                   obj, rank, rank, ptr, rank ? &col : NULL, rank ? &value : NULL),
                ERROR_NONE);
      HYPRE_Matrix  matrix = NULL;
      HYPRE_Int     ncols  = 1;
      HYPRE_Complex actual = -1.0;
      ASSERT_EQ(HYPREDRV_LinearSystemGetMatrix(obj, &matrix), ERROR_NONE);
      ASSERT_EQ(
         HYPRE_IJMatrixGetValues((HYPRE_IJMatrix)matrix, 1, &ncols, &col, &col, &actual),
         0);
      ASSERT_EQ(actual, (HYPRE_Complex)(rank ? 2.0 : 0.0));
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Distributed 64-row Laplacian solve */
   {
      int           N = 64, base = N / size, rem = N % size;
      int           local_n   = base + (rank < rem ? 1 : 0);
      HYPRE_BigInt  row_start = (HYPRE_BigInt)(rank * base + (rank < rem ? rank : rem));
      HYPRE_BigInt  row_end   = row_start + local_n - 1;
      HYPRE_BigInt *indptr = NULL, *cols = NULL;
      HYPRE_Real   *data = NULL, *rhs = NULL;
      build_local_laplacian_csr(N, row_start, row_end, &indptr, &cols, &data, &rhs);

      HYPREDRV_t obj = create_csr_lib_obj(MPI_COMM_WORLD);
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, row_start, row_end, indptr,
                                                      cols, data),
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
      free(indptr);
      free(cols);
      free(data);
      free(rhs);
   }
}

/*-----------------------------------------------------------------------------
 * 9. MPI distributed solution, RHS, guess, and reference replacement
 *-----------------------------------------------------------------------------*/

static void
test_solution_mpi_replacement(void)
{
   int rank, size;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   if (size == 1) return;

   const int locations[] = {
      0,
#ifdef HYPRE_USING_GPU
      1,
#endif
   };
   for (size_t p = 0; p < sizeof(locations) / sizeof(locations[0]); p++)
   {
      int          count = rank ? 2 : 0;
      HYPRE_BigInt first = rank ? 2 * (rank - 1) : 0;
      HYPREDRV_t obj = create_solution_obj(MPI_COMM_WORLD, locations[p], first, count, 0);
      HYPRE_IJMatrix matrix = create_diag_matrix(MPI_COMM_WORLD, first, count, 2.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)matrix), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);

      HYPRE_IJVector prev_x0 = hypredrv_VectorSlotIJ(&obj->vec_x0),
                     prev_x  = hypredrv_VectorSlotIJ(&obj->vec_x),
                     rhs     = hypredrv_VectorSlotIJ(&obj->vec_b);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)rhs),
                ERROR_NONE);
      const bool rhs_o = obj->vec_b.owned, x0_o = obj->vec_x0.owned,
                 x_o = obj->vec_x.owned, xr_o = obj->vec_xref.owned;

      input_args *saved_args = obj->iargs;
      if (rank == 1) obj->iargs = NULL;
      uint32_t (*const setters[])(HYPREDRV_t, HYPRE_Vector) = {
         HYPREDRV_LinearSystemSetRHS, HYPREDRV_LinearSystemSetInitialGuess,
         HYPREDRV_LinearSystemSetReferenceSolution};
      for (size_t i = 0; i < 3; i++)
      {
         ASSERT_TRUE(setters[i](obj, NULL) & ERROR_INVALID_VAL);
         ASSERT_PTR_EQ(obj->vec_b.handle, rhs);
         ASSERT_PTR_EQ(obj->vec_x0.handle, prev_x0);
         ASSERT_PTR_EQ(obj->vec_x.handle, prev_x);
         ASSERT_PTR_EQ(obj->vec_xref.handle, rhs);
         ASSERT_EQ(obj->vec_b.owned, rhs_o);
         ASSERT_EQ(obj->vec_x0.owned, x0_o);
         ASSERT_EQ(obj->vec_x.owned, x_o);
         ASSERT_EQ(obj->vec_xref.owned, xr_o);
      }
      obj->iargs = saved_args;

      if (rank == 1) obj->vec_b.handle = (HYPRE_Vector)NULL;
      ASSERT_TRUE(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL) & ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetSolution(obj, NULL) & ERROR_INVALID_VAL);
      obj->vec_b.handle = (HYPRE_Vector)rhs;

      HYPRE_IJVector external = create_const_vector(MPI_COMM_WORLD, first, count, 7.0);
      ASSERT_TRUE(
         HYPREDRV_LinearSystemSetInitialGuess(obj, rank ? NULL : (HYPRE_Vector)external) &
         ERROR_INVALID_VAL);
      if (rank == 1)
         hypre_error_w_msg(HYPRE_ERROR_GENERIC, "injected solution construction failure");
      ASSERT_TRUE(HYPREDRV_LinearSystemSetSolution(obj, NULL) & ERROR_HYPRE_INTERNAL);
      ASSERT_PTR_EQ(obj->vec_x.handle, prev_x);
      ASSERT_EQ(HYPRE_GetError(), 0);

      ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)external),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      HYPRE_Complex *data = NULL;
      ASSERT_EQ(test_copy_solution_values(obj, &data), ERROR_NONE);
      if (count) ASSERT_EQ_DOUBLE((double)data[0], 7.0, 0.0);
      if (!rank)
         ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)obj->vec_x.handle),
                   ERROR_NONE);
      MPI_Barrier(MPI_COMM_WORLD);

      obj->iargs->ls.rhs_mode = 4;
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, NULL), ERROR_NONE);
      data = hypredrv_IJVectorData(hypredrv_VectorSlotIJ(&obj->vec_b), HYPRE_MEMORY_HOST);
      HYPRE_Complex *ref =
         hypredrv_IJVectorData(hypredrv_VectorSlotIJ(&obj->vec_xref), HYPRE_MEMORY_HOST);
      for (int i = 0; i < count; i++)
         ASSERT_EQ_DOUBLE((double)data[i], 2.0 * (double)ref[i], 1e-12);

      HYPRE_IJVector saved_rhs = hypredrv_VectorSlotIJ(&obj->vec_b),
                     saved_ref = hypredrv_VectorSlotIJ(&obj->vec_xref);
      obj->iargs->ls.rhs_mode  = rank ? 4 : 0;
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHS(obj, NULL) & ERROR_INVALID_VAL);
      ASSERT_PTR_EQ(obj->vec_b.handle, saved_rhs);
      ASSERT_PTR_EQ(obj->vec_xref.handle, saved_ref);

      char prefix[MAX_FILENAME_LENGTH] = {0};
      if (!rank)
         test_scratch_path(prefix, sizeof(prefix),
                           locations[p] ? "world-rhs-device" : "world-rhs-host");
      MPI_Bcast(prefix, sizeof(prefix), MPI_CHAR, 0, MPI_COMM_WORLD);
      ASSERT_EQ(HYPRE_IJVectorPrint(hypredrv_VectorSlotIJ(&obj->vec_b), prefix), 0);
      snprintf(obj->iargs->ls.rhs_filename, sizeof(obj->iargs->ls.rhs_filename), "%s",
               prefix);
      obj->iargs->ls.rhs_mode = 2;
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, NULL), ERROR_NONE);
      saved_rhs           = hypredrv_VectorSlotIJ(&obj->vec_b);
      obj->iargs->ls.type = rank ? 1 : 3;
      ASSERT_TRUE(HYPREDRV_LinearSystemSetRHS(obj, NULL) & ERROR_INVALID_VAL);
      obj->iargs->ls.type = 1;

      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)saved_rhs),
                ERROR_NONE);
      snprintf(obj->iargs->ls.xref_filename, sizeof(obj->iargs->ls.xref_filename), "%s",
               prefix);
      if (!rank) obj->iargs->ls.xref_filename[0] = '\0';
      ASSERT_TRUE(HYPREDRV_LinearSystemSetReferenceSolution(obj, NULL) &
                  ERROR_INVALID_VAL);
      obj->iargs->ls.xref_filename[0] = '\0';
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, NULL), ERROR_NONE);
      ASSERT_PTR_EQ(obj->vec_xref.handle, saved_rhs);

      char file_prefixes[3][MAX_FILENAME_LENGTH] = {{0}};
      if (!rank)
      {
         test_scratch_path(file_prefixes[0], sizeof(file_prefixes[0]),
                           locations[p] ? "world-binary-device" : "world-binary-host");
         test_scratch_path(file_prefixes[1], sizeof(file_prefixes[1]),
                           locations[p] ? "world-short-device" : "world-short-host");
         test_scratch_path(file_prefixes[2], sizeof(file_prefixes[2]),
                           locations[p] ? "world-missing-device" : "world-missing-host");
      }
      MPI_Bcast(file_prefixes, sizeof(file_prefixes), MPI_CHAR, 0, MPI_COMM_WORLD);
      char file[MAX_FILENAME_LENGTH + 32];
      snprintf(file, sizeof(file), "%s.%05d.bin", file_prefixes[0], rank);
      FILE *fp = fopen(file, "wb");
      ASSERT_NOT_NULL(fp);
      uint64_t     header[8] = {0};
      const double vals[2]   = {5.0, 5.0};
      header[1]              = sizeof(double);
      header[5]              = (uint64_t)count;
      ASSERT_EQ_SIZE(fwrite(header, sizeof(*header), 8, fp), 8);
      ASSERT_EQ_SIZE(fwrite(vals, sizeof(*vals), (size_t)count, fp), (size_t)count);
      ASSERT_EQ(fclose(fp), 0);
      if (!rank)
      {
         snprintf(file, sizeof(file), "%s.00000", file_prefixes[1]);
         fp = fopen(file, "w");
         ASSERT_NOT_NULL(fp);
         ASSERT_TRUE(fputs("0 -1\n", fp) >= 0);
         ASSERT_EQ(fclose(fp), 0);
      }
      MPI_Barrier(MPI_COMM_WORLD);

      const hypredrv_VectorSlot retained[] = {obj->vec_b, obj->vec_x0, obj->vec_x,
                                              obj->vec_xref};
      for (size_t f = 0; f < 3; f++)
      {
         const char *sel       = rank == 1 ? file_prefixes[f] : prefix;
         size_t      path_size = strlen(sel) + 1;
         ASSERT_TRUE(path_size <= sizeof(obj->iargs->ls.rhs_filename) &&
                     path_size <= sizeof(obj->iargs->ls.x0_filename) &&
                     path_size <= sizeof(obj->iargs->ls.xref_filename));
         memcpy(obj->iargs->ls.rhs_filename, sel, path_size);
         memcpy(obj->iargs->ls.x0_filename, sel, path_size);
         memcpy(obj->iargs->ls.xref_filename, sel, path_size);
         for (size_t i = 0; i < 3; i++)
         {
            ASSERT_TRUE(setters[i](obj, NULL) & ERROR_INVALID_VAL);
            const hypredrv_VectorSlot cur[] = {obj->vec_b, obj->vec_x0, obj->vec_x,
                                               obj->vec_xref};
            for (size_t v = 0; v < 4; v++)
               ASSERT_TRUE(cur[v].handle == retained[v].handle &&
                           cur[v].owned == retained[v].owned);
         }
      }

      snprintf(obj->iargs->ls.rhs_filename, sizeof(obj->iargs->ls.rhs_filename), "%s",
               prefix);
      obj->iargs->ls.x0_filename[0] = '\0';
      snprintf(obj->iargs->ls.xref_filename, sizeof(obj->iargs->ls.xref_filename), "%s",
               file_prefixes[0]);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, NULL), ERROR_NONE);
      data =
         hypredrv_IJVectorData(hypredrv_VectorSlotIJ(&obj->vec_xref), HYPRE_MEMORY_HOST);
      for (int i = 0; i < count; i++) ASSERT_EQ_DOUBLE((double)data[i], 5.0, 0.0);

      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, (HYPRE_Vector)saved_rhs),
                ERROR_NONE);
      snprintf(obj->iargs->ls.xref_filename, sizeof(obj->iargs->ls.xref_filename), "%s",
               prefix);
      if (rank == 1)
         hypre_error_w_msg(HYPRE_ERROR_GENERIC,
                           "injected reference construction failure");
      ASSERT_TRUE(HYPREDRV_LinearSystemSetReferenceSolution(obj, NULL) &
                  ERROR_HYPRE_INTERNAL);
      ASSERT_PTR_EQ(obj->vec_xref.handle, saved_rhs);
      ASSERT_EQ(HYPRE_GetError(), 0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetReferenceSolution(obj, NULL), ERROR_NONE);
      if (!rank)
         ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)obj->vec_b.handle),
                   ERROR_NONE);
      MPI_Barrier(MPI_COMM_WORLD);

      HYPRE_IJVector shifted = create_const_vector(MPI_COMM_WORLD, first + 2, count, 2.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)shifted), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
      ASSERT_EQ(test_copy_solution_values(obj, &data), ERROR_NONE);
      if (count) ASSERT_EQ_DOUBLE((double)data[0], 0.0, 0.0);

      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      ASSERT_EQ(HYPRE_IJVectorDestroy(external), 0);
   }
   clear_test_errors();
}

/*-----------------------------------------------------------------------------
 * 10. MPI distributed state vectors with empty rank
 *-----------------------------------------------------------------------------*/

static void
test_state_vectors_mpi_empty_rank(void)
{
   int rank = 0, size = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   if (size < 2) return;

   HYPREDRV_t obj = NULL;
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
   HYPRE_BigInt   first      = rank ? rank - 1 : 0;
   int            count      = rank ? 1 : 0;
   HYPRE_IJVector state      = create_const_vector(MPI_COMM_WORLD, first, count, 10.0);
   HYPRE_IJVector other      = create_const_vector(MPI_COMM_WORLD, first, count, 20.0);
   HYPRE_IJVector correction = create_const_vector(MPI_COMM_WORLD, first, count, 2.0);
   HYPRE_IJVector states[]   = {state, other};
#ifdef HYPRE_USING_GPU
   ASSERT_EQ(hypredrv_IJVectorMigrate(state, HYPRE_MEMORY_DEVICE), 0);
#endif
   ASSERT_EQ(HYPREDRV_StateVectorSet(obj, 2, states), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemSetSolution(obj, (HYPRE_Vector)correction), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_StateVectorApplyCorrection(obj, 0), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_StateVectorCopy(obj, 0, 1), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_StateVectorUpdateAll(obj), ERROR_NONE);
   HYPRE_Complex *data = NULL;
   ASSERT_EQ(HYPREDRV_StateVectorGetValues(obj, 0, &data), ERROR_NONE);
   if (rank) ASSERT_EQ_DOUBLE((double)data[0], 12.0, 1e-12);
   ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   ASSERT_EQ(HYPRE_IJVectorDestroy(state), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(other), 0);
   ASSERT_EQ(HYPRE_IJVectorDestroy(correction), 0);
}

/*-----------------------------------------------------------------------------
 * 11. MPI distributed nullspace/near-nullspace validation & empty rank
 *-----------------------------------------------------------------------------*/

static void
test_nullspace_mpi_empty_rank(void)
{
   int rank, size;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   if (size == 1) return;

   const int locations[] = {
      0,
#ifdef HYPRE_USING_GPU
      1,
#endif
   };
   for (size_t p = 0; p < sizeof(locations) / sizeof(locations[0]); p++)
   {
      int                  device = locations[p];
      int                  count  = rank ? 2 : 0;
      HYPRE_BigInt         first  = rank ? 2 * (rank - 1) : 0;
      HYPREDRV_t           obj = create_mode_object(MPI_COMM_WORLD, device, first, count);
      HYPRE_Complex        modes[] = {1.0, 2.0, 3.0, 1.0};
      const HYPRE_Complex *values  = count ? modes : NULL;
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                   obj, HYPREDRV_AUX_VEC_NULLSPACE, count, 1, values),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                   obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, count, 1, values),
                ERROR_NONE);
      HYPRE_IJVector exact = obj->vec_ns, near_m = hypredrv_VectorSlotIJ(&obj->vec_nn);

      ASSERT_TRUE(
         HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, HYPREDRV_AUX_VEC_NULLSPACE,
                                                    count, 1, rank == 1 ? NULL : values) &
         ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, rank == 1 ? count + 1 : count,
                     1, values) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NULLSPACE, count, rank ? 1 : 0, values) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, count, rank ? 1 : 2, values) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj,
                     rank ? HYPREDRV_AUX_VEC_NULLSPACE : HYPREDRV_AUX_VEC_NEAR_NULLSPACE,
                     count, 1, values) &
                  ERROR_INVALID_VAL);
      if (rank == 1) modes[0] = NAN;
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NULLSPACE, count, 1, values) &
                  ERROR_INVALID_VAL);
      modes[0] = 1.0;

      HYPRE_IJMatrix saved = hypredrv_MatrixSlotIJ(&obj->mat_A);
      if (!rank) obj->mat_A.handle = (HYPRE_Matrix)NULL;
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NULLSPACE, count, 1, values) &
                  ERROR_INVALID_VAL);
      obj->mat_A.handle = (HYPRE_Matrix)saved;
      ASSERT_PTR_EQ(obj->vec_ns, exact);

      if (rank == 1)
         hypre_error_w_msg(HYPRE_ERROR_GENERIC, "injected mode construction failure");
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                     obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE, count, 1, values) &
                  ERROR_HYPRE_INTERNAL);
      ASSERT_PTR_EQ(obj->vec_nn.handle, near_m);
      ASSERT_EQ(HYPRE_GetError(), 0);

      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                   obj, HYPREDRV_AUX_VEC_NULLSPACE, count, 1, values),
                ERROR_NONE);
      clear_test_errors();
      if (!rank) hypredrv_ErrorCodeSet(ERROR_MISSING_DOFMAP);
      ASSERT_EQ(hypredrv_LinearSystemSetNullSpaceModes(obj, false, count, 1, values),
                ERROR_NONE);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), rank ? ERROR_NONE : ERROR_MISSING_DOFMAP);
      clear_test_errors();
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                   obj, HYPREDRV_AUX_VEC_NULLSPACE, count, 2, values),
                ERROR_NONE);
#endif
      HYPRE_IJVector vector = create_const_vector(MPI_COMM_WORLD, first, count, 3.0);
#ifdef HYPRE_USING_GPU
      if (device) ASSERT_EQ(hypredrv_IJVectorMigrate(vector, HYPRE_MEMORY_DEVICE), 0);
#endif
      hypredrv_LinearSystemProjectOutNullSpace(obj->vec_ns, obj->num_ns, vector);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      HYPRE_Complex *proj       = hypredrv_IJVectorData(vector, HYPRE_MEMORY_HOST);
      double         local_dot  = count ? (double)(proj[0] + 2.0 * proj[1]) : 0.0;
      double         global_dot = 0.0;
      MPI_Allreduce(&local_dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      ASSERT_EQ_DOUBLE(global_dot, 0.0, TEST_REAL_TOL);
      ASSERT_EQ(HYPRE_IJVectorDestroy(vector), 0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVectorFromArray(
                   obj, HYPREDRV_AUX_VEC_NULLSPACE, 0, 0, NULL),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
   clear_test_errors();
}

/*-----------------------------------------------------------------------------
 * 12. MPI distributed auxiliary operator registration
 *-----------------------------------------------------------------------------*/

static void
test_aux_operators_mpi_registration(void)
{
   int rank, size;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   if (size == 1) return;

   const int locations[] = {
      0,
#ifdef HYPRE_USING_GPU
      1,
#endif
   };
   for (size_t p = 0; p < sizeof(locations) / sizeof(locations[0]); p++)
   {
      HYPREDRV_t obj = create_operator_object(MPI_COMM_WORLD, "ads", locations[p]);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      HYPRE_Precon     precon   = obj->precon;
      hypredrv_Solver *solver   = obj->solver;
      HYPRE_IJMatrix   gradient = hypredrv_MatrixSlotIJ(&obj->mat_G);
      HYPRE_IJVector   coords   = hypredrv_VectorSlotIJ(&obj->vec_coord[0]);

      ASSERT_TRUE(
         HYPREDRV_LinearSystemSetAuxMatrix(obj,
                                           rank ? HYPREDRV_AUX_MAT_DISCRETE_GRADIENT
                                                : HYPREDRV_AUX_MAT_DISCRETE_CURL,
                                           NULL) &
         ERROR_INVALID_VAL);
      char schur_key[32];
      snprintf(schur_key, sizeof(schur_key), "coarse_schur:%d", rank);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxMatrix(obj, schur_key, NULL) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxMatrix(
                     obj, rank ? "coarse_schur:0" : "coarse_schur:-1", NULL) &
                  ERROR_INVALID_VAL);
      if (rank)
         hypre_error_w_msg(HYPRE_ERROR_GENERIC, "Injected operator registration failure");
      ASSERT_TRUE(HYPREDRV_LinearSystemSetAuxMatrix(
                     obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT, (HYPRE_Matrix)gradient) &
                  ERROR_HYPRE_INTERNAL);
      ASSERT_EQ(HYPRE_GetError(), 0);

      HYPRE_IJMatrix bad_mat = NULL;
      HYPRE_IJVector bad_vec = NULL;
      HYPRE_BigInt   first = rank ? rank - 1 : 0, last = rank ? first : -1;
      ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_WORLD, first, last, first, last, &bad_mat),
                0);
      ASSERT_EQ(HYPRE_IJMatrixSetObjectType(bad_mat, HYPRE_PARCSR), 0);
      ASSERT_EQ(HYPRE_IJVectorCreate(MPI_COMM_WORLD, first, last, &bad_vec), 0);
      ASSERT_EQ(HYPRE_IJVectorSetObjectType(bad_vec, HYPRE_PARCSR), 0);
      ASSERT_TRUE(
         HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT,
                                           (HYPRE_Matrix)(rank ? bad_mat : gradient)) &
         ERROR_INVALID_VAL);
      ASSERT_TRUE(
         HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_X,
                                           (HYPRE_Vector)(rank ? bad_vec : coords)) &
         ERROR_INVALID_VAL);
      ASSERT_PTR_EQ(obj->mat_G.handle, gradient);
      ASSERT_PTR_EQ(obj->vec_coord[0].handle, coords);
      ASSERT_PTR_EQ(obj->precon, precon);
      ASSERT_PTR_EQ(obj->solver, solver);
      ASSERT_EQ(HYPRE_IJMatrixDestroy(bad_mat), 0);
      ASSERT_EQ(HYPRE_IJVectorDestroy(bad_vec), 0);

      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(
                   obj, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT,
                   (HYPRE_Matrix)(rank ? hypredrv_MatrixSlotIJ(&obj->mat_C) : gradient)),
                ERROR_NONE);
      ASSERT_NULL(obj->precon);
      ASSERT_NULL(obj->solver);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxVector(obj, HYPREDRV_AUX_VEC_COORD_Z,
                                                  rank ? NULL : (HYPRE_Vector)coords),
                ERROR_NONE);
      ASSERT_NULL(obj->precon);
      ASSERT_NULL(obj->solver);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
   clear_test_errors();
}

/*-----------------------------------------------------------------------------
 * 13. MPI distributed dofmap construction, failures, and consumer invalidation
 *-----------------------------------------------------------------------------*/

static void
test_dofmap_mpi_collective_and_invalidation(void)
{
   int rank, size;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   if (size == 1) return;

   /* Distributed construction, empty rank, mismatched operations/paths/errors */
   {
      HYPREDRV_t obj = NULL;
      ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
      int labels[] = {2, 4, 2, 4};
      int count    = rank ? 4 : 0;
      ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, count, rank ? labels : NULL),
                ERROR_NONE);
      ASSERT_EQ_SIZE(obj->dofmap->size, (size_t)count);
      ASSERT_EQ_SIZE(obj->dofmap->g_unique_size, 2);
      ASSERT_TRUE(HYPREDRV_LinearSystemReadDofmap(obj) & ERROR_INVALID_VAL);
      ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, count, obj->dofmap->data),
                ERROR_NONE);

      IntArray *saved = obj->dofmap;
      ASSERT_TRUE((rank ? HYPREDRV_LinearSystemSetInterleavedDofmap(obj, 2, 2)
                        : HYPREDRV_LinearSystemSetContiguousDofmap(obj, 0, 2)) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetDofmap(obj, rank ? -1 : 0, labels) &
                  ERROR_INVALID_VAL);
      ASSERT_TRUE(HYPREDRV_LinearSystemSetInterleavedDofmap(obj, rank ? INT_MAX : 0, 2) &
                  ERROR_OUT_OF_BOUNDS);
      ASSERT_PTR_EQ(obj->dofmap, saved);

      ASSERT_EQ(HYPREDRV_LinearSystemSetInterleavedDofmap(obj, rank ? 2 : 0, 2),
                ERROR_NONE);
      if (rank) ASSERT_EQ(obj->dofmap->data[1], 1);
      ASSERT_EQ(HYPREDRV_LinearSystemSetContiguousDofmap(obj, rank ? 2 : 0, 2),
                ERROR_NONE);
      if (rank) ASSERT_EQ(obj->dofmap->data[1], 0);

      char *argv[] = {"general:\n  statistics: off\n  exec_policy: host\n"
                      "solver: gmres\npreconditioner: amg\n"};
      ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
      input_args *saved_in = obj->iargs;
      if (!rank) obj->iargs = NULL;
      ASSERT_TRUE(HYPREDRV_LinearSystemReadDofmap(obj) & ERROR_INVALID_VAL);
      obj->iargs                       = saved_in;
      char prefix[MAX_FILENAME_LENGTH] = {0};
      if (!rank) test_scratch_path(prefix, sizeof(prefix), "world-dofmap");
      MPI_Bcast(prefix, sizeof(prefix), MPI_CHAR, 0, MPI_COMM_WORLD);
      ASSERT_EQ(HYPREDRV_LinearSystemPrintDofmap(obj, prefix), ERROR_NONE);
      snprintf(obj->iargs->ls.dofmap_filename, sizeof(obj->iargs->ls.dofmap_filename),
               "%s", prefix);
      saved = obj->dofmap;
      if (!rank) obj->iargs->ls.dofmap_filename[0] = '\0';
      ASSERT_TRUE(HYPREDRV_LinearSystemReadDofmap(obj) & ERROR_INVALID_VAL);
      snprintf(obj->iargs->ls.dofmap_filename, sizeof(obj->iargs->ls.dofmap_filename),
               "%s", prefix);
      if (!rank)
      {
         memset(obj->iargs->ls.dirname, 'x', sizeof(obj->iargs->ls.dirname) - 1);
         obj->iargs->ls.dirname[sizeof(obj->iargs->ls.dirname) - 1] = '\0';
      }
      ASSERT_TRUE(HYPREDRV_LinearSystemReadDofmap(obj) & ERROR_INVALID_VAL);
      obj->iargs->ls.dirname[0] = '\0';
      ASSERT_PTR_EQ(obj->dofmap, saved);

      clear_test_errors();
      if (rank) hypredrv_ErrorCodeSet(ERROR_MISSING_DOFMAP);
      ASSERT_EQ_U32(hypredrv_LinearSystemSetDofmap(obj, DOFMAP_FROM_INPUT, 0, 0, NULL),
                    ERROR_MISSING_DOFMAP);
      ASSERT_PTR_EQ(obj->dofmap, saved);
      ASSERT_EQ(HYPREDRV_LinearSystemReadDofmap(obj), ERROR_NONE);
      ASSERT_EQ_SIZE(obj->dofmap->size, (size_t)count);
      ASSERT_EQ_SIZE(obj->dofmap->g_unique_size, 2);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }

   /* Rank-local label changes invalidate consumers collectively */
   const char *methods[] = {
      "  mgr:\n    level:\n      0:\n        f_dofs: [0]\n    coarsest_level: amg",
      "  amg:\n    coarsening:\n      num_functions: 2"};
   for (size_t m = 0; m < 2; m++)
   {
      HYPREDRV_t       obj    = create_dofmap_object(MPI_COMM_WORLD, methods[m], 0);
      HYPRE_Precon     precon = obj->precon;
      hypredrv_Solver *solver = obj->solver;
      IntArray        *map    = obj->dofmap;
      ASSERT_TRUE(HYPREDRV_LinearSystemSetContiguousDofmap(obj, rank ? -1 : 1, 2) &
                  ERROR_INVALID_VAL);
      ASSERT_PTR_EQ(obj->dofmap, map);
      ASSERT_PTR_EQ(obj->precon, precon);
      ASSERT_PTR_EQ(obj->solver, solver);
      int labels[] = {1, 0};
      ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 2, rank ? map->data : labels),
                ERROR_NONE);
      ASSERT_NULL(obj->precon);
      ASSERT_NULL(obj->solver);
      ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
      HYPRE_Complex *data = NULL;
      ASSERT_EQ(test_copy_solution_values(obj, &data), ERROR_NONE);
      ASSERT_EQ_DOUBLE((double)data[0], 2.0, 1.e-10);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
   clear_test_errors();
}

#ifdef HYPREDRV_HAVE_MIXED_PRECISION
/* `dofs` interleaved unknowns on `nodes` points per rank, coupled to the previous and the
 * next points and to `extra` farther ones. `matrix` is refilled when given. */
static HYPRE_IJMatrix
precision_matrix(int dofs, int nodes, int extra, double scale, HYPRE_IJMatrix matrix)
{
   int rank = 0, size = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   HYPRE_BigInt n = (HYPRE_BigInt)dofs * nodes, first = rank * n, global = size * n;
   if (!matrix)
   {
      ASSERT_EQ(HYPRE_IJMatrixCreate(MPI_COMM_WORLD, first, first + n - 1, first,
                                     first + n - 1, &matrix),
                0);
      ASSERT_EQ(HYPRE_IJMatrixSetObjectType(matrix, HYPRE_PARCSR), 0);
   }
   ASSERT_EQ(HYPRE_IJMatrixInitialize_v2(matrix, HYPRE_MEMORY_HOST), 0);
   for (HYPRE_BigInt i = first; i < first + n; i++)
   {
      HYPRE_BigInt  cols[9];
      HYPRE_Complex vals[9];
      HYPRE_Int     k = 0;
#define ENTRY(_col, _val) (cols[k] = (_col), vals[k++] = (HYPRE_Complex)(scale * (_val)))
      ENTRY(i, 6.0);
      if (i % dofs) ENTRY(i - 1, -0.5);
      if (i % dofs != dofs - 1) ENTRY(i + 1, -0.5);
      if (i >= dofs) ENTRY(i - dofs, -1.0);
      if (i + dofs < global) ENTRY(i + dofs, -1.0);
      for (int e = 2; e < 2 + extra; e++)
         if (i + (HYPRE_BigInt)e * dofs < global) ENTRY(i + e * dofs, -0.1);
#undef ENTRY
      ASSERT_EQ(HYPRE_IJMatrixSetValues(matrix, 1, &k, &i, cols, vals), 0);
   }
   ASSERT_EQ(HYPRE_IJMatrixAssemble(matrix), 0);
   return matrix;
}

static HYPREDRV_t
precision_object(const char *precon)
{
   char yaml[1024];
   snprintf(yaml, sizeof(yaml),
            "general:\n  statistics: off\n  exec_policy: host\nsolver:\n  fgmres:\n"
            "    max_iter: 60\n    relative_tol: 1.0e-6\n    print_level: 0\n"
            "preconditioner:\n%s",
            precon);
   char      *argv[] = {yaml};
   HYPREDRV_t obj    = NULL;
   ASSERT_EQ(HYPREDRV_Create(MPI_COMM_WORLD, &obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_SetLibraryMode(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_InputArgsParse(1, argv, obj), ERROR_NONE);
   return obj;
}

static void
precision_solve(HYPREDRV_t obj)
{
   int    iters = 0;
   double norm  = 1.0;
   ASSERT_EQ(HYPREDRV_LinearSolverSetup(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSystemResetInitialGuess(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverApply(obj), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverGetNumIter(obj, &iters), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(obj, &norm), ERROR_NONE);
   ASSERT_TRUE(iters > 0 && iters < 60);
   ASSERT_TRUE(norm < 1.0e-5);
}

static void
precision_next_system(HYPREDRV_t obj)
{
   ASSERT_EQ(HYPREDRV_AnnotateBegin(obj, "system", -1), ERROR_NONE);
   ASSERT_EQ(HYPREDRV_AnnotateEnd(obj, "system", -1), ERROR_NONE);
}

/* A reused preconditioner at another precision, with a new matrix that got the address
 * of the freed setup one on a single rank, and smoothers that need the communication
 * package of the matrix they are given. */
static void
test_precision_reuse_across_ranks(void)
{
   const char *smoothers[] = {"jacobi_non_mv", "chaotic-hgs"};
   int         rank        = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   for (int c = 0; c < 4; c++)
   {
      char precon[512];
      snprintf(precon, sizeof(precon),
               "  amg:\n    precision: %s\n    relaxation:\n      down_type: %s\n"
               "      up_type: %s\n      weight: 0.8\n"
               "  reuse:\n    enabled: on\n    frequency: 100\n",
               c / 2 ? "longdouble" : "single", smoothers[c % 2], smoothers[c % 2]);
      HYPREDRV_t     obj = precision_object(precon);
      HYPRE_IJVector b   = create_const_vector(MPI_COMM_WORLD, rank * 60, 60, 1.0);
      HYPRE_IJMatrix mats[3];
      for (int s = 0; s < 3; s++)
      {
         mats[s]   = precision_matrix(1, 60, s, 1.0, NULL);
         void *par = NULL;
         ASSERT_EQ(HYPRE_IJMatrixGetObject(mats[s], &par), 0);
         precision_next_system(obj);
         ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)mats[s]),
                   ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
         ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
         if (s && rank == 1) obj->precon->copies.A_source = (HYPRE_ParCSRMatrix)par;
         precision_solve(obj);
         ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
      }
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      for (int s = 0; s < 3; s++) HYPRE_IJMatrixDestroy(mats[s]);
      HYPRE_IJVectorDestroy(b);
   }
}

/* rap-mod-ilu0 reads the matrix it was set up on: MGR sets such a component up again
 * although its reuse is requested, since the converted matrix is replaced or freed. */
static void
test_precision_mgr_component_reuse(void)
{
   static const char *configs[] = {
      /* The components: a level relaxation, the coarsest solver on a user matrix, a
       * nested Krylov solver, and an AMG smoother. */
      "    level:\n      0:\n        f_dofs: [2]\n        f_relaxation: jacobi\n"
      "        g_relaxation:\n          ilu:\n            type: rap-mod-ilu0\n"
      "          reuse: always\n        coarse_level_type: rap\n"
      "    coarsest_level:\n      amg:\n        max_iter: 1\n",
      "    level:\n      0:\n        f_dofs: [2]\n        f_relaxation: jacobi\n"
      "        coarse_level_type: user\n    coarsest_level:\n      ilu:\n"
      "        type: rap-mod-ilu0\n        max_iter: 1\n      reuse: always\n",
      "    level:\n      0:\n        f_dofs: [2]\n        f_relaxation: jacobi\n"
      "        coarse_level_type: user\n    coarsest_level:\n      gmres:\n"
      "        max_iter: 2\n        preconditioner:\n          ilu:\n"
      "            type: rap-mod-ilu0\n      reuse: always\n",
      "    level:\n      0:\n        f_dofs: [2]\n        f_relaxation: jacobi\n"
      "        coarse_level_type: user\n    coarsest_level:\n      amg:\n"
      "        max_iter: 1\n        smoother:\n          type: ilu\n"
      "          num_levels: 1\n          ilu:\n            type: rap-mod-ilu0\n"
      "      reuse: always\n"};
   const char *precisions[] = {"single", "double", "longdouble"};
   int         rank         = 0, dofmap[60];
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   for (int i = 0; i < 60; i++) dofmap[i] = i % 3;
   HYPRE_IJMatrix schur = precision_matrix(2, 20, 0, 1.0, NULL), mats[4];
   for (int s = 0; s < 4; s++) mats[s] = precision_matrix(3, 20, s, 1.0, NULL);
   HYPRE_IJVector b = create_const_vector(MPI_COMM_WORLD, rank * 60, 60, 1.0);

   /* `recreate`: a new hierarchy that is given the kept component, else a new setup of
    * the same one with the matrices of changing sparsity. */
   for (size_t c = 0; c < 2 * 3 * sizeof(configs) / sizeof(configs[0]); c++)
   {
      bool recreate = (bool)(c % 2);
      char precon[768];
      snprintf(precon, sizeof(precon), "  mgr:\n    precision: %s\n%s",
               precisions[c / 2 % 3], configs[c / 6]);
      HYPREDRV_t obj = precision_object(precon);
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)mats[0]), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 60, dofmap), ERROR_NONE);
      if (c / 6)
         ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                                                     (HYPRE_Matrix)schur),
                   ERROR_NONE);
      for (int s = 0; s < 4; s++)
      {
         precision_next_system(obj);
         if (!recreate)
            ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)mats[s]),
                      ERROR_NONE);
         if (!s || recreate)
         {
            ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
            ASSERT_EQ(HYPREDRV_LinearSolverCreate(obj), ERROR_NONE);
         }
         precision_solve(obj);
         if (recreate)
         {
            ASSERT_EQ(HYPREDRV_PreconDestroy(obj), ERROR_NONE);
            ASSERT_EQ(HYPREDRV_LinearSolverDestroy(obj), ERROR_NONE);
         }
      }
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   }
   for (int s = 0; s < 4; s++) HYPRE_IJMatrixDestroy(mats[s]);
   HYPRE_IJMatrixDestroy(schur);
   HYPRE_IJVectorDestroy(b);
}

/* A standalone application reads the current entries of the user coarse matrix, at any
 * precision. */
static void
test_precision_apply_updated_coarse_matrix(void)
{
   const char *precisions[] = {"double", "single", "longdouble"};
   double      expected[2]  = {0.0, 0.0};
   int         rank         = 0, dofmap[60];
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   for (int i = 0; i < 60; i++) dofmap[i] = i % 3;
   for (int p = 0; p < 3; p++)
   {
      char precon[512];
      snprintf(precon, sizeof(precon),
               "  mgr:\n    precision: %s\n    level:\n      0:\n"
               "        f_dofs: [2]\n        f_relaxation: jacobi\n"
               "        coarse_level_type: user\n      1:\n        f_dofs: [1]\n"
               "        f_relaxation: jacobi\n        coarse_level_type: rap\n"
               "    coarsest_level:\n      amg:\n        max_iter: 1\n",
               precisions[p]);
      HYPREDRV_t     obj    = precision_object(precon);
      HYPRE_IJMatrix matrix = precision_matrix(3, 20, 0, 1.0, NULL);
      HYPRE_IJMatrix schur  = precision_matrix(2, 20, 0, 1.0, NULL);
      HYPRE_IJVector b      = create_const_vector(MPI_COMM_WORLD, rank * 60, 60, 1.0);
      ASSERT_EQ(HYPREDRV_LinearSystemSetMatrix(obj, (HYPRE_Matrix)matrix), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetRHS(obj, (HYPRE_Vector)b), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetDofmap(obj, 60, dofmap), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_LinearSystemSetAuxMatrix(obj, HYPREDRV_AUX_MAT_COARSE_SCHUR,
                                                  (HYPRE_Matrix)schur),
                ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconCreate(obj), ERROR_NONE);
      ASSERT_EQ(HYPREDRV_PreconSetup(obj), ERROR_NONE);
      for (int k = 0; k < 2; k++)
      {
         if (k) precision_matrix(2, 20, 0, 1.5, schur);
         HYPRE_IJVector x   = create_const_vector(MPI_COMM_WORLD, rank * 60, 60, 0.0);
         void          *par = NULL;
         HYPRE_Real     dot = 0.0;
         ASSERT_EQ(HYPREDRV_PreconApply(obj, (HYPRE_Vector)b, (HYPRE_Vector)x),
                   ERROR_NONE);
         ASSERT_EQ(HYPRE_IJVectorGetObject(x, &par), 0);
         ASSERT_EQ(
            HYPRE_ParVectorInnerProd((HYPRE_ParVector)par, (HYPRE_ParVector)par, &dot),
            0);
         HYPRE_IJVectorDestroy(x);
         if (!p) expected[k] = sqrt((double)dot);
         ASSERT_EQ_DOUBLE(sqrt((double)dot), expected[k], 1.0e-4 * expected[k]);
      }
      ASSERT_TRUE(fabs(expected[1] - expected[0]) > 1.0e-3 * expected[0]);
      ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
      HYPRE_IJMatrixDestroy(matrix);
      HYPRE_IJMatrixDestroy(schur);
      HYPRE_IJVectorDestroy(b);
   }
}
#endif

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);
#if defined(HYPRE_USING_GPU) && HYPRE_CHECK_MIN_VERSION(22100, 0)
   ASSERT_EQ(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), 0);
   ASSERT_EQ(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), 0);
#endif
   int rank = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   if (rank == 0)
   {
      RUN_TEST(test_csr_solves_validation_and_ownership);
      RUN_TEST(test_solution_ownership_aliases_and_validation);
      RUN_TEST(test_solution_generated_file_storage_and_warm_start);
      RUN_TEST(test_state_vectors_serial);
      RUN_TEST(test_nullspace_serial);
      RUN_TEST(test_aux_operators_serial);
      RUN_TEST(test_aux_solver_replaced_matrix);
      RUN_TEST(test_dofmap_serial);
   }
   MPI_Barrier(MPI_COMM_WORLD);

   RUN_TEST(test_csr_mpi_collective_and_solve);
   RUN_TEST(test_solution_mpi_replacement);
   RUN_TEST(test_state_vectors_mpi_empty_rank);
   RUN_TEST(test_nullspace_mpi_empty_rank);
   RUN_TEST(test_aux_operators_mpi_registration);
   RUN_TEST(test_dofmap_mpi_collective_and_invalidation);
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   RUN_TEST(test_precision_reuse_across_ranks);
   RUN_TEST(test_precision_mgr_component_reuse);
   RUN_TEST(test_precision_apply_updated_coarse_matrix);
#endif

   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
   MPI_Finalize();
   return 0;
}
