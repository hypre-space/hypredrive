/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "HYPREDRV.h"
#include "internal/bridge_row_bounds.h"

_Static_assert(HYPRE_MEMORY_UNDEFINED == -1 && HYPRE_MEMORY_HOST == 0 &&
                  HYPRE_MEMORY_DEVICE == 1,
               "Fortran memory-location constants must match hypre");

_Static_assert(((HYPRE_BigInt)-1) < (HYPRE_BigInt)0,
               "HYPREDRV Fortran bridge requires signed HYPRE_BigInt");
_Static_assert(sizeof(HYPRE_Real) == sizeof(double),
               "HYPREDRV Fortran bridge requires HYPRE_Real to use the C double ABI");
_Static_assert(sizeof(HYPRE_Complex) == sizeof(double),
               "HYPREDRV Fortran bridge requires real HYPRE_Complex storage");

static uint32_t
hypredrv_fortran_bigint_from_i64(int64_t value, const char *name, HYPRE_BigInt *out)
{
   if (!hypredrv_BigIntFromI64(value, out))
   {
      char message[256];
      int  n = snprintf(message, sizeof(message),
                        "%s=%lld is outside the active HYPRE_BigInt range", name,
                        (long long)value);
      if (n < 0 || (size_t)n >= sizeof(message))
      {
         (void)snprintf(message, sizeof(message),
                        "value is outside the active HYPRE_BigInt range");
      }
      return HYPREDRV_ErrorInvalidValue(message);
   }
   return HYPREDRV_SUCCESS;
}

/* Rows in [row_start, row_end], or -1 for an invalid range; overflow-free for any
 * int64 input. */
static int64_t
hypredrv_fortran_num_rows(int64_t row_start, int64_t row_end)
{
   if (row_end < row_start)
   {
      return -1;
   }
   uint64_t span = (uint64_t)row_end - (uint64_t)row_start; /* exact when end >= start */
   return (span >= (uint64_t)INT64_MAX) ? -1 : (int64_t)span + 1;
}

size_t
HYPREDRV_FortranBigIntSize(void)
{
   return sizeof(HYPRE_BigInt);
}

void
HYPREDRV_FortranAbort(int code)
{
   int initialized = 0;
   int finalized   = 0;
   if (MPI_Initialized(&initialized) == MPI_SUCCESS && initialized &&
       MPI_Finalized(&finalized) == MPI_SUCCESS && !finalized)
   {
      (void)MPI_Abort(MPI_COMM_WORLD, code);
   }
   exit(code);
}

uint32_t
HYPREDRV_FortranCreate(MPI_Fint fcomm, HYPREDRV_t *hypredrv_ptr)
{
   return HYPREDRV_Create(MPI_Comm_f2c(fcomm), hypredrv_ptr);
}

uint32_t
HYPREDRV_FortranPrintLibInfo(MPI_Fint fcomm, int print_datetime)
{
   return HYPREDRV_PrintLibInfo(MPI_Comm_f2c(fcomm), print_datetime);
}

uint32_t
HYPREDRV_FortranPrintSystemInfo(MPI_Fint fcomm)
{
   return HYPREDRV_PrintSystemInfo(MPI_Comm_f2c(fcomm));
}

uint32_t
HYPREDRV_FortranPrintExitInfo(MPI_Fint fcomm, const char *argv0)
{
   return HYPREDRV_PrintExitInfo(MPI_Comm_f2c(fcomm), argv0);
}

uint32_t
HYPREDRV_FortranLinearSystemSetMatrixFromCSR(HYPREDRV_t hypredrv, int64_t row_start_in,
                                             int64_t row_end_in, const int64_t *indptr_in,
                                             int64_t           indptr_len,
                                             const int64_t    *col_indices_in,
                                             int64_t           col_indices_len,
                                             const HYPRE_Real *data, int64_t data_len)
{
   HYPRE_BigInt row_start;
   HYPRE_BigInt row_end;
   uint32_t     ierr = hypredrv_BridgeRowBoundsFromI64(
      row_start_in, row_end_in, &row_start, &row_end, hypredrv_fortran_bigint_from_i64);
   if (ierr)
   {
      return ierr;
   }

   if (indptr_len <= 0 || col_indices_len < 0 || data_len < 0 ||
       col_indices_len != data_len)
   {
      return HYPREDRV_ErrorInvalidValue("invalid Fortran CSR buffer lengths");
   }

   /* Validate pointers before dereferencing indptr below. */
   if (indptr_in == NULL ||
       (col_indices_len > 0 && (col_indices_in == NULL || data == NULL)))
   {
      return HYPREDRV_ErrorInvalidValue("Fortran CSR input pointer is NULL");
   }

   int64_t nrows = hypredrv_fortran_num_rows(row_start_in, row_end_in);
   if (nrows <= 0 || indptr_len - 1 != nrows)
   {
      return HYPREDRV_ErrorInvalidValue(
         "Fortran CSR indptr length does not match row range");
   }

   if (indptr_in[0] != 0 || indptr_in[indptr_len - 1] != col_indices_len)
   {
      return HYPREDRV_ErrorInvalidValue(
         "Fortran CSR input must use normalized indptr[0]=0 and matching nnz length");
   }

   HYPRE_BigInt *indptr = NULL;
   HYPRE_BigInt *cols   = NULL;

   indptr = (HYPRE_BigInt *)malloc((size_t)indptr_len * sizeof(*indptr));
   if (!indptr)
   {
      return HYPREDRV_ErrorInvalidValue(
         "failed to allocate Fortran CSR indptr conversion buffer");
   }
   for (int64_t i = 0; i < indptr_len; i++)
   {
      ierr = hypredrv_fortran_bigint_from_i64(indptr_in[i], "indptr", &indptr[i]);
      if (ierr)
      {
         free(indptr);
         return ierr;
      }
   }

   if (col_indices_len > 0)
   {
      cols = (HYPRE_BigInt *)malloc((size_t)col_indices_len * sizeof(*cols));
      if (!cols)
      {
         free(indptr);
         return HYPREDRV_ErrorInvalidValue(
            "failed to allocate Fortran CSR column conversion buffer");
      }
      for (int64_t i = 0; i < col_indices_len; i++)
      {
         ierr =
            hypredrv_fortran_bigint_from_i64(col_indices_in[i], "col_indices", &cols[i]);
         if (ierr)
         {
            free(cols);
            free(indptr);
            return ierr;
         }
      }
   }

   ierr = HYPREDRV_LinearSystemSetMatrixFromCSR(hypredrv, row_start, row_end, indptr,
                                                cols, data);
   free(cols);
   free(indptr);
   return ierr;
}

uint32_t
HYPREDRV_FortranLinearSystemSetRHSFromArray(HYPREDRV_t hypredrv, int64_t row_start_in,
                                            int64_t row_end_in, const HYPRE_Real *values,
                                            int64_t values_len)
{
   HYPRE_BigInt row_start;
   HYPRE_BigInt row_end;
   uint32_t     ierr = hypredrv_BridgeRowBoundsFromI64(
      row_start_in, row_end_in, &row_start, &row_end, hypredrv_fortran_bigint_from_i64);
   if (ierr)
   {
      return ierr;
   }

   int64_t nrows = hypredrv_fortran_num_rows(row_start_in, row_end_in);
   if (nrows <= 0 || values_len != nrows)
   {
      return HYPREDRV_ErrorInvalidValue("Fortran RHS length does not match row range");
   }

   return HYPREDRV_LinearSystemSetRHSFromArray(hypredrv, row_start, row_end, values);
}

uint32_t
HYPREDRV_FortranLinearSystemGetSolutionLength(HYPREDRV_t hypredrv, int64_t *length_out)
{
   if (length_out == NULL)
   {
      return HYPREDRV_ErrorInvalidValue("solution length output pointer is NULL");
   }
   HYPRE_BigInt length;
   uint32_t     ierr = HYPREDRV_LinearSystemGetSolutionLength(hypredrv, &length);
   if (ierr)
   {
      return ierr;
   }
   *length_out = (int64_t)length;
   return HYPREDRV_SUCCESS;
}

/** Copy a local solution into Fortran-owned host storage using a portable count. */
uint32_t
HYPREDRV_FortranLinearSystemCopySolutionValues(HYPREDRV_t hypredrv, int64_t count_in,
                                               HYPRE_Complex *values)
{
   HYPRE_BigInt count;
   uint32_t code = hypredrv_fortran_bigint_from_i64(count_in, "solution length", &count);
   if (code) return code;
   return HYPREDRV_LinearSystemCopySolutionValues(hypredrv, count, values);
}
