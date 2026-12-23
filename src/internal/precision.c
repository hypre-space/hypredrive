/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/precision.h"
#include <stdio.h>
#include <string.h>
#include "_hypre_parcsr_mv.h"
#include "internal/utils.h"
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
#include "HYPRE_parcsr_mv_mp.h"
#endif

/* Only the precisions this build can run: without runtime-precision support that is
 * the one hypre was built for. */
static const StrIntMap k_precision_pairs[] = {
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   {"single", (int)HYPRE_REAL_SINGLE},
   {"double", (int)HYPRE_REAL_DOUBLE},
   {"longdouble", (int)HYPRE_REAL_LONGDOUBLE},
#elif defined(HYPRE_SINGLE)
   {"single", (int)HYPRE_REAL_SINGLE},
#elif defined(HYPRE_LONG_DOUBLE)
   {"longdouble", (int)HYPRE_REAL_LONGDOUBLE},
#else
   {"double", (int)HYPRE_REAL_DOUBLE},
#endif
};
const StrIntMapArray hypredrv_PrecisionMap = {
   k_precision_pairs, sizeof(k_precision_pairs) / sizeof(k_precision_pairs[0])};

HYPRE_Precision
hypredrv_PrecisionPush(HYPRE_Precision precision)
{
   HYPRE_Precision previous = HYPRE_OBJECT_PRECISION;
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   HYPRE_GetGlobalPrecision(&previous);
   HYPRE_SetGlobalPrecision(precision);
#else
   (void)precision;
#endif
   return previous;
}

void
hypredrv_PrecisionPop(HYPRE_Precision previous)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   HYPRE_SetGlobalPrecision(previous);
#else
   (void)previous;
#endif
}

HYPRE_Precision
hypredrv_PrecisionActive(void)
{
   HYPRE_Precision active = hypredrv_PrecisionPush(HYPRE_OBJECT_PRECISION);
   hypredrv_PrecisionPop(active);
   return active;
}

HYPRE_Int
hypredrv_PrecisionPrintLevel(HYPRE_Int print_level)
{
   if (print_level == 0 || HYPRE_OBJECT_PRECISION == HYPRE_REAL_LONGDOUBLE ||
       hypredrv_PrecisionActive() != HYPRE_REAL_LONGDOUBLE)
      return print_level;
   static bool warned = false;
   int         rank   = 0;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   if (!warned && rank == 0)
      fprintf(stderr, "[HYPREDRV] warning: print_level is ignored for long double "
                      "preconditioners: hypre does not print their statistics "
                      "correctly.\n");
   warned = true;
   return 0;
}

void
hypredrv_PrecisionMatrixDestroy(HYPRE_ParCSRMatrix *matrix)
{
   if (!*matrix) return;
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   HYPRE_Precision previous =
      hypredrv_PrecisionPush(hypre_ParCSRMatrixPrecision((hypre_ParCSRMatrix *)*matrix));
   HYPRE_ParCSRMatrixDestroy(*matrix);
   hypredrv_PrecisionPop(previous);
#else
   HYPRE_ParCSRMatrixDestroy(*matrix);
#endif
   *matrix = NULL;
}

void
hypredrv_PrecisionVectorDestroy(HYPRE_ParVector *vector)
{
   if (!*vector) return;
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   HYPRE_Precision previous =
      hypredrv_PrecisionPush(hypre_ParVectorPrecision((hypre_ParVector *)*vector));
   HYPRE_ParVectorDestroy(*vector);
   hypredrv_PrecisionPop(previous);
#else
   HYPRE_ParVectorDestroy(*vector);
#endif
   *vector = NULL;
}

#ifdef HYPREDRV_HAVE_MIXED_PRECISION
static bool
SameInts(const HYPRE_Int *a, const HYPRE_Int *b, HYPRE_Int n)
{
   return (bool)(n <= 0 || (a && b && memcmp(a, b, (size_t)n * sizeof(*a)) == 0));
}

/* hypre's mixed-precision copy overwrites the row pointers, column indices and
 * nonzero-row list of the destination without resizing them, so it needs exactly the
 * same pattern. Device-resident indices count as different: a new clone is safe. */
static bool
CSRSamePattern(const hypre_CSRMatrix *a, const hypre_CSRMatrix *b)
{
   HYPRE_Int rows = hypre_CSRMatrixNumRows(a), nnz = hypre_CSRMatrixNumNonzeros(a);
   HYPRE_Int nrownnz = hypre_CSRMatrixNumRownnz(a);
   return (bool)(rows == hypre_CSRMatrixNumRows(b) &&
                 hypre_CSRMatrixNumCols(a) == hypre_CSRMatrixNumCols(b) &&
                 nnz == hypre_CSRMatrixNumNonzeros(b) &&
                 nrownnz == hypre_CSRMatrixNumRownnz(b) &&
                 hypre_GetActualMemLocation(hypre_CSRMatrixMemoryLocation(a)) ==
                    hypre_MEMORY_HOST &&
                 hypre_GetActualMemLocation(hypre_CSRMatrixMemoryLocation(b)) ==
                    hypre_MEMORY_HOST &&
                 SameInts(hypre_CSRMatrixI(a), hypre_CSRMatrixI(b), rows + 1) &&
                 SameInts(hypre_CSRMatrixJ(a), hypre_CSRMatrixJ(b), nnz) &&
                 SameInts(hypre_CSRMatrixRownnz(a), hypre_CSRMatrixRownnz(b),
                          hypre_CSRMatrixRownnz(a) ? nrownnz : 0));
}

/* Same local pattern, row range and off-processor columns, so the communication
 * package built for one serves the other. */
static bool
ParCSRSamePattern(hypre_ParCSRMatrix *a, hypre_ParCSRMatrix *b)
{
   HYPRE_Int ncols_offd = hypre_CSRMatrixNumCols(hypre_ParCSRMatrixOffd(a));
   if (hypre_ParCSRMatrixFirstRowIndex(a) != hypre_ParCSRMatrixFirstRowIndex(b) ||
       hypre_ParCSRMatrixFirstColDiag(a) != hypre_ParCSRMatrixFirstColDiag(b) ||
       hypre_ParCSRMatrixGlobalNumRows(a) != hypre_ParCSRMatrixGlobalNumRows(b) ||
       hypre_ParCSRMatrixGlobalNumCols(a) != hypre_ParCSRMatrixGlobalNumCols(b) ||
       !CSRSamePattern(hypre_ParCSRMatrixDiag(a), hypre_ParCSRMatrixDiag(b)) ||
       !CSRSamePattern(hypre_ParCSRMatrixOffd(a), hypre_ParCSRMatrixOffd(b)))
      return false;
   return (bool)(ncols_offd <= 0 ||
                 (hypre_ParCSRMatrixColMapOffd(a) && hypre_ParCSRMatrixColMapOffd(b) &&
                  memcmp(hypre_ParCSRMatrixColMapOffd(a), hypre_ParCSRMatrixColMapOffd(b),
                         (size_t)ncols_offd * sizeof(HYPRE_BigInt)) == 0));
}

HYPRE_ParCSRMatrix
hypredrv_PrecisionMatrixClone(MPI_Comm comm, HYPRE_ParCSRMatrix src,
                              HYPRE_Precision precision)
{
   /* hypre's conversion reads the row pointers on the host. */
   if (!hypredrv_CommAllOk(comm,
                           hypre_GetActualMemLocation(hypre_ParCSRMatrixMemoryLocation(
                              (hypre_ParCSRMatrix *)src)) != hypre_MEMORY_DEVICE))
   {
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "hypre cannot convert a matrix in GPU memory to another "
                         "precision: remove the preconditioner precision or set "
                         "general.exec_policy to host");
      return NULL;
   }
   HYPRE_ParCSRMatrix clone = HYPRE_ParCSRMatrixClone_mp(src, precision);
   if (!hypredrv_CommAllOk(comm, clone != NULL))
   {
      hypredrv_PrecisionMatrixDestroy(&clone);
      return NULL;
   }
   if (!hypre_ParCSRMatrixCommPkg((hypre_ParCSRMatrix *)clone))
      hypre_MatvecCommPkgCreate((hypre_ParCSRMatrix *)clone);
   return clone;
}

PrecisionRefresh
hypredrv_PrecisionMatrixRefresh(MPI_Comm comm, HYPRE_ParCSRMatrix src,
                                HYPRE_ParCSRMatrix *dst, HYPRE_ParCSRMatrix *retired)
{
   if (!hypredrv_CommAllOk(comm, src && *dst)) return PRECISION_REFRESH_FAILED;
   if (hypredrv_CommAllOk(comm, (int)ParCSRSamePattern((hypre_ParCSRMatrix *)src,
                                                       (hypre_ParCSRMatrix *)*dst)))
   {
      HYPRE_ParCSRMatrixCopy_mp(src, *dst);
      return PRECISION_REFRESH_COPIED;
   }
   HYPRE_ParCSRMatrix clone = hypredrv_PrecisionMatrixClone(
      comm, src, hypre_ParCSRMatrixPrecision((hypre_ParCSRMatrix *)*dst));
   if (!clone) return PRECISION_REFRESH_FAILED;
   if (retired)
   {
      if (*retired) hypredrv_PrecisionMatrixDestroy(dst);
      else *retired = *dst;
      *dst = clone;
      return PRECISION_REFRESH_REBUILT;
   }
   /* The holder identifies `*dst` by address (hypre's MGR frees a coarse matrix whose
    * address is no longer the registered one): swap the contents instead. */
   hypre_ParCSRMatrix swap      = *(hypre_ParCSRMatrix *)*dst;
   *(hypre_ParCSRMatrix *)*dst  = *(hypre_ParCSRMatrix *)clone;
   *(hypre_ParCSRMatrix *)clone = swap;
   hypredrv_PrecisionMatrixDestroy(&clone);
   return PRECISION_REFRESH_REBUILT;
}
#endif
