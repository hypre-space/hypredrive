/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef PRECISION_HEADER
#define PRECISION_HEADER

#include <mpi.h>
#include <stdbool.h>
#include "HYPRE_parcsr_mv.h"
#include "internal/compatibility.h"
#include "internal/containers.h"

/* Runtime precision of a ParCSR preconditioner. Every method struct holds this field at
 * the same place, after max_iter and tolerance (see PRECISION_FIELD), so
 * `precon_args.amg.precision` reads the active method's value. Struct/SStruct methods
 * have none. */
extern const StrIntMapArray hypredrv_PrecisionMap;

#define PRECISION_FIELD(_X, _s)                              \
   _X(_s, precision, FIELD_INT, .i = HYPRE_OBJECT_PRECISION, \
      .values = &hypredrv_PrecisionMap)

/* Global hypre precision guard. Push returns the previous precision for the matching
 * Pop; both are no-ops without runtime-precision support. */
HYPRE_Precision hypredrv_PrecisionPush(HYPRE_Precision);
void            hypredrv_PrecisionPop(HYPRE_Precision);
HYPRE_Precision hypredrv_PrecisionActive(void);

/* Print level for an object created at the active precision: hypre prints garbage
 * statistics (and, for MGR, without bound) at long double, so they are switched off. */
HYPRE_Int hypredrv_PrecisionPrintLevel(HYPRE_Int);

/* Destroy an object under the precision it is stored at. */
void hypredrv_PrecisionMatrixDestroy(HYPRE_ParCSRMatrix *);
void hypredrv_PrecisionVectorDestroy(HYPRE_ParVector *);

#ifdef HYPREDRV_HAVE_MIXED_PRECISION
/* Clone of a matrix at a precision, with the communication package hypre's relaxation
 * reads without creating it. NULL on every rank when it failed on any, or for a matrix
 * in device memory, which hypre cannot convert. Collective. */
HYPRE_ParCSRMatrix hypredrv_PrecisionMatrixClone(MPI_Comm, HYPRE_ParCSRMatrix,
                                                 HYPRE_Precision);

typedef enum
{
   PRECISION_REFRESH_FAILED,
   PRECISION_REFRESH_COPIED,
   PRECISION_REFRESH_REBUILT
} PrecisionRefresh;

/* Bring the converted copy `*dst` up to date with `src`. With the same sparsity on
 * every rank the entries are copied in place. Otherwise the contents are rebuilt from a
 * new clone: without `retired`, `*dst` keeps its address (for holders that identify it
 * by address); with it, `*dst` becomes the clone and the old copy moves to `*retired`
 * (for holders that may still read it). A copy already retired stays: it is the one the
 * holders were set up on, and the one replaced now is dropped. Collective; FAILED leaves
 * `*dst` as it was, when a matrix is missing or a clone failed on any rank. */
PrecisionRefresh hypredrv_PrecisionMatrixRefresh(MPI_Comm, HYPRE_ParCSRMatrix src,
                                                 HYPRE_ParCSRMatrix *dst,
                                                 HYPRE_ParCSRMatrix *retired);
#endif

#endif /* PRECISION_HEADER */
