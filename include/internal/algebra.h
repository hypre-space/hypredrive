/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_ALGEBRA_HEADER
#define HYPREDRV_ALGEBRA_HEADER

#include <mpi.h>
#include <stdbool.h>
#include "HYPRE.h"
#include "HYPRE_krylov.h"
#include "HYPRE_utilities.h"
#include "internal/compatibility.h"

/* Attachment interface selected by `linear_system.interface`. The kind is a
 * caller contract recorded with every attached handle: opaque HYPRE_Matrix and
 * HYPRE_Vector handles do not identify their type, so nothing here probes one
 * family's handle through another family's accessors. */
typedef enum
{
   HYPREDRV_INTERFACE_IJ = 0, /* HYPRE_IJMatrix / HYPRE_IJVector (ParCSR) */
   HYPREDRV_INTERFACE_STRUCT, /* HYPRE_StructMatrix / HYPRE_StructVector */
   HYPREDRV_INTERFACE_SSTRUCT /* HYPRE_SStructMatrix / HYPRE_SStructVector */
} hypredrv_Interface;

const char *hypredrv_InterfaceName(hypredrv_Interface);

static inline bool
hypredrv_InterfaceIsStructured(hypredrv_Interface kind)
{
   return (bool)(kind != HYPREDRV_INTERFACE_IJ);
}

/* Nonzero when this build can execute the interface (IJ always; Struct/SStruct
 * need hypre >= 3.0.0). */
int hypredrv_InterfaceIsAvailable(hypredrv_Interface);

/* Fixed implementations of the few object operations the solve lifecycle
 * needs. Every routine receives non-NULL handles of the stated kind and returns
 * the hypre error code of its hypre calls. An interface this build cannot
 * execute returns HYPRE_ERROR_GENERIC without touching the handles. */

/* Create a zero vector with the layout, ghosts and memory location of `like`. */
HYPRE_Int hypredrv_AlgebraVectorCreateLike(hypredrv_Interface, HYPRE_Vector like,
                                           HYPRE_Vector *created);
HYPRE_Int hypredrv_AlgebraVectorFill(hypredrv_Interface, HYPRE_Vector, HYPRE_Complex);
/* y = x */
HYPRE_Int hypredrv_AlgebraVectorCopy(hypredrv_Interface, HYPRE_Vector x, HYPRE_Vector y);
/* y = y + alpha * x */
HYPRE_Int hypredrv_AlgebraVectorAxpy(hypredrv_Interface, HYPRE_Complex alpha,
                                     HYPRE_Vector x, HYPRE_Vector y);
HYPRE_Int hypredrv_AlgebraVectorInnerProd(hypredrv_Interface, HYPRE_Vector x,
                                          HYPRE_Vector y, HYPRE_Real *result);
/* y = alpha * A * x + beta * y */
HYPRE_Int hypredrv_AlgebraMatvec(hypredrv_Interface, HYPRE_Complex alpha, HYPRE_Matrix A,
                                 HYPRE_Vector x, HYPRE_Complex beta, HYPRE_Vector y);
/* NULL handles are ignored. */
void hypredrv_AlgebraVectorDestroy(hypredrv_Interface, HYPRE_Vector);
void hypredrv_AlgebraMatrixDestroy(hypredrv_Interface, HYPRE_Matrix);

/* Communicator and memory location recorded by the object; MPI_COMM_NULL and
 * HYPRE_MEMORY_UNDEFINED when unavailable. */
MPI_Comm             hypredrv_AlgebraVectorComm(hypredrv_Interface, HYPRE_Vector);
MPI_Comm             hypredrv_AlgebraMatrixComm(hypredrv_Interface, HYPRE_Matrix);
HYPRE_MemoryLocation hypredrv_AlgebraVectorMemoryLocation(hypredrv_Interface,
                                                          HYPRE_Vector);
HYPRE_MemoryLocation hypredrv_AlgebraMatrixMemoryLocation(hypredrv_Interface,
                                                          HYPRE_Matrix);

/* Rank-local admission checks for Struct/SStruct (Struct/SStruct) handles; no MPI
 * collective is entered. Each returns NULL when the handle is usable, or a
 * static description of the first problem: a communicator that is not
 * congruent with `comm`, non-HYPRE_SSTRUCT storage, or a non-square operator.
 * The IJ kind is validated by its own ingress checks and always returns NULL. */
const char *hypredrv_AlgebraMatrixProblem(hypredrv_Interface, MPI_Comm comm,
                                          HYPRE_Matrix);
const char *hypredrv_AlgebraVectorProblem(hypredrv_Interface, MPI_Comm comm,
                                          HYPRE_Vector);

/* The one layout-compatibility predicate for Struct/SStruct handles (rank-local).
 * Compatible operands share a grid (pointer identity, otherwise equal boxes and
 * variables), the ghost layout, and the memory location. Returns NULL when
 * compatible, or a static description of the first difference. NULL handles
 * and the IJ kind compare as compatible. */
const char *hypredrv_AlgebraVectorsMismatch(hypredrv_Interface, HYPRE_Vector,
                                            HYPRE_Vector);
const char *hypredrv_AlgebraMatrixVectorMismatch(hypredrv_Interface, HYPRE_Matrix,
                                                 HYPRE_Vector);
const char *hypredrv_AlgebraMatricesMismatch(hypredrv_Interface, HYPRE_Matrix,
                                             HYPRE_Matrix);

/* Method admission helpers for SStruct operators (zero for other kinds). */
int hypredrv_AlgebraSStructNumParts(hypredrv_Interface, HYPRE_Matrix);
/* Nonzero when every variable of every part is cell-centered. */
int hypredrv_AlgebraSStructCellCentered(hypredrv_Interface, HYPRE_Matrix);
/* Largest number of variables on any part. */
int hypredrv_AlgebraSStructMaxVars(hypredrv_Interface, HYPRE_Matrix);

/* Global number of unknowns of the operator's range, or -1 when unavailable. */
long long hypredrv_AlgebraMatrixGlobalSize(hypredrv_Interface, HYPRE_Matrix);

/* L2 norms through the adapter. `work` caches the residual vector between calls
 * on the same system (created on first use; the caller destroys it with
 * hypredrv_AlgebraVectorDestroy). Norms are -1 and an error is recorded on
 * failure. Collective on the vectors' communicator. */
void hypredrv_AlgebraVectorNormL2(hypredrv_Interface, HYPRE_Vector, double *norm);
void hypredrv_AlgebraResidualNormL2(hypredrv_Interface, HYPRE_Matrix A, HYPRE_Vector b,
                                    HYPRE_Vector x, HYPRE_Vector *work, double *norm);
void hypredrv_AlgebraErrorNormL2(hypredrv_Interface, HYPRE_Vector reference,
                                 HYPRE_Vector x, double *norm);

#endif /* HYPREDRV_ALGEBRA_HEADER */
