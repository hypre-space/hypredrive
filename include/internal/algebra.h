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
#include "internal/compatibility.h"
#include "internal/containers.h"

/* Kind of the handles an object takes (linear_system.interface). A HYPRE_Matrix or
 * HYPRE_Vector does not identify its type, so the kind travels with every handle
 * and decides which hypre family reads it. */
typedef enum
{
   HYPREDRV_INTERFACE_IJ,     /* HYPRE_IJMatrix / HYPRE_IJVector (ParCSR) */
   HYPREDRV_INTERFACE_STRUCT, /* HYPRE_StructMatrix / HYPRE_StructVector */
   HYPREDRV_INTERFACE_SSTRUCT /* HYPRE_SStructMatrix / HYPRE_SStructVector */
} hypredrv_Interface;

/* YAML values of linear_system.interface this build can run. */
extern const StrIntMapArray hypredrv_InterfaceMap;
const char                 *hypredrv_InterfaceName(hypredrv_Interface);

static inline bool
hypredrv_InterfaceIsStructured(hypredrv_Interface kind)
{
   return (bool)(kind != HYPREDRV_INTERFACE_IJ);
}

/* NULL handles are ignored. */
void hypredrv_AlgebraVectorDestroy(hypredrv_Interface, HYPRE_Vector);
void hypredrv_AlgebraMatrixDestroy(hypredrv_Interface, HYPRE_Matrix);

/* Struct/SStruct handles only; each returns the hypre error code. */
HYPRE_Int hypredrv_AlgebraVectorCreateLike(hypredrv_Interface, HYPRE_Vector like,
                                           HYPRE_Vector *created); /* zero-filled */
HYPRE_Int hypredrv_AlgebraVectorFill(hypredrv_Interface, HYPRE_Vector, HYPRE_Complex);
HYPRE_Int hypredrv_AlgebraVectorCopy(hypredrv_Interface, HYPRE_Vector x, HYPRE_Vector y);
/* Point hypre's global memory location and execution policy at a Struct/SStruct
 * vector's; every operation above does. */
void                 hypredrv_AlgebraUseLocationOf(hypredrv_Interface, HYPRE_Vector);
HYPRE_MemoryLocation hypredrv_AlgebraVectorMemoryLocation(hypredrv_Interface,
                                                          HYPRE_Vector);
HYPRE_MemoryLocation hypredrv_AlgebraMatrixMemoryLocation(hypredrv_Interface,
                                                          HYPRE_Matrix);

/* Rank-local admission of Struct/SStruct handles: NULL when usable, or a static
 * description of the first problem (communicator not congruent with `comm`, storage
 * other than HYPRE_SSTRUCT, non-square operator, missing grid or data). IJ handles
 * have their own ingress checks and always pass. */
const char *hypredrv_AlgebraMatrixProblem(hypredrv_Interface, MPI_Comm, HYPRE_Matrix);
const char *hypredrv_AlgebraVectorProblem(hypredrv_Interface, MPI_Comm, HYPRE_Vector);

/* Rank-local layout compatibility: same grid (equal boxes and variables), ghost
 * layout and memory location. NULL when compatible or when a handle is NULL. */
const char *hypredrv_AlgebraVectorsMismatch(hypredrv_Interface, HYPRE_Vector,
                                            HYPRE_Vector);
const char *hypredrv_AlgebraMatrixVectorMismatch(hypredrv_Interface, HYPRE_Matrix,
                                                 HYPRE_Vector);
const char *hypredrv_AlgebraMatricesMismatch(hypredrv_Interface, HYPRE_Matrix,
                                             HYPRE_Matrix);

/* SStruct method admission: SysPFMG reads one part of cell-centered variables,
 * SSAMG one variable per part. NULL when the operator is admissible. */
const char *hypredrv_AlgebraSysPFMGProblem(HYPRE_Matrix);
const char *hypredrv_AlgebraSSAMGProblem(HYPRE_Matrix);
const char *hypredrv_AlgebraDiagonalProblem(HYPRE_Matrix);

/* L2 norms for every kind. `work` caches the residual vector between calls (the
 * caller destroys it with hypredrv_AlgebraVectorDestroy). A failure records an error
 * and yields -1. Collective. */
void hypredrv_AlgebraVectorNormL2(hypredrv_Interface, HYPRE_Vector, double *norm);
void hypredrv_AlgebraResidualNormL2(hypredrv_Interface, HYPRE_Matrix A, HYPRE_Vector b,
                                    HYPRE_Vector x, HYPRE_Vector *work, double *norm);
void hypredrv_AlgebraErrorNormL2(hypredrv_Interface, HYPRE_Vector reference,
                                 HYPRE_Vector x, double *norm);

#endif /* HYPREDRV_ALGEBRA_HEADER */
