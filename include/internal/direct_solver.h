/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef DIRECT_SOLVER_HEADER
#define DIRECT_SOLVER_HEADER

#include "HYPRE_parcsr_ls.h"
#include "internal/yaml.h"

typedef enum
{
   DIRECT_REUSE_NONE,
   DIRECT_REUSE_ORDERING,
   DIRECT_REUSE_SYMBOLIC,
   DIRECT_REUSE_FACTORS
} DirectReuse;

typedef struct
{
   DirectReuse reuse;
   HYPRE_Real  relative_tol;
} DirectOptions;

#define DIRECT_DEFAULT_TOL 1.0e-8
#define DIRECT_DEFAULT_OPTIONS ((DirectOptions){DIRECT_REUSE_NONE, DIRECT_DEFAULT_TOL})

/* MUMPS has no ordering-only reuse. The two maps share one array. */
extern const StrIntMapArray hypredrv_DirectReuseAny, hypredrv_DirectReuseNoOrdering;

/* The adapter keeps unchanged factors without calling the backend, so
 * backends never receive DIRECT_KEEP. */
typedef enum
{
   DIRECT_FRESH,
   DIRECT_ORDERING,
   DIRECT_SYMBOLIC,
   DIRECT_KEEP
} DirectAction;

typedef struct
{
   HYPRE_BigInt  n, first;
   HYPRE_Int     rows;
   size_t        nnz;
   size_t       *rowptr;
   HYPRE_BigInt *colind;
   double       *values;
} DirectMatrix;

/* Backends own their native representations. The packed arrays remain owned
 * by the caller and are valid only for the duration of setup. The device flag
 * reports hypre's execution policy; backends with accelerator support enable
 * their native offload for it. Native inputs and outputs remain host arrays. */
typedef struct
{
   const char *name;
   const char *enable_option;
   bool        available;
   bool (*setup)(void **, MPI_Comm, const void *, const DirectMatrix *, DirectAction,
                 bool device);
   bool (*solve)(void *, MPI_Comm, const double *, double *);
   void (*destroy)(void **);
   bool (*refresh)(const void *);
} DirectBackend;

bool hypredrv_DirectParseCommon(DirectOptions *, YAMLnode *, const StrIntMapArray *);

void hypredrv_DirectCreate(const DirectBackend *, const DirectOptions *, const void *,
                           size_t, HYPRE_Solver *);
HYPRE_Int hypredrv_DirectSetup(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector,
                               HYPRE_ParVector);
HYPRE_Int hypredrv_DirectSolve(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector,
                               HYPRE_ParVector);
HYPRE_Int hypredrv_DirectDestroy(HYPRE_Solver);
bool      hypredrv_DirectRelease(HYPRE_Solver);
bool      hypredrv_DirectValidateSystem(HYPRE_Solver, MPI_Comm, HYPRE_ParCSRMatrix,
                                        HYPRE_ParVector, HYPRE_ParVector, bool);

#endif
