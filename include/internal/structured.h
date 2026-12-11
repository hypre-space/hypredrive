/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_STRUCTURED_HEADER
#define HYPREDRV_STRUCTURED_HEADER

#include <stdbool.h>
#include "HYPRE.h"
#include "internal/algebra.h"
#include "internal/field.h"
#include "internal/gen_macros.h"

/* Struct/SStruct multigrid methods: standalone solvers or preconditioners. Every
 * arguments struct starts with max_iter, relative_tol, print_level and logging, and
 * all but Split's with rel_change: `pfmg.<field>` reads them for any method. */
typedef struct
{
   HYPRE_Int  max_iter;
   HYPRE_Real relative_tol;
   HYPRE_Int  print_level, logging, rel_change, max_levels, relax_type, rap_type;
   HYPRE_Int  num_pre_relax, num_post_relax, skip_relax;
   HYPRE_Real jacobi_weight; /* < 0: hypre's computed weight */
} PFMG_args;

typedef struct
{
   HYPRE_Int  max_iter;
   HYPRE_Real relative_tol;
   HYPRE_Int  print_level, logging, rel_change, memory_use, num_pre_relax, num_post_relax;
} SMG_args;

typedef struct
{
   HYPRE_Int  max_iter;
   HYPRE_Real relative_tol;
   HYPRE_Int  print_level, logging, rel_change, relax_type, num_pre_relax;
   HYPRE_Int  num_post_relax, skip_relax;
   HYPRE_Real jacobi_weight; /* < 0: hypre's computed weight */
} SysPFMG_args;

typedef struct
{
   HYPRE_Int  max_iter;
   HYPRE_Real relative_tol;
   HYPRE_Int  print_level, logging, struct_solver;
} Split_args;

typedef struct
{
   HYPRE_Int  max_iter;
   HYPRE_Real relative_tol;
   HYPRE_Int  print_level, logging, rel_change, max_levels, interp_type, relax_type;
   HYPRE_Int  num_pre_relax, num_post_relax, num_coarse_relax, skip_relax;
   HYPRE_Int  coarse_solver_type, max_coarse_size, non_galerkin_rap, print_freq;
   HYPRE_Real relax_weight; /* < 0: hypre's default weight */
} SSAMG_args;

typedef union
{
   PFMG_args    pfmg;
   SMG_args     smg;
   SysPFMG_args syspfmg;
   Split_args   split;
   SSAMG_args   ssamg;
} hypredrv_StructuredArgs;

typedef enum
{
   STRUCTURED_PFMG,
   STRUCTURED_SMG,
   STRUCTURED_SYSPFMG,
   STRUCTURED_SPLIT,
   STRUCTURED_SSAMG
} hypredrv_StructuredMethod;

DECLARE_SCHEMA(PFMG)
DECLARE_SCHEMA(SMG)
DECLARE_SCHEMA(SysPFMG)
DECLARE_SCHEMA(Split)
DECLARE_SCHEMA(SSAMG)

const FieldSchema *hypredrv_StructuredSchema(hypredrv_StructuredMethod);
hypredrv_Interface hypredrv_StructuredInterface(hypredrv_StructuredMethod);

/* Stopping defaults of a role: the schema defaults are a solver's (max_iter 100,
 * relative_tol 1e-6); a preconditioner applies one cycle (max_iter 1, tolerance 0). */
void hypredrv_StructuredArgsSetPreconRole(hypredrv_StructuredArgs *);

/* NULL, or a static description of the first invalid option for the role. */
const char *hypredrv_StructuredArgsProblem(hypredrv_StructuredMethod,
                                           const hypredrv_StructuredArgs *, bool solver);
/* NULL, or why the method cannot run on this operator (rank-local). */
const char *hypredrv_StructuredMatrixProblem(hypredrv_StructuredMethod, HYPRE_Matrix);

/* A solver honors the supplied initial guess; a preconditioner starts every
 * application from zero. */
void      hypredrv_StructuredCreate(hypredrv_StructuredMethod, MPI_Comm,
                                    const hypredrv_StructuredArgs *, bool solver,
                                    HYPRE_Solver *);
HYPRE_Int hypredrv_StructuredSetup(hypredrv_StructuredMethod, HYPRE_Solver, HYPRE_Matrix,
                                   HYPRE_Vector, HYPRE_Vector);
HYPRE_Int hypredrv_StructuredSolve(hypredrv_StructuredMethod, HYPRE_Solver, HYPRE_Matrix,
                                   HYPRE_Vector, HYPRE_Vector);
HYPRE_Int hypredrv_StructuredDestroy(hypredrv_StructuredMethod, HYPRE_Solver);
HYPRE_Int hypredrv_StructuredSetTol(hypredrv_StructuredMethod, HYPRE_Solver, HYPRE_Real);
HYPRE_Int hypredrv_StructuredGetNumIterations(hypredrv_StructuredMethod, HYPRE_Solver,
                                              HYPRE_Int *);

#endif /* HYPREDRV_STRUCTURED_HEADER */
