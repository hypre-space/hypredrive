/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_SYSPFMG_HEADER
#define HYPREDRV_SYSPFMG_HEADER

#include "internal/structured.h"

/*--------------------------------------------------------------------------
 * SStruct SysPFMG arguments struct (linear_system.interface: sstruct), shared by the
 * standalone-solver and preconditioner roles
 *--------------------------------------------------------------------------*/

typedef struct SysPFMG_args_struct
{
   HYPRE_Int  max_iter;
   HYPRE_Int  print_level;
   HYPRE_Int  logging;
   HYPRE_Int  rel_change;
   HYPRE_Int  relax_type;
   HYPRE_Int  num_pre_relax;
   HYPRE_Int  num_post_relax;
   HYPRE_Int  skip_relax;
   HYPRE_Real relative_tol;
   HYPRE_Real jacobi_weight; /* negative: hypre's computed weight */
} SysPFMG_args;

/*--------------------------------------------------------------------------
 * Public prototypes
 *--------------------------------------------------------------------------*/

HYPREDRV_DECLARE_STRUCTURED_METHOD(SysPFMG)

/* Rank-local method admission, which hypre leaves to the caller: SysPFMG reads
 * part 0 only and assumes cell-centered variables. Returns NULL when the
 * operator is admissible, or a static description of the violated restriction. */
const char *hypredrv_SysPFMGMatrixProblem(HYPRE_Matrix);

#endif /* HYPREDRV_SYSPFMG_HEADER */
