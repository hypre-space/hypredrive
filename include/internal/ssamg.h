/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_SSAMG_HEADER
#define HYPREDRV_SSAMG_HEADER

#include "internal/structured.h"

/*--------------------------------------------------------------------------
 * SStruct SSAMG arguments struct (linear_system.interface: sstruct), shared by the
 * standalone-solver and preconditioner roles
 *--------------------------------------------------------------------------*/

typedef struct SSAMG_args_struct
{
   HYPRE_Int  max_iter;
   HYPRE_Int  print_level;
   HYPRE_Int  logging;
   HYPRE_Int  rel_change;
   HYPRE_Int  max_levels;
   HYPRE_Int  interp_type;
   HYPRE_Int  relax_type;
   HYPRE_Int  num_pre_relax;
   HYPRE_Int  num_post_relax;
   HYPRE_Int  num_coarse_relax;
   HYPRE_Int  skip_relax;
   HYPRE_Int  coarse_solver_type;
   HYPRE_Int  max_coarse_size;
   HYPRE_Int  non_galerkin_rap;
   HYPRE_Int  print_freq;
   HYPRE_Real relative_tol;
   HYPRE_Real relax_weight; /* negative: hypre's default weight */
} SSAMG_args;

/*--------------------------------------------------------------------------
 * Public prototypes
 *--------------------------------------------------------------------------*/

HYPREDRV_DECLARE_STRUCTURED_METHOD(SSAMG)

/* Rank-local method admission: SSAMG is admitted for one variable per part
 * (coupled multiple parts included). Returns NULL when admissible. */
const char *hypredrv_SSAMGMatrixProblem(HYPRE_Matrix);

#endif /* HYPREDRV_SSAMG_HEADER */
