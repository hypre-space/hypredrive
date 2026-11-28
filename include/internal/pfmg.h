/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_PFMG_HEADER
#define HYPREDRV_PFMG_HEADER

#include "internal/structured.h"

/*--------------------------------------------------------------------------
 * Struct PFMG arguments struct (linear_system.interface: struct), shared by the
 * standalone-solver and preconditioner roles
 *--------------------------------------------------------------------------*/

typedef struct PFMG_args_struct
{
   HYPRE_Int  max_iter;
   HYPRE_Int  print_level;
   HYPRE_Int  logging;
   HYPRE_Int  rel_change;
   HYPRE_Int  max_levels;
   HYPRE_Int  relax_type;
   HYPRE_Int  rap_type;
   HYPRE_Int  num_pre_relax;
   HYPRE_Int  num_post_relax;
   HYPRE_Int  skip_relax;
   HYPRE_Real relative_tol;
   HYPRE_Real jacobi_weight; /* negative: hypre's computed weight */
} PFMG_args;

/*--------------------------------------------------------------------------
 * Public prototypes
 *--------------------------------------------------------------------------*/

HYPREDRV_DECLARE_STRUCTURED_METHOD(PFMG)

#endif /* HYPREDRV_PFMG_HEADER */
