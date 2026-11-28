/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_SMG_HEADER
#define HYPREDRV_SMG_HEADER

#include "internal/structured.h"

/*--------------------------------------------------------------------------
 * Struct SMG arguments struct (linear_system.interface: struct), shared by the
 * standalone-solver and preconditioner roles
 *--------------------------------------------------------------------------*/

typedef struct SMG_args_struct
{
   HYPRE_Int  max_iter;
   HYPRE_Int  print_level;
   HYPRE_Int  logging;
   HYPRE_Int  rel_change;
   HYPRE_Int  memory_use;
   HYPRE_Int  num_pre_relax;
   HYPRE_Int  num_post_relax;
   HYPRE_Real relative_tol;
} SMG_args;

/*--------------------------------------------------------------------------
 * Public prototypes
 *--------------------------------------------------------------------------*/

HYPREDRV_DECLARE_STRUCTURED_METHOD(SMG)

#endif /* HYPREDRV_SMG_HEADER */
