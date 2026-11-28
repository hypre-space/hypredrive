/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_SPLIT_HEADER
#define HYPREDRV_SPLIT_HEADER

#include "internal/structured.h"

/*--------------------------------------------------------------------------
 * SStruct Split arguments struct (linear_system.interface: sstruct), shared by the
 * standalone-solver and preconditioner roles
 *--------------------------------------------------------------------------*/

typedef struct Split_args_struct
{
   HYPRE_Int  max_iter;
   HYPRE_Int  print_level;
   HYPRE_Int  logging;
   HYPRE_Int  struct_solver; /* HYPRE_SMG, HYPRE_PFMG or HYPRE_Jacobi */
   HYPRE_Real relative_tol;
} Split_args;

/*--------------------------------------------------------------------------
 * Public prototypes
 *--------------------------------------------------------------------------*/

HYPREDRV_DECLARE_STRUCTURED_METHOD(Split)

#endif /* HYPREDRV_SPLIT_HEADER */
