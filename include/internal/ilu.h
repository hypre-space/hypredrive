/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef ILU_HEADER
#define ILU_HEADER

#include "HYPRE_parcsr_ls.h"
#include "internal/compatibility.h"

typedef struct ILU_args_struct
{
   HYPRE_Precision precision;
   HYPRE_Int       max_iter, print_level, type, fill_level, reordering, tri_solve;
   HYPRE_Int       lower_jac_iters, upper_jac_iters, max_row_nnz, schur_max_iter;
   HYPRE_Real      droptol, nsh_droptol, tolerance;
} ILU_args;

void hypredrv_ILUCreate(const ILU_args *, HYPRE_Solver *);

#endif /* ILU_HEADER */
