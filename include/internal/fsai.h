/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef FSAI_HEADER
#define FSAI_HEADER

#include "HYPRE_parcsr_ls.h"
#include "internal/compatibility.h"

typedef struct FSAI_args_struct
{
   /* max_iter, tolerance and precision lead every method's arguments */
   HYPRE_Int       max_iter;
   HYPRE_Real      tolerance;
   HYPRE_Precision precision;
   HYPRE_Int       print_level, algo_type, ls_type, max_steps;
   HYPRE_Int       max_step_size, max_nnz_row, num_levels, eig_max_iters;
   HYPRE_Real      threshold, kap_tolerance;
} FSAI_args;

void hypredrv_FSAICreate(const FSAI_args *, HYPRE_Solver *);

#endif /* FSAI_HEADER */
