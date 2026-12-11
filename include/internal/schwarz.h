/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef SCHWARZ_HEADER
#define SCHWARZ_HEADER

#include "HYPRE_parcsr_ls.h"

typedef struct Schwarz_args_struct
{
   HYPRE_Int  max_iter; /* max_iter and tolerance lead every method's arguments */
   HYPRE_Real tolerance;
   HYPRE_Int  variant, overlap, domain_type, num_functions, use_nonsymm;
   HYPRE_Int  local_solver_type, iluk_level_of_fill, ilut_max_nnz_row;
   HYPRE_Int  print_level, logging;
   HYPRE_Real relax_weight, ilut_droptol;
} Schwarz_args;

void hypredrv_SchwarzCreate(const Schwarz_args *, HYPRE_Solver *);

#endif /* SCHWARZ_HEADER */
