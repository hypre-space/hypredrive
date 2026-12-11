/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef CHEBY_HEADER
#define CHEBY_HEADER

#include "HYPRE_parcsr_ls.h"

typedef struct Cheby_args_struct
{
   HYPRE_Int  order, eig_est, variant, scale;
   HYPRE_Real fraction;
} Cheby_args;

#endif /* CHEBY_HEADER */
