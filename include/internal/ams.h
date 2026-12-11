/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef AMS_HEADER
#define AMS_HEADER

#include "HYPRE_IJ_mv.h"
#include "HYPRE_parcsr_ls.h"

typedef struct AMS_args_struct
{
   HYPRE_Int  max_iter; /* max_iter and tolerance lead every method's arguments */
   HYPRE_Real tolerance;
   HYPRE_Int  dimension, print_level, cycle_type;
   HYPRE_Int  relax_type, relax_times, proj_freq;
   HYPRE_Real relax_weight, omega;
   HYPRE_Int  alpha_coarsen_type, alpha_agg_levels, alpha_relax_type;
   HYPRE_Int  alpha_interp_type, alpha_Pmax, alpha_coarse_relax_type;
   HYPRE_Real alpha_strength_threshold;
   HYPRE_Int  beta_coarsen_type, beta_agg_levels, beta_relax_type;
   HYPRE_Int  beta_interp_type, beta_Pmax, beta_coarse_relax_type;
   HYPRE_Real beta_strength_threshold;
} AMS_args;

void hypredrv_AMSCreate(const AMS_args *, HYPRE_Solver *);
int hypredrv_AMSSetOperators(HYPRE_Solver, HYPRE_IJMatrix, HYPRE_IJVector, HYPRE_IJVector,
                             HYPRE_IJVector);

#endif /* AMS_HEADER */
