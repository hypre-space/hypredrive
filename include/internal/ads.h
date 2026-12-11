/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef ADS_HEADER
#define ADS_HEADER

#include "HYPRE_IJ_mv.h"
#include "HYPRE_parcsr_ls.h"

typedef struct ADS_args_struct
{
   HYPRE_Int  max_iter; /* max_iter and tolerance lead every method's arguments */
   HYPRE_Real tolerance;
   HYPRE_Int  print_level, cycle_type;
   HYPRE_Int  relax_type, relax_times, cheby_order;
   HYPRE_Real relax_weight, omega, cheby_fraction;
   HYPRE_Int  ams_cycle_type, ams_coarsen_type, ams_agg_levels;
   HYPRE_Int  ams_relax_type, ams_interp_type, ams_Pmax;
   HYPRE_Real ams_strength_threshold;
   HYPRE_Int  amg_coarsen_type, amg_agg_levels, amg_relax_type, amg_interp_type, amg_Pmax;
   HYPRE_Real amg_strength_threshold;
} ADS_args;

void hypredrv_ADSCreate(const ADS_args *, HYPRE_Solver *);
int hypredrv_ADSSetOperators(HYPRE_Solver, HYPRE_IJMatrix, HYPRE_IJMatrix, HYPRE_IJVector,
                             HYPRE_IJVector, HYPRE_IJVector);

#endif /* ADS_HEADER */
