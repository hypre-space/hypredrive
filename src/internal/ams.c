/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/ams.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"

/* Hypre's host AMS defaults use interpolation and relaxation paths that are not
 * device-capable. Match the GPU settings used by hypre's AMS driver so a CUDA/HIP
 * build is device-safe by default. These choices also remain valid when a GPU build
 * is explicitly run with host execution. */
#ifdef HYPRE_USING_GPU
#define AMS_DEFAULT_RELAX_TYPE 1
#define AMS_DEFAULT_AMG_COARSEN_TYPE 8
#define AMS_DEFAULT_AMG_RELAX_TYPE 18
#define AMS_DEFAULT_AMG_INTERP_TYPE 6
#define AMS_DEFAULT_AMG_PMAX 4
#define AMS_DEFAULT_AMG_COARSE_RELAX_TYPE 18
#else
#define AMS_DEFAULT_RELAX_TYPE 2
#define AMS_DEFAULT_AMG_COARSEN_TYPE 10
#define AMS_DEFAULT_AMG_RELAX_TYPE 3
#define AMS_DEFAULT_AMG_INTERP_TYPE 0
#define AMS_DEFAULT_AMG_PMAX 0
#define AMS_DEFAULT_AMG_COARSE_RELAX_TYPE 8
#endif

#define AMS_FIELDS(_X, _s)                                                            \
   _X(_s, dimension, FIELD_INT, .i = 3)                                               \
   _X(_s, max_iter, FIELD_INT, .i = 1)                                                \
   _X(_s, print_level, FIELD_INT)                                                     \
   _X(_s, cycle_type, FIELD_INT, .i = 1)                                              \
   _X(_s, tolerance, FIELD_REAL)                                                      \
   _X(_s, relax_type, FIELD_INT, .i = AMS_DEFAULT_RELAX_TYPE)                         \
   _X(_s, relax_times, FIELD_INT, .i = 1)                                             \
   _X(_s, relax_weight, FIELD_REAL, .r = 1.0)                                         \
   _X(_s, omega, FIELD_REAL, .r = 1.0)                                                \
   _X(_s, proj_freq, FIELD_INT, .i = 5)                                               \
   _X(_s, alpha_coarsen_type, FIELD_INT, .i = AMS_DEFAULT_AMG_COARSEN_TYPE)           \
   _X(_s, alpha_agg_levels, FIELD_INT, .i = 1)                                        \
   _X(_s, alpha_relax_type, FIELD_INT, .i = AMS_DEFAULT_AMG_RELAX_TYPE)               \
   _X(_s, alpha_strength_threshold, FIELD_REAL, .r = 0.25)                            \
   _X(_s, alpha_interp_type, FIELD_INT, .i = AMS_DEFAULT_AMG_INTERP_TYPE)             \
   _X(_s, alpha_Pmax, FIELD_INT, .i = AMS_DEFAULT_AMG_PMAX)                           \
   _X(_s, alpha_coarse_relax_type, FIELD_INT, .i = AMS_DEFAULT_AMG_COARSE_RELAX_TYPE) \
   _X(_s, beta_coarsen_type, FIELD_INT, .i = AMS_DEFAULT_AMG_COARSEN_TYPE)            \
   _X(_s, beta_agg_levels, FIELD_INT, .i = 1)                                         \
   _X(_s, beta_relax_type, FIELD_INT, .i = AMS_DEFAULT_AMG_RELAX_TYPE)                \
   _X(_s, beta_strength_threshold, FIELD_REAL, .r = 0.25)                             \
   _X(_s, beta_interp_type, FIELD_INT, .i = AMS_DEFAULT_AMG_INTERP_TYPE)              \
   _X(_s, beta_Pmax, FIELD_INT, .i = AMS_DEFAULT_AMG_PMAX)                            \
   _X(_s, beta_coarse_relax_type, FIELD_INT, .i = AMS_DEFAULT_AMG_COARSE_RELAX_TYPE)

FIELD_SCHEMA(AMS, AMS_args)

void
hypredrv_AMSCreate(const AMS_args *args, HYPRE_Solver *precon_ptr)
{
   HYPRE_Solver precon = NULL;
   HYPRE_AMSCreate(&precon);
   HYPRE_AMSSetDimension(precon, args->dimension);
   HYPRE_AMSSetMaxIter(precon, args->max_iter);
   HYPRE_AMSSetTol(precon, args->tolerance);
   HYPRE_AMSSetCycleType(precon, args->cycle_type);
   HYPRE_AMSSetPrintLevel(precon, args->print_level);
   HYPRE_AMSSetSmoothingOptions(precon, args->relax_type, args->relax_times,
                                args->relax_weight, args->omega);
   HYPRE_AMSSetAlphaAMGOptions(precon, args->alpha_coarsen_type, args->alpha_agg_levels,
                               args->alpha_relax_type, args->alpha_strength_threshold,
                               args->alpha_interp_type, args->alpha_Pmax);
   HYPRE_AMSSetAlphaAMGCoarseRelaxType(precon, args->alpha_coarse_relax_type);
   HYPRE_AMSSetBetaAMGOptions(precon, args->beta_coarsen_type, args->beta_agg_levels,
                              args->beta_relax_type, args->beta_strength_threshold,
                              args->beta_interp_type, args->beta_Pmax);
   HYPRE_AMSSetBetaAMGCoarseRelaxType(precon, args->beta_coarse_relax_type);
   HYPRE_AMSSetProjectionFrequency(precon, args->proj_freq);
   *precon_ptr = precon;
}

int
hypredrv_AMSSetOperators(HYPRE_Solver solver, HYPRE_IJMatrix G, HYPRE_IJVector x,
                         HYPRE_IJVector y, HYPRE_IJVector z)
{
   HYPRE_ParCSRMatrix grad        = hypredrv_IJMatrixParCSR(G);
   HYPRE_ParVector    px          = hypredrv_IJVectorParVector(x);
   HYPRE_ParVector    py          = hypredrv_IJVectorParVector(y);
   HYPRE_ParVector    pz          = hypredrv_IJVectorParVector(z);
   int                have_coords = (px && py && pz);
   if (grad) HYPRE_AMSSetDiscreteGradient(solver, grad);
   if (have_coords) HYPRE_AMSSetCoordinateVectors(solver, px, py, pz);
   return (grad && have_coords);
}
