/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/ads.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"

/* hypre's host ADS defaults use interpolation and relaxation paths that are not
 * device-capable. Use the same device-safe AMG choices as AMS for both auxiliary
 * blocks in GPU builds. */
#ifdef HYPRE_USING_GPU
#define ADS_DEFAULT_RELAX_TYPE 1
#define ADS_DEFAULT_AMG_COARSEN_TYPE 8
#define ADS_DEFAULT_AMG_RELAX_TYPE 18
#define ADS_DEFAULT_AMG_INTERP_TYPE 6
#define ADS_DEFAULT_AMG_PMAX 4
#else
#define ADS_DEFAULT_RELAX_TYPE 2
#define ADS_DEFAULT_AMG_COARSEN_TYPE 10
#define ADS_DEFAULT_AMG_RELAX_TYPE 3
#define ADS_DEFAULT_AMG_INTERP_TYPE 0
#define ADS_DEFAULT_AMG_PMAX 0
#endif

#define ADS_FIELDS(_X, _s)                                                \
   _X(_s, max_iter, FIELD_INT, .i = 1)                                    \
   _X(_s, print_level, FIELD_INT)                                         \
   _X(_s, cycle_type, FIELD_INT, .i = 1)                                  \
   _X(_s, tolerance, FIELD_REAL)                                          \
   _X(_s, relax_type, FIELD_INT, .i = ADS_DEFAULT_RELAX_TYPE)             \
   _X(_s, relax_times, FIELD_INT, .i = 1)                                 \
   _X(_s, relax_weight, FIELD_REAL, .r = 1.0)                             \
   _X(_s, omega, FIELD_REAL, .r = 1.0)                                    \
   _X(_s, cheby_order, FIELD_INT, .i = 2)                                 \
   _X(_s, cheby_fraction, FIELD_REAL, .r = 0.3)                           \
   _X(_s, ams_cycle_type, FIELD_INT, .i = 11)                             \
   _X(_s, ams_coarsen_type, FIELD_INT, .i = ADS_DEFAULT_AMG_COARSEN_TYPE) \
   _X(_s, ams_agg_levels, FIELD_INT, .i = 1)                              \
   _X(_s, ams_relax_type, FIELD_INT, .i = ADS_DEFAULT_AMG_RELAX_TYPE)     \
   _X(_s, ams_strength_threshold, FIELD_REAL, .r = 0.25)                  \
   _X(_s, ams_interp_type, FIELD_INT, .i = ADS_DEFAULT_AMG_INTERP_TYPE)   \
   _X(_s, ams_Pmax, FIELD_INT, .i = ADS_DEFAULT_AMG_PMAX)                 \
   _X(_s, amg_coarsen_type, FIELD_INT, .i = ADS_DEFAULT_AMG_COARSEN_TYPE) \
   _X(_s, amg_agg_levels, FIELD_INT, .i = 1)                              \
   _X(_s, amg_relax_type, FIELD_INT, .i = ADS_DEFAULT_AMG_RELAX_TYPE)     \
   _X(_s, amg_strength_threshold, FIELD_REAL, .r = 0.25)                  \
   _X(_s, amg_interp_type, FIELD_INT, .i = ADS_DEFAULT_AMG_INTERP_TYPE)   \
   _X(_s, amg_Pmax, FIELD_INT, .i = ADS_DEFAULT_AMG_PMAX)

FIELD_SCHEMA(ADS, ADS_args)

void
hypredrv_ADSCreate(const ADS_args *args, HYPRE_Solver *precon_ptr)
{
   HYPRE_Solver precon = NULL;
   HYPRE_ADSCreate(&precon);
   HYPRE_ADSSetMaxIter(precon, args->max_iter);
   HYPRE_ADSSetTol(precon, args->tolerance);
   HYPRE_ADSSetCycleType(precon, args->cycle_type);
   HYPRE_ADSSetPrintLevel(precon, args->print_level);
   HYPRE_ADSSetSmoothingOptions(precon, args->relax_type, args->relax_times,
                                args->relax_weight, args->omega);
   HYPRE_ADSSetChebySmoothingOptions(precon, args->cheby_order, args->cheby_fraction);
   HYPRE_ADSSetAMSOptions(precon, args->ams_cycle_type, args->ams_coarsen_type,
                          args->ams_agg_levels, args->ams_relax_type,
                          args->ams_strength_threshold, args->ams_interp_type,
                          args->ams_Pmax);
   HYPRE_ADSSetAMGOptions(precon, args->amg_coarsen_type, args->amg_agg_levels,
                          args->amg_relax_type, args->amg_strength_threshold,
                          args->amg_interp_type, args->amg_Pmax);
   *precon_ptr = precon;
}

int
hypredrv_ADSSetOperators(HYPRE_Solver solver, HYPRE_IJMatrix G, HYPRE_IJMatrix C,
                         HYPRE_IJVector x, HYPRE_IJVector y, HYPRE_IJVector z)
{
   HYPRE_ParCSRMatrix grad        = hypredrv_IJMatrixParCSR(G);
   HYPRE_ParCSRMatrix curl        = hypredrv_IJMatrixParCSR(C);
   HYPRE_ParVector    px          = hypredrv_IJVectorParVector(x);
   HYPRE_ParVector    py          = hypredrv_IJVectorParVector(y);
   HYPRE_ParVector    pz          = hypredrv_IJVectorParVector(z);
   int                have_coords = (px && py && pz);
   if (grad) HYPRE_ADSSetDiscreteGradient(solver, grad);
   if (curl) HYPRE_ADSSetDiscreteCurl(solver, curl);
   if (have_coords) HYPRE_ADSSetCoordinateVectors(solver, px, py, pz);
   return (grad && curl && have_coords);
}
