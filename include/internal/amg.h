/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef AMG_HEADER
#define AMG_HEADER

#include <stdint.h>
#include "HYPRE_parcsr_ls.h"
#include "internal/cheby.h"
#include "internal/compatibility.h"
#include "internal/containers.h"
#include "internal/fsai.h"
#include "internal/ilu.h"

typedef struct AMGsmt_args_struct
{
   HYPRE_Int type, num_levels, num_sweeps;
   FSAI_args fsai;
   ILU_args  ilu;
} AMGsmt_args;

typedef struct AMGrlx_args_struct
{
   HYPRE_Int  type, down_type, up_type, coarse_type;
   HYPRE_Int  down_sweeps, up_sweeps, coarse_sweeps, num_sweeps, order, points;
   HYPRE_Real weight, outer_weight;
   Cheby_args chebyshev;
} AMGrlx_args;

typedef struct AMGagg_args_struct
{
   HYPRE_Int  num_levels, num_paths, prolongation_type, max_nnz_row, P12_max_elements;
   HYPRE_Real P12_trunc_factor, trunc_factor;
} AMGagg_args;

typedef struct AMGcsn_args_struct
{
   HYPRE_Int  type, rap2, mod_rap2, keep_transpose, sabs;
   HYPRE_Int  num_functions, filter_functions, nodal, nodal_type;
   HYPRE_Int  interp_vec_variant, smooth_interp_vecs, interp_vec_qmax;
   HYPRE_Real interp_vec_abs_q_trunc;
   HYPRE_Int  seq_amg_th, min_coarse_size, max_coarse_size, max_levels;
   HYPRE_Real max_row_sum, strong_th;
} AMGcsn_args;

typedef struct AMGint_args_struct
{
   HYPRE_Int  prolongation_type, restriction_type, max_nnz_row;
   HYPRE_Real trunc_factor, restrict_strong_th, restrict_filter_th;
} AMGint_args;

typedef struct AMG_args_struct
{
   /* max_iter, tolerance and precision lead every method's arguments */
   HYPRE_Int       max_iter;
   HYPRE_Real      tolerance;
   HYPRE_Precision precision;
   AMGint_args     interpolation;
   AMGagg_args     aggressive;
   AMGcsn_args     coarsening;
   AMGrlx_args     relaxation;
   AMGsmt_args     smoother;
   HYPRE_Int       print_level, interp_vec_variant, num_rbms;
   HYPRE_ParVector rbms[3];
   uint64_t        rbm_source_generation, rbm_source_labels_hash;
   size_t          rbm_source_labels_size;
} AMG_args;

void      hypredrv_AMGCreate(AMG_args *, HYPRE_Solver *);
HYPRE_Int hypredrv_AMGDestroy(HYPRE_Solver);
void      hypredrv_AMGSetRBMs(AMG_args *, HYPRE_IJVector);
void hypredrv_AMGSetProjectedRBMs(AMG_args *, HYPRE_IJVector, const IntArray *, uint64_t,
                                  const int *, size_t);
void hypredrv_AMGDestroyRBMs(AMG_args *);
void hypredrv_AMGSetDofFunc(const AMG_args *, const IntArray *, HYPRE_Solver,
                            HYPRE_IJMatrix);

#endif /* AMG_HEADER */
