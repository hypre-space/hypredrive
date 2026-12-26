/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/amg.h"
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "HYPRE_parcsr_mv.h"
#include "internal/precision.h"
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
#include "HYPRE_parcsr_mv_mp.h"
#endif
#include "_hypre_IJ_mv.h"     /* For hypre_IJVectorGlobalNumRows */
#include "_hypre_parcsr_ls.h" /* For hypre_ParAMGDataSmoother */
#include "_hypre_parcsr_mv.h" /* For hypre_ParVectorComm, hypre_ParVectorInitialize_v2 */
#include "_hypre_utilities.h" /* For hypre_TAlloc, hypre_TMemcpy, hypre_TFree */
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "logging.h"

#ifdef HYPRE_USING_GPU
#define AMG_DEFAULT_MOD_RAP2 1
#define AMG_DEFAULT_KEEP_TRANSPOSE 1
#define AMG_DEFAULT_CSN_TYPE 8
#define AMG_DEFAULT_DOWN_RELAX 18
#define AMG_DEFAULT_UP_RELAX 18
#else
#define AMG_DEFAULT_MOD_RAP2 0
#define AMG_DEFAULT_KEEP_TRANSPOSE 0
#define AMG_DEFAULT_CSN_TYPE 10
#define AMG_DEFAULT_DOWN_RELAX 13
#define AMG_DEFAULT_UP_RELAX 14
#endif

FIELD_MAP(k_amg_prolongation, {"mod_classical", 0}, {"least_squares", 1},
          {"mod_classical_he", 2}, {"direct_sep_weights", 3}, {"multipass", 4},
          {"multipass_sep_weights", 5}, {"extended+i", 6}, {"extended+i_c", 7},
          {"standard", 8}, {"standard_sep_weights", 9}, {"blk_classical", 10},
          {"blk_classical_diag", 11}, {"f_f", 12}, {"f_f1", 13}, {"extended", 14},
          {"direct_sep_weights", 15}, {"mm_extended", 16}, {"mm_extended+i", 17},
          {"mm-ext+i", 17}, {"mm_extended+e", 18}, {"mm-ext+e", 18}, {"blk_direct", 24},
          {"one_point", 100});
FIELD_MAP(k_amg_restriction, {"p_transpose", 0}, {"air_1", 1}, {"air_2", 2},
          {"neumann_air_0", 3}, {"neumann_air_1", 4}, {"neumann_air_2", 5},
          {"air_1.5", 15});
FIELD_MAP(k_amg_coarsening, {"cljp", 0}, {"rs", 1}, {"rs3", 3}, {"falgout", 6},
          {"pmis", 8}, {"hmis", 10});
FIELD_MAP(k_amg_aggressive, {"2_stage_extended+i", 1}, {"2_stage_standard", 2},
          {"2_stage_extended", 3}, {"multipass", 4}, {"mm_extended", 5},
          {"mm_extended+i", 6}, {"mm_extended+e", 7});
FIELD_MAP(k_amg_relax, {"jacobi_non_mv", 0}, {"forward-hgs", 3}, {"backward-hgs", 4},
          {"chaotic-hgs", 5}, {"hsgs", 6}, {"jacobi", 7}, {"l1-hsgs", 8},
          {"forward-solve", 10}, {"2gs-it1", 11}, {"2gs-it2", 12}, {"forward-hl1gs", 13},
          {"backward-hl1gs", 14}, {"cg", 15}, {"chebyshev", 16}, {"l1-jacobi", 18},
          {"l1sym-hgs", 89});
FIELD_MAP(k_amg_relax_points, {"all", 0}, {"air", 1});
FIELD_MAP(k_amg_relax_coarse, {"jacobi_non_mv", 0}, {"hsgs", 6}, {"jacobi", 7},
          {"l1-hsgs", 8}, {"ge", 9}, {"2gs-it1", 11}, {"2gs-it2", 12},
          {"forward-hl1gs", 13}, {"backward-hl1gs", 14}, {"cg", 15}, {"chebyshev", 16},
          {"l1-jacobi", 18}, {"l1sym-hgs", 89}, {"lu_piv", 99}, {"lu_inv", 199});
FIELD_MAP(k_amg_smoother, {"fsai", 4}, {"ilu", 5}, {"schwarz", 6}, {"pilut", 7},
          {"parasails", 8}, {"euclid", 9});

#define AMGint_FIELDS(_X, _s)                                                  \
   _X(_s, prolongation_type, FIELD_INT, .i = 6, .values = &k_amg_prolongation) \
   _X(_s, restriction_type, FIELD_INT, .values = &k_amg_restriction)           \
   _X(_s, max_nnz_row, FIELD_INT, .i = 4)                                      \
   _X(_s, trunc_factor, FIELD_REAL)                                            \
   _X(_s, restrict_strong_th, FIELD_REAL, .r = 0.25)                           \
   _X(_s, restrict_filter_th, FIELD_REAL)

#define AMGcsn_FIELDS(_X, _s)                                                      \
   _X(_s, type, FIELD_INT, .i = AMG_DEFAULT_CSN_TYPE, .values = &k_amg_coarsening) \
   _X(_s, rap2, FIELD_INT, FIELD_ONOFF)                                            \
   _X(_s, mod_rap2, FIELD_INT, .i = AMG_DEFAULT_MOD_RAP2, FIELD_ONOFF)             \
   _X(_s, keep_transpose, FIELD_INT, .i = AMG_DEFAULT_KEEP_TRANSPOSE, FIELD_ONOFF) \
   _X(_s, sabs, FIELD_INT)                                                         \
   _X(_s, num_functions, FIELD_INT, .i = 1)                                        \
   _X(_s, nodal_type, FIELD_INT, .i = 4)                                           \
   _X(_s, interp_vec_variant, FIELD_INT, .i = -1)                                  \
   _X(_s, smooth_interp_vecs, FIELD_INT, .i = -1)                                  \
   _X(_s, interp_vec_qmax, FIELD_INT, .i = -1)                                     \
   _X(_s, interp_vec_abs_q_trunc, FIELD_REAL)                                      \
   _X(_s, filter_functions, FIELD_INT, FIELD_ONOFF)                                \
   _X(_s, nodal, FIELD_INT, FIELD_ONOFF)                                           \
   _X(_s, seq_amg_th, FIELD_INT)                                                   \
   _X(_s, min_coarse_size, FIELD_INT)                                              \
   _X(_s, max_coarse_size, FIELD_INT, .i = 64)                                     \
   _X(_s, max_levels, FIELD_INT, .i = 25)                                          \
   _X(_s, max_row_sum, FIELD_REAL, .r = 0.9)                                       \
   _X(_s, strong_th, FIELD_REAL, .r = 0.25)

#define AMGagg_FIELDS(_X, _s)                                                \
   _X(_s, num_levels, FIELD_INT)                                             \
   _X(_s, num_paths, FIELD_INT, .i = 1)                                      \
   _X(_s, prolongation_type, FIELD_INT, .i = 4, .values = &k_amg_aggressive) \
   _X(_s, max_nnz_row, FIELD_INT)                                            \
   _X(_s, trunc_factor, FIELD_REAL)                                          \
   _X(_s, P12_max_elements, FIELD_INT)                                       \
   _X(_s, P12_trunc_factor, FIELD_REAL)

#define AMGrlx_FIELDS(_X, _s)                                                        \
   _X(_s, type, FIELD_INT, .i = -1, .values = &k_amg_relax)                          \
   _X(_s, down_type, FIELD_INT, .i = AMG_DEFAULT_DOWN_RELAX, .values = &k_amg_relax) \
   _X(_s, up_type, FIELD_INT, .i = AMG_DEFAULT_UP_RELAX, .values = &k_amg_relax)     \
   _X(_s, coarse_type, FIELD_INT, .i = 9, .values = &k_amg_relax_coarse)             \
   _X(_s, down_sweeps, FIELD_INT, .i = -1)                                           \
   _X(_s, up_sweeps, FIELD_INT, .i = -1)                                             \
   _X(_s, coarse_sweeps, FIELD_INT, .i = 1)                                          \
   _X(_s, num_sweeps, FIELD_INT, .i = 1)                                             \
   _X(_s, order, FIELD_INT)                                                          \
   _X(_s, points, FIELD_INT, .values = &k_amg_relax_points)                          \
   _X(_s, weight, FIELD_REAL, .r = 1.0)                                              \
   _X(_s, outer_weight, FIELD_REAL, .r = 1.0)                                        \
   _X(_s, chebyshev, FIELD_NESTED, .schema = &hypredrv_ChebySchema)

#define AMGsmt_FIELDS(_X, _s)                                 \
   _X(_s, type, FIELD_INT, .i = 5, .values = &k_amg_smoother) \
   _X(_s, num_levels, FIELD_INT)                              \
   _X(_s, num_sweeps, FIELD_INT, .i = 1)                      \
   _X(_s, fsai, FIELD_NESTED, .schema = &hypredrv_FSAISchema) \
   _X(_s, ilu, FIELD_NESTED, .schema = &hypredrv_ILUSchema)

#define AMG_FIELDS(_X, _s)                                               \
   PRECISION_FIELD(_X, _s)                                               \
   _X(_s, max_iter, FIELD_INT, .i = 1)                                   \
   _X(_s, print_level, FIELD_INT)                                        \
   _X(_s, tolerance, FIELD_REAL)                                         \
   _X(_s, interpolation, FIELD_NESTED, .schema = &hypredrv_AMGintSchema) \
   _X(_s, aggressive, FIELD_NESTED, .schema = &hypredrv_AMGaggSchema)    \
   _X(_s, coarsening, FIELD_NESTED, .schema = &hypredrv_AMGcsnSchema)    \
   _X(_s, relaxation, FIELD_NESTED, .schema = &hypredrv_AMGrlxSchema)    \
   _X(_s, smoother, FIELD_NESTED, .schema = &hypredrv_AMGsmtSchema)

static void
AMGInitState(void *args)
{
   ((AMG_args *)args)->interp_vec_variant = 2;
}

FIELD_SCHEMA(AMGint, AMGint_args)
FIELD_SCHEMA(AMGcsn, AMGcsn_args)
FIELD_SCHEMA(AMGagg, AMGagg_args)
FIELD_SCHEMA(AMGrlx, AMGrlx_args)
FIELD_SCHEMA(AMGsmt, AMGsmt_args)
FIELD_SCHEMA(AMG, AMG_args, .init = AMGInitState)

void
hypredrv_AMGDestroyRBMs(AMG_args *args)
{
   if (!args) return;
   for (HYPRE_Int i = 0; i < args->num_rbms; i++)
      hypredrv_PrecisionVectorDestroy(&args->rbms[i]);
   args->interp_vec_variant     = 2;
   args->num_rbms               = 0;
   args->rbm_source_generation  = 0;
   args->rbm_source_labels_size = 0;
   args->rbm_source_labels_hash = 0;
}

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
#define AMG_NUM_RBMS 3
#define AMG_FIRST_RBM_COMPONENT 3

static HYPRE_Complex *
AMGNearNullDataToHost(HYPRE_IJVector vec_nn, HYPRE_Int num_entries,
                      HYPRE_Int *vector_stride, HYPRE_Int *index_stride)
{
   hypre_ParVector *pv    = (hypre_ParVector *)hypredrv_IJVectorParVector(vec_nn);
   hypre_Vector    *local = pv ? hypre_ParVectorLocalVector(pv) : NULL;
   if (!local || hypre_VectorSize(local) != num_entries ||
       hypre_VectorNumVectors(local) < AMG_FIRST_RBM_COMPONENT + AMG_NUM_RBMS)
      return NULL;
   size_t         total = (size_t)num_entries * (size_t)hypre_VectorNumVectors(local);
   HYPRE_Complex *host  = hypre_TAlloc(HYPRE_Complex, total, HYPRE_MEMORY_HOST);
   if (total > 0)
   {
      HYPRE_Complex *src = hypre_VectorData(local);
      if (!host || !src)
      {
         hypre_TFree(host, HYPRE_MEMORY_HOST);
         return NULL;
      }
      hypre_TMemcpy(host, src, HYPRE_Complex, total, HYPRE_MEMORY_HOST,
                    hypre_VectorMemoryLocation(local));
   }
   *vector_stride = hypre_VectorVectorStride(local);
   *index_stride  = hypre_VectorIndexStride(local);
   return host;
}

static void
AMGCreateRBMsFromHost(AMG_args *args, MPI_Comm comm, HYPRE_Int variant,
                      HYPRE_BigInt global_size, HYPRE_BigInt local_start,
                      HYPRE_Int local_size, HYPRE_Int source_size,
                      const unsigned char *selected, const HYPRE_Complex *host_values,
                      HYPRE_Int vstride, HYPRE_Int istride)
{
   hypredrv_AMGDestroyRBMs(args);
   args->interp_vec_variant = variant;
   /* Built from HYPRE_Complex host data, i.e. at the precision this file is compiled
    * for, then converted to the AMG precision that hypre reads them at. */
   HYPRE_Precision previous = hypredrv_PrecisionPush(HYPRE_OBJECT_PRECISION);
   for (HYPRE_Int mode = 0; mode < AMG_NUM_RBMS; mode++)
   {
      HYPRE_BigInt part[2] = {local_start, local_start + local_size};
      HYPRE_ParVectorCreate(comm, global_size, part, &args->rbms[mode]);
      int local_ok = args->rbms[mode] != NULL;
      if (local_ok)
      {
         args->num_rbms = mode + 1;
         hypre_ParVectorInitialize_v2(args->rbms[mode], HYPRE_MEMORY_HOST);
         hypre_Vector *local = hypre_ParVectorLocalVector(args->rbms[mode]);
         local_ok            = local && (!local_size || hypre_VectorData(local));
      }
      if (!hypredrv_CommAllOk(comm, local_ok))
      {
         hypredrv_AMGDestroyRBMs(args);
         args->interp_vec_variant = variant;
         hypredrv_AllocationFailure("Failed to create rigid-body-mode vectors");
         break;
      }
      HYPRE_Complex *data =
         hypre_VectorData(hypre_ParVectorLocalVector(args->rbms[mode]));
      if (data && host_values)
         for (HYPRE_Int i = 0, dst = 0; i < source_size; i++)
            if (!selected || selected[i])
               data[dst++] = host_values[((size_t)(AMG_FIRST_RBM_COMPONENT + mode) *
                                          (size_t)vstride) +
                                         ((size_t)i * (size_t)istride)];
   }
   hypredrv_PrecisionPop(previous);
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   for (HYPRE_Int mode = 0; mode < args->num_rbms; mode++)
      HYPRE_ParVectorConvert_mp(args->rbms[mode], args->precision);
#endif
}
#endif

void
hypredrv_AMGSetRBMs(AMG_args *args, HYPRE_IJVector vec_nn)
{
   if (!args) return;
   hypredrv_AMGDestroyRBMs(args);
   if (!vec_nn || !args->coarsening.nodal)
   {
      if (args->coarsening.nodal)
         HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0,
                            "warning: nodal coarsening requested without near-null-space "
                            "vectors (RBMs); building the hierarchy with zero "
                            "interpolation vectors");
      return;
   }
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   HYPRE_BigInt jlower = 0, jupper = -1;
   HYPRE_IJVectorGetLocalRange(vec_nn, &jlower, &jupper);
   HYPRE_Int      n  = (jupper >= jlower) ? (HYPRE_Int)(jupper - jlower + 1) : 0;
   HYPRE_Int      vs = 0, is = 0;
   HYPRE_Complex *host = AMGNearNullDataToHost(vec_nn, n, &vs, &is);
   MPI_Comm       comm = hypre_IJVectorComm((hypre_IJVector *)vec_nn);
   if (!hypredrv_CommAllOk(comm, !n || host != NULL))
      hypredrv_AllocationFailure("Failed to access near-null-space components on host");
   else
      AMGCreateRBMsFromHost(args, comm, 2, hypre_IJVectorGlobalNumRows(vec_nn), jlower, n,
                            n, NULL, host, vs, is);
   hypre_TFree(host, HYPRE_MEMORY_HOST);
#else
   (void)vec_nn;
#endif
}

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
static uint64_t
AMGMarkSelectedEntries(HYPRE_Int n, const IntArray *dofmap, const int *sorted_labels,
                       size_t num_labels, const HYPRE_Complex *host, HYPRE_Int vs,
                       HYPRE_Int is, unsigned char *selected, int *lnz_out)
{
   uint64_t plocal = 0;
   int      lnz    = 0;
   for (HYPRE_Int i = 0; num_labels && i < n; i++)
   {
      if (!bsearch(&dofmap->data[i], sorted_labels, num_labels, sizeof(*sorted_labels),
                   hypredrv_IntCompare))
         continue;
      selected[i] = 1;
      plocal++;
      for (HYPRE_Int m = 0; m < AMG_NUM_RBMS && !lnz; m++)
         if (hypre_cabs(host[((size_t)(AMG_FIRST_RBM_COMPONENT + m) * (size_t)vs) +
                             ((size_t)i * (size_t)is)]) > 0.0)
            lnz = 1;
   }
   *lnz_out = lnz;
   return plocal;
}
#endif

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
static uint64_t
AMGLabelsHash(const int *selected_dofs, size_t num_selected_dofs)
{
   uint64_t hash = UINT64_C(1469598103934665603);
   for (size_t i = 0; i < num_selected_dofs; i++)
      hash = (hash ^ (uint64_t)(uint32_t)selected_dofs[i]) * UINT64_C(1099511628211);
   return hash;
}

static bool
AMGProjectedRBMsMatch(const AMG_args *args, uint64_t generation, size_t size,
                      uint64_t hash)
{
   bool match =
      (bool)(args->interp_vec_variant == 1 && args->rbm_source_generation == generation &&
             args->rbm_source_labels_size == size &&
             args->rbm_source_labels_hash == hash);
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   /* Modes converted for another AMG precision cannot be reused. */
   for (HYPRE_Int i = 0; match && i < args->num_rbms; i++)
      match =
         hypre_ParVectorPrecision((hypre_ParVector *)args->rbms[i]) == args->precision;
#endif
   return match;
}

static int *
AMGSortLabelCopy(const int *labels, size_t size)
{
   if (!size) return NULL;
   int *sorted = calloc(size, sizeof(*sorted));
   if (sorted)
   {
      memcpy(sorted, labels, size * sizeof(*sorted));
      qsort(sorted, size, sizeof(*sorted), hypredrv_IntCompare);
   }
   return sorted;
}
static bool
AMGValidateProjectedLayout(HYPRE_IJVector vec_nn, MPI_Comm comm, size_t size,
                           HYPRE_Int *n)
{
   HYPRE_BigInt jlower = 0, jupper = -1;
   HYPRE_IJVectorGetLocalRange(vec_nn, &jlower, &jupper);
   *n = (jupper >= jlower) ? (HYPRE_Int)(jupper - jlower + 1) : 0;
   if (!hypredrv_CommAllOk(comm, hypre_IJVectorNumComponents(vec_nn) >=
                                       AMG_FIRST_RBM_COMPONENT + AMG_NUM_RBMS &&
                                    (size_t)*n == size))
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Elasticity near null space requires 6 components and a local "
                         "size matching the MGR dofmap on every rank");
      return false;
   }
   return true;
}
#endif

void
hypredrv_AMGSetProjectedRBMs(AMG_args *args, HYPRE_IJVector vec_nn,
                             const IntArray *dofmap, uint64_t input_generation,
                             const int *selected_dofs, size_t num_selected_dofs)
{
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   if (!args) return;
   if (num_selected_dofs && !selected_dofs)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      return;
   }
   if (!args->coarsening.nodal || !vec_nn || !dofmap)
   {
      hypredrv_AMGDestroyRBMs(args);
      args->interp_vec_variant = 1;
      return;
   }

   uint64_t hash = AMGLabelsHash(selected_dofs, num_selected_dofs);
   MPI_Comm comm = hypre_IJVectorComm((hypre_IJVector *)vec_nn);
   if (hypredrv_CommAllOk(comm, (int)AMGProjectedRBMsMatch(args, input_generation,
                                                           num_selected_dofs, hash)))
      return;
   hypredrv_AMGDestroyRBMs(args);
   args->interp_vec_variant = 1;
   HYPRE_Int n;
   if (!AMGValidateProjectedLayout(vec_nn, comm, dofmap->size, &n)) return;
   unsigned char *selected      = (n > 0) ? (unsigned char *)calloc((size_t)n, 1) : NULL;
   int           *sorted_labels = AMGSortLabelCopy(selected_dofs, num_selected_dofs);
   HYPRE_Int      vs = 0, is = 0;
   HYPRE_Complex *host = AMGNearNullDataToHost(vec_nn, n, &vs, &is);
   if (!hypredrv_CommAllOk(comm, (!num_selected_dofs || sorted_labels) &&
                                    (!n || (selected && host))))
   {
      hypredrv_AllocationFailure(
         "Failed to allocate projected near-null-space buffers (%d entries)", (int)n);
      goto cleanup;
   }
   uint64_t pglobal = 0, pscan = 0;
   int      lnz = 0, gnz = 0;
   uint64_t plocal = AMGMarkSelectedEntries(n, dofmap, sorted_labels, num_selected_dofs,
                                            host, vs, is, selected, &lnz);
   MPI_Allreduce(&plocal, &pglobal, 1, MPI_UINT64_T, MPI_SUM, comm);
   MPI_Scan(&plocal, &pscan, 1, MPI_UINT64_T, MPI_SUM, comm);
   if (!pglobal)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "MGR label set selects no near-null-space entries");
      goto cleanup;
   }
   MPI_Allreduce(&lnz, &gnz, 1, MPI_INT, MPI_MAX, comm);
   if (gnz)
      AMGCreateRBMsFromHost(args, comm, 1, (HYPRE_BigInt)pglobal,
                            (HYPRE_BigInt)(pscan - plocal), (HYPRE_Int)plocal, n,
                            selected, host, vs, is);
   if (!hypredrv_ErrorCodeActive())
   {
      args->rbm_source_generation  = input_generation;
      args->rbm_source_labels_size = num_selected_dofs;
      args->rbm_source_labels_hash = hash;
   }
cleanup:
   free(sorted_labels);
   free(selected);
   hypre_TFree(host, HYPRE_MEMORY_HOST);
#else
   (void)args, (void)vec_nn, (void)dofmap;
   (void)input_generation, (void)selected_dofs, (void)num_selected_dofs;
#endif
}

void
hypredrv_AMGSetDofFunc(const AMG_args *args, const IntArray *dofmap, HYPRE_Solver precon,
                       HYPRE_IJMatrix ij_A)
{
   HYPRE_Int nf = args->coarsening.num_functions;
   if (!precon || !ij_A || !dofmap || !dofmap->data || nf <= 1) return;
   if (!dofmap->g_unique_size || !dofmap->g_unique_data || dofmap->g_unique_data[0] < 0 ||
       dofmap->g_unique_data[dofmap->g_unique_size - 1] >= (int)nf)
   {
      HYPREDRV_LOG_COMMF(2, hypre_IJMatrixComm((hypre_IJMatrix *)ij_A), NULL, 0,
                         "dofmap labels do not fit in [0, num_functions=%d); "
                         "keeping hypre's default (interleaved) dof_func",
                         (int)nf);
      return;
   }
   hypre_ParCSRMatrix *par_A = (hypre_ParCSRMatrix *)hypredrv_IJMatrixParCSR(ij_A);
   if (!par_A) return;
   HYPRE_Int nrows = hypre_ParCSRMatrixNumRows(par_A);
   if ((size_t)nrows != dofmap->size)
   {
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Dofmap size (%d) does not match the number of local matrix rows (%d)",
         (int)dofmap->size, (int)nrows);
      return;
   }
   HYPRE_Int  nalloc = nrows > 0 ? nrows : 1;
   HYPRE_Int *h_dof  = hypre_TAlloc(HYPRE_Int, nalloc, HYPRE_MEMORY_HOST);
   if (!h_dof)
   {
      hypredrv_AllocationFailure("AMG dof_func array");
      return;
   }
   for (HYPRE_Int i = 0; i < nrows; i++) h_dof[i] = (HYPRE_Int)dofmap->data[i];
   HYPRE_Int *dof_func = h_dof;
#if defined(HYPRE_USING_GPU) && HYPRE_CHECK_MIN_VERSION(22300, 0)
   if (hypre_ParCSRMatrixMemoryLocation(par_A) == HYPRE_MEMORY_DEVICE)
   {
      dof_func = hypre_TAlloc(HYPRE_Int, nalloc, HYPRE_MEMORY_DEVICE);
      if (!dof_func)
      {
         hypre_TFree(h_dof, HYPRE_MEMORY_HOST);
         hypredrv_AllocationFailure("AMG device dof_func array");
         return;
      }
      if (nrows > 0)
         hypre_TMemcpy(dof_func, h_dof, HYPRE_Int, nrows, HYPRE_MEMORY_DEVICE,
                       HYPRE_MEMORY_HOST);
      hypre_TFree(h_dof, HYPRE_MEMORY_HOST);
   }
#endif
   /* The caller is outside the precision guard used to create `precon`. */
   HYPRE_Precision previous = hypredrv_PrecisionPush(args->precision);
   HYPRE_BoomerAMGSetDofFunc(precon, dof_func);
   hypredrv_PrecisionPop(previous);
}

static void
AMGApplyRelaxSchedule(HYPRE_Solver precon, const AMG_args *args)
{
   const AMGrlx_args *r         = &args->relaxation;
   const HYPRE_Int    rtypes[3] = {r->down_type, r->up_type, r->coarse_type};
   const HYPRE_Int    ns[3]     = {(r->down_sweeps > -1) ? r->down_sweeps : r->num_sweeps,
                            (r->up_sweeps > -1) ? r->up_sweeps : r->num_sweeps,
                            (r->coarse_sweeps > -1) ? r->coarse_sweeps : r->num_sweeps};
   for (HYPRE_Int c = 0; c < 3; c++)
   {
      HYPRE_BoomerAMGSetCycleRelaxType(precon, rtypes[c], c + 1);
      HYPRE_BoomerAMGSetCycleNumSweeps(precon, ns[c], c + 1);
   }
   if (r->points != 1) return;
   for (HYPRE_Int c = 0; c < 3; c++)
   {
      if (ns[c] < 0)
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "AMG relaxation sweep counts must be nonnegative");
         return;
      }
   }
   HYPRE_Int **pts = hypre_CTAlloc(HYPRE_Int *, 4, HYPRE_MEMORY_HOST);
   if (!pts)
   {
      hypredrv_AllocationFailure("AMG grid relaxation points table");
      return;
   }
   for (HYPRE_Int c = 0; c < 3; c++)
   {
      pts[c + 1] = hypre_CTAlloc(HYPRE_Int, ns[c], HYPRE_MEMORY_HOST);
      if (ns[c] > 0 && !pts[c + 1])
      {
         for (HYPRE_Int k = 0; k <= c; k++) hypre_TFree(pts[k + 1], HYPRE_MEMORY_HOST);
         hypre_TFree(pts, HYPRE_MEMORY_HOST);
         hypredrv_AllocationFailure("AMG grid relaxation points");
         return;
      }
   }
   for (HYPRE_Int i = 0; i < ns[1]; i++) pts[2][i] = -1;
   if (ns[1] > 2) pts[2][ns[1] - 1] = 1;
   HYPRE_BoomerAMGSetGridRelaxPoints(precon, pts);
}

static void
AMGApplyNodalInterpolation(HYPRE_Solver precon, AMG_args *args)
{
   const AMGcsn_args *c = &args->coarsening;
   HYPRE_Int          variant =
      c->interp_vec_variant > -1 ? c->interp_vec_variant : args->interp_vec_variant;
   HYPRE_Int qmax   = variant == 2 ? 4 : 0;
   HYPRE_Int smooth = variant == 2 ? 1 : 0;
   if (c->interp_vec_qmax > -1) qmax = c->interp_vec_qmax;
   if (c->smooth_interp_vecs > -1) smooth = c->smooth_interp_vecs;
   HYPRE_BoomerAMGSetNumFunctions(precon, 3);
   HYPRE_BoomerAMGSetNodal(precon, c->nodal_type);
   if (c->nodal_type == 4) HYPRE_BoomerAMGSetNodalDiag(precon, 1);
   HYPRE_BoomerAMGSetInterpVecVariant(precon, variant);
   HYPRE_BoomerAMGSetInterpVecQMax(precon, qmax);
   HYPRE_BoomerAMGSetInterpVecAbsQTrunc(precon, c->interp_vec_abs_q_trunc);
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   HYPRE_BoomerAMGSetSmoothInterpVectors(precon, smooth);
#else
   (void)smooth;
#endif
   HYPRE_BoomerAMGSetInterpVectors(precon, args->num_rbms, args->rbms);
}

HYPRE_Int
hypredrv_AMGDestroy(HYPRE_Solver precon)
{
   /* hypre lays out hypre_ParAMGData per precision, so for another precision than this
    * file is compiled for only the hypre_Solver header is readable. Without a completed
    * setup, drop the smoother levels through the public setter, which dispatches on the
    * pushed precision. The smoother array itself is the surer sign where readable:
    * hypre clears the setup flag when a setup starts, not only when none ran. */
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   if (hypredrv_PrecisionActive() != HYPRE_OBJECT_PRECISION)
   {
      if (precon && !hypre_SolverSetupIsDone((hypre_Solver *)precon))
         HYPRE_BoomerAMGSetSmoothNumLevels(precon, 0);
      return HYPRE_BoomerAMGDestroy(precon);
   }
#endif
   hypre_ParAMGData *data = (hypre_ParAMGData *)precon;
   if (data && !hypre_ParAMGDataSmoother(data)) hypre_ParAMGDataSmoothNumLevels(data) = 0;
   return HYPRE_BoomerAMGDestroy(precon);
}

#define AS(fn, val) {HYPRE_BoomerAMGSet##fn, (val)}

void
hypredrv_AMGCreate(AMG_args *args, HYPRE_Solver *precon_ptr)
{
   HYPRE_Solver precon = NULL;
   HYPRE_BoomerAMGCreate(&precon);
   const AMGint_args *in = &args->interpolation;
   const AMGcsn_args *cn = &args->coarsening;
   const AMGagg_args *ag = &args->aggressive;
   const AMGrlx_args *rx = &args->relaxation;
   const AMGsmt_args *sm = &args->smoother;
   const struct
   {
      HYPRE_Int (*fn)(HYPRE_Solver, HYPRE_Int);
      HYPRE_Int v;
   } isets[] = {
#if HYPRE_CHECK_MIN_VERSION(23200, 0)
      AS(FilterFunctions, cn->filter_functions),
#endif
#if HYPRE_CHECK_MIN_VERSION(22100, 0)
      AS(ILUType, sm->ilu.type),
      AS(ILULevel, sm->ilu.fill_level),
      AS(ILUMaxRowNnz, sm->ilu.max_row_nnz),
      AS(ILUMaxIter, sm->num_sweeps),
#endif
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
#if HYPREDRV_HYPRE_RELEASE_NUMBER == 22900
      AS(ILULocalReordering, sm->ilu.reordering ? sm->ilu.reordering : 1),
#else
      AS(ILULocalReordering, sm->ilu.reordering),
#endif
      AS(ILUTriSolve, sm->ilu.tri_solve),
      AS(ILULowerJacobiIters, sm->ilu.lower_jac_iters),
      AS(ILUUpperJacobiIters, sm->ilu.upper_jac_iters),
#endif
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      AS(FSAIMaxSteps, sm->fsai.max_steps),
      AS(FSAIMaxStepSize, sm->fsai.max_step_size),
      AS(FSAIEigMaxIters, sm->fsai.eig_max_iters),
#endif
#if HYPRE_CHECK_MIN_VERSION(23000, 0)
      AS(FSAIAlgoType, sm->fsai.algo_type),
      AS(FSAILocalSolveType, sm->fsai.ls_type),
      AS(FSAIMaxNnzRow, sm->fsai.max_nnz_row),
      AS(FSAINumLevels, sm->fsai.num_levels),
#endif
      AS(InterpType, in->prolongation_type),
      AS(Restriction, in->restriction_type),
      AS(PMaxElmts, in->max_nnz_row),
      AS(CoarsenType, cn->type),
      AS(Sabs, cn->sabs),
      AS(SeqThreshold, cn->seq_amg_th),
      AS(MaxCoarseSize, cn->max_coarse_size),
      AS(MinCoarseSize, cn->min_coarse_size),
      AS(MaxLevels, cn->max_levels),
      AS(NumFunctions, cn->num_functions),
      AS(RAP2, cn->rap2),
      AS(ModuleRAP2, cn->mod_rap2),
      AS(KeepTranspose, cn->keep_transpose),
      AS(AggNumLevels, ag->num_levels),
      AS(AggInterpType, ag->prolongation_type),
      AS(AggPMaxElmts, ag->max_nnz_row),
      AS(AggP12MaxElmts, ag->P12_max_elements),
      AS(NumPaths, ag->num_paths),
      AS(PrintLevel, hypredrv_PrecisionPrintLevel(args->print_level)),
      AS(MaxIter, args->max_iter),
      AS(ChebyOrder, rx->chebyshev.order),
      AS(ChebyEigEst, rx->chebyshev.eig_est),
      AS(ChebyVariant, rx->chebyshev.variant),
      AS(ChebyScale, rx->chebyshev.scale),
      AS(RelaxOrder, rx->order),
      AS(SmoothType, sm->type),
      AS(SmoothNumSweeps, sm->num_sweeps),
      AS(SmoothNumLevels, sm->num_levels)};
   const struct
   {
      HYPRE_Int (*fn)(HYPRE_Solver, hypredrv_RealArg);
      HYPRE_Real v;
   } rsets[] = {
#if HYPRE_CHECK_MIN_VERSION(22100, 0)
      AS(ILUDroptol, sm->ilu.droptol),
#endif
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      AS(FSAIKapTolerance, sm->fsai.kap_tolerance),
#endif
#if HYPRE_CHECK_MIN_VERSION(23000, 0)
      AS(FSAIThreshold, sm->fsai.threshold),
#endif
      AS(StrongThresholdR, in->restrict_strong_th),
      AS(FilterThresholdR, in->restrict_filter_th),
      AS(TruncFactor, in->trunc_factor),
      AS(StrongThreshold, cn->strong_th),
      AS(MaxRowSum, cn->max_row_sum),
      AS(AggTruncFactor, ag->trunc_factor),
      AS(AggP12TruncFactor, ag->P12_trunc_factor),
      AS(Tol, args->tolerance),
      AS(ChebyFraction, rx->chebyshev.fraction),
      AS(RelaxWt, rx->weight),
      AS(OuterWt, rx->outer_weight)};
   for (size_t i = 0; i < sizeof(isets) / sizeof(isets[0]); i++)
      isets[i].fn(precon, isets[i].v);
   for (size_t i = 0; i < sizeof(rsets) / sizeof(rsets[0]); i++)
      rsets[i].fn(precon, rsets[i].v);
   if (rx->type >= 0) HYPRE_BoomerAMGSetRelaxType(precon, rx->type);
   AMGApplyRelaxSchedule(precon, args);
   if (cn->nodal) AMGApplyNodalInterpolation(precon, args);
   *precon_ptr = precon;
}
#undef AS
