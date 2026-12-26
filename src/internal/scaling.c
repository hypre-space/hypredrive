/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/scaling.h"
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <string.h>
#include "_hypre_IJ_mv.h"
#include "_hypre_parcsr_mv.h"
#include "internal/error.h"
#include "internal/field.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "internal/utils.h"
#include "logging.h"

enum
{
   SCALING_APPLIED_MAT = 1u << 0,
   SCALING_APPLIED_RHS = 1u << 1,
   SCALING_APPLIED_X   = 1u << 2
};

typedef struct
{
   int8_t left_exp, right_exp;
   bool   is_scalar;
} ScalingAlgebra;

static const ScalingAlgebra k_scaling_algebra[] = {
   [SCALING_RHS_L2]                   = {+1, +1, true},
   [SCALING_DOFMAP_MAG]               = {+1, +1, false},
   [SCALING_DOFMAP_CUSTOM]            = {+1, +1, false},
   [SCALING_DOFMAP_ROW_CUSTOM]        = {+1, 0, false},
   [SCALING_DOFMAP_COL_CUSTOM]        = {0, +1, false},
   [SCALING_DOFMAP_SIMILARITY_CUSTOM] = {-1, +1, false}};

struct Scaling_context_struct
{
   MPI_Comm comm;
   union
   {
      HYPRE_Complex scalar;
      struct
      {
         HYPRE_ParVector vec, inv;
         HYPRE_IJVector  ijvec;
      } dof;
   } factor;
   HYPRE_IJMatrix active_A, active_M;
   HYPRE_IJVector active_b, active_x;
   scaling_type_t type;
   uint8_t        applied_mask;
};

FIELD_MAP(k_scaling_type, {"rhs_l2", (int)SCALING_RHS_L2},
          {"dofmap_mag", (int)SCALING_DOFMAP_MAG},
          {"dofmap_custom", (int)SCALING_DOFMAP_CUSTOM},
          {"dofmap_row_custom", (int)SCALING_DOFMAP_ROW_CUSTOM},
          {"dofmap_col_custom", (int)SCALING_DOFMAP_COL_CUSTOM},
          {"dofmap_similarity_custom", (int)SCALING_DOFMAP_SIMILARITY_CUSTOM});

#define Scaling_FIELDS(_X, _s)                                             \
   _X(_s, enabled, FIELD_INT, FIELD_ONOFF)                                 \
   _X(_s, type, FIELD_INT, .i = SCALING_RHS_L2, .values = &k_scaling_type) \
   _X(_s, custom_values, FIELD_REAL_ARRAY)

// NOLINTNEXTLINE(bugprone-sizeof-expression): descriptors record each member's size.
FIELD_SCHEMA(Scaling, Scaling_args)

bool
hypredrv_ScalingIsApplied(const Scaling_context *ctx)
{
   return (bool)(ctx && ctx->applied_mask != 0);
}

void
hypredrv_ScalingContextDestroy(Scaling_context **ctx_ptr)
{
   if (!ctx_ptr || !*ctx_ptr) return;
   Scaling_context *ctx  = *ctx_ptr;
   MPI_Comm         comm = ctx->comm;
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   if (ctx->type != SCALING_RHS_L2)
   {
      if (ctx->factor.dof.inv) HYPRE_ParVectorDestroy(ctx->factor.dof.inv);
      if (ctx->factor.dof.ijvec) HYPRE_IJVectorDestroy(ctx->factor.dof.ijvec);
      else if (ctx->factor.dof.vec) HYPRE_ParVectorDestroy(ctx->factor.dof.vec);
   }
#endif
   free(ctx);
   *ctx_ptr = NULL;
   HYPREDRV_LOG_COMMF(3, comm, NULL, 0, "scaling context destroyed");
}

static void
ScalingRequestCheck(MPI_Comm comm, const Scaling_args *args, Scaling_context **output)
{
   const int sel[] = {(args) ? !!args->enabled : 0,
                      (args && args->enabled) ? (int)args->type : 0};
   if (!args || !output)
      hypredrv_ErrorFail(ERROR_UNKNOWN,
                         "Scaling preparation requires arguments and an output pointer");
   if (!hypredrv_CommIntsAgree(comm, sel, 2))
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Scaling enablement and type must agree across ranks");
   if (output && hypredrv_ScalingIsApplied(*output))
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Restore applied scaling before preparing another system");
}

#if HYPRE_CHECK_MIN_VERSION(30000, 0)

static bool
ScalingDofmapResolve(MPI_Comm comm, const char *label, HYPRE_IJMatrix mat_A,
                     const IntArray *dofmap, HYPRE_ParCSRMatrix *par_A_out,
                     HYPRE_BigInt *ilower_out, HYPRE_BigInt *iupper_out,
                     HYPRE_Int *nrows_out, HYPRE_Int *num_tags_out)
{
   HYPRE_ParCSRMatrix par_A = hypredrv_IJMatrixParCSR(mat_A);
   HYPRE_BigInt       rs = 0, re = 0, cs = 0, ce = 0;
   if (par_A)
      hypre_ParCSRMatrixGetLocalRange((hypre_ParCSRMatrix *)par_A, &rs, &re, &cs, &ce);
   *par_A_out  = par_A;
   *ilower_out = rs;
   *iupper_out = re;
   *nrows_out  = (HYPRE_Int)(re - rs + 1);

   int local_ok = 1;
   if (!dofmap || (dofmap->size && !dofmap->data))
      local_ok = (hypredrv_ErrorFail(ERROR_MISSING_DOFMAP,
                                     "%s scaling requires a dofmap to be set", label),
                  0);
   else if (!par_A)
      local_ok = (hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                     "%s scaling requires an assembled matrix", label),
                  0);
   else if (*nrows_out < 0 || dofmap->size != (size_t)*nrows_out)
      local_ok =
         (hypredrv_ErrorFail(ERROR_UNKNOWN,
                             "dofmap size (%zu) does not match local matrix rows (%lld)",
                             dofmap->size, (long long)*nrows_out),
          0);
   for (size_t i = 0; local_ok && i < dofmap->size; i++)
      if (dofmap->data[i] < 0)
         local_ok =
            (hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "%s scaling: negative dofmap label %d at local row %zu",
                                label, (int)dofmap->data[i], i),
             0);

   if (!hypredrv_CommAllOk(comm, local_ok))
   {
      if (local_ok)
         hypredrv_ErrorFail(ERROR_UNKNOWN, "%s scaling: invalid dofmap on another rank",
                            label);
      return false;
   }
   int max_tag = -1, global_max = -1;
   for (HYPRE_Int i = 0; i < *nrows_out; i++)
      if (dofmap->data[i] > max_tag) max_tag = dofmap->data[i];
   MPI_Allreduce(&max_tag, &global_max, 1, MPI_INT, MPI_MAX, comm);
   if (global_max == INT_MAX)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s scaling: dofmap tag overflows tag count",
                         label);
      return false;
   }
   *num_tags_out = (HYPRE_Int)global_max + 1;
   return true;
}

static void
ScalingComputeDofmapMag(MPI_Comm comm, Scaling_context *ctx, HYPRE_IJMatrix mat_A,
                        const IntArray *dofmap)
{
   HYPRE_ParCSRMatrix par_A  = NULL;
   HYPRE_BigInt       ilower = 0, iupper = 0;
   HYPRE_Int          nrows = 0, num_tags = 0;
   if (!ScalingDofmapResolve(comm, "dofmap", mat_A, dofmap, &par_A, &ilower, &iupper,
                             &nrows, &num_tags))
      return;

   HYPRE_Int *tags =
      (HYPRE_Int *)hypredrv_Malloc((size_t)nrows * sizeof(*tags), "scaling tags");
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      free(tags);
      return;
   }
   for (HYPRE_Int i = 0; i < nrows; i++) tags[i] = (HYPRE_Int)dofmap->data[i];

#ifdef HYPRE_USING_GPU
   HYPRE_MemoryLocation orig_loc =
      hypre_ParCSRMatrixMemoryLocation((hypre_ParCSRMatrix *)par_A);
   if (hypre_GetExecPolicy1(orig_loc) == HYPRE_EXEC_DEVICE)
      hypredrv_ParCSRMatrixMigrate(par_A, HYPRE_MEMORY_HOST);
#endif
   HYPRE_Int ierr = HYPRE_ParCSRMatrixComputeScalingTagged(
      par_A, 1, HYPRE_MEMORY_HOST, num_tags, tags, &ctx->factor.dof.vec);
   free(tags);
#ifdef HYPRE_USING_GPU
   if (hypre_GetExecPolicy1(orig_loc) == HYPRE_EXEC_DEVICE)
   {
      if (!ierr) hypre_ParVectorMigrate((hypre_ParVector *)ctx->factor.dof.vec, orig_loc);
      hypredrv_ParCSRMatrixMigrate(par_A, orig_loc);
   }
#endif
   HYPRE_SAFE_CALL(ierr);
}

static bool
ScalingCustomValuesValid(MPI_Comm comm, const DoubleArray *cv, HYPRE_Int num_tags)
{
   if (!cv || !cv->size || !cv->data)
   {
      hypredrv_ErrorFail(ERROR_UNKNOWN,
                         "custom dofmap scaling requires custom_values to be set");
   }
   else
   {
      for (size_t i = 0; i < cv->size; i++)
         if (!hypredrv_DoubleIsFinite(cv->data[i]) || cv->data[i] == 0.0)
         {
            hypredrv_ErrorFail(
               ERROR_INVALID_VAL,
               "custom dofmap scaling requires finite, nonzero custom_values (entry %zu)",
               i);
            break;
         }
      if (!hypredrv_ErrorCodeActive() && (size_t)num_tags != cv->size)
         hypredrv_ErrorFail(
            ERROR_UNKNOWN,
            "dofmap_custom: number of custom_values (%zu) does not match number of "
            "unique dofmap tags (%lld)",
            cv->size, (long long)num_tags);
   }
   return (bool)(!hypredrv_DistributedErrorStateSync(comm));
}

static void
ScalingComputeDofmapCustom(MPI_Comm comm, const Scaling_args *args, Scaling_context *ctx,
                           HYPRE_IJMatrix mat_A, const IntArray *dofmap)
{
   HYPRE_ParCSRMatrix par_A  = NULL;
   HYPRE_BigInt       ilower = 0, iupper = 0;
   HYPRE_Int          nrows = 0, num_tags = 0;
   if (!ScalingDofmapResolve(comm, "custom dofmap", mat_A, dofmap, &par_A, &ilower,
                             &iupper, &nrows, &num_tags))
      return;
   if (!ScalingCustomValuesValid(comm, args->custom_values, num_tags)) return;

   HYPRE_MemoryLocation memloc =
      hypre_ParCSRMatrixMemoryLocation((hypre_ParCSRMatrix *)par_A);
   if (memloc == HYPRE_MEMORY_UNDEFINED) memloc = HYPRE_MEMORY_HOST;

   HYPRE_SAFE_CALL(hypredrv_IJVectorCreateParCSR(comm, ilower, iupper, memloc,
                                                 &ctx->factor.dof.ijvec));
   HYPRE_Complex *h_vals =
      nrows > 0 ? hypre_TAlloc(HYPRE_Complex, nrows, HYPRE_MEMORY_HOST) : NULL;
   const HYPRE_Complex *vals     = h_vals;
   bool                 alloc_ok = (bool)(nrows == 0 || h_vals != NULL);
#ifdef HYPRE_USING_GPU
   HYPRE_Complex *d_vals = NULL;
   if (alloc_ok && nrows > 0 && memloc == HYPRE_MEMORY_DEVICE)
   {
      vals = d_vals = hypre_TAlloc(HYPRE_Complex, nrows, HYPRE_MEMORY_DEVICE);
      alloc_ok      = (bool)(d_vals != NULL);
   }
#endif
   if (!hypredrv_CommAllOk(comm, (int)alloc_ok))
   {
      hypre_TFree(h_vals, HYPRE_MEMORY_HOST);
#ifdef HYPRE_USING_GPU
      hypre_TFree(d_vals, HYPRE_MEMORY_DEVICE);
#endif
      hypredrv_AllocationFailure("Failed to allocate custom scaling values");
      return;
   }
   for (HYPRE_Int i = 0; i < nrows; i++)
      h_vals[i] = (HYPRE_Complex)args->custom_values->data[dofmap->data[i]];
#ifdef HYPRE_USING_GPU
   if (d_vals)
      hypre_TMemcpy(d_vals, h_vals, HYPRE_Complex, nrows, HYPRE_MEMORY_DEVICE,
                    HYPRE_MEMORY_HOST);
#endif
   HYPRE_Int ierr = HYPRE_IJVectorSetValues(ctx->factor.dof.ijvec, nrows, NULL, vals);
   if (!ierr) ierr = HYPRE_IJVectorAssemble(ctx->factor.dof.ijvec);
   hypre_TFree(h_vals, HYPRE_MEMORY_HOST);
#ifdef HYPRE_USING_GPU
   if (d_vals) hypre_TFree(d_vals, HYPRE_MEMORY_DEVICE);
#endif
   HYPRE_SAFE_CALL(ierr);
   ctx->factor.dof.vec = hypredrv_IJVectorParVector(ctx->factor.dof.ijvec);
}

static hypre_ParVector *
ScalingFactorForExp(const Scaling_context *ctx, int exp)
{
   if (exp > 0) return (hypre_ParVector *)ctx->factor.dof.vec;
   if (exp < 0) return (hypre_ParVector *)ctx->factor.dof.inv;
   return NULL;
}

static int
ScalingTransformVector(const Scaling_context *ctx, HYPRE_IJVector vec,
                       scaling_vector_kind_t kind, bool apply)
{
   if (!ctx || !vec) return 0;
   if (kind == SCALING_VECTOR_INITIAL_GUESS)
   {
      if (!(ctx->applied_mask & SCALING_APPLIED_X)) return 0;
      kind = SCALING_VECTOR_UNKNOWN;
   }
   const ScalingAlgebra *alg  = &k_scaling_algebra[ctx->type];
   int                   sign = apply ? 1 : -1;
   int                   exp =
      (kind == SCALING_VECTOR_RHS) ? (alg->left_exp * sign) : (-alg->right_exp * sign);
   if (!exp) return 0;

   hypre_ParVector *par_vec = (hypre_ParVector *)hypredrv_IJVectorParVector(vec);
   if (!par_vec)
   {
      hypredrv_ErrorFail(ERROR_UNKNOWN, "ScalingTransformVector: vector object is NULL");
      HYPREDRV_LOG_COMMF(2, hypredrv_IJVectorComm(vec), NULL, 0,
                         "scaling vector transform failed: IJ vector object is NULL");
      return 0;
   }
   if (alg->is_scalar)
   {
      HYPRE_Complex s = ctx->factor.scalar;
      hypre_ParVectorScale(exp > 0 ? s : (1.0 / s), par_vec);
      return 1;
   }
   hypre_ParVector *scale = (hypre_ParVector *)ctx->factor.dof.vec;
   if (exp > 0)
   {
      hypre_ParVectorPointwiseProduct(scale, par_vec, &par_vec);
   }
   else
   {
#if HYPRE_CHECK_MIN_VERSION(30100, 18)
      hypre_ParVectorPointwiseDivision(scale, par_vec, &par_vec);
#else
      hypre_ParVectorPointwiseProduct((hypre_ParVector *)ctx->factor.dof.inv, par_vec,
                                      &par_vec);
#endif
   }
   return 1;
}

static void
ScalingTransformMatrices(const Scaling_context *ctx, HYPRE_ParCSRMatrix par_A,
                         HYPRE_ParCSRMatrix par_M, bool apply)
{
   const ScalingAlgebra *alg  = &k_scaling_algebra[ctx->type];
   int                   sign = apply ? 1 : -1;
   if (alg->is_scalar)
   {
      HYPRE_Complex s2 = ctx->factor.scalar * ctx->factor.scalar;
      HYPRE_Complex f  = apply ? s2 : (1.0 / s2);
      hypre_ParCSRMatrixScale(par_A, f);
      if (par_M != par_A) hypre_ParCSRMatrixScale(par_M, f);
      return;
   }
   hypre_ParVector *left  = ScalingFactorForExp(ctx, alg->left_exp * sign);
   hypre_ParVector *right = ScalingFactorForExp(ctx, alg->right_exp * sign);
   hypre_ParCSRMatrixDiagScale(par_A, left, right);
   if (par_M != par_A) hypre_ParCSRMatrixDiagScale(par_M, left, right);
}

static void
ScalingCacheInverse(Scaling_context *cand)
{
   hypre_ParVector *inv = NULL;
   if (cand->factor.dof.vec)
      hypre_ParVectorPointwiseInverse((hypre_ParVector *)cand->factor.dof.vec, &inv);
   cand->factor.dof.inv = (HYPRE_ParVector)inv;
   if (!inv) hypredrv_AllocationFailure("Failed to cache the inverse scaling vector");
}

bool
hypredrv_ScalingPrepare(MPI_Comm comm, const Scaling_args *args, Scaling_context **output,
                        HYPRE_IJMatrix mat_A, HYPRE_IJVector vec_b,
                        const IntArray *dofmap)
{
   ScalingRequestCheck(comm, args, output);
   hypre_ParVector *native_b =
      (args && args->enabled && args->type == SCALING_RHS_L2)
         ? (hypre_ParVector *)hypredrv_IJVectorRequireLocal(
              vec_b, "RHS scaling requires an initialized RHS vector")
         : NULL;
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_DistributedErrorStateSync(comm)) return false;
   if (!args->enabled)
   {
      hypredrv_ScalingContextDestroy(output);
      return true;
   }

   Scaling_context *cand =
      (Scaling_context *)hypredrv_Calloc(1, sizeof(*cand), "scaling runtime");
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      free(cand);
      return false;
   }
   cand->comm = comm;
   cand->type = args->type;

   switch (args->type)
   {
      case SCALING_RHS_L2:
      {
         double norm = sqrt((double)hypre_ParVectorInnerProd(native_b, native_b));
         if (!hypredrv_DoubleIsFinite(norm) || norm < 0.0)
            hypredrv_ErrorFail(ERROR_INVALID_VAL, "Scaling requires a finite RHS norm");
         else cand->factor.scalar = norm > 0.0 ? 1.0 / sqrt(norm) : 1.0;
         break;
      }
      case SCALING_DOFMAP_MAG:
         ScalingComputeDofmapMag(comm, cand, mat_A, dofmap);
         break;
      case SCALING_DOFMAP_CUSTOM:
      case SCALING_DOFMAP_ROW_CUSTOM:
      case SCALING_DOFMAP_COL_CUSTOM:
      case SCALING_DOFMAP_SIMILARITY_CUSTOM:
         ScalingComputeDofmapCustom(comm, args, cand, mat_A, dofmap);
         break;
      default:
         hypredrv_ErrorFail(ERROR_UNKNOWN, "Unknown scaling type: %d", (int)args->type);
         break;
   }
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_DistributedErrorStateSync(comm)) goto fail;

   if (args->type != SCALING_RHS_L2) ScalingCacheInverse(cand);
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_DistributedErrorStateSync(comm)) goto fail;

   hypredrv_ScalingContextDestroy(output);
   *output = cand;
   HYPREDRV_LOG_COMMF(3, comm, NULL, 0, "scaling context prepared (type=%d)",
                      (int)args->type);
   return true;

fail:
   hypredrv_ScalingContextDestroy(&cand);
   return false;
}

static bool
ScalingTransformStep(Scaling_context *ctx, HYPRE_ParCSRMatrix par_A,
                     HYPRE_ParCSRMatrix par_M, HYPRE_IJVector vec_b, HYPRE_IJVector vec_x,
                     uint8_t bit, bool apply, int log_rank)
{
   if (!apply && !(ctx->applied_mask & bit)) return true;
   if (bit == SCALING_APPLIED_MAT)
   {
      ScalingTransformMatrices(ctx, par_A, par_M, apply);
      ctx->applied_mask ^= bit;
      return true;
   }
   bool is_rhs = (bool)(bit == SCALING_APPLIED_RHS);
   if (ScalingTransformVector(ctx, is_rhs ? vec_b : vec_x,
                              is_rhs ? SCALING_VECTOR_RHS : SCALING_VECTOR_UNKNOWN,
                              apply))
      ctx->applied_mask ^= bit;
   if (!hypredrv_ErrorCodeGet()) return true;
   HYPREDRV_LOGF(2, log_rank, NULL, 0, "scaling %s failed: %s vector transform error",
                 apply ? "apply" : "undo", is_rhs ? "RHS" : "unknown");
   return false;
}

static void
ScalingTransformSystem(Scaling_context *ctx, HYPRE_IJMatrix mat_A, HYPRE_IJMatrix mat_M,
                       HYPRE_IJVector vec_b, HYPRE_IJVector vec_x, bool apply)
{
   if (!ctx || (!apply && !ctx->applied_mask)) return;
   int log_rank = hypredrv_LogEnabled(2) ? hypredrv_LogRankFromComm(ctx->comm) : -1;
   if (apply && ctx->applied_mask)
   {
      HYPREDRV_LOGF(3, log_rank, NULL, 0, "scaling apply skipped (already applied)");
      return;
   }
   if (apply)
   {
      ctx->active_A = mat_A;
      ctx->active_M = mat_M;
      ctx->active_b = vec_b;
      ctx->active_x = vec_x;
   }
   else
   {
      mat_A = ctx->active_A;
      mat_M = ctx->active_M;
      vec_b = ctx->active_b;
      vec_x = ctx->active_x;
   }

   uint32_t saved_err = ERROR_NONE;
   if (!apply)
   {
      saved_err = hypredrv_ErrorCodeGet();
      hypredrv_ErrorCodeReset(saved_err);
   }
   const char *action = apply ? "apply" : "undo";
   HYPREDRV_LOGF(3, log_rank, NULL, 0, "scaling %s begin (type=%d)", action,
                 (int)ctx->type);

   HYPRE_ParCSRMatrix par_A = hypredrv_IJMatrixParCSR(mat_A);
   HYPRE_ParCSRMatrix par_M =
      (mat_M && mat_M != mat_A) ? hypredrv_IJMatrixParCSR(mat_M) : par_A;

   /* Apply order: MAT -> RHS -> X; undo reverses: X -> RHS -> MAT. */
   const uint8_t order[3] = {SCALING_APPLIED_MAT, SCALING_APPLIED_RHS, SCALING_APPLIED_X};
   for (int s = 0; s < 3; s++)
      if (!ScalingTransformStep(ctx, par_A, par_M, vec_b, vec_x, order[apply ? s : 2 - s],
                                apply, log_rank))
         break;

   if (!ctx->applied_mask)
   {
      ctx->active_A = ctx->active_M = NULL;
      ctx->active_b = ctx->active_x = NULL;
   }
   if (!apply) hypredrv_ErrorAdoptMask(saved_err);
   HYPREDRV_LOGF(3, log_rank, NULL, 0, "scaling %s end (is_applied=%d)", action,
                 (int)(ctx->applied_mask != 0));
}

#else /* HYPRE < 3.0.0 */

static int
ScalingTransformVector(const Scaling_context *ctx, HYPRE_IJVector vec,
                       scaling_vector_kind_t kind, bool apply)
{
   (void)kind;
   if (!ctx || !vec) return 0;
   HYPREDRV_LOG_COMMF(2, hypredrv_IJVectorComm(vec), NULL, 0,
                      "scaling %s-vector failed: requires Hypre >= v3.0.0",
                      apply ? "apply-to" : "undo-on");
   return 0;
}

bool
hypredrv_ScalingPrepare(MPI_Comm comm, const Scaling_args *args, Scaling_context **output,
                        HYPRE_IJMatrix mat_A, HYPRE_IJVector vec_b,
                        const IntArray *dofmap)
{
   (void)mat_A;
   (void)vec_b;
   (void)dofmap;
   ScalingRequestCheck(comm, args, output);
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_DistributedErrorStateSync(comm)) return false;
   hypredrv_ScalingContextDestroy(output);
   HYPREDRV_LOG_COMMF(2, comm, NULL, 0, "scaling disabled (requires Hypre >= v3.0.0)");
   return true;
}

static void
ScalingTransformSystem(Scaling_context *ctx, HYPRE_IJMatrix mat_A, HYPRE_IJMatrix mat_M,
                       HYPRE_IJVector vec_b, HYPRE_IJVector vec_x, bool apply)
{
   (void)mat_A;
   (void)mat_M;
   (void)vec_b;
   (void)vec_x;
   if (!ctx || (!apply && !ctx->applied_mask)) return;
   int log_rank = hypredrv_LogEnabled(2) ? hypredrv_LogRankFromComm(ctx->comm) : -1;
   HYPREDRV_LOGF(2, log_rank, NULL, 0, "scaling %s failed: requires Hypre >= v3.0.0",
                 apply ? "apply" : "undo");
}

#endif /* HYPRE >= 3.0.0 */

void
hypredrv_ScalingApplyToVector(const Scaling_context *ctx, HYPRE_IJVector vec,
                              scaling_vector_kind_t kind)
{
   ScalingTransformVector(ctx, vec, kind, true);
}

void
hypredrv_ScalingUndoOnVector(const Scaling_context *ctx, HYPRE_IJVector vec,
                             scaling_vector_kind_t kind)
{
   ScalingTransformVector(ctx, vec, kind, false);
}

void
hypredrv_ScalingApplyToSystem(Scaling_context *ctx, HYPRE_IJMatrix mat_A,
                              HYPRE_IJMatrix mat_M, HYPRE_IJVector vec_b,
                              HYPRE_IJVector vec_x)
{
   ScalingTransformSystem(ctx, mat_A, mat_M, vec_b, vec_x, true);
}

void
hypredrv_ScalingUndoOnSystem(Scaling_context *ctx)
{
   ScalingTransformSystem(ctx, NULL, NULL, NULL, NULL, false);
}
