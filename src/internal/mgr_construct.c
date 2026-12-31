/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <mpi.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "_hypre_parcsr_mv.h"
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
#include "HYPRE_parcsr_mv_mp.h"
#endif
#include "internal/error.h"
#include "internal/linsys.h"
#include "internal/mgr_internal.h"
#include "logging.h"

#define MGR_FAIL(ret, code, ...) (hypredrv_ErrorFail((code), __VA_ARGS__), (ret))

static const int *
MGRSelectDofLabels(const IntArray *dofmap, size_t *count)
{
   if (dofmap->g_unique_data && dofmap->g_unique_size > 0)
   {
      bool inc = true;
      for (size_t i = 1; i < dofmap->g_unique_size && inc; i++)
         inc = (bool)(dofmap->g_unique_data[i] > dofmap->g_unique_data[i - 1]);
      if (inc)
      {
         *count = dofmap->g_unique_size;
         return dofmap->g_unique_data;
      }
   }
   if (dofmap->unique_data && dofmap->unique_size > 0)
   {
      *count = dofmap->unique_size;
      return dofmap->unique_data;
   }
   *count = (dofmap->data && dofmap->size > 0) ? dofmap->size : 0;
   return *count ? dofmap->data : NULL;
}

int
hypredrv_MGRBuildDofLabelPresenceMask(const IntArray *dofmap, size_t *space_out,
                                      size_t *present_out, HYPRE_Int **mask_out)
{
   if (!dofmap || !space_out || !mask_out)
      return MGR_FAIL(0, ERROR_INVALID_VAL,
                      "Invalid arguments while building MGR dof label presence mask");
   *space_out = 0;
   *mask_out  = NULL;
   if (present_out) *present_out = 0;
   size_t     num_labels = 0;
   const int *labels     = MGRSelectDofLabels(dofmap, &num_labels);
   size_t     space      = dofmap->g_unique_size;
   if (labels)
   {
      int max_label = -1;
      for (size_t i = 0; i < num_labels; i++)
      {
         if (labels[i] < 0)
            return MGR_FAIL(0, ERROR_INVALID_VAL,
                            "Invalid negative dof label %d in dofmap", labels[i]);
         if (labels[i] > max_label) max_label = labels[i];
      }
      space = (size_t)max_label + 1;
   }
   else if (!space)
   {
      return MGR_FAIL(0, ERROR_INVALID_VAL, "MGR requires a non-empty dofmap");
   }
   HYPRE_Int *mask =
      (HYPRE_Int *)hypredrv_Calloc(space, sizeof(HYPRE_Int), "MGR dof label mask");
   if (!mask) return 0;
   size_t present = 0;
   if (!labels)
   {
      for (size_t i = 0; i < space; i++) mask[i] = 1;
      present = space;
   }
   else
   {
      for (size_t i = 0; i < num_labels; i++)
      {
         present += (size_t)(!mask[labels[i]]);
         mask[labels[i]] = 1;
      }
   }
   *space_out = space;
   *mask_out  = mask;
   if (present_out) *present_out = present;
   return 1;
}

typedef struct
{
   HYPRE_Int *label_state, *label_to_dense, *markers;
   HYPRE_Int *c_dofs[MAX_MGR_LEVELS - 1], num_c_dofs[MAX_MGR_LEVELS - 1];
   HYPRE_Int  active_level_map[MAX_MGR_LEVELS - 1];
   HYPRE_Int  num_dofs, num_dofs_hypre, num_active_dofs, num_levels;
} MGRCreatePlan;

static void
MGRCreatePlanDispose(MGRCreatePlan *plan)
{
   for (int i = 0; i < MAX_MGR_LEVELS - 1; i++) free(plan->c_dofs[i]);
   free(plan->markers);
   free(plan->label_state);
   free(plan->label_to_dense);
   *plan = (MGRCreatePlan){0};
}

static bool
MGRPlanBuildMarkers(const IntArray *dofmap, MGRCreatePlan *plan)
{
   plan->markers = (HYPRE_Int *)hypredrv_Malloc(
      (dofmap->size ? dofmap->size : 1) * sizeof(HYPRE_Int), "MGR point-marker array");
   if (!plan->markers) return false;
   for (size_t i = 0; i < dofmap->size; i++)
   {
      HYPRE_Int raw = (HYPRE_Int)dofmap->data[i];
      if (!plan->label_to_dense)
      {
         plan->markers[i] = raw;
         continue;
      }
      if (raw < 0 || raw >= plan->num_dofs || plan->label_to_dense[raw] < 0)
         return MGR_FAIL(false, ERROR_INVALID_VAL,
                         "Invalid dof label %d during MGR dense remap", (int)raw);
      plan->markers[i] = plan->label_to_dense[raw];
   }
   return true;
}

static bool
MGRPlanEliminateLevel(MGR_args *args, HYPRE_Int lvl, size_t space, bool ignore_oob,
                      MGRCreatePlan *plan, HYPRE_Int *remaining, HYPRE_Int *active)
{
   HYPRE_Int            eliminated = 0;
   const StackIntArray *f_dofs     = &args->level[lvl].f_dofs;
   for (size_t i = 0; i < f_dofs->size; i++)
   {
      HYPRE_Int lbl = f_dofs->data[i];
      if (lbl < 0 || lbl >= plan->num_dofs)
      {
         if (lbl >= 0 && ignore_oob) continue;
         return MGR_FAIL(false, ERROR_INVALID_VAL,
                         "Invalid MGR level %d f_dofs label %d (valid range: [0,%d])",
                         (int)lvl, (int)lbl, (int)plan->num_dofs - 1);
      }
      if (!plan->label_state[lbl]) continue;
      if (plan->label_state[lbl] == 2)
         return MGR_FAIL(
            false, ERROR_INVALID_VAL,
            "Duplicate/previously eliminated MGR f_dofs label %d at level %d", (int)lbl,
            (int)lvl);
      plan->label_state[lbl] = 2;
      eliminated++;
   }
   if (!eliminated) return true;
   *remaining -= eliminated;
   HYPRE_Int slot = (*active)++;
   plan->c_dofs[slot] =
      (HYPRE_Int *)hypredrv_Calloc(space, sizeof(HYPRE_Int), "MGR C-point buffer");
   if (!plan->c_dofs[slot]) return false;
   for (HYPRE_Int i = 0, k = 0; i < plan->num_dofs; i++)
      if (plan->label_state[i] == 1) plan->c_dofs[slot][k++] = i;
   plan->num_c_dofs[slot]       = *remaining;
   plan->active_level_map[slot] = args->active_level_map[slot] = lvl;
   return true;
}

static bool
MGRPlanBuild(MGR_args *args, MGRCreatePlan *plan, const Stats *stats, int next_ls_id)
{
   IntArray *dofmap        = args->dofmap;
   args->num_active_levels = 0;
   memset(args->active_level_map, 0, sizeof(args->active_level_map));
   size_t space = 0, present = 0;
   if (!hypredrv_MGRBuildDofLabelPresenceMask(dofmap, &space, &present,
                                              &plan->label_state))
      return false;
   plan->num_dofs = plan->num_dofs_hypre = (HYPRE_Int)space;
   plan->num_active_dofs                 = (HYPRE_Int)present;
   bool ignore_oob =
      (bool)(dofmap->g_unique_size > 0 && plan->num_active_dofs == plan->num_dofs);
   HYPRE_Int remaining = plan->num_active_dofs, active = 0;
   for (HYPRE_Int lvl = 0; lvl < args->num_levels - 1; lvl++)
      if (!MGRPlanEliminateLevel(args, lvl, space, ignore_oob, plan, &remaining, &active))
         return false;
   plan->num_levels        = active + 1;
   args->num_active_levels = active;
   if (plan->num_active_dofs > 0 && plan->num_active_dofs < plan->num_dofs)
   {
      plan->label_to_dense =
         (HYPRE_Int *)hypredrv_Malloc(space * sizeof(HYPRE_Int), "MGR dense label remap");
      if (!plan->label_to_dense) return false;
      for (HYPRE_Int i = 0, dense = 0; i < plan->num_dofs; i++)
         plan->label_to_dense[i] = plan->label_state[i] ? dense++ : -1;
      plan->num_dofs_hypre = plan->num_active_dofs;
      for (HYPRE_Int l = 0; l < active; l++)
         for (HYPRE_Int i = 0; i < plan->num_c_dofs[l]; i++)
            plan->c_dofs[l][i] = plan->label_to_dense[plan->c_dofs[l][i]];
   }
   HYPREDRV_LOG_COMMF(4, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                      "MGR stage after c-point assembly: code=0x%x num_dofs_hypre=%d",
                      hypredrv_ErrorCodeGet(), (int)plan->num_dofs_hypre);
   return MGRPlanBuildMarkers(dofmap, plan);
}

typedef struct
{
   HYPRE_Int any_q, any_poly_q, any_afsai_q, bs_count, bs_lvl, bs_mode, saw_p2;
   bool      bad_interp, bad_upcycle, bad_mq, bad_bs_lvl;
} MGRFeatureScan;

#define MGR_CHECK(cond, msg)                                               \
   do                                                                      \
   {                                                                       \
      if (cond) return MGR_FAIL(false, ERROR_INVALID_PRECON, "%s", (msg)); \
   } while (0)

#if HYPREDRV_HAS_MGR_DEV_FEATURES
static bool
MGRValidateBacksolve(const MGR_args *args, const MGRFeatureScan *s, bool v10_clean,
                     HYPRE_Int last_level)
{
   const MGRComponent_args *cl = &args->coarsest_level;
   MGR_CHECK(s->bs_mode == 2 &&
                !(cl->type <= 0 && !cl->use_krylov && !cl->reuse.present &&
                  cl->amg.max_iter == 1 && cl->amg.tolerance == 0.0),
             "MGR matched_f_backsolve: gmres1 requires a managed AMG coarsest solver "
             "with max_iter: 1, tolerance: 0, and no nested solver or component reuse");
   MGR_CHECK(!v10_clean || s->bs_count != 1 || s->bs_lvl != last_level ||
                args->max_iter != 1 || args->tolerance != 0.0 || s->any_q,
             "MGR matched_f_backsolve requires exactly one selected final active "
             "reduction level, max_iter: 1, tolerance: 0, a V(1,0) cycle, "
             "interp_sweeps: 0, coarse_th: 0, injection_upcycle: off, and "
             "matched_q: off");
   MGR_CHECK(s->bad_bs_lvl,
             "MGR matched_f_backsolve level requires P2/R0/Galerkin, one managed "
             "symmetric-diagonally-scaled AMG F sweep with max_iter: 1 and tolerance: "
             "0, no nested solver/component reuse/projected RBMs, and no global "
             "relaxation");
   return true;
}

static bool
MGRValidateMatchedFeatures(const MGR_args *args, const MGRFeatureScan *s, bool v10_clean,
                           HYPRE_Int last_level)
{
   if (s->any_q)
   {
      MGR_CHECK(s->bad_mq,
                "MGR matched_q levels require jacobi P2, injection R0, Galerkin, one "
                "built-in Jacobi F sweep, and no global smoother");
      MGR_CHECK(!v10_clean,
                "MGR matched_q requires interp_sweeps: 0, coarse_th: 0, "
                "injection_upcycle: off, and an active pre-only V-cycle hierarchy");
      MGR_CHECK(s->any_poly_q && (args->pmax <= 0 || args->matched_q_sweeps <= 0 ||
                                  !(args->matched_q_weight >= HYPRE_REAL_MIN &&
                                    args->matched_q_weight <= 1.0)),
                "MGR polynomial matched_q requires pmax > 0, matched_q_sweeps > 0, and "
                "matched_q_weight in [HYPRE_REAL_MIN,1]");
#ifdef HYPRE_COMPLEX
      MGR_CHECK(s->any_afsai_q,
                "MGR matched_q: afsai requires a real hypre build advertising matched "
                "aFSAI Q");
#else
      MGR_CHECK(s->any_afsai_q && args->pmax != 4,
                "MGR matched_q: afsai requires pmax: 4 as the FSAI factor row bound");
#endif
   }
   return (bool)((s->bs_count == 0) ||
                 MGRValidateBacksolve(args, s, v10_clean, last_level));
}
#endif

static bool
MGRValidateDevFeatures(const MGR_args *args, const MGRCreatePlan *plan,
                       const MGRFeatureScan *s)
{
#if !HYPREDRV_HAS_MGR_DEV_FEATURES
   (void)plan;
   MGR_CHECK(args->interp_sweeps > 0,
             "MGR interp_sweeps requires a hypre build with bounded P2 refinement");
   MGR_CHECK(args->injection_upcycle != 0,
             "MGR injection_upcycle requires a hypre build advertising that feature");
   MGR_CHECK(s->any_q != 0,
             "MGR matched_q requires a hypre build advertising matched sparse Q");
   MGR_CHECK(s->bs_count > 0,
             "MGR matched_f_backsolve requires a hypre build advertising that feature");
   return true;
#else
   bool v10_clean =
      (bool)(args->cycle == 1 && args->cycle_smooth_pos == 1 && !args->interp_sweeps &&
             !args->injection_upcycle && args->coarse_th == 0.0 && plan->num_levels > 1);
   if (args->interp_sweeps > 0)
   {
      MGR_CHECK(
         args->pmax <= 0 ||
            !(args->interp_weight >= HYPRE_REAL_MIN && args->interp_weight <= 1.0),
         "MGR interp_sweeps requires pmax > 0 and interp_weight in [HYPRE_REAL_MIN,1]");
      MGR_CHECK(!s->saw_p2,
                "MGR interp_sweeps requires at least one active P2 reduction level");
      MGR_CHECK(s->bad_interp,
                "MGR interp_sweeps requires P2/R0/Galerkin at every refined level and "
                "does not support block-Jacobi interpolation");
   }
   if (args->injection_upcycle)
   {
      MGR_CHECK(args->injection_upcycle != 1 || args->cycle != 1 ||
                   args->cycle_smooth_pos != 3 || args->interp_sweeps ||
                   plan->num_levels <= 1,
                "MGR injection_upcycle requires an active V(1,1) reduction hierarchy and "
                "interp_sweeps: 0");
      MGR_CHECK(s->bad_upcycle,
                "MGR injection_upcycle requires P2/R0/Galerkin and active F relaxation "
                "at every reduction level");
   }
   return MGRValidateMatchedFeatures(args, s, v10_clean, plan->num_levels - 2);
#endif
}

static void
MGRScanMatchedFeatures(MGRFeatureScan *s, const MGR_args *args, const MGRlvl_args *lv,
                       HYPRE_Int level, bool p2r0, bool no_g)
{
   const MGRComponent_args *fr = &lv->f_relaxation;
   s->saw_p2 |= (lv->prolongation_type == 2);
   s->any_q |= lv->matched_q;
   s->any_poly_q |= (lv->matched_q == 1);
   s->any_afsai_q |= (lv->matched_q == 2);
   if (lv->matched_f_backsolve)
   {
      s->bs_lvl  = level;
      s->bs_mode = lv->matched_f_backsolve;
      s->bs_count++;
      s->bad_bs_lvl = (bool)(s->bad_bs_lvl || !p2r0 || !no_g || fr->type != 2 ||
                             fr->num_sweeps != 1 || fr->symmetric_diagonal_scaling != 1 ||
                             fr->use_krylov || fr->reuse.present || args->vec_nn ||
                             fr->amg.max_iter != 1 || fr->amg.tolerance != 0.0);
   }
}

static void
MGRScanInterpFeatures(MGRFeatureScan *s, const MGR_args *args, const MGRlvl_args *lv,
                      bool p2r0, bool no_g)
{
   const MGRComponent_args *fr = &lv->f_relaxation;
   if (args->interp_sweeps > 0 &&
       ((lv->prolongation_type >= 12 && lv->prolongation_type <= 14) ||
        (lv->prolongation_type == 2 && !p2r0)))
      s->bad_interp = true;
   if (args->injection_upcycle && !(p2r0 && fr->type >= 0 && fr->num_sweeps > 0))
      s->bad_upcycle = true;
   if (lv->matched_q &&
       !(p2r0 && no_g && fr->type == 7 && fr->num_sweeps == 1 && !fr->use_krylov))
      s->bad_mq = true;
}

static bool
MGRValidateConfiguration(const MGR_args *args, const MGRCreatePlan *plan,
                         HYPRE_Int *any_poly_q_out)
{
   MGR_CHECK(args->interp_sweeps < 0, "MGR interp_sweeps must be nonnegative");
   for (HYPRE_Int l = 0; l < args->num_levels - 1; l++)
   {
      MGR_CHECK((unsigned)args->level[l].matched_q > 2u,
                "MGR level matched_q must be 'off', 'polynomial'/'on', or 'afsai'");
      MGR_CHECK((unsigned)args->level[l].matched_f_backsolve > 2u,
                "MGR level matched_f_backsolve must be 'off', 'on', or 'gmres1'");
   }
   MGRFeatureScan s = {.bs_lvl = -1};
   for (HYPRE_Int i = 0; i < plan->num_levels - 1; i++)
   {
      const MGRlvl_args       *lv = &args->level[plan->active_level_map[i]];
      const MGRComponent_args *gr = &lv->g_relaxation;
      bool p2r0 = (bool)(lv->prolongation_type == 2 && !lv->restriction_type &&
                         !lv->coarse_level_type);
      bool no_g = (bool)(gr->type < 0 && !gr->use_krylov);
      MGRScanMatchedFeatures(&s, args, lv, i, p2r0, no_g);
      MGRScanInterpFeatures(&s, args, lv, p2r0, no_g);
   }
   *any_poly_q_out = s.any_poly_q;
   if (!args->interp_sweeps && !args->injection_upcycle && !s.any_q && !s.bs_count)
      return true;
   return MGRValidateDevFeatures(args, plan, &s);
}
#undef MGR_CHECK

static void
MGRApplyLevelSettings(HYPRE_Solver precon, const MGR_args *args,
                      const MGRCreatePlan *plan, const Stats *stats, int next_ls_id)
{
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   struct
   {
      HYPRE_Int f_type[MAX_MGR_LEVELS - 1], f_sw[MAX_MGR_LEVELS - 1];
      HYPRE_Int g_type[MAX_MGR_LEVELS - 1], g_sw[MAX_MGR_LEVELS - 1];
      HYPRE_Int p_type[MAX_MGR_LEVELS - 1], r_type[MAX_MGR_LEVELS - 1];
      HYPRE_Int c_type[MAX_MGR_LEVELS - 1], mq[MAX_MGR_LEVELS - 1];
      HYPRE_Int bs[MAX_MGR_LEVELS - 1];
   } la;
   memset(&la, 0, sizeof(la));
   HYPRE_Int any_mq = 0, any_bs = 0;
   for (HYPRE_Int i = 0; i < plan->num_levels - 1; i++)
   {
      HYPRE_Int          orig = plan->active_level_map[i];
      const MGRlvl_args *lv   = &args->level[orig];
      HYPRE_Int          ft   = lv->f_relaxation.type;
      if (lv->f_relaxation.use_krylov) ft = MGR_FRLX_TYPE_CUSTOM_SOLVER_CB;
      else if (ft == MGR_FRLX_TYPE_NESTED_MGR) ft = 7;
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      else if (ft == MGR_SOLVER_TYPE_SCHWARZ) ft = MGR_FRLX_TYPE_CUSTOM_SOLVER_CB;
#endif
#if !HYPRE_CHECK_MIN_VERSION(22900, 0)
      else if (ft == 7) ft = 0;
#endif
      la.f_type[i] = ft;
      la.f_sw[i]   = lv->f_relaxation.num_sweeps;
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
      la.g_type[i] = hypredrv_MGRGRelaxUsesUserSmoother(&lv->g_relaxation)
                        ? MGR_GRLX_TYPE_USER_SMOOTHER
                        : lv->g_relaxation.type;
#else
      la.g_type[i] = lv->g_relaxation.type;
#endif
      la.g_sw[i]   = lv->g_relaxation.num_sweeps;
      la.p_type[i] = hypredrv_MGRLevelInterpTypeCompat(lv->prolongation_type, stats,
                                                       next_ls_id, orig);
      la.r_type[i] = lv->restriction_type;
      la.c_type[i] = lv->coarse_level_type;
      la.mq[i]     = lv->matched_q;
      la.bs[i]     = lv->matched_f_backsolve;
      any_mq |= lv->matched_q;
      any_bs |= lv->matched_f_backsolve;
   }
   HYPRE_MGRSetLevelFRelaxType(precon, la.f_type);
   HYPRE_MGRSetLevelNumRelaxSweeps(precon, la.f_sw);
   HYPRE_MGRSetLevelSmoothType(precon, la.g_type);
   HYPRE_MGRSetLevelSmoothIters(precon, la.g_sw);
   HYPRE_MGRSetLevelInterpType(precon, la.p_type);
   HYPRE_MGRSetLevelRestrictType(precon, la.r_type);
   HYPRE_MGRSetCoarseGridMethod(precon, la.c_type);
#if HYPREDRV_HAS_MGR_DEV_FEATURES
   if (any_mq) HYPRE_MGRSetLevelMatchedQ(precon, la.mq);
   if (any_bs) HYPRE_MGRSetLevelMatchedFBacksolve(precon, la.bs);
#else
   (void)any_mq;
   (void)any_bs;
#endif
#else
   (void)stats;
   (void)next_ls_id;
   const MGRgrlx_args *gr =
      plan->num_levels > 1 ? &args->level[plan->active_level_map[0]].g_relaxation : NULL;
   bool      active = gr && gr->type >= 0;
   HYPRE_Int iters  = (active) ? gr->num_sweeps : 0;
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
   HYPRE_MGRSetMaxGlobalSmoothIters(precon, iters);
   if (active) HYPRE_MGRSetGlobalSmoothType(precon, gr->type);
#else
   HYPRE_MGRSetMaxGlobalsmoothIters(precon, iters);
   if (active) HYPRE_MGRSetGlobalsmoothType(precon, gr->type);
#endif
#endif
}

static void
MGRApplySettings(HYPRE_Solver precon, MGR_args *args, MGRCreatePlan *plan,
                 HYPRE_Int any_poly_q, const Stats *stats, int next_ls_id)
{
   HYPRE_Int relax_type = args->relax_type;
#if !HYPRE_CHECK_MIN_VERSION(22900, 0)
   if (relax_type == 7) relax_type = 0;
#endif
   HYPRE_MGRSetCpointsByPointMarkerArray(precon, plan->num_dofs_hypre,
                                         plan->num_levels - 1, plan->num_c_dofs,
                                         plan->c_dofs, plan->markers);
   HYPRE_MGRSetNonCpointsToFpoints(precon, args->non_c_to_f);
   HYPRE_MGRSetPMaxElmts(precon, args->pmax);
#if HYPREDRV_HAS_MGR_DEV_FEATURES
   HYPRE_MGRSetNumInterpSweeps(precon, args->interp_sweeps);
   if (args->interp_sweeps > 0)
      HYPRE_MGRSetInterpRelaxWeight(precon, args->interp_weight);
   HYPRE_MGRSetP2InterpRefinement(precon, args->interp_sweeps > 0);
   HYPRE_MGRSetInjectionUpcycle(precon, args->injection_upcycle);
   if (any_poly_q)
   {
      HYPRE_MGRSetMatchedQSweeps(precon, args->matched_q_sweeps);
      HYPRE_MGRSetMatchedQRelaxWeight(precon, args->matched_q_weight);
   }
#else
   (void)any_poly_q;
#endif
   HYPRE_MGRSetMaxIter(precon, args->max_iter);
   HYPRE_MGRSetTol(precon, args->tolerance);
   HYPRE_MGRSetPrintLevel(precon, hypredrv_PrecisionPrintLevel(args->print_level));
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
   HYPRE_MGRSetCycleType(precon, args->cycle);
   HYPRE_MGRSetFRelaxCycle(precon, args->cycle_smooth_pos);
   HYPRE_MGRSetGlobalSmoothCycle(precon, args->cycle_smooth_pos);
#else
   if (args->cycle != 1 || args->cycle_smooth_pos != 1)
      HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                         "MGR cycle setting is ignored by this hypre version");
#endif
   HYPRE_MGRSetTruncateCoarseGridThreshold(precon, args->coarse_th);
   HYPRE_MGRSetRelaxType(precon, relax_type);

   MGRApplyLevelSettings(precon, args, plan, stats, next_ls_id);
}

bool
hypredrv_MGRRefreshCoarseSchurCopies(MGR_args *args)
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   /* The matching-precision path hands hypre the application matrix itself, so entries
    * updated in place reach the next setup: mirror that for the copies. */
   for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
      if (args->coarse_schur_copy[i] &&
          hypredrv_PrecisionMatrixRefresh(
             args->comm,
             hypredrv_IJMatrixParCSR(hypredrv_MatrixSlotIJ(&args->coarse_schur[i])),
             &args->coarse_schur_copy[i], NULL) == PRECISION_REFRESH_FAILED)
         return MGR_FAIL(
            false, ERROR_INVALID_PRECON,
            "The application-provided MGR coarse matrix for level %d is gone "
            "or could not be converted to the preconditioner precision",
            i);
#else
   (void)args;
#endif
   return true;
}

static void
MGRForceKrylovPrecision(NestedKrylov_args *krylov, HYPRE_Precision precision)
{
   if (!krylov || !krylov->has_precon) return;
   if (krylov->precon.method == PRECON_MGR)
      hypredrv_MGRArgsForcePrecision(&krylov->precon.mgr, precision);
   else krylov->precon.amg.precision = precision;
}

/* A component created at another precision than the hierarchy's crashes in its solve
 * (seen as a SIGSEGV in hypre_BoomerAMGSolve_dbl under hypre_MGRCycle_dbl), so the top
 * precision wins. Relaxation and coarsest components share `.amg.precision` through the
 * common initial sequence of their union. */
void
hypredrv_MGRArgsForcePrecision(MGR_args *args, HYPRE_Precision precision)
{
   args->precision                    = precision;
   args->coarsest_level.amg.precision = precision;
   MGRForceKrylovPrecision(args->coarsest_level.krylov, precision);
   if (hypredrv_MGRUsesPCD(args))
   {
      MGRForceKrylovPrecision(args->coarsest_level.pcd.krylov, precision);
      MGRForceKrylovPrecision(args->coarsest_level.pcd.mass_solver, precision);
   }
   for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
   {
      MGRlvl_args *level                = &args->level[i];
      level->f_relaxation.amg.precision = level->g_relaxation.amg.precision = precision;
      MGRForceKrylovPrecision(level->f_relaxation.krylov, precision);
      MGRForceKrylovPrecision(level->g_relaxation.krylov, precision);
      if (level->f_relaxation.mgr)
         hypredrv_MGRArgsForcePrecision(level->f_relaxation.mgr, precision);
   }
}

static bool
MGRInstallUserCoarseMatrices(HYPRE_Solver precon, MGR_args *args,
                             const MGRCreatePlan *plan)
{
#if !HYPRE_CHECK_MIN_VERSION(30100, 77)
   (void)precon;
#endif
   for (HYPRE_Int i = 0; i < plan->num_levels - 1; i++)
   {
      HYPRE_Int orig = plan->active_level_map[i];
      if (args->level[orig].coarse_level_type != 6) continue;
#if !HYPRE_CHECK_MIN_VERSION(30100, 77)
      return MGR_FAIL(
         false, ERROR_INVALID_PRECON,
         "MGR coarse_level_type 'user' requires hypre >= 3.1.0 (develop 77)");
#else
      HYPRE_ParCSRMatrix par =
         args->coarse_schur
            ? hypredrv_IJMatrixParCSR(hypredrv_MatrixSlotIJ(&args->coarse_schur[orig]))
            : NULL;
      if (!par)
         return MGR_FAIL(false, ERROR_INVALID_PRECON,
                         "MGR coarse_level_type 'user' requires an assembled coarse "
                         "matrix for level %d",
                         (int)orig);
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
      /* hypre uses this matrix in place, so it must be at the MGR precision. No parent
       * can still borrow a previous copy here. */
      HYPRE_ParCSRMatrix *copy = &args->coarse_schur_copy[orig];
      hypredrv_PrecisionMatrixDestroy(copy);
      if (hypre_ParCSRMatrixPrecision((hypre_ParCSRMatrix *)par) != args->precision)
      {
         *copy = hypredrv_PrecisionMatrixClone(args->comm, par, args->precision);
         if (!*copy)
            return MGR_FAIL(false, ERROR_ALLOCATION,
                            "Failed to convert the application-provided MGR coarse "
                            "matrix for level %d to the preconditioner precision",
                            (int)orig);
         par = *copy;
      }
#endif
      HYPRE_MGRSetCoarseGridMatrixAtLevel(precon, i, par);
#endif
   }
   return true;
}

static bool
MGRConfigNestedKrylov(MGR_args *args, HYPRE_Solver precon, MGRComponentKind kind,
                      NestedKrylov_args *nk, int active_lvl, int orig_lvl,
                      const Stats *stats, int next_ls_id)
{
   if (!nk->runtime)
   {
      int ok =
         kind == MGR_COMPONENT_FRELAX
            ? hypredrv_MGRProjectNestedRBMs(nk, args, args->level[orig_lvl].f_dofs.data,
                                            args->level[orig_lvl].f_dofs.size)
            : hypredrv_MGRProjectNestedRemainingRBMs(nk, args, active_lvl);
      if (!ok || !hypredrv_NestedKrylovCreate(args->comm, nk, args->dofmap, args->vec_nn))
         return false;
   }
   else
   {
      if (kind == MGR_COMPONENT_COARSE)
         HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats),
                            next_ls_id,
                            "reusing cached MGR coarsest nested solver handle");
      else
         HYPREDRV_LOG_COMMF(
            2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
            "reusing cached MGR %s nested solver handle at level %d",
            (kind == MGR_COMPONENT_FRELAX) ? "F-relax" : "G-relax", orig_lvl);
   }
   HYPRE_Int ft = orig_lvl >= 0 ? args->level[orig_lvl].f_relaxation.type : 0;
   return hypredrv_MGRInstallNestedKrylov(precon, kind, active_lvl, ft, nk);
}

static bool
MGRConfigNestedFRelax(MGR_args *args, HYPRE_Solver precon, HYPRE_Int i, HYPRE_Int orig,
                      const Stats *stats, int next_ls_id)
{
#if HYPRE_CHECK_MIN_VERSION(30100, 5)
   if (i != 0)
      return MGR_FAIL(
         false, ERROR_INVALID_PRECON,
         "Nested MGR F-relaxation is only supported at MGR level 0 by hypre");
   HYPRE_Solver w = hypredrv_MGRNestedFRelaxCreate(args, orig, stats, next_ls_id);
   if (!w) return false;
   hypredrv_MGRSetFSolverAtLevel(precon, w, i, MGR_FRLX_TYPE_NESTED_MGR, NULL, NULL);
   args->frelax[orig] = w;
   return true;
#else
   (void)args;
   (void)precon;
   (void)i;
   (void)orig;
   (void)stats;
   (void)next_ls_id;
   return MGR_FAIL(false, ERROR_INVALID_PRECON,
                   "Nested MGR F-relaxation requires hypre >= 3.1.0 (develop >= 5)");
#endif
}

static bool
MGRConfigComponents(MGR_args *args, HYPRE_Solver precon, const MGRCreatePlan *plan,
                    const Stats *stats, int next_ls_id)
{
   for (HYPRE_Int i = 0; i < plan->num_levels - 1; i++)
   {
      HYPRE_Int          orig = plan->active_level_map[i];
      MGRComponent_args *fr   = &args->level[orig].f_relaxation;
      if (!fr->use_krylov &&
          hypredrv_MGRResolveMethod(MGR_COMPONENT_FRELAX, fr->type) != MGR_METHOD_NONE)
      {
         if (!hypredrv_MGRFRelaxAttach(args, precon, i, 0, stats, next_ls_id))
            return false;
      }
      else if (fr->symmetric_diagonal_scaling)
      {
         return MGR_FAIL(
            false, ERROR_INVALID_PRECON,
            "MGR symmetric_diagonal_scaling requires a managed AMG F-solver");
      }
      else if (fr->use_krylov && fr->krylov)
      {
         if (!MGRConfigNestedKrylov(args, precon, MGR_COMPONENT_FRELAX, fr->krylov, i,
                                    orig, stats, next_ls_id))
            return false;
      }
      else if (fr->type == MGR_FRLX_TYPE_NESTED_MGR &&
               !MGRConfigNestedFRelax(args, precon, i, orig, stats, next_ls_id))
      {
         return false;
      }
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
      MGRComponent_args *gr = &args->level[orig].g_relaxation;
      if (gr->use_krylov && gr->krylov)
      {
         if (!MGRConfigNestedKrylov(args, precon, MGR_COMPONENT_GRELAX, gr->krylov, i,
                                    orig, stats, next_ls_id))
            return false;
      }
      else if (hypredrv_MGRGRelaxUsesUserSmoother(gr) &&
               !hypredrv_MGRGRelaxAttach(args, precon, i, 0, stats, next_ls_id))
      {
         return false;
      }
#endif
   }
   if (args->coarsest_level.use_krylov && args->coarsest_level.krylov)
      return MGRConfigNestedKrylov(args, precon, MGR_COMPONENT_COARSE,
                                   args->coarsest_level.krylov, args->num_active_levels,
                                   -1, stats, next_ls_id);
   return (bool)hypredrv_MGRCoarseSolverAttach(args, precon, 0, stats, next_ls_id);
}

int
hypredrv_MGRValidatePointMarkerRows(const MGR_args *args, HYPRE_ParCSRMatrix matrix)
{
   if (!args || !matrix)
      return MGR_FAIL(0, ERROR_INVALID_VAL,
                      "MGR setup requires point-marker storage and a matrix");
   hypre_ParCSRMatrix *par  = (hypre_ParCSRMatrix *)matrix;
   HYPRE_Int           rows = hypre_ParCSRMatrixNumRows(par);
   int                 ok   = rows >= 0 && args->point_marker_size >= (size_t)rows;
   if (hypredrv_CommAllOk(hypre_ParCSRMatrixComm(par), ok)) return 1;
   if (!ok)
      return MGR_FAIL(0, ERROR_INVALID_VAL,
                      "MGR point-marker length %zu is shorter than %d local matrix rows",
                      args->point_marker_size, (int)rows);
   return MGR_FAIL(0, ERROR_INVALID_VAL,
                   "MGR point-marker storage is too short on another rank");
}

void
hypredrv_MGRCreate(MPI_Comm comm, MGR_args *args, HYPRE_Solver *precon_ptr,
                   const Stats *stats, int next_ls_id)
{
   args->comm             = comm;
   HYPRE_Solver  precon   = NULL;
   MGRCreatePlan plan     = {0};
   HYPRE_Int     any_poly = 0;
   hypredrv_MGRArgsForcePrecision(args, args->precision);
   HYPRE_Precision previous = hypredrv_PrecisionPush(args->precision);

   int local_ok = 0;
   if (!args->dofmap) hypredrv_ErrorCodeSet(ERROR_MISSING_DOFMAP);
   else if (args->num_levels < 1 || args->num_levels > MAX_MGR_LEVELS)
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "MGR num_levels must be between 1 and %d (got %d)",
                         MAX_MGR_LEVELS, (int)args->num_levels);
   else
      local_ok = (int)(MGRPlanBuild(args, &plan, stats, next_ls_id) &&
                       MGRValidateConfiguration(args, &plan, &any_poly));

   if (!hypredrv_CommAllOk(comm, local_ok))
   {
      if (local_ok)
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "MGR configuration failed on another rank");
      goto cleanup;
   }
   HYPRE_MGRCreate(&precon);
   MGRApplySettings(precon, args, &plan, any_poly, stats, next_ls_id);
   if (!MGRInstallUserCoarseMatrices(precon, args, &plan) ||
       !MGRConfigComponents(args, precon, &plan, stats, next_ls_id))
      goto cleanup;
#if HYPRE_CHECK_MIN_VERSION(23100, 11)
   HYPRE_MGRSetNonGalerkinMaxElmts(precon, args->nonglk_max_elmts);
#endif
   *precon_ptr = precon;
   precon      = NULL;
   if (plan.markers)
   {
      free(args->point_marker_data);
      args->point_marker_data = plan.markers;
      args->point_marker_size = args->dofmap->size;
      plan.markers            = NULL;
   }

cleanup:
   MGRCreatePlanDispose(&plan);
   if (precon) hypredrv_MGRDestroy(args, &precon, 0);
   hypredrv_HypreConsumeErrors(comm);
   hypredrv_PrecisionPop(previous);
}
