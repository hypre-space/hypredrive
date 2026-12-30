/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <mpi.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "_hypre_parcsr_mv.h" /* hypre_ParCSRMatrix, hypre_Solver */
#include "internal/error.h"
#include "internal/linsys.h"
#include "internal/mgr_internal.h"
#include "logging.h"

#if defined(HYPREDRV_HYPRE_DLL)
#if defined(_WIN64)
extern HYPRE_PtrToParSolverFcn __imp_HYPRE_BoomerAMGSetup;
#define MGR_AMG_SETUP __imp_HYPRE_BoomerAMGSetup
#else
extern HYPRE_PtrToParSolverFcn _imp__HYPRE_BoomerAMGSetup;
#define MGR_AMG_SETUP _imp__HYPRE_BoomerAMGSetup
#endif
#else
#define MGR_AMG_SETUP HYPRE_BoomerAMGSetup
#endif

/* hypre recognizes a native coarse solver by comparing its setup callback with a
 * function address of its own. A mixed-precision hypre compares with the
 * precision-specific BoomerAMG/ILU setups its MGR was compiled with, not with the
 * dispatching entry points applications link. */
static HYPRE_PtrToParSolverFcn
MGRCoarseSetup(HYPRE_Int type, HYPRE_PtrToParSolverFcn setup, HYPRE_Precision precision)
{
#if defined(HYPRE_MIXED_PRECISION) && !defined(HYPREDRV_HYPRE_DLL)
   static const HYPRE_PtrToParSolverFcn amg[] = {
      [HYPRE_REAL_SINGLE]     = HYPRE_BoomerAMGSetup_flt,
      [HYPRE_REAL_DOUBLE]     = HYPRE_BoomerAMGSetup_dbl,
      [HYPRE_REAL_LONGDOUBLE] = HYPRE_BoomerAMGSetup_long_dbl};
   static const HYPRE_PtrToParSolverFcn ilu[] = {[HYPRE_REAL_SINGLE] = HYPRE_ILUSetup_flt,
                                                 [HYPRE_REAL_DOUBLE] = HYPRE_ILUSetup_dbl,
                                                 [HYPRE_REAL_LONGDOUBLE] =
                                                    HYPRE_ILUSetup_long_dbl};
   if (type == 32) return ilu[precision];
   return type == 0 ? amg[precision] : setup;
#else
   (void)precision;
   return type == 0 ? MGR_AMG_SETUP : setup;
#endif
}

void
hypredrv_MGRComponentReuseSetDefaultArgs(MGRComponentReuse_args *reuse)
{
   memset(reuse, 0, sizeof(*reuse));
   hypredrv_PreconReuseSetDefaultArgs(&reuse->args);
}

void
hypredrv_MGRComponentReuseDestroyArgs(MGRComponentReuse_args *reuse)
{
   hypredrv_PreconReuseDestroyArgs(&reuse->args);
   reuse->present = reuse->warned_runtime_unsupported = reuse->warned_policy_unsupported =
      reuse->warned_type_unsupported                  = 0;
}

static void
MGRReuseLogOnce(int *warned, const Stats *stats, int next_ls_id, const char *label,
                const char *detail)
{
   if (*warned) return;
   *warned = 1;
   HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                      "%s %s", label, detail);
}

const char *
hypredrv_MGRCoarseSolverTypeName(const MGRcls_args *args)
{
   if (!args) return "unknown";
   if (args->use_krylov && args->krylov) return "nested-krylov";
   const MGRMethodSpec *spec = hypredrv_MGRMethodSpecGet(
      hypredrv_MGRResolveMethod(MGR_COMPONENT_COARSE, args->type));
   return (spec && (spec->method != MGR_METHOD_SCHWARZ || spec->setup)) ? spec->name
                                                                        : "unknown";
}

static bool
MGRComponentIsManaged(MGRComponentKind kind, const MGRComponent_args *cfg)
{
   if (!cfg) return false;
   if (cfg->use_krylov && cfg->krylov) return true;
   MGRManagedMethod m = hypredrv_MGRResolveMethod(kind, cfg->type);
   if (m == MGR_METHOD_NONE) return false;
   if (m == MGR_METHOD_SCHWARZ || m == MGR_METHOD_PCD ||
       (kind == MGR_COMPONENT_COARSE && m == MGR_METHOD_FSAI))
      return (bool)(hypredrv_MGRMethodSpecGet(m)->setup != NULL);
   return true;
}

int
hypredrv_MGRGRelaxUsesUserSmoother(const MGRgrlx_args *args)
{
   return args && (args->use_krylov || MGRComponentIsManaged(MGR_COMPONENT_GRELAX, args));
}

#define MGR_COMP(cfg, kp, nat, knd, act, orig)                                    \
   (MGRComponent)                                                                 \
   {                                                                              \
      (cfg), (kp), (nat), (cfg)->use_krylov ? (cfg)->krylov : NULL, (knd), (act), \
         (orig), (int)MGRComponentIsManaged((knd), (cfg))                         \
   }

int
hypredrv_MGRListComponents(MGR_args *args, MGRComponent out[MGR_MAX_COMPONENTS])
{
   int n = 0;
   for (int a = 0; a < args->num_active_levels; a++)
   {
      int l    = args->active_level_map[a];
      out[n++] = MGR_COMP(&args->level[l].f_relaxation, &args->keep_frelax[l],
                          &args->frelax[l], MGR_COMPONENT_FRELAX, a, l);
      out[n++] = MGR_COMP(&args->level[l].g_relaxation, &args->keep_grelax[l],
                          &args->grelax[l], MGR_COMPONENT_GRELAX, a, l);
   }
   out[n] = MGR_COMP(&args->coarsest_level, &args->keep_csolver, &args->csolver,
                     MGR_COMPONENT_COARSE, args->num_active_levels, -1);
   /* The component of a PCD solver is its solver for Ap. */
   if (hypredrv_MGRUsesPCD(args)) out[n].krylov = args->coarsest_level.pcd.krylov;
   return n + 1;
}

static const char *const g_comp_names[3] = {[MGR_COMPONENT_FRELAX] = "f_relaxation",
                                            [MGR_COMPONENT_GRELAX] = "g_relaxation",
                                            [MGR_COMPONENT_COARSE] = "coarsest_level"};

int
hypredrv_MGRProjectNestedRBMs(NestedKrylov_args *krylov, MGR_args *mgr_args,
                              const int *selected_dofs, size_t num_selected_dofs)
{
   if (!krylov->has_precon || krylov->precon.method != PRECON_BOOMERAMG) return 1;
   hypredrv_AMGSetProjectedRBMs(&krylov->precon.amg, mgr_args->vec_nn, mgr_args->dofmap,
                                mgr_args->rbm_input_generation, selected_dofs,
                                num_selected_dofs);
   return !hypredrv_ErrorCodeActive();
}

int
hypredrv_MGRProjectNestedRemainingRBMs(NestedKrylov_args *krylov, MGR_args *mgr_args,
                                       int num_eliminated_levels)
{
   if (!krylov->has_precon || krylov->precon.method != PRECON_BOOMERAMG ||
       num_eliminated_levels <= 0)
      return 1;
   const IntArray *dm   = mgr_args->dofmap;
   const int      *src  = dm->unique_data ? dm->unique_data : dm->data;
   size_t          nsrc = dm->unique_data ? dm->unique_size : dm->size;
   int            *rem =
      nsrc ? (int *)hypredrv_Malloc(nsrc * sizeof(*rem), "remaining MGR dofs") : NULL;
   if (nsrc && !rem) return 0;
   size_t nrem = 0;
   if (rem)
      for (size_t i = 0; i < nsrc; i++)
      {
         bool elim = false;
         for (int a = 0; a < num_eliminated_levels && !elim; a++)
         {
            const StackIntArray *fd =
               &mgr_args->level[mgr_args->active_level_map[a]].f_dofs;
            for (size_t j = 0; j < fd->size && !elim; j++)
               elim = (bool)(src[i] == fd->data[j]);
         }
         if (!elim) rem[nrem++] = src[i];
      }
   int ok = hypredrv_MGRProjectNestedRBMs(krylov, mgr_args, rem, nrem);
   free(rem);
   return ok;
}

bool
hypredrv_MGRSolveBypassesHypre(const MGR_args *args)
{
   return (bool)(!args->num_active_levels && !hypredrv_MGRUsesPCD(args) &&
                 (args->csolver ? args->csolver_type != 0
                                : args->coarsest_level.krylov &&
                                     args->coarsest_level.krylov->runtime));
}

HYPRE_Int
hypredrv_MGRSolve(MGR_args *args, HYPRE_Solver parent, HYPRE_ParCSRMatrix A,
                  HYPRE_ParVector b, HYPRE_ParVector x)
{
   if (!hypredrv_MGRSolveBypassesHypre(args)) return HYPRE_MGRSolve(parent, A, b, x);
   if (args->csolver)
      return hypredrv_MGRMethodSpecGet(
                hypredrv_MGRResolveMethod(MGR_COMPONENT_COARSE, args->csolver_type))
         ->solve(args->csolver, A, b, x);
   return hypredrv_MGRBaseParSolverSolve((HYPRE_Solver)args->coarsest_level.krylov, A, b,
                                         x);
}

static void
MGRCoarseSolverDestroy(MGR_args *args)
{
   if (args->csolver)
   {
      const MGRMethodSpec *spec = hypredrv_MGRMethodSpecGet(
         hypredrv_MGRResolveMethod(MGR_COMPONENT_COARSE, args->csolver_type));
      if (spec && spec->destroy) spec->destroy(args->csolver);
   }
   args->csolver      = NULL;
   args->csolver_type = -1;
}

#if HYPRE_CHECK_MIN_VERSION(30201, 12)
static int MGRSetSetupReuseFlag(HYPRE_Solver solver, int set_reuse);

static bool
MGRPCDCreateApSolver(MGR_args *args)
{
   NestedKrylov_args *nk = args->coarsest_level.pcd.krylov;
   args->pcd_ap          = NULL;
   MGRCoarseSolverDestroy(args);
   if (nk)
   {
      hypredrv_NestedKrylovRelease(nk);
      return (
         bool)(hypredrv_MGRProjectNestedRemainingRBMs(nk, args,
                                                      args->num_active_levels) &&
               hypredrv_NestedKrylovCreate(args->comm, nk, args->dofmap, args->vec_nn));
   }
   HYPRE_Solver cand = NULL;
   hypredrv_MGRMethodCreate(MGR_METHOD_PCD, &args->coarsest_level, &cand, true);
   if (!hypredrv_MGRVerifyCandidate(args->comm, cand, hypredrv_AMGDestroy,
                                    "MGR PCD pressure solver"))
      return false;
   args->csolver      = cand;
   args->csolver_type = MGR_SOLVER_TYPE_PCD;
   return true;
}

/* hypre reads the operators in place, so they must be at the MGR precision. */
static bool
MGRPCDConvertOperators(MGR_args *args, HYPRE_ParCSRMatrix ops[3])
{
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   for (int i = 0; i < 3; i++)
   {
      HYPRE_ParCSRMatrix *copy = &args->pcd_copy[i];
      if (hypre_ParCSRMatrixPrecision((hypre_ParCSRMatrix *)ops[i]) == args->precision)
         continue;
      bool ok = (bool)(!*copy ||
                       hypredrv_PrecisionMatrixRefresh(args->comm, ops[i], copy, NULL) !=
                          PRECISION_REFRESH_FAILED);
      if (!*copy)
         *copy = hypredrv_PrecisionMatrixClone(args->comm, ops[i], args->precision);
      if (!ok || !*copy)
      {
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "Failed to convert the PCD pressure operators to the "
                            "preconditioner precision");
         return false;
      }
      ops[i] = *copy;
   }
#else
   (void)args;
   (void)ops;
#endif
   return true;
}

/* Installs PCD as the coarsest solver, on the pressure operators and Ap solver as they
 * are now. */
static int
MGRPCDAttach(MGR_args *args, HYPRE_Solver parent)
{
   MGRPCD_args       *pcd    = &args->coarsest_level.pcd;
   NestedKrylov_args *nk     = pcd->krylov;
   HYPRE_ParCSRMatrix ops[3] = {NULL, NULL, NULL};
   for (int i = 0; args->pcd_ops && i < 3; i++)
      ops[i] = hypredrv_IJMatrixParCSR(hypredrv_MatrixSlotIJ(&args->pcd_ops[i]));
   if (!ops[0] || !ops[1] || !ops[2])
      hypredrv_ErrorFail(
         ERROR_INVALID_PRECON,
         "MGR coarsest_level 'pcd' requires the pressure operators (pcd_fp, pcd_ap, "
         "pcd_mp) to be passed via HYPREDRV_LinearSystemSetAuxMatrix before solver "
         "creation");
   if (hypredrv_MGRHypreErrorOutstanding())
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "Cannot set up MGR PCD with an outstanding hypre error");
   bool cached = (bool)(nk ? nk->runtime != NULL
                           : args->csolver && args->csolver_type == MGR_SOLVER_TYPE_PCD);
   int  create = 0;
   if (!hypredrv_MGRAdmitCollective(args->comm, !cached, MGR_SOLVER_TYPE_PCD, nk != NULL,
                                    &create, "MGR PCD setup failed on another rank"))
      return 0;
   HYPRE_ParCSRMatrix source_ap = ops[1];
   if ((create && !MGRPCDCreateApSolver(args)) || !MGRPCDConvertOperators(args, ops))
      return 0;
   NestedKrylov_args *mass = pcd->mass_solver;
   if (mass && !hypredrv_NestedKrylovCreate(args->comm, mass, args->dofmap, NULL))
      return 0;
   HYPRE_Solver ap_solver = nk ? (HYPRE_Solver)nk : args->csolver;
   if (pcd->reuse_ap) MGRSetSetupReuseFlag(ap_solver, args->pcd_ap == source_ap);
   args->pcd_ap = source_ap;

   HYPRE_Int prior = HYPRE_GetError(); /* the setters return hypre's sticky flag */
   HYPRE_MGRPCDSetApSolver(parent, ap_solver);
   HYPRE_MGRPCDSetOperators(parent, ops[0], ops[1], ops[2]);
   HYPRE_MGRPCDSetApplyOrder(parent, pcd->apply_order);
   HYPRE_MGRPCDSetMassInvType(parent, pcd->mass_inv_type);
   if (mass) HYPRE_MGRPCDSetMpSolver(parent, (HYPRE_Solver)mass);
   HYPRE_MGRPCDSetSchurSign(parent, pcd->schur_sign);
   if (hypredrv_CommAllOk(args->comm, !(HYPRE_GetError() & ~prior))) return 1;
   hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                      "Failed to configure the MGR PCD coarse solver");
   return 0;
}
#endif

bool
hypredrv_MGRPrepareSetup(MGR_args *args, HYPRE_Solver parent)
{
#if HYPRE_CHECK_MIN_VERSION(30201, 12)
   if (hypredrv_MGRUsesPCD(args))
   {
      HYPRE_Precision previous = hypredrv_PrecisionPush(args->precision);
      int             attached = MGRPCDAttach(args, parent);
      hypredrv_PrecisionPop(previous);
      return (bool)attached;
   }
#else
   (void)args;
   (void)parent;
#endif
   return true;
}

int
hypredrv_MGRCoarseSolverAttach(MGR_args *args, HYPRE_Solver parent, int refresh,
                               const Stats *stats, int next_ls_id)
{
   if (!args || !parent || args->comm == MPI_COMM_NULL)
   {
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "MGR coarse solver requires a parent hierarchy");
      return 0;
   }
#if HYPRE_CHECK_MIN_VERSION(30201, 12)
   if (hypredrv_MGRUsesPCD(args))
   {
      HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                         "MGR coarsest solver selected: pcd");
      return MGRPCDAttach(args, parent);
   }
#endif
   MGRComponent_args   *cfg    = &args->coarsest_level;
   HYPRE_Int            type   = cfg->type == -1 ? 0 : cfg->type;
   MGRManagedMethod     method = hypredrv_MGRResolveMethod(MGR_COMPONENT_COARSE, type);
   const MGRMethodSpec *spec   = hypredrv_MGRMethodSpecGet(method);
   if (spec && !spec->setup) spec = NULL;
   if (!spec) hypredrv_MGRReportUnavailableMethod("coarsest_level", method, type);
   if (hypredrv_MGRHypreErrorOutstanding())
      hypredrv_ErrorFail(
         ERROR_INVALID_PRECON,
         "Cannot replace the MGR coarse solver with an outstanding hypre error");
   int rebuild = 0;
   if (!hypredrv_MGRAdmitCollective(
          args->comm, refresh || !args->csolver || args->csolver_type != type,
          spec ? (int)type : 0, 0, &rebuild,
          "MGR coarse solver admission failed or methods differ between ranks"))
      return 0;
   if (!refresh)
      HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                         "MGR coarsest solver selected: %s",
                         hypredrv_MGRCoarseSolverTypeName(cfg));
   HYPRE_Solver cand = args->csolver;
   if (rebuild)
   {
      hypredrv_MGRMethodCreate(method, cfg, &cand, true);
      if (!hypredrv_MGRVerifyCandidate(args->comm, cand, spec->destroy,
                                       "MGR coarsest solver"))
         return 0;
   }
   else
   {
      HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                         "reusing cached MGR coarsest solver handle");
   }
   HYPRE_MGRSetCoarseSolver(parent, spec->solve,
                            MGRCoarseSetup(type, spec->setup, args->precision), cand);
   if (rebuild) MGRCoarseSolverDestroy(args);
   args->csolver      = cand;
   args->csolver_type = cfg->type = type;
   return 1;
}

#if HYPRE_CHECK_MIN_VERSION(30100, 50)
static bool
MGRHasNestedFRelaxWrapper(const MGR_args *args)
{
   for (int a = 0; a < args->num_active_levels; a++)
      if (args->level[args->active_level_map[a]].f_relaxation.type ==
          MGR_FRLX_TYPE_NESTED_MGR)
         return true;
   return false;
}

/* hypre solves read the matrix they are given, except three that read the matrix of
 * their setup: rap-mod-ilu0, ADS and the v(1,0) F-relaxation of an MGR. The parent or
 * the application may have freed or replaced it by the time a kept component runs. */
enum
{
   MGR_FRLX_TYPE_VCYCLE  = 1,
   ILU_TYPE_RAP_MOD_ILU0 = 50,
   AMG_SMOOTHER_ILU      = 5
};

static bool
ILUReadsSetupMatrix(const ILU_args *ilu)
{
   return (bool)(ilu->type == ILU_TYPE_RAP_MOD_ILU0);
}

static bool
AMGReadsSetupMatrix(const AMG_args *amg)
{
   return (bool)(amg->smoother.type == AMG_SMOOTHER_ILU && amg->smoother.num_levels > 0 &&
                 ILUReadsSetupMatrix(&amg->smoother.ilu));
}

static bool MGRNodeReadsSetupMatrix(const MGR_args *, void *);

static bool
NestedKrylovReadsSetupMatrix(const NestedKrylov_args *krylov)
{
   const precon_args *precon = &krylov->precon;
   if (!krylov->has_precon) return false;
   return (
      bool)((precon->method == PRECON_ILU && ILUReadsSetupMatrix(&precon->ilu)) ||
            (precon->method == PRECON_BOOMERAMG && AMGReadsSetupMatrix(&precon->amg)) ||
            (precon->method == PRECON_MGR &&
             hypredrv_MGRWalkTree(&precon->mgr, MGRNodeReadsSetupMatrix, NULL)));
}

static bool
MGRComponentReadsSetupMatrix(MGRComponentKind kind, const MGRComponent_args *cfg)
{
   if (cfg->use_krylov && cfg->krylov) return NestedKrylovReadsSetupMatrix(cfg->krylov);
   MGRManagedMethod method = hypredrv_MGRResolveMethod(kind, cfg->type);
   if (method == MGR_METHOD_PCD && cfg->pcd.krylov)
      return NestedKrylovReadsSetupMatrix(cfg->pcd.krylov);
   return (bool)(method == MGR_METHOD_ADS ||
                 (method == MGR_METHOD_ILU && ILUReadsSetupMatrix(&cfg->ilu)) ||
                 ((method == MGR_METHOD_AMG || method == MGR_METHOD_PCD) &&
                  AMGReadsSetupMatrix(&cfg->amg)));
}

static bool
MGRNodeReadsSetupMatrix(const MGR_args *args, void *ctx)
{
   (void)ctx;
   for (int l = 0, fine = hypredrv_MGRNumFineLevels(args); l < fine; l++)
      if (args->level[l].f_relaxation.type == MGR_FRLX_TYPE_VCYCLE ||
          MGRComponentReadsSetupMatrix(MGR_COMPONENT_FRELAX,
                                       &args->level[l].f_relaxation) ||
          MGRComponentReadsSetupMatrix(MGR_COMPONENT_GRELAX,
                                       &args->level[l].g_relaxation))
         return true;
   return MGRComponentReadsSetupMatrix(MGR_COMPONENT_COARSE, &args->coarsest_level);
}

/* Whether the Ap solver outlives its setup on `reuse_ap`, by which the application
 * promises that Ap stays alive and unchanged. A converted copy of Ap does not. */
static bool
MGRPCDKeepsApSolver(const MGRComponent_args *coarsest)
{
   return (bool)(coarsest->type == MGR_SOLVER_TYPE_PCD && !coarsest->use_krylov &&
                 coarsest->pcd.reuse_ap &&
                 (coarsest->amg.precision == HYPRE_OBJECT_PRECISION ||
                  !MGRComponentReadsSetupMatrix(MGR_COMPONENT_COARSE, coarsest)));
}

static int
MGRReuseShouldKeep(const MGRComponent *c, const IntArray *starts, const Stats *stats,
                   int next_ls_id)
{
   const MGRComponentReuse_args *r = &c->config->reuse;
   if (c->kind == MGR_COMPONENT_COARSE && MGRPCDKeepsApSolver(c->config)) return 1;
   return r->present && r->args.policy == PRECON_REUSE_POLICY_STATIC &&
          !MGRComponentReadsSetupMatrix(c->kind, c->config) &&
          !hypredrv_PreconReuseShouldRebuildStatic(&r->args, starts, stats, next_ls_id);
}

static int
MGRSetSetupReuseFlag(HYPRE_Solver solver, int set_reuse)
{
   if (!solver) return 0;
   hypre_Solver *base = (hypre_Solver *)solver;
   if (!set_reuse)
   {
      hypre_SolverResetIsSetup(base);
      return 0;
   }
   if (!hypre_SolverSetupIsDone(base)) return 0;
   hypre_SolverSetSetupReuse(base);
   return hypre_SolverSetupReuseRequested(base) != 0;
}

static void
MGRRefreshOneComponent(MGR_args *args, HYPRE_Solver parent, const MGRComponent *c)
{
   if (c->kind == MGR_COMPONENT_COARSE && hypredrv_MGRUsesPCD(args))
   {
      /* The setup attaches PCD again: only the Ap solver may hold on to an old one. */
      MGRSetSetupReuseFlag(c->krylov ? (HYPRE_Solver)c->krylov : *c->native, 0);
      return;
   }
   if (c->krylov)
   {
      NestedKrylov_args *nk  = c->krylov;
      AMG_args          *amg = (nk->has_precon && nk->precon.method == PRECON_BOOMERAMG)
                                  ? &nk->precon.amg
                                  : NULL;
      bool               keep_rbms = (bool)(amg && amg->interp_vec_variant == 1 &&
                              amg->rbm_source_generation == args->rbm_input_generation);
      AMG_args           saved     = {0};
      if (keep_rbms)
      {
         saved         = *amg;
         amg->num_rbms = 0;
         memset(amg->rbms, 0, sizeof(amg->rbms));
      }
      hypredrv_NestedKrylovRelease(nk);
      if (keep_rbms) *amg = saved;
      int ok = c->kind == MGR_COMPONENT_FRELAX
                  ? hypredrv_MGRProjectNestedRBMs(
                       nk, args, args->level[c->original_level].f_dofs.data,
                       args->level[c->original_level].f_dofs.size)
                  : hypredrv_MGRProjectNestedRemainingRBMs(nk, args, c->active_level);
      if (ok && hypredrv_NestedKrylovCreate(args->comm, nk, args->dofmap, args->vec_nn) &&
          hypredrv_MGRInstallNestedKrylov(parent, c->kind, c->active_level,
                                          c->config->type, nk))
         MGRSetSetupReuseFlag((HYPRE_Solver)nk, 0);
      return;
   }
   int attached = 0;
   if (c->kind == MGR_COMPONENT_FRELAX)
      attached = hypredrv_MGRFRelaxAttach(args, parent, c->active_level, 1, NULL, 0);
   else if (c->kind == MGR_COMPONENT_GRELAX)
      attached = hypredrv_MGRGRelaxAttach(args, parent, c->active_level, 1, NULL, 0);
   else attached = hypredrv_MGRCoarseSolverAttach(args, parent, 1, NULL, 0);
   if (attached) MGRSetSetupReuseFlag(*c->native, 0);
}
#endif

int
hypredrv_MGRComponentReuseSetupMode(MGR_args *args, const Stats *stats, int next_ls_id)
{
   if (!args) return 0;
   MGRComponent comps[MGR_MAX_COMPONENTS];
   int          n = hypredrv_MGRListComponents(args, comps);
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
   bool can_refresh = (bool)!MGRHasNestedFRelaxWrapper(args);
#endif
   for (int i = 0; i < n; i++)
   {
      MGRComponent           *c = &comps[i];
      MGRComponentReuse_args *r = &c->config->reuse;
      if (!r->present) continue;
      char label[96];
      if (c->kind == MGR_COMPONENT_COARSE)
         snprintf(label, sizeof(label), "%s.reuse", g_comp_names[c->kind]);
      else
         snprintf(label, sizeof(label), "level[%d].%s.reuse", c->original_level,
                  g_comp_names[c->kind]);
#if !HYPRE_CHECK_MIN_VERSION(30100, 50)
      MGRReuseLogOnce(&r->warned_runtime_unsupported, stats, next_ls_id, label,
                      "is ignored because the current hypre version does not support "
                      "managed MGR component reuse");
#else
      if (!can_refresh)
      {
         MGRReuseLogOnce(&r->warned_type_unsupported, stats, next_ls_id, label,
                         "is ignored because the current MGR configuration includes "
                         "solver handles that cannot be safely refreshed yet");
      }
      else if (r->args.policy != PRECON_REUSE_POLICY_STATIC)
      {
         MGRReuseLogOnce(&r->warned_policy_unsupported, stats, next_ls_id, label,
                         "accepts adaptive reuse syntax, but only static/scheduled "
                         "component reuse is supported today");
      }
      else if (c->managed)
      {
         if (MGRComponentReadsSetupMatrix(c->kind, c->config))
            MGRReuseLogOnce(&r->warned_type_unsupported, stats, next_ls_id, label,
                            "sets the component up every time: it reads the matrix it "
                            "was set up on, which may no longer exist");
         return 1;
      }
      else
      {
         MGRReuseLogOnce(&r->warned_type_unsupported, stats, next_ls_id, label,
                         "is ignored because this component does not expose a reusable "
                         "hypredrive-managed handle");
      }
#endif
   }
   return 0;
}

void
hypredrv_MGRRefreshComponentsForSetup(MGR_args *args, HYPRE_Solver precon,
                                      const IntArray *starts, const Stats *stats,
                                      int next_ls_id)
{
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
   if (!args || !precon || MGRHasNestedFRelaxWrapper(args)) return;
   MGRComponent    comps[MGR_MAX_COMPONENTS];
   HYPRE_Precision previous = hypredrv_PrecisionPush(args->precision);
   for (int i = 0, n = hypredrv_MGRListComponents(args, comps); i < n; i++)
   {
      const MGRComponent *c = &comps[i];
      if (!c->managed) continue;
      HYPRE_Solver s =
         (c->krylov && c->krylov->runtime) ? (HYPRE_Solver)c->krylov : *c->native;
      bool reused = (bool)(MGRReuseShouldKeep(c, starts, stats, next_ls_id) &&
                           MGRSetSetupReuseFlag(s, 1));
      if (!reused)
      {
         MGRRefreshOneComponent(args, precon, c);
         if (hypredrv_ErrorCodeActive()) break;
      }
      if (c->kind == MGR_COMPONENT_COARSE)
         HYPREDRV_LOG_COMMF(4, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats),
                            next_ls_id, "MGR coarsest setup reuse: reuse=%d",
                            (int)reused);
      else
         HYPREDRV_LOG_COMMF(4, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats),
                            next_ls_id, "MGR %s setup reuse at level %d: reuse=%d",
                            c->kind == MGR_COMPONENT_FRELAX ? "F-relax" : "G-relax",
                            c->original_level, (int)reused);
   }
   hypredrv_PrecisionPop(previous);
#else
   (void)args;
   (void)precon;
   (void)starts;
   (void)stats;
   (void)next_ls_id;
#endif
}

static void
MGRResetKeepFlags(MGR_args *args)
{
   if (!args) return;
   args->keep_csolver = 0;
   memset(args->keep_frelax, 0, sizeof(args->keep_frelax));
   memset(args->keep_grelax, 0, sizeof(args->keep_grelax));
}

static void
MGRCountSlots(const MGR_args *args, bool count_keep, int *nf, int *ng, int *nc)
{
   int f = 0, g = 0, c = 0;
   if (args)
   {
      for (int i = 0, fine = hypredrv_MGRNumFineLevels(args); i < fine; i++)
      {
         f += count_keep ? (args->keep_frelax[i] != 0) : (args->frelax[i] != NULL);
         g += count_keep ? (args->keep_grelax[i] != 0) : (args->grelax[i] != NULL);
      }
      c = count_keep ? (args->keep_csolver != 0) : (args->csolver != NULL);
   }
   if (nf) *nf = f;
   if (ng) *ng = g;
   if (nc) *nc = c;
}

void
hypredrv_MGRCountCachedSolvers(const MGR_args *args, int *nf, int *ng, int *nc)
{
   MGRCountSlots(args, false, nf, ng, nc);
}

void
hypredrv_MGRCountKeepFlags(const MGR_args *args, int *nf, int *ng, int *nc)
{
   MGRCountSlots(args, true, nf, ng, nc);
}

void
hypredrv_MGRSelectCachedSolversToKeep(MGR_args *args, const IntArray *starts,
                                      const Stats *stats, int next_ls_id)
{
   MGRResetKeepFlags(args);
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
   if (!args) return;
   if (MGRHasNestedFRelaxWrapper(args))
   {
      args->keep_csolver = (HYPRE_Int)MGRPCDKeepsApSolver(&args->coarsest_level);
      return;
   }
   MGRComponent comps[MGR_MAX_COMPONENTS];
   for (int i = 0, n = hypredrv_MGRListComponents(args, comps); i < n; i++)
   {
      MGRComponent *c = &comps[i];
      if (!c->managed) continue;
      MGRComponentReuse_args *r = &c->config->reuse;
      *c->keep                  = MGRReuseShouldKeep(c, starts, stats, next_ls_id);
      if (!r->present) continue;
      HYPREDRV_LOG_COMMF(4, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                         "MGR component reuse decision: component=%s level=%d "
                         "next_ls_id=%d present=%d enabled=%d keep=%d",
                         g_comp_names[c->kind], c->original_level, next_ls_id, r->present,
                         r->args.enabled, (int)*c->keep);
   }
#else
   (void)starts;
   (void)stats;
   (void)next_ls_id;
#endif
}

void
hypredrv_MGRDestroyCachedSolvers(MGR_args *args, int hypre_destroyed)
{
   if (!args) return;
#if HYPRE_CHECK_MIN_VERSION(30100, 28)
   const int explicit_keep = 1;
#else
   const int explicit_keep = 0;
#endif
   HYPRE_Precision previous = hypredrv_PrecisionPush(args->precision);
   /* Unlike the Ap solver, the one for Mp is set up every time: never kept. */
   if (hypredrv_MGRUsesPCD(args) && args->coarsest_level.pcd.mass_solver)
      hypredrv_NestedKrylovRelease(args->coarsest_level.pcd.mass_solver);
   if (!explicit_keep || !args->keep_csolver)
   {
      if (args->coarsest_level.krylov)
         hypredrv_NestedKrylovRelease(args->coarsest_level.krylov);
      if (hypredrv_MGRUsesPCD(args) && args->coarsest_level.pcd.krylov)
         hypredrv_NestedKrylovRelease(args->coarsest_level.pcd.krylov);
      MGRCoarseSolverDestroy(args);
      args->pcd_ap = NULL;
   }
   for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
   {
      if (!explicit_keep || !args->keep_frelax[i])
      {
         if (args->level[i].f_relaxation.krylov)
            hypredrv_NestedKrylovRelease(args->level[i].f_relaxation.krylov);
         hypredrv_MGRFRelaxDestroySlot(args, i, hypre_destroyed);
         if (args->level[i].f_relaxation.type == 2)
            hypredrv_AMGDestroyRBMs(&args->level[i].f_relaxation.amg);
      }
      if (!explicit_keep || !args->keep_grelax[i])
      {
         if (args->level[i].g_relaxation.krylov)
            hypredrv_NestedKrylovRelease(args->level[i].g_relaxation.krylov);
         hypredrv_MGRGRelaxDestroy(&args->grelax[i]);
      }
   }
   MGRResetKeepFlags(args);
   hypredrv_PrecisionPop(previous);
}

void
hypredrv_MGRDestroy(MGR_args *args, HYPRE_Solver *solver_ptr, int was_setup)
{
   HYPRE_Solver solver       = solver_ptr ? *solver_ptr : NULL;
   int          parent_first = was_setup;
#if HYPRE_RELEASE_NUMBER_EQ_AND_DEVELOP_NUMBER_GE(30100, 5) && \
   !HYPRE_CHECK_MIN_VERSION(30100, 28)
   parent_first = 1;
#endif
   if (!solver)
   {
      parent_first = 0;
      MGRResetKeepFlags(args);
   }
   if (parent_first && solver) HYPRE_MGRDestroy(solver);
   hypredrv_MGRDestroyCachedSolvers(args, parent_first);
   if (!parent_first && solver) HYPRE_MGRDestroy(solver);
   if (solver_ptr) *solver_ptr = NULL;
   if (args)
   {
      free(args->point_marker_data);
      args->point_marker_data = NULL;
      args->point_marker_size = 0;
      /* Likewise borrowed by the parent just destroyed. */
      for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
         hypredrv_PrecisionMatrixDestroy(&args->coarse_schur_copy[i]);
      for (int i = 0; i < 3; i++) hypredrv_PrecisionMatrixDestroy(&args->pcd_copy[i]);
   }
}

void
hypredrv_MGRForgetCachedSolvers(MGR_args *args)
{
   if (!args) return;
   for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
      if (args->level[i].f_relaxation.type == 2)
         hypredrv_AMGDestroyRBMs(&args->level[i].f_relaxation.amg);
   args->csolver      = NULL;
   args->csolver_type = -1;
   args->pcd_ap       = NULL;
   memset(args->frelax, 0, sizeof(args->frelax));
   memset(args->frelax_meta, 0, sizeof(args->frelax_meta));
   memset(args->grelax, 0, sizeof(args->grelax));
   MGRResetKeepFlags(args);
}
