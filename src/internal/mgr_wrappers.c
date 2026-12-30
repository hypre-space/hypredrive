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
#include "internal/mgr_internal.h"
#if HYPRE_CHECK_MIN_VERSION(30100, 5)
#include "_hypre_parcsr_ls.h"
#endif
#include "_hypre_utilities.h" /* hypre_Solver */
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/precision.h"
#include "logging.h"

#define MGR_FAIL(ret, code, ...) (hypredrv_ErrorFail((code), __VA_ARGS__), (ret))

#ifdef HYPRE_USING_DSUPERLU
#define MGR_SPDIRECT_OPS \
   HYPRE_MGRDirectSolverSetup, HYPRE_MGRDirectSolverSolve, HYPRE_MGRDirectSolverDestroy
#else
#define MGR_SPDIRECT_OPS NULL, NULL, NULL
#endif
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
#define MGR_FSAI_OPS HYPRE_FSAISetup, HYPRE_FSAISolve, HYPRE_FSAIDestroy
#else
#define MGR_FSAI_OPS NULL, NULL, NULL
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
#define MGR_SCHWARZ_OPS \
   HYPRE_SchwarzSetup, HYPRE_SchwarzSolve, HYPRE_SchwarzDestroy, &hypredrv_SchwarzSchema
#else
#define MGR_SCHWARZ_OPS NULL, NULL, NULL, NULL
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
#define MGR_ADS_OPS HYPRE_ADSSetup, HYPRE_ADSSolve, hypredrv_MGRADSWrapperDestroy
#else
#define MGR_ADS_OPS NULL, NULL, NULL
#endif
/* The PCD solver itself lives in hypre: these are of its solver for Ap. */
#if HYPRE_CHECK_MIN_VERSION(30201, 12)
#define MGR_PCD_OPS HYPRE_BoomerAMGSetup, HYPRE_BoomerAMGSolve, hypredrv_AMGDestroy
#else
#define MGR_PCD_OPS NULL, NULL, NULL
#endif

enum
{
   MGR_TYPE_UNSUPPORTED = -100 /* of a component kind the method cannot serve */
};

#define MGR_SPEC(m, c0, c1, c2, n, u, ...) [m] = {m, {c0, c1, c2}, n, u, __VA_ARGS__}
static const MGRMethodSpec g_mgr_methods[MGR_METHOD_COUNT] = {
   MGR_SPEC(MGR_METHOD_AMG, 2, 20, 0, "amg", NULL, HYPRE_BoomerAMGSetup,
            HYPRE_BoomerAMGSolve, hypredrv_AMGDestroy, &hypredrv_AMGSchema),
   MGR_SPEC(MGR_METHOD_ILU, 32, 16, 32, "ilu", NULL, HYPRE_ILUSetup, HYPRE_ILUSolve,
            HYPRE_ILUDestroy, &hypredrv_ILUSchema),
   MGR_SPEC(MGR_METHOD_SPDIRECT, 29, 29, 29, "spdirect",
            "requires hypre built with DSUPERLU", MGR_SPDIRECT_OPS, NULL),
   MGR_SPEC(MGR_METHOD_FSAI, 33, 33, 33, "fsai", "requires hypre >= 2.25.0", MGR_FSAI_OPS,
            &hypredrv_FSAISchema),
   MGR_SPEC(MGR_METHOD_SCHWARZ, MGR_SOLVER_TYPE_SCHWARZ, MGR_SOLVER_TYPE_SCHWARZ,
            MGR_SOLVER_TYPE_SCHWARZ, "schwarz", "requires hypre >= 3.1.0 (develop >= 55)",
            MGR_SCHWARZ_OPS),
   MGR_SPEC(MGR_METHOD_ADS, MGR_SOLVER_TYPE_ADS, MGR_TYPE_UNSUPPORTED,
            MGR_TYPE_UNSUPPORTED, "ads", "requires hypre >= 3.1.0 (develop >= 50)",
            MGR_ADS_OPS, &hypredrv_ADSSchema),
   MGR_SPEC(MGR_METHOD_PCD, MGR_TYPE_UNSUPPORTED, MGR_TYPE_UNSUPPORTED,
            MGR_SOLVER_TYPE_PCD, "pcd", "requires hypre > 3.2.1 (develop >= 12)",
            MGR_PCD_OPS, &hypredrv_MGRPCDSchema)};
#undef MGR_SPEC

MGRManagedMethod
hypredrv_MGRResolveMethod(MGRComponentKind kind, HYPRE_Int type)
{
   if (kind == MGR_COMPONENT_COARSE && type == -1) type = 0;
   for (int i = 0; i < MGR_METHOD_COUNT; i++)
      if (g_mgr_methods[i].codes[kind] == type) return (MGRManagedMethod)i;
   return MGR_METHOD_NONE;
}

const MGRMethodSpec *
hypredrv_MGRMethodSpecGet(MGRManagedMethod method)
{
   if (method < 0 || method >= MGR_METHOD_COUNT) return NULL;
   return &g_mgr_methods[method];
}

void
hypredrv_MGRReportUnavailableMethod(const char *role, MGRManagedMethod method,
                                    HYPRE_Int type)
{
   const MGRMethodSpec *spec = hypredrv_MGRMethodSpecGet(method);
   if (spec && spec->unavail_reason)
      hypredrv_ErrorFail(ERROR_INVALID_PRECON, "MGR %s '%s' %s", role, spec->name,
                         spec->unavail_reason);
   else
      hypredrv_ErrorFail(ERROR_INVALID_PRECON, "Unsupported MGR %s type %d", role,
                         (int)type);
}

bool
hypredrv_MGRMethodCreate(MGRManagedMethod method, MGRComponent_args *cfg,
                         HYPRE_Solver *out, bool clamp_max_iter)
{
   *out = NULL;
   if (method == MGR_METHOD_AMG || method == MGR_METHOD_PCD)
   {
      if (clamp_max_iter && cfg->amg.max_iter < 1) cfg->amg.max_iter = 1;
      hypredrv_AMGCreate(&cfg->amg, out);
   }
   else if (method == MGR_METHOD_ILU)
   {
      if (clamp_max_iter && cfg->ilu.max_iter < 1) cfg->ilu.max_iter = 1;
      hypredrv_ILUCreate(&cfg->ilu, out);
   }
#ifdef HYPRE_USING_DSUPERLU
   else if (method == MGR_METHOD_SPDIRECT)
   {
      HYPRE_MGRDirectSolverCreate(out);
   }
#endif
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
   else if (method == MGR_METHOD_FSAI)
   {
      hypredrv_FSAICreate(&cfg->fsai, out);
   }
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   else if (method == MGR_METHOD_SCHWARZ)
   {
      if (clamp_max_iter && cfg->schwarz.max_iter < 1) cfg->schwarz.max_iter = 1;
      hypredrv_SchwarzCreate(&cfg->schwarz, out);
   }
#endif
   return (bool)(*out != NULL);
}

bool
hypredrv_MGRHypreErrorOutstanding(void)
{
   return (bool)((HYPRE_GetError() & ~(HYPRE_ERROR_CONV | HYPRE_ERROR_ARG)) != 0);
}

bool
hypredrv_MGRAdmitCollective(MPI_Comm comm, int needs_new, int tag, int level,
                            int *create_out, const char *err_msg)
{
   int local[6] = {(int)hypredrv_ErrorCodeActive(), needs_new, tag, -tag, level, -level};
   int global[6];
   MPI_Allreduce(local, global, 6, MPI_INT, MPI_MAX, comm);
   if (global[0] || global[2] != -global[3] || global[4] != -global[5])
   {
      if (!hypredrv_ErrorCodeActive())
         hypredrv_ErrorFail(ERROR_INVALID_PRECON, "%s", err_msg);
      return false;
   }
   *create_out = global[1];
   return true;
}

bool
hypredrv_MGRVerifyCandidate(MPI_Comm comm, HYPRE_Solver                     cand,
                            HYPRE_Int (*destroy)(HYPRE_Solver), const char *label)
{
   int lok = cand && !hypredrv_ErrorCodeActive() && !hypredrv_MGRHypreErrorOutstanding();
   if (hypredrv_CommAllOk(comm, lok)) return true;
   if (cand && destroy) destroy(cand);
   if (!hypredrv_ErrorCodeActive())
      hypredrv_ErrorFail(ERROR_INVALID_PRECON, "%s creation failed%s", label,
                         lok ? " on another rank" : "");
   return false;
}

HYPRE_Int
hypredrv_MGRBaseParSolverSetup(HYPRE_Solver solver, HYPRE_ParCSRMatrix A,
                               HYPRE_ParVector b, HYPRE_ParVector x)
{
   return hypredrv_NestedKrylovSetup(solver, (HYPRE_Matrix)A, (HYPRE_Vector)b,
                                     (HYPRE_Vector)x);
}

HYPRE_Int
hypredrv_MGRBaseParSolverSolve(HYPRE_Solver solver, HYPRE_ParCSRMatrix A,
                               HYPRE_ParVector b, HYPRE_ParVector x)
{
   return hypredrv_NestedKrylovSolve(solver, (HYPRE_Matrix)A, (HYPRE_Vector)b,
                                     (HYPRE_Vector)x);
}

void
hypredrv_MGRSetFSolverAtLevel(HYPRE_Solver precon, HYPRE_Solver fsolver, HYPRE_Int level,
                              HYPRE_Int f_relax_type, HYPRE_PtrToParSolverFcn fine_solve,
                              HYPRE_PtrToParSolverFcn fine_setup)
{
   if (!precon || !fsolver) return;
#if HYPRE_CHECK_MIN_VERSION(23100, 9)
   if (level == 0 && fine_solve && fine_setup)
      HYPRE_MGRSetFSolver(precon, fine_solve, fine_setup, fsolver);
   else if (level == 0 && f_relax_type == 32)
      HYPRE_MGRSetFSolver(precon, HYPRE_ILUSolve, HYPRE_ILUSetup, fsolver);
   else HYPRE_MGRSetFSolverAtLevel(precon, fsolver, level);
#else
   (void)level;
   (void)f_relax_type;
   (void)fine_solve;
   (void)fine_setup;
#endif
}

bool
hypredrv_MGRInstallNestedKrylov(HYPRE_Solver parent, MGRComponentKind kind,
                                int active_lvl, HYPRE_Int f_type, NestedKrylov_args *nk)
{
   HYPRE_Solver k = (HYPRE_Solver)nk;
   if (kind == MGR_COMPONENT_FRELAX)
   {
#if HYPRE_CHECK_MIN_VERSION(23100, 9)
      hypredrv_MGRSetFSolverAtLevel(parent, k, active_lvl, f_type,
                                    hypredrv_MGRBaseParSolverSolve,
                                    hypredrv_MGRBaseParSolverSetup);
      return true;
#else
      (void)parent;
      (void)active_lvl;
      (void)f_type;
      (void)k;
      return MGR_FAIL(false, ERROR_INVALID_PRECON,
                      "Nested solver F-relaxation requires hypre 2.31.0 develop >= 9 "
                      "or a newer release");
#endif
   }
   if (kind == MGR_COMPONENT_GRELAX)
   {
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
      HYPRE_MGRSetGlobalSmootherAtLevel(parent, k, active_lvl);
#else
      (void)parent;
      (void)active_lvl;
      (void)k;
#endif
      return true;
   }
#if HYPRE_CHECK_MIN_VERSION(30100, 5)
   HYPRE_MGRSetCoarseSolver(parent, hypredrv_MGRBaseParSolverSolve,
                            hypredrv_MGRBaseParSolverSetup, k);
   return true;
#else
   (void)parent;
   (void)k;
   return MGR_FAIL(false, ERROR_INVALID_PRECON,
                   "Nested coarse solver requires hypre 3.1.0 develop >= 5 "
                   "or a newer release");
#endif
}

typedef union
{
#if HYPRE_CHECK_MIN_VERSION(30100, 0)
   hypre_Solver native;
#endif
   hypredrv_SolverBase fields;
} MGRSolverBase;

enum
{
   MGR_HYPRE_SOLVER_IS_SETUP_OFFSET = sizeof(HYPRE_PtrToSolverFcn) +
                                      sizeof(HYPRE_PtrToSolverFcn) +
                                      sizeof(((hypredrv_SolverBase *)0)->destroy)
};

typedef enum
{
   MGR_ADAPTER_GRELAX,
   MGR_ADAPTER_SCHWARZ_FRLX,
   MGR_ADAPTER_NESTED_MGR
} MGRAdapterKind;

typedef struct MGRSolverAdapter_struct
{
   MGRSolverBase                   base;
   HYPRE_Solver                    inner;
   const MGRMethodSpec            *spec;
   MGR_args                       *nested_args;
   struct MGRSolverAdapter_struct *next_live;
   MGRAdapterKind                  kind;
} MGRSolverAdapter;

typedef char MGRNestedKrylovLayoutCheck[(offsetof(NestedKrylov_args, base.is_setup) ==
                                         MGR_HYPRE_SOLVER_IS_SETUP_OFFSET)
                                           ? 1
                                           : -1];
typedef char MGRAdapterLayoutCheck[(offsetof(MGRSolverAdapter, base.fields.is_setup) ==
                                    MGR_HYPRE_SOLVER_IS_SETUP_OFFSET)
                                      ? 1
                                      : -1];

static MGRSolverAdapter *g_mgr_live_adapters = NULL;

static HYPRE_Int
MGRAdapterSetup(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x)
{
   MGRSolverAdapter *a = (MGRSolverAdapter *)solver;
   if (!a) return 1;
   a->base.fields.is_setup = 0;
   HYPRE_Int st            = 1;
   if (a->kind == MGR_ADAPTER_NESTED_MGR)
   {
      if (hypredrv_MGRValidatePointMarkerRows(a->nested_args, (HYPRE_ParCSRMatrix)A))
         st = hypredrv_MGRSetup(a->inner, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                                (HYPRE_ParVector)x);
   }
   else if (a->inner && a->spec && a->spec->setup)
   {
      st = a->spec->setup(a->inner, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                          (HYPRE_ParVector)x);
   }
   if (!st) a->base.fields.is_setup = 1;
   return st;
}

static HYPRE_Int
MGRAdapterSolve(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x)
{
   MGRSolverAdapter *a = (MGRSolverAdapter *)solver;
   if (!a) return 1;
   if (a->kind == MGR_ADAPTER_NESTED_MGR)
      return hypredrv_MGRSolve(a->nested_args, a->inner, (HYPRE_ParCSRMatrix)A,
                               (HYPRE_ParVector)b, (HYPRE_ParVector)x);
   if (!a->inner || !a->spec || !a->spec->solve) return 1;
   if (!a->base.fields.is_setup)
   {
      if (a->kind == MGR_ADAPTER_SCHWARZ_FRLX)
      {
         if (MGRAdapterSetup(solver, A, b, x)) return 1;
      }
      else
      {
         hypre_error_w_msg(HYPRE_ERROR_GENERIC, "MGR global smoother requires setup");
         return HYPRE_GetError();
      }
   }
   return a->spec->solve(a->inner, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                         (HYPRE_ParVector)x);
}

static HYPRE_Int
MGRAdapterDestroy(HYPRE_Solver solver)
{
   MGRSolverAdapter **cur = &g_mgr_live_adapters;
   while (*cur && (HYPRE_Solver)*cur != solver) cur = &(*cur)->next_live;
   if (!*cur) return 0;
   MGRSolverAdapter *a = *cur;
   *cur                = a->next_live;
   if (a->kind == MGR_ADAPTER_NESTED_MGR)
      hypredrv_MGRDestroy(a->nested_args, &a->inner, a->base.fields.is_setup);
   else if (a->inner && a->spec && a->spec->destroy) a->spec->destroy(a->inner);
   free(a);
   return 0;
}

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
static HYPRE_Int
MGRAdapterParSetup(HYPRE_Solver s, HYPRE_ParCSRMatrix A, HYPRE_ParVector b,
                   HYPRE_ParVector x)
{
   return MGRAdapterSetup(s, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x);
}
static HYPRE_Int
MGRAdapterParSolve(HYPRE_Solver s, HYPRE_ParCSRMatrix A, HYPRE_ParVector b,
                   HYPRE_ParVector x)
{
   return MGRAdapterSolve(s, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x);
}
#endif

static void
MGRAdapterRegister(MGRSolverAdapter *a, MGRAdapterKind kind, const MGRMethodSpec *spec,
                   MGR_args *nested_args, HYPRE_Solver inner)
{
   *a                  = (MGRSolverAdapter){.base.fields = {.setup   = MGRAdapterSetup,
                                                            .solve   = MGRAdapterSolve,
                                                            .destroy = MGRAdapterDestroy},
                                            .inner       = inner,
                                            .spec        = spec,
                                            .nested_args = nested_args,
                                            .next_live   = g_mgr_live_adapters,
                                            .kind        = kind};
   g_mgr_live_adapters = a;
}

#if HYPRE_CHECK_MIN_VERSION(30100, 0)
typedef struct MGRFRelaxEquilWork_struct
{
   hypre_ParCSRMatrix               *scaled_A;
   hypre_ParVector                  *vecs[4];
   struct MGRFRelaxEquilWork_struct *next;
   HYPRE_Int                         n;
} MGRFRelaxEquilWork;

typedef struct MGRFRelaxEquilWrapper_struct
{
   MGRSolverBase        base;
   HYPRE_Solver         inner;
   HYPRE_PtrToSolverFcn child_setup, child_solve;
   MGRFRelaxEquilWork  *work;
   MPI_Comm             comm;
} MGRFRelaxEquilWrapper;

typedef char
   MGRFRelaxEquilLayoutCheck[(offsetof(MGRFRelaxEquilWrapper, base.fields.is_setup) ==
                              MGR_HYPRE_SOLVER_IS_SETUP_OFFSET)
                                ? 1
                                : -1];

#define EQ_DATA(v) hypre_VectorData(hypre_ParVectorLocalVector(v))
#define EQ_FAIL(c, msg) \
   (hypre_error_w_msg((c) ? (c) : HYPRE_ERROR_GENERIC, (msg)), HYPRE_GetError())

static void
MGRFRelaxEquilWorkDestroy(MGRFRelaxEquilWork *w)
{
   while (w)
   {
      MGRFRelaxEquilWork *next = w->next;
      hypre_ParCSRMatrixDestroy(w->scaled_A);
      for (int i = 0; i < 4; i++) hypre_ParVectorDestroy(w->vecs[i]);
      free(w);
      w = next;
   }
}

static int
MGREquilOperatorOk(MPI_Comm comm, hypre_ParCSRMatrix *A)
{
   hypre_CSRMatrix *diag = A ? hypre_ParCSRMatrixDiag(A) : NULL;
   HYPRE_Int        n    = diag ? hypre_CSRMatrixNumRows(diag) : 0;
   int              cmp  = MPI_UNEQUAL;
   if (A && hypre_ParCSRMatrixComm(A) != MPI_COMM_NULL)
      MPI_Comm_compare(comm, hypre_ParCSRMatrixComm(A), &cmp);
   return !HYPRE_GetError() && A && diag && n >= 0 &&
          (cmp == MPI_IDENT || cmp == MPI_CONGRUENT) &&
          hypre_GetExecPolicy1(hypre_ParCSRMatrixMemoryLocation(A)) == HYPRE_EXEC_HOST &&
          hypre_ParCSRMatrixGlobalNumRows(A) == hypre_ParCSRMatrixGlobalNumCols(A) &&
          hypre_ParCSRMatrixFirstRowIndex(A) == hypre_ParCSRMatrixFirstColDiag(A) &&
          hypre_ParCSRMatrixLastRowIndex(A) == hypre_ParCSRMatrixLastColDiag(A) &&
          n ==
             hypre_ParCSRMatrixLastRowIndex(A) - hypre_ParCSRMatrixFirstRowIndex(A) + 1 &&
          (n == 0 || (hypre_CSRMatrixI(diag) && hypre_CSRMatrixJ(diag) &&
                      hypre_CSRMatrixData(diag)));
}

static int
MGREquilComputeScaling(MGRFRelaxEquilWork *w, const hypre_CSRMatrix *diag)
{
   const HYPRE_Int     *rows = hypre_CSRMatrixI(diag), *cols = hypre_CSRMatrixJ(diag);
   const HYPRE_Complex *data = hypre_CSRMatrixData(diag);
   HYPRE_Complex       *s = EQ_DATA(w->vecs[0]), *inv = EQ_DATA(w->vecs[1]);
   int                  ok = 1;
   for (HYPRE_Int i = 0; i < w->n; i++)
   {
      HYPRE_Real d     = 0.0;
      int        found = 0;
      for (HYPRE_Int j = rows[i]; j < rows[i + 1]; j++)
         if (cols[j] == i)
         {
            d     = hypre_creal(data[j]);
            found = (hypre_cimag(data[j]) == 0.0);
            break;
         }
      if (!found || !hypredrv_DoubleIsFinite(d) || d <= HYPRE_REAL_MIN)
      {
         ok = 0;
         continue;
      }
      inv[i] = hypre_sqrt(d);
      s[i]   = 1.0 / inv[i];
   }
   return ok;
}

#define EQUIL_REQUIRE(cond, c, msg) \
   if (!(cond))                     \
   {                                \
      code = (c);                   \
      err  = (msg);                 \
      goto fail;                    \
   }

static HYPRE_Int
MGRFRelaxEquilWrapperSetup(HYPRE_Solver wrapper_v, HYPRE_Matrix A_v, HYPRE_Vector b_v,
                           HYPRE_Vector x_v)
{
   MGRFRelaxEquilWrapper *w = (MGRFRelaxEquilWrapper *)wrapper_v;
   hypre_ParCSRMatrix    *A = (hypre_ParCSRMatrix *)A_v;
   (void)b_v;
   (void)x_v;
   if (!w) return EQ_FAIL(HYPRE_ERROR_GENERIC, "MGR symmetric F-block solver is NULL");
   w->base.fields.is_setup  = 0;
   MGRFRelaxEquilWork *work = NULL;
   HYPRE_Int           code = HYPRE_ERROR_GENERIC;
   const char         *err  = NULL;
   EQUIL_REQUIRE(hypredrv_CommAllOk(w->comm, MGREquilOperatorOk(w->comm, A)),
                 HYPRE_ERROR_GENERIC,
                 "MGR symmetric F-block scaling requires a valid CPU operator with "
                 "aligned square partitions on its creation communicator")
   hypre_CSRMatrix *diag = hypre_ParCSRMatrixDiag(A);
   work                  = (MGRFRelaxEquilWork *)calloc(1, sizeof(*work));
   int alloc_ok          = work != NULL;
   if (work)
   {
      work->n = hypre_CSRMatrixNumRows(diag);
      for (int i = 0; i < 4; i++)
      {
         work->vecs[i] = hypre_ParVectorCreate(hypre_ParCSRMatrixComm(A),
                                               hypre_ParCSRMatrixGlobalNumRows(A),
                                               hypre_ParCSRMatrixRowStarts(A));
         if (work->vecs[i])
            hypre_ParVectorInitialize_v2(work->vecs[i], HYPRE_MEMORY_HOST);
         alloc_ok &= (work->vecs[i] != NULL);
      }
      work->scaled_A = hypre_ParCSRMatrixClone(A, 1);
      alloc_ok &= (work->scaled_A != NULL && !HYPRE_GetError());
   }
   EQUIL_REQUIRE(hypredrv_CommAllOk(w->comm, alloc_ok), HYPRE_ERROR_MEMORY,
                 "Failed to allocate symmetric F-block scaling data")
   EQUIL_REQUIRE(hypredrv_CommAllOk(w->comm, MGREquilComputeScaling(work, diag)),
                 HYPRE_ERROR_GENERIC,
                 "MGR symmetric F-block scaling requires finite positive diagonals")
   code = hypre_ParCSRMatrixDiagScale(work->scaled_A, work->vecs[0], work->vecs[0]);
   EQUIL_REQUIRE(hypredrv_CommAllOk(w->comm, !code), code,
                 "Failed to scale the MGR F-block collectively")
   work->next = w->work;
   w->work    = work;
   work       = NULL;
   code       = w->child_setup(w->inner, (HYPRE_Matrix)w->work->scaled_A,
                               (HYPRE_Vector)w->work->vecs[2], (HYPRE_Vector)w->work->vecs[3]);
   EQUIL_REQUIRE(hypredrv_CommAllOk(w->comm, !code && !HYPRE_GetError()), code,
                 "MGR symmetric F-block child setup failed collectively")
   MGRFRelaxEquilWorkDestroy(w->work->next);
   w->work->next           = NULL;
   w->base.fields.is_setup = 1;
   return 0;
fail:
   MGRFRelaxEquilWorkDestroy(work);
   return EQ_FAIL(code, err);
}
#undef EQUIL_REQUIRE

static int
MGREquilVecOk(hypre_ParVector *v, const MGRFRelaxEquilWork *work)
{
   hypre_Vector *loc = v ? hypre_ParVectorLocalVector(v) : NULL;
   return loc && hypre_ParVectorNumVectors(v) == 1 && hypre_VectorSize(loc) == work->n &&
          hypre_ParVectorGlobalSize(v) == hypre_ParVectorGlobalSize(work->vecs[0]) &&
          hypre_ParVectorFirstIndex(v) == hypre_ParVectorFirstIndex(work->vecs[0]) &&
          hypre_GetExecPolicy1(hypre_VectorMemoryLocation(loc)) == HYPRE_EXEC_HOST &&
          (!work->n || hypre_VectorData(loc));
}

static HYPRE_Int
MGRFRelaxEquilWrapperSolve(HYPRE_Solver wrapper_v, HYPRE_Matrix A_v, HYPRE_Vector b_v,
                           HYPRE_Vector x_v)
{
   MGRFRelaxEquilWrapper *w = (MGRFRelaxEquilWrapper *)wrapper_v;
   hypre_ParVector       *b = (hypre_ParVector *)b_v, *x = (hypre_ParVector *)x_v;
   (void)A_v;
   if (!w) return EQ_FAIL(HYPRE_ERROR_GENERIC, "MGR symmetric F-block solver is NULL");
   MGRFRelaxEquilWork *work = w->work;
   if (!hypredrv_CommAllOk(w->comm, !HYPRE_GetError() && w->base.fields.is_setup &&
                                       MGREquilVecOk(b, work) && MGREquilVecOk(x, work)))
      return EQ_FAIL(HYPRE_ERROR_GENERIC,
                     "MGR symmetric F-block solve requires successful setup and "
                     "compatible CPU vectors on every rank");
   HYPRE_Complex *bd = EQ_DATA(b), *xd = EQ_DATA(x);
   HYPRE_Complex *sc = EQ_DATA(work->vecs[0]), *inv = EQ_DATA(work->vecs[1]);
   HYPRE_Complex *rhs = EQ_DATA(work->vecs[2]), *sol = EQ_DATA(work->vecs[3]);
   for (HYPRE_Int i = 0; i < work->n; i++)
   {
      rhs[i] = sc[i] * bd[i];
      sol[i] = inv[i] * xd[i];
   }
   HYPRE_Int code =
      w->child_solve(w->inner, (HYPRE_Matrix)work->scaled_A, (HYPRE_Vector)work->vecs[2],
                     (HYPRE_Vector)work->vecs[3]);
   if (!hypredrv_CommAllOk(w->comm, !code && !HYPRE_GetError()))
      return EQ_FAIL(code, "MGR symmetric F-block child solve failed collectively");
   sol = EQ_DATA(work->vecs[3]);
   for (HYPRE_Int i = 0; i < work->n; i++) xd[i] = sc[i] * sol[i];
   return 0;
}
#undef EQ_DATA
#undef EQ_FAIL

HYPRE_Int
hypredrv_MGRFRelaxEquilWrapperDestroy(HYPRE_Solver wrapper_v)
{
   MGRFRelaxEquilWrapper *w = (MGRFRelaxEquilWrapper *)wrapper_v;
   if (!w) return 0;
   hypredrv_AMGDestroy(w->inner);
   MGRFRelaxEquilWorkDestroy(w->work);
   free(w);
   return 0;
}

HYPRE_Solver
hypredrv_MGRFRelaxEquilWrapperCreate(MPI_Comm comm, HYPRE_Solver inner)
{
   hypre_Solver *child = (hypre_Solver *)inner;
   if (comm == MPI_COMM_NULL || !child || !hypre_SolverSetup(child) ||
       !hypre_SolverSolve(child))
   {
      if (inner) hypredrv_AMGDestroy(inner);
      return MGR_FAIL(NULL, ERROR_INVALID_PRECON,
                      "Symmetric F-block scaling requires a communicator and initialized "
                      "AMG child");
   }
   MGRFRelaxEquilWrapper *w = (MGRFRelaxEquilWrapper *)hypredrv_Calloc(
      1, sizeof(*w), "symmetric F-block scaling wrapper");
   if (!w)
   {
      hypredrv_AMGDestroy(inner);
      return NULL;
   }
   *w = (MGRFRelaxEquilWrapper){
      .base.fields = {.setup   = MGRFRelaxEquilWrapperSetup,
                      .solve   = MGRFRelaxEquilWrapperSolve,
                      .destroy = hypredrv_MGRFRelaxEquilWrapperDestroy},
      .inner       = inner,
      .child_setup = hypre_SolverSetup(child),
      .child_solve = hypre_SolverSolve(child),
      .comm        = comm};
   return (HYPRE_Solver)w;
}
#endif

#if HYPRE_CHECK_MIN_VERSION(30100, 50)
/* ADS cycles as the F-relaxation of an H(div) velocity block. With HYPREDRV_ADS_GMRES=N
 * they precondition N FlexGMRES iterations instead, for blocks that convection makes
 * strongly non-symmetric. */
typedef struct MGRADSWrapper_struct
{
   MGRSolverBase      base;
   HYPRE_Solver       inner, krylov;
   HYPRE_ParCSRMatrix sym; /* (A + A^T)/2, which ADS is set up on under FlexGMRES */
   const MGR_args    *args;
   const ADS_args    *config;
   int                inner_used; /* apart from is_setup, which component reuse resets */
} MGRADSWrapper;

typedef char MGRADSLayoutCheck[(offsetof(MGRADSWrapper, base.fields.is_setup) ==
                                MGR_HYPRE_SOLVER_IS_SETUP_OFFSET)
                                  ? 1
                                  : -1];

static int
MGRADSEnvInt(const char *name, int fallback)
{
   const char *text  = getenv(name);
   int         value = fallback;
   return (text && hypredrv_ParseInt(text, &value)) ? value : fallback;
}

static bool
MGRADSHasOperators(const MGR_args *args)
{
   return (bool)(args->aux_grad && args->aux_curl && args->aux_coord[0] &&
                 args->aux_coord[1] && args->aux_coord[2]);
}

/* HYPRE_ADSSetup does not release the data of an earlier setup, and keeps its auxiliary
 * operators: every setup after the first starts from a new object. */
static bool
MGRADSPrepareInner(MGRADSWrapper *w)
{
   if (w->inner_used)
   {
      HYPRE_ADSDestroy(w->inner);
      w->inner      = NULL;
      w->inner_used = 0;
   }
   if (!w->inner) hypredrv_ADSCreate(w->config, &w->inner);
   if (!w->inner) return false;
   const MGR_args *args = w->args;
   HYPRE_ADSSetMaxIter(w->inner, MGRADSEnvInt("HYPREDRV_ADS_MAXIT", w->config->max_iter));
   HYPRE_ADSSetDiscreteGradient(w->inner, args->aux_grad);
   HYPRE_ADSSetDiscreteCurl(w->inner, args->aux_curl);
   HYPRE_ADSSetCoordinateVectors(w->inner, args->aux_coord[0], args->aux_coord[1],
                                 args->aux_coord[2]);
   return true;
}

/* ADS is set up once per outer setup, outside the Krylov solver it preconditions. */
static HYPRE_Int
MGRADSNoSetup(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x)
{
   (void)solver;
   (void)A;
   (void)b;
   (void)x;
   return 0;
}

static HYPRE_Int
MGRADSKrylovSetup(MGRADSWrapper *w, HYPRE_ParCSRMatrix A, HYPRE_ParVector b,
                  HYPRE_ParVector x, int iterations)
{
   /* The sum below is formed as HYPRE_Complex. */
   if (hypredrv_PrecisionActive() != HYPRE_OBJECT_PRECISION)
      return MGR_FAIL(
         1, ERROR_INVALID_PRECON,
         "HYPREDRV_ADS_GMRES is not supported when the MGR precision differs "
         "from the linear system's");
   /* The auxiliary solvers of ADS assume symmetry and return NaN without it. */
   hypre_ParCSRMatrix *par_A = (hypre_ParCSRMatrix *)A, *trans = NULL, *sym = NULL;
   hypre_ParCSRMatrixTranspose(par_A, &trans, 1);
   hypre_ParCSRMatrixAdd(0.5, par_A, 0.5, trans, &sym);
   hypre_ParCSRMatrixDestroy(trans);
   if (w->sym) hypre_ParCSRMatrixDestroy((hypre_ParCSRMatrix *)w->sym);
   w->sym        = (HYPRE_ParCSRMatrix)sym;
   HYPRE_Int err = HYPRE_ADSSetup(w->inner, w->sym, b, x);
   if (err) return err;
   if (!w->krylov) HYPRE_ParCSRFlexGMRESCreate(hypre_ParCSRMatrixComm(par_A), &w->krylov);
   const char *tol = getenv("HYPREDRV_ADS_GMRES_TOL");
   HYPRE_FlexGMRESSetKDim(w->krylov, iterations);
   HYPRE_FlexGMRESSetMaxIter(w->krylov, iterations);
   HYPRE_FlexGMRESSetTol(w->krylov, (HYPRE_Real)(tol ? strtod(tol, NULL) : 1.0e-2));
   HYPRE_FlexGMRESSetPrintLevel(w->krylov, 0);
   HYPRE_FlexGMRESSetPrecond(w->krylov, (HYPRE_PtrToSolverFcn)HYPRE_ADSSolve,
                             MGRADSNoSetup, w->inner);
   return HYPRE_ParCSRFlexGMRESSetup(w->krylov, A, b, x);
}

static HYPRE_Int
MGRADSWrapperSetup(HYPRE_Solver wrapper, HYPRE_Matrix A_v, HYPRE_Vector b_v,
                   HYPRE_Vector x_v)
{
   MGRADSWrapper     *w = (MGRADSWrapper *)wrapper;
   HYPRE_ParCSRMatrix A = (HYPRE_ParCSRMatrix)A_v;
   HYPRE_ParVector    b = (HYPRE_ParVector)b_v, x = (HYPRE_ParVector)x_v;
   if (!w || !MGRADSHasOperators(w->args)) return 1;
   /* hypre may pass an empty placeholder before the F-block: wait for the latter. */
   HYPRE_BigInt rows = 0, cols = 0;
   HYPRE_ParCSRMatrixGetDims(A, &rows, &cols);
   if (rows <= 0) return 0;
   w->base.fields.is_setup = 0;
   if (!MGRADSPrepareInner(w)) return 1;
   w->inner_used   = 1;
   int       gmres = MGRADSEnvInt("HYPREDRV_ADS_GMRES", 0);
   HYPRE_Int err   = gmres > 0 ? MGRADSKrylovSetup(w, A, b, x, gmres)
                               : HYPRE_ADSSetup(w->inner, A, b, x);
   if (!err) w->base.fields.is_setup = 1;
   return err;
}

static HYPRE_Int
MGRADSWrapperSolve(HYPRE_Solver wrapper, HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x)
{
   MGRADSWrapper *w = (MGRADSWrapper *)wrapper;
   if (!w || (!w->base.fields.is_setup && MGRADSWrapperSetup(wrapper, A, b, x))) return 1;
   if (!w->krylov)
      return HYPRE_ADSSolve(w->inner, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                            (HYPRE_ParVector)x);
   HYPRE_Int prior = HYPRE_GetError();
   HYPRE_ParCSRFlexGMRESSolve(w->krylov, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                              (HYPRE_ParVector)x);
   /* Stopping at the iteration limit is expected of an inexact relaxation. */
   if (!(prior & HYPRE_ERROR_CONV)) HYPRE_ClearError(HYPRE_ERROR_CONV);
   return HYPRE_GetError() & ~prior;
}

HYPRE_Int
hypredrv_MGRADSWrapperDestroy(HYPRE_Solver wrapper)
{
   MGRADSWrapper *w = (MGRADSWrapper *)wrapper;
   if (!w) return 0;
   if (w->krylov) HYPRE_ParCSRFlexGMRESDestroy(w->krylov);
   if (w->inner) HYPRE_ADSDestroy(w->inner);
   if (w->sym) hypre_ParCSRMatrixDestroy((hypre_ParCSRMatrix *)w->sym);
   free(w);
   return 0;
}

HYPRE_Solver
hypredrv_MGRADSWrapperCreate(const MGR_args *args, const ADS_args *config)
{
   if (!MGRADSHasOperators(args))
      return MGR_FAIL(NULL, ERROR_INVALID_PRECON,
                      "MGR F-relaxation 'ads' requires discrete gradient, discrete curl, "
                      "and three coordinate vectors");
   MGRADSWrapper *w =
      (MGRADSWrapper *)hypredrv_Calloc(1, sizeof(*w), "MGR ADS F-relaxation");
   if (!w) return NULL;
   *w = (MGRADSWrapper){.base.fields = {.setup   = MGRADSWrapperSetup,
                                        .solve   = MGRADSWrapperSolve,
                                        .destroy = hypredrv_MGRADSWrapperDestroy},
                        .args        = args,
                        .config      = config};
   hypredrv_ADSCreate(config, &w->inner);
   if (w->inner) return (HYPRE_Solver)w;
   free(w);
   return NULL;
}
#endif

static bool
MGRNestedFRelaxBuildDofmap(const IntArray *pdof, const StackIntArray *fd,
                           const HYPRE_Int *keep, size_t space, size_t n_rows,
                           MGRSolverAdapter **adapter_out, IntArray **dofmap_out)
{
   *adapter_out =
      (MGRSolverAdapter *)hypredrv_Calloc(1, sizeof(**adapter_out), "nested MGR wrapper");
   IntArray *dm = *adapter_out ? hypredrv_IntArrayCreate(n_rows) : NULL;
   *dofmap_out  = dm;
   if (!dm || (n_rows && !dm->data))
   {
      if (*adapter_out)
         hypredrv_AllocationFailure("Failed to allocate nested MGR dofmap");
      return false;
   }
   for (size_t i = 0, j = 0; i < pdof->size; i++)
      if (keep[pdof->data[i]]) dm->data[j++] = pdof->data[i];
   dm->unique_size = dm->g_unique_size = fd->size;
   dm->unique_data                     = (int *)malloc(fd->size * sizeof(int));
   dm->g_unique_data                   = (int *)malloc(fd->size * sizeof(int));
   if (!dm->unique_data || !dm->g_unique_data)
   {
      hypredrv_AllocationFailure("Failed to allocate nested MGR dof label arrays");
      return false;
   }
   for (size_t i = 0, j = 0; i < space; i++)
      if (keep[i]) dm->unique_data[j] = dm->g_unique_data[j] = (int)i, j++;
   return true;
}

static bool
MGRNestedFRelaxMarkRows(const IntArray *pdof, const StackIntArray *fd, size_t space,
                        const HYPRE_Int *present, HYPRE_Int *keep, size_t *n_rows)
{
   for (size_t i = 0; i < fd->size; i++)
   {
      int lbl = fd->data[i];
      if (lbl < 0 || (size_t)lbl >= space || !present[lbl] || keep[lbl])
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "Invalid, absent, or repeated parent MGR f_dofs label %d",
                            lbl);
         return false;
      }
      keep[lbl] = 1;
   }
   for (size_t i = 0; i < pdof->size; i++)
   {
      int lbl = pdof->data[i];
      if (lbl < 0 || (size_t)lbl >= space || !present[lbl])
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "Invalid parent row label %d for nested MGR", lbl);
         return false;
      }
      *n_rows += (size_t)keep[lbl];
   }
   return true;
}

static bool
MGRNestedFRelaxProject(const MGR_args *parent, int level, MGR_args **nested_out,
                       MGRSolverAdapter **adapter_out, IntArray **dofmap_out)
{
   if (hypredrv_ErrorCodeActive() || HYPRE_GetError() || level < 0 ||
       level >= hypredrv_MGRNumFineLevels(parent))
      return MGR_FAIL(false, ERROR_INVALID_VAL,
                      "Invalid level or outstanding error for nested MGR F-relaxation");
   *nested_out = parent->level[level].f_relaxation.mgr;
   if (!*nested_out)
      return MGR_FAIL(false, ERROR_INVALID_PRECON,
                      "MGR F-relaxation type 'mgr' requires a nested 'mgr:' block");
   const IntArray      *pdof = parent->dofmap;
   const StackIntArray *fd   = &parent->level[level].f_dofs;
   if (!pdof || (pdof->size && !pdof->data) || !fd->size ||
       fd->size > MAX_STACK_ARRAY_LENGTH)
      return MGR_FAIL(false, ERROR_INVALID_VAL,
                      "Nested MGR requires a parent dofmap and non-empty f_dofs");

   HYPRE_Int *present = NULL, *keep = NULL;
   size_t     space = 0, n_rows = 0;
   bool       ok = false;
   if (!hypredrv_MGRBuildDofLabelPresenceMask(pdof, &space, NULL, &present)) goto done;
   keep = (HYPRE_Int *)hypredrv_Calloc(space, sizeof(*keep), "nested MGR label mask");
   if (!keep) goto done;
   if (!MGRNestedFRelaxMarkRows(pdof, fd, space, present, keep, &n_rows)) goto done;
   ok =
      MGRNestedFRelaxBuildDofmap(pdof, fd, keep, space, n_rows, adapter_out, dofmap_out);

done:
   free(present);
   free(keep);
   return ok;
}

HYPRE_Solver
hypredrv_MGRNestedFRelaxCreate(const MGR_args *parent, int level, const Stats *stats,
                               int next_ls_id)
{
   if (!parent || parent->comm == MPI_COMM_NULL)
      return MGR_FAIL(NULL, ERROR_INVALID_VAL,
                      "Nested MGR requires a parent communicator");
   MGRSolverAdapter *adapter = NULL;
   MGR_args         *nested  = NULL;
   IntArray         *dofmap  = NULL;
   int local_ok = (int)MGRNestedFRelaxProject(parent, level, &nested, &adapter, &dofmap);
   if (!hypredrv_CommAllOk(parent->comm, local_ok))
   {
      if (local_ok)
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "Nested MGR projection failed on another rank");
      goto fail;
   }
   IntArray      *saved_dm = nested->dofmap;
   HYPRE_IJVector saved_nn = nested->vec_nn;
   nested->dofmap          = dofmap;
   nested->vec_nn          = NULL;
   HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                      "creating nested MGR F-relaxation at level %d (coarsest=%s)", level,
                      hypredrv_MGRCoarseSolverTypeName(&nested->coarsest_level));
   HYPRE_Solver inner = NULL;
   hypredrv_MGRCreate(parent->comm, nested, &inner, stats, next_ls_id);
   nested->dofmap = saved_dm;
   nested->vec_nn = saved_nn;
   hypredrv_IntArrayDestroy(&dofmap);

   local_ok = !hypredrv_ErrorCodeActive() && inner != NULL;
   if (!hypredrv_CommAllOk(parent->comm, local_ok))
   {
      if (!hypredrv_ErrorCodeActive())
         hypredrv_ErrorFail(ERROR_INVALID_PRECON, "Nested MGR creation failed%s",
                            local_ok ? " on another rank" : "");
      if (inner) hypredrv_MGRDestroy(nested, &inner, 0);
      goto fail;
   }
   MGRAdapterRegister(adapter, MGR_ADAPTER_NESTED_MGR, NULL, nested, inner);
   return (HYPRE_Solver)adapter;

fail:
   hypredrv_IntArrayDestroy(&dofmap);
   free(adapter);
   return NULL;
}

void
hypredrv_MGRNestedFRelaxDestroy(HYPRE_Solver *solver_ptr)
{
   if (!solver_ptr) return;
   MGRAdapterDestroy(*solver_ptr);
   *solver_ptr = NULL;
}

void
hypredrv_MGRGRelaxDestroy(HYPRE_Solver *solver)
{
   if (!solver) return;
#if HYPRE_CHECK_MIN_VERSION(23100, 8)
   MGRAdapterDestroy(*solver);
#endif
   *solver = NULL;
}

static int
MGRActiveToOrigLevel(const MGR_args *args, int active_lvl)
{
   if ((unsigned)active_lvl >= (unsigned)args->num_active_levels ||
       active_lvl >= MAX_MGR_LEVELS - 1)
      return -1;
   int orig = args->active_level_map[active_lvl];
   return (orig >= 0 && orig < hypredrv_MGRNumFineLevels(args)) ? orig : -1;
}

#if HYPRE_CHECK_MIN_VERSION(23100, 8)
static int
MGRGRelaxReplace(MGR_args *args, HYPRE_Solver parent, int active_level, int orig,
                 MGRManagedMethod method, MGRComponent_args *cfg,
                 const MGRMethodSpec *spec)
{
   MGRSolverAdapter *cand =
      (MGRSolverAdapter *)hypredrv_Calloc(1, sizeof(*cand), "MGR global smoother");
   if (!hypredrv_CommAllOk(args->comm, cand != NULL))
   {
      if (cand)
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "MGR global smoother allocation failed on another rank");
      free(cand);
      return 0;
   }
   HYPRE_Solver inner = NULL;
   hypredrv_MGRMethodCreate(method, cfg, &inner, false);
   if (!hypredrv_MGRVerifyCandidate(args->comm, inner, spec->destroy,
                                    "MGR global smoother"))
   {
      free(cand);
      return 0;
   }
   MGRAdapterRegister(cand, MGR_ADAPTER_GRELAX, spec, NULL, inner);
   HYPRE_MGRSetGlobalSmootherAtLevel(parent, (HYPRE_Solver)cand, active_level);
   hypredrv_MGRGRelaxDestroy(&args->grelax[orig]);
   args->grelax[orig] = (HYPRE_Solver)cand;
   return 1;
}
#endif

int
hypredrv_MGRGRelaxAttach(MGR_args *args, HYPRE_Solver parent, int active_level,
                         int refresh, const Stats *stats, int next_ls_id)
{
#if !HYPRE_CHECK_MIN_VERSION(23100, 8)
   (void)args;
   (void)parent;
   (void)active_level;
   (void)refresh;
   (void)stats;
   (void)next_ls_id;
   return MGR_FAIL(0, ERROR_INVALID_PRECON,
                   "User MGR global smoothers require hypre >= 2.31.0 (develop >= 8)");
#else
   if (!args || !parent || args->comm == MPI_COMM_NULL)
      return MGR_FAIL(0, ERROR_INVALID_PRECON,
                      "MGR global smoother requires a parent hierarchy");
   int                orig = MGRActiveToOrigLevel(args, active_level);
   MGRComponent_args *cfg  = orig >= 0 ? &args->level[orig].g_relaxation : NULL;
   MGRManagedMethod   method =
      cfg ? hypredrv_MGRResolveMethod(MGR_COMPONENT_GRELAX, cfg->type) : MGR_METHOD_NONE;
   const MGRMethodSpec *spec = hypredrv_MGRMethodSpecGet(method);
   if (spec && !spec->setup) spec = NULL;
   MGRSolverAdapter *cached = NULL;
   for (MGRSolverAdapter *a = g_mgr_live_adapters; orig >= 0 && a; a = a->next_live)
      if ((HYPRE_Solver)a == args->grelax[orig]) cached = a;
   if (!spec)
      hypredrv_MGRReportUnavailableMethod("G-relaxation", method, cfg ? cfg->type : -1);
   if (hypredrv_MGRHypreErrorOutstanding())
      hypredrv_ErrorFail(
         ERROR_INVALID_PRECON,
         "Cannot replace MGR global smoother with an outstanding hypre error");

   int create = 0;
   if (!hypredrv_MGRAdmitCollective(
          args->comm, refresh || !cached || cached->spec != spec,
          spec ? (int)spec->codes[MGR_COMPONENT_GRELAX] : 0, 0, &create,
          "MGR global smoother admission failed on another rank"))
      return 0;
   if (!create)
   {
      HYPRE_MGRSetGlobalSmootherAtLevel(parent, (HYPRE_Solver)cached, active_level);
      HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                         "reusing cached MGR G-relax solver handle at level %d", orig);
      return 1;
   }

   return MGRGRelaxReplace(args, parent, active_level, orig, method, cfg, spec);
#endif
}

#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
typedef struct MGRLegacyOp_struct
{
   HYPRE_ParCSRMatrix         matrix;
   struct MGRLegacyOp_struct *next;
} MGRLegacyOp;

typedef struct MGRLegacyFRelax_struct
{
   HYPRE_Solver                  *slot, parent, solver;
   HYPRE_Int                     *f_markers;
   size_t                         marker_size;
   int                            native_levels;
   MGRLegacyOp                   *operators, *parent_operator;
   struct MGRLegacyFRelax_struct *next;
} MGRLegacyFRelax;

static MGRLegacyFRelax *g_mgr_legacy_frelax = NULL;

static void
MGRLegacyFRelaxDropOps(MGRLegacyOp *ops)
{
   while (ops)
   {
      MGRLegacyOp *next = ops->next;
      HYPRE_ParCSRMatrixDestroy(ops->matrix);
      free(ops);
      ops = next;
   }
}

static MGRLegacyFRelax *
MGRLegacyFRelaxFind(HYPRE_Solver *slot)
{
   for (MGRLegacyFRelax *r = g_mgr_legacy_frelax; r; r = r->next)
      if (r->slot == slot) return r;
   return NULL;
}

static void
MGRLegacyFRelaxUnlink(HYPRE_Solver *slot)
{
   MGRLegacyFRelax **cur = &g_mgr_legacy_frelax;
   while (*cur && (*cur)->slot != slot) cur = &(*cur)->next;
   if (!*cur) return;
   MGRLegacyFRelax *rec = *cur;
   *cur                 = rec->next;
   MGRLegacyFRelaxDropOps(rec->operators);
   free(rec->f_markers);
   free(rec);
}

static MGRLegacyFRelax *
MGRLegacyFRelaxPrepare(const MGR_args *args, HYPRE_Solver parent,
                       const StackIntArray *f_dofs, const MGRLegacyFRelax *prev,
                       int refresh)
{
   MGRLegacyFRelax *rec = (MGRLegacyFRelax *)calloc(1, sizeof(*rec));
   int              lok = 0;
   if (rec)
   {
      rec->parent        = parent;
      rec->native_levels = args->num_active_levels;
      rec->marker_size   = (refresh && prev) ? prev->marker_size : args->dofmap->size;
      rec->f_markers =
         (HYPRE_Int *)calloc(rec->marker_size ? rec->marker_size : 1, sizeof(HYPRE_Int));
      if (rec->f_markers)
      {
         if (refresh && prev)
         {
            memcpy(rec->f_markers, prev->f_markers, rec->marker_size * sizeof(HYPRE_Int));
         }
         else
         {
            for (size_t r = 0; r < rec->marker_size; r++)
            {
               rec->f_markers[r] = 1;
               for (size_t j = 0; j < f_dofs->size; j++)
                  if (args->dofmap->data[r] == f_dofs->data[j]) rec->f_markers[r] = -1;
            }
         }
         lok = 1;
      }
   }
   if (!lok) hypredrv_AllocationFailure("Failed to bind the MGR F-solver lifetime");
   if (!hypredrv_CommAllOk(args->comm, lok))
   {
      if (rec) free(rec->f_markers);
      free(rec);
      if (lok)
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "MGR F-solver lifetime allocation failed on another rank");
      return NULL;
   }
   return rec;
}
#endif

void
hypredrv_MGRFRelaxDestroySlot(MGR_args *args, int level, int parent_destroyed)
{
   if (!args || (unsigned)level >= (unsigned)(MAX_MGR_LEVELS - 1)) return;
   MGRFRelaxSlotMeta *meta = &args->frelax_meta[level];
   if (meta->destroy)
   {
#if HYPRE_CHECK_MIN_VERSION(30100, 28)
      (void)parent_destroyed;
      int release_child = 1;
#elif !HYPRE_CHECK_MIN_VERSION(30100, 5)
      int release_child = !parent_destroyed || meta->active_level == 0;
#else
      int release_child = !parent_destroyed;
#endif
      if (release_child && meta->bound_solver) meta->destroy(meta->bound_solver);
      *meta = (MGRFRelaxSlotMeta){0};
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
      MGRLegacyFRelaxUnlink(&args->frelax[level]);
#endif
   }
   else
   {
      hypredrv_MGRNestedFRelaxDestroy(&args->frelax[level]);
   }
   args->frelax[level] = NULL;
}

HYPRE_Int
hypredrv_MGRSetup(HYPRE_Solver parent, HYPRE_ParCSRMatrix A, HYPRE_ParVector b,
                  HYPRE_ParVector x)
{
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
   MGRLegacyFRelax *rec = g_mgr_legacy_frelax;
   while (rec && rec->parent != parent) rec = rec->next;
   if (rec)
   {
      MPI_Comm     comm = hypre_ParCSRMatrixComm((hypre_ParCSRMatrix *)A);
      HYPRE_Int    rows = hypre_ParCSRMatrixNumRows((hypre_ParCSRMatrix *)A);
      MGRLegacyOp *work = (MGRLegacyOp *)calloc(1, sizeof(*work));
      if (!hypredrv_CommAllOk(comm,
                              work && rows >= 0 && rec->marker_size >= (size_t)rows))
      {
         free(work);
         return MGR_FAIL(HYPRE_ERROR_GENERIC, ERROR_INVALID_PRECON,
                         "Cannot prepare the legacy MGR F-block on every rank");
      }
      work->next     = rec->operators;
      rec->operators = work;
      HYPRE_Int st   = HYPRE_MGRBuildAff(A, rec->f_markers, 0, &work->matrix);
      bool      ok   = hypredrv_CommAllOk(comm, !st && work->matrix);
      if (ok)
      {
         st = HYPRE_BoomerAMGSetup(rec->solver, work->matrix, NULL, NULL);
         ok = hypredrv_CommAllOk(comm, !st);
      }
      if (!ok)
         return MGR_FAIL(st ? st : HYPRE_ERROR_GENERIC, ERROR_INVALID_PRECON,
                         "Legacy MGR F-solver setup failed");
      if (rec->parent_operator && rec->native_levels > 1)
      {
         MGRLegacyOp **cur = &rec->operators;
         while (*cur != rec->parent_operator) cur = &(*cur)->next;
         MGRLegacyOp *old = *cur;
         *cur             = old->next;
         free(old);
      }
      st                   = HYPRE_MGRSetup(parent, A, b, x);
      rec->parent_operator = work;
      if (!hypredrv_CommAllOk(comm, !st)) return st ? st : HYPRE_ERROR_GENERIC;
      MGRLegacyFRelaxDropOps(work->next);
      work->next = NULL;
      return 0;
   }
#endif
   return HYPRE_MGRSetup(parent, A, b, x);
}

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
#define MGR_FRLX_SWZ_ERR "MGR F-relaxation 'schwarz' is only supported at MGR level 0"
#else
#define MGR_FRLX_SWZ_ERR \
   "MGR F-relaxation 'schwarz' requires hypre >= 3.1.0 (develop >= 55)"
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
#define MGR_FRLX_ADS_ERR "MGR F-relaxation 'ads' is only supported at MGR level 0"
#else
#define MGR_FRLX_ADS_ERR "MGR F-relaxation 'ads' requires hypre >= 3.1.0 (develop >= 50)"
#endif

static bool
MGRFRelaxSelectMethod(const MGRComponent_args *cfg, MGRManagedMethod method,
                      int active_lvl, HYPRE_Int (**destroy_out)(HYPRE_Solver))
{
   static const struct
   {
      int         min_ok, level0_only;
      const char *err;
   } tbl[MGR_METHOD_COUNT] = {
      [MGR_METHOD_AMG]      = {1, !HYPRE_CHECK_MIN_VERSION(23100, 9),
                               "Managed AMG F-solvers above level 0 require hypre >= 2.31.0 "
                                    "(develop >= 9)"},
      [MGR_METHOD_ILU]      = {HYPRE_CHECK_MIN_VERSION(23200, 14), 0,
                               "Managed MGR F-relaxation 'ilu' requires hypre >= 2.32.0 "
                                    "(develop >= 14)"},
      [MGR_METHOD_SPDIRECT] = {HYPRE_CHECK_MIN_VERSION(23100, 9), 0,
                               "MGR F-relaxation 'spdirect' requires hypre >= 2.31.0 and "
                               "DSUPERLU"},
      [MGR_METHOD_FSAI]     = {HYPRE_CHECK_MIN_VERSION(23100, 9), 0,
                               "MGR F-relaxation 'fsai' requires hypre >= 2.31.0"},
      [MGR_METHOD_SCHWARZ]  = {HYPRE_CHECK_MIN_VERSION(30100, 55), 1, MGR_FRLX_SWZ_ERR},
      [MGR_METHOD_ADS]      = {HYPRE_CHECK_MIN_VERSION(30100, 50), 1, MGR_FRLX_ADS_ERR}};
   if ((unsigned)method >= (unsigned)MGR_METHOD_COUNT) return false;
   if (!tbl[method].min_ok || !g_mgr_methods[method].destroy ||
       (tbl[method].level0_only && active_lvl != 0))
   {
      hypredrv_ErrorMsgAdd("%s", tbl[method].err);
      return false;
   }
   *destroy_out =
      method == MGR_METHOD_SCHWARZ ? MGRAdapterDestroy : g_mgr_methods[method].destroy;
#if HYPRE_CHECK_MIN_VERSION(30100, 0)
   if (method == MGR_METHOD_AMG && cfg->symmetric_diagonal_scaling)
      *destroy_out = hypredrv_MGRFRelaxEquilWrapperDestroy;
#else
   (void)cfg;
#endif
   return true;
}
#undef MGR_FRLX_SWZ_ERR
#undef MGR_FRLX_ADS_ERR

static void
MGRFRelaxInstall(HYPRE_Solver precon, const MGRComponent_args *cfg, HYPRE_Solver frelax,
                 int active_lvl)
{
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   if (cfg->type == MGR_SOLVER_TYPE_SCHWARZ)
   {
      hypredrv_MGRSetFSolverAtLevel(precon, frelax, active_lvl,
                                    MGR_FRLX_TYPE_CUSTOM_SOLVER_CB, MGRAdapterParSolve,
                                    MGRAdapterParSetup);
      return;
   }
#endif
#if HYPRE_CHECK_MIN_VERSION(23100, 9)
   hypredrv_MGRSetFSolverAtLevel(precon, frelax, active_lvl, cfg->type, NULL, NULL);
#else
   if (cfg->type == 2)
   {
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
      HYPRE_Int methods[MAX_MGR_LEVELS - 1] = {2};
      HYPRE_MGRSetLevelFRelaxMethod(precon, methods);
#endif
      HYPRE_MGRSetFSolver(precon, HYPRE_BoomerAMGSolve, HYPRE_BoomerAMGSetup, frelax);
   }
   (void)active_lvl;
#endif
}

static HYPRE_Solver
MGRFRelaxCreateCandidate(MGR_args *args, MGRComponent_args *cfg, MGRManagedMethod method,
                         const StackIntArray *f_dofs)
{
   HYPRE_Solver solver = NULL;
   if (method == MGR_METHOD_AMG)
   {
      hypredrv_AMGSetProjectedRBMs(&cfg->amg, args->vec_nn, args->dofmap,
                                   args->rbm_input_generation, f_dofs->data,
                                   f_dofs->size);
      if (hypredrv_ErrorCodeActive()) return NULL;
      hypredrv_AMGCreate(&cfg->amg, &solver);
      if (solver && cfg->symmetric_diagonal_scaling)
      {
#if HYPRE_CHECK_MIN_VERSION(30100, 0)
         solver = hypredrv_MGRFRelaxEquilWrapperCreate(args->comm, solver);
#else
         hypredrv_AMGDestroy(solver);
         return MGR_FAIL(NULL, ERROR_INVALID_PRECON,
                         "MGR symmetric_diagonal_scaling requires hypre >= 3.1.0");
#endif
      }
      return solver;
   }
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   if (method == MGR_METHOD_SCHWARZ)
   {
      MGRSolverAdapter *a =
         (MGRSolverAdapter *)hypredrv_Calloc(1, sizeof(*a), "MGR Schwarz wrapper");
      if (!a) return NULL;
      HYPRE_Solver inner = NULL;
      hypredrv_SchwarzCreate(&cfg->schwarz, &inner);
      if (!inner && !hypredrv_ErrorCodeActive())
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "Failed to create MGR Schwarz F-solver");
      MGRAdapterRegister(a, MGR_ADAPTER_SCHWARZ_FRLX, &g_mgr_methods[MGR_METHOD_SCHWARZ],
                         NULL, inner);
      return (HYPRE_Solver)a;
   }
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
   if (method == MGR_METHOD_ADS) return hypredrv_MGRADSWrapperCreate(args, &cfg->ads);
#endif
   hypredrv_MGRMethodCreate(method, cfg, &solver, false);
#ifdef HYPRE_USING_DSUPERLU
   if (method == MGR_METHOD_SPDIRECT && !solver)
      hypredrv_ErrorFail(
         ERROR_INVALID_PRECON,
         "MGR F-relaxation 'spdirect' unavailable: direct solver creation failed");
#endif
   return solver;
}

static void
MGRFRelaxValidateScaling(const MGRComponent_args *cfg, HYPRE_IJVector vec_nn,
                         HYPRE_Precision precision)
{
#if !HYPRE_CHECK_MIN_VERSION(30100, 0)
   (void)vec_nn;
#endif
   if (cfg && cfg->symmetric_diagonal_scaling)
   {
      /* The scaling wrapper reads and writes the F-block operands as HYPRE_Complex. */
      if (precision != HYPRE_OBJECT_PRECISION)
         hypredrv_ErrorFail(
            ERROR_INVALID_PRECON,
            "MGR symmetric_diagonal_scaling is not supported when the MGR "
            "precision differs from the linear system's");
#if !HYPRE_CHECK_MIN_VERSION(30100, 0)
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "MGR symmetric_diagonal_scaling requires hypre >= 3.1.0");
#else
      if (cfg->symmetric_diagonal_scaling != 1 || cfg->type != 2 || cfg->use_krylov ||
          cfg->reuse.present || vec_nn)
         hypredrv_ErrorFail(
            ERROR_INVALID_PRECON,
            "MGR symmetric_diagonal_scaling currently requires a managed AMG F-solver "
            "without nested solver, component reuse, or projected RBMs");
#endif
   }
}

static bool
MGRFRelaxValidateAttach(MGR_args *args, int active_lvl, int refresh, int orig,
                        MGRManagedMethod *method_out,
                        HYPRE_Int (**destroy_out)(HYPRE_Solver), int *kind_out,
                        int *create_out)
{
   MGRComponent_args *cfg  = orig >= 0 ? &args->level[orig].f_relaxation : NULL;
   MGRFRelaxSlotMeta *meta = orig >= 0 ? &args->frelax_meta[orig] : NULL;
   MGRManagedMethod   method =
      cfg ? hypredrv_MGRResolveMethod(MGR_COMPONENT_FRELAX, cfg->type) : MGR_METHOD_NONE;
   bool supported =
      (bool)(cfg && MGRFRelaxSelectMethod(cfg, method, active_lvl, destroy_out));

   if (!supported)
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "Unsupported managed MGR F-solver at active level %d",
                         active_lvl);
   MGRFRelaxValidateScaling(cfg, args->vec_nn, args->precision);
   if (hypredrv_MGRHypreErrorOutstanding())
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "Cannot replace MGR F-solver with an outstanding hypre error");
   if (refresh && meta && meta->destroy && cfg &&
       (meta->kind / 2 != cfg->type || meta->active_level != active_lvl))
      hypredrv_ErrorFail(
         ERROR_INVALID_PRECON,
         "Changing the MGR F-solver method or level requires a new parent hierarchy");

   int  kind   = (supported && cfg)
                    ? (2 * (int)cfg->type) + (int)(cfg->symmetric_diagonal_scaling != 0)
                    : 0;
   bool cached = (bool)(meta && meta->destroy &&
                        meta->bound_solver == args->frelax[orig] && meta->kind == kind);
   *method_out = method;
   *kind_out   = kind;
   return hypredrv_MGRAdmitCollective(
      args->comm, refresh || !cached, kind, cfg ? active_lvl : 0, create_out,
      "MGR F-solver admission failed or registrations differ between ranks");
}

int
hypredrv_MGRFRelaxAttach(MGR_args *args, HYPRE_Solver parent, int active_lvl, int refresh,
                         const Stats *stats, int next_ls_id)
{
   if (!args || !parent || args->comm == MPI_COMM_NULL)
      return MGR_FAIL(0, ERROR_INVALID_PRECON,
                      "MGR F-relaxation requires a parent hierarchy");
   int              orig              = MGRActiveToOrigLevel(args, active_lvl);
   MGRManagedMethod method            = MGR_METHOD_NONE;
   HYPRE_Int (*destroy)(HYPRE_Solver) = NULL;
   int kind = 0, create = 0;
   if (!MGRFRelaxValidateAttach(args, active_lvl, refresh, orig, &method, &destroy, &kind,
                                &create))
      return 0;

   MGRComponent_args   *cfg    = &args->level[orig].f_relaxation;
   const StackIntArray *f_dofs = &args->level[orig].f_dofs;
   MGRFRelaxSlotMeta   *meta   = &args->frelax_meta[orig];
   HYPRE_Solver         solver = args->frelax[orig];
   if (!create)
   {
      HYPREDRV_LOG_COMMF(2, MPI_COMM_WORLD, hypredrv_MGRLogObjectName(stats), next_ls_id,
                         "reusing cached MGR F-relax solver handle at level %d", orig);
      MGRFRelaxInstall(parent, cfg, solver, active_lvl);
      meta->active_level = active_lvl;
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
      MGRLegacyFRelax *r = MGRLegacyFRelaxFind(&args->frelax[orig]);
      if (r && r->parent != parent)
      {
         r->parent          = parent;
         r->parent_operator = NULL;
         r->native_levels   = args->num_active_levels;
      }
#endif
      return 1;
   }

#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
   MGRLegacyFRelax *prev = MGRLegacyFRelaxFind(&args->frelax[orig]);
   MGRLegacyFRelax *rec  = MGRLegacyFRelaxPrepare(args, parent, f_dofs, prev, refresh);
   if (!rec) return 0;
#endif
   solver = MGRFRelaxCreateCandidate(args, cfg, method, f_dofs);
   if (!hypredrv_MGRVerifyCandidate(args->comm, solver, destroy, "MGR F-solver"))
   {
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
      free(rec->f_markers);
      free(rec);
#endif
      return 0;
   }
   MGRFRelaxInstall(parent, cfg, solver, active_lvl);
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
   if (prev)
   {
      rec->operators  = prev->operators;
      prev->operators = NULL;
      if (prev->parent == parent)
      {
         rec->native_levels   = prev->native_levels;
         rec->parent_operator = prev->parent_operator;
      }
   }
#endif
   hypredrv_MGRFRelaxDestroySlot(args, orig, 0);
   *meta = (MGRFRelaxSlotMeta){solver, destroy, kind, active_lvl};
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
   rec->slot           = &args->frelax[orig];
   rec->solver         = solver;
   rec->next           = g_mgr_legacy_frelax;
   g_mgr_legacy_frelax = rec;
#endif
   args->frelax[orig] = solver;
   return 1;
}
