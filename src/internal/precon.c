/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/precon.h"
#include <stdio.h>
#include "HYPRE_parcsr_mv.h"
#include "_hypre_parcsr_ls.h"
#include "_hypre_parcsr_mv.h"
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
#include "HYPRE_parcsr_mv_mp.h"
#include "_hypre_parcsr_ls_mup.h"
#endif
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "internal/mgr_internal.h"
#include "internal/solver.h"
#include "internal/utils.h"
#include "logging.h"
#include "object.h"

typedef enum
{
   AUX_MAT_GRADIENT = 0,
   AUX_MAT_CURL,
   AUX_MAT_COARSE_SCHUR,
   AUX_MAT_PCD
} AuxMatTag;

typedef enum
{
   AUX_VEC_COORD = 0,
   AUX_VEC_NEAR_NULLSPACE,
   AUX_VEC_NULLSPACE
} AuxVecTag;

static bool
ParseAuxMatrixKey(const char *key, AuxMatTag *tag, int *index)
{
   if (!key) return false;
   if (!strcmp(key, "discrete_gradient"))
   {
      *tag   = AUX_MAT_GRADIENT;
      *index = 0;
      return true;
   }
   if (!strcmp(key, "discrete_curl"))
   {
      *tag   = AUX_MAT_CURL;
      *index = 0;
      return true;
   }
   if (!strcmp(key, "coarse_schur"))
   {
      *tag   = AUX_MAT_COARSE_SCHUR;
      *index = 0;
      return true;
   }
   if (!strncmp(key, "coarse_schur:", 13))
   {
      const char *p = key + 13;
      if (*p < '0' || *p > '9') return false;
      int level = 0;
      for (; *p; p++)
      {
         if (*p < '0' || *p > '9') return false;
         if (level > ((MAX_MGR_LEVELS - 1) / 10) + 1) return false;
         level = (level * 10) + (*p - '0');
      }
      if (level < 0 || level >= MAX_MGR_LEVELS - 1) return false;
      *tag   = AUX_MAT_COARSE_SCHUR;
      *index = level;
      return true;
   }
   static const char *const pcd_keys[3] = {"pcd_fp", "pcd_ap", "pcd_mp"};
   for (int i = 0; i < 3; i++)
      if (!strcmp(key, pcd_keys[i]))
      {
         *tag   = AUX_MAT_PCD;
         *index = i;
         return true;
      }
   return false;
}

static bool
ParseAuxVectorKey(const char *key, AuxVecTag *tag, int *index)
{
   if (!key) return false;
   static const char *const coord_keys[3] = {"coord_x", "coord_y", "coord_z"};
   for (int i = 0; i < 3; i++)
      if (!strcmp(key, coord_keys[i]))
      {
         *tag   = AUX_VEC_COORD;
         *index = i;
         return true;
      }
   if (!strcmp(key, "near_nullspace"))
   {
      *tag   = AUX_VEC_NEAR_NULLSPACE;
      *index = 0;
      return true;
   }
   if (!strcmp(key, "nullspace"))
   {
      *tag   = AUX_VEC_NULLSPACE;
      *index = 0;
      return true;
   }
   return false;
}

static uint32_t
OpStatusSync(MPI_Comm comm, uint32_t status)
{
   return hypredrv_CommStatusSync(comm, status | hypredrv_HypreConsumeErrors(comm),
                                  "Operator registration failed on another rank");
}

static void
OpInvalidate(hypredrv_t *hypredrv, bool changed, unsigned consumers)
{
   int local = changed ? 1 : 0, any = 0;
   MPI_Allreduce(&local, &any, 1, MPI_INT, MPI_MAX, hypredrv->comm);
   if (!any || !hypredrv->precon) return;
   const precon_args *args = hypredrv->precon->args;
   /* The ADS F-relaxation of MGR reads what the ADS preconditioner does. */
   bool relaxes_with_ads =
      (bool)(args->method == PRECON_MGR && hypredrv_MGRUsesADS(&args->mgr));
   if ((consumers & (1u << args->method)) ||
       (relaxes_with_ads && (consumers & (1u << PRECON_ADS))))
      hypredrv_ObjectDestroySolvers(hypredrv);
}

typedef struct
{
   hypredrv_MatrixSlot *slot;
   unsigned             consumers;
   const char          *label;
   const char          *mig_label;
   bool                 check_dup_schur;
} AuxMatSpec;

static AuxMatSpec
AuxMatrixSpec(hypredrv_t *hypredrv, AuxMatTag tag, int index)
{
   if (tag == AUX_MAT_GRADIENT)
      return (AuxMatSpec){&hypredrv->mat_G, (1u << PRECON_AMS) | (1u << PRECON_ADS),
                          "Discrete operator", "Discrete operator migration", false};
   if (tag == AUX_MAT_CURL)
      return (AuxMatSpec){&hypredrv->mat_C, (1u << PRECON_ADS), "Discrete operator",
                          "Discrete operator migration", false};
   if (tag == AUX_MAT_COARSE_SCHUR)
      return (AuxMatSpec){&hypredrv->mat_coarse_schur[index], (1u << PRECON_MGR),
                          "Coarse Schur operator", "Coarse Schur operator migration",
                          true};
   return (AuxMatSpec){&hypredrv->mat_pcd[index], 0u, "PCD operator",
                       "PCD operator migration", false};
}

static uint32_t
ValidateAuxMatrix(const hypredrv_t *hypredrv, const AuxMatSpec *spec, int index,
                  HYPRE_IJMatrix matrix)
{
   if (!matrix) return ERROR_NONE;
   uint32_t status = hypredrv_IJMatrixValidate(matrix, spec->label);
   for (int i = 0; !status && spec->check_dup_schur && i < MAX_MGR_LEVELS - 1; i++)
      if (i != index && matrix == hypredrv_MatrixSlotIJ(&hypredrv->mat_coarse_schur[i]))
         status |= hypredrv_ErrorFail(
            ERROR_INVALID_VAL,
            "A coarse Schur matrix cannot be registered at multiple MGR levels");
   return status;
}

uint32_t
hypredrv_PreconSetAuxMatrix(hypredrv_t *hypredrv, const char *key, HYPRE_IJMatrix matrix)
{
   AuxMatTag tag    = AUX_MAT_GRADIENT;
   int       index  = -1;
   bool      ok     = ParseAuxMatrixKey(key, &tag, &index);
   const int req[2] = {ok ? (int)tag : -1, ok ? index : -1};
   if (!hypredrv_CommIntsAgree(hypredrv->comm, req, 2) || !ok)
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Invalid or mismatched auxiliary matrix key '%s' (valid keys: "
         "discrete_gradient, discrete_curl, coarse_schur[:<0..%d>], pcd_fp, pcd_ap, "
         "pcd_mp)",
         key ? key : "(null)", MAX_MGR_LEVELS - 2);

   AuxMatSpec spec   = AuxMatrixSpec(hypredrv, tag, index);
   uint32_t   status = ValidateAuxMatrix(hypredrv, &spec, index, matrix);
   if ((status = OpStatusSync(hypredrv->comm, status)) != ERROR_NONE) return status;
   hypredrv_ObjectPrepareExecution(hypredrv, matrix, 1);
   status = hypredrv_RecordHypreError(spec.mig_label, HYPRE_GetError());
   if ((status = OpStatusSync(hypredrv->comm, status)) != ERROR_NONE) return status;

   if (tag != AUX_MAT_PCD)
      OpInvalidate(hypredrv, (bool)(hypredrv_MatrixSlotIJ(spec.slot) != matrix),
                   spec.consumers);
   hypredrv_ObjectReplaceIJMatrix(hypredrv, spec.slot, matrix,
                                  hypredrv_AttachmentIsOwned(hypredrv->lib_mode));
   /* PCD operators typically change with every nonlinear iteration, in place or not:
    * rather than comparing handles, each call makes an MGR-PCD preconditioner rerun
    * setup before the next apply. */
   if (tag == AUX_MAT_PCD)
   {
      HYPRE_Precon precon = hypredrv->precon;
      if (precon && precon->args->method == PRECON_MGR &&
          hypredrv_MGRUsesPCD(&precon->args->mgr))
         precon->operators_changed = 1;
   }
   return ERROR_NONE;
}

static uint32_t
SetCoordAuxVector(hypredrv_t *hypredrv, int index, HYPRE_IJVector vector)
{
   uint32_t status = ERROR_NONE;
   if (vector)
   {
      status = hypredrv_IJVectorValidate(vector, true, "Coordinates", NULL);
      for (int j = 0; !status && j < 3; j++)
         if (j != index && hypredrv_VectorSlotIJ(&hypredrv->vec_coord[j]) &&
             !hypredrv_IJVectorLayoutsMatch(
                vector, hypredrv_VectorSlotIJ(&hypredrv->vec_coord[j]), "Coordinates"))
            status = ERROR_INVALID_VAL;
   }
   if ((status = OpStatusSync(hypredrv->comm, status)) != ERROR_NONE) return status;
   hypredrv_ObjectPrepareExecution(hypredrv, vector, 0);
   status = hypredrv_RecordHypreError("Coordinate migration", HYPRE_GetError());
   if ((status = OpStatusSync(hypredrv->comm, status)) != ERROR_NONE) return status;
   OpInvalidate(hypredrv,
                (bool)(hypredrv_VectorSlotIJ(&hypredrv->vec_coord[index]) != vector),
                (1u << PRECON_AMS) | (1u << PRECON_ADS));
   const hypredrv_VectorUpdate upd =
      hypredrv_IJUpdate(&hypredrv->vec_coord[index], vector,
                        hypredrv_AttachmentIsOwned(hypredrv->lib_mode));
   hypredrv_ObjectInstallVectors(hypredrv, 1, &upd);
   return ERROR_NONE;
}

static uint32_t
SetNearNullSpaceAuxVector(hypredrv_t *hypredrv, HYPRE_IJVector vector)
{
   uint32_t status = vector
                        ? hypredrv_IJVectorValidate(vector, false, "Near nullspace", NULL)
                        : ERROR_NONE;
   if ((status = OpStatusSync(hypredrv->comm, status)) != ERROR_NONE) return status;
   hypredrv_ObjectPrepareExecution(hypredrv, vector, 0);
   status = hypredrv_RecordHypreError("Near nullspace migration", HYPRE_GetError());
   if ((status = OpStatusSync(hypredrv->comm, status)) != ERROR_NONE) return status;
   const hypredrv_VectorUpdate upd = hypredrv_IJUpdate(
      &hypredrv->vec_nn, vector, hypredrv_AttachmentIsOwned(hypredrv->lib_mode));
   hypredrv_ObjectInstallVectors(hypredrv, 1, &upd);
   if (hypredrv->iargs &&
       hypredrv_InputArgsActivePrecon(hypredrv->iargs)->method == PRECON_MGR)
      hypredrv_MGRSetNearNullSpace(&hypredrv_InputArgsActivePrecon(hypredrv->iargs)->mgr,
                                   hypredrv_VectorSlotIJ(&hypredrv->vec_nn));
   return ERROR_NONE;
}

uint32_t
hypredrv_PreconSetAuxVector(hypredrv_t *hypredrv, const char *key, HYPRE_IJVector vector)
{
   AuxVecTag tag    = AUX_VEC_COORD;
   int       index  = -1;
   bool      ok     = ParseAuxVectorKey(key, &tag, &index);
   const int req[2] = {ok ? (int)tag : -1, ok ? index : -1};
   if (!hypredrv_CommIntsAgree(hypredrv->comm, req, 2) || !ok)
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Invalid or mismatched auxiliary vector key '%s' (valid keys: coord_x, "
         "coord_y, coord_z, near_nullspace, nullspace)",
         key ? key : "(null)");

   if (tag == AUX_VEC_NULLSPACE)
      return hypredrv_LinearSystemSetNullSpaceFromVector(hypredrv, vector);
   if (tag == AUX_VEC_COORD) return SetCoordAuxVector(hypredrv, index, vector);
   return SetNearNullSpaceAuxVector(hypredrv, vector);
}

/* `args->amg.<field>` reads the stopping options and the precision of any ParCSR method:
 * they lead every arguments struct. */
#define LEADING_FIELDS_CHECK(_s)                                                 \
   _Static_assert(offsetof(_s, max_iter) == offsetof(AMG_args, max_iter) &&      \
                     offsetof(_s, tolerance) == offsetof(AMG_args, tolerance) && \
                     offsetof(_s, precision) == offsetof(AMG_args, precision),   \
                  "leading fields")
LEADING_FIELDS_CHECK(MGR_args);
LEADING_FIELDS_CHECK(ILU_args);
LEADING_FIELDS_CHECK(FSAI_args);
LEADING_FIELDS_CHECK(AMS_args);
LEADING_FIELDS_CHECK(ADS_args);
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
LEADING_FIELDS_CHECK(Schwarz_args);
#endif
#undef LEADING_FIELDS_CHECK

/* Struct/SStruct methods have no precision option. */
static HYPRE_Precision
PreconArgsPrecision(const precon_args *args)
{
   return (args->method == PRECON_NONE || hypredrv_PreconStructured(args->method, NULL))
             ? HYPRE_OBJECT_PRECISION
             : args->amg.precision;
}

#ifdef HYPREDRV_HAVE_MIXED_PRECISION
static bool
MatrixDiffers(HYPRE_Precon p, HYPRE_ParCSRMatrix A)
{
   return (bool)(A &&
                 hypre_ParCSRMatrixPrecision((hypre_ParCSRMatrix *)A) != p->precision);
}

static bool
VectorDiffers(HYPRE_Precon p, HYPRE_ParVector v)
{
   return (bool)(v && hypre_ParVectorPrecision((hypre_ParVector *)v) != p->precision);
}

/* Points `*v` at a copy at the preconditioner precision kept in `*slot`: copied into an
 * existing buffer, cloned otherwise. A matching vector is used as is. */
static bool
ConvertVector(HYPRE_Precon p, HYPRE_ParVector *v, HYPRE_ParVector *slot)
{
   if (!VectorDiffers(p, *v)) return true;
   if (!*slot)
   {
      *slot = HYPRE_ParVectorClone_mp(*v, p->precision);
   }
   else
   {
      HYPRE_Int errors = HYPRE_GetError();
      if (HYPRE_ParVectorCopy_mp(*v, *slot) & ~errors) return false;
   }
   *v = *slot;
   return *slot != NULL;
}

/* The setup copy serves the matrix it was built from. Any other one (hypre hands the
 * apply the system matrix, not the setup one, when a separate preconditioning matrix
 * is in use) gets its own copy until the next Krylov setup. */
static HYPRE_ParCSRMatrix
ApplyMatrix(HYPRE_Precon p, HYPRE_ParCSRMatrix A)
{
   PreconCopies *c = &p->copies;
   if (!MatrixDiffers(p, A)) return A;
   if (c->A && A == c->A_source) return c->A;
   if (A != c->apply_A_source)
   {
      hypredrv_PrecisionMatrixDestroy(&c->apply_A);
      c->apply_A        = hypredrv_PrecisionMatrixClone(p->comm, A, p->precision);
      c->apply_A_source = A;
   }
   return c->apply_A;
}

/* The setup copy is refreshed in place or retired, not dropped: hypre may read the one
 * of the previous setup until the next is done. */
static bool
ConvertSetupMatrix(HYPRE_Precon p, HYPRE_ParCSRMatrix *A)
{
   PreconCopies *c = &p->copies;
   if (!MatrixDiffers(p, *A))
   {
      hypredrv_PrecisionMatrixDestroy(&c->A);
      c->A_source = NULL;
      return true;
   }
   if (c->A && hypredrv_PrecisionMatrixRefresh(p->comm, *A, &c->A, &c->A_retired) ==
                  PRECISION_REFRESH_FAILED)
      return false;
   if (!c->A) c->A = hypredrv_PrecisionMatrixClone(p->comm, *A, p->precision);
   c->A_source = *A;
   *A          = c->A;
   return c->A != NULL;
}

/* Drops the copies sized and filled for the previous operator. */
static void
DropApplyCopies(PreconCopies *c)
{
   hypredrv_PrecisionMatrixDestroy(&c->apply_A);
   c->apply_A_source = NULL;
   hypredrv_PrecisionVectorDestroy(&c->b);
   hypredrv_PrecisionVectorDestroy(&c->x);
}

/* Collective, since hypre's setup and solve are: a rank that failed must not leave the
 * others inside them. */
static bool
AllConverted(HYPRE_Precon p, int ok)
{
   if (hypredrv_CommAllOk(p->comm, ok)) return true;
   hypredrv_ErrorFail(
      ERROR_INVALID_PRECON,
      "Failed to convert the operands of the preconditioner to its precision");
   return false;
}

/* Brings the converted operators up to date with the entries of A and of the MGR coarse
 * matrices before a reused or standalone application, as the matching-precision path
 * hands hypre the live matrices. Collective. */
static bool
SyncOperatorCopies(HYPRE_Precon p, HYPRE_ParCSRMatrix A)
{
   PreconCopies *c = &p->copies;
   DropApplyCopies(c);
   if (p->args->method == PRECON_MGR &&
       !hypredrv_MGRRefreshCoarseSchurCopies(&p->args->mgr))
      return false;
   if (!c->A) return true;
   /* A new matrix can get the address of a freed one, on some ranks only: agree on
    * whether this is the setup matrix, and stop trusting the address once it is not. */
   if (!hypredrv_CommAllOk(p->comm, A == c->A_source))
   {
      c->A_source = NULL;
      return true;
   }
   PrecisionRefresh r = hypredrv_PrecisionMatrixRefresh(p->comm, A, &c->A, &c->A_retired);
   if (r == PRECISION_REFRESH_FAILED)
   {
      hypredrv_ErrorFail(
         ERROR_INVALID_PRECON,
         "Failed to convert the matrix of the preconditioner to its precision");
      return false;
   }
   HYPREDRV_LOG_COMMF(3, p->comm, NULL, 0, "preconditioner: converted matrix %s",
                      r == PRECISION_REFRESH_REBUILT ? "rebuilt (new sparsity)"
                                                     : "refreshed in place");
   return true;
}
#endif

static void
PreconCopiesDestroy(PreconCopies *c)
{
   HYPRE_ParCSRMatrix *mats[] = {&c->A, &c->A_retired, &c->apply_A, &c->G, &c->C};
   HYPRE_ParVector    *vecs[] = {&c->coord[0], &c->coord[1], &c->coord[2], &c->b,
                                 &c->x,        &c->setup_b,  &c->setup_x};
   for (size_t i = 0; i < sizeof(mats) / sizeof(mats[0]); i++)
      hypredrv_PrecisionMatrixDestroy(mats[i]);
   for (size_t i = 0; i < sizeof(vecs) / sizeof(vecs[0]); i++)
      hypredrv_PrecisionVectorDestroy(vecs[i]);
}

typedef HYPRE_Int (*PreconParFn)(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector,
                                 HYPRE_ParVector);

typedef struct PreconOps_struct
{
   const char *name;
   PreconParFn setup, solve;
   HYPRE_Int (*destroy)(HYPRE_Solver);
   const FieldSchema *schema;
   /* As a solver: the tolerance of the live object (none: not a relative test), and
    * its iteration count (none: the method cannot be a solver). */
   HYPRE_Int (*set_tol)(HYPRE_Solver, hypredrv_RealArg);
   HYPRE_Int (*iterations)(HYPRE_Solver, HYPRE_Int *);
} PreconOps;

#if HYPRE_CHECK_MIN_VERSION(22500, 0)
/* hypre has no public form of these two, and a mixed-precision build lays out the FSAI
 * data per precision: call the variant of the active one. */
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
#define FSAI_ACTIVE(_fn, ...)                                                           \
   (hypredrv_PrecisionActive() == HYPRE_REAL_SINGLE       ? _fn##_flt(__VA_ARGS__)      \
    : hypredrv_PrecisionActive() == HYPRE_REAL_LONGDOUBLE ? _fn##_long_dbl(__VA_ARGS__) \
                                                          : _fn##_dbl(__VA_ARGS__))
#else
#define FSAI_ACTIVE(_fn, ...) _fn(__VA_ARGS__)
#endif

static HYPRE_Int
FSAIIterations(HYPRE_Solver s, HYPRE_Int *n)
{
   return FSAI_ACTIVE(hypre_FSAIGetNumIterations, (void *)s, n);
}
#endif

static const PreconOps precon_ops[] = {
   [PRECON_BOOMERAMG] = {"boomeramg", HYPRE_BoomerAMGSetup, HYPRE_BoomerAMGSolve,
                         hypredrv_AMGDestroy, &hypredrv_AMGSchema, HYPRE_BoomerAMGSetTol,
                         HYPRE_BoomerAMGGetNumIterations},
   [PRECON_MGR]  = {"mgr", hypredrv_MGRSetup, HYPRE_MGRSolve, NULL, &hypredrv_MGRSchema,
                    HYPRE_MGRSetTol, HYPRE_MGRGetNumIterations},
   [PRECON_ILU]  = {"ilu", HYPRE_ILUSetup, HYPRE_ILUSolve, HYPRE_ILUDestroy,
                    &hypredrv_ILUSchema, HYPRE_ILUSetTol, HYPRE_ILUGetNumIterations},
   [PRECON_FSAI] = {"fsai",
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
                    HYPRE_FSAISetup, HYPRE_FSAISolve, HYPRE_FSAIDestroy,
                    &hypredrv_FSAISchema, NULL, FSAIIterations},
#else
                    NULL, NULL, NULL, &hypredrv_FSAISchema, NULL, NULL},
#endif
   [PRECON_AMS] = {"ams", HYPRE_AMSSetup, HYPRE_AMSSolve, HYPRE_AMSDestroy,
                   &hypredrv_AMSSchema, HYPRE_AMSSetTol, HYPRE_AMSGetNumIterations},
   [PRECON_ADS] = {"ads", HYPRE_ADSSetup, HYPRE_ADSSolve, HYPRE_ADSDestroy,
                   &hypredrv_ADSSchema, HYPRE_ADSSetTol, HYPRE_ADSGetNumIterations},
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   [PRECON_SCHWARZ] = {"schwarz", HYPRE_SchwarzSetup, HYPRE_SchwarzSolve,
                       HYPRE_SchwarzDestroy, &hypredrv_SchwarzSchema, HYPRE_SchwarzSetTol,
                       HYPRE_SchwarzGetNumIterations},
#endif
   /* Struct/SStruct methods dispatch through hypredrv_Structured*. */
   [PRECON_PFMG]    = {.name = "pfmg", .schema = &hypredrv_PFMGSchema},
   [PRECON_SMG]     = {.name = "smg", .schema = &hypredrv_SMGSchema},
   [PRECON_SYSPFMG] = {.name = "syspfmg", .schema = &hypredrv_SysPFMGSchema},
   [PRECON_SPLIT]   = {.name = "split", .schema = &hypredrv_SplitSchema},
   [PRECON_SSAMG]   = {.name = "ssamg", .schema = &hypredrv_SSAMGSchema},
   [PRECON_NONE]    = {.name = "none"}};

static const PreconOps *
PreconOpsLookup(precon_t method)
{
   return ((unsigned)method < (unsigned)(sizeof(precon_ops) / sizeof(precon_ops[0])))
             ? &precon_ops[method]
             : NULL;
}

static bool
MGRNodeHasReuse(const MGR_args *args, void *ctx)
{
   (void)ctx;
   if (args->coarsest_level.reuse.present ||
       (hypredrv_MGRUsesPCD(args) && args->coarsest_level.pcd.reuse_ap))
      return true;
   for (int i = 0, fine = hypredrv_MGRNumFineLevels(args); i < fine; i++)
      if (args->level[i].f_relaxation.reuse.present ||
          args->level[i].g_relaxation.reuse.present)
         return true;
   return false;
}

typedef struct
{
   char  *reason;
   size_t rsz;
} MGRDeviceCheckCtx;

#define DEV_FAIL(...) (hypredrv_FormatReason(ctx->reason, ctx->rsz, __VA_ARGS__), true)

static bool
MGRNodeLacksDeviceSupport(const MGR_args *args, void *ctx_v)
{
   MGRDeviceCheckCtx *ctx = (MGRDeviceCheckCtx *)ctx_v;
   if (args->interp_sweeps > 0)
      return DEV_FAIL("MGR P2 interpolation refinement is currently CPU-only");
   if (hypredrv_MGRUsesADS(args))
      return DEV_FAIL("MGR ADS F-relaxation is currently CPU-only");
   for (int l = 0, fine = hypredrv_MGRNumFineLevels(args); l < fine; l++)
   {
      const MGRlvl_args  *lv = &args->level[l];
      const MGRfrlx_args *fr = &lv->f_relaxation;
      if (lv->matched_f_backsolve)
         return DEV_FAIL("MGR level %d matched %s is currently CPU-only", l,
                         lv->matched_f_backsolve == 2 ? "Schur GMRES(1)" : "F backsolve");
      if (lv->matched_q)
         return DEV_FAIL("MGR level %d matched %s Q is currently CPU-only", l,
                         lv->matched_q == 2 ? "adaptive FSAI" : "sparse");
      if (fr->symmetric_diagonal_scaling)
         return DEV_FAIL("MGR level %d symmetric diagonal F-solver scaling is CPU-only",
                         l);
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      if (fr->type == MGR_SOLVER_TYPE_SCHWARZ ||
          lv->g_relaxation.type == MGR_SOLVER_TYPE_SCHWARZ)
         return DEV_FAIL("MGR level %d Schwarz %s is not ported to GPUs", l,
                         fr->type == MGR_SOLVER_TYPE_SCHWARZ ? "F-relaxation"
                                                             : "global relaxation");
#endif
   }
   return false;
}
#undef DEV_FAIL

StrIntMapArray
hypredrv_PreconGetValidTypeIntMap(void)
{
   static const StrIntMap map[] = {
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      {"schwarz", (int)PRECON_SCHWARZ},
#endif
      {"none", (int)PRECON_NONE},        {"amg", (int)PRECON_BOOMERAMG},
      {"jacobi", (int)PRECON_BOOMERAMG}, {"gauss-seidel", (int)PRECON_BOOMERAMG},
      {"mgr", (int)PRECON_MGR},          {"ilu", (int)PRECON_ILU},
      {"fsai", (int)PRECON_FSAI},        {"ams", (int)PRECON_AMS},
      {"ads", (int)PRECON_ADS},          {"pfmg", (int)PRECON_PFMG},
      {"smg", (int)PRECON_SMG},          {"syspfmg", (int)PRECON_SYSPFMG},
      {"split", (int)PRECON_SPLIT},      {"ssamg", (int)PRECON_SSAMG}};
   return STR_INT_MAP_ARRAY_CREATE(map);
}

StrArray
hypredrv_PreconGetValidKeys(void)
{
   static const char *keys[] = {"amg",     "mgr", "ilu",     "fsai",  "ams",   "ads",
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
                                "schwarz",
#endif
                                "pfmg",    "smg", "syspfmg", "split", "ssamg", "reuse"};
   return STR_ARRAY_CREATE(keys);
}

void
hypredrv_PreconArgsSetDefaultsForMethod(precon_t method, precon_args *args)
{
   if (!args) return;
   args->method         = method;
   const PreconOps *ops = PreconOpsLookup(method);
   if (ops && ops->schema) hypredrv_FieldDefaults(ops->schema, &args->amg);
   if (hypredrv_PreconStructured(method, NULL))
      hypredrv_StructuredArgsSetPreconRole(&args->structured);
}

/* The typed body of a method, over defaults already set. */
static void
PreconParseBody(precon_t method, precon_args *args, YAMLnode *body)
{
   if (strcmp(body->key, "-") != 0 &&
       !hypredrv_StrArrayEntryExists(hypredrv_PreconGetValidKeys(), body->key))
   {
      body->avail_keys = hypredrv_PreconGetValidKeys();
      YAML_NODE_SET_INVALID_KEY(body);
      return;
   }
   YAML_NODE_SET_VALID(body);
   if (method == PRECON_MGR && body->val[0])
   {
      YAML_NODE_SET_VALID_IF_NO_VAL(body);
      return;
   }
   if (body->children || body->val[0])
      hypredrv_FieldParse(PreconOpsLookup(method)->schema, &args->amg, body, NULL);
}

void
hypredrv_PreconSetMethodArgs(precon_t method, precon_args *args, YAMLnode *body)
{
   if (!PreconOpsLookup(method) || method == PRECON_NONE || !args || !body)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Invalid preconditioner method arguments");
      return;
   }
   hypredrv_PreconArgsSetDefaultsForMethod(method, args);
   PreconParseBody(method, args, body);
}

bool
hypredrv_PreconRunsAsSolver(precon_t method)
{
   const PreconOps *ops = PreconOpsLookup(method);
   return (bool)(ops && ops->iterations);
}

/* A method as the solver: the defaults of its name, a solver's stopping options, then
 * the typed body (NULL for the scalar form). */
void
hypredrv_PreconArgsSetSolver(precon_t method, const char *name, precon_args *args,
                             YAMLnode *body)
{
   hypredrv_PreconArgsSetDefaultsForName(method, name, args);
   args->amg.max_iter  = 100;
   args->amg.tolerance = 1.0e-6;
   if (body && !hypredrv_StrArrayEntryExists(hypredrv_PreconGetValidKeys(), name))
   {
      YAML_NODE_SET_INVALID_KEY(body);
      hypredrv_ErrorFail(ERROR_INVALID_KEY,
                         "'%s' takes no options: write 'solver: %s', or set the options "
                         "of 'amg'",
                         name, name);
      return;
   }
   if (body && hypredrv_YAMLnodeSequenceSize(body) > 0)
   {
      YAML_NODE_SET_VALID(body);
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "solver.%s expects a mapping of options, not a list", name);
      return;
   }
   if (body) PreconParseBody(method, args, body);
   if (hypredrv_ErrorCodeActive()) return;
   if (args->amg.max_iter < 1)
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "solver.%s.max_iter must be positive", name);
   if (!(args->amg.tolerance >= 0.0 && args->amg.tolerance < 1.0))
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "solver.%s.tolerance must be in [0, 1)",
                         name);
}

/* The stored tolerance, used when the method is created, and the live object's. */
void
hypredrv_PreconSetTolerance(HYPRE_Precon precon, HYPRE_Real tolerance)
{
   if (!precon) return;
   precon->args->amg.tolerance = tolerance;
   if (!precon->main || !precon->ops->set_tol) return;
   HYPRE_Precision previous = hypredrv_PrecisionPush(precon->precision);
   precon->ops->set_tol(precon->main, tolerance);
   hypredrv_PrecisionPop(previous);
}

/* FSAI counts iterations only with logging, and its tolerance test is not relative:
 * as a solver it runs max_iter iterations and the verified residual decides. */
void
hypredrv_PreconPrepareSolver(HYPRE_Precon precon)
{
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
   if (precon->main && precon->args->method == PRECON_FSAI)
   {
      HYPRE_Precision previous = hypredrv_PrecisionPush(precon->precision);
      FSAI_ACTIVE(hypre_FSAISetLogging, precon->main, 2);
      HYPRE_FSAISetTolerance(precon->main, 0.0);
      hypredrv_PrecisionPop(previous);
   }
#else
   (void)precon;
#endif
}

HYPRE_Int
hypredrv_PreconGetNumIterations(HYPRE_Precon precon, HYPRE_Int *iterations)
{
   *iterations = 0;
   if (!precon->main) return 0;
   /* MGR without reduction levels may apply its coarsest solver once, bypassing hypre. */
   if (precon->args->method != PRECON_MGR ||
       !hypredrv_MGRSolveBypassesHypre(&precon->args->mgr))
   {
      HYPRE_Precision previous = hypredrv_PrecisionPush(precon->precision);
      HYPRE_Int       ierr     = precon->ops->iterations(precon->main, iterations);
      hypredrv_PrecisionPop(previous);
      return ierr;
   }
   *iterations = precon->setup_called;
   return 0;
}

bool
hypredrv_PreconSetArgsFromYAML(precon_args *args, YAMLnode *node)
{
   *args                = (precon_args){.method = PRECON_NONE};
   StrIntMapArray types = hypredrv_PreconGetValidTypeIntMap();
   int            sel   = -1;
   YAML_NODE_SET_VALID(node);
   if (node->val[0])
   {
      if (!hypredrv_StrIntMapArrayLookup(types, node->val, &sel))
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL, "Unknown nested preconditioner type: '%s'",
                            node->val);
         node->avail_vals = types;
         YAML_NODE_SET_INVALID_VAL(node);
         return false;
      }
      hypredrv_PreconArgsSetDefaultsForName((precon_t)sel, node->val, args);
   }
   else
   {
      YAMLnode *body = node->children;
      if (!body || body->next)
      {
         if (!body)
         {
            hypredrv_ErrorFail(ERROR_MISSING_PRECON,
                               "Nested preconditioner type is missing");
         }
         else
         {
            hypredrv_ErrorCodeSet(ERROR_EXTRA_KEY);
            hypredrv_ErrorMsgAddExtraKey(body->next->key);
         }
         YAML_NODE_SET_INVALID_KEY(body ? body->next : node);
         return false;
      }
      if (!hypredrv_StrIntMapArrayLookup(types, body->key, &sel))
      {
         hypredrv_ErrorFail(ERROR_INVALID_KEY, "Unknown nested preconditioner type: '%s'",
                            body->key);
         YAML_NODE_SET_INVALID_KEY(body);
         return false;
      }
      hypredrv_PreconSetMethodArgs((precon_t)sel, args, body);
   }
   hypredrv_YAMLnodeValidate(node);
   if (hypredrv_ErrorCodeActive())
   {
      hypredrv_PreconArgsDestroyOwnedConfig(args);
      return false;
   }
   return true;
}

void
hypredrv_PreconArgsSetDefaultsForName(precon_t method, const char *name,
                                      precon_args *args)
{
   hypredrv_PreconArgsSetDefaultsForMethod(method, args);
   if (!args || !name || method != PRECON_BOOMERAMG) return;
   HYPRE_Int rtype = -1;
#ifdef HYPRE_USING_GPU
   if (!strcmp(name, "jacobi")) rtype = 7; /* through the matvec: runs on the device */
#else
   if (!strcmp(name, "jacobi")) rtype = 0;
#endif
   else if (!strcmp(name, "gauss-seidel")) rtype = 3;
   if (rtype < 0) return;
   args->amg.coarsening.max_levels     = 1;
   args->amg.relaxation.type           = args->amg.relaxation.down_type =
      args->amg.relaxation.coarse_type = rtype;
   args->amg.relaxation.down_sweeps = args->amg.relaxation.coarse_sweeps = 1;
   args->amg.relaxation.up_sweeps                                        = 0;
}

void
hypredrv_PreconArgsDestroyOwnedConfig(precon_args *args)
{
   if (args && args->method == PRECON_MGR)
      hypredrv_MGRDestroyNestedSolverArgs(&args->mgr);
}

void
hypredrv_PreconArgsDestroyRuntimeState(precon_args *args)
{
   if (!args) return;
   if (args->method == PRECON_BOOMERAMG)
   {
      hypredrv_AMGDestroyRBMs(&args->amg);
   }
   else if (args->method == PRECON_MGR)
   {
      hypredrv_MGRDestroy(&args->mgr, NULL, 0);
      hypredrv_MGRForgetCachedSolvers(&args->mgr);
   }
}

#ifdef HYPREDRV_HAVE_MIXED_PRECISION
static bool
ConvertAuxMatrix(HYPRE_Precon p, HYPRE_ParCSRMatrix *A, HYPRE_ParCSRMatrix *slot)
{
   if (!MatrixDiffers(p, *A)) return true;
   hypredrv_PrecisionMatrixDestroy(slot); /* of an AMS/ADS object created before */
   *slot = hypredrv_PrecisionMatrixClone(p->comm, *A, p->precision);
   *A    = *slot;
   return *slot != NULL;
}

static bool
ConvertAuxOperators(HYPRE_Precon p, HYPRE_ParCSRMatrix *G, HYPRE_ParCSRMatrix *C,
                    HYPRE_ParVector xyz[3])
{
   bool ok = (bool)(ConvertAuxMatrix(p, G, &p->copies.G) &&
                    ConvertAuxMatrix(p, C, &p->copies.C));
   for (int i = 0; ok && i < 3; i++) ok = ConvertVector(p, &xyz[i], &p->copies.coord[i]);
   if (!hypredrv_CommAllOk(p->comm, (int)ok))
   {
      hypredrv_ErrorFail(ERROR_ALLOCATION,
                         "Failed to convert the %s auxiliary operators to the "
                         "preconditioner precision",
                         p->args->method == PRECON_AMS ? "AMS" : "ADS");
      return false;
   }
   return true;
}
#endif

/* The ADS F-relaxation of MGR reads the same operators at every setup. */
static bool
PreconAttachMGRAux(HYPRE_Precon p)
{
   const PreconOperators *ops = &p->operators;
   HYPRE_ParCSRMatrix     G = NULL, C = NULL;
   HYPRE_ParVector        xyz[3] = {NULL, NULL, NULL};
   if (hypredrv_MGRUsesADS(&p->args->mgr))
   {
      G = hypredrv_IJMatrixParCSR(ops->G);
      C = hypredrv_IJMatrixParCSR(ops->C);
      for (int i = 0; i < 3; i++) xyz[i] = hypredrv_IJVectorParVector(ops->coord[i]);
      bool have_ops = (bool)(G && C && xyz[0] && xyz[1] && xyz[2]);
      if (!hypredrv_CommAllOk(p->comm, (int)have_ops))
      {
         hypredrv_ErrorFail(
            ERROR_INVALID_PRECON,
            "MGR F-relaxation 'ads' requires discrete gradient, discrete curl, "
            "and three coordinate vectors");
         return false;
      }
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
      if (!ConvertAuxOperators(p, &G, &C, xyz)) return false;
#endif
   }
   hypredrv_MGRSetAuxOperators(&p->args->mgr, G, C, xyz);
   return true;
}

/* AMS/ADS read the discrete gradient/curl and coordinates during setup. Given at
 * another precision than the solver's they degrade convergence badly (measured 7 -> 105
 * PCG iterations for AMS, 8 -> 148 for ADS on the maxwell/graddiv examples), so they
 * are converted. Returns 1 when every operator the method needs is present; absent
 * native objects are reported by setup validation. */
static int
PreconAttachOperators(HYPRE_Precon p, const PreconOperators *ops)
{
   bool               ads    = p->args->method == PRECON_ADS;
   HYPRE_ParCSRMatrix G      = ops ? hypredrv_IJMatrixParCSR(ops->G) : NULL;
   HYPRE_ParCSRMatrix C      = (ops && ads) ? hypredrv_IJMatrixParCSR(ops->C) : NULL;
   HYPRE_ParVector    xyz[3] = {NULL, NULL, NULL};
   for (int i = 0; ops && i < 3; i++) xyz[i] = hypredrv_IJVectorParVector(ops->coord[i]);
   bool coords   = (bool)(xyz[0] && xyz[1] && xyz[2]);
   bool complete = (bool)(G && coords && (!ads || C));
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   if (hypredrv_CommAllOk(p->comm, (int)complete) && !ConvertAuxOperators(p, &G, &C, xyz))
      return 0;
#endif
   if (!ops) return 0;
   if (G) (ads ? HYPRE_ADSSetDiscreteGradient : HYPRE_AMSSetDiscreteGradient)(p->main, G);
   if (C) HYPRE_ADSSetDiscreteCurl(p->main, C);
   if (coords)
      (ads ? HYPRE_ADSSetCoordinateVectors
           : HYPRE_AMSSetCoordinateVectors)(p->main, xyz[0], xyz[1], xyz[2]);
   return (int)complete;
}

static void
PreconCreateMain(HYPRE_Precon precon, IntArray *dofmap, HYPRE_IJVector vec_nn,
                 const Stats *stats, int next_ls_id, const PreconOperators *ops)
{
   precon_args              *args       = precon->args;
   hypredrv_StructuredMethod structured = STRUCTURED_PFMG;
   if (hypredrv_PreconStructured(args->method, &structured))
      hypredrv_StructuredCreate(structured, precon->comm, &args->structured, false,
                                &precon->main);
   switch (args->method)
   {
      case PRECON_BOOMERAMG:
         if (args->amg.interp_vec_variant != 1) hypredrv_AMGSetRBMs(&args->amg, vec_nn);
         hypredrv_AMGCreate(&args->amg, &precon->main);
         break;
      case PRECON_MGR:
         hypredrv_MGRSetDofmap(&args->mgr, dofmap);
         hypredrv_MGRSetNearNullSpace(&args->mgr, vec_nn);
         hypredrv_MGRSetCoarseSchur(&args->mgr, ops ? ops->coarse_schur : NULL);
         hypredrv_MGRSetPCDOperators(&args->mgr, ops ? ops->pcd : NULL);
         if (PreconAttachMGRAux(precon))
            hypredrv_MGRCreate(precon->comm, &args->mgr, &precon->main, stats,
                               next_ls_id);
         break;
      case PRECON_ILU:
         hypredrv_ILUCreate(&args->ilu, &precon->main);
         break;
      case PRECON_FSAI:
         hypredrv_FSAICreate(&args->fsai, &precon->main);
         break;
      case PRECON_AMS:
         hypredrv_AMSCreate(&args->ams, &precon->main);
         if (precon->main) precon->operators_ok = PreconAttachOperators(precon, ops);
         break;
      case PRECON_ADS:
         hypredrv_ADSCreate(&args->ads, &precon->main);
         if (precon->main) precon->operators_ok = PreconAttachOperators(precon, ops);
         break;
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      case PRECON_SCHWARZ:
         hypredrv_SchwarzCreate(&args->schwarz, &precon->main);
         break;
#endif
      case PRECON_NONE:
      default: /* Struct/SStruct methods, created before the switch */
         break;
   }
}

void
hypredrv_PreconCreate(MPI_Comm comm, precon_args *args, IntArray *dofmap,
                      HYPRE_IJVector vec_nn, HYPRE_Precon *precon_ptr, const Stats *stats,
                      int next_ls_id, const PreconOperators *ops)
{
   if (!precon_ptr || !args)
   {
      if (precon_ptr) *precon_ptr = NULL;
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         precon_ptr
                            ? "Preconditioner creation requires method arguments"
                            : "Preconditioner creation requires an output pointer");
      return;
   }
   *precon_ptr           = NULL;
   const PreconOps *mops = PreconOpsLookup(args->method);
   if (!mops || (args->method != PRECON_NONE && !mops->setup &&
                 !hypredrv_PreconStructured(args->method, NULL)))
   {
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         mops ? "FSAI requires hypre >= 2.25.0"
                              : "Invalid preconditioner method (%d)",
                         (int)args->method);
      return;
   }
   if (args->method == PRECON_MGR &&
       !hypredrv_MGRWalkTree(&args->mgr, MGRNodeHasReuse, NULL))
      hypredrv_PreconArgsDestroyRuntimeState(args);

   HYPRE_Precon precon = (HYPRE_Precon)hypredrv_Malloc(sizeof(*precon), "preconditioner");
   if (!hypredrv_CommAllOk(comm, precon != NULL))
   {
      if (precon) hypredrv_AllocationFailure("Failed to allocate preconditioner");
      free(precon);
      return;
   }
   *precon = (hypre_Precon){.comm         = comm,
                            .ops          = mops,
                            .operators_ok = 1,
                            .precision    = PreconArgsPrecision(args),
                            .args         = args};
   if (ops) precon->operators = *ops;
   HYPRE_Precision previous = hypredrv_PrecisionPush(precon->precision);
   PreconCreateMain(precon, dofmap, vec_nn, stats, next_ls_id, ops);
   hypredrv_PrecisionPop(previous);
   if (args->method != PRECON_NONE && !precon->main)
   {
      if (!hypredrv_ErrorCodeActive())
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "Preconditioner creation failed (method=%d)",
                            (int)args->method);
      hypredrv_PreconArgsDestroyRuntimeState(args);
      PreconCopiesDestroy(&precon->copies);
      free(precon);
      return;
   }
   *precon_ptr = precon;
}

int
hypredrv_PreconSupportsDevice(const precon_args *args, char *reason, size_t reason_size)
{
   if (args && PreconArgsPrecision(args) != HYPRE_OBJECT_PRECISION)
   {
      hypredrv_FormatReason(reason, reason_size,
                            "hypre cannot convert matrices in GPU memory to another "
                            "preconditioner precision");
      return 0;
   }
   if (args && args->method == PRECON_BOOMERAMG)
   {
      int it = (int)args->amg.interpolation.prolongation_type;
      if (it == 8 || it == 9)
      {
         hypredrv_FormatReason(reason, reason_size,
                               "BoomerAMG interpolation type %d is not ported to GPUs",
                               it);
         return 0;
      }
   }
   else if (args && args->method == PRECON_MGR)
   {
      MGRDeviceCheckCtx ctx = {reason, reason_size};
      if (hypredrv_MGRWalkTree(&args->mgr, MGRNodeLacksDeviceSupport, &ctx)) return 0;
   }
   if (reason && reason_size) reason[0] = '\0';
   return 1;
}

int
hypredrv_PreconValidateSetup(HYPRE_Precon precon, HYPRE_Matrix matrix)
{
   if (!precon) return 1;
   hypredrv_HypreConsumeErrors(precon->comm);
   hypredrv_StructuredMethod structured = STRUCTURED_PFMG;
   const char *problem = hypredrv_PreconStructured(precon->args->method, &structured)
                            ? hypredrv_StructuredMatrixProblem(structured, matrix)
                            : NULL;
   if (problem)
      hypredrv_ErrorFail(ERROR_INVALID_PRECON, "preconditioner.%s: %s", precon->ops->name,
                         problem);
   if (!precon->operators_ok)
      hypredrv_ErrorFail(
         ERROR_MISSING_PRECON,
         precon->args->method == PRECON_AMS
            ? "AMS setup requires a discrete gradient matrix and coordinate vectors with "
              "native hypre objects"
            : "ADS setup requires a discrete gradient matrix, a discrete curl matrix, "
              "and coordinate vectors with native hypre objects");
   if (!matrix)
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Preconditioner setup requires a matrix");
   if (hypredrv_DistributedErrorStateSync(precon->comm)) return 0;
   return precon->args->method != PRECON_MGR ||
          hypredrv_MGRValidatePointMarkerRows(&precon->args->mgr,
                                              (HYPRE_ParCSRMatrix)matrix);
}

/* A Struct/SStruct hierarchy is rebuilt from a new object: Split allocates in setup
 * without releasing earlier state. */
static HYPRE_Int
PreconStructuredSetup(HYPRE_Precon precon, hypredrv_StructuredMethod method,
                      HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x)
{
   if (precon->setup_called)
   {
      hypredrv_StructuredDestroy(method, precon->main);
      precon->setup_called = 0;
      hypredrv_StructuredCreate(method, precon->comm, &precon->args->structured, false,
                                &precon->main);
      if (!precon->main) return HYPRE_ERROR_GENERIC;
   }
   hypredrv_StatsAnnotate(precon->stats, HYPREDRV_ANNOTATE_BEGIN, "prec");
   HYPRE_Int ierr = hypredrv_StructuredSetup(method, precon->main,
                                             precon->bound ? precon->bound : A, b, x);
   hypredrv_StatsAnnotate(precon->stats, HYPREDRV_ANNOTATE_END, "prec");
   precon->setup_called = 1;
   return ierr;
}

/* hypre's AMS and ADS setups do not release the hierarchy of an earlier one: set up a
 * new object instead. */
static bool
PreconRenewAux(HYPRE_Precon precon)
{
   HYPRE_Precision previous = hypredrv_PrecisionPush(precon->precision);
   precon->ops->destroy(precon->main);
   precon->main         = NULL;
   precon->setup_called = 0;
   PreconCreateMain(precon, NULL, NULL, NULL, 0, &precon->operators);
   hypredrv_PrecisionPop(previous);
   return (bool)(precon->main && precon->operators_ok);
}

/* The hypre setup of a ParCSR method, on operands at the precision of the method. */
static HYPRE_Int
PreconNativeSetup(HYPRE_Precon precon, HYPRE_ParCSRMatrix par_A, HYPRE_ParVector par_b,
                  HYPRE_ParVector par_x)
{
   bool prepared = (bool)(precon->args->method != PRECON_MGR ||
                          (PreconAttachMGRAux(precon) &&
                           hypredrv_MGRPrepareSetup(&precon->args->mgr, precon->main)));
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   /* hypre setups keep the b/x they are given (hypre_ILUSetup and hypre_MGRSetup store
    * them; hypre_ILUSolve writes the stored x), so the converted pair outlives this call
    * and is separate from the per-apply buffers. The pair hypre does not hold after
    * this call is dropped: the previous one only once the native setup replaced it. */
   PreconCopies   *c       = &precon->copies;
   HYPRE_ParVector pair[2] = {NULL, NULL};
   DropApplyCopies(c);
   prepared = (bool)(prepared &&
                     (precon->args->method != PRECON_MGR ||
                      hypredrv_MGRRefreshCoarseSchurCopies(&precon->args->mgr)) &&
                     AllConverted(precon, ConvertSetupMatrix(precon, &par_A) &&
                                             ConvertVector(precon, &par_b, &pair[0]) &&
                                             ConvertVector(precon, &par_x, &pair[1])));
#endif
   HYPRE_Int ierr = HYPRE_ERROR_GENERIC;
   if (prepared)
   {
      HYPRE_Int       prior    = HYPRE_GetError();
      HYPRE_Precision previous = hypredrv_PrecisionPush(precon->precision);
      ierr                     = precon->ops->setup(precon->main, par_A, par_b, par_x);
      hypredrv_PrecisionPop(previous);
      HYPRE_Int new_err = (ierr | HYPRE_GetError()) & ~prior;
      bool      pcd_failed =
         (bool)(precon->args->method == PRECON_MGR &&
                hypredrv_MGRUsesPCD(&precon->args->mgr) &&
                !hypredrv_CommAllOk(precon->comm, !(new_err & ~HYPRE_ERROR_CONV)));
      if (pcd_failed)
      {
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "MGR PCD setup rejected the pressure operators");
         if (!ierr) ierr = HYPRE_ERROR_GENERIC;
      }
      else
      {
         precon->setup_called      = 1;
         precon->operators_changed = 0;
      }
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
      HYPRE_ParVector held[2] = {pair[0], pair[1]};
      pair[0]                 = c->setup_b;
      pair[1]                 = c->setup_x;
      c->setup_b              = held[0];
      c->setup_x              = held[1];
      hypredrv_PrecisionMatrixDestroy(&c->A_retired);
#endif
   }
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   hypredrv_PrecisionVectorDestroy(&pair[0]);
   hypredrv_PrecisionVectorDestroy(&pair[1]);
#endif
   return ierr;
}

HYPRE_Int
hypredrv_PreconKrylovSetup(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x)
{
   HYPRE_Precon              precon     = (HYPRE_Precon)solver;
   hypredrv_StructuredMethod structured = STRUCTURED_PFMG;
   if (!precon || precon->args->method == PRECON_NONE) return 0;
   if (hypredrv_PreconStructured(precon->args->method, &structured))
      return PreconStructuredSetup(precon, structured, A, b, x);
#if !HYPRE_CHECK_MIN_VERSION(30000, 0)
   if (precon->args->method == PRECON_MGR && precon->setup_called)
   {
      hypredrv_MGRDestroy(&precon->args->mgr, &precon->main, 1);
      precon->setup_called = 0;
      hypredrv_MGRCreate(precon->comm, &precon->args->mgr, &precon->main, precon->stats,
                         0);
      if (!precon->main || hypredrv_ErrorCodeActive()) return HYPRE_ERROR_GENERIC;
   }
#endif
   if (precon->setup_called &&
       (precon->args->method == PRECON_AMS || precon->args->method == PRECON_ADS) &&
       !PreconRenewAux(precon))
      return HYPRE_ERROR_GENERIC;
   if (precon->stats)
      hypredrv_StatsAnnotate(precon->stats, HYPREDRV_ANNOTATE_BEGIN, "prec");
   HYPRE_Int ierr = PreconNativeSetup(precon, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                                      (HYPRE_ParVector)x);
   if (precon->stats)
      hypredrv_StatsAnnotate(precon->stats, HYPREDRV_ANNOTATE_END, "prec");
   return ierr;
}

HYPRE_Int
hypredrv_PreconKrylovReuse(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x)
{
   (void)b;
   (void)x;
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   HYPRE_Precon precon = (HYPRE_Precon)solver;
   if (!precon || precon->args->method == PRECON_NONE) return 0;
   if (hypredrv_PreconStructured(precon->args->method, NULL)) return 0;
   /* A new linear system: its matrix may have new entries behind the same handle.
    * hypre's Krylov setup ignores this return value; failures are recorded as errors. */
   if (!SyncOperatorCopies(precon, (HYPRE_ParCSRMatrix)A)) return HYPRE_ERROR_GENERIC;
#else
   (void)solver;
   (void)A;
#endif
   return 0;
}

HYPRE_Int
hypredrv_PreconKrylovSolve(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x)
{
   HYPRE_Precon              precon     = (HYPRE_Precon)solver;
   hypredrv_StructuredMethod structured = STRUCTURED_PFMG;
   if (!precon || precon->args->method == PRECON_NONE) return 0;
   if (hypredrv_PreconStructured(precon->args->method, &structured))
      return hypredrv_StructuredSolve(structured, precon->main,
                                      precon->bound ? precon->bound : A, b, x);
   HYPRE_ParCSRMatrix par_A = (HYPRE_ParCSRMatrix)A;
   HYPRE_ParVector    par_b = (HYPRE_ParVector)b;
   HYPRE_ParVector    par_x = (HYPRE_ParVector)x;
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   /* Once per Krylov iteration: the per-apply buffers avoid a clone per call. */
   if ((MatrixDiffers(precon, par_A) || VectorDiffers(precon, par_b) ||
        VectorDiffers(precon, par_x)) &&
       !AllConverted(precon, (par_A = ApplyMatrix(precon, par_A)) != NULL &&
                                ConvertVector(precon, &par_b, &precon->copies.b) &&
                                ConvertVector(precon, &par_x, &precon->copies.x)))
      return HYPRE_ERROR_GENERIC;
#endif
   HYPRE_Precision previous = hypredrv_PrecisionPush(precon->precision);
   HYPRE_Int       ierr =
      precon->args->method == PRECON_MGR
               ? hypredrv_MGRSolve(&precon->args->mgr, precon->main, par_A, par_b, par_x)
               : precon->ops->solve(precon->main, par_A, par_b, par_x);
   hypredrv_PrecisionPop(previous);
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   /* Copied back even on error: hypre returns its sticky flag, and a benign leftover
    * (e.g. HYPRE_ERROR_CONV from an inner solver) must not discard the result, which
    * the matching-precision path keeps too. */
   if (par_x != (HYPRE_ParVector)x)
   {
      HYPRE_Int errors = HYPRE_GetError();
      HYPRE_Int copy   = HYPRE_ParVectorCopy_mp(par_x, (HYPRE_ParVector)x) & ~errors;
      if (!ierr) ierr = copy;
   }
#endif
   return ierr;
}

void
hypredrv_PreconSetup(HYPRE_Precon precon, HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x)
{
   if (!precon)
   {
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "Preconditioner setup requested with null preconditioner");
      return;
   }
   if (precon->args->method == PRECON_NONE) return;
   if (hypredrv_PreconStructured(precon->args->method, NULL))
   {
      if (!b || !x)
         hypredrv_ErrorFail(ERROR_INVALID_VAL, "Struct/SStruct preconditioner setup "
                                               "requires right-hand side and solution "
                                               "vectors");
      if (!hypredrv_PreconValidateSetup(precon, A)) return;
      precon->bound = A;
      hypredrv_PreconKrylovSetup((HYPRE_Solver)precon, A, b, x);
      hypredrv_HypreConsumeErrors(precon->comm);
      return;
   }
   HYPRE_ParCSRMatrix par_A = hypredrv_IJMatrixParCSR((HYPRE_IJMatrix)A);
   if (!hypredrv_PreconValidateSetup(precon, (HYPRE_Matrix)par_A)) return;

   HYPRE_ParVector par_b = NULL, par_x = NULL;
#if HYPREDRV_HYPRE_RELEASE_NUMBER == 22800
   if (precon->args->method == PRECON_ILU || precon->args->method == PRECON_FSAI ||
       precon->args->method == PRECON_MGR)
   {
      HYPRE_ParVectorCreate(hypre_ParCSRMatrixComm(par_A),
                            hypre_ParCSRMatrixGlobalNumRows(par_A), NULL, &par_b);
      HYPRE_ParVectorInitialize(par_b);
      par_x = par_b;
   }
#endif
   hypredrv_PreconKrylovSetup((HYPRE_Solver)precon, (HYPRE_Matrix)par_A,
                              (HYPRE_Vector)par_b, (HYPRE_Vector)par_x);
   hypredrv_HypreConsumeErrors(hypre_ParCSRMatrixComm(par_A));
#if HYPREDRV_HYPRE_RELEASE_NUMBER == 22800
   if (par_b) HYPRE_ParVectorDestroy(par_b);
#endif
}

void
hypredrv_PreconApply(HYPRE_Precon precon, HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x)
{
   if (!precon)
   {
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "Preconditioner apply requested with null preconditioner");
      return;
   }
   hypredrv_StructuredMethod structured = STRUCTURED_PFMG;
   if (precon->args->method == PRECON_NONE) return;
   if (hypredrv_PreconStructured(precon->args->method, &structured))
   {
      if (!precon->setup_called || !precon->bound)
      {
         hypredrv_ErrorFail(ERROR_INVALID_PRECON, "Struct/SStruct preconditioner apply "
                                                  "requires a completed setup");
         return;
      }
      /* Each application starts from a zero guess, as a Krylov solver provides. */
      hypredrv_AlgebraVectorFill(hypredrv_StructuredInterface(structured), x, 0.0);
      hypredrv_PreconKrylovSolve((HYPRE_Solver)precon, A, b, x);
      return;
   }
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
   if (!SyncOperatorCopies(precon, hypredrv_IJMatrixParCSR((HYPRE_IJMatrix)A))) return;
#endif
   hypredrv_PreconKrylovSolve(
      (HYPRE_Solver)precon, (HYPRE_Matrix)hypredrv_IJMatrixParCSR((HYPRE_IJMatrix)A),
      (HYPRE_Vector)hypredrv_IJVectorParVector((HYPRE_IJVector)b),
      (HYPRE_Vector)hypredrv_IJVectorParVector((HYPRE_IJVector)x));
}

void
hypredrv_PreconDestroy(HYPRE_Precon *precon_ptr, const Stats *stats, int ls_id)
{
   if (!precon_ptr) return;
   HYPRE_Precon precon   = *precon_ptr;
   MPI_Comm     comm     = precon ? precon->comm : MPI_COMM_WORLD;
   int          log_rank = hypredrv_LogEnabled(3) ? hypredrv_LogRankFromComm(comm) : -1;
   char         obj_buf[32];
   const char *obj_name = hypredrv_StatsGetLogObjectName(stats, obj_buf, sizeof(obj_buf));
   if (!precon)
   {
      HYPREDRV_LOGF(3, log_rank, obj_name, ls_id,
                    "preconditioner destroy skipped: object already NULL");
      return;
   }
   hypredrv_StructuredMethod structured = STRUCTURED_PFMG;
   if (precon->main || precon->args->method == PRECON_MGR)
   {
      HYPREDRV_LOGF(3, log_rank, obj_name, ls_id,
                    "preconditioner destroy dispatch: method=%s", precon->ops->name);
      HYPRE_Precision previous = hypredrv_PrecisionPush(precon->precision);
      if (precon->args->method == PRECON_MGR)
         hypredrv_MGRDestroy(&precon->args->mgr, &precon->main, precon->setup_called);
      else if (hypredrv_PreconStructured(precon->args->method, &structured))
         hypredrv_StructuredDestroy(structured, precon->main);
      else if (precon->ops->destroy) precon->ops->destroy(precon->main);
      if (precon->args->method == PRECON_BOOMERAMG)
         hypredrv_AMGDestroyRBMs(&precon->args->amg);
      hypredrv_PrecisionPop(previous);
   }
   PreconCopiesDestroy(&precon->copies);
   free(precon);
   *precon_ptr = NULL;
}
