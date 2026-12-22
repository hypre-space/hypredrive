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
   OP_GRADIENT     = PRECON_OPERATOR_GRADIENT,
   OP_CURL         = PRECON_OPERATOR_CURL,
   OP_COORDS       = 2,
   OP_COARSE_SCHUR = 3
} PreconOpTag;

static uint32_t
OpBegin(hypredrv_t *hypredrv, PreconOpTag tag, int level)
{
   const int req[2] = {(int)tag, level};
   if (!hypredrv_CommIntsAgree(hypredrv->comm, req, 2) || tag < OP_GRADIENT ||
       tag > OP_COARSE_SCHUR ||
       (tag == OP_COARSE_SCHUR && (level < 0 || level >= MAX_MGR_LEVELS - 1)))
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Operator registration and MGR level must agree across ranks; MGR levels must "
         "be in [0, %d)",
         MAX_MGR_LEVELS - 1);
   return ERROR_NONE;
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
   if (any && hypredrv->precon && (consumers & (1u << hypredrv->precon->args->method)))
      hypredrv_ObjectDestroySolvers(hypredrv);
}

static uint32_t
SetMatrixOperatorSlot(hypredrv_t *hypredrv, PreconOpTag tag, int level,
                      hypredrv_MatrixSlot *slot, HYPRE_IJMatrix matrix,
                      unsigned consumers, const char *label, const char *mig_label,
                      bool check_dup_schur)
{
   uint32_t status = OpBegin(hypredrv, tag, level);
   if (!status && matrix)
   {
      status = hypredrv_IJMatrixValidate(matrix, label);
      for (int i = 0; check_dup_schur && i < MAX_MGR_LEVELS - 1; i++)
         if (i != level &&
             matrix == hypredrv_MatrixSlotIJ(&hypredrv->mat_coarse_schur[i]))
            status |= hypredrv_ErrorFail(
               ERROR_INVALID_VAL,
               "A coarse Schur matrix cannot be registered at multiple MGR levels");
   }
   if ((status = OpStatusSync(hypredrv->comm, status)) != ERROR_NONE) return status;
   hypredrv_ObjectPrepareExecution(hypredrv, matrix, 1);
   status = hypredrv_RecordHypreError(mig_label, HYPRE_GetError());
   if ((status = OpStatusSync(hypredrv->comm, status)) != ERROR_NONE) return status;
   OpInvalidate(hypredrv, (bool)(hypredrv_MatrixSlotIJ(slot) != matrix), consumers);
   hypredrv_ObjectReplaceIJMatrix(hypredrv, slot, matrix,
                                  hypredrv_AttachmentIsOwned(hypredrv->lib_mode));
   return ERROR_NONE;
}

uint32_t
hypredrv_PreconSetDiscreteOperator(hypredrv_t *hypredrv, hypredrv_DiscreteOperator kind,
                                   HYPRE_IJMatrix matrix)
{
   hypredrv_MatrixSlot *slot =
      kind == PRECON_OPERATOR_GRADIENT ? &hypredrv->mat_G : &hypredrv->mat_C;
   unsigned consumers =
      (1u << PRECON_ADS) | (kind == PRECON_OPERATOR_GRADIENT ? (1u << PRECON_AMS) : 0u);
   return SetMatrixOperatorSlot(hypredrv, (PreconOpTag)kind, -1, slot, matrix, consumers,
                                "Discrete operator", "Discrete operator migration",
                                false);
}

uint32_t
hypredrv_PreconSetCoarseSchur(hypredrv_t *hypredrv, int level, HYPRE_IJMatrix matrix)
{
   hypredrv_MatrixSlot *slot = (level >= 0 && level < MAX_MGR_LEVELS - 1)
                                  ? &hypredrv->mat_coarse_schur[level]
                                  : NULL;
   return SetMatrixOperatorSlot(hypredrv, OP_COARSE_SCHUR, level, slot, matrix,
                                1u << PRECON_MGR, "Coarse Schur operator",
                                "Coarse Schur operator migration", true);
}

uint32_t
hypredrv_PreconSetCoordinates(hypredrv_t *hypredrv, HYPRE_IJVector x, HYPRE_IJVector y,
                              HYPRE_IJVector z)
{
   uint32_t       status  = OpBegin(hypredrv, OP_COORDS, -1);
   HYPRE_IJVector vecs[]  = {x, y, z};
   int            base    = -1;
   bool           changed = false;
   for (int i = 0; i < 3 && !status; i++)
   {
      changed =
         (bool)(changed || vecs[i] != hypredrv_VectorSlotIJ(&hypredrv->vec_coord[i]));
      if (!vecs[i]) continue;
      status = hypredrv_IJVectorValidate(vecs[i], true, "Coordinates", NULL);
      if (status) break;
      if (base < 0) base = i;
      else if (!hypredrv_IJVectorLayoutsMatch(vecs[i], vecs[base], "Coordinates"))
         status = ERROR_INVALID_VAL;
   }
   if ((status = OpStatusSync(hypredrv->comm, status)) != ERROR_NONE) return status;
   for (int i = 0; i < 3; i++) hypredrv_ObjectPrepareExecution(hypredrv, vecs[i], 0);
   status = hypredrv_RecordHypreError("Coordinate migration", HYPRE_GetError());
   if ((status = OpStatusSync(hypredrv->comm, status)) != ERROR_NONE) return status;
   OpInvalidate(hypredrv, changed, (1u << PRECON_AMS) | (1u << PRECON_ADS));
   bool                        own   = hypredrv_AttachmentIsOwned(hypredrv->lib_mode);
   const hypredrv_VectorUpdate upd[] = {
      hypredrv_IJUpdate(&hypredrv->vec_coord[0], x, own),
      hypredrv_IJUpdate(&hypredrv->vec_coord[1], y, own),
      hypredrv_IJUpdate(&hypredrv->vec_coord[2], z, own)};
   hypredrv_ObjectInstallVectors(hypredrv, 3, upd);
   return ERROR_NONE;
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
static HYPRE_Int
FSAIIterations(HYPRE_Solver s, HYPRE_Int *n)
{
   return hypre_FSAIGetNumIterations((void *)s, n);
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
   if (args->coarsest_level.reuse.present) return true;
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
   if (precon->main && precon->ops->set_tol)
      precon->ops->set_tol(precon->main, tolerance);
}

/* FSAI counts iterations only with logging, and its tolerance test is not relative:
 * as a solver it runs max_iter iterations and the verified residual decides. */
void
hypredrv_PreconPrepareSolver(HYPRE_Precon precon)
{
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
   if (precon->main && precon->args->method == PRECON_FSAI)
   {
      hypre_FSAISetLogging(precon->main, 2);
      HYPRE_FSAISetTolerance(precon->main, 0.0);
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
      return precon->ops->iterations(precon->main, iterations);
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
         hypredrv_MGRCreate(precon->comm, &args->mgr, &precon->main, stats, next_ls_id);
         break;
      case PRECON_ILU:
         hypredrv_ILUCreate(&args->ilu, &precon->main);
         break;
      case PRECON_FSAI:
         hypredrv_FSAICreate(&args->fsai, &precon->main);
         break;
      case PRECON_AMS:
         hypredrv_AMSCreate(&args->ams, &precon->main);
         if (precon->main)
            precon->operators_ok =
               ops ? hypredrv_AMSSetOperators(precon->main, ops->G, ops->coord[0],
                                              ops->coord[1], ops->coord[2])
                   : 0;
         break;
      case PRECON_ADS:
         hypredrv_ADSCreate(&args->ads, &precon->main);
         if (precon->main)
            precon->operators_ok =
               ops ? hypredrv_ADSSetOperators(precon->main, ops->G, ops->C, ops->coord[0],
                                              ops->coord[1], ops->coord[2])
                   : 0;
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
   if (!precon) return;
   *precon = (hypre_Precon){.comm = comm, .ops = mops, .operators_ok = 1, .args = args};
   if (ops) precon->operators = *ops;
   PreconCreateMain(precon, dofmap, vec_nn, stats, next_ls_id, ops);
   if (args->method != PRECON_NONE && !precon->main)
   {
      if (!hypredrv_ErrorCodeActive())
         hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                            "Preconditioner creation failed (method=%d)",
                            (int)args->method);
      hypredrv_PreconArgsDestroyRuntimeState(args);
      free(precon);
      return;
   }
   *precon_ptr = precon;
}

int
hypredrv_PreconSupportsDevice(const precon_args *args, char *reason, size_t reason_size)
{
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
       (precon->args->method == PRECON_AMS || precon->args->method == PRECON_ADS))
   {
      /* hypre's AMS and ADS setups do not release the hierarchy of an earlier one. */
      precon->ops->destroy(precon->main);
      precon->main         = NULL;
      precon->setup_called = 0;
      PreconCreateMain(precon, NULL, NULL, NULL, 0, &precon->operators);
      if (!precon->main) return HYPRE_ERROR_GENERIC;
   }
   if (precon->stats)
      hypredrv_StatsAnnotate(precon->stats, HYPREDRV_ANNOTATE_BEGIN, "prec");
   HYPRE_Int ierr = precon->ops->setup(precon->main, (HYPRE_ParCSRMatrix)A,
                                       (HYPRE_ParVector)b, (HYPRE_ParVector)x);
   if (precon->stats)
      hypredrv_StatsAnnotate(precon->stats, HYPREDRV_ANNOTATE_END, "prec");
   precon->setup_called = 1;
   return ierr;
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
   if (precon->args->method == PRECON_MGR)
      return hypredrv_MGRSolve(&precon->args->mgr, precon->main, (HYPRE_ParCSRMatrix)A,
                               (HYPRE_ParVector)b, (HYPRE_ParVector)x);
   return precon->ops->solve(precon->main, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                             (HYPRE_ParVector)x);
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
   hypredrv_PreconKrylovSolve(
      (HYPRE_Solver)precon, (HYPRE_Matrix)hypredrv_IJMatrixParCSR((HYPRE_IJMatrix)A),
      (HYPRE_Vector)hypredrv_IJVectorParVector((HYPRE_IJVector)b),
      (HYPRE_Vector)hypredrv_IJVectorParVector((HYPRE_IJVector)x));
}

void
hypredrv_PreconDestroy(HYPRE_Precon *precon_ptr, const Stats *stats, int ls_id)
{
   if (!precon_ptr) return;
   int  log_rank = hypredrv_LogEnabled(3) ? hypredrv_LogRankFromComm(MPI_COMM_WORLD) : -1;
   char obj_buf[32];
   const char *obj_name = hypredrv_StatsGetLogObjectName(stats, obj_buf, sizeof(obj_buf));
   HYPRE_Precon precon  = *precon_ptr;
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
      if (precon->args->method == PRECON_MGR)
         hypredrv_MGRDestroy(&precon->args->mgr, &precon->main, precon->setup_called);
      else if (hypredrv_PreconStructured(precon->args->method, &structured))
         hypredrv_StructuredDestroy(structured, precon->main);
      else if (precon->ops->destroy) precon->ops->destroy(precon->main);
      if (precon->args->method == PRECON_BOOMERAMG)
         hypredrv_AMGDestroyRBMs(&precon->args->amg);
   }
   free(precon);
   *precon_ptr = NULL;
}
