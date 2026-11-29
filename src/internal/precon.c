/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/precon.h"
#include "HYPRE_parcsr_mv.h"
#include "_hypre_parcsr_ls.h"
#include "_hypre_parcsr_mv.h"
#include "internal/gen_macros.h"
#include "internal/mgr_internal.h"
#include "internal/solver.h"
#include "logging.h"
#include "object.h"

#include <stdio.h>

/* Agree on the registration operation before entering its validation phases.
 * In particular, an invalid level on one rank must not strand its peers. */
static uint32_t
PreconOperatorBegin(hypredrv_t *hypredrv, int kind, int level)
{
   int request[] = {kind, level}, minimum[2], maximum[2];
   MPI_Allreduce(request, minimum, 2, MPI_INT, MPI_MIN, hypredrv->comm);
   MPI_Allreduce(request, maximum, 2, MPI_INT, MPI_MAX, hypredrv->comm);
   if (minimum[0] != maximum[0] || minimum[1] != maximum[1] || kind < 0 || kind > 3 ||
       (kind == 3 && (level < 0 || level >= MAX_MGR_LEVELS - 1)))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Operator registration and MGR level must agree across ranks; "
                           "MGR levels must be in [0, %d)",
                           MAX_MGR_LEVELS - 1);
      return ERROR_INVALID_VAL;
   }
   return ERROR_NONE;
}

static uint32_t
PreconOperatorRecordError(HYPRE_Int code, const char *operation)
{
   if (!code) return ERROR_NONE;
   char message[HYPRE_MAX_MSG_LEN];
   HYPRE_DescribeError(code, message);
   hypredrv_ErrorCodeSet(ERROR_HYPRE_INTERNAL);
   hypredrv_ErrorMsgAdd("%s: HYPRE call failed: %s", operation, message);
   return ERROR_HYPRE_INTERNAL;
}

static uint32_t
PreconOperatorStatusSync(MPI_Comm comm, uint32_t status)
{
   status |= hypredrv_HypreConsumeErrors(comm);
   uint32_t collective = ERROR_NONE;
   MPI_Allreduce(&status, &collective, 1, MPI_UINT32_T, MPI_BOR, comm);
   if (collective != status)
   {
      hypredrv_ErrorCodeSet((hypredrv_error_t)collective);
      hypredrv_ErrorMsgAdd("Operator registration failed on another rank");
   }
   return collective;
}

/* A change on any rank invalidates the consumers on every rank. Krylov owns
 * callbacks into the preconditioner and must be released first. */
static void
PreconOperatorInvalidate(hypredrv_t *hypredrv, int changed, unsigned consumers)
{
   int any_changed = 0;
   MPI_Allreduce(&changed, &any_changed, 1, MPI_INT, MPI_MAX, hypredrv->comm);
   if (any_changed && hypredrv->precon && (consumers & (1u << hypredrv->precon->method)))
      hypredrv_ObjectDestroySolvers(hypredrv);
}

uint32_t
hypredrv_PreconSetDiscreteOperator(hypredrv_t *hypredrv, hypredrv_DiscreteOperator kind,
                                   HYPRE_IJMatrix matrix)
{
   uint32_t status = PreconOperatorBegin(hypredrv, (int)kind, -1);
   if (!status && matrix) status = hypredrv_IJMatrixValidate(matrix, "Discrete operator");
   if ((status = PreconOperatorStatusSync(hypredrv->comm, status)) != ERROR_NONE)
      return status;
   hypredrv_ObjectPrepareIJMatrix(hypredrv, matrix);
   status = PreconOperatorRecordError(HYPRE_GetError(), "Discrete operator migration");
   if ((status = PreconOperatorStatusSync(hypredrv->comm, status)) != ERROR_NONE)
      return status;
   hypredrv_MatrixSlot *slot =
      kind == PRECON_OPERATOR_GRADIENT ? &hypredrv->mat_G : &hypredrv->mat_C;
   unsigned consumers =
      (1u << PRECON_ADS) | (kind == PRECON_OPERATOR_GRADIENT ? (1u << PRECON_AMS) : 0u);
   PreconOperatorInvalidate(hypredrv, slot->handle != (HYPRE_Matrix)matrix, consumers);
   hypredrv_ObjectReplaceMatrix(hypredrv, slot, (HYPRE_Matrix)matrix,
                                hypredrv_AttachmentIsOwned(hypredrv->lib_mode),
                                HYPREDRV_INTERFACE_IJ);
   return ERROR_NONE;
}

/* Fetch a coordinate vector's ParCSR object and local range, rejecting anything
 * other than an initialized, single-component ParCSR IJVector. */
static uint32_t
PreconCoordinateInspect(HYPRE_IJVector vector, HYPRE_BigInt *first, HYPRE_BigInt *last,
                        hypre_ParVector **par)
{
   HYPRE_Int type   = -1;
   void     *object = NULL;
   uint32_t status = PreconOperatorRecordError(HYPRE_IJVectorGetObjectType(vector, &type),
                                               "Coordinates");
   if (!status)
      status = PreconOperatorRecordError(HYPRE_IJVectorGetObject(vector, &object),
                                         "Coordinates");
   if (!status)
      status = PreconOperatorRecordError(HYPRE_IJVectorGetLocalRange(vector, first, last),
                                         "Coordinates");
   if (status) return status;
   *par = (hypre_ParVector *)object;
   hypre_Vector *local =
      type == HYPRE_PARCSR && *par ? hypre_ParVectorLocalVector(*par) : NULL;
   if (!local || hypre_VectorSize(local) < 0 || hypre_VectorNumVectors(local) != 1 ||
       (hypre_VectorSize(local) > 0 && !hypre_VectorData(local)))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd(
         "Coordinates must be initialized, single-component ParCSR IJVectors");
      return ERROR_INVALID_VAL;
   }
   return ERROR_NONE;
}

static uint32_t
PreconCoordinatesMatchBase(const HYPRE_BigInt first[3], const HYPRE_BigInt last[3],
                           hypre_ParVector *const par[3], int i, int base)
{
   if (first[i] != first[base] || last[i] != last[base] ||
       hypre_ParVectorGlobalSize(par[i]) != hypre_ParVectorGlobalSize(par[base]) ||
       hypre_VectorSize(hypre_ParVectorLocalVector(par[i])) !=
          hypre_VectorSize(hypre_ParVectorLocalVector(par[base])))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Coordinate vectors must have matching row distributions");
      return ERROR_INVALID_VAL;
   }
   return ERROR_NONE;
}

uint32_t
hypredrv_PreconSetCoordinates(hypredrv_t *hypredrv, HYPRE_IJVector x, HYPRE_IJVector y,
                              HYPRE_IJVector z)
{
   uint32_t         status    = PreconOperatorBegin(hypredrv, 2, -1);
   HYPRE_IJVector   vectors[] = {x, y, z};
   HYPRE_BigInt     first[3] = {0}, last[3] = {0};
   hypre_ParVector *par[3] = {NULL};
   int              base = -1, changed = 0;
   for (int i = 0; i < 3 && !status; i++)
   {
      changed |= vectors[i] != hypredrv_VectorSlotIJ(&hypredrv->vec_coord[i]);
      if (!vectors[i]) continue;
      status = PreconCoordinateInspect(vectors[i], &first[i], &last[i], &par[i]);
      if (status) break;
      if (base < 0) base = i;
      status = PreconCoordinatesMatchBase(first, last, par, i, base);
   }
   if ((status = PreconOperatorStatusSync(hypredrv->comm, status)) != ERROR_NONE)
      return status;
   for (int i = 0; i < 3; i++) hypredrv_ObjectPrepareIJVector(hypredrv, vectors[i]);
   status = PreconOperatorRecordError(HYPRE_GetError(), "Coordinate migration");
   if ((status = PreconOperatorStatusSync(hypredrv->comm, status)) != ERROR_NONE)
      return status;
   PreconOperatorInvalidate(hypredrv, changed, (1u << PRECON_AMS) | (1u << PRECON_ADS));
   const hypredrv_VectorUpdate updates[] = {
      {&hypredrv->vec_coord[0], (HYPRE_Vector)x,
       hypredrv_AttachmentIsOwned(hypredrv->lib_mode), HYPREDRV_INTERFACE_IJ},
      {&hypredrv->vec_coord[1], (HYPRE_Vector)y,
       hypredrv_AttachmentIsOwned(hypredrv->lib_mode), HYPREDRV_INTERFACE_IJ},
      {&hypredrv->vec_coord[2], (HYPRE_Vector)z,
       hypredrv_AttachmentIsOwned(hypredrv->lib_mode), HYPREDRV_INTERFACE_IJ}};
   hypredrv_ObjectInstallVectors(hypredrv, 3, updates);
   return ERROR_NONE;
}

uint32_t
hypredrv_PreconSetCoarseSchur(hypredrv_t *hypredrv, int level, HYPRE_IJMatrix matrix)
{
   uint32_t status = PreconOperatorBegin(hypredrv, 3, level);
   if (!status && matrix)
   {
      status = hypredrv_IJMatrixValidate(matrix, "Coarse Schur operator");
      for (int i = 0; i < MAX_MGR_LEVELS - 1; i++)
      {
         if (i != level &&
             matrix == hypredrv_MatrixSlotIJ(&hypredrv->mat_coarse_schur[i]))
         {
            hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
            hypredrv_ErrorMsgAdd(
               "A coarse Schur matrix cannot be registered at multiple MGR levels");
            status |= ERROR_INVALID_VAL;
         }
      }
   }
   if ((status = PreconOperatorStatusSync(hypredrv->comm, status)) != ERROR_NONE)
      return status;
   hypredrv_ObjectPrepareIJMatrix(hypredrv, matrix);
   status =
      PreconOperatorRecordError(HYPRE_GetError(), "Coarse Schur operator migration");
   if ((status = PreconOperatorStatusSync(hypredrv->comm, status)) != ERROR_NONE)
      return status;
   PreconOperatorInvalidate(
      hypredrv, hypredrv_MatrixSlotIJ(&hypredrv->mat_coarse_schur[level]) != matrix,
      1u << PRECON_MGR);
   hypredrv_ObjectReplaceMatrix(
      hypredrv, &hypredrv->mat_coarse_schur[level], (HYPRE_Matrix)matrix,
      hypredrv_AttachmentIsOwned(hypredrv->lib_mode), HYPREDRV_INTERFACE_IJ);
   return ERROR_NONE;
}

/*-----------------------------------------------------------------------------
 * hypredrv_PreconGetValidTypeIntMap
 *-----------------------------------------------------------------------------*/

StrIntMapArray
hypredrv_PreconGetValidTypeIntMap(void)
{
   static StrIntMap map[] = {
      {"amg", (int)PRECON_BOOMERAMG},
      {"jacobi", (int)PRECON_BOOMERAMG},
      {"gauss-seidel", (int)PRECON_BOOMERAMG},
      {"mgr", (int)PRECON_MGR},
      {"ilu", (int)PRECON_ILU},
      {"fsai", (int)PRECON_FSAI},
      {"ams", (int)PRECON_AMS},
      {"ads", (int)PRECON_ADS},
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      {"schwarz", (int)PRECON_SCHWARZ},
#endif
      {"pfmg", (int)PRECON_PFMG},
      {"smg", (int)PRECON_SMG},
      {"syspfmg", (int)PRECON_SYSPFMG},
      {"split", (int)PRECON_SPLIT},
      {"ssamg", (int)PRECON_SSAMG},
      {"none", (int)PRECON_NONE},
   };

   return STR_INT_MAP_ARRAY_CREATE(map);
}

/* Per-method hypre entry points. Index by precon_t; keep in sync with the enum. */
typedef HYPRE_Int (*PreconParFn)(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector,
                                 HYPRE_ParVector);
typedef HYPRE_Int (*PreconDestroyFn)(HYPRE_Solver);

typedef struct PreconOps_struct
{
   const char     *name;
   SetterFnc       parse_args;
   size_t          args_offset;
   PreconParFn     setup;
   PreconParFn     solve;
   PreconDestroyFn destroy;
   /* Struct/SStruct methods use generic operands instead of the ParCSR
    * entries above, and are recreated from their arguments before a repeated
    * setup (Split allocates in setup without releasing earlier state). */
   void (*structured_create)(MPI_Comm, const precon_args *, HYPRE_Solver *);
   HYPRE_PtrToSolverFcn structured_setup;
   HYPRE_PtrToSolverFcn structured_solve;
   const char *(*args_problem)(const precon_args *);
   const char *(*matrix_problem)(HYPRE_Matrix);
   hypredrv_Interface interface_kind;
} PreconOps;

/* Preconditioner-role thunks over the shared implementation in structured.c. */
#define PRECON_DEFINE_STRUCTURED(_Name, _field)                                          \
   static void Precon##_Name##Create(MPI_Comm comm, const precon_args *args,             \
                                     HYPRE_Solver *solver)                               \
   {                                                                                     \
      hypredrv_##_Name##Create(comm, &args->_field, HYPREDRV_STRUCTURED_PRECON, solver); \
   }                                                                                     \
   static const char *Precon##_Name##ArgsProblem(const precon_args *args)                \
   {                                                                                     \
      return hypredrv_##_Name##ArgsProblem(&args->_field, HYPREDRV_STRUCTURED_PRECON);   \
   }

// clang-format off
PRECON_DEFINE_STRUCTURED(PFMG, pfmg)
PRECON_DEFINE_STRUCTURED(SMG, smg)
PRECON_DEFINE_STRUCTURED(SysPFMG, syspfmg)
PRECON_DEFINE_STRUCTURED(Split, split)
PRECON_DEFINE_STRUCTURED(SSAMG, ssamg)
// clang-format on

#define PRECON_STRUCTURED_OPS(_Name, _yaml, _field, _interface, _matrix_problem)        \
   {                                                                                    \
      .name = (_yaml), .parse_args = hypredrv_##_Name##SetArgsFromYAML,                 \
      .args_offset = offsetof(precon_args, _field),                                     \
      .destroy = hypredrv_##_Name##Destroy, .structured_create = Precon##_Name##Create, \
      .structured_setup = hypredrv_##_Name##Setup,                                      \
      .structured_solve = hypredrv_##_Name##Solve,                                      \
      .args_problem = Precon##_Name##ArgsProblem, .matrix_problem = (_matrix_problem),  \
      .interface_kind = (_interface),                                                   \
   }

static const PreconOps precon_ops[] = {
   [PRECON_BOOMERAMG] = {.name        = "boomeramg",
                         .parse_args  = hypredrv_AMGSetArgsFromYAML,
                         .args_offset = offsetof(precon_args, amg),
                         .setup       = HYPRE_BoomerAMGSetup,
                         .solve       = HYPRE_BoomerAMGSolve,
                         .destroy     = hypredrv_AMGDestroy},
   [PRECON_MGR] =
      {
         .name        = "mgr",
         .parse_args  = hypredrv_MGRSetArgsFromYAML,
         .args_offset = offsetof(precon_args, mgr),
         .setup       = hypredrv_MGRSetup,
         .solve       = HYPRE_MGRSolve,
         .destroy     = NULL, /* MGR teardown includes its owned runtime state. */
      },
   [PRECON_ILU] =
      {
         .name        = "ilu",
         .parse_args  = hypredrv_ILUSetArgsFromYAML,
         .args_offset = offsetof(precon_args, ilu),
         .setup       = HYPRE_ILUSetup,
         .solve       = HYPRE_ILUSolve,
         .destroy     = HYPRE_ILUDestroy,
      },
   [PRECON_FSAI] =
      {
         .name        = "fsai",
         .parse_args  = hypredrv_FSAISetArgsFromYAML,
         .args_offset = offsetof(precon_args, fsai),
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
         .setup   = HYPRE_FSAISetup,
         .solve   = HYPRE_FSAISolve,
         .destroy = HYPRE_FSAIDestroy,
#else
         .setup   = NULL,
         .solve   = NULL,
         .destroy = NULL,
#endif
      },
   [PRECON_AMS] = {.name        = "ams",
                   .parse_args  = hypredrv_AMSSetArgsFromYAML,
                   .args_offset = offsetof(precon_args, ams),
                   .setup       = HYPRE_AMSSetup,
                   .solve       = HYPRE_AMSSolve,
                   .destroy     = HYPRE_AMSDestroy},
   [PRECON_ADS] = {.name        = "ads",
                   .parse_args  = hypredrv_ADSSetArgsFromYAML,
                   .args_offset = offsetof(precon_args, ads),
                   .setup       = HYPRE_ADSSetup,
                   .solve       = HYPRE_ADSSolve,
                   .destroy     = HYPRE_ADSDestroy},
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   [PRECON_SCHWARZ] = {.name        = "schwarz",
                       .parse_args  = hypredrv_SchwarzSetArgsFromYAML,
                       .args_offset = offsetof(precon_args, schwarz),
                       .setup       = HYPRE_SchwarzSetup,
                       .solve       = HYPRE_SchwarzSolve,
                       .destroy     = HYPRE_SchwarzDestroy},
#endif
   [PRECON_PFMG] =
      PRECON_STRUCTURED_OPS(PFMG, "pfmg", pfmg, HYPREDRV_INTERFACE_STRUCT, NULL),
   [PRECON_SMG] = PRECON_STRUCTURED_OPS(SMG, "smg", smg, HYPREDRV_INTERFACE_STRUCT, NULL),
   [PRECON_SYSPFMG] =
      PRECON_STRUCTURED_OPS(SysPFMG, "syspfmg", syspfmg, HYPREDRV_INTERFACE_SSTRUCT,
                            hypredrv_SysPFMGMatrixProblem),
   [PRECON_SPLIT] =
      PRECON_STRUCTURED_OPS(Split, "split", split, HYPREDRV_INTERFACE_SSTRUCT, NULL),
   [PRECON_SSAMG] = PRECON_STRUCTURED_OPS(
      SSAMG, "ssamg", ssamg, HYPREDRV_INTERFACE_SSTRUCT, hypredrv_SSAMGMatrixProblem),
   [PRECON_NONE] = {.name = "none", .setup = NULL, .solve = NULL, .destroy = NULL},
};

/* Parser names follow the method table, with BoomerAMG's shorter YAML key.
 * Scalar aliases remain in the type map; reuse belongs to the section schema. */
StrArray
hypredrv_PreconGetValidKeys(void)
{
   static const char *keys[PRECON_NONE + 1];
   for (int i = 0; i < PRECON_NONE; i++)
      keys[i] = i == PRECON_BOOMERAMG ? "amg" : precon_ops[i].name;
   keys[PRECON_NONE] = "reuse";
   return STR_ARRAY_CREATE(keys);
}

static const PreconOps *
PreconOpsLookup(precon_t method)
{
   if ((unsigned)method >= (unsigned)(sizeof(precon_ops) / sizeof(precon_ops[0])))
   {
      return NULL;
   }

   return &precon_ops[method];
}

hypredrv_Interface
hypredrv_PreconMethodInterface(precon_t method, bool *any)
{
   const PreconOps *ops = PreconOpsLookup(method);
   if (any) *any = (bool)(method == PRECON_NONE);
   return ops ? ops->interface_kind : HYPREDRV_INTERFACE_IJ;
}

const char *
hypredrv_PreconMethodName(precon_t method)
{
   const PreconOps *ops = PreconOpsLookup(method);
   return ops ? ops->name : "unknown";
}

const char *
hypredrv_PreconArgsProblem(precon_t method, const precon_args *args)
{
   const PreconOps *ops = PreconOpsLookup(method);
   return (ops && ops->args_problem && args) ? ops->args_problem(args) : NULL;
}

const char *
hypredrv_PreconMatrixProblem(precon_t method, HYPRE_Matrix matrix)
{
   const PreconOps *ops = PreconOpsLookup(method);
   return (ops && ops->matrix_problem && matrix) ? ops->matrix_problem(matrix) : NULL;
}

/* Setup has already passed collective admission. Keep native setup, timing and
 * its ownership transition together for standalone and both Krylov paths. */
HYPRE_Int
hypredrv_PreconKrylovSetup(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x)
{
   HYPRE_Precon precon = (HYPRE_Precon)solver;
   if (!precon || precon->method == PRECON_NONE)
   {
      return 0;
   }
   if (precon->ops->structured_setup)
   {
      /* A rebuild recreates the hypre object, uniformly for every method. */
      if (precon->setup_called)
      {
         if (precon->main) precon->ops->destroy(precon->main);
         precon->main         = NULL;
         precon->setup_called = 0;
         precon->ops->structured_create(precon->comm, precon->args, &precon->main);
         if (!precon->main || hypredrv_ErrorCodeActive()) return HYPRE_ERROR_GENERIC;
      }
      if (precon->stats)
      {
         hypredrv_StatsAnnotate(precon->stats, HYPREDRV_ANNOTATE_BEGIN, "prec");
      }
      /* The bound preconditioning matrix replaces the Krylov solver's operand. */
      HYPRE_Int structured_ierr = precon->ops->structured_setup(
         precon->main, precon->bound_matrix ? precon->bound_matrix : A, b, x);
      if (precon->stats)
      {
         hypredrv_StatsAnnotate(precon->stats, HYPREDRV_ANNOTATE_END, "prec");
      }
      precon->setup_called = 1;
      return structured_ierr;
   }
#if !HYPRE_CHECK_MIN_VERSION(30000, 0)
   if (precon->method == PRECON_MGR && precon->setup_called)
   {
      /* Older MGR setup frees hierarchy arrays without resetting their
       * pointers. Rebuild the native hierarchy behind the stable adapter. */
      hypredrv_MGRDestroy(&precon->args->mgr, &precon->main, 1);
      precon->setup_called = 0;
      hypredrv_MGRCreate(precon->comm, &precon->args->mgr, &precon->main, precon->stats,
                         0);
      if (!precon->main || hypredrv_ErrorCodeActive()) return HYPRE_ERROR_GENERIC;
   }
#endif
   if (precon->stats)
   {
      hypredrv_StatsAnnotate(precon->stats, HYPREDRV_ANNOTATE_BEGIN, "prec");
   }
   HYPRE_Int ierr = precon->ops->setup(precon->main, (HYPRE_ParCSRMatrix)A,
                                       (HYPRE_ParVector)b, (HYPRE_ParVector)x);
   if (precon->stats)
   {
      hypredrv_StatsAnnotate(precon->stats, HYPREDRV_ANNOTATE_END, "prec");
   }
   precon->setup_called = 1;
   return ierr;
}

HYPRE_Int
hypredrv_PreconKrylovSolve(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x)
{
   HYPRE_Precon precon = (HYPRE_Precon)solver;
   if (!precon || precon->method == PRECON_NONE)
   {
      return 0;
   }
   if (precon->ops->structured_solve)
      return precon->ops->structured_solve(
         precon->main, precon->bound_matrix ? precon->bound_matrix : A, b, x);
   if (precon->method == PRECON_MGR)
      return hypredrv_MGRSolve(&precon->args->mgr, precon->main, (HYPRE_ParCSRMatrix)A,
                               (HYPRE_ParVector)b, (HYPRE_ParVector)x);
   return precon->ops->solve(precon->main, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                             (HYPRE_ParVector)x);
}

/*-----------------------------------------------------------------------------
 * hypredrv_PreconSetDefaultArgs
 *-----------------------------------------------------------------------------*/

void
hypredrv_PreconSetDefaultArgs(precon_args *args)
{
   args->reuse = 0;
}

void
hypredrv_PreconArgsSetDefaultsForMethod(precon_t method, precon_args *args)
{
   if (!args)
   {
      return;
   }

   hypredrv_PreconSetDefaultArgs(args);

   switch (method)
   {
      case PRECON_BOOMERAMG:
         hypredrv_AMGSetDefaultArgs(&args->amg);
         break;
      case PRECON_MGR:
         hypredrv_MGRSetDefaultArgs(&args->mgr);
         break;
      case PRECON_ILU:
         hypredrv_ILUSetDefaultArgs(&args->ilu);
         break;
      case PRECON_FSAI:
         hypredrv_FSAISetDefaultArgs(&args->fsai);
         break;
      case PRECON_AMS:
         hypredrv_AMSSetDefaultArgs(&args->ams);
         break;
      case PRECON_ADS:
         hypredrv_ADSSetDefaultArgs(&args->ads);
         break;
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      case PRECON_SCHWARZ:
         hypredrv_SchwarzSetDefaultArgs(&args->schwarz);
         break;
#endif
      case PRECON_PFMG:
         hypredrv_PFMGSetDefaultArgs(&args->pfmg, HYPREDRV_STRUCTURED_PRECON);
         break;
      case PRECON_SMG:
         hypredrv_SMGSetDefaultArgs(&args->smg, HYPREDRV_STRUCTURED_PRECON);
         break;
      case PRECON_SYSPFMG:
         hypredrv_SysPFMGSetDefaultArgs(&args->syspfmg, HYPREDRV_STRUCTURED_PRECON);
         break;
      case PRECON_SPLIT:
         hypredrv_SplitSetDefaultArgs(&args->split, HYPREDRV_STRUCTURED_PRECON);
         break;
      case PRECON_SSAMG:
         hypredrv_SSAMGSetDefaultArgs(&args->ssamg, HYPREDRV_STRUCTURED_PRECON);
         break;
      case PRECON_NONE:
      default:
         break;
   }
}

/* The stopping options every ParCSR method keeps under the same names. */
bool
hypredrv_PreconMethodCanBeSolver(precon_t method)
{
   switch (method)
   {
      case PRECON_BOOMERAMG:
      case PRECON_MGR:
      case PRECON_ILU:
      case PRECON_AMS:
      case PRECON_ADS:
         return true;
      case PRECON_FSAI:
         return HYPRE_CHECK_MIN_VERSION(22500, 0) != 0;
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      case PRECON_SCHWARZ:
         return true;
#endif
      default:
         return false;
   }
}

#define PRECON_SOLVER_MAX_ITER 100
#define PRECON_SOLVER_TOLERANCE 1.0e-6

#define PRECON_WITH_STOPPING(_args, _action)                           \
   switch (method)                                                     \
   {                                                                   \
      case PRECON_BOOMERAMG:                                           \
         _action(_args->amg);                                          \
         break;                                                        \
      case PRECON_MGR:                                                 \
         _action(_args->mgr);                                          \
         break;                                                        \
      case PRECON_ILU:                                                 \
         _action(_args->ilu);                                          \
         break;                                                        \
      case PRECON_FSAI:                                                \
         _action(_args->fsai);                                         \
         break;                                                        \
      case PRECON_AMS:                                                 \
         _action(_args->ams);                                          \
         break;                                                        \
      case PRECON_ADS:                                                 \
         _action(_args->ads);                                          \
         break;                                                        \
         PRECON_SCHWARZ_STOPPING_CASE(_args, _action) default : break; \
   }

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
#define PRECON_SCHWARZ_STOPPING_CASE(_args, _action) \
   case PRECON_SCHWARZ:                              \
      _action(_args->schwarz);                       \
      break;
#else
#define PRECON_SCHWARZ_STOPPING_CASE(_args, _action)
#endif

static void
PreconArgsSetSolverStopping(precon_t method, precon_args *args)
{
#define PRECON_SET_SOLVER_STOPPING(_a)          \
   do                                           \
   {                                            \
      (_a).max_iter  = PRECON_SOLVER_MAX_ITER;  \
      (_a).tolerance = PRECON_SOLVER_TOLERANCE; \
   } while (0)
   PRECON_WITH_STOPPING(args, PRECON_SET_SOLVER_STOPPING)
#undef PRECON_SET_SOLVER_STOPPING
}

void
hypredrv_PreconGetStopping(const HYPRE_Precon precon, HYPRE_Int *max_iter,
                           HYPRE_Real *tolerance)
{
   if (max_iter) *max_iter = 1;
   if (tolerance) *tolerance = 0.0;
   if (!precon || !precon->args) return;
   const precon_args *args   = precon->args;
   precon_t           method = precon->method;
#define PRECON_GET_STOPPING(_a)                   \
   do                                             \
   {                                              \
      if (max_iter) *max_iter = (_a).max_iter;    \
      if (tolerance) *tolerance = (_a).tolerance; \
   } while (0)
   PRECON_WITH_STOPPING(args, PRECON_GET_STOPPING)
#undef PRECON_GET_STOPPING
}

/* Hypre reads the tolerance when the method is created, so a change reaches both
 * the stored arguments (used when the method is recreated) and the live object. */
void
hypredrv_PreconArgsSetTolerance(precon_t method, precon_args *args, HYPRE_Real tolerance)
{
   if (!args) return;
#define PRECON_SET_TOLERANCE(_a) (_a).tolerance = tolerance
   PRECON_WITH_STOPPING(args, PRECON_SET_TOLERANCE)
#undef PRECON_SET_TOLERANCE
}

void
hypredrv_PreconSetTolerance(HYPRE_Precon precon, HYPRE_Real tolerance)
{
   if (!precon || !precon->args) return;
   precon_t method = precon->method;
   hypredrv_PreconArgsSetTolerance(method, precon->args, tolerance);
   if (!precon->main) return;
   switch (method)
   {
      case PRECON_BOOMERAMG:
         HYPRE_BoomerAMGSetTol(precon->main, tolerance);
         break;
      case PRECON_MGR:
         HYPRE_MGRSetTol(precon->main, tolerance);
         break;
      case PRECON_ILU:
         HYPRE_ILUSetTol(precon->main, tolerance);
         break;
      case PRECON_FSAI:
         /* hypre's FSAI test compares absolute squared residuals with a
          * placeholder, not a relative tolerance: it always runs max_iter
          * iterations (see hypredrv_PreconEnableIterationCount). */
         break;
      case PRECON_AMS:
         HYPRE_AMSSetTol(precon->main, tolerance);
         break;
      case PRECON_ADS:
         HYPRE_ADSSetTol(precon->main, tolerance);
         break;
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      case PRECON_SCHWARZ:
         HYPRE_SchwarzSetTol(precon->main, tolerance);
         break;
#endif
      default:
         break;
   }
}

void
hypredrv_PreconEnableIterationCount(HYPRE_Precon precon)
{
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
   if (precon && precon->main && precon->method == PRECON_FSAI)
   {
      /* FSAI counts iterations only with logging. Its tolerance test is not a
       * relative residual test (it stops after one iteration for any positive
       * tolerance), so hypre runs max_iter iterations and the verified residual
       * decides convergence. */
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
   HYPRE_Int ierr = 0;
   *iterations    = 0;
   if (!precon || !precon->main) return 0;
   switch (precon->method)
   {
      case PRECON_BOOMERAMG:
         ierr = HYPRE_BoomerAMGGetNumIterations(precon->main, iterations);
         break;
      case PRECON_MGR:
         /* When the solve applies the coarsest-level solver directly
          * (hypredrv_MGRSolve), hypre's outer MGR iteration never runs. */
         if (precon->args && hypredrv_MGRSolveBypassesHypre(&precon->args->mgr))
         {
            *iterations = precon->setup_called ? 1 : 0;
            break;
         }
         ierr = HYPRE_MGRGetNumIterations(precon->main, iterations);
         break;
      case PRECON_ILU:
         ierr = HYPRE_ILUGetNumIterations(precon->main, iterations);
         break;
#if HYPRE_CHECK_MIN_VERSION(22500, 0)
      case PRECON_FSAI:
         /* Counted only with logging, which the solver role switches on. */
         ierr = hypre_FSAIGetNumIterations(precon->main, iterations);
         break;
#endif
      case PRECON_AMS:
         ierr = HYPRE_AMSGetNumIterations(precon->main, iterations);
         break;
      case PRECON_ADS:
         ierr = HYPRE_ADSGetNumIterations(precon->main, iterations);
         break;
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      case PRECON_SCHWARZ:
         ierr = HYPRE_SchwarzGetNumIterations(precon->main, iterations);
         break;
#endif
      default:
         break;
   }
   return ierr;
}

static void
PreconSetMethodArgsRole(precon_t method, precon_args *args, YAMLnode *body, bool solver)
{
   const PreconOps *ops = PreconOpsLookup(method);
   if (!ops || !ops->parse_args || !args || !body)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Invalid preconditioner method arguments");
      return;
   }

   /* Initialize ownership fields before setters such as MGR release/reset
    * configuration. Callers provide fresh storage, not a live configuration. */
   hypredrv_PreconArgsSetDefaultsForMethod(method, args);
   if (solver) PreconArgsSetSolverStopping(method, args);
   /* Scalar aliases (jacobi/gauss-seidel) belong to the value-only section
    * syntax; typed bodies use the method keys from the preconditioner schema. */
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
   {
      ops->parse_args((char *)args + ops->args_offset, body);
   }
}

void
hypredrv_PreconSetMethodArgs(precon_t method, precon_args *args, YAMLnode *body)
{
   PreconSetMethodArgsRole(method, args, body, false);
}

void
hypredrv_PreconSetMethodArgsForSolver(precon_t method, precon_args *args, YAMLnode *body)
{
   PreconSetMethodArgsRole(method, args, body, true);
}

static void
PreconArgsSetDefaultsForNameRole(precon_t method, const char *name, precon_args *args,
                                 bool solver)
{
   hypredrv_PreconArgsSetDefaultsForMethod(method, args);
   if (solver) PreconArgsSetSolverStopping(method, args);

   if (!args || !name || method != PRECON_BOOMERAMG)
   {
      return;
   }

   HYPRE_Int relax_type = -1;
   if (!strcmp(name, "jacobi"))
   {
      /* Weighted Jacobi (0) has no device implementation; Jacobi through the
       * matvec (7) is the same iteration and runs on host and device. */
#ifdef HYPRE_USING_GPU
      relax_type = 7;
#else
      relax_type = 0;
#endif
   }
   else if (!strcmp(name, "gauss-seidel"))
   {
      relax_type = 3;
   }

   if (relax_type < 0)
   {
      return;
   }

   args->amg.coarsening.max_levels    = 1;
   args->amg.relaxation.type          = relax_type;
   args->amg.relaxation.down_type     = relax_type;
   args->amg.relaxation.coarse_type   = relax_type;
   args->amg.relaxation.down_sweeps   = 1;
   args->amg.relaxation.up_sweeps     = 0;
   args->amg.relaxation.coarse_sweeps = 1;
}

void
hypredrv_PreconArgsSetDefaultsForName(precon_t method, const char *name,
                                      precon_args *args)
{
   PreconArgsSetDefaultsForNameRole(method, name, args, false);
}

void
hypredrv_PreconArgsSetDefaultsForNameForSolver(precon_t method, const char *name,
                                               precon_args *args)
{
   PreconArgsSetDefaultsForNameRole(method, name, args, true);
}

void
hypredrv_PreconArgsDestroyOwnedConfig(precon_t method, precon_args *args)
{
   if (!args)
   {
      return;
   }

   /* Only MGR owns nested configuration (its nested Krylov/MGR arguments). */
   if (method == PRECON_MGR)
   {
      hypredrv_MGRDestroyNestedSolverArgs(&args->mgr);
   }
}

void
hypredrv_PreconArgsDestroyRuntimeState(precon_t method, precon_args *args)
{
   if (!args)
   {
      return;
   }

   if (method == PRECON_BOOMERAMG)
   {
      hypredrv_AMGDestroyRBMs(&args->amg);
   }

   /* Only MGR keeps runtime state (cached component solvers) in its args. */
   if (method == PRECON_MGR)
   {
      hypredrv_MGRDestroy(&args->mgr, NULL, 0);
      hypredrv_MGRForgetCachedSolvers(&args->mgr);
   }
}

static int MGRHasConfiguredComponentReuse(const MGR_args *);

static int
NestedKrylovHasConfiguredComponentReuse(const NestedKrylov_args *args)
{
   if (!args || !args->has_precon)
   {
      return 0;
   }

   return args->precon_method == PRECON_MGR &&
          MGRHasConfiguredComponentReuse(&args->precon.mgr);
}

static int
MGRHasConfiguredComponentReuse(const MGR_args *args)
{
   if (!args)
   {
      return 0;
   }

   if (args->coarsest_level.reuse.present)
   {
      return 1;
   }

   if (args->coarsest_level.use_krylov &&
       NestedKrylovHasConfiguredComponentReuse(args->coarsest_level.krylov))
   {
      return 1;
   }

   int max_levels = hypredrv_MGRNumFineLevels(args);
   for (int i = 0; i < max_levels; i++)
   {
      const MGRlvl_args *level_args = &args->level[i];

      if (level_args->f_relaxation.reuse.present ||
          level_args->g_relaxation.reuse.present)
      {
         return 1;
      }

      if (level_args->f_relaxation.use_krylov &&
          NestedKrylovHasConfiguredComponentReuse(level_args->f_relaxation.krylov))
      {
         return 1;
      }

      if (level_args->g_relaxation.use_krylov &&
          NestedKrylovHasConfiguredComponentReuse(level_args->g_relaxation.krylov))
      {
         return 1;
      }

      if (level_args->f_relaxation.mgr &&
          MGRHasConfiguredComponentReuse(level_args->f_relaxation.mgr))
      {
         return 1;
      }
   }

   return 0;
}

/*-----------------------------------------------------------------------------
 * hypredrv_PreconCreate
 *-----------------------------------------------------------------------------*/

static int
PreconCreateCheckMethod(precon_t precon_method, const PreconOps *method_ops,
                        const precon_args *args)
{
   if (!method_ops)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd("Invalid preconditioner method (%d)", (int)precon_method);
      return 0;
   }
   if (method_ops->structured_setup)
   {
      if (!HYPREDRV_HAVE_STRUCTURED_STRUCT)
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
         hypredrv_ErrorMsgAdd("Preconditioner '%s' requires hypre >= 3.0.0",
                              method_ops->name);
         return 0;
      }
   }
   else if (precon_method != PRECON_NONE && (!method_ops->setup || !method_ops->solve))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd("FSAI requires hypre >= 2.25.0");
      return 0;
   }
   if (precon_method != PRECON_NONE && !args)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Preconditioner creation requires method arguments");
      return 0;
   }
   return 1;
}

static void
PreconCreateMain(MPI_Comm comm, precon_t precon_method, precon_args *args,
                 IntArray *dofmap, HYPRE_IJVector vec_nn, const Stats *stats,
                 int next_ls_id, const PreconOperators *ops, HYPRE_Solver *main)
{
   switch (precon_method)
   {
      case PRECON_BOOMERAMG:
         /* GM1 marks modes projected to an MGR subblock. Full-system vectors would
          * not match that block's partitioning during interpolation setup. */
         if (args->amg.interp_vec_variant != 1)
         {
            hypredrv_AMGSetRBMs(&args->amg, vec_nn);
         }
         hypredrv_AMGCreate(&args->amg, main);
         break;

      case PRECON_MGR:
         hypredrv_MGRSetDofmap(&args->mgr, dofmap);
         hypredrv_MGRSetNearNullSpace(&args->mgr, vec_nn);
         hypredrv_MGRSetCoarseSchur(&args->mgr, ops ? ops->coarse_schur : NULL);
         hypredrv_MGRCreate(comm, &args->mgr, main, stats, next_ls_id);
         break;

      case PRECON_ILU:
         hypredrv_ILUCreate(&args->ilu, main);
         break;

      case PRECON_FSAI:
         hypredrv_FSAICreate(&args->fsai, main);
         break;

      case PRECON_AMS:
         hypredrv_AMSCreate(&args->ams, main);
         break;

      case PRECON_ADS:
         hypredrv_ADSCreate(&args->ads, main);
         break;

#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      case PRECON_SCHWARZ:
         hypredrv_SchwarzCreate(&args->schwarz, main);
         break;
#endif

      case PRECON_NONE:
         break;

      default:
         /* Struct/SStruct methods share one creation path. */
         if (precon_ops[precon_method].structured_create)
            precon_ops[precon_method].structured_create(comm, args, main);
         break;
   }
}

/* AMS and ADS need their auxiliary operators installed right after creation. */
static void
PreconCreateAttachOperators(HYPRE_Precon precon, const PreconOperators *ops)
{
   if (precon->method == PRECON_AMS)
   {
      precon->operators_ok =
         ops ? hypredrv_AMSSetOperators(precon->main, ops->G, ops->coord[0],
                                        ops->coord[1], ops->coord[2])
             : 0;
   }
   else if (precon->method == PRECON_ADS)
   {
      precon->operators_ok =
         ops ? hypredrv_ADSSetOperators(precon->main, ops->G, ops->C, ops->coord[0],
                                        ops->coord[1], ops->coord[2])
             : 0;
   }
}

void
hypredrv_PreconCreate(MPI_Comm comm, precon_t precon_method, precon_args *args,
                      IntArray *dofmap, HYPRE_IJVector vec_nn, HYPRE_Precon *precon_ptr,
                      const Stats *stats, int next_ls_id, const PreconOperators *ops)
{
   if (!precon_ptr)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Preconditioner creation requires an output pointer");
      return;
   }
   *precon_ptr = NULL;

   const PreconOps *method_ops = PreconOpsLookup(precon_method);
   if (!PreconCreateCheckMethod(precon_method, method_ops, args))
   {
      return;
   }

   if (precon_method == PRECON_MGR && !MGRHasConfiguredComponentReuse(&args->mgr))
   {
      hypredrv_PreconArgsDestroyRuntimeState(precon_method, args);
   }

   HYPRE_Precon precon = malloc(sizeof(hypre_Precon)); /* GCOVR_EXCL_BR_LINE */
   if (!precon)                                        /* GCOVR_EXCL_BR_LINE */
   {
      hypredrv_AllocationFailure("Memory allocation failed");
      return;
   }

   precon->main         = NULL;
   precon->comm         = comm;
   precon->method       = precon_method;
   precon->ops          = method_ops;
   precon->setup_called = 0;
   precon->args         = args;
   precon->operators_ok = 1;
   precon->stats        = NULL;
   precon->kind         = method_ops->interface_kind;
   precon->bound_matrix = NULL;

   PreconCreateMain(comm, precon_method, args, dofmap, vec_nn, stats, next_ls_id, ops,
                    &precon->main);

   /* If a sub-create failed, do not publish a half-built wrapper whose main handle
    * is NULL: a later PreconSetup/PreconApply would otherwise pass NULL straight
    * into hypre and crash. A NULL main for any method other than PRECON_NONE is the
    * reliable failure signal here (the process-global error state is sticky and may
    * reflect an unrelated earlier failure, so it must not be used for this check). */
   if (precon_method != PRECON_NONE && !precon->main)
   {
      if (!hypredrv_ErrorCodeActive())
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
         hypredrv_ErrorMsgAdd("Preconditioner creation failed (method=%d)",
                              (int)precon_method);
      }
      hypredrv_PreconArgsDestroyRuntimeState(precon_method, args);
      free(precon);
      return;
   }

   PreconCreateAttachOperators(precon, ops);

   *precon_ptr = precon;
}

/*-----------------------------------------------------------------------------
 * hypredrv_PreconSupportsDevice
 *-----------------------------------------------------------------------------*/

static int PreconMGRSupportsDeviceAtDepth(const MGR_args *, char *, size_t, int);

static int
PreconNestedKrylovMGRSupportsDevice(const NestedKrylov_args *args, char *reason,
                                    size_t reason_size, int depth)
{
   if (args && args->has_precon && args->precon_method == PRECON_BOOMERAMG)
   {
      return hypredrv_AMGSupportsDevice(&args->precon.amg, reason, reason_size);
   }
   if (!args || !args->has_precon || args->precon_method != PRECON_MGR)
   {
      return 1;
   }
   return PreconMGRSupportsDeviceAtDepth(&args->precon.mgr, reason, reason_size,
                                         depth + 1);
}

static int
PreconMGRSupportsDeviceAtDepth(const MGR_args *args, char *reason, size_t reason_size,
                               int depth)
{
   if (!args || depth >= MAX_MGR_LEVELS)
   {
      return 1;
   }

   if (args->interp_sweeps > 0)
   {
      hypredrv_FormatReason(reason, reason_size,
                            "MGR P2 interpolation refinement is currently CPU-only");
      return 0;
   }

   int fine_levels = hypredrv_MGRNumFineLevels(args);
   for (int level = 0; level < fine_levels; level++)
   {
      const MGRfrlx_args *frelax = &args->level[level].f_relaxation;
      const MGRgrlx_args *grelax = &args->level[level].g_relaxation;

      /* The union holds the AMG arguments only while AMG is the selected solver. */
      if ((!frelax->use_krylov && frelax->type == 2 &&
           !hypredrv_AMGSupportsDevice(&frelax->amg, reason, reason_size)) ||
          (!grelax->use_krylov && grelax->type == 20 &&
           !hypredrv_AMGSupportsDevice(&grelax->amg, reason, reason_size)))
      {
         return 0;
      }

      if (args->level[level].matched_f_backsolve)
      {
         hypredrv_FormatReason(
            reason, reason_size, "MGR level %d matched %s is currently CPU-only", level,
            args->level[level].matched_f_backsolve == 2 ? "Schur GMRES(1)"
                                                        : "F backsolve");
         return 0;
      }
      if (args->level[level].matched_q)
      {
         hypredrv_FormatReason(
            reason, reason_size, "MGR level %d matched %s Q is currently CPU-only", level,
            args->level[level].matched_q == 2 ? "adaptive FSAI" : "sparse");
         return 0;
      }
      if (frelax->symmetric_diagonal_scaling)
      {
         hypredrv_FormatReason(
            reason, reason_size,
            "MGR level %d symmetric diagonal F-solver scaling is CPU-only", level);
         return 0;
      }
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      if (frelax->type == MGR_SOLVER_TYPE_SCHWARZ)
      {
         hypredrv_FormatReason(reason, reason_size,
                               "MGR level %d Schwarz F-relaxation is not ported to GPUs",
                               level);
         return 0;
      }
      if (grelax->type == MGR_SOLVER_TYPE_SCHWARZ)
      {
         hypredrv_FormatReason(
            reason, reason_size,
            "MGR level %d Schwarz global relaxation is not ported to GPUs", level);
         return 0;
      }
#endif
      if ((frelax->mgr && !PreconMGRSupportsDeviceAtDepth(frelax->mgr, reason,
                                                          reason_size, depth + 1)) ||
          !PreconNestedKrylovMGRSupportsDevice(frelax->krylov, reason, reason_size,
                                               depth) ||
          !PreconNestedKrylovMGRSupportsDevice(grelax->krylov, reason, reason_size,
                                               depth))
      {
         return 0;
      }
   }

   if (!args->coarsest_level.use_krylov && args->coarsest_level.type == 0 &&
       !hypredrv_AMGSupportsDevice(&args->coarsest_level.amg, reason, reason_size))
   {
      return 0;
   }
   return PreconNestedKrylovMGRSupportsDevice(args->coarsest_level.krylov, reason,
                                              reason_size, depth);
}

int
hypredrv_PreconSupportsDevice(precon_t precon_method, const precon_args *args,
                              char *reason, size_t reason_size)
{
   if (!args)
   {
      return 1;
   }

   if (precon_method == PRECON_BOOMERAMG &&
       !hypredrv_AMGSupportsDevice(&args->amg, reason, reason_size))
   {
      return 0;
   }

   if (precon_method == PRECON_MGR &&
       !PreconMGRSupportsDeviceAtDepth(&args->mgr, reason, reason_size, 0))
   {
      return 0;
   }

   if (reason && reason_size)
   {
      reason[0] = '\0';
   }
   return 1;
}

int
hypredrv_PreconValidateSetup(HYPRE_Precon precon, HYPRE_ParCSRMatrix matrix)
{
   if (!precon)
   {
      return 1;
   }

   /* Hypre can ignore a setup callback's return value and continue into
    * collective work. Agree on failures before entering any such callback. */
   hypredrv_HypreConsumeErrors(precon->comm);
   if (!precon->operators_ok)
   {
      hypredrv_ErrorCodeSet(ERROR_MISSING_PRECON);
      if (precon->method == PRECON_AMS)
      {
         hypredrv_ErrorMsgAdd("AMS setup requires a discrete gradient matrix and "
                              "coordinate vectors with native hypre objects");
      }
      else
      {
         hypredrv_ErrorMsgAdd(
            "ADS setup requires a discrete gradient matrix, a discrete "
            "curl matrix, and coordinate vectors with native hypre objects");
      }
   }
   if (!matrix)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Preconditioner setup requires a matrix");
   }
   if (hypredrv_DistributedErrorStateSync(precon->comm))
   {
      return 0;
   }
   return precon->method != PRECON_MGR ||
          hypredrv_MGRValidatePointMarkerRows(&precon->args->mgr, matrix);
}

/*-----------------------------------------------------------------------------
 * hypredrv_PreconSetup
 *-----------------------------------------------------------------------------*/

void
hypredrv_PreconSetup(HYPRE_Precon precon, HYPRE_IJMatrix A)
{
   void              *vA    = NULL;
   HYPRE_ParCSRMatrix par_A = NULL;
   HYPRE_ParVector    par_b = NULL, par_x = NULL;
   if (!precon)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd("Preconditioner setup requested with null preconditioner");
      return;
   }

   if (precon->method == PRECON_NONE)
   {
      return;
   }

   if (A)
   {
      HYPRE_IJMatrixGetObject(A, &vA);
   }
   par_A = (HYPRE_ParCSRMatrix)vA;
   if (!hypredrv_PreconValidateSetup(precon, par_A))
   {
      return;
   }

#if HYPREDRV_HYPRE_RELEASE_NUMBER == 22800
   /* hypre 2.28.0 unconditionally reads the RHS vector's component count during
    * ILU/FSAI and MGR setup, although setup otherwise accepts NULL vectors. */
   if (precon->method == PRECON_ILU || precon->method == PRECON_FSAI ||
       precon->method == PRECON_MGR)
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
   if (par_b)
   {
      HYPRE_ParVectorDestroy(par_b);
   }
#endif
}

/*-----------------------------------------------------------------------------
 * hypredrv_PreconApply
 *-----------------------------------------------------------------------------*/

void
hypredrv_PreconApply(HYPRE_Precon precon, HYPRE_IJMatrix A, HYPRE_IJVector b,
                     HYPRE_IJVector x)
{
   void              *vA = NULL, *vb = NULL, *vx = NULL;
   HYPRE_ParCSRMatrix par_A = NULL;
   HYPRE_ParVector    par_b = NULL, par_x = NULL;

   if (!precon)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd("Preconditioner apply requested with null preconditioner");
      return;
   }

   if (precon->method == PRECON_NONE)
   {
      return;
   }

   HYPRE_IJMatrixGetObject(A, &vA);
   par_A = (HYPRE_ParCSRMatrix)vA;
   HYPRE_IJVectorGetObject(b, &vb);
   par_b = (HYPRE_ParVector)vb;
   HYPRE_IJVectorGetObject(x, &vx);
   par_x = (HYPRE_ParVector)vx;

   precon->ops->solve(precon->main, par_A, par_b, par_x);
}

/*-----------------------------------------------------------------------------
 * Struct/SStruct (Struct/SStruct) setup preflight, setup and apply
 *-----------------------------------------------------------------------------*/

int
hypredrv_PreconBindMatrix(HYPRE_Precon precon, hypredrv_Interface kind,
                          HYPRE_Matrix matrix)
{
   if (!precon)
   {
      return 1;
   }

   /* Hypre can ignore a setup callback's return value and continue into
    * collective work. Agree on failures before entering any such callback. */
   hypredrv_HypreConsumeErrors(precon->comm);
   if (precon->method != PRECON_NONE && precon->kind != kind)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd("Preconditioner '%s' requires linear_system.interface: %s "
                           "(the system uses '%s')",
                           precon->ops->name, hypredrv_InterfaceName(precon->kind),
                           hypredrv_InterfaceName(kind));
   }
   if (!matrix)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Preconditioner setup requires a matrix");
   }
   if (hypredrv_DistributedErrorStateSync(precon->comm))
   {
      return 0;
   }
   precon->bound_matrix = matrix;
   return 1;
}

void
hypredrv_PreconSetupSystem(HYPRE_Precon precon, hypredrv_Interface kind, HYPRE_Matrix A,
                           HYPRE_Vector b, HYPRE_Vector x)
{
   if (kind == HYPREDRV_INTERFACE_IJ)
   {
      hypredrv_PreconSetup(precon, (HYPRE_IJMatrix)A);
      return;
   }
   if (!precon)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd("Preconditioner setup requested with null preconditioner");
      return;
   }
   if (precon->method == PRECON_NONE)
   {
      return;
   }
   if (!b || !x)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd(
         "Struct/SStruct preconditioner setup requires right-hand side and "
         "solution vectors");
   }
   if (!hypredrv_PreconBindMatrix(precon, kind, A))
   {
      return;
   }
   hypredrv_PreconKrylovSetup((HYPRE_Solver)precon, A, b, x);
   hypredrv_HypreConsumeErrors(precon->comm);
}

void
hypredrv_PreconApplySystem(HYPRE_Precon precon, hypredrv_Interface kind, HYPRE_Matrix A,
                           HYPRE_Vector b, HYPRE_Vector x)
{
   if (kind == HYPREDRV_INTERFACE_IJ)
   {
      hypredrv_PreconApply(precon, (HYPRE_IJMatrix)A, (HYPRE_IJVector)b,
                           (HYPRE_IJVector)x);
      return;
   }
   if (!precon)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd("Preconditioner apply requested with null preconditioner");
      return;
   }
   if (precon->method == PRECON_NONE)
   {
      return;
   }
   if (!precon->ops->structured_solve || !precon->bound_matrix || !precon->setup_called)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd(
         "Struct/SStruct preconditioner apply requires a completed setup");
      return;
   }
   (void)A;
   /* Each application starts from a zero guess, as a Krylov solver provides. */
   hypredrv_AlgebraVectorFill(kind, x, 0.0);
   precon->ops->structured_solve(precon->main, precon->bound_matrix, b, x);
}

/*-----------------------------------------------------------------------------
 * hypredrv_PreconDestroy
 *-----------------------------------------------------------------------------*/

void
hypredrv_PreconDestroy(HYPRE_Precon *precon_ptr, const Stats *stats, int ls_id)
{
   if (!precon_ptr) return;
   int log_rank = -1;          /* GCOVR_EXCL_BR_LINE */
   if (hypredrv_LogEnabled(3)) /* GCOVR_EXCL_BR_LINE */
   {
      log_rank = hypredrv_LogRankFromComm(MPI_COMM_WORLD);
   }

   char        obj_name_buf[32];
   const char *obj_name =
      hypredrv_StatsGetLogObjectName(stats, obj_name_buf, sizeof(obj_name_buf));

   HYPRE_Precon precon = *precon_ptr;
   if (!precon) /* GCOVR_EXCL_BR_LINE */
   {
      /* GCOVR_EXCL_START */
      HYPREDRV_LOGF(3, log_rank, obj_name, ls_id,
                    "preconditioner destroy skipped: object already NULL");
      /* GCOVR_EXCL_STOP */
      return;
   }

   /* MGR teardown also cleans component solvers cached before an outer-MGR
    * create failure, even when there is no main handle. */
   if (precon->main || precon->method == PRECON_MGR)
   {
      HYPREDRV_LOGF(3, log_rank, obj_name, ls_id,
                    "preconditioner destroy dispatch: method=%s", precon->ops->name);
      if (precon->method == PRECON_MGR)
      {
         hypredrv_MGRDestroy(&precon->args->mgr, &precon->main, precon->setup_called);
      }
      else
      {
         if (precon->ops->destroy && precon->main)
         {
            precon->ops->destroy(precon->main);
         }
         if (precon->method == PRECON_BOOMERAMG)
         {
            hypredrv_AMGDestroyRBMs(&precon->args->amg);
         }
      }
   }

   free(precon);
   *precon_ptr = NULL;
}
