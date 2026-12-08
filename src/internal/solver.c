/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/solver.h"

#include <math.h>
#include <string.h>
#include "_hypre_IJ_mv.h"
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
#include "_hypre_krylov.h"
#else
#include "krylov.h"
#endif
#include "_hypre_parcsr_mv.h"
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
#include "HYPRE_parcsr_mv_mp.h"
#endif
#if !HYPRE_CHECK_MIN_VERSION(30100, 1)
#include "_hypre_utilities.h"
#endif
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "internal/presets.h"
#include "internal/scaling.h"
#include "logging.h"

#define SOLVER_FAIL(ret, code, ...) (hypredrv_ErrorFail((code), __VA_ARGS__), (ret))

/* The multi-precision C API selects output storage from hypre's active precision. */
#ifdef HYPRE_MIXED_PRECISION
typedef void SolverNormValue;
#else
typedef HYPRE_Real SolverNormValue;
#endif

typedef struct SolverOps_struct
{
   const FieldSchema *schema;
   HYPRE_Int (*set_precond)(HYPRE_Solver, HYPRE_PtrToParSolverFcn,
                            HYPRE_PtrToParSolverFcn, HYPRE_Solver);
   HYPRE_Int (*setup)(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector, HYPRE_ParVector);
   HYPRE_Int (*solve)(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector, HYPRE_ParVector);
   HYPRE_Int (*destroy)(HYPRE_Solver);
   HYPRE_Int (*set_reference)(HYPRE_Solver, HYPRE_ParVector);
   HYPRE_Int (*set_tol)(HYPRE_Solver, hypredrv_RealArg);
   HYPRE_Int (*get_num_iterations)(HYPRE_Solver, HYPRE_Int *);
   HYPRE_Int (*get_converged)(HYPRE_Solver, HYPRE_Int *);
   HYPRE_Int (*get_final_rel_res_norm)(HYPRE_Solver, SolverNormValue *);
   /* Direct methods: their backend, defaults and option parser. */
   const DirectBackend *direct;
   void (*defaults)(solver_args *);
   bool (*parse)(solver_args *, YAMLnode *, const YAMLnode *);
} SolverOps;

struct hypredrv_Solver_struct
{
   const SolverOps *ops;
   HYPRE_Solver     native;
   MPI_Comm         comm;
   HYPRE_Real       convergence_tol, verified_rel_norm;
   solver_t         method;
   bool             converged_by_residual;
};

typedef struct NestedKrylovRuntime_struct
{
   hypredrv_Solver *solver;
   HYPRE_Precon     precon;
   HYPRE_Matrix     setup_matrix;
   HYPRE_Precision  precision; /* active when created */
} NestedKrylovRuntime;

#define SOLVER_BASE_FIELDS(_X, _s, _max)                      \
   _X(_s, max_iter, FIELD_INT, .i = _max, .check = FIELD_GE0) \
   _X(_s, print_level, FIELD_INT, .i = 1)                     \
   _X(_s, relative_tol, FIELD_REAL, .r = 1.0e-6)              \
   _X(_s, absolute_tol, FIELD_REAL)
#define SOLVER_STOP_FIELDS(_X, _s) \
   _X(_s, stop_crit, FIELD_INT)    \
   _X(_s, conv_fac_tol, FIELD_REAL)
#define SOLVER_KRYLOV_FIELDS(_X, _s, _max) \
   SOLVER_BASE_FIELDS(_X, _s, _max)        \
   _X(_s, min_iter, FIELD_INT)             \
   _X(_s, logging, FIELD_INT, .i = 1)

#define PCG_FIELDS(_X, _s)                          \
   SOLVER_BASE_FIELDS(_X, _s, 100)                  \
   _X(_s, stop_crit, FIELD_INT, FIELD_ONOFF)        \
   _X(_s, conv_fac_tol, FIELD_REAL)                 \
   _X(_s, two_norm, FIELD_INT, .i = 1, FIELD_ONOFF) \
   _X(_s, rel_change, FIELD_INT, FIELD_ONOFF)       \
   _X(_s, recompute_res, FIELD_INT)                 \
   _X(_s, residual_tol, FIELD_REAL)

#define GMRES_FIELDS(_X, _s)                                  \
   SOLVER_KRYLOV_FIELDS(_X, _s, 300)                          \
   SOLVER_STOP_FIELDS(_X, _s)                                 \
   _X(_s, skip_real_res_check, FIELD_INT, FIELD_ONOFF)        \
   _X(_s, krylov_dim, FIELD_INT, .i = 30, .check = FIELD_GT0) \
   _X(_s, rel_change, FIELD_INT, FIELD_ONOFF)

#define FGMRES_FIELDS(_X, _s)        \
   SOLVER_KRYLOV_FIELDS(_X, _s, 300) \
   _X(_s, krylov_dim, FIELD_INT, .i = 30, .check = FIELD_GT0)

#define BiCGSTAB_FIELDS(_X, _s)      \
   SOLVER_KRYLOV_FIELDS(_X, _s, 100) \
   SOLVER_STOP_FIELDS(_X, _s)

FIELD_SCHEMA(PCG, solver_args)
FIELD_SCHEMA(GMRES, solver_args)
FIELD_SCHEMA(FGMRES, solver_args)
FIELD_SCHEMA(BiCGSTAB, solver_args)

static HYPRE_Int
BiCGSTABGetConverged(HYPRE_Solver s, HYPRE_Int *c)
{
   return hypre_BiCGSTABGetConverged(s, c);
}

static HYPRE_Int
NestedKrylovDestroyThunk(HYPRE_Solver s)
{
   hypredrv_NestedKrylovDestroy((NestedKrylov_args *)s);
   return 0;
}

#define SOLVER_COMMON(hp)                                                      \
   HYPRE_ParCSR##hp##Create(comm, &s);                                         \
   HYPRE_##hp##SetMaxIter(s, a->max_iter);                                     \
   HYPRE_##hp##SetPrintLevel(s, hypredrv_PrecisionPrintLevel(a->print_level)); \
   HYPRE_##hp##SetTol(s, a->relative_tol);                                     \
   HYPRE_##hp##SetAbsoluteTol(s, a->absolute_tol)
#define SOLVER_STOP(hp)                      \
   HYPRE_##hp##SetStopCrit(s, a->stop_crit); \
   HYPRE_##hp##SetConvergenceFactorTol(s, a->conv_fac_tol)
#define SOLVER_KRYLOV(hp)                  \
   SOLVER_COMMON(hp);                      \
   HYPRE_##hp##SetMinIter(s, a->min_iter); \
   HYPRE_##hp##SetLogging(s, a->logging)

static HYPRE_Solver
SolverCreateNative(MPI_Comm comm, const solver_args *a)
{
   HYPRE_Solver s = NULL;
   switch (a->method)
   {
      case SOLVER_PCG:
         SOLVER_COMMON(PCG);
         SOLVER_STOP(PCG);
         HYPRE_PCGSetTwoNorm(s, a->two_norm);
         HYPRE_PCGSetRelChange(s, a->rel_change);
         HYPRE_PCGSetRecomputeResidual(s, a->recompute_res);
         HYPRE_PCGSetResidualTol(s, a->residual_tol);
         break;
      case SOLVER_GMRES:
         SOLVER_KRYLOV(GMRES);
         SOLVER_STOP(GMRES);
         HYPRE_GMRESSetSkipRealResidualCheck(s, a->skip_real_res_check);
         HYPRE_GMRESSetKDim(s, a->krylov_dim);
         HYPRE_GMRESSetRelChange(s, a->rel_change);
         break;
      case SOLVER_FGMRES:
         SOLVER_KRYLOV(FlexGMRES);
         HYPRE_FlexGMRESSetKDim(s, a->krylov_dim);
         break;
      case SOLVER_BICGSTAB:
         SOLVER_KRYLOV(BiCGSTAB);
         SOLVER_STOP(BiCGSTAB);
         break;
      /* The parsers validate direct solver options, and the defaults are valid. */
      case SOLVER_DSUPERLU:
         hypredrv_DirectCreate(&hypredrv_DSuperLUBackend, &a->dsuperlu.common,
                               &a->dsuperlu, sizeof(a->dsuperlu), &s);
         break;
      case SOLVER_MUMPS:
         hypredrv_DirectCreate(&hypredrv_MUMPSBackend, &a->mumps.common, &a->mumps,
                               sizeof(a->mumps), &s);
         break;
   }
   return s;
}
#undef SOLVER_COMMON
#undef SOLVER_STOP
#undef SOLVER_KRYLOV

#define SOLVER_OPS_ENTRY(tag, m, hp, ref_fn, conv_fn)               \
   [tag] = {.schema                 = &hypredrv_##m##Schema,        \
            .set_precond            = HYPRE_ParCSR##hp##SetPrecond, \
            .setup                  = HYPRE_ParCSR##hp##Setup,      \
            .solve                  = HYPRE_ParCSR##hp##Solve,      \
            .destroy                = HYPRE_ParCSR##hp##Destroy,    \
            .set_reference          = ref_fn,                       \
            .set_tol                = HYPRE_##hp##SetTol,           \
            .get_num_iterations     = HYPRE_##hp##GetNumIterations, \
            .get_converged          = conv_fn,                      \
            .get_final_rel_res_norm = HYPRE_##hp##GetFinalRelativeResidualNorm}

#if HYPRE_CHECK_MIN_VERSION(30000, 0)
#define GMRES_REF_SOLUTION HYPRE_ParCSRGMRESSetRefSolution
#else
#define GMRES_REF_SOLUTION NULL
#endif

static void
SolverDSuperLUDefaults(solver_args *args)
{
   hypredrv_DSuperLUDefaults(&args->dsuperlu);
}

static bool
SolverDSuperLUParse(solver_args *args, YAMLnode *body, const YAMLnode *ignored)
{
   return hypredrv_DSuperLUParse(&args->dsuperlu, body, ignored);
}

static void
SolverMUMPSDefaults(solver_args *args)
{
   hypredrv_MUMPSDefaults(&args->mumps);
}

static bool
SolverMUMPSParse(solver_args *args, YAMLnode *body, const YAMLnode *ignored)
{
   return hypredrv_MUMPSParse(&args->mumps, body, ignored);
}

static const SolverOps solver_ops[] = {
   SOLVER_OPS_ENTRY(SOLVER_PCG, PCG, PCG, NULL, HYPRE_PCGGetConverged),
   SOLVER_OPS_ENTRY(SOLVER_GMRES, GMRES, GMRES, GMRES_REF_SOLUTION,
                    HYPRE_GMRESGetConverged),
   SOLVER_OPS_ENTRY(SOLVER_FGMRES, FGMRES, FlexGMRES, NULL, HYPRE_FlexGMRESGetConverged),
   SOLVER_OPS_ENTRY(SOLVER_BICGSTAB, BiCGSTAB, BiCGSTAB, NULL, BiCGSTABGetConverged),
   [SOLVER_DSUPERLU] = {.setup    = hypredrv_DirectSetup,
                        .solve    = hypredrv_DirectSolve,
                        .destroy  = hypredrv_DirectDestroy,
                        .direct   = &hypredrv_DSuperLUBackend,
                        .defaults = SolverDSuperLUDefaults,
                        .parse    = SolverDSuperLUParse},
   [SOLVER_MUMPS]    = {.setup    = hypredrv_DirectSetup,
                        .solve    = hypredrv_DirectSolve,
                        .destroy  = hypredrv_DirectDestroy,
                        .direct   = &hypredrv_MUMPSBackend,
                        .defaults = SolverMUMPSDefaults,
                        .parse    = SolverMUMPSParse}};

#undef GMRES_REF_SOLUTION
#undef SOLVER_OPS_ENTRY

#define SOLVER_OPS_LOOKUP(m)                                                 \
   (((unsigned)(m) < (unsigned)(sizeof(solver_ops) / sizeof(solver_ops[0]))) \
       ? &solver_ops[m]                                                      \
       : NULL)

static void
SolverKrylovGetNorm(hypredrv_Solver *solver, HYPRE_Real *norm)
{
#ifdef HYPRE_MIXED_PRECISION
   HYPRE_Precision precision;
   union
   {
      hypre_float       f;
      hypre_double      d;
      hypre_long_double ld;
   } value = {.ld = 0};
   HYPRE_GetGlobalPrecision(&precision);
   solver->ops->get_final_rel_res_norm(solver->native, &value);
   switch (precision)
   {
      case HYPRE_REAL_SINGLE:
         *norm = (HYPRE_Real)value.f;
         break;
      case HYPRE_REAL_DOUBLE:
         *norm = (HYPRE_Real)value.d;
         break;
      case HYPRE_REAL_LONGDOUBLE:
         *norm = (HYPRE_Real)value.ld;
         break;
      default:
         break;
   }
#else
   solver->ops->get_final_rel_res_norm(solver->native, norm);
#endif
}

bool
hypredrv_SolverIsDirect(solver_t method)
{
   const SolverOps *ops = SOLVER_OPS_LOOKUP(method);
   return (bool)(ops && ops->direct);
}

bool
hypredrv_SolverValidateAvailable(solver_t method)
{
   const SolverOps *ops = SOLVER_OPS_LOOKUP(method);
   if (!ops || !ops->direct || ops->direct->available) return true;
   return SOLVER_FAIL(false, ERROR_MISSING_LIB, "%s requires a build with %s=ON",
                      ops->direct->name, ops->direct->enable_option);
}

/* These settings select MPI collective paths in setup, apply, and release. */
bool
hypredrv_SolverOptionsAgree(MPI_Comm comm, const solver_args *args)
{
   int selection[] = {(int)args->method, 0, 0};
   if (args->method == SOLVER_DSUPERLU) selection[1] = (int)args->dsuperlu.common.reuse;
   if (args->method == SOLVER_MUMPS)
   {
      selection[1] = (int)args->mumps.common.reuse;
      selection[2] = args->mumps.matrix_type;
   }
   if (hypredrv_CommIntsAgree(comm, selection, 3) &&
       (args->method != SOLVER_DSUPERLU ||
        hypredrv_DSuperLUOptionsAgree(comm, &args->dsuperlu)))
      return true;
   return SOLVER_FAIL(
      false, ERROR_INVALID_VAL,
      "Solver method and collective direct solver options must agree across ranks");
}

StrIntMapArray
hypredrv_SolverGetValidTypeIntMap(void)
{
   static const StrIntMap map[] = {
      {"pcg", (int)SOLVER_PCG},           {"gmres", (int)SOLVER_GMRES},
      {"fgmres", (int)SOLVER_FGMRES},     {"bicgstab", (int)SOLVER_BICGSTAB},
      {"dsuperlu", (int)SOLVER_DSUPERLU}, {"mumps", (int)SOLVER_MUMPS}};
   return STR_INT_MAP_ARRAY_CREATE(map);
}

StrArray
hypredrv_SolverGetValidKeys(void)
{
   static const char *keys[] = {"pcg",      "gmres",    "fgmres",
                                "bicgstab", "dsuperlu", "mumps"};
   return STR_ARRAY_CREATE(keys);
}

/* MGR treats a nested solver's arguments as a hypre_Solver and reads fields of
 * hypre's solver data from them. Those reads land past the active member of the
 * union, so every byte must be defined. */
void
hypredrv_SolverArgsSetDefaultsForMethod(solver_t method, solver_args *args)
{
   const SolverOps *ops = args ? SOLVER_OPS_LOOKUP(method) : NULL;
   if (!ops) return;
   memset(args, 0, sizeof(*args));
   if (ops->defaults) ops->defaults(args);
   else hypredrv_FieldDefaults(ops->schema, args);
   args->method = method;
}

static bool
SolverParseBody(solver_t method, solver_args *args, YAMLnode *body,
                const YAMLnode *ignored)
{
   const SolverOps *ops = &solver_ops[method];
   hypredrv_SolverArgsSetDefaultsForMethod(method, args);
   YAML_NODE_SET_VALID(body);
   if (ops->parse)
   {
      if (body->val[0])
      {
         body->valid = YAML_NODE_INVALID_VAL;
         return SOLVER_FAIL(false, ERROR_INVALID_VAL,
                            "Solver method '%s' expects a mapping of options", body->key);
      }
      return ops->parse(args, body, ignored);
   }
   if ((body->children || body->val[0]) &&
       !hypredrv_FieldParse(ops->schema, args, body, ignored))
      return false;
   return (bool)(!hypredrv_ErrorCodeActive());
}

/* A bare `solver: <krylov>` keeps the solver quiet; direct solvers have no print level.
 */
static void
SolverScalarDefaults(solver_t method, solver_args *args)
{
   hypredrv_SolverArgsSetDefaultsForMethod(method, args);
   if (!hypredrv_SolverIsDirect(method)) args->print_level = 0;
}

bool
hypredrv_SolverSetArgsFromYAML(solver_args *args, YAMLnode *node,
                               const YAMLnode *ignored_child)
{
   if (!args || !node)
      return SOLVER_FAIL(false, ERROR_INVALID_VAL,
                         "Invalid solver configuration arguments");
   if (hypredrv_ErrorCodeActive()) return false;
   bool      section = (bool)(!strcmp(node->key, "solver"));
   bool      scalar  = (bool)(section && node->val[0] != '\0');
   YAMLnode *body    = node;
   if (section)
   {
      YAML_NODE_SET_VALID(node);
      if (!scalar && !(body = hypredrv_YAMLnodeFindSingleChild(node, ignored_child,
                                                               ERROR_MISSING_SOLVER)))
         return false;
   }
   StrIntMapArray types    = hypredrv_SolverGetValidTypeIntMap();
   int            selected = -1;
   const char    *token    = scalar ? node->val : body->key;
   bool           matched =
      (bool)(scalar && hypredrv_StrIntMapArrayLookup(types, token, &selected));
   for (size_t i = 0; !scalar && i < types.size && !matched; i++)
      if (!strcmp(token, types.data[i].str))
      {
         selected = types.data[i].num;
         matched  = true;
      }
   if (!matched)
   {
      if (scalar) node->avail_vals = types;
      else body->avail_keys = hypredrv_SolverGetValidKeys();
      (scalar ? node : body)->valid =
         scalar ? YAML_NODE_INVALID_VAL : YAML_NODE_INVALID_KEY;
      return SOLVER_FAIL(false, scalar ? ERROR_INVALID_VAL : ERROR_INVALID_KEY,
                         "Unknown solver type: '%s'", token);
   }
   solver_args parsed;
   if (scalar)
   {
      SolverScalarDefaults((solver_t)selected, &parsed);
   }
   else if (!SolverParseBody((solver_t)selected, &parsed, body, ignored_child))
   {
      return false;
   }
   memcpy(args, &parsed, sizeof(*args));
   return true;
}

bool
hypredrv_SolverArgsFromPreset(const char *name, solver_args *args)
{
   if (!name || !args)
      return SOLVER_FAIL(false, ERROR_INVALID_VAL, "Invalid solver preset arguments");
   if (hypredrv_ErrorCodeActive()) return false;
   int         selected = -1;
   solver_args parsed;
   bool        valid = true;
   if (hypredrv_StrIntMapArrayLookup(hypredrv_SolverGetValidTypeIntMap(), name,
                                     &selected))
   {
      hypredrv_SolverArgsSetDefaultsForMethod((solver_t)selected, &parsed);
   }
   else
   {
      YAMLtree *tree = NULL;
      YAMLnode *body =
         hypredrv_PresetLoadTypeNode(name, HYPREDRV_PRESET_SOLVER, &tree, &selected);
      valid = (bool)(body && SolverParseBody((solver_t)selected, &parsed, body, NULL));
      if (tree) hypredrv_YAMLtreeValidate(tree);
      hypredrv_YAMLtreeDestroy(&tree);
   }
   if (!valid || hypredrv_ErrorCodeActive()) return false;
   memcpy(args, &parsed, sizeof(*args));
   return true;
}

static HYPRE_Real
SolverConvergenceTol(const solver_args *a)
{
   if (a->method == SOLVER_DSUPERLU) return a->dsuperlu.common.relative_tol;
   if (a->method == SOLVER_MUMPS) return a->mumps.common.relative_tol;
   bool custom =
      (bool)((a->method != SOLVER_PCG && a->min_iter > 0) ||
             (a->method != SOLVER_FGMRES && (a->stop_crit || a->conv_fac_tol > 0.0)) ||
             ((a->method == SOLVER_PCG || a->method == SOLVER_GMRES) && a->rel_change) ||
             (a->method == SOLVER_PCG && (!a->two_norm || a->residual_tol > 0.0)));
   return ((unsigned)a->method <= (unsigned)SOLVER_BICGSTAB && !custom) ? a->relative_tol
                                                                        : -1.0;
}

static HYPRE_Int
SolverBindPrecon(hypredrv_Solver *solver, HYPRE_Precon precon, bool skip_setup)
{
   if (!precon || precon->args->method == PRECON_NONE || !solver->ops->set_precond)
      return 0;
   return solver->ops->set_precond(solver->native, hypredrv_PreconKrylovSolve,
                                   skip_setup ? hypredrv_PreconKrylovReuse
                                              : hypredrv_PreconKrylovSetup,
                                   (HYPRE_Solver)precon);
}

static bool
SolverCheckInputs(const hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b,
                  HYPRE_IJVector x, const char *op, const char *log_op, int rank,
                  const char *name, int ls_id)
{
   if (!solver || !A || !b || !x)
   {
      const char *what = !solver ? "solver" : "matrix or vector";
      hypredrv_ErrorFail(!solver ? ERROR_INVALID_SOLVER : ERROR_UNKNOWN, "%s: %s is NULL",
                         op, what);
      HYPREDRV_LOGF(2, rank, name, ls_id, "%s failed: %s is NULL", log_op, what);
      return false;
   }
   return true;
}

void
hypredrv_SolverSetRelativeTol(hypredrv_Solver *solver, HYPRE_Real tol)
{
   if (!solver) return;
   if (solver->ops->set_tol) solver->ops->set_tol(solver->native, tol);
   if (solver->convergence_tol >= 0.0) solver->convergence_tol = tol;
}

void
hypredrv_SolverCreate(MPI_Comm comm, const solver_args *args, hypredrv_Solver **output)
{
   if (output) *output = NULL;
   if (!output || !args)
   {
      hypredrv_ErrorFail(ERROR_UNKNOWN,
                         "Solver creation requires arguments and an output pointer");
      HYPREDRV_LOGF(2, hypredrv_LogRankFromComm(comm), NULL, 0,
                    "solver create failed: %s is NULL", output ? "args" : "solver_ptr");
      return;
   }
   if (hypredrv_ErrorCodeActive()) return;
   const SolverOps *ops = SOLVER_OPS_LOOKUP(args->method);
   if (!ops)
   {
      hypredrv_ErrorFail(ERROR_INVALID_SOLVER, "Invalid solver method: %d",
                         (int)args->method);
      HYPREDRV_LOGF(2, hypredrv_LogRankFromComm(comm), NULL, 0,
                    "solver create failed: invalid solver method=%d", (int)args->method);
      return;
   }
   hypredrv_Solver *solver = hypredrv_Calloc(1, sizeof(*solver), "solver runtime");
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      free(solver);
      return;
   }
   *solver = (hypredrv_Solver){.ops               = ops,
                               .native            = SolverCreateNative(comm, args),
                               .comm              = comm,
                               .convergence_tol   = SolverConvergenceTol(args),
                               .verified_rel_norm = -1.0,
                               .method            = args->method};
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_ErrorCodeActive() || !solver->native)
   {
      if (!hypredrv_ErrorCodeActive())
         hypredrv_ErrorFail(ERROR_INVALID_SOLVER,
                            "Solver creation returned no native solver");
      if (solver->native) ops->destroy(solver->native);
      free(solver);
      return;
   }
   *output = solver;
}

void
hypredrv_SolverSetupWithReuse(hypredrv_Solver *solver, HYPRE_Precon precon,
                              HYPRE_IJMatrix M, HYPRE_IJVector b, HYPRE_IJVector x,
                              HYPRE_IJVector reference, Stats *stats,
                              int skip_precon_setup)
{
   MPI_Comm    comm  = solver ? solver->comm : hypredrv_IJSystemComm(M, b, x);
   int         ls_id = stats ? hypredrv_StatsGetLinearSystemID(stats) : 0;
   int         rank  = hypredrv_LogEnabled(2) ? hypredrv_LogRankFromComm(comm) : -1;
   char        nbuf[32];
   const char *name = hypredrv_StatsGetLogObjectName(stats, nbuf, sizeof(nbuf));
   if (!SolverCheckInputs(solver, M, b, x, "SolverSetup", "solver setup", rank, name,
                          ls_id))
      return;

   HYPREDRV_LOGF(3, rank, name, ls_id,
                 "solver setup begin (solver=%d precon=%d skip_precon_setup=%d)",
                 (int)solver->method,
                 precon ? (int)precon->args->method : (int)PRECON_NONE,
                 skip_precon_setup);
   HYPRE_ParCSRMatrix par_M  = hypredrv_IJMatrixParCSR(M);
   bool               direct = solver->ops->direct != NULL;
   if (direct)
   {
      /* The input parser and the presets only pair a direct solver with
       * preconditioner: none. */
      hypredrv_SolverInvalidate(solver);
      if (!hypredrv_CommAllOk(solver->comm, par_M != NULL))
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "Direct setup requires an assembled ParCSR matrix");
         return;
      }
      hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_BEGIN, "prec");
   }
   else if (precon)
   {
      precon->stats = skip_precon_setup ? NULL : stats;
      if (skip_precon_setup)
         HYPREDRV_LOGF(3, rank, name, ls_id,
                       "solver setup: detached preconditioner stats (skip_precon_setup)");
      if (!hypredrv_PreconValidateSetup(precon, par_M)) return;
      SolverBindPrecon(solver, precon, (bool)(skip_precon_setup != 0));
   }
   if (solver->ops->set_reference)
      solver->ops->set_reference(solver->native, hypredrv_IJVectorParVector(reference));
   solver->ops->setup(solver->native, par_M, hypredrv_IJVectorParVector(b),
                      hypredrv_IJVectorParVector(x));
   if (direct) hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_END, "prec");
   hypredrv_HypreConsumeErrors(solver->comm);
   HYPREDRV_LOGF(3, rank, name, ls_id, "solver setup end");
}

static void
SolverVerifyResidual(hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b,
                     HYPRE_IJVector x, HYPRE_Int hypre_err)
{
   if (solver->convergence_tol < 0.0) return;
   bool       direct = solver->ops->direct != NULL;
   HYPRE_Int  conv   = 0;
   HYPRE_Real norm   = 0.0;
   if (!direct)
   {
      solver->ops->get_converged(solver->native, &conv);
      SolverKrylovGetNorm(solver, &norm);
   }
   int local[2]  = {((hypre_err & ~HYPRE_ERROR_CONV) != 0) || hypredrv_ErrorCodeActive(),
                    !conv || !(norm >= 0.0 && norm <= solver->convergence_tol)};
   int global[2] = {0, 0};
   MPI_Allreduce(local, global, 2, MPI_INT, MPI_LOR, solver->comm);
   if (global[0] || !global[1]) return;

   double         b_norm = NAN, r_norm = NAN;
   HYPRE_IJVector vec_r = NULL;
   hypredrv_LinearSystemComputeVectorNorm(b, "L2", &b_norm);
   hypredrv_LinearSystemComputeResidualNormWork(A, b, x, "L2", &vec_r, &r_norm);
   if (vec_r) HYPRE_IJVectorDestroy(vec_r);
   if (hypredrv_ErrorCodeActive() || r_norm < 0.0) return;
   double rel_r = (b_norm == 0.0 && r_norm == 0.0) ? 0.0 : -1.0;
   if (b_norm > 0.0) rel_r = r_norm / b_norm;
   if (direct) solver->verified_rel_norm = (HYPRE_Real)rel_r;
   if (rel_r >= 0.0 && rel_r <= (double)solver->convergence_tol)
   {
      solver->converged_by_residual = true;
      solver->verified_rel_norm     = (HYPRE_Real)rel_r;
   }
}

/* Closes the "solve" annotation the caller opened, on every path. */
static HYPRE_Int
SolverSolve(hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b, HYPRE_IJVector x,
            HYPRE_IJVector reference, Stats *stats)
{
   solver->converged_by_residual = false;
   solver->verified_rel_norm     = -1.0;
   if (solver->ops->set_reference)
      solver->ops->set_reference(solver->native, hypredrv_IJVectorParVector(reference));
   HYPRE_Int status =
      solver->ops->solve(solver->native, hypredrv_IJMatrixParCSR(A),
                         hypredrv_IJVectorParVector(b), hypredrv_IJVectorParVector(x));
   bool      direct    = solver->ops->direct != NULL;
   HYPRE_Int hypre_err = HYPRE_GetError(), iters = 0;
   if (!direct) solver->ops->get_num_iterations(solver->native, &iters);
   hypredrv_HypreConsumeErrors(solver->comm);
   hypredrv_StatsIterSet(stats, (int)iters);
   hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_END, "solve");
   if (direct && status) return -1;
   SolverVerifyResidual(solver, A, b, x, hypre_err);
   return iters;
}

HYPRE_Int
hypredrv_SolverSolveTimed(hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b,
                          HYPRE_IJVector x, HYPRE_IJVector reference, Stats *stats)
{
   MPI_Comm comm = solver ? solver->comm : hypredrv_IJSystemComm(A, b, x);
   int      rank = hypredrv_LogEnabled(2) ? hypredrv_LogRankFromComm(comm) : -1;
   if (!SolverCheckInputs(solver, A, b, x, "SolverSolveOnly", "solver solve", rank, NULL,
                          0))
   {
      hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_END, "solve");
      return -1;
   }
   return SolverSolve(solver, A, b, x, reference, stats);
}

HYPRE_Int
hypredrv_SolverSolveOnly(hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b,
                         HYPRE_IJVector x, HYPRE_IJVector reference)
{
   return hypredrv_SolverSolveTimed(solver, A, b, x, reference, NULL);
}

static bool
UndoScalingIfNeeded(MPI_Comm comm, Scaling_context *ctx, HYPRE_IJVector ref,
                    bool ref_scaled)
{
   if (ctx && hypredrv_ScalingIsApplied(ctx)) hypredrv_ScalingUndoOnSystem(ctx);
   if (ref_scaled && ref) hypredrv_ScalingUndoOnVector(ctx, ref, SCALING_VECTOR_UNKNOWN);
   return hypredrv_DistributedErrorStateSync(comm);
}

int
hypredrv_SolverApplyWithScaling(hypredrv_Solver *solver, HYPRE_IJMatrix A,
                                HYPRE_IJVector b, HYPRE_IJVector x,
                                HYPRE_IJVector reference, Stats *stats,
                                Scaling_context *scaling_ctx)
{
   MPI_Comm    comm  = hypredrv_IJSystemComm(A, b, x);
   int         ls_id = stats ? hypredrv_StatsGetLinearSystemID(stats) : 0;
   int         rank  = hypredrv_LogEnabled(2) ? hypredrv_LogRankFromComm(comm) : -1;
   char        nbuf[32];
   const char *name = hypredrv_StatsGetLogObjectName(stats, nbuf, sizeof(nbuf));
   HYPREDRV_LOGF(3, rank, name, ls_id, "solver apply begin (solver=%d)",
                 solver ? (int)solver->method : -1);
   if (!SolverCheckInputs(solver, A, b, x, "SolverApply", "solver apply", rank, name,
                          ls_id))
      return 0;
   double         b_norm = NAN, r_norm = NAN, r0_norm = NAN;
   HYPRE_IJVector vec_r      = NULL;
   bool           ref_scaled = false;
   int            rc         = 0;
   hypredrv_LinearSystemComputeResidualNormWork(A, b, x, "L2", &vec_r, &r0_norm);
   if (scaling_ctx)
   {
      bool err = hypredrv_DistributedErrorStateSync(comm);
      if (!err && reference)
      {
         hypredrv_ScalingApplyToVector(scaling_ctx, reference, SCALING_VECTOR_UNKNOWN);
         ref_scaled = (bool)!hypredrv_ErrorCodeActive();
         err        = hypredrv_DistributedErrorStateSync(comm);
      }
      if (err)
      {
         UndoScalingIfNeeded(comm, scaling_ctx, reference, ref_scaled);
         goto cleanup;
      }
      ref_scaled = (bool)(reference != NULL);
   }
   hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_BEGIN, "solve");
   hypredrv_StatsInitialResNormSet(stats, r0_norm);
   HYPRE_Int iters  = SolverSolve(solver, A, b, x, reference, stats);
   bool      failed = (bool)(iters < 0);
   if (scaling_ctx)
   {
      if (failed && !hypredrv_ErrorCodeActive())
         hypredrv_ErrorFail(ERROR_HYPRE_INTERNAL,
                            "Scaled solver returned a negative iteration count");
      failed = hypredrv_DistributedErrorStateSync(comm);
   }
   if (failed)
   {
      hypredrv_StatsIterSet(stats, 0);
      if (scaling_ctx) UndoScalingIfNeeded(comm, scaling_ctx, reference, ref_scaled);
      else HYPREDRV_LOGF(2, rank, name, ls_id, "solver apply failed during solve");
      rc = -1;
      goto cleanup;
   }
   if (scaling_ctx && UndoScalingIfNeeded(comm, scaling_ctx, reference, ref_scaled))
      goto cleanup;
   hypredrv_LinearSystemComputeVectorNorm(b, "L2", &b_norm);
   hypredrv_LinearSystemComputeResidualNormWork(A, b, x, "L2", &vec_r, &r_norm);
   hypredrv_StatsRelativeResNormSet(stats, r_norm / (b_norm > 0.0 ? b_norm : 1.0));
   HYPREDRV_LOGF(3, rank, name, ls_id, "solver apply end (iters=%d)", (int)iters);
   rc = 1;
cleanup:
   if (vec_r) HYPRE_IJVectorDestroy(vec_r);
   return rc;
}

void
hypredrv_SolverApply(hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b,
                     HYPRE_IJVector x, HYPRE_IJVector reference, Stats *stats)
{
   (void)hypredrv_SolverApplyWithScaling(solver, A, b, x, reference, stats, NULL);
}

void
hypredrv_SolverDestroy(hypredrv_Solver **solver_ptr)
{
   if (!solver_ptr || !*solver_ptr) return;
   (*solver_ptr)->ops->destroy((*solver_ptr)->native);
   free(*solver_ptr);
   *solver_ptr = NULL;
}

/* Withdraw readiness only. The last solve's convergence flag and residual stay
 * queryable, as they do for Krylov solvers; SolverSolve resets them. */
void
hypredrv_SolverInvalidate(hypredrv_Solver *solver)
{
   if (!solver || !solver->ops->direct) return;
   hypredrv_DirectRelease(solver->native);
}

void
hypredrv_SolverRelease(hypredrv_Solver **active, hypredrv_Solver **kept)
{
   hypredrv_Solver *solver = *active;
   if (!solver) return;
   if (solver->ops->direct && hypredrv_DirectRelease(solver->native))
   {
      /* Create hands the kept solver back as a new one, without the results of
       * the system it last solved. */
      solver->converged_by_residual = false;
      solver->verified_rel_norm     = -1.0;
      hypredrv_SolverDestroy(kept);
      *kept   = solver;
      *active = NULL;
   }
   else
   {
      hypredrv_SolverDestroy(active);
   }
}

bool
hypredrv_SolverValidateDirectSystem(hypredrv_Solver *solver, HYPRE_IJMatrix A,
                                    HYPRE_IJVector b, HYPRE_IJVector x, bool apply)
{
   if (hypredrv_DirectValidateSystem(
          solver->native, solver->comm, hypredrv_IJMatrixParCSR(A),
          hypredrv_IJVectorParVector(b), x ? hypredrv_IJVectorParVector(x) : NULL, apply))
      return true;
   solver->converged_by_residual = false;
   solver->verified_rel_norm     = -1.0;
   return false;
}

void
hypredrv_SolverGetConverged(hypredrv_Solver *solver, HYPRE_Int *converged)
{
   if (!solver || !converged)
   {
      hypredrv_ErrorFail(ERROR_UNKNOWN,
                         "Convergence query requires a live solver and output pointer");
      return;
   }
   if (solver->converged_by_residual || solver->ops->direct)
      *converged = (HYPRE_Int)solver->converged_by_residual;
   else solver->ops->get_converged(solver->native, converged);
}

void
hypredrv_SolverGetFinalRelativeResidualNorm(hypredrv_Solver *solver, HYPRE_Real *norm)
{
   if (!solver || !norm)
   {
      hypredrv_ErrorFail(ERROR_UNKNOWN,
                         "Residual query requires a live solver and output pointer");
      return;
   }
   if (solver->converged_by_residual || solver->ops->direct)
      *norm = solver->verified_rel_norm;
   else SolverKrylovGetNorm(solver, norm);
}

static HYPRE_Int
NestedKrylovCreateSetupVector(HYPRE_Matrix A, HYPRE_ParVector *vec_ptr)
{
   if (!A || !vec_ptr) return 1;
   MPI_Comm     comm  = MPI_COMM_NULL;
   HYPRE_BigInt nrows = 0, ncols = 0, r0 = 0, r1 = -1, c0 = 0, c1 = -1;
   HYPRE_Int    rc =
      HYPRE_ParCSRMatrixGetComm((HYPRE_ParCSRMatrix)A, &comm) |
      HYPRE_ParCSRMatrixGetDims((HYPRE_ParCSRMatrix)A, &nrows, &ncols) |
      HYPRE_ParCSRMatrixGetLocalRange((HYPRE_ParCSRMatrix)A, &r0, &r1, &c0, &c1);
   if (!rc)
   {
#if defined(hypre_ParVectorOwnsPartitioning)
      HYPRE_BigInt *part = hypre_CTAlloc(HYPRE_BigInt, 2, HYPRE_MEMORY_HOST);
#else
      HYPRE_BigInt  local_part[2];
      HYPRE_BigInt *part = local_part;
#endif
      part[0] = r0;
      part[1] = r1 + 1;
      rc |= HYPRE_ParVectorCreate(comm, nrows, part, vec_ptr);
      rc |= hypre_ParVectorInitialize_v2(
         (hypre_ParVector *)*vec_ptr,
         hypre_ParCSRMatrixMemoryLocation((hypre_ParCSRMatrix *)A));
#ifdef HYPREDRV_HAVE_MIXED_PRECISION
      /* hypre_ParVectorInitialize_v2 allocates at the compile-time precision whatever
       * the active one is: convert the vector to the active precision. */
      if (!rc) rc |= HYPRE_ParVectorConvert_mp(*vec_ptr, hypredrv_PrecisionActive());
#endif
   }
   if (rc && *vec_ptr)
   {
      HYPRE_ParVectorDestroy(*vec_ptr);
      *vec_ptr = NULL;
   }
   return rc;
}

void
hypredrv_NestedKrylovSetDefaultArgs(NestedKrylov_args *args)
{
   if (!args) return;
   /* MGR reads hypre solver data past the active union members; zero every byte. */
   memset(args, 0, sizeof(*args));
   args->base          = (hypredrv_SolverBase){.setup   = hypredrv_NestedKrylovSetup,
                                               .solve   = hypredrv_NestedKrylovSolve,
                                               .destroy = NestedKrylovDestroyThunk};
   args->solver.method = SOLVER_GMRES;
   args->precon.method = PRECON_NONE;
}

void
hypredrv_NestedKrylovSetArgsFromYAML(NestedKrylov_args *args, YAMLnode *solver_node)
{
   if (!args || !solver_node) return;
   YAMLnode *precon_node = hypredrv_YAMLnodeFindChildByKey(solver_node, "preconditioner");
   solver_args parsed;
   if (!hypredrv_SolverSetArgsFromYAML(&parsed, solver_node, precon_node)) return;
   precon_args parsed_precon;
   /* A {0} initializer need not clear union bytes past the first member. */
   memset(&parsed_precon, 0, sizeof(parsed_precon));
   parsed_precon.method = PRECON_NONE;
   if (precon_node && !hypredrv_PreconSetArgsFromYAML(&parsed_precon, precon_node))
      return;
   precon_t effective_precon = args->has_precon ? args->precon.method : PRECON_NONE;
   if (precon_node) effective_precon = parsed_precon.method;
   if (hypredrv_SolverIsDirect(parsed.method) && effective_precon != PRECON_NONE)
   {
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "A nested direct solver requires preconditioner: none");
      YAML_NODE_SET_INVALID_VAL(precon_node ? precon_node : solver_node);
      hypredrv_PreconArgsDestroyOwnedConfig(&parsed_precon);
      return;
   }
   if (!hypredrv_SolverValidateAvailable(parsed.method))
   {
      hypredrv_PreconArgsDestroyOwnedConfig(&parsed_precon);
      return;
   }
   hypredrv_NestedKrylovDestroy(args);
   if (precon_node)
   {
      if (args->has_precon) hypredrv_PreconArgsDestroyOwnedConfig(&args->precon);
      args->has_precon = 1;
      memcpy(&args->precon, &parsed_precon, sizeof(args->precon));
   }
   args->is_set = 1;
   memcpy(&args->solver, &parsed, sizeof(args->solver));
}

/* Collective: method, direct options and preconditioner pairing agree on every rank. */
static bool
NestedKrylovAdmit(MPI_Comm comm, const NestedKrylov_args *args)
{
   if (!hypredrv_SolverOptionsAgree(comm, &args->solver)) return false;
   bool direct = hypredrv_SolverIsDirect(args->solver.method);
   if (direct && args->has_precon && args->precon.method != PRECON_NONE)
      hypredrv_ErrorFail(ERROR_INVALID_PRECON,
                         "A nested direct solver requires preconditioner: none");
   else if (args->has_precon && args->precon.method == PRECON_MGR)
      hypredrv_MGRValidateOuterSolver(&args->precon.mgr, (int)args->solver.method,
                                      "Nested MGR");
   return (!hypredrv_DistributedErrorStateSync(comm)) != 0;
}

bool
hypredrv_NestedKrylovCreate(MPI_Comm comm, NestedKrylov_args *args, IntArray *dofmap,
                            HYPRE_IJVector vec_nn)
{
   if (!args)
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Nested solver creation requires arguments");
   if (hypredrv_DistributedErrorStateSync(comm)) return false;
   int state[] = {args->is_set, args->runtime != NULL,
                  args->has_precon ? (int)args->precon.method : -1};
   if (!hypredrv_CommIntsAgree(comm, state, 3))
      return SOLVER_FAIL(
         false, ERROR_INVALID_VAL,
         "Nested solver state and preconditioner must agree across ranks");
   if (args->runtime) return true;
   if (!args->is_set || !NestedKrylovAdmit(comm, args)) return false;
   NestedKrylovRuntime *rt = hypredrv_Calloc(1, sizeof(*rt), "nested solver runtime");
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      free(rt);
      return false;
   }
   rt->precision = hypredrv_PrecisionActive();
   if (args->has_precon && !hypredrv_SolverIsDirect(args->solver.method))
   {
      hypredrv_PreconCreate(comm, &args->precon, dofmap, vec_nn, &rt->precon, NULL, 0,
                            NULL);
      if (hypredrv_DistributedErrorStateSync(comm)) goto failure;
   }
   hypredrv_SolverCreate(comm, &args->solver, &rt->solver);
   if (hypredrv_DistributedErrorStateSync(comm)) goto failure;
   if (args->has_precon && args->precon.method != PRECON_NONE)
   {
      HYPRE_Int rc = SolverBindPrecon(rt->solver, rt->precon, false);
      hypredrv_HypreConsumeErrors(comm);
      if (rc || hypredrv_ErrorCodeActive())
         hypredrv_ErrorFail(ERROR_INVALID_SOLVER,
                            "Failed to bind nested solver preconditioner");
      if (hypredrv_DistributedErrorStateSync(comm)) goto failure;
   }
   args->runtime       = rt;
   args->base.is_setup = 0;
   return true;
failure:
   hypredrv_SolverDestroy(&rt->solver);
   if (rt->precon) hypredrv_PreconDestroy(&rt->precon, NULL, 0);
   hypredrv_PreconArgsDestroyRuntimeState(&args->precon);
   hypredrv_HypreConsumeErrors(comm);
   free(rt);
   return false;
}

/* A child operator may use a communicator different from its parent. */
static MPI_Comm
NestedDirectComm(const NestedKrylovRuntime *rt, HYPRE_Matrix A)
{
   MPI_Comm comm = rt->solver->comm;
   if (rt->solver->ops->direct && A)
      HYPRE_ParCSRMatrixGetComm((HYPRE_ParCSRMatrix)A, &comm);
   return comm;
}

HYPRE_Int
hypredrv_NestedKrylovSetup(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x)
{
   NestedKrylov_args *args = (NestedKrylov_args *)solver;
   if (!args || !args->runtime)
      return SOLVER_FAIL(1, ERROR_INVALID_VAL,
                         "Nested solver setup requires a live runtime");
   NestedKrylovRuntime *rt     = args->runtime;
   bool                 direct = rt->solver->ops->direct != NULL;
   MPI_Comm             comm   = NestedDirectComm(rt, A);
   args->base.is_setup         = 0;
   rt->setup_matrix            = NULL;
   if (rt->precon)
   {
      if (!hypredrv_PreconValidateSetup(rt->precon, (HYPRE_ParCSRMatrix)A)) return 1;
   }
   else
   {
      if (!A)
         hypredrv_ErrorFail(ERROR_INVALID_VAL, "Nested solver setup requires a matrix");
      if (hypredrv_DistributedErrorStateSync(comm)) return 1;
   }
   HYPRE_ParVector setup_b = NULL, setup_x = NULL;
   HYPRE_Int       rc = 0;
   if (!direct)
   {
      if (!b && !(rc = NestedKrylovCreateSetupVector(A, &setup_b)))
         b = (HYPRE_Vector)setup_b;
      if (!rc && !x && !(rc = NestedKrylovCreateSetupVector(A, &setup_x)))
         x = (HYPRE_Vector)setup_x;
   }
   if (!rc)
   {
      rc = rt->solver->ops->setup(rt->solver->native, (HYPRE_ParCSRMatrix)A,
                                  (HYPRE_ParVector)b, (HYPRE_ParVector)x);
      hypredrv_HypreConsumeErrors(comm);
      if (!rc && hypredrv_ErrorCodeActive()) rc = 1;
   }
   if (setup_b) HYPRE_ParVectorDestroy(setup_b);
   if (setup_x) HYPRE_ParVectorDestroy(setup_x);
   if (direct && hypredrv_DistributedErrorStateSync(comm)) rc = 1;
   if (!rc)
   {
      args->base.is_setup = 1;
      rt->setup_matrix    = A;
   }
   return rc;
}

static bool
NestedDirectFailed(MPI_Comm comm, HYPRE_Vector x)
{
   if (!hypredrv_DistributedErrorStateSync(comm)) return false;
   /* MGR may clear hypre errors and continue the cycle. Keep our error latch
    * and prevent a partial correction from reaching the parent. */
   if (x) HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)x, 0.0);
   return true;
}

HYPRE_Int
hypredrv_NestedKrylovSolve(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x)
{
   NestedKrylov_args *args = (NestedKrylov_args *)solver;
   if (!args || !args->runtime)
      return SOLVER_FAIL(1, ERROR_INVALID_VAL,
                         "Nested solver solve called with invalid solver");
   NestedKrylovRuntime *rt     = args->runtime;
   bool                 direct = rt->solver->ops->direct != NULL;
   /* MGR component reuse can skip this child's setup after rebuilding its
    * operator, which leaves setup_matrix dangling. Read only the matrix given
    * to this call; setup_matrix stands in for callers that still own it. */
   if (!A) A = rt->setup_matrix;
   MPI_Comm comm = NestedDirectComm(rt, A);
   if (!args->base.is_setup || !rt->setup_matrix || !A)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Nested solver solve requires successful setup");
      if (!direct) return 1;
   }
   if (direct && NestedDirectFailed(comm, x)) return 1;
   HYPRE_Int rc   = rt->solver->ops->solve(rt->solver->native, (HYPRE_ParCSRMatrix)A,
                                           (HYPRE_ParVector)b, (HYPRE_ParVector)x);
   HYPRE_Int herr = HYPRE_GetError();
   if (direct)
   {
      if (rc || herr)
         hypredrv_ErrorFail(ERROR_INVALID_SOLVER,
                            "Nested direct solver application failed (code %d)",
                            (int)(rc ? rc : herr));
      return NestedDirectFailed(comm, x) ? 1 : rc;
   }
   if (herr && !(herr & ~HYPRE_ERROR_CONV))
   {
      hypredrv_HypreClearConvergenceErrors();
      return 0;
   }
   return rc;
}

void
hypredrv_NestedKrylovRelease(NestedKrylov_args *args)
{
   if (!args) return;
   NestedKrylovRuntime *rt = args->runtime;
   if (rt && rt->solver->ops->direct && hypredrv_DirectRelease(rt->solver->native))
   {
      args->base.is_setup = 0;
      rt->setup_matrix    = NULL;
      return;
   }
   hypredrv_NestedKrylovDestroy(args);
}

void
hypredrv_NestedKrylovDestroy(NestedKrylov_args *args)
{
   if (!args) return;
   if (args->runtime)
   {
      /* Configuration teardown reaches this outside the hierarchy's precision guard. */
      HYPRE_Precision previous = hypredrv_PrecisionPush(args->runtime->precision);
      hypredrv_SolverDestroy(&args->runtime->solver);
      if (args->runtime->precon) hypredrv_PreconDestroy(&args->runtime->precon, NULL, 0);
      hypredrv_PrecisionPop(previous);
      free(args->runtime);
      args->runtime = NULL;
   }
   args->base.is_setup = 0;
   hypredrv_PreconArgsDestroyRuntimeState(&args->precon);
}
