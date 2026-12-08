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
/* The BiCGSTAB convergence query is only declared in hypre's internal headers. */
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
#include "_hypre_krylov.h"
#else
#include "krylov.h"
#endif
#include "_hypre_parcsr_mv.h"
#if !HYPRE_CHECK_MIN_VERSION(30100, 1)
#include "_hypre_utilities.h" // for hypre_Solver
#endif
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "internal/presets.h"
#include "logging.h"

static HYPRE_Int
PreconSetupNoop(HYPRE_Solver solver, HYPRE_ParCSRMatrix A, HYPRE_ParVector b,
                HYPRE_ParVector x)
{
   (void)solver;
   (void)A;
   (void)b;
   (void)x;
   return 0;
}

static int
SolverLinearSystemID(const Stats *stats)
{
   return stats ? hypredrv_StatsGetLinearSystemID(stats) : 0;
}

enum
{
   SOLVER_CAP_DIRECT = 1
};

/* The multi-precision C API promotes scalar inputs and selects output
 * storage from hypre's active precision. Match both callback signatures. */
#ifdef HYPRE_MIXED_PRECISION
typedef hypre_long_double SolverTolArg;
typedef void              SolverNormValue;
#else
typedef HYPRE_Real SolverTolArg;
typedef HYPRE_Real SolverNormValue;
#endif

typedef struct SolverOps_struct
{
   void (*set_defaults)(solver_args *);
   YAMLGetValidKeysFunc   get_keys;
   YAMLGetValidValuesFunc get_values;
   const FieldOffsetMap  *fields;
   unsigned               capabilities;
   const DirectBackend   *direct_backend;
   bool (*parse)(void *, YAMLnode *, const YAMLnode *);
   void (*create)(MPI_Comm, const solver_args *, HYPRE_Solver *);
   HYPRE_Int (*set_precond)(HYPRE_Solver, HYPRE_PtrToParSolverFcn,
                            HYPRE_PtrToParSolverFcn, HYPRE_Solver);
   HYPRE_Int (*setup)(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector, HYPRE_ParVector);
   HYPRE_Int (*solve)(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector, HYPRE_ParVector);
   HYPRE_Int (*destroy)(HYPRE_Solver);
   HYPRE_Int (*set_reference)(HYPRE_Solver, HYPRE_ParVector);
   HYPRE_Int (*set_tol)(HYPRE_Solver, SolverTolArg);
   HYPRE_Int (*get_num_iterations)(HYPRE_Solver, HYPRE_Int *);
   HYPRE_Int (*get_converged)(HYPRE_Solver, HYPRE_Int *);
   HYPRE_Int (*get_final_rel_res_norm)(HYPRE_Solver, SolverNormValue *);
} SolverOps;

struct hypredrv_Solver_struct
{
   const SolverOps *ops;
   HYPRE_Solver     native;
   MPI_Comm         comm;
   solver_t         method;
   /* Relative tolerance of the configured stopping rule, or a negative value
    * when stricter criteria (min_iter, non-L2 norm, relative change, residual,
    * or convergence-factor tolerances) make the L2 residual alone an
    * insufficient convergence test. */
   HYPRE_Real convergence_tol;
   /* Set by SolverSolve when the Krylov state is inconsistent (flag zero, or a
    * final norm above tolerance, e.g. after an early exit from an exact start
    * that leaves the previous solve's counters behind) and the verified L2
    * relative residual meets convergence_tol without error. */
   bool converged_by_residual;
   /* Verified L2 relative residual recorded alongside converged_by_residual,
    * or negative when the Krylov solver's own final norm is authoritative. */
   HYPRE_Real verified_rel_norm;
};

/* The Krylov flag stays zero when a solve ends without a converging iteration,
 * e.g. from an exact initial guess. Record the tolerance that defines
 * convergence so SolverSolve can verify that case against the true residual.
 * Non-default criteria keep the Krylov solver's own flag. */
static HYPRE_Real
SolverConvergenceTolerance(solver_t method, const solver_args *args)
{
   switch (method)
   {
      case SOLVER_PCG:
         return (!args->pcg.two_norm || args->pcg.stop_crit || args->pcg.rel_change ||
                 args->pcg.residual_tol > 0.0 || args->pcg.conv_fac_tol > 0.0)
                   ? -1.0
                   : args->pcg.relative_tol;
      case SOLVER_GMRES:
         return (args->gmres.min_iter > 0 || args->gmres.stop_crit ||
                 args->gmres.rel_change || args->gmres.conv_fac_tol > 0.0)
                   ? -1.0
                   : args->gmres.relative_tol;
      case SOLVER_FGMRES:
         return (args->fgmres.min_iter > 0) ? -1.0 : args->fgmres.relative_tol;
      case SOLVER_BICGSTAB:
         return (args->bicgstab.min_iter > 0 || args->bicgstab.stop_crit ||
                 args->bicgstab.conv_fac_tol > 0.0)
                   ? -1.0
                   : args->bicgstab.relative_tol;
      case SOLVER_DSUPERLU:
         return args->dsuperlu.common.relative_tol;
      case SOLVER_MUMPS:
         return args->mumps.common.relative_tol;
      default:
         return -1.0;
   }
}

typedef struct NestedKrylovRuntime_struct
{
   const SolverOps *ops;
   MPI_Comm         comm;
   HYPRE_Solver     solver;
   HYPRE_Precon     precon;
   HYPRE_Matrix     setup_matrix;
} NestedKrylovRuntime;

#define PCG_FIELDS(_X, _p)                                   \
   _X(_p, max_iter, hypredrv_FieldTypeNonNegIntSet, 100)     \
   _X(_p, two_norm, hypredrv_FieldTypeIntSet, 1)             \
   _X(_p, stop_crit, hypredrv_FieldTypeIntSet, 0)            \
   _X(_p, rel_change, hypredrv_FieldTypeIntSet, 0)           \
   _X(_p, print_level, hypredrv_FieldTypeIntSet, 1)          \
   _X(_p, recompute_res, hypredrv_FieldTypeIntSet, 0)        \
   _X(_p, relative_tol, hypredrv_FieldTypeDoubleSet, 1.0e-6) \
   _X(_p, absolute_tol, hypredrv_FieldTypeDoubleSet, 0.0)    \
   _X(_p, residual_tol, hypredrv_FieldTypeDoubleSet, 0.0)    \
   _X(_p, conv_fac_tol, hypredrv_FieldTypeDoubleSet, 0.0)

#define PCG_NUM_FIELDS (sizeof(PCG_field_offset_map) / sizeof(PCG_field_offset_map[0]))

// clang-format off
DEFINE_FIELD_OFFSET_MAP4(PCG)
DEFINE_GET_VALID_KEYS_FUNC(hypredrv_PCGGetValidKeys, PCG_NUM_FIELDS,
                          PCG_field_offset_map)

static void
SolverPCGSetDefaults(solver_args *args)
{
   PCG_args *_args = &args->pcg;
   PCG_FIELDS(ADD_FIELD_DEFAULT_ENTRY4, PCG)
}
// clang-format on

StrIntMapArray
hypredrv_PCGGetValidValues(const char *key)
{
   if (!strcmp(key, "two_norm") || !strcmp(key, "stop_crit") ||
       !strcmp(key, "rel_change"))
   {
      return STR_INT_MAP_ARRAY_CREATE_ON_OFF();
   }

   return STR_INT_MAP_ARRAY_VOID();
}

static void
SolverPCGCreate(MPI_Comm comm, const solver_args *options, HYPRE_Solver *solver_ptr)
{
   const PCG_args *args   = &options->pcg;
   HYPRE_Solver    solver = NULL;

   HYPRE_ParCSRPCGCreate(comm, &solver);
   HYPRE_PCGSetMaxIter(solver, args->max_iter);
   HYPRE_PCGSetTwoNorm(solver, args->two_norm);
   HYPRE_PCGSetStopCrit(solver, args->stop_crit);
   HYPRE_PCGSetRelChange(solver, args->rel_change);
   HYPRE_PCGSetPrintLevel(solver, args->print_level);
   HYPRE_PCGSetRecomputeResidual(solver, args->recompute_res);
   HYPRE_PCGSetTol(solver, args->relative_tol);
   HYPRE_PCGSetAbsoluteTol(solver, args->absolute_tol);
   HYPRE_PCGSetResidualTol(solver, args->residual_tol);
   HYPRE_PCGSetConvergenceFactorTol(solver, args->conv_fac_tol);

   *solver_ptr = solver;
}

#define GMRES_FIELDS(_X, _p)                                 \
   _X(_p, min_iter, hypredrv_FieldTypeIntSet, 0)             \
   _X(_p, max_iter, hypredrv_FieldTypeNonNegIntSet, 300)     \
   _X(_p, stop_crit, hypredrv_FieldTypeIntSet, 0)            \
   _X(_p, skip_real_res_check, hypredrv_FieldTypeIntSet, 0)  \
   _X(_p, krylov_dim, hypredrv_FieldTypePositiveIntSet, 30)  \
   _X(_p, rel_change, hypredrv_FieldTypeIntSet, 0)           \
   _X(_p, logging, hypredrv_FieldTypeIntSet, 1)              \
   _X(_p, print_level, hypredrv_FieldTypeIntSet, 1)          \
   _X(_p, relative_tol, hypredrv_FieldTypeDoubleSet, 1.0e-6) \
   _X(_p, absolute_tol, hypredrv_FieldTypeDoubleSet, 0.0)    \
   _X(_p, conv_fac_tol, hypredrv_FieldTypeDoubleSet, 0.0)

#define GMRES_NUM_FIELDS \
   (sizeof(GMRES_field_offset_map) / sizeof(GMRES_field_offset_map[0]))

// clang-format off
DEFINE_FIELD_OFFSET_MAP4(GMRES)
DEFINE_GET_VALID_KEYS_FUNC(hypredrv_GMRESGetValidKeys, GMRES_NUM_FIELDS,
                          GMRES_field_offset_map)

static void
SolverGMRESSetDefaults(solver_args *args)
{
   GMRES_args *_args = &args->gmres;
   GMRES_FIELDS(ADD_FIELD_DEFAULT_ENTRY4, GMRES)
}
// clang-format on

StrIntMapArray
hypredrv_GMRESGetValidValues(const char *key)
{
   if (!strcmp(key, "skip_real_res_check") || !strcmp(key, "rel_change"))
   {
      return STR_INT_MAP_ARRAY_CREATE_ON_OFF();
   }
   else
   {
      return STR_INT_MAP_ARRAY_VOID();
   }
}

static void
SolverGMRESCreate(MPI_Comm comm, const solver_args *options, HYPRE_Solver *solver_ptr)
{
   const GMRES_args *args   = &options->gmres;
   HYPRE_Solver      solver = NULL;

   HYPRE_ParCSRGMRESCreate(comm, &solver);
   HYPRE_GMRESSetMinIter(solver, args->min_iter);
   HYPRE_GMRESSetMaxIter(solver, args->max_iter);
   HYPRE_GMRESSetStopCrit(solver, args->stop_crit);
   HYPRE_GMRESSetSkipRealResidualCheck(solver, args->skip_real_res_check);
   HYPRE_GMRESSetKDim(solver, args->krylov_dim);
   HYPRE_GMRESSetRelChange(solver, args->rel_change);
   HYPRE_GMRESSetLogging(solver, args->logging);
   HYPRE_GMRESSetPrintLevel(solver, args->print_level);
   HYPRE_GMRESSetTol(solver, args->relative_tol);
   HYPRE_GMRESSetAbsoluteTol(solver, args->absolute_tol);
   HYPRE_GMRESSetConvergenceFactorTol(solver, args->conv_fac_tol);

   *solver_ptr = solver;
}

#define FGMRES_FIELDS(_X, _p)                                \
   _X(_p, min_iter, hypredrv_FieldTypeIntSet, 0)             \
   _X(_p, max_iter, hypredrv_FieldTypeNonNegIntSet, 300)     \
   _X(_p, krylov_dim, hypredrv_FieldTypePositiveIntSet, 30)  \
   _X(_p, logging, hypredrv_FieldTypeIntSet, 1)              \
   _X(_p, print_level, hypredrv_FieldTypeIntSet, 1)          \
   _X(_p, relative_tol, hypredrv_FieldTypeDoubleSet, 1.0e-6) \
   _X(_p, absolute_tol, hypredrv_FieldTypeDoubleSet, 0.0)

#define FGMRES_NUM_FIELDS \
   (sizeof(FGMRES_field_offset_map) / sizeof(FGMRES_field_offset_map[0]))

// clang-format off
DEFINE_FIELD_OFFSET_MAP4(FGMRES)
DEFINE_GET_VALID_KEYS_FUNC(hypredrv_FGMRESGetValidKeys, FGMRES_NUM_FIELDS,
                          FGMRES_field_offset_map)
hypredrv_DEFINE_VOID_GET_VALID_VALUES_FUNC(hypredrv_FGMRES)

static void
SolverFGMRESSetDefaults(solver_args *args)
{
   FGMRES_args *_args = &args->fgmres;
   FGMRES_FIELDS(ADD_FIELD_DEFAULT_ENTRY4, FGMRES)
}
// clang-format on

static void
SolverFGMRESCreate(MPI_Comm comm, const solver_args *options, HYPRE_Solver *solver_ptr)
{
   const FGMRES_args *args   = &options->fgmres;
   HYPRE_Solver       solver = NULL;

   HYPRE_ParCSRFlexGMRESCreate(comm, &solver);
   HYPRE_FlexGMRESSetMinIter(solver, args->min_iter);
   HYPRE_FlexGMRESSetMaxIter(solver, args->max_iter);
   HYPRE_FlexGMRESSetKDim(solver, args->krylov_dim);
   HYPRE_FlexGMRESSetLogging(solver, args->logging);
   HYPRE_FlexGMRESSetPrintLevel(solver, args->print_level);
   HYPRE_FlexGMRESSetTol(solver, args->relative_tol);
   HYPRE_FlexGMRESSetAbsoluteTol(solver, args->absolute_tol);

   *solver_ptr = solver;
}

#define BiCGSTAB_FIELDS(_X, _p)                              \
   _X(_p, min_iter, hypredrv_FieldTypeIntSet, 0)             \
   _X(_p, max_iter, hypredrv_FieldTypeNonNegIntSet, 100)     \
   _X(_p, stop_crit, hypredrv_FieldTypeIntSet, 0)            \
   _X(_p, logging, hypredrv_FieldTypeIntSet, 1)              \
   _X(_p, print_level, hypredrv_FieldTypeIntSet, 1)          \
   _X(_p, relative_tol, hypredrv_FieldTypeDoubleSet, 1.0e-6) \
   _X(_p, absolute_tol, hypredrv_FieldTypeDoubleSet, 0.0)    \
   _X(_p, conv_fac_tol, hypredrv_FieldTypeDoubleSet, 0.0)

#define BiCGSTAB_NUM_FIELDS \
   (sizeof(BiCGSTAB_field_offset_map) / sizeof(BiCGSTAB_field_offset_map[0]))

// clang-format off
DEFINE_FIELD_OFFSET_MAP4(BiCGSTAB)
DEFINE_GET_VALID_KEYS_FUNC(hypredrv_BiCGSTABGetValidKeys, BiCGSTAB_NUM_FIELDS,
                          BiCGSTAB_field_offset_map)
hypredrv_DEFINE_VOID_GET_VALID_VALUES_FUNC(hypredrv_BiCGSTAB)

static void
SolverBiCGSTABSetDefaults(solver_args *args)
{
   BiCGSTAB_args *_args = &args->bicgstab;
   BiCGSTAB_FIELDS(ADD_FIELD_DEFAULT_ENTRY4, BiCGSTAB)
}
// clang-format on

static void
SolverBiCGSTABCreate(MPI_Comm comm, const solver_args *options, HYPRE_Solver *solver_ptr)
{
   const BiCGSTAB_args *args   = &options->bicgstab;
   HYPRE_Solver         solver = NULL;

   HYPRE_ParCSRBiCGSTABCreate(comm, &solver);
   HYPRE_BiCGSTABSetMinIter(solver, args->min_iter);
   HYPRE_BiCGSTABSetMaxIter(solver, args->max_iter);
   HYPRE_BiCGSTABSetStopCrit(solver, args->stop_crit);
   HYPRE_BiCGSTABSetLogging(solver, args->logging);
   HYPRE_BiCGSTABSetPrintLevel(solver, args->print_level);
   HYPRE_BiCGSTABSetTol(solver, args->relative_tol);
   HYPRE_BiCGSTABSetAbsoluteTol(solver, args->absolute_tol);
   HYPRE_BiCGSTABSetConvergenceFactorTol(solver, args->conv_fac_tol);

   *solver_ptr = solver;
}

static HYPRE_Int
SolverBiCGSTABGetConverged(HYPRE_Solver solver, HYPRE_Int *converged)
{
   /* hypre does not expose HYPRE_BiCGSTABGetConverged; use the internal API. */
   return hypre_BiCGSTABGetConverged(solver, converged);
}

static void
SolverDSuperLUDefaults(solver_args *args)
{
   hypredrv_DSuperLUDefaults(&args->dsuperlu);
}

static void
SolverMUMPSDefaults(solver_args *args)
{
   hypredrv_MUMPSDefaults(&args->mumps);
}

static void
SolverDSuperLUCreate(MPI_Comm comm, const solver_args *args, HYPRE_Solver *solver)
{
   (void)comm;
   *solver = NULL;
   if (hypredrv_DSuperLUValidate(&args->dsuperlu))
      hypredrv_DirectCreate(&hypredrv_DSuperLUBackend, &args->dsuperlu.common,
                            &args->dsuperlu, sizeof(args->dsuperlu), solver);
}

static void
SolverMUMPSCreate(MPI_Comm comm, const solver_args *args, HYPRE_Solver *solver)
{
   (void)comm;
   *solver = NULL;
   if (hypredrv_MUMPSValidate(&args->mumps))
      hypredrv_DirectCreate(&hypredrv_MUMPSBackend, &args->mumps.common, &args->mumps,
                            sizeof(args->mumps), solver);
}

static const SolverOps solver_ops[] = {
   [SOLVER_PCG] =
      {
         .set_defaults           = SolverPCGSetDefaults,
         .get_keys               = hypredrv_PCGGetValidKeys,
         .get_values             = hypredrv_PCGGetValidValues,
         .fields                 = PCG_field_offset_map,
         .create                 = SolverPCGCreate,
         .set_precond            = HYPRE_ParCSRPCGSetPrecond,
         .setup                  = HYPRE_ParCSRPCGSetup,
         .solve                  = HYPRE_ParCSRPCGSolve,
         .destroy                = HYPRE_ParCSRPCGDestroy,
         .set_tol                = HYPRE_PCGSetTol,
         .get_num_iterations     = HYPRE_PCGGetNumIterations,
         .get_converged          = HYPRE_PCGGetConverged,
         .get_final_rel_res_norm = HYPRE_PCGGetFinalRelativeResidualNorm,
      },
   [SOLVER_GMRES] =
      {
         .set_defaults = SolverGMRESSetDefaults,
         .get_keys     = hypredrv_GMRESGetValidKeys,
         .get_values   = hypredrv_GMRESGetValidValues,
         .fields       = GMRES_field_offset_map,
         .create       = SolverGMRESCreate,
         .set_precond  = HYPRE_ParCSRGMRESSetPrecond,
         .setup        = HYPRE_ParCSRGMRESSetup,
         .solve        = HYPRE_ParCSRGMRESSolve,
         .destroy      = HYPRE_ParCSRGMRESDestroy,
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
         .set_reference = HYPRE_ParCSRGMRESSetRefSolution,
#endif
         .set_tol                = HYPRE_GMRESSetTol,
         .get_num_iterations     = HYPRE_GMRESGetNumIterations,
         .get_converged          = HYPRE_GMRESGetConverged,
         .get_final_rel_res_norm = HYPRE_GMRESGetFinalRelativeResidualNorm,
      },
   [SOLVER_FGMRES] =
      {
         .set_defaults           = SolverFGMRESSetDefaults,
         .get_keys               = hypredrv_FGMRESGetValidKeys,
         .get_values             = hypredrv_FGMRESGetValidValues,
         .fields                 = FGMRES_field_offset_map,
         .create                 = SolverFGMRESCreate,
         .set_precond            = HYPRE_ParCSRFlexGMRESSetPrecond,
         .setup                  = HYPRE_ParCSRFlexGMRESSetup,
         .solve                  = HYPRE_ParCSRFlexGMRESSolve,
         .destroy                = HYPRE_ParCSRFlexGMRESDestroy,
         .set_tol                = HYPRE_FlexGMRESSetTol,
         .get_num_iterations     = HYPRE_FlexGMRESGetNumIterations,
         .get_converged          = HYPRE_FlexGMRESGetConverged,
         .get_final_rel_res_norm = HYPRE_FlexGMRESGetFinalRelativeResidualNorm,
      },
   [SOLVER_BICGSTAB] =
      {
         .set_defaults           = SolverBiCGSTABSetDefaults,
         .get_keys               = hypredrv_BiCGSTABGetValidKeys,
         .get_values             = hypredrv_BiCGSTABGetValidValues,
         .fields                 = BiCGSTAB_field_offset_map,
         .create                 = SolverBiCGSTABCreate,
         .set_precond            = HYPRE_ParCSRBiCGSTABSetPrecond,
         .setup                  = HYPRE_ParCSRBiCGSTABSetup,
         .solve                  = HYPRE_ParCSRBiCGSTABSolve,
         .destroy                = HYPRE_ParCSRBiCGSTABDestroy,
         .set_tol                = HYPRE_BiCGSTABSetTol,
         .get_num_iterations     = HYPRE_BiCGSTABGetNumIterations,
         .get_converged          = SolverBiCGSTABGetConverged,
         .get_final_rel_res_norm = HYPRE_BiCGSTABGetFinalRelativeResidualNorm,
      },
   [SOLVER_DSUPERLU] =
      {
         .capabilities   = SOLVER_CAP_DIRECT,
         .direct_backend = &hypredrv_DSuperLUBackend,
         .set_defaults   = SolverDSuperLUDefaults,
         .parse          = hypredrv_DSuperLUParse,
         .get_keys       = hypredrv_DSuperLUGetValidKeys,
         .get_values     = hypredrv_DSuperLUGetValidValues,
         .create         = SolverDSuperLUCreate,
         .setup          = hypredrv_DirectSetup,
         .solve          = hypredrv_DirectSolve,
         .destroy        = hypredrv_DirectDestroy,
      },
   [SOLVER_MUMPS] =
      {
         .capabilities   = SOLVER_CAP_DIRECT,
         .direct_backend = &hypredrv_MUMPSBackend,
         .set_defaults   = SolverMUMPSDefaults,
         .parse          = hypredrv_MUMPSParse,
         .get_keys       = hypredrv_MUMPSGetValidKeys,
         .get_values     = hypredrv_MUMPSGetValidValues,
         .create         = SolverMUMPSCreate,
         .setup          = hypredrv_DirectSetup,
         .solve          = hypredrv_DirectSolve,
         .destroy        = hypredrv_DirectDestroy,
      },
};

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

static const SolverOps *
SolverOpsLookup(solver_t method)
{
   if ((unsigned)method >= (unsigned)(sizeof(solver_ops) / sizeof(solver_ops[0])) ||
       !solver_ops[method].setup)
   {
      return NULL;
   }

   return &solver_ops[method];
}

bool
hypredrv_SolverIsDirect(solver_t method)
{
   const SolverOps *ops = SolverOpsLookup(method);
   return (ops && (ops->capabilities & SOLVER_CAP_DIRECT)) != 0;
}

bool
hypredrv_SolverValidateAvailable(solver_t method)
{
   const SolverOps *ops = SolverOpsLookup(method);
   if (!ops || !ops->direct_backend || ops->direct_backend->available) return true;
   hypredrv_ErrorCodeSet(ERROR_MISSING_LIB);
   hypredrv_ErrorMsgAdd("%s requires a build with %s=ON", ops->direct_backend->name,
                        ops->direct_backend->enable_option);
   return false;
}

/* These settings select MPI collective paths in setup, apply, and release. */
bool
hypredrv_SolverOptionsAgree(MPI_Comm comm, solver_t method, const solver_args *args)
{
   int selection[] = {(int)method, 0, 0};
   if (method == SOLVER_DSUPERLU) selection[1] = (int)args->dsuperlu.common.reuse;
   if (method == SOLVER_MUMPS)
   {
      selection[1] = (int)args->mumps.common.reuse;
      selection[2] = args->mumps.matrix_type;
   }
   if (hypredrv_RanksAgreeOnInts(comm, selection, 3) &&
       (method != SOLVER_DSUPERLU ||
        hypredrv_DSuperLUOptionsAgree(comm, &args->dsuperlu)))
      return true;
   hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
   hypredrv_ErrorMsgAdd(
      "Solver method and collective direct solver options must agree across ranks");
   return false;
}

StrIntMapArray
hypredrv_SolverGetValidTypeIntMap(void)
{
   static StrIntMap map[] = {
      {"pcg", (int)SOLVER_PCG},           {"gmres", (int)SOLVER_GMRES},
      {"fgmres", (int)SOLVER_FGMRES},     {"bicgstab", (int)SOLVER_BICGSTAB},
      {"dsuperlu", (int)SOLVER_DSUPERLU}, {"mumps", (int)SOLVER_MUMPS},
   };

   return STR_INT_MAP_ARRAY_CREATE(map);
}

StrArray
hypredrv_SolverGetValidKeys(void)
{
   static const char *keys[sizeof(solver_ops) / sizeof(solver_ops[0])];
   StrIntMapArray     methods = hypredrv_SolverGetValidTypeIntMap();
   for (size_t i = 0; i < methods.size; i++)
   {
      keys[i] = methods.data[i].str;
   }
   return STR_ARRAY_CREATE(keys);
}

/*-----------------------------------------------------------------------------
 * SolverArgsSetDefaultsForMethod
 *
 * Convenience helper for callers that need per-method defaults without constructing
 * fake YAML nodes (e.g., value-only `solver: gmres`).
 *-----------------------------------------------------------------------------*/

void
hypredrv_SolverArgsSetDefaultsForMethod(solver_t method, solver_args *args)
{
   const SolverOps *ops;

   if (!args)
   {
      return;
   }

   ops = SolverOpsLookup(method);
   if (!ops)
   {
      return;
   }

   ops->set_defaults(args);
}

/* Both ingress paths select the method and stage fresh storage before parsing. */
static bool
SolverParseBody(const SolverOps *ops, solver_args *args, YAMLnode *body,
                const YAMLnode *ignored_child)
{
   ops->set_defaults(args);
   YAML_NODE_SET_VALID(body);
   if (ops->parse)
   {
      if (body->val[0])
      {
         body->valid = YAML_NODE_INVALID_VAL;
         hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
         hypredrv_ErrorMsgAdd("Solver method '%s' expects a mapping of options",
                              body->key);
         return false;
      }
      return ops->parse(args, body, ignored_child);
   }
   if ((body->children || body->val[0]) &&
       !hypredrv_YAMLSetArgsGeneric(args, body, ops->get_keys(), ops->get_values,
                                    ops->fields, ignored_child))
      return false;
   if (hypredrv_ErrorCodeActive()) return false;
   return true;
}

/* A mapping section must hold exactly one method key besides ignored_child. */
static YAMLnode *
SolverFindMethodChild(YAMLnode *section, const YAMLnode *ignored_child)
{
   YAMLnode *body = NULL;
   YAML_NODE_ITERATE(section, child)
   {
      if (child == ignored_child) continue;
      if (body)
      {
         hypredrv_ErrorCodeSet(ERROR_EXTRA_KEY);
         hypredrv_ErrorMsgAddExtraKey(child->key);
         return NULL;
      }
      body = child;
   }
   if (!body)
   {
      hypredrv_ErrorCodeSet(ERROR_MISSING_SOLVER);
   }
   return body;
}

static bool
SolverResolveScalarType(StrIntMapArray types, YAMLnode *node, int *selected)
{
   if (hypredrv_StrIntMapArrayLookup(types, node->val, selected)) return true;

   node->avail_vals = types;
   YAML_NODE_SET_INVALID_VAL(node);
   hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
   hypredrv_ErrorMsgAdd("Unknown solver type: '%s'", node->val);
   return false;
}

static bool
SolverResolveMethodKey(StrIntMapArray types, YAMLnode *body, int *selected)
{
   /* Method keys use their literal schema names; numeric values are allowed
    * only in the scalar section syntax. Bind the selected operations here. */
   for (size_t i = 0; i < types.size; i++)
   {
      if (!strcmp(body->key, types.data[i].str))
      {
         *selected = types.data[i].num;
         return true;
      }
   }
   body->avail_keys = hypredrv_SolverGetValidKeys();
   YAML_NODE_SET_INVALID_KEY(body);
   hypredrv_ErrorCodeSet(ERROR_INVALID_KEY);
   hypredrv_ErrorMsgAdd("Unknown solver type: '%s'", body->key);
   return false;
}

/* The scalar form (`solver: gmres`) uses method defaults with printing off. */
static void
SolverSetScalarDefaults(const SolverOps *ops, solver_t method, solver_args *args)
{
   ops->set_defaults(args);
   switch (method)
   {
      case SOLVER_PCG:
         args->pcg.print_level = 0;
         break;
      case SOLVER_GMRES:
         args->gmres.print_level = 0;
         break;
      case SOLVER_FGMRES:
         args->fgmres.print_level = 0;
         break;
      case SOLVER_BICGSTAB:
         args->bicgstab.print_level = 0;
         break;
      default:
         break;
   }
}

/* MGR treats a nested solver's arguments as a hypre_Solver and reads fields of
 * hypre's solver data from them. Those reads land past the active member of the
 * union, so every byte must be defined. A {0} initializer need not clear the
 * bytes past a union's first member. */
static void
SolverArgsClear(solver_args *args)
{
   memset(args, 0, sizeof(*args));
}

bool
hypredrv_SolverSetArgsFromYAML(solver_t *method, solver_args *args, YAMLnode *node,
                               const YAMLnode *ignored_child)
{
   if (!method || !args || !node)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Invalid solver configuration arguments");
      return false;
   }
   if (hypredrv_ErrorCodeActive()) return false;

   bool      section = strcmp(node->key, "solver") == 0;
   bool      scalar  = (section && node->val[0]) != 0;
   YAMLnode *body    = node;
   if (section)
   {
      YAML_NODE_SET_VALID(node);
      if (!scalar)
      {
         body = SolverFindMethodChild(node, ignored_child);
         if (!body) return false;
      }
   }

   StrIntMapArray types    = hypredrv_SolverGetValidTypeIntMap();
   int            selected = -1;
   if (scalar ? !SolverResolveScalarType(types, node, &selected)
              : !SolverResolveMethodKey(types, body, &selected))
   {
      return false;
   }

   const SolverOps *ops = &solver_ops[selected];
   solver_args      parsed;
   SolverArgsClear(&parsed);
   if (scalar) SolverSetScalarDefaults(ops, (solver_t)selected, &parsed);
   else if (!SolverParseBody(ops, &parsed, body, ignored_child)) return false;
   *method = (solver_t)selected;
   memcpy(args, &parsed, sizeof(*args));
   return true;
}

bool
hypredrv_SolverArgsFromPreset(const char *name, solver_t *method, solver_args *args)
{
   if (!name || !method || !args)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Invalid solver preset arguments");
      return false;
   }
   if (hypredrv_ErrorCodeActive()) return false;

   int         selected;
   solver_args parsed;
   bool        valid = true;
   SolverArgsClear(&parsed);
   if (hypredrv_StrIntMapArrayLookup(hypredrv_SolverGetValidTypeIntMap(), name,
                                     &selected))
   {
      solver_ops[selected].set_defaults(&parsed);
   }
   else
   {
      YAMLtree *tree = NULL;
      YAMLnode *body =
         hypredrv_PresetLoadTypeNode(name, HYPREDRV_PRESET_SOLVER, &tree, &selected);
      valid =
         ((body && SolverParseBody(&solver_ops[selected], &parsed, body, NULL)) != 0);
      if (tree) hypredrv_YAMLtreeValidate(tree);
      hypredrv_YAMLtreeDestroy(&tree);
   }
   if (!valid || hypredrv_ErrorCodeActive()) return false;
   *method = (solver_t)selected;
   memcpy(args, &parsed, sizeof(*args));
   return true;
}

/*-----------------------------------------------------------------------------
 * Relative tolerance updates
 *-----------------------------------------------------------------------------*/

void
hypredrv_SolverArgsSetRelativeTol(solver_t method, solver_args *args, HYPRE_Real tol)
{
   if (!args) return;
   switch (method)
   {
      case SOLVER_PCG:
         args->pcg.relative_tol = tol;
         break;
      case SOLVER_GMRES:
         args->gmres.relative_tol = tol;
         break;
      case SOLVER_FGMRES:
         args->fgmres.relative_tol = tol;
         break;
      case SOLVER_BICGSTAB:
         args->bicgstab.relative_tol = tol;
         break;
      case SOLVER_DSUPERLU:
         args->dsuperlu.common.relative_tol = tol;
         break;
      case SOLVER_MUMPS:
         args->mumps.common.relative_tol = tol;
         break;
      default:
         break;
   }
}

void
hypredrv_SolverSetRelativeTol(hypredrv_Solver *solver, HYPRE_Real tol)
{
   if (!solver) return;
   if (solver->ops->set_tol) solver->ops->set_tol(solver->native, tol);
   /* Keep the "other criteria active" sentinel (negative) untouched. */
   if (solver->convergence_tol >= 0.0) solver->convergence_tol = tol;
}

/*-----------------------------------------------------------------------------
 * SolverCreate
 *-----------------------------------------------------------------------------*/

void
hypredrv_SolverCreate(MPI_Comm comm, solver_t method, const solver_args *args,
                      hypredrv_Solver **output)
{
   if (output) *output = NULL;
   if (!output || !args)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      hypredrv_ErrorMsgAdd("Solver creation requires arguments and an output pointer");
      HYPREDRV_LOGF(2, hypredrv_LogRankFromComm(comm), NULL, 0,
                    "solver create failed: %s is NULL", output ? "args" : "solver_ptr");
      return;
   }
   if (hypredrv_ErrorCodeActive()) return;
   const SolverOps *ops = SolverOpsLookup(method);
   if (!ops)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("Invalid solver method: %d", (int)method);
      HYPREDRV_LOGF(2, hypredrv_LogRankFromComm(comm), NULL, 0,
                    "solver create failed: invalid solver method=%d", (int)method);
      return;
   }
   hypredrv_Solver *solver = hypredrv_Calloc(1, sizeof(*solver), "solver runtime");
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      free(solver);
      return;
   }
   solver->ops               = ops;
   solver->comm              = comm;
   solver->method            = method;
   solver->convergence_tol   = SolverConvergenceTolerance(method, args);
   solver->verified_rel_norm = -1.0;
   ops->create(comm, args, &solver->native);
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_ErrorCodeActive() || !solver->native)
   {
      if (!hypredrv_ErrorCodeActive())
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
         hypredrv_ErrorMsgAdd("Solver creation returned no native solver");
      }
      if (solver->native) ops->destroy(solver->native);
      free(solver);
      return;
   }
   *output = solver;
}

/* GMRES alone uses this optional capability. Clearing a reference must also
 * clear the native pointer, so a replaced vector cannot leave a stale borrower. */
static void
SolverSetReference(hypredrv_Solver *solver, HYPRE_IJVector reference)
{
   if (!solver->ops->set_reference) return;
   void *object = NULL;
   if (reference) HYPRE_IJVectorGetObject(reference, &object);
   solver->ops->set_reference(solver->native, (HYPRE_ParVector)object);
}

void
hypredrv_SolverSetupWithReuse(hypredrv_Solver *solver, HYPRE_Precon precon,
                              HYPRE_IJMatrix M, HYPRE_IJVector b, HYPRE_IJVector x,
                              HYPRE_IJVector reference, Stats *stats,
                              int skip_precon_setup)
{
   if (!solver)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("SolverSetup: solver is NULL");
      HYPREDRV_LOG_COMMF(2, hypredrv_IJSystemComm(M, NULL, b, x), NULL, 0,
                         "solver setup failed: solver is NULL");
      return;
   }
   if (!M || !b || !x)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      hypredrv_ErrorMsgAdd("SolverSetup: matrix or vector is NULL");
      HYPREDRV_LOGF(2, hypredrv_LogRankFromComm(solver->comm), NULL, 0,
                    "solver setup failed: matrix or vector is NULL");
      return;
   }
   int  ls_id = SolverLinearSystemID(stats);
   int  rank  = hypredrv_LogEnabled(2) ? hypredrv_LogRankFromComm(solver->comm) : -1;
   char name_buffer[32];
   const char *name =
      hypredrv_StatsGetLogObjectName(stats, name_buffer, sizeof(name_buffer));
   HYPREDRV_LOGF(3, rank, name, ls_id,
                 "solver setup begin (solver=%d precon=%d skip_precon_setup=%d)",
                 (int)solver->method, precon ? (int)precon->method : (int)PRECON_NONE,
                 skip_precon_setup);
   void *matrix = NULL, *rhs = NULL, *solution = NULL;
   HYPRE_IJMatrixGetObject(M, &matrix);
   HYPRE_IJVectorGetObject(b, &rhs);
   HYPRE_IJVectorGetObject(x, &solution);
   bool direct = hypredrv_SolverIsDirect(solver->method);
   if (direct)
   {
      hypredrv_SolverInvalidate(solver);
      if (precon && precon->method != PRECON_NONE)
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
         hypredrv_ErrorMsgAdd("A direct solver requires preconditioner: none");
         return;
      }
      if (!hypredrv_DirectCollectiveOK(solver->comm, matrix != NULL))
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
         hypredrv_ErrorMsgAdd("Direct setup requires an assembled ParCSR matrix");
         return;
      }
      hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_BEGIN, "prec");
   }
   else if (precon)
   {
      precon->stats = skip_precon_setup ? NULL : stats;
      if (skip_precon_setup)
      {
         HYPREDRV_LOGF(3, rank, name, ls_id,
                       "solver setup: detached preconditioner stats (skip_precon_setup)");
      }
      if (!hypredrv_PreconValidateSetup(precon, (HYPRE_ParCSRMatrix)matrix)) return;
      if (precon->method != PRECON_NONE && solver->ops->set_precond)
         solver->ops->set_precond(solver->native, hypredrv_PreconKrylovSolve,
                                  skip_precon_setup ? PreconSetupNoop
                                                    : hypredrv_PreconKrylovSetup,
                                  (HYPRE_Solver)precon);
   }
   SolverSetReference(solver, reference);
   solver->ops->setup(solver->native, (HYPRE_ParCSRMatrix)matrix, (HYPRE_ParVector)rhs,
                      (HYPRE_ParVector)solution);
   if (direct) hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_END, "prec");
   hypredrv_HypreConsumeErrors(solver->comm);
   HYPREDRV_LOGF(3, rank, name, ls_id, "solver setup end");
}

/* Both execution paths have admitted a live runtime and complete IJ system. */
static HYPRE_Int
SolverSolve(hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b, HYPRE_IJVector x,
            HYPRE_IJVector reference, Stats *stats)
{
   void *matrix = NULL, *rhs = NULL, *solution = NULL;
   HYPRE_IJMatrixGetObject(A, &matrix);
   HYPRE_IJVectorGetObject(b, &rhs);
   HYPRE_IJVectorGetObject(x, &solution);
   solver->converged_by_residual = false;
   solver->verified_rel_norm     = -1.0;
   SolverSetReference(solver, reference);
   HYPRE_Int status    = solver->ops->solve(solver->native, (HYPRE_ParCSRMatrix)matrix,
                                            (HYPRE_ParVector)rhs, (HYPRE_ParVector)solution);
   bool      direct    = hypredrv_SolverIsDirect(solver->method);
   HYPRE_Int hypre_err = HYPRE_GetError();
   HYPRE_Int iters     = 0;
   if (!direct) solver->ops->get_num_iterations(solver->native, &iters);
   hypredrv_HypreConsumeErrors(solver->comm);
   hypredrv_StatsIterSet(stats, (int)iters);
   hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_END, "solve");
   if (direct && status) return -1;
   if (solver->convergence_tol >= 0.0)
   {
      HYPRE_Int  native_converged = 0;
      HYPRE_Real norm             = 0.0;
      if (!direct)
      {
         solver->ops->get_converged(solver->native, &native_converged);
         SolverKrylovGetNorm(solver, &norm);
      }
      /* Krylov solvers that return early (zero initial residual, zero RHS) leave
       * the iteration count, flag and final norm of the previous solve behind,
       * so neither can be used to pre-filter. Verify whenever the native state
       * does not already report convergence with a final norm within tolerance. */
      int local_flags[2] = {
         ((hypre_err & ~HYPRE_ERROR_CONV) != 0) || hypredrv_ErrorCodeActive(),
         !native_converged || !(norm >= 0.0 && norm <= solver->convergence_tol),
      };
      int global_flags[2] = {0, 0};
      MPI_Allreduce(local_flags, global_flags, 2, MPI_INT, MPI_LOR, solver->comm);
      if (!global_flags[0] && global_flags[1])
      {
         /* Verify against the true L2 residual so early exits without a valid
          * native residual (e.g. PCG breakdown on iteration 1 with print_level=0)
          * cannot be mistaken for convergence. */
         double         b_norm = NAN, r_norm = NAN;
         HYPRE_IJVector vec_r = NULL;
         hypredrv_LinearSystemComputeVectorNorm(b, "L2", &b_norm);
         hypredrv_LinearSystemComputeResidualNormWork(A, b, x, "L2", &vec_r, &r_norm);
         if (vec_r) HYPRE_IJVectorDestroy(vec_r);
         if (!hypredrv_ErrorCodeActive() && r_norm >= 0.0)
         {
            double rel_r = -1.0;
            if (b_norm > 0.0)
            {
               rel_r = r_norm / b_norm;
            }
            else if (b_norm == 0.0 && r_norm == 0.0)
            {
               rel_r = 0.0;
            }
            if (direct) solver->verified_rel_norm = (HYPRE_Real)rel_r;
            if (rel_r >= 0.0 && rel_r <= (double)solver->convergence_tol)
            {
               solver->converged_by_residual = true;
               solver->verified_rel_norm     = (HYPRE_Real)rel_r;
            }
         }
      }
   }
   return iters;
}

/* The caller opens the "solve" annotation; every path here closes it. */
HYPRE_Int
hypredrv_SolverSolveTimed(hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b,
                          HYPRE_IJVector x, HYPRE_IJVector reference, Stats *stats)
{
   if (!solver)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("SolverSolveOnly: solver is NULL");
      HYPREDRV_LOG_COMMF(2, hypredrv_IJSystemComm(A, NULL, b, x), NULL, 0,
                         "solver solve failed: solver is NULL");
      hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_END, "solve");
      return -1;
   }
   if (!A || !b || !x)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      hypredrv_ErrorMsgAdd("SolverSolveOnly: matrix or vector is NULL");
      HYPREDRV_LOGF(2, hypredrv_LogRankFromComm(solver->comm), NULL, 0,
                    "solver solve failed: matrix or vector is NULL");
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

void
hypredrv_SolverApply(hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b,
                     HYPRE_IJVector x, HYPRE_IJVector reference, Stats *stats)
{
   MPI_Comm    log_comm = hypredrv_IJSystemComm(A, NULL, b, x);
   int         ls_id    = SolverLinearSystemID(stats);
   int         log_rank = -1;
   char        log_name_buf[32];
   const char *log_object_name =
      hypredrv_StatsGetLogObjectName(stats, log_name_buf, sizeof(log_name_buf));
   /* GCOVR_EXCL_BR_START */
   if (hypredrv_LogEnabled(2)) /* GCOVR_EXCL_BR_STOP */
   {
      log_rank = hypredrv_LogRankFromComm(log_comm);
   }
   HYPREDRV_LOGF(3, log_rank, log_object_name, ls_id, "solver apply begin (solver=%d)",
                 solver ? (int)solver->method : -1);

   if (!solver)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("SolverApply: solver is NULL");
      HYPREDRV_LOGF(2, log_rank, log_object_name, ls_id,
                    "solver apply failed: solver is NULL");
      return;
   }

   if (!A || !b || !x)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      hypredrv_ErrorMsgAdd("SolverApply: matrix or vector is NULL");
      HYPREDRV_LOGF(2, log_rank, log_object_name, ls_id,
                    "solver apply failed: matrix or vector is NULL");
      return;
   }

   HYPRE_Int      iters  = 0;
   double         b_norm = NAN, r_norm = NAN, r0_norm = NAN;
   HYPRE_IJVector vec_r = NULL; /* residual work vector shared by both norms */

   /* Compute initial residual norm (absolute L2) before timing the solve */
   hypredrv_LinearSystemComputeResidualNormWork(A, b, x, "L2", &vec_r, &r0_norm);

   hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_BEGIN, "solve");
   hypredrv_StatsInitialResNormSet(stats, r0_norm);

   iters = SolverSolve(solver, A, b, x, reference, stats);

   if (iters < 0)
   {
      if (vec_r)
      {
         HYPRE_IJVectorDestroy(vec_r);
      }
      hypredrv_StatsIterSet(stats, 0);
      HYPREDRV_LOGF(2, log_rank, log_object_name, ls_id,
                    "solver apply failed during solve");
      return;
   }

   /* Compute the real relative residual norm. Note this is not timed */
   hypredrv_LinearSystemComputeVectorNorm(b, "L2", &b_norm);
   hypredrv_LinearSystemComputeResidualNormWork(A, b, x, "L2", &vec_r, &r_norm);
   if (vec_r)
   {
      HYPRE_IJVectorDestroy(vec_r);
   }
   b_norm = (b_norm > 0.0) ? b_norm : 1.0;

   hypredrv_StatsRelativeResNormSet(stats, r_norm / b_norm);
   HYPREDRV_LOGF(3, log_rank, log_object_name, ls_id, "solver apply end (iters=%d)",
                 (int)iters);
}

void
hypredrv_SolverDestroy(hypredrv_Solver **solver_ptr)
{
   if (!solver_ptr || !*solver_ptr) return;
   hypredrv_Solver *solver = *solver_ptr;
   solver->ops->destroy(solver->native);
   free(solver);
   *solver_ptr = NULL;
}

/* Withdraw readiness only. The last solve's convergence flag and residual stay
 * queryable, as they do for Krylov solvers; SolverSolve resets them. */
void
hypredrv_SolverInvalidate(hypredrv_Solver *solver)
{
   if (!solver || !hypredrv_SolverIsDirect(solver->method)) return;
   hypredrv_DirectRelease(solver->native);
}

void
hypredrv_SolverRelease(hypredrv_Solver **active, hypredrv_Solver **kept)
{
   hypredrv_Solver *solver = *active;
   if (!solver) return;
   if (hypredrv_SolverIsDirect(solver->method) && hypredrv_DirectRelease(solver->native))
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
   void *matrix = NULL, *rhs = NULL, *solution = NULL;
   HYPRE_IJMatrixGetObject(A, &matrix);
   HYPRE_IJVectorGetObject(b, &rhs);
   if (x) HYPRE_IJVectorGetObject(x, &solution);
   if (hypredrv_DirectValidateSystem(solver->native, solver->comm, matrix, rhs, solution,
                                     apply))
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
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      hypredrv_ErrorMsgAdd("Convergence query requires a live solver and output pointer");
      return;
   }
   if (solver->converged_by_residual || hypredrv_SolverIsDirect(solver->method))
      *converged = (HYPRE_Int)solver->converged_by_residual;
   else solver->ops->get_converged(solver->native, converged);
}

void
hypredrv_SolverGetFinalRelativeResidualNorm(hypredrv_Solver *solver, HYPRE_Real *norm)
{
   if (!solver || !norm)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      hypredrv_ErrorMsgAdd("Residual query requires a live solver and output pointer");
      return;
   }
   if (solver->converged_by_residual || hypredrv_SolverIsDirect(solver->method))
   {
      *norm = solver->verified_rel_norm;
      return;
   }
   SolverKrylovGetNorm(solver, norm);
}

/* Nested solvers used by MGR smoothers and coarse solves. */

static HYPRE_Int
NestedKrylovDestroyThunk(HYPRE_Solver solver_v)
{
   hypredrv_NestedKrylovDestroy((NestedKrylov_args *)solver_v);
   return 0;
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

static HYPRE_Int
NestedKrylovCreateSetupVector(HYPRE_Matrix A, HYPRE_ParVector *vector_ptr)
{
   MPI_Comm     comm        = MPI_COMM_NULL;
   HYPRE_BigInt global_rows = 0, global_cols = 0;
   HYPRE_BigInt row_start = 0, row_end = -1, col_start = 0, col_end = -1;
   HYPRE_Int    rc = 0;

   if (!A || !vector_ptr)
   {
      return 1;
   }

   rc |= HYPRE_ParCSRMatrixGetComm((HYPRE_ParCSRMatrix)A, &comm);
   rc |= HYPRE_ParCSRMatrixGetDims((HYPRE_ParCSRMatrix)A, &global_rows, &global_cols);
   rc |= HYPRE_ParCSRMatrixGetLocalRange((HYPRE_ParCSRMatrix)A, &row_start, &row_end,
                                         &col_start, &col_end);
   if (!rc)
   {
      /* The vector takes this rank's row range [first, last + 1]. Older hypre
       * keeps (and later frees) the partitioning array it is given; newer
       * releases copy the two values. */
#if defined(hypre_ParVectorOwnsPartitioning)
      HYPRE_BigInt *partitioning = hypre_CTAlloc(HYPRE_BigInt, 2, HYPRE_MEMORY_HOST);
#else
      HYPRE_BigInt  local_partitioning[2];
      HYPRE_BigInt *partitioning = local_partitioning;
#endif
      partitioning[0] = row_start;
      partitioning[1] = row_end + 1;
      rc |= HYPRE_ParVectorCreate(comm, global_rows, partitioning, vector_ptr);
      rc |= hypre_ParVectorInitialize_v2(
         (hypre_ParVector *)*vector_ptr,
         hypre_ParCSRMatrixMemoryLocation((hypre_ParCSRMatrix *)A));
   }

   if (rc && *vector_ptr)
   {
      HYPRE_ParVectorDestroy(*vector_ptr);
      *vector_ptr = NULL;
   }

   return rc;
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

void
hypredrv_NestedKrylovSetDefaultArgs(NestedKrylov_args *args)
{
   if (!args)
   {
      return;
   }

#if HYPRE_CHECK_MIN_VERSION(23100, 9) && !HYPRE_CHECK_MIN_VERSION(30201, 8)
   memset(args->legacy_amg_padding, 0, sizeof(args->legacy_amg_padding));
#endif
   args->base          = (hypredrv_SolverBase){.setup   = hypredrv_NestedKrylovSetup,
                                               .solve   = hypredrv_NestedKrylovSolve,
                                               .destroy = NestedKrylovDestroyThunk};
   args->is_set        = 0;
   args->solver_method = SOLVER_GMRES;
   args->has_precon    = 0;
   args->precon_method = PRECON_NONE;
   args->runtime       = NULL;
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

void
hypredrv_NestedKrylovSetArgsFromYAML(NestedKrylov_args *args, YAMLnode *solver_node)
{
   if (!args || !solver_node)
   {
      return;
   }

   YAMLnode *precon_node = hypredrv_YAMLnodeFindChildByKey(solver_node, "preconditioner");
   solver_t  method;
   solver_args parsed;
   if (!hypredrv_SolverSetArgsFromYAML(&method, &parsed, solver_node, precon_node))
      return;

   precon_t    parsed_method = PRECON_NONE;
   precon_args parsed_precon;
   /* A {0} initializer need not clear union bytes past the first member. */
   memset(&parsed_precon, 0, sizeof(parsed_precon));
   if (precon_node)
   {
      StrIntMapArray types = hypredrv_PreconGetValidTypeIntMap();
      int            selected;
      YAML_NODE_SET_VALID(precon_node);
      if (precon_node->val[0])
      {
         if (!hypredrv_StrIntMapArrayLookup(types, precon_node->val, &selected))
         {
            hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
            hypredrv_ErrorMsgAdd("Unknown nested preconditioner type: '%s'",
                                 precon_node->val);
            precon_node->avail_vals = types;
            YAML_NODE_SET_INVALID_VAL(precon_node);
            goto precon_failure;
         }
         parsed_method = (precon_t)selected;
         hypredrv_PreconArgsSetDefaultsForName(parsed_method, precon_node->val,
                                               &parsed_precon);
      }
      else
      {
         YAMLnode *body = precon_node->children;
         if (!body)
         {
            hypredrv_ErrorCodeSet(ERROR_MISSING_PRECON);
            hypredrv_ErrorMsgAdd("Nested preconditioner type is missing");
            YAML_NODE_SET_INVALID_KEY(precon_node);
            goto precon_failure;
         }
         if (body->next)
         {
            hypredrv_ErrorCodeSet(ERROR_EXTRA_KEY);
            hypredrv_ErrorMsgAddExtraKey(body->next->key);
            YAML_NODE_SET_INVALID_KEY(body->next);
            goto precon_failure;
         }
         if (!hypredrv_StrIntMapArrayLookup(types, body->key, &selected))
         {
            hypredrv_ErrorCodeSet(ERROR_INVALID_KEY);
            hypredrv_ErrorMsgAdd("Unknown nested preconditioner type: '%s'", body->key);
            YAML_NODE_SET_INVALID_KEY(body);
            goto precon_failure;
         }
         parsed_method = (precon_t)selected;
         hypredrv_PreconSetMethodArgs(parsed_method, &parsed_precon, body);
      }
      /* Collect the validity flags assigned by the method parser before any
       * live configuration or native handles can be replaced. */
      hypredrv_YAMLnodeValidate(precon_node);
      if (hypredrv_ErrorCodeActive()) goto precon_failure;
   }

   precon_t effective_precon = (args->has_precon) ? args->precon_method : PRECON_NONE;
   if (precon_node) effective_precon = parsed_method;
   if (hypredrv_SolverIsDirect(method) && effective_precon != PRECON_NONE)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd("A nested direct solver requires preconditioner: none");
      YAML_NODE_SET_INVALID_VAL((precon_node ? precon_node : solver_node));
      goto precon_failure;
   }

   if (!hypredrv_SolverValidateAvailable(method)) goto precon_failure;

   /* Release runtime objects while their original method and arguments remain
    * installed. An omitted preconditioner preserves its existing configuration. */
   hypredrv_NestedKrylovDestroy(args);
   if (precon_node)
   {
      if (args->has_precon)
         hypredrv_PreconArgsDestroyOwnedConfig(args->precon_method, &args->precon);
      args->has_precon    = 1;
      args->precon_method = parsed_method;
      memcpy(&args->precon, &parsed_precon, sizeof(args->precon));
   }
   args->is_set        = 1;
   args->solver_method = method;
   memcpy(&args->solver, &parsed, sizeof(args->solver));
   return;

precon_failure:
   hypredrv_PreconArgsDestroyOwnedConfig(parsed_method, &parsed_precon);
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

static bool
NestedKrylovBindPrecon(NestedKrylovRuntime *runtime, const NestedKrylov_args *args)
{
   if (!args->has_precon || args->precon_method == PRECON_NONE) return true;
   const SolverOps *ops  = runtime->ops;
   MPI_Comm         comm = runtime->comm;
   if (!ops->set_precond)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd("Nested solver does not accept a preconditioner");
      return false;
   }
   HYPRE_Int rc =
      ops->set_precond(runtime->solver, hypredrv_PreconKrylovSolve,
                       hypredrv_PreconKrylovSetup, (HYPRE_Solver)runtime->precon);
   hypredrv_HypreConsumeErrors(comm);
   if (rc || hypredrv_ErrorCodeActive())
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("Failed to bind nested solver preconditioner");
   }
   return (!hypredrv_DistributedErrorStateSync(comm)) != 0;
}

static const SolverOps *
NestedKrylovSelectOps(MPI_Comm comm, const NestedKrylov_args *args)
{
   if (!hypredrv_SolverOptionsAgree(comm, args->solver_method, &args->solver))
      return NULL;
   const SolverOps *ops = SolverOpsLookup(args->solver_method);
   if (!ops)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("Nested solver method not supported");
      return NULL;
   }
   if (hypredrv_SolverIsDirect(args->solver_method) && args->has_precon &&
       args->precon_method != PRECON_NONE)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
      hypredrv_ErrorMsgAdd("A nested direct solver requires preconditioner: none");
      return NULL;
   }
   if (args->has_precon && args->precon_method == PRECON_MGR)
      hypredrv_MGRValidateOuterSolver(&args->precon.mgr, (int)args->solver_method,
                                      "Nested MGR");
   if (hypredrv_DistributedErrorStateSync(comm)) return NULL;
   return ops;
}

bool
hypredrv_NestedKrylovCreate(MPI_Comm comm, NestedKrylov_args *args, IntArray *dofmap,
                            HYPRE_IJVector vec_nn)
{
   if (!args)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Nested solver creation requires arguments");
   }
   if (hypredrv_DistributedErrorStateSync(comm)) return false;
   int state[] = {args->is_set, args->runtime != NULL,
                  (args->has_precon) ? (int)args->precon_method : -1};
   if (!hypredrv_RanksAgreeOnInts(comm, state, 3))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd(
         "Nested solver state and preconditioner must agree across ranks");
      return false;
   }
   if (args->runtime) return true;
   if (!args->is_set) return false;

   const SolverOps *ops = NestedKrylovSelectOps(comm, args);
   if (!ops) return false;
   NestedKrylovRuntime *runtime =
      hypredrv_Calloc(1, sizeof(*runtime), "nested solver runtime");
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      free(runtime);
      return false;
   }
   runtime->ops  = ops;
   runtime->comm = comm;
   if (args->has_precon && !hypredrv_SolverIsDirect(args->solver_method))
   {
      hypredrv_PreconCreate(comm, args->precon_method, &args->precon, dofmap, vec_nn,
                            &runtime->precon, NULL, 0, NULL);
      if (hypredrv_DistributedErrorStateSync(comm)) goto failure;
   }
   ops->create(comm, &args->solver, &runtime->solver);
   hypredrv_HypreConsumeErrors(comm);
   if (!runtime->solver && !hypredrv_ErrorCodeActive())
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("Nested solver creation returned no native solver");
   }
   if (hypredrv_DistributedErrorStateSync(comm)) goto failure;
   if (!NestedKrylovBindPrecon(runtime, args)) goto failure;
   args->runtime       = runtime;
   args->base.is_setup = 0;
   return true;

failure:
   if (runtime->solver) ops->destroy(runtime->solver);
   if (runtime->precon) hypredrv_PreconDestroy(&runtime->precon, NULL, 0);
   hypredrv_PreconArgsDestroyRuntimeState(args->precon_method, &args->precon);
   hypredrv_HypreConsumeErrors(comm);
   free(runtime);
   return false;
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

static bool
NestedKrylovValidateSetup(const NestedKrylovRuntime *runtime, HYPRE_ParCSRMatrix A,
                          MPI_Comm comm)
{
   if (runtime->precon)
   {
      if (!hypredrv_PreconValidateSetup(runtime->precon, A)) return false;
   }
   else
   {
      if (!A)
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
         hypredrv_ErrorMsgAdd("Nested solver setup requires a matrix");
      }
      if (hypredrv_DistributedErrorStateSync(comm)) return false;
   }
   return true;
}

HYPRE_Int
hypredrv_NestedKrylovSetup(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x)
{
   NestedKrylov_args *args    = (NestedKrylov_args *)solver;
   HYPRE_ParVector    setup_b = NULL, setup_x = NULL;
   HYPRE_Int          rc = 0;
   if (!args || !args->runtime)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Nested solver setup requires a live runtime");
      return 1;
   }
   NestedKrylovRuntime *runtime = args->runtime;
   bool                 direct  = (runtime->ops->capabilities & SOLVER_CAP_DIRECT) != 0;
   args->base.is_setup          = 0;
   runtime->setup_matrix        = NULL;
   MPI_Comm comm                = runtime->comm;
   if (direct && A)
   {
      /* A child operator may use a communicator different from its parent. */
      HYPRE_ParCSRMatrixGetComm((HYPRE_ParCSRMatrix)A, &comm);
   }
   if (!NestedKrylovValidateSetup(runtime, (HYPRE_ParCSRMatrix)A, comm)) return 1;
   if (!direct && !b)
   {
      rc = NestedKrylovCreateSetupVector(A, &setup_b);
      b  = (HYPRE_Vector)setup_b;
   }
   if (!direct && !rc && !x)
   {
      rc = NestedKrylovCreateSetupVector(A, &setup_x);
      x  = (HYPRE_Vector)setup_x;
   }
   if (!rc)
   {
      args->base.is_setup   = 0;
      runtime->setup_matrix = NULL;
      rc = runtime->ops->setup(runtime->solver, (HYPRE_ParCSRMatrix)A, (HYPRE_ParVector)b,
                               (HYPRE_ParVector)x);
      hypredrv_HypreConsumeErrors(comm);
      if (!rc && hypredrv_ErrorCodeActive()) rc = 1;
   }
   if (setup_b) HYPRE_ParVectorDestroy(setup_b);
   if (setup_x) HYPRE_ParVectorDestroy(setup_x);
   if (direct && hypredrv_DistributedErrorStateSync(comm)) rc = 1;
   if (!rc)
   {
      args->base.is_setup   = 1;
      runtime->setup_matrix = A;
   }
   return rc;
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

static HYPRE_Int
NestedDirectSolveResult(MPI_Comm comm, HYPRE_Int solve_rc, HYPRE_Int hypre_error,
                        HYPRE_Vector x)
{
   if (solve_rc || hypre_error)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("Nested direct solver application failed (code %d)",
                           (int)((solve_rc) ? solve_rc : hypre_error));
   }
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      /* MGR may clear hypre errors and continue the cycle. Keep our error
       * latch and prevent a partial correction from reaching the parent. */
      if (x) HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)x, 0.0);
      return 1;
   }
   return solve_rc;
}

HYPRE_Int
hypredrv_NestedKrylovSolve(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x)
{
   NestedKrylov_args *args = (NestedKrylov_args *)solver;
   if (!args || !args->runtime)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Nested solver solve called with invalid solver");
      return 1;
   }
   NestedKrylovRuntime *runtime = args->runtime;
   bool                 direct  = (runtime->ops->capabilities & SOLVER_CAP_DIRECT) != 0;
   /* MGR component reuse can skip this child's setup after rebuilding its
    * operator, which leaves setup_matrix dangling. Read only the matrix given
    * to this call; setup_matrix stands in for callers that still own it. */
   if (!A) A = runtime->setup_matrix;
   MPI_Comm comm = runtime->comm;
   if (direct && A) HYPRE_ParCSRMatrixGetComm((HYPRE_ParCSRMatrix)A, &comm);
   if (!args->base.is_setup || !runtime->setup_matrix || !A)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Nested solver solve requires successful setup");
      if (!direct) return 1;
   }
   if (direct && hypredrv_DistributedErrorStateSync(comm))
   {
      if (x) HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)x, 0.0);
      return 1;
   }
   HYPRE_Int solve_rc    = runtime->ops->solve(runtime->solver, (HYPRE_ParCSRMatrix)A,
                                               (HYPRE_ParVector)b, (HYPRE_ParVector)x);
   HYPRE_Int hypre_error = HYPRE_GetError();
   if (direct) return NestedDirectSolveResult(comm, solve_rc, hypre_error, x);
   /* Nested iterations are inexact MGR smoothers/coarse solves. Convergence
    * failure must not poison the outer solve; leave harder failures intact. */
   if (hypre_error && !(hypre_error & ~HYPRE_ERROR_CONV))
   {
      hypredrv_HypreClearConvergenceErrors();
      return 0;
   }
   return solve_rc;
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

void
hypredrv_NestedKrylovRelease(NestedKrylov_args *args)
{
   if (!args) return;
   NestedKrylovRuntime *runtime = args->runtime;
   if (runtime && (runtime->ops->capabilities & SOLVER_CAP_DIRECT) &&
       hypredrv_DirectRelease(runtime->solver))
   {
      args->base.is_setup   = 0;
      runtime->setup_matrix = NULL;
      return;
   }
   hypredrv_NestedKrylovDestroy(args);
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

void
hypredrv_NestedKrylovDestroy(NestedKrylov_args *args)
{
   if (!args) return;
   NestedKrylovRuntime *runtime = args->runtime;
   if (runtime)
   {
      runtime->ops->destroy(runtime->solver);
      if (runtime->precon) hypredrv_PreconDestroy(&runtime->precon, NULL, 0);
      free(runtime);
      args->runtime = NULL;
   }
   args->base.is_setup = 0;
   /* Nested preconditioners have no outer driver managing reuse. Clear cached
    * native state while preserving their owned configuration for another create. */
   hypredrv_PreconArgsDestroyRuntimeState(args->precon_method, &args->precon);
}
