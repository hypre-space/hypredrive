/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/solver.h"

#include <math.h>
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
#include "internal/algebra.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "internal/presets.h"
#include "internal/structured.h"
#include "logging.h"
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
#include "HYPRE_sstruct_ls.h"
#include "HYPRE_struct_ls.h"
#endif

static HYPRE_Int
PreconSetupNoop(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x)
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

typedef struct SolverOps_struct
{
   void (*set_defaults)(solver_args *);
   YAMLGetValidKeysFunc   get_keys;
   YAMLGetValidValuesFunc get_values;
   const FieldOffsetMap  *fields;
   /* Krylov constructors and destructors are storage-specific, so both take
    * the interface the runtime is bound to. Everything else is generic. */
   void (*create)(MPI_Comm, hypredrv_Interface, const solver_args *, HYPRE_Solver *);
   HYPRE_PtrToSolverFcn setup;
   HYPRE_PtrToSolverFcn solve;
   HYPRE_Int (*destroy)(hypredrv_Interface, HYPRE_Solver);
   HYPRE_Int (*set_tol)(HYPRE_Solver, HYPRE_Real);
   HYPRE_Int (*get_num_iterations)(HYPRE_Solver, HYPRE_Int *);
   /* Optional capabilities. Krylov methods take a preconditioner and report
    * their own convergence; standalone Struct/SStruct methods do neither, and their
    * status is the verified residual recorded by the shared solve routine. */
   HYPRE_Int (*set_precond)(HYPRE_Solver, HYPRE_PtrToSolverFcn, HYPRE_PtrToSolverFcn,
                            HYPRE_Solver);
   HYPRE_Int (*get_converged)(HYPRE_Solver, HYPRE_Int *);
   HYPRE_Int (*get_final_rel_res_norm)(HYPRE_Solver, HYPRE_Real *);
   HYPRE_Int (*set_reference)(HYPRE_Solver, HYPRE_ParVector); /* ParCSR GMRES only */
   /* Standalone Struct/SStruct methods: option validation, operator admission and the
    * one interface the method runs on. */
   const char *(*args_problem)(const solver_args *);
   const char *(*matrix_problem)(HYPRE_Matrix);
   hypredrv_Interface structured_interface;
   const char        *name;
   /* The hypre object belongs to the preconditioner slot (SOLVER_PRECON): the
    * runtime borrows it, so creation allocates nothing and destruction frees
    * nothing. */
   bool external_native;
} SolverOps;

/* A method without a preconditioner hook is a standalone Struct/SStruct solver. */
static bool
SolverOpsStandalone(const SolverOps *ops)
{
   return (bool)(ops->set_precond == NULL);
}

struct hypredrv_Solver_struct
{
   const SolverOps *ops;
   HYPRE_Solver     native;
   MPI_Comm         comm;
   solver_t         method;
   hypredrv_Interface kind; /* interface of every operand, fixed at creation */
   /* Private copy of the method arguments: a standalone Struct/SStruct object is
    * recreated from it before a repeated setup. */
   solver_args args;
   /* Standalone Struct/SStruct state: whether hypre setup has run on this
    * object, and the stopping options that qualify the verified-residual status. */
   bool      structured_setup_done;
   bool      setup_tol_positive; /* hypre's Split prepares its stopping test at setup */
   bool      rel_change;
   HYPRE_Int max_iter;
   /* Relative tolerance of the configured stopping rule, or a negative value
    * when stricter criteria (min_iter, non-L2 norm, relative change, residual,
    * or convergence-factor tolerances) make the L2 residual alone an
    * insufficient convergence test. */
   HYPRE_Real convergence_tol;
   /* Set by SolverSolve when the Krylov state is inconsistent (flag zero, or a
    * final norm above tolerance, e.g. after an early exit from an exact start
    * that leaves the previous solve's counters behind) and the verified L2
    * relative residual meets convergence_tol without error. For a standalone
    * Struct/SStruct method this is the convergence status itself. */
   bool converged_by_residual;
   /* Verified L2 relative residual recorded alongside converged_by_residual,
    * or negative when the Krylov solver's own final norm is authoritative.
    * Standalone Struct/SStruct methods always report this value after a solve. */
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
      /* Standalone Struct/SStruct methods always converge on the verified residual. */
      case SOLVER_PFMG:
         return args->pfmg.relative_tol;
      case SOLVER_SMG:
         return args->smg.relative_tol;
      case SOLVER_SYSPFMG:
         return args->syspfmg.relative_tol;
      case SOLVER_SPLIT:
         return args->split.relative_tol;
      case SOLVER_SSAMG:
         return args->ssamg.relative_tol;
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

/* Storage-specific Krylov constructors and destructors. The family is bound
 * once, at creation; setup, solve, setters and queries are hypre's generic
 * Krylov entry points. Typed temporaries avoid casting output pointers. */
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
#define SOLVER_DEFINE_KRYLOV_FAMILY(_Name)                                  \
   static HYPRE_Solver SolverKrylov##_Name##Create(MPI_Comm           comm, \
                                                   hypredrv_Interface kind) \
   {                                                                        \
      if (kind == HYPREDRV_INTERFACE_STRUCT)                                \
      {                                                                     \
         HYPRE_StructSolver solver = NULL;                                  \
         HYPRE_Struct##_Name##Create(comm, &solver);                        \
         return (HYPRE_Solver)solver;                                       \
      }                                                                     \
      if (kind == HYPREDRV_INTERFACE_SSTRUCT)                               \
      {                                                                     \
         HYPRE_SStructSolver solver = NULL;                                 \
         HYPRE_SStruct##_Name##Create(comm, &solver);                       \
         return (HYPRE_Solver)solver;                                       \
      }                                                                     \
      HYPRE_Solver solver = NULL;                                           \
      HYPRE_ParCSR##_Name##Create(comm, &solver);                           \
      return solver;                                                        \
   }                                                                        \
   static HYPRE_Int SolverKrylov##_Name##Destroy(hypredrv_Interface kind,   \
                                                 HYPRE_Solver       solver) \
   {                                                                        \
      if (kind == HYPREDRV_INTERFACE_STRUCT)                                \
         return HYPRE_Struct##_Name##Destroy((HYPRE_StructSolver)solver);   \
      if (kind == HYPREDRV_INTERFACE_SSTRUCT)                               \
         return HYPRE_SStruct##_Name##Destroy((HYPRE_SStructSolver)solver); \
      return HYPRE_ParCSR##_Name##Destroy(solver);                          \
   }
#else
#define SOLVER_DEFINE_KRYLOV_FAMILY(_Name)                                           \
   static HYPRE_Solver SolverKrylov##_Name##Create(MPI_Comm           comm,          \
                                                   hypredrv_Interface kind)          \
   {                                                                                 \
      HYPRE_Solver solver = NULL;                                                    \
      if (kind == HYPREDRV_INTERFACE_IJ) HYPRE_ParCSR##_Name##Create(comm, &solver); \
      return solver;                                                                 \
   }                                                                                 \
   static HYPRE_Int SolverKrylov##_Name##Destroy(hypredrv_Interface kind,            \
                                                 HYPRE_Solver       solver)          \
   {                                                                                 \
      (void)kind;                                                                    \
      return HYPRE_ParCSR##_Name##Destroy(solver);                                   \
   }
#endif

// clang-format off
SOLVER_DEFINE_KRYLOV_FAMILY(PCG)
SOLVER_DEFINE_KRYLOV_FAMILY(GMRES)
SOLVER_DEFINE_KRYLOV_FAMILY(FlexGMRES)
SOLVER_DEFINE_KRYLOV_FAMILY(BiCGSTAB)
// clang-format on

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
SolverPCGCreate(MPI_Comm comm, hypredrv_Interface kind, const solver_args *options,
                HYPRE_Solver *solver_ptr)
{
   const PCG_args *args   = &options->pcg;
   HYPRE_Solver    solver = SolverKrylovPCGCreate(comm, kind);

   *solver_ptr = NULL;
   if (!solver) return;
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
SolverGMRESCreate(MPI_Comm comm, hypredrv_Interface kind, const solver_args *options,
                  HYPRE_Solver *solver_ptr)
{
   const GMRES_args *args   = &options->gmres;
   HYPRE_Solver      solver = SolverKrylovGMRESCreate(comm, kind);

   *solver_ptr = NULL;
   if (!solver) return;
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
SolverFGMRESCreate(MPI_Comm comm, hypredrv_Interface kind, const solver_args *options,
                   HYPRE_Solver *solver_ptr)
{
   const FGMRES_args *args   = &options->fgmres;
   HYPRE_Solver       solver = SolverKrylovFlexGMRESCreate(comm, kind);

   *solver_ptr = NULL;
   if (!solver) return;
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
SolverBiCGSTABCreate(MPI_Comm comm, hypredrv_Interface kind, const solver_args *options,
                     HYPRE_Solver *solver_ptr)
{
   const BiCGSTAB_args *args   = &options->bicgstab;
   HYPRE_Solver         solver = SolverKrylovBiCGSTABCreate(comm, kind);

   *solver_ptr = NULL;
   if (!solver) return;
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

/* Standalone Struct/SStruct methods: role-bound thunks over the shared implementation
 * in structured.c. */
#define SOLVER_DEFINE_STANDALONE(_Name, _field)                                          \
   static void Solver##_Name##SetDefaults(solver_args *args)                             \
   {                                                                                     \
      hypredrv_##_Name##SetDefaultArgs(&args->_field, HYPREDRV_STRUCTURED_SOLVER);       \
   }                                                                                     \
   static void Solver##_Name##Create(MPI_Comm comm, hypredrv_Interface kind,             \
                                     const solver_args *args, HYPRE_Solver *solver)      \
   {                                                                                     \
      (void)kind;                                                                        \
      hypredrv_##_Name##Create(comm, &args->_field, HYPREDRV_STRUCTURED_SOLVER, solver); \
   }                                                                                     \
   static HYPRE_Int Solver##_Name##Destroy(hypredrv_Interface kind, HYPRE_Solver solver) \
   {                                                                                     \
      (void)kind;                                                                        \
      return hypredrv_##_Name##Destroy(solver);                                          \
   }                                                                                     \
   static const char *Solver##_Name##ArgsProblem(const solver_args *args)                \
   {                                                                                     \
      return hypredrv_##_Name##ArgsProblem(&args->_field, HYPREDRV_STRUCTURED_SOLVER);   \
   }

// clang-format off
SOLVER_DEFINE_STANDALONE(PFMG, pfmg)
SOLVER_DEFINE_STANDALONE(SMG, smg)
SOLVER_DEFINE_STANDALONE(SysPFMG, syspfmg)
SOLVER_DEFINE_STANDALONE(Split, split)
SOLVER_DEFINE_STANDALONE(SSAMG, ssamg)
// clang-format on

/* A ParCSR method run as a solver: the hypre object is the preconditioner
 * wrapper, so setup and solve are its Krylov callbacks (they time the setup and
 * apply the method's own solve), and the rest forwards to the wrapper. */
static void
SolverPreconSetDefaults(solver_args *args)
{
   memset(args, 0, sizeof(*args));
}

static void
SolverPreconCreate(MPI_Comm comm, hypredrv_Interface kind, const solver_args *args,
                   HYPRE_Solver *solver)
{
   (void)comm;
   (void)kind;
   (void)args;
   *solver = NULL;
}

static HYPRE_Int
SolverPreconDestroy(hypredrv_Interface kind, HYPRE_Solver solver)
{
   (void)kind;
   (void)solver;
   return 0;
}

static HYPRE_Int
SolverPreconSetTol(HYPRE_Solver solver, HYPRE_Real tol)
{
   hypredrv_PreconSetTolerance((HYPRE_Precon)solver, tol);
   return 0;
}

static HYPRE_Int
SolverPreconGetNumIterations(HYPRE_Solver solver, HYPRE_Int *iterations)
{
   return hypredrv_PreconGetNumIterations((HYPRE_Precon)solver, iterations);
}

#define SOLVER_STANDALONE_OPS(_Name, _yaml, _interface, _matrix_problem)               \
   {                                                                                   \
      .set_defaults = Solver##_Name##SetDefaults,                                      \
      .get_keys     = hypredrv_##_Name##GetValidKeys,                                  \
      .get_values   = hypredrv_##_Name##GetValidValues,                                \
      .fields = hypredrv_##_Name##FieldOffsetMap, .create = Solver##_Name##Create,     \
      .setup = hypredrv_##_Name##Setup, .solve = hypredrv_##_Name##Solve,              \
      .destroy = Solver##_Name##Destroy, .set_tol = hypredrv_##_Name##SetTol,          \
      .get_num_iterations = hypredrv_##_Name##GetNumIterations,                        \
      .args_problem = Solver##_Name##ArgsProblem, .matrix_problem = (_matrix_problem), \
      .structured_interface = (_interface), .name = (_yaml),                           \
   }

static const SolverOps solver_ops[] = {
   [SOLVER_PCG] =
      {
         .set_defaults           = SolverPCGSetDefaults,
         .get_keys               = hypredrv_PCGGetValidKeys,
         .get_values             = hypredrv_PCGGetValidValues,
         .fields                 = PCG_field_offset_map,
         .create                 = SolverPCGCreate,
         .set_precond            = HYPRE_PCGSetPrecond,
         .setup                  = HYPRE_PCGSetup,
         .solve                  = HYPRE_PCGSolve,
         .destroy                = SolverKrylovPCGDestroy,
         .set_tol                = HYPRE_PCGSetTol,
         .get_num_iterations     = HYPRE_PCGGetNumIterations,
         .get_converged          = HYPRE_PCGGetConverged,
         .get_final_rel_res_norm = HYPRE_PCGGetFinalRelativeResidualNorm,
         .name                   = "pcg",
      },
   [SOLVER_GMRES] =
      {
         .set_defaults = SolverGMRESSetDefaults,
         .get_keys     = hypredrv_GMRESGetValidKeys,
         .get_values   = hypredrv_GMRESGetValidValues,
         .fields       = GMRES_field_offset_map,
         .create       = SolverGMRESCreate,
         .set_precond  = HYPRE_GMRESSetPrecond,
         .setup        = HYPRE_GMRESSetup,
         .solve        = HYPRE_GMRESSolve,
         .destroy      = SolverKrylovGMRESDestroy,
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
         .set_reference = HYPRE_ParCSRGMRESSetRefSolution,
#endif
         .set_tol                = HYPRE_GMRESSetTol,
         .get_num_iterations     = HYPRE_GMRESGetNumIterations,
         .get_converged          = HYPRE_GMRESGetConverged,
         .get_final_rel_res_norm = HYPRE_GMRESGetFinalRelativeResidualNorm,
         .name                   = "gmres",
      },
   [SOLVER_FGMRES] =
      {
         .set_defaults           = SolverFGMRESSetDefaults,
         .get_keys               = hypredrv_FGMRESGetValidKeys,
         .get_values             = hypredrv_FGMRESGetValidValues,
         .fields                 = FGMRES_field_offset_map,
         .create                 = SolverFGMRESCreate,
         .set_precond            = HYPRE_FlexGMRESSetPrecond,
         .setup                  = HYPRE_FlexGMRESSetup,
         .solve                  = HYPRE_FlexGMRESSolve,
         .destroy                = SolverKrylovFlexGMRESDestroy,
         .set_tol                = HYPRE_FlexGMRESSetTol,
         .get_num_iterations     = HYPRE_FlexGMRESGetNumIterations,
         .get_converged          = HYPRE_FlexGMRESGetConverged,
         .get_final_rel_res_norm = HYPRE_FlexGMRESGetFinalRelativeResidualNorm,
         .name                   = "fgmres",
      },
   [SOLVER_BICGSTAB] =
      {
         .set_defaults           = SolverBiCGSTABSetDefaults,
         .get_keys               = hypredrv_BiCGSTABGetValidKeys,
         .get_values             = hypredrv_BiCGSTABGetValidValues,
         .fields                 = BiCGSTAB_field_offset_map,
         .create                 = SolverBiCGSTABCreate,
         .set_precond            = HYPRE_BiCGSTABSetPrecond,
         .setup                  = HYPRE_BiCGSTABSetup,
         .solve                  = HYPRE_BiCGSTABSolve,
         .destroy                = SolverKrylovBiCGSTABDestroy,
         .set_tol                = HYPRE_BiCGSTABSetTol,
         .get_num_iterations     = HYPRE_BiCGSTABGetNumIterations,
         .get_converged          = SolverBiCGSTABGetConverged,
         .get_final_rel_res_norm = HYPRE_BiCGSTABGetFinalRelativeResidualNorm,
         .name                   = "bicgstab",
      },
   [SOLVER_PFMG] = SOLVER_STANDALONE_OPS(PFMG, "pfmg", HYPREDRV_INTERFACE_STRUCT, NULL),
   [SOLVER_SMG]  = SOLVER_STANDALONE_OPS(SMG, "smg", HYPREDRV_INTERFACE_STRUCT, NULL),
   [SOLVER_SYSPFMG] = SOLVER_STANDALONE_OPS(
      SysPFMG, "syspfmg", HYPREDRV_INTERFACE_SSTRUCT, hypredrv_SysPFMGMatrixProblem),
   [SOLVER_SPLIT] =
      SOLVER_STANDALONE_OPS(Split, "split", HYPREDRV_INTERFACE_SSTRUCT, NULL),
   [SOLVER_SSAMG] = SOLVER_STANDALONE_OPS(SSAMG, "ssamg", HYPREDRV_INTERFACE_SSTRUCT,
                                          hypredrv_SSAMGMatrixProblem),
   [SOLVER_PRECON] =
      {
         .set_defaults         = SolverPreconSetDefaults,
         .create               = SolverPreconCreate,
         .setup                = hypredrv_PreconKrylovSetup,
         .solve                = hypredrv_PreconKrylovSolve,
         .destroy              = SolverPreconDestroy,
         .set_tol              = SolverPreconSetTol,
         .get_num_iterations   = SolverPreconGetNumIterations,
         .structured_interface = HYPREDRV_INTERFACE_IJ,
         .name                 = "preconditioner method",
         .external_native      = true,
      },
};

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

StrIntMapArray
hypredrv_SolverGetValidTypeIntMap(void)
{
   static StrIntMap map[] = {
      {"pcg", (int)SOLVER_PCG},         {"gmres", (int)SOLVER_GMRES},
      {"fgmres", (int)SOLVER_FGMRES},   {"bicgstab", (int)SOLVER_BICGSTAB},
      {"pfmg", (int)SOLVER_PFMG},       {"smg", (int)SOLVER_SMG},
      {"syspfmg", (int)SOLVER_SYSPFMG}, {"split", (int)SOLVER_SPLIT},
      {"ssamg", (int)SOLVER_SSAMG},
   };

   return STR_INT_MAP_ARRAY_CREATE(map);
}

/* The methods the top-level solver section accepts: the solvers above, and the
 * ParCSR preconditioner methods used as solvers. The method itself is resolved
 * against the preconditioner schema (see the input parser). Nested solvers of
 * MGR components are Krylov methods and use the map above. */
StrIntMapArray
hypredrv_SolverGetValidSectionTypeIntMap(void)
{
   static StrIntMap map[] = {
      {"pcg", (int)SOLVER_PCG},         {"gmres", (int)SOLVER_GMRES},
      {"fgmres", (int)SOLVER_FGMRES},   {"bicgstab", (int)SOLVER_BICGSTAB},
      {"pfmg", (int)SOLVER_PFMG},       {"smg", (int)SOLVER_SMG},
      {"syspfmg", (int)SOLVER_SYSPFMG}, {"split", (int)SOLVER_SPLIT},
      {"ssamg", (int)SOLVER_SSAMG},     {"amg", (int)SOLVER_PRECON},
      {"jacobi", (int)SOLVER_PRECON},   {"gauss-seidel", (int)SOLVER_PRECON},
      {"mgr", (int)SOLVER_PRECON},      {"ilu", (int)SOLVER_PRECON},
      {"fsai", (int)SOLVER_PRECON},     {"ams", (int)SOLVER_PRECON},
      {"ads", (int)SOLVER_PRECON},
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      {"schwarz", (int)SOLVER_PRECON},
#endif
   };

   return STR_INT_MAP_ARRAY_CREATE(map);
}

StrArray
hypredrv_SolverGetValidKeys(void)
{
   static const char *keys[32];
   StrIntMapArray     methods = hypredrv_SolverGetValidSectionTypeIntMap();
   StrArray           result  = {keys, methods.size};
   for (size_t i = 0; i < methods.size && i < sizeof(keys) / sizeof(keys[0]); i++)
   {
      keys[i] = methods.data[i].str;
   }
   return result;
}

hypredrv_Interface
hypredrv_SolverMethodInterface(solver_t method, bool *standalone)
{
   const SolverOps *ops           = SolverOpsLookup(method);
   bool             is_standalone = (bool)(ops && SolverOpsStandalone(ops));
   if (standalone) *standalone = is_standalone;
   return is_standalone ? ops->structured_interface : HYPREDRV_INTERFACE_IJ;
}

const char *
hypredrv_SolverMethodName(solver_t method)
{
   const SolverOps *ops = SolverOpsLookup(method);
   return ops ? ops->name : "unknown";
}

const char *
hypredrv_SolverArgsProblem(solver_t method, const solver_args *args)
{
   const SolverOps *ops = SolverOpsLookup(method);
   return (ops && ops->args_problem && args) ? ops->args_problem(args) : NULL;
}

const char *
hypredrv_SolverMatrixProblem(solver_t method, HYPRE_Matrix matrix)
{
   const SolverOps *ops = SolverOpsLookup(method);
   return (ops && ops->matrix_problem && matrix) ? ops->matrix_problem(matrix) : NULL;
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
      case SOLVER_PFMG:
         args->pfmg.print_level = 0;
         break;
      case SOLVER_SMG:
         args->smg.print_level = 0;
         break;
      case SOLVER_SYSPFMG:
         args->syspfmg.print_level = 0;
         break;
      case SOLVER_SPLIT:
         args->split.print_level = 0;
         break;
      case SOLVER_SSAMG:
         args->ssamg.print_level = 0;
         break;
      case SOLVER_PRECON:
         break;
   }
}

static bool
SolverSetArgsFromYAMLImpl(solver_t *method, solver_args *args, YAMLnode *node,
                          const YAMLnode *ignored_child, bool section_methods)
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

   StrIntMapArray types    = section_methods ? hypredrv_SolverGetValidSectionTypeIntMap()
                                             : hypredrv_SolverGetValidTypeIntMap();
   int            selected = -1;
   if (scalar ? !SolverResolveScalarType(types, node, &selected)
              : !SolverResolveMethodKey(types, body, &selected))
   {
      return false;
   }

   const SolverOps *ops = &solver_ops[selected];
   solver_args      parsed;
   if (selected == (int)SOLVER_PRECON)
   {
      /* The method's own schema parses the body (see the input parser); only the
       * selection is recorded here. */
      ops->set_defaults(&parsed);
      if (!scalar) YAML_NODE_SET_VALID(body);
   }
   else if (scalar) SolverSetScalarDefaults(ops, (solver_t)selected, &parsed);
   else if (!SolverParseBody(ops, &parsed, body, ignored_child)) return false;
   *method = (solver_t)selected;
   *args   = parsed;
   return true;
}

bool
hypredrv_SolverSetArgsFromYAML(solver_t *method, solver_args *args, YAMLnode *node,
                               const YAMLnode *ignored_child)
{
   return SolverSetArgsFromYAMLImpl(method, args, node, ignored_child, true);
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
   *args   = parsed;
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
      case SOLVER_PFMG:
         args->pfmg.relative_tol = tol;
         break;
      case SOLVER_SMG:
         args->smg.relative_tol = tol;
         break;
      case SOLVER_SYSPFMG:
         args->syspfmg.relative_tol = tol;
         break;
      case SOLVER_SPLIT:
         args->split.relative_tol = tol;
         break;
      case SOLVER_SSAMG:
         args->ssamg.relative_tol = tol;
         break;
      default:
         break;
   }
}

void
hypredrv_SolverSetRelativeTol(hypredrv_Solver *solver, HYPRE_Real tol)
{
   if (!solver) return;
   /* hypre's Split builds the residual workspace of its stopping test during setup,
    * and only for a positive tolerance. A zero tolerance stays zero (all max_iter
    * iterations) until the next setup; the verified residual still uses the new one. */
   bool keep_native_tol = solver->method == SOLVER_SPLIT &&
                          solver->structured_setup_done && !solver->setup_tol_positive &&
                          tol > 0.0;
   if (!keep_native_tol) solver->ops->set_tol(solver->native, tol);
   /* A recreated hierarchy is configured from the private arguments. */
   hypredrv_SolverArgsSetRelativeTol(solver->method, &solver->args, tol);
   /* Keep the "other criteria active" sentinel (negative) untouched. */
   if (solver->convergence_tol >= 0.0) solver->convergence_tol = tol;
}

/*-----------------------------------------------------------------------------
 * SolverCreate
 *-----------------------------------------------------------------------------*/

void
hypredrv_SolverCreateForInterface(MPI_Comm comm, hypredrv_Interface kind, solver_t method,
                                  const solver_args *args, hypredrv_Solver **output)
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
   bool standalone = SolverOpsStandalone(ops);
   if (!hypredrv_InterfaceIsAvailable(kind) ||
       (standalone && ops->structured_interface != kind))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      if (standalone && ops->structured_interface != kind)
         hypredrv_ErrorMsgAdd("Solver '%s' requires linear_system.interface: %s "
                              "(the bound interface is '%s')",
                              ops->name,
                              hypredrv_InterfaceName(ops->structured_interface),
                              hypredrv_InterfaceName(kind));
      else
         hypredrv_ErrorMsgAdd("linear_system.interface: %s requires hypre >= 3.0.0",
                              hypredrv_InterfaceName(kind));
      return;
   }
   const char *problem = ops->args_problem ? ops->args_problem(args) : NULL;
   if (problem)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("solver.%s: %s", ops->name, problem);
      return;
   }
   hypredrv_Solver *solver = hypredrv_Calloc(1, sizeof(*solver), "solver runtime");
   if (!solver) return;
   solver->ops               = ops;
   solver->comm              = comm;
   solver->method            = method;
   solver->kind              = kind;
   solver->args              = *args;
   solver->convergence_tol   = SolverConvergenceTolerance(method, args);
   solver->verified_rel_norm = -1.0;
   if (standalone && !ops->external_native)
   {
      /* Every Struct/SStruct argument type starts with the shared stopping options. */
      solver->max_iter   = args->pfmg.max_iter;
      solver->rel_change = (bool)(method != SOLVER_SPLIT && args->pfmg.rel_change);
   }
   if (ops->external_native)
   {
      /* The preconditioner object is bound later (hypredrv_SolverBindPrecon). */
      solver->max_iter = 1;
      *output          = solver;
      return;
   }
   ops->create(comm, kind, args, &solver->native);
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_ErrorCodeActive() || !solver->native)
   {
      if (!hypredrv_ErrorCodeActive())
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
         hypredrv_ErrorMsgAdd("Solver creation returned no native solver");
      }
      if (solver->native) ops->destroy(kind, solver->native);
      free(solver);
      return;
   }
   *output = solver;
}

void
hypredrv_SolverCreate(MPI_Comm comm, solver_t method, const solver_args *args,
                      hypredrv_Solver **output)
{
   hypredrv_SolverCreateForInterface(comm, HYPREDRV_INTERFACE_IJ, method, args, output);
}

bool
hypredrv_SolverIsStandalone(const hypredrv_Solver *solver)
{
   return (bool)(solver && SolverOpsStandalone(solver->ops));
}
bool
hypredrv_SolverMethodUsesPrecon(solver_t method)
{
   return method == SOLVER_PRECON;
}

bool
hypredrv_SolverMethodOwnsHierarchy(solver_t method)
{
   bool standalone = false;
   hypredrv_SolverMethodInterface(method, &standalone);
   return standalone && !hypredrv_SolverMethodUsesPrecon(method);
}

bool
hypredrv_SolverOwnsHierarchy(const hypredrv_Solver *solver)
{
   return (bool)(solver && SolverOpsStandalone(solver->ops) &&
                 !solver->ops->external_native);
}

void
hypredrv_SolverBindPrecon(hypredrv_Solver *solver, HYPRE_Precon precon)
{
   if (!solver || !solver->ops->external_native) return;
   solver->native = (HYPRE_Solver)precon;
   if (!precon)
   {
      solver->convergence_tol = -1.0;
      return;
   }
   HYPRE_Real tolerance = 0.0;
   hypredrv_PreconGetStopping(precon, &solver->max_iter, &tolerance);
   solver->convergence_tol = tolerance;
   solver->rel_change      = false;
   hypredrv_PreconEnableIterationCount(precon);
}

/* ParCSR GMRES alone uses this optional capability. Clearing a reference must
 * also clear the hypre pointer, so a replaced vector cannot leave a stale
 * borrower. Struct/SStruct families leave the hook unbound: hypredrive computes their
 * reference errors itself. */
static void
SolverSetReference(hypredrv_Solver *solver, HYPRE_Vector reference)
{
   if (!solver->ops->set_reference || solver->kind != HYPREDRV_INTERFACE_IJ) return;
   void *object = NULL;
   if (reference) HYPRE_IJVectorGetObject((HYPRE_IJVector)reference, &object);
   solver->ops->set_reference(solver->native, (HYPRE_ParVector)object);
}

/* Operands hypre's solver entry points take: the ParCSR objects behind IJ
 * handles, or the Struct/SStruct handles themselves. */
static void
SolverStructuredOperands(hypredrv_Interface kind, HYPRE_Matrix A, HYPRE_Vector b,
                         HYPRE_Vector x, HYPRE_Matrix *matrix, HYPRE_Vector *rhs,
                         HYPRE_Vector *solution)
{
   if (kind != HYPREDRV_INTERFACE_IJ)
   {
      *matrix   = A;
      *rhs      = b;
      *solution = x;
      return;
   }
   void *object_A = NULL, *object_b = NULL, *object_x = NULL;
   HYPRE_IJMatrixGetObject((HYPRE_IJMatrix)A, &object_A);
   HYPRE_IJVectorGetObject((HYPRE_IJVector)b, &object_b);
   HYPRE_IJVectorGetObject((HYPRE_IJVector)x, &object_x);
   *matrix   = (HYPRE_Matrix)object_A;
   *rhs      = (HYPRE_Vector)object_b;
   *solution = (HYPRE_Vector)object_x;
}

/* Build a standalone Struct/SStruct hierarchy. Split allocates in setup without
 * releasing earlier state and reads its guess mode there, so every method is
 * recreated from the private arguments before a repeated setup. The hierarchy
 * construction is the reported setup time ("prec" statistics region). */
static void
SolverStandaloneSetup(hypredrv_Solver *solver, HYPRE_Matrix A, HYPRE_Vector b,
                      HYPRE_Vector x, Stats *stats)
{
   if (solver->structured_setup_done)
   {
      solver->ops->destroy(solver->kind, solver->native);
      solver->native            = NULL;
      solver->structured_setup_done = false;
      solver->ops->create(solver->comm, solver->kind, &solver->args, &solver->native);
      hypredrv_HypreConsumeErrors(solver->comm);
      if (!solver->native && !hypredrv_ErrorCodeActive())
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
         hypredrv_ErrorMsgAdd("Failed to recreate the hypre solver for a new setup");
      }
      if (!solver->native) return;
   }
   solver->converged_by_residual = false;
   solver->verified_rel_norm     = -1.0;
   if (stats) hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_BEGIN, "prec");
   solver->ops->setup(solver->native, A, b, x);
   if (stats) hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_END, "prec");
   solver->structured_setup_done = true;
   solver->setup_tol_positive    = solver->args.split.relative_tol > 0.0;
}

/* A ParCSR method used as a solver iterates with the preconditioner object the
 * runtime borrows. The preconditioner stage times the setup ("prec"). */
static void
SolverPreconSetup(hypredrv_Solver *solver, HYPRE_Precon precon, HYPRE_Matrix A,
                  HYPRE_Matrix M, HYPRE_Vector b, HYPRE_Vector x, Stats *stats,
                  int skip_precon_setup)
{
   /* Every rank decides together: a rank that returned alone would leave the
    * others in the collective validation below. */
   if (!precon)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("A preconditioner method used as a solver needs its method "
                           "object; create the solver before its setup");
   }
   else if (A != M)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("A preconditioner method used as a solver sets up and solves "
                           "with the system matrix; a distinct preconditioning matrix "
                           "is not supported");
   }
   if (hypredrv_DistributedErrorStateSync(solver->comm)) return;
   hypredrv_SolverBindPrecon(solver, precon);
   solver->converged_by_residual = false;
   solver->verified_rel_norm     = -1.0;
   if (skip_precon_setup) return;
   HYPRE_Matrix matrix = NULL;
   HYPRE_Vector rhs = NULL, solution = NULL;
   SolverStructuredOperands(solver->kind, A, b, x, &matrix, &rhs, &solution);
   precon->stats = stats;
   if (!hypredrv_PreconValidateSetup(precon, (HYPRE_ParCSRMatrix)matrix)) return;
   solver->ops->setup(solver->native, matrix, rhs, solution);
   hypredrv_HypreConsumeErrors(solver->comm);
}

/* The caller has checked the runtime and operands. `log_comm` only labels
 * diagnostics. */
static void
SolverSetup(hypredrv_Solver *solver, HYPRE_Precon precon, HYPRE_Matrix A, HYPRE_Matrix M,
            HYPRE_Vector b, HYPRE_Vector x, HYPRE_Vector reference, Stats *stats,
            int skip_precon_setup)
{
   int  ls_id = SolverLinearSystemID(stats);
   int  rank  = hypredrv_LogEnabled(2) ? hypredrv_LogRankFromComm(solver->comm) : -1;
   char name_buffer[32];
   const char *name =
      hypredrv_StatsGetLogObjectName(stats, name_buffer, sizeof(name_buffer));
   HYPREDRV_LOGF(3, rank, name, ls_id,
                 "solver setup begin (solver=%d precon=%d skip_precon_setup=%d)",
                 (int)solver->method, precon ? (int)precon->method : (int)PRECON_NONE,
                 skip_precon_setup);
   bool structured = hypredrv_InterfaceIsStructured(solver->kind);
   /* ParCSR Krylov sets up with M and forwards it to the preconditioner. Struct/SStruct
    * Krylov builds its matvec state from A and binds M to the preconditioner. */
   HYPRE_Matrix matrix = NULL;
   HYPRE_Vector rhs = NULL, solution = NULL;
   SolverStructuredOperands(solver->kind, structured ? A : M, b, x, &matrix, &rhs,
                            &solution);
   if (solver->ops->external_native)
   {
      /* Setup and solve both use the system matrix A. */
      SolverPreconSetup(solver, precon, A, M, b, x, stats, skip_precon_setup);
      HYPREDRV_LOGF(3, rank, name, ls_id, "solver setup end");
      return;
   }
   if (SolverOpsStandalone(solver->ops))
   {
      SolverStandaloneSetup(solver, matrix, rhs, solution, stats);
      hypredrv_HypreConsumeErrors(solver->comm);
      HYPREDRV_LOGF(3, rank, name, ls_id, "solver setup end");
      return;
   }
   if (precon)
   {
      precon->stats = skip_precon_setup ? NULL : stats;
      if (skip_precon_setup)
      {
         HYPREDRV_LOGF(3, rank, name, ls_id,
                       "solver setup: detached preconditioner stats (skip_precon_setup)");
      }
      if (structured ? !hypredrv_PreconBindMatrix(precon, solver->kind, M)
                     : !hypredrv_PreconValidateSetup(precon, (HYPRE_ParCSRMatrix)matrix))
         return;
      if (precon->method != PRECON_NONE)
         solver->ops->set_precond(solver->native, hypredrv_PreconKrylovSolve,
                                  skip_precon_setup ? PreconSetupNoop
                                                    : hypredrv_PreconKrylovSetup,
                                  (HYPRE_Solver)precon);
   }
   SolverSetReference(solver, reference);
   solver->ops->setup(solver->native, matrix, rhs, solution);
   hypredrv_HypreConsumeErrors(solver->comm);
   HYPREDRV_LOGF(3, rank, name, ls_id, "solver setup end");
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
   if (solver->kind != HYPREDRV_INTERFACE_IJ)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("SolverSetup: IJ operands passed to a '%s' solver runtime",
                           hypredrv_InterfaceName(solver->kind));
      return;
   }
   SolverSetup(solver, precon, (HYPRE_Matrix)M, (HYPRE_Matrix)M, (HYPRE_Vector)b,
               (HYPRE_Vector)x, (HYPRE_Vector)reference, stats, skip_precon_setup);
}

void
hypredrv_SolverSetupSystem(hypredrv_Solver *solver, HYPRE_Precon precon, HYPRE_Matrix A,
                           HYPRE_Matrix M, HYPRE_Vector b, HYPRE_Vector x,
                           HYPRE_Vector reference, Stats *stats, int skip_precon_setup)
{
   if (!solver)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("SolverSetup: solver is NULL");
      return;
   }
   if (!A || !M || !b || !x)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      hypredrv_ErrorMsgAdd("SolverSetup: matrix or vector is NULL");
      HYPREDRV_LOGF(2, hypredrv_LogRankFromComm(solver->comm), NULL, 0,
                    "solver setup failed: matrix or vector is NULL");
      return;
   }
   SolverSetup(solver, precon, A, M, b, x, reference, stats, skip_precon_setup);
}

/* Both execution paths have admitted a live runtime and a complete system. */
static HYPRE_Int
SolverSolve(hypredrv_Solver *solver, HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x,
            HYPRE_Vector reference)
{
   HYPRE_Matrix matrix = NULL;
   HYPRE_Vector rhs = NULL, solution = NULL;
   SolverStructuredOperands(solver->kind, A, b, x, &matrix, &rhs, &solution);
   solver->converged_by_residual = false;
   solver->verified_rel_norm     = -1.0;
   SolverSetReference(solver, reference);
   solver->ops->solve(solver->native, matrix, rhs, solution);
   HYPRE_Int hypre_err = HYPRE_GetError();
   HYPRE_Int iters     = 0;
   solver->ops->get_num_iterations(solver->native, &iters);
   hypredrv_HypreConsumeErrors(solver->comm);
   /* Standalone Struct/SStruct methods never report nonconvergence and their own final
    * norm is not a status; SolverApply records the verified residual instead. */
   if (SolverOpsStandalone(solver->ops)) return iters;
   if (solver->convergence_tol >= 0.0)
   {
      HYPRE_Int  native_converged = 0;
      HYPRE_Real norm             = 0.0;
      solver->ops->get_converged(solver->native, &native_converged);
      solver->ops->get_final_rel_res_norm(solver->native, &norm);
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
         double       b_norm = NAN, r_norm = NAN;
         HYPRE_Vector vec_r = NULL;
         hypredrv_AlgebraVectorNormL2(solver->kind, b, &b_norm);
         hypredrv_AlgebraResidualNormL2(solver->kind, A, b, x, &vec_r, &r_norm);
         hypredrv_AlgebraVectorDestroy(solver->kind, vec_r);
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

/* The one definition of standalone convergence: the verified relative L2
 * residual is at or below relative_tol. `relative` is measured against 1 for a
 * zero RHS. A successful hypre return or an iteration count below the limit is
 * never convergence by itself; with rel_change the hypre solver must also
 * have stopped before max_iter. relative_tol: 0 (fixed cycles) therefore
 * reports convergence only for an exactly zero residual. */
static void
SolverRecordStandaloneStatus(hypredrv_Solver *solver, HYPRE_Int iters, double relative)
{
   bool valid                = (bool)(!hypredrv_ErrorCodeActive() && relative >= 0.0);
   solver->verified_rel_norm = valid ? (HYPRE_Real)relative : (HYPRE_Real)-1.0;
   solver->converged_by_residual =
      (bool)(valid && relative <= (double)solver->convergence_tol &&
             !(solver->rel_change && iters >= solver->max_iter));
}

void
hypredrv_SolverRecordStandaloneStatus(hypredrv_Solver *solver, HYPRE_Int iters,
                                      double relative)
{
   if (solver && SolverOpsStandalone(solver->ops))
      SolverRecordStandaloneStatus(solver, iters, relative);
}

HYPRE_Int
hypredrv_SolverSolveOnly(hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b,
                         HYPRE_IJVector x, HYPRE_IJVector reference)
{
   if (!solver)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("SolverSolveOnly: solver is NULL");
      HYPREDRV_LOG_COMMF(2, hypredrv_IJSystemComm(A, NULL, b, x), NULL, 0,
                         "solver solve failed: solver is NULL");
      return -1;
   }
   if (!A || !b || !x || solver->kind != HYPREDRV_INTERFACE_IJ)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      hypredrv_ErrorMsgAdd("SolverSolveOnly: matrix or vector is NULL");
      HYPREDRV_LOGF(2, hypredrv_LogRankFromComm(solver->comm), NULL, 0,
                    "solver solve failed: matrix or vector is NULL");
      return -1;
   }
   return SolverSolve(solver, (HYPRE_Matrix)A, (HYPRE_Vector)b, (HYPRE_Vector)x,
                      (HYPRE_Vector)reference);
}

static void
SolverApply(hypredrv_Solver *solver, MPI_Comm log_comm, HYPRE_Matrix A, HYPRE_Vector b,
            HYPRE_Vector x, HYPRE_Vector reference, Stats *stats)
{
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

   hypredrv_Interface kind   = solver->kind;
   HYPRE_Int          iters  = 0;
   double             b_norm = NAN, r_norm = NAN, r0_norm = NAN;
   HYPRE_Vector       vec_r = NULL; /* residual work vector shared by both norms */

   /* Compute initial residual norm (absolute L2) before timing the solve */
   hypredrv_AlgebraResidualNormL2(kind, A, b, x, &vec_r, &r0_norm);

   hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_BEGIN, "solve");
   hypredrv_StatsInitialResNormSet(stats, r0_norm);

   iters = SolverSolve(solver, A, b, x, reference);

   if (iters < 0)
   {
      hypredrv_AlgebraVectorDestroy(kind, vec_r);
      hypredrv_StatsIterSet(stats, 0);
      hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_END, "solve");
      HYPREDRV_LOGF(2, log_rank, log_object_name, ls_id,
                    "solver apply failed during solve");
      return;
   }

   hypredrv_StatsIterSet(stats, (int)iters);
   hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_END, "solve");

   /* Compute the real relative residual norm. Note this is not timed */
   hypredrv_AlgebraVectorNormL2(kind, b, &b_norm);
   hypredrv_AlgebraResidualNormL2(kind, A, b, x, &vec_r, &r_norm);
   hypredrv_AlgebraVectorDestroy(kind, vec_r);
   b_norm = (b_norm > 0.0) ? b_norm : 1.0;

   hypredrv_StatsRelativeResNormSet(stats, r_norm / b_norm);
   /* The same single result is the standalone convergence status. */
   if (SolverOpsStandalone(solver->ops))
      SolverRecordStandaloneStatus(solver, iters, r_norm >= 0.0 ? r_norm / b_norm : -1.0);
   HYPREDRV_LOGF(3, log_rank, log_object_name, ls_id, "solver apply end (iters=%d)",
                 (int)iters);
}

void
hypredrv_SolverApply(hypredrv_Solver *solver, HYPRE_IJMatrix A, HYPRE_IJVector b,
                     HYPRE_IJVector x, HYPRE_IJVector reference, Stats *stats)
{
   if (solver && solver->kind != HYPREDRV_INTERFACE_IJ)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("SolverApply: IJ operands passed to a '%s' solver runtime",
                           hypredrv_InterfaceName(solver->kind));
      return;
   }
   SolverApply(solver, hypredrv_IJSystemComm(A, NULL, b, x), (HYPRE_Matrix)A,
               (HYPRE_Vector)b, (HYPRE_Vector)x, (HYPRE_Vector)reference, stats);
}

void
hypredrv_SolverApplySystem(hypredrv_Solver *solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x, HYPRE_Vector reference, Stats *stats)
{
   SolverApply(solver, solver ? solver->comm : MPI_COMM_NULL, A, b, x, reference, stats);
}

void
hypredrv_SolverDestroy(hypredrv_Solver **solver_ptr)
{
   if (!solver_ptr || !*solver_ptr) return;
   hypredrv_Solver *solver = *solver_ptr;
   if (solver->native) solver->ops->destroy(solver->kind, solver->native);
   free(solver);
   *solver_ptr = NULL;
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
   *converged = 0;
   if (solver->ops->get_converged && solver->native)
      solver->ops->get_converged(solver->native, converged);
   if (solver->converged_by_residual)
   {
      *converged = 1;
   }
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
   /* Standalone Struct/SStruct methods report the verified value only: their
    * Struct/SStruct norm is taken mid-cycle and is undefined without logging. */
   if (solver->converged_by_residual || !solver->ops->get_final_rel_res_norm ||
       !solver->native)
   {
      *norm = solver->verified_rel_norm;
      return;
   }
   solver->ops->get_final_rel_res_norm(solver->native, norm);
}

/* Nested Krylov solvers used by MGR smoothers and coarse solves. */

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
   if (!SolverSetArgsFromYAMLImpl(&method, &parsed, solver_node, precon_node, false))
      return;
   /* Nested runtimes are bound to ParCSR: standalone Struct/SStruct methods are not
    * Krylov solvers and cannot be nested. */
   bool standalone = false;
   hypredrv_SolverMethodInterface(method, &standalone);
   if (standalone)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("Nested solver '%s' is not a Krylov method",
                           hypredrv_SolverMethodName(method));
      YAML_NODE_SET_INVALID_KEY(solver_node);
      return;
   }

   precon_t    parsed_method = PRECON_NONE;
   precon_args parsed_precon;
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
      /* Nested runtimes are ParCSR: a Struct/SStruct method cannot take the
       * ParCSR operands a nested Krylov solver hands its preconditioner. */
      bool any_interface = false;
      if (!hypredrv_ErrorCodeActive() &&
          hypredrv_PreconMethodInterface(parsed_method, &any_interface) !=
             HYPREDRV_INTERFACE_IJ &&
          !any_interface)
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_PRECON);
         hypredrv_ErrorMsgAdd("Nested preconditioner '%s' requires a Struct/SStruct "
                              "Struct/SStruct interface and cannot be nested",
                              hypredrv_PreconMethodName(parsed_method));
         YAML_NODE_SET_INVALID_KEY(precon_node);
         goto precon_failure;
      }
      /* Collect the validity flags assigned by the method parser before any
       * live configuration or native handles can be replaced. */
      hypredrv_YAMLnodeValidate(precon_node);
      if (hypredrv_ErrorCodeActive()) goto precon_failure;
   }

   /* Release runtime objects while their original method and arguments remain
    * installed. An omitted preconditioner preserves its existing configuration. */
   hypredrv_NestedKrylovDestroy(args);
   if (precon_node)
   {
      if (args->has_precon)
         hypredrv_PreconArgsDestroyOwnedConfig(args->precon_method, &args->precon);
      args->has_precon    = 1;
      args->precon_method = parsed_method;
      args->precon        = parsed_precon;
   }
   args->is_set        = 1;
   args->solver_method = method;
   args->solver        = parsed;
   return;

precon_failure:
   hypredrv_PreconArgsDestroyOwnedConfig(parsed_method, &parsed_precon);
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

bool
hypredrv_NestedKrylovCreate(MPI_Comm comm, NestedKrylov_args *args, IntArray *dofmap,
                            HYPRE_IJVector vec_nn)
{
   if (!args)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Nested Krylov creation requires arguments");
      return false;
   }
   if (hypredrv_ErrorCodeActive()) return false;
   if (args->runtime) return true;
   if (!args->is_set) return false;

   /* Nested runtimes are bound to ParCSR: only Krylov methods qualify. */
   const SolverOps *ops = SolverOpsLookup(args->solver_method);
   if (!ops || SolverOpsStandalone(ops))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("Nested Krylov solver method not supported");
      return false;
   }
   if (args->has_precon && args->precon_method == PRECON_MGR &&
       !hypredrv_MGRValidateOuterSolver(&args->precon.mgr, (int)args->solver_method,
                                        "Nested MGR"))
      return false;

   NestedKrylovRuntime *runtime =
      hypredrv_Calloc(1, sizeof(*runtime), "nested Krylov runtime");
   if (!runtime) return false;
   runtime->ops  = ops;
   runtime->comm = comm;
   if (args->has_precon)
   {
      hypredrv_PreconCreate(comm, args->precon_method, &args->precon, dofmap, vec_nn,
                            &runtime->precon, NULL, 0, NULL);
      if (hypredrv_ErrorCodeActive()) goto failure;
   }
   ops->create(comm, HYPREDRV_INTERFACE_IJ, &args->solver, &runtime->solver);
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_ErrorCodeActive()) goto failure;
   if (!runtime->solver)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("Nested Krylov creation returned no native solver");
      goto failure;
   }
   if (args->has_precon && args->precon_method != PRECON_NONE)
   {
      HYPRE_Int rc =
         ops->set_precond(runtime->solver, hypredrv_PreconKrylovSolve,
                          hypredrv_PreconKrylovSetup, (HYPRE_Solver)runtime->precon);
      hypredrv_HypreConsumeErrors(comm);
      if (rc || hypredrv_ErrorCodeActive())
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
         hypredrv_ErrorMsgAdd("Failed to bind nested Krylov preconditioner");
         goto failure;
      }
   }
   args->runtime       = runtime;
   args->base.is_setup = 0;
   return true;

failure:
   if (runtime->solver) ops->destroy(HYPREDRV_INTERFACE_IJ, runtime->solver);
   if (runtime->precon) hypredrv_PreconDestroy(&runtime->precon, NULL, 0);
   hypredrv_PreconArgsDestroyRuntimeState(args->precon_method, &args->precon);
   hypredrv_HypreConsumeErrors(comm);
   free(runtime);
   return false;
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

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
      hypredrv_ErrorMsgAdd("Nested Krylov setup requires a live runtime");
      return 1;
   }
   NestedKrylovRuntime *runtime = args->runtime;
   if (runtime->precon)
   {
      if (!hypredrv_PreconValidateSetup(runtime->precon, (HYPRE_ParCSRMatrix)A)) return 1;
   }
   else
   {
      if (!A)
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
         hypredrv_ErrorMsgAdd("Nested Krylov setup requires a matrix");
      }
      if (hypredrv_DistributedErrorStateSync(runtime->comm)) return 1;
   }
   if (!b)
   {
      rc = NestedKrylovCreateSetupVector(A, &setup_b);
      b  = (HYPRE_Vector)setup_b;
   }
   if (!rc && !x)
   {
      rc = NestedKrylovCreateSetupVector(A, &setup_x);
      x  = (HYPRE_Vector)setup_x;
   }
   if (!rc)
   {
      args->base.is_setup   = 0;
      runtime->setup_matrix = NULL;
      rc                    = runtime->ops->setup(runtime->solver, A, b, x);
      hypredrv_HypreConsumeErrors(runtime->comm);
      if (!rc && hypredrv_ErrorCodeActive()) rc = 1;
   }
   if (setup_b) HYPRE_ParVectorDestroy(setup_b);
   if (setup_x) HYPRE_ParVectorDestroy(setup_x);
   if (!rc)
   {
      args->base.is_setup   = 1;
      runtime->setup_matrix = A;
   }
   return rc;
}

/*-----------------------------------------------------------------------------
 *-----------------------------------------------------------------------------*/

HYPRE_Int
hypredrv_NestedKrylovSolve(HYPRE_Solver solver, HYPRE_Matrix A, HYPRE_Vector b,
                           HYPRE_Vector x)
{
   NestedKrylov_args *args = (NestedKrylov_args *)solver;
   if (!args || !args->runtime)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Nested Krylov solve called with invalid solver");
      return 1;
   }
   NestedKrylovRuntime *runtime = args->runtime;
   if (!A) A = runtime->setup_matrix;
   if (!runtime->setup_matrix || !A)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Nested Krylov solve requires successful setup");
      return 1;
   }
   HYPRE_Int solve_rc    = runtime->ops->solve(runtime->solver, A, b, x);
   HYPRE_Int hypre_error = HYPRE_GetError();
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
hypredrv_NestedKrylovDestroy(NestedKrylov_args *args)
{
   if (!args) return;
   NestedKrylovRuntime *runtime = args->runtime;
   if (runtime)
   {
      runtime->ops->destroy(HYPREDRV_INTERFACE_IJ, runtime->solver);
      if (runtime->precon) hypredrv_PreconDestroy(&runtime->precon, NULL, 0);
      free(runtime);
      args->runtime = NULL;
   }
   args->base.is_setup = 0;
   /* Nested preconditioners have no outer driver managing reuse. Clear cached
    * native state while preserving their owned configuration for another create. */
   hypredrv_PreconArgsDestroyRuntimeState(args->precon_method, &args->precon);
}
