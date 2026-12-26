/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/structured.h"
#include <stddef.h>
#include "HYPRE_sstruct_ls.h"
#include "HYPRE_struct_ls.h"
#include "internal/error.h"

/* `pfmg.<field>` reads the shared leading fields of any method's arguments (see
 * structured.h): keep every struct's layout in step with PFMG_args. */
#define STRUCTURED_HEAD_CHECK(_s)                                                       \
   _Static_assert(offsetof(_s, max_iter) == offsetof(PFMG_args, max_iter) &&            \
                     offsetof(_s, relative_tol) == offsetof(PFMG_args, relative_tol) && \
                     offsetof(_s, print_level) == offsetof(PFMG_args, print_level) &&   \
                     offsetof(_s, logging) == offsetof(PFMG_args, logging),             \
                  "structured leading fields")
#define STRUCTURED_REL_CHANGE_CHECK(_s)                                        \
   _Static_assert(offsetof(_s, rel_change) == offsetof(PFMG_args, rel_change), \
                  "structured rel_change")
STRUCTURED_HEAD_CHECK(SMG_args);
STRUCTURED_HEAD_CHECK(SysPFMG_args);
STRUCTURED_HEAD_CHECK(Split_args);
STRUCTURED_HEAD_CHECK(SSAMG_args);
STRUCTURED_REL_CHANGE_CHECK(SMG_args);
STRUCTURED_REL_CHANGE_CHECK(SysPFMG_args);
STRUCTURED_REL_CHANGE_CHECK(SSAMG_args);
#undef STRUCTURED_HEAD_CHECK
#undef STRUCTURED_REL_CHANGE_CHECK

/* Schemas. Defaults are a standalone solver's and otherwise hypre's own. */
FIELD_MAP(k_pfmg_relax, {"jacobi", 0}, {"weighted-jacobi", 1}, {"rb-gs", 2},
          {"rb-gs-nonsym", 3});
FIELD_MAP(k_pfmg_rap, {"galerkin", 0}, {"non-galerkin", 1}, {"general", 2});
FIELD_MAP(k_syspfmg_relax, {"jacobi", 0}, {"weighted-jacobi", 1}, {"rb-gs", 2});
FIELD_MAP(k_split_solver, {"smg", 11}, {"pfmg", 10}, {"jacobi", 17});
FIELD_MAP(k_ssamg_relax, {"jacobi", 0}, {"weighted-jacobi", 1}, {"l1-jacobi", 2},
          {"rb-gs", 10});
FIELD_MAP(k_ssamg_interp, {"structured", -1}, {"unstructured", 0});
FIELD_MAP(k_ssamg_coarse, {"weighted-jacobi", 0}, {"boomeramg", 1});

#define STRUCTURED_HEAD(_X, _s)                              \
   _X(_s, max_iter, FIELD_INT, .i = 100, .check = FIELD_GE0) \
   _X(_s, print_level, FIELD_INT)                            \
   _X(_s, logging, FIELD_INT)
#define STRUCTURED_RELAX(_X, _s)                                \
   _X(_s, num_pre_relax, FIELD_INT, .i = 1, .check = FIELD_GE0) \
   _X(_s, num_post_relax, FIELD_INT, .i = 1, .check = FIELD_GE0)

#define PFMG_FIELDS(_X, _s)                                       \
   STRUCTURED_HEAD(_X, _s)                                        \
   _X(_s, rel_change, FIELD_INT, FIELD_ONOFF)                     \
   _X(_s, max_levels, FIELD_INT, .check = FIELD_GE0)              \
   _X(_s, relax_type, FIELD_INT, .i = 1, .values = &k_pfmg_relax) \
   _X(_s, rap_type, FIELD_INT, .values = &k_pfmg_rap)             \
   STRUCTURED_RELAX(_X, _s)                                       \
   _X(_s, skip_relax, FIELD_INT, .i = 1, FIELD_ONOFF)             \
   _X(_s, relative_tol, FIELD_REAL, .r = 1.0e-6)                  \
   _X(_s, jacobi_weight, FIELD_REAL, .r = -1.0)
#define SMG_FIELDS(_X, _s)                           \
   STRUCTURED_HEAD(_X, _s)                           \
   _X(_s, rel_change, FIELD_INT, FIELD_ONOFF)        \
   _X(_s, memory_use, FIELD_INT, .check = FIELD_GE0) \
   STRUCTURED_RELAX(_X, _s)                          \
   _X(_s, relative_tol, FIELD_REAL, .r = 1.0e-6)
#define SysPFMG_FIELDS(_X, _s)                                       \
   STRUCTURED_HEAD(_X, _s)                                           \
   _X(_s, rel_change, FIELD_INT, FIELD_ONOFF)                        \
   _X(_s, relax_type, FIELD_INT, .i = 1, .values = &k_syspfmg_relax) \
   STRUCTURED_RELAX(_X, _s)                                          \
   _X(_s, skip_relax, FIELD_INT, .i = 1, FIELD_ONOFF)                \
   _X(_s, relative_tol, FIELD_REAL, .r = 1.0e-6)                     \
   _X(_s, jacobi_weight, FIELD_REAL, .r = -1.0)
#define Split_FIELDS(_X, _s)                                            \
   STRUCTURED_HEAD(_X, _s)                                              \
   _X(_s, struct_solver, FIELD_INT, .i = 11, .values = &k_split_solver) \
   _X(_s, relative_tol, FIELD_REAL, .r = 1.0e-6)
#define SSAMG_FIELDS(_X, _s)                                          \
   STRUCTURED_HEAD(_X, _s)                                            \
   _X(_s, rel_change, FIELD_INT, FIELD_ONOFF)                         \
   _X(_s, max_levels, FIELD_INT, .check = FIELD_GE0)                  \
   _X(_s, interp_type, FIELD_INT, .i = -1, .values = &k_ssamg_interp) \
   _X(_s, relax_type, FIELD_INT, .i = 1, .values = &k_ssamg_relax)    \
   STRUCTURED_RELAX(_X, _s)                                           \
   _X(_s, num_coarse_relax, FIELD_INT, .i = -1)                       \
   _X(_s, skip_relax, FIELD_INT, FIELD_ONOFF)                         \
   _X(_s, coarse_solver_type, FIELD_INT, .values = &k_ssamg_coarse)   \
   _X(_s, max_coarse_size, FIELD_INT, .check = FIELD_GE0)             \
   _X(_s, non_galerkin_rap, FIELD_INT, FIELD_ONOFF)                   \
   _X(_s, print_freq, FIELD_INT, .i = 1, .check = FIELD_GT0)          \
   _X(_s, relative_tol, FIELD_REAL, .r = 1.0e-6)                      \
   _X(_s, relax_weight, FIELD_REAL, .r = -1.0)

FIELD_SCHEMA(PFMG, PFMG_args)
FIELD_SCHEMA(SMG, SMG_args)
FIELD_SCHEMA(SysPFMG, SysPFMG_args)
FIELD_SCHEMA(Split, Split_args)
FIELD_SCHEMA(SSAMG, SSAMG_args)

void
hypredrv_StructuredArgsSetPreconRole(hypredrv_StructuredArgs *args)
{
   args->pfmg.max_iter     = 1;
   args->pfmg.relative_tol = 0.0;
}

static const char *
WeightProblem(HYPRE_Real weight, const char *message)
{
   return (weight != weight || weight == 0.0 || weight > 2.0) ? message : NULL;
}

const char *
hypredrv_StructuredArgsProblem(hypredrv_StructuredMethod      method,
                               const hypredrv_StructuredArgs *args, bool solver)
{
   HYPRE_Real tol = args->pfmg.relative_tol;
   /* NaN fails every ordered comparison. */
   if (!(tol >= 0.0 && tol < 1.0)) return "relative_tol must be in [0, 1)";
   if (solver && args->pfmg.max_iter == 0)
      return "max_iter must be positive for a standalone solver";
   switch (method)
   {
      case STRUCTURED_PFMG:
         return WeightProblem(args->pfmg.jacobi_weight,
                              "jacobi_weight must be in (0, 2], or negative for "
                              "hypre's computed weight");
      case STRUCTURED_SYSPFMG:
         return WeightProblem(args->syspfmg.jacobi_weight,
                              "jacobi_weight must be in (0, 2], or negative for "
                              "hypre's computed weight");
      case STRUCTURED_SSAMG:
         if (args->ssamg.num_coarse_relax < -1)
            return "num_coarse_relax must be nonnegative, or -1 for hypre's default";
         return WeightProblem(args->ssamg.relax_weight,
                              "relax_weight must be in (0, 2], or negative for "
                              "hypre's default weight");
      case STRUCTURED_SMG:
      case STRUCTURED_SPLIT:
         break;
   }
   return NULL;
}

const char *
hypredrv_StructuredMatrixProblem(hypredrv_StructuredMethod method, HYPRE_Matrix matrix)
{
   if (!matrix) return NULL;
   if (method == STRUCTURED_SYSPFMG) return hypredrv_AlgebraSysPFMGProblem(matrix);
   if (method == STRUCTURED_SSAMG) return hypredrv_AlgebraSSAMGProblem(matrix);
   if (method == STRUCTURED_SPLIT) return hypredrv_AlgebraDiagonalProblem(matrix);
   return NULL;
}

/* Typed thunks: hypre's entry points take family-specific handle types. */
#define STRUCTURED_THUNKS(_n, _hp, _S, _M, _V)                                \
   static HYPRE_Int _n##Setup(HYPRE_Solver s, HYPRE_Matrix A, HYPRE_Vector b, \
                              HYPRE_Vector x)                                 \
   {                                                                          \
      return _hp##Setup((_S)s, (_M)A, (_V)b, (_V)x);                          \
   }                                                                          \
   static HYPRE_Int _n##Solve(HYPRE_Solver s, HYPRE_Matrix A, HYPRE_Vector b, \
                              HYPRE_Vector x)                                 \
   {                                                                          \
      return _hp##Solve((_S)s, (_M)A, (_V)b, (_V)x);                          \
   }                                                                          \
   static HYPRE_Int _n##Destroy(HYPRE_Solver s)                               \
   {                                                                          \
      return _hp##Destroy((_S)s);                                             \
   }                                                                          \
   static HYPRE_Int _n##SetTol(HYPRE_Solver s, HYPRE_Real tol)                \
   {                                                                          \
      return _hp##SetTol((_S)s, tol);                                         \
   }                                                                          \
   static HYPRE_Int _n##Iterations(HYPRE_Solver s, HYPRE_Int *n)              \
   {                                                                          \
      return _hp##GetNumIterations((_S)s, n);                                 \
   }

STRUCTURED_THUNKS(PFMG, HYPRE_StructPFMG, HYPRE_StructSolver, HYPRE_StructMatrix,
                  HYPRE_StructVector)
STRUCTURED_THUNKS(SMG, HYPRE_StructSMG, HYPRE_StructSolver, HYPRE_StructMatrix,
                  HYPRE_StructVector)
STRUCTURED_THUNKS(SysPFMG, HYPRE_SStructSysPFMG, HYPRE_SStructSolver, HYPRE_SStructMatrix,
                  HYPRE_SStructVector)
STRUCTURED_THUNKS(Split, HYPRE_SStructSplit, HYPRE_SStructSolver, HYPRE_SStructMatrix,
                  HYPRE_SStructVector)
#if HYPREDRV_HAVE_STRUCTURED /* SSAMG first appears in hypre 3.0.0 */
STRUCTURED_THUNKS(SSAMG, HYPRE_SStructSSAMG, HYPRE_SStructSolver, HYPRE_SStructMatrix,
                  HYPRE_SStructVector)
#endif
#undef STRUCTURED_THUNKS

static HYPRE_Solver
PFMGCreate(MPI_Comm comm, const hypredrv_StructuredArgs *u, bool solver)
{
   const PFMG_args   *a = &u->pfmg;
   HYPRE_StructSolver s = NULL;
   HYPRE_StructPFMGCreate(comm, &s);
   if (!s) return NULL;
   HYPRE_StructPFMGSetMaxIter(s, a->max_iter);
   HYPRE_StructPFMGSetTol(s, a->relative_tol);
   HYPRE_StructPFMGSetRelChange(s, a->rel_change);
   HYPRE_StructPFMGSetMaxLevels(s, a->max_levels);
   HYPRE_StructPFMGSetRelaxType(s, a->relax_type);
   if (a->jacobi_weight > 0.0) HYPRE_StructPFMGSetJacobiWeight(s, a->jacobi_weight);
   HYPRE_StructPFMGSetRAPType(s, a->rap_type);
   HYPRE_StructPFMGSetNumPreRelax(s, a->num_pre_relax);
   HYPRE_StructPFMGSetNumPostRelax(s, a->num_post_relax);
   HYPRE_StructPFMGSetSkipRelax(s, a->skip_relax);
   HYPRE_StructPFMGSetLogging(s, a->logging);
   HYPRE_StructPFMGSetPrintLevel(s, a->print_level);
   (solver ? HYPRE_StructPFMGSetNonZeroGuess : HYPRE_StructPFMGSetZeroGuess)(s);
   return (HYPRE_Solver)s;
}

static HYPRE_Solver
SMGCreate(MPI_Comm comm, const hypredrv_StructuredArgs *u, bool solver)
{
   const SMG_args    *a = &u->smg;
   HYPRE_StructSolver s = NULL;
   HYPRE_StructSMGCreate(comm, &s);
   if (!s) return NULL;
   HYPRE_StructSMGSetMemoryUse(s, a->memory_use);
   HYPRE_StructSMGSetMaxIter(s, a->max_iter);
   HYPRE_StructSMGSetTol(s, a->relative_tol);
   HYPRE_StructSMGSetRelChange(s, a->rel_change);
   HYPRE_StructSMGSetNumPreRelax(s, a->num_pre_relax);
   HYPRE_StructSMGSetNumPostRelax(s, a->num_post_relax);
   HYPRE_StructSMGSetLogging(s, a->logging);
   HYPRE_StructSMGSetPrintLevel(s, a->print_level);
   (solver ? HYPRE_StructSMGSetNonZeroGuess : HYPRE_StructSMGSetZeroGuess)(s);
   return (HYPRE_Solver)s;
}

static HYPRE_Solver
SysPFMGCreate(MPI_Comm comm, const hypredrv_StructuredArgs *u, bool solver)
{
   const SysPFMG_args *a = &u->syspfmg;
   HYPRE_SStructSolver s = NULL;
   HYPRE_SStructSysPFMGCreate(comm, &s);
   if (!s) return NULL;
   HYPRE_SStructSysPFMGSetMaxIter(s, a->max_iter);
   HYPRE_SStructSysPFMGSetTol(s, a->relative_tol);
   HYPRE_SStructSysPFMGSetRelChange(s, a->rel_change);
   HYPRE_SStructSysPFMGSetRelaxType(s, a->relax_type);
   if (a->jacobi_weight > 0.0) HYPRE_SStructSysPFMGSetJacobiWeight(s, a->jacobi_weight);
   HYPRE_SStructSysPFMGSetNumPreRelax(s, a->num_pre_relax);
   HYPRE_SStructSysPFMGSetNumPostRelax(s, a->num_post_relax);
   HYPRE_SStructSysPFMGSetSkipRelax(s, a->skip_relax);
   HYPRE_SStructSysPFMGSetLogging(s, a->logging);
   HYPRE_SStructSysPFMGSetPrintLevel(s, a->print_level);
   (solver ? HYPRE_SStructSysPFMGSetNonZeroGuess : HYPRE_SStructSysPFMGSetZeroGuess)(s);
   return (HYPRE_Solver)s;
}

static HYPRE_Solver
SplitCreate(MPI_Comm comm, const hypredrv_StructuredArgs *u, bool solver)
{
   const Split_args   *a = &u->split;
   HYPRE_SStructSolver s = NULL;
   HYPRE_SStructSplitCreate(comm, &s);
   if (!s) return NULL;
   HYPRE_SStructSplitSetMaxIter(s, a->max_iter);
   HYPRE_SStructSplitSetTol(s, a->relative_tol);
   HYPRE_SStructSplitSetStructSolver(s, a->struct_solver);
#if HYPREDRV_HAVE_STRUCTURED
   HYPRE_SStructSplitSetLogging(s, a->logging);
   HYPRE_SStructSplitSetPrintLevel(s, a->print_level);
#endif
   /* Split reads the guess mode during setup, so it is fixed here. */
   (solver ? HYPRE_SStructSplitSetNonZeroGuess : HYPRE_SStructSplitSetZeroGuess)(s);
   return (HYPRE_Solver)s;
}

#if HYPREDRV_HAVE_STRUCTURED
static HYPRE_Solver
SSAMGCreate(MPI_Comm comm, const hypredrv_StructuredArgs *u, bool solver)
{
   const SSAMG_args   *a = &u->ssamg;
   HYPRE_SStructSolver s = NULL;
   HYPRE_SStructSSAMGCreate(comm, &s);
   if (!s) return NULL;
   HYPRE_SStructSSAMGSetMaxIter(s, a->max_iter);
   HYPRE_SStructSSAMGSetTol(s, a->relative_tol);
   HYPRE_SStructSSAMGSetRelChange(s, a->rel_change);
   HYPRE_SStructSSAMGSetMaxLevels(s, a->max_levels);
   HYPRE_SStructSSAMGSetInterpType(s, a->interp_type);
   HYPRE_SStructSSAMGSetRelaxType(s, a->relax_type);
   if (a->relax_weight > 0.0) HYPRE_SStructSSAMGSetRelaxWeight(s, a->relax_weight);
   HYPRE_SStructSSAMGSetNumPreRelax(s, a->num_pre_relax);
   HYPRE_SStructSSAMGSetNumPostRelax(s, a->num_post_relax);
   if (a->num_coarse_relax >= 0)
      HYPRE_SStructSSAMGSetNumCoarseRelax(s, a->num_coarse_relax);
   HYPRE_SStructSSAMGSetSkipRelax(s, a->skip_relax);
   HYPRE_SStructSSAMGSetCoarseSolverType(s, a->coarse_solver_type);
   HYPRE_SStructSSAMGSetMaxCoarseSize(s, a->max_coarse_size);
   HYPRE_SStructSSAMGSetNonGalerkinRAP(s, a->non_galerkin_rap);
   HYPRE_SStructSSAMGSetLogging(s, a->logging);
   HYPRE_SStructSSAMGSetPrintLevel(s, a->print_level);
   HYPRE_SStructSSAMGSetPrintFreq(s, a->print_freq);
   (solver ? HYPRE_SStructSSAMGSetNonZeroGuess : HYPRE_SStructSSAMGSetZeroGuess)(s);
   return (HYPRE_Solver)s;
}
#endif

typedef struct
{
   const FieldSchema *schema;
   hypredrv_Interface iface;
   HYPRE_Solver (*create)(MPI_Comm, const hypredrv_StructuredArgs *, bool);
   HYPRE_PtrToSolverFcn setup, solve;
   HYPRE_Int (*destroy)(HYPRE_Solver);
   HYPRE_Int (*set_tol)(HYPRE_Solver, HYPRE_Real);
   HYPRE_Int (*iterations)(HYPRE_Solver, HYPRE_Int *);
} StructuredOps;

#define STRUCTURED_OPS(_n, _iface) \
   {&hypredrv_##_n##Schema,        \
    _iface,                        \
    _n##Create,                    \
    _n##Setup,                     \
    _n##Solve,                     \
    _n##Destroy,                   \
    _n##SetTol,                    \
    _n##Iterations}
static const StructuredOps k_ops[] = {
   [STRUCTURED_PFMG]    = STRUCTURED_OPS(PFMG, HYPREDRV_INTERFACE_STRUCT),
   [STRUCTURED_SMG]     = STRUCTURED_OPS(SMG, HYPREDRV_INTERFACE_STRUCT),
   [STRUCTURED_SYSPFMG] = STRUCTURED_OPS(SysPFMG, HYPREDRV_INTERFACE_SSTRUCT),
   [STRUCTURED_SPLIT]   = STRUCTURED_OPS(Split, HYPREDRV_INTERFACE_SSTRUCT),
#if HYPREDRV_HAVE_STRUCTURED
   [STRUCTURED_SSAMG] = STRUCTURED_OPS(SSAMG, HYPREDRV_INTERFACE_SSTRUCT)};
#else
   [STRUCTURED_SSAMG] = {.schema = &hypredrv_SSAMGSchema,
                         .iface  = HYPREDRV_INTERFACE_SSTRUCT}};
#endif
#undef STRUCTURED_OPS

const FieldSchema *
hypredrv_StructuredSchema(hypredrv_StructuredMethod method)
{
   return k_ops[method].schema;
}

hypredrv_Interface
hypredrv_StructuredInterface(hypredrv_StructuredMethod method)
{
   return k_ops[method].iface;
}

void
hypredrv_StructuredCreate(hypredrv_StructuredMethod method, MPI_Comm comm,
                          const hypredrv_StructuredArgs *args, bool solver,
                          HYPRE_Solver *out)
{
   *out = k_ops[method].create ? k_ops[method].create(comm, args, solver) : NULL;
   if (!k_ops[method].create)
      hypredrv_ErrorFail(ERROR_INVALID_SOLVER, "ssamg requires hypre >= 3.0.0");
}

HYPRE_Int
hypredrv_StructuredSetup(hypredrv_StructuredMethod method, HYPRE_Solver s, HYPRE_Matrix A,
                         HYPRE_Vector b, HYPRE_Vector x)
{
   return k_ops[method].setup(s, A, b, x);
}

HYPRE_Int
hypredrv_StructuredSolve(hypredrv_StructuredMethod method, HYPRE_Solver s, HYPRE_Matrix A,
                         HYPRE_Vector b, HYPRE_Vector x)
{
   return k_ops[method].solve(s, A, b, x);
}

HYPRE_Int
hypredrv_StructuredDestroy(hypredrv_StructuredMethod method, HYPRE_Solver s)
{
   return s ? k_ops[method].destroy(s) : 0;
}

HYPRE_Int
hypredrv_StructuredSetTol(hypredrv_StructuredMethod method, HYPRE_Solver s,
                          HYPRE_Real tol)
{
   return k_ops[method].set_tol(s, tol);
}

HYPRE_Int
hypredrv_StructuredGetNumIterations(hypredrv_StructuredMethod method, HYPRE_Solver s,
                                    HYPRE_Int *iterations)
{
   return k_ops[method].iterations(s, iterations);
}
