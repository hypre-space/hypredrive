/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/ssamg.h"
#include <string.h>
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
#include "HYPRE_sstruct_ls.h"
#endif

/*-----------------------------------------------------------------------------
 * Schema. Defaults are the standalone-solver ones (the preconditioner role
 * switches to one cycle with zero tolerance); method defaults match hypre's.
 *-----------------------------------------------------------------------------*/

/* interp_type defaults to structured interpolation (-1), hypre's documented
 * default. hypre's own initial value selects the additional unstructured
 * interpolation (0), which at hypre 3.2.1 reads out of bounds for some grid
 * sizes and fails in parallel on grids with inter-part graph entries. */
#define SSAMG_FIELDS(_X, _p)                                  \
   _X(_p, max_iter, hypredrv_FieldTypeNonNegIntSet, 100)      \
   _X(_p, print_level, hypredrv_FieldTypeIntSet, 0)           \
   _X(_p, logging, hypredrv_FieldTypeIntSet, 0)               \
   _X(_p, rel_change, hypredrv_FieldTypeIntSet, 0)            \
   _X(_p, max_levels, hypredrv_FieldTypeNonNegIntSet, 0)      \
   _X(_p, interp_type, hypredrv_FieldTypeIntSet, -1)          \
   _X(_p, relax_type, hypredrv_FieldTypeIntSet, 1)            \
   _X(_p, num_pre_relax, hypredrv_FieldTypeNonNegIntSet, 1)   \
   _X(_p, num_post_relax, hypredrv_FieldTypeNonNegIntSet, 1)  \
   _X(_p, num_coarse_relax, hypredrv_FieldTypeIntSet, -1)     \
   _X(_p, skip_relax, hypredrv_FieldTypeIntSet, 0)            \
   _X(_p, coarse_solver_type, hypredrv_FieldTypeIntSet, 0)    \
   _X(_p, max_coarse_size, hypredrv_FieldTypeNonNegIntSet, 0) \
   _X(_p, non_galerkin_rap, hypredrv_FieldTypeIntSet, 0)      \
   _X(_p, print_freq, hypredrv_FieldTypePositiveIntSet, 1)    \
   _X(_p, relative_tol, hypredrv_FieldTypeDoubleSet, 1.0e-6)  \
   _X(_p, relax_weight, hypredrv_FieldTypeDoubleSet, -1.0)

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_SCHEMA(SSAMG)
// clang-format on

StrIntMapArray
hypredrv_SSAMGGetValidValues(const char *key)
{
   if (hypredrv_StructuredIsOnOffKey(key)) return STR_INT_MAP_ARRAY_CREATE_ON_OFF();
   if (!strcmp(key, "relax_type"))
   {
      static StrIntMap map[] = {
         {"jacobi", 0}, {"weighted-jacobi", 1}, {"l1-jacobi", 2}, {"rb-gs", 10}};
      return STR_INT_MAP_ARRAY_CREATE(map);
   }
   if (!strcmp(key, "interp_type"))
   {
      static StrIntMap map[] = {{"structured", -1}, {"unstructured", 0}};
      return STR_INT_MAP_ARRAY_CREATE(map);
   }
   if (!strcmp(key, "coarse_solver_type"))
   {
      static StrIntMap map[] = {{"weighted-jacobi", 0}, {"boomeramg", 1}};
      return STR_INT_MAP_ARRAY_CREATE(map);
   }
   return STR_INT_MAP_ARRAY_VOID();
}

const char *
hypredrv_SSAMGArgsProblem(const SSAMG_args *args, hypredrv_StructuredRole role)
{
   const char *problem =
      hypredrv_StructuredStoppingProblem(args->max_iter, args->relative_tol, role);
   if (problem) return problem;
   if (args->num_coarse_relax < -1)
      return "num_coarse_relax must be nonnegative, or -1 for hypre's default";
   return hypredrv_StructuredWeightProblem(
      args->relax_weight, "relax_weight must be in (0, 2], or negative for "
                          "hypre's default weight");
}

const char *
hypredrv_SSAMGMatrixProblem(HYPRE_Matrix matrix)
{
   if (hypredrv_AlgebraSStructMaxVars(HYPREDRV_INTERFACE_SSTRUCT, matrix) != 1)
      return "SSAMG is supported for one variable per part only";
   return NULL;
}

/*-----------------------------------------------------------------------------
 * hypre wrappers
 *-----------------------------------------------------------------------------*/

#if HYPREDRV_HAVE_STRUCTURED_STRUCT

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_ADAPTERS(SSAMG, HYPRE_SStructSSAMG, HYPRE_SStructSolver,
                                    HYPRE_SStructMatrix, HYPRE_SStructVector)
// clang-format on

void
hypredrv_SSAMGCreate(MPI_Comm comm, const SSAMG_args *args, hypredrv_StructuredRole role,
                     HYPRE_Solver *solver_ptr)
{
   HYPRE_SStructSolver solver = NULL;
   *solver_ptr                = NULL;
   HYPRE_SStructSSAMGCreate(comm, &solver);
   if (!solver) return;
   HYPRE_SStructSSAMGSetMaxIter(solver, args->max_iter);
   HYPRE_SStructSSAMGSetTol(solver, args->relative_tol);
   HYPRE_SStructSSAMGSetRelChange(solver, args->rel_change);
   HYPRE_SStructSSAMGSetMaxLevels(solver, args->max_levels);
   HYPRE_SStructSSAMGSetInterpType(solver, args->interp_type);
   HYPRE_SStructSSAMGSetRelaxType(solver, args->relax_type);
   if (args->relax_weight > 0.0)
      HYPRE_SStructSSAMGSetRelaxWeight(solver, args->relax_weight);
   HYPRE_SStructSSAMGSetNumPreRelax(solver, args->num_pre_relax);
   HYPRE_SStructSSAMGSetNumPostRelax(solver, args->num_post_relax);
   if (args->num_coarse_relax >= 0)
      HYPRE_SStructSSAMGSetNumCoarseRelax(solver, args->num_coarse_relax);
   HYPRE_SStructSSAMGSetSkipRelax(solver, args->skip_relax);
   HYPRE_SStructSSAMGSetCoarseSolverType(solver, args->coarse_solver_type);
   HYPRE_SStructSSAMGSetMaxCoarseSize(solver, args->max_coarse_size);
   HYPRE_SStructSSAMGSetNonGalerkinRAP(solver, args->non_galerkin_rap);
   HYPRE_SStructSSAMGSetLogging(solver, args->logging);
   HYPRE_SStructSSAMGSetPrintLevel(solver, args->print_level);
   HYPRE_SStructSSAMGSetPrintFreq(solver, args->print_freq);
   if (role == HYPREDRV_STRUCTURED_PRECON) HYPRE_SStructSSAMGSetZeroGuess(solver);
   else HYPRE_SStructSSAMGSetNonZeroGuess(solver);
   *solver_ptr = (HYPRE_Solver)solver;
}

#else

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_STUBS(SSAMG)
// clang-format on

#endif /* HYPREDRV_HAVE_STRUCTURED_STRUCT */
