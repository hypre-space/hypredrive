/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/pfmg.h"
#include <string.h>
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
#include "HYPRE_struct_ls.h"
#endif

/*-----------------------------------------------------------------------------
 * Schema. Defaults are the standalone-solver ones (the preconditioner role
 * switches to one cycle with zero tolerance); method defaults match hypre's.
 *-----------------------------------------------------------------------------*/

#define PFMG_FIELDS(_X, _p)                                  \
   _X(_p, max_iter, hypredrv_FieldTypeNonNegIntSet, 100)     \
   _X(_p, print_level, hypredrv_FieldTypeIntSet, 0)          \
   _X(_p, logging, hypredrv_FieldTypeIntSet, 0)              \
   _X(_p, rel_change, hypredrv_FieldTypeIntSet, 0)           \
   _X(_p, max_levels, hypredrv_FieldTypeNonNegIntSet, 0)     \
   _X(_p, relax_type, hypredrv_FieldTypeIntSet, 1)           \
   _X(_p, rap_type, hypredrv_FieldTypeNonNegIntSet, 0)       \
   _X(_p, num_pre_relax, hypredrv_FieldTypeNonNegIntSet, 1)  \
   _X(_p, num_post_relax, hypredrv_FieldTypeNonNegIntSet, 1) \
   _X(_p, skip_relax, hypredrv_FieldTypeIntSet, 1)           \
   _X(_p, relative_tol, hypredrv_FieldTypeDoubleSet, 1.0e-6) \
   _X(_p, jacobi_weight, hypredrv_FieldTypeDoubleSet, -1.0)

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_SCHEMA(PFMG)
// clang-format on

StrIntMapArray
hypredrv_PFMGGetValidValues(const char *key)
{
   if (hypredrv_StructuredIsOnOffKey(key)) return STR_INT_MAP_ARRAY_CREATE_ON_OFF();
   if (!strcmp(key, "relax_type"))
   {
      static StrIntMap map[] = {
         {"jacobi", 0}, {"weighted-jacobi", 1}, {"rb-gs", 2}, {"rb-gs-nonsym", 3}};
      return STR_INT_MAP_ARRAY_CREATE(map);
   }
   if (!strcmp(key, "rap_type"))
   {
      static StrIntMap map[] = {{"galerkin", 0}, {"non-galerkin", 1}, {"general", 2}};
      return STR_INT_MAP_ARRAY_CREATE(map);
   }
   return STR_INT_MAP_ARRAY_VOID();
}

const char *
hypredrv_PFMGArgsProblem(const PFMG_args *args, hypredrv_StructuredRole role)
{
   const char *problem =
      hypredrv_StructuredStoppingProblem(args->max_iter, args->relative_tol, role);
   if (problem) return problem;
   return hypredrv_StructuredWeightProblem(
      args->jacobi_weight, "jacobi_weight must be in (0, 2], or negative for "
                           "hypre's computed weight");
}

/*-----------------------------------------------------------------------------
 * hypre wrappers
 *-----------------------------------------------------------------------------*/

#if HYPREDRV_HAVE_STRUCTURED_STRUCT

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_ADAPTERS(PFMG, HYPRE_StructPFMG, HYPRE_StructSolver,
                                    HYPRE_StructMatrix, HYPRE_StructVector)
// clang-format on

void
hypredrv_PFMGCreate(MPI_Comm comm, const PFMG_args *args, hypredrv_StructuredRole role,
                    HYPRE_Solver *solver_ptr)
{
   HYPRE_StructSolver solver = NULL;
   *solver_ptr               = NULL;
   HYPRE_StructPFMGCreate(comm, &solver);
   if (!solver) return;
   HYPRE_StructPFMGSetMaxIter(solver, args->max_iter);
   HYPRE_StructPFMGSetTol(solver, args->relative_tol);
   HYPRE_StructPFMGSetRelChange(solver, args->rel_change);
   HYPRE_StructPFMGSetMaxLevels(solver, args->max_levels);
   HYPRE_StructPFMGSetRelaxType(solver, args->relax_type);
   if (args->jacobi_weight > 0.0)
      HYPRE_StructPFMGSetJacobiWeight(solver, args->jacobi_weight);
   HYPRE_StructPFMGSetRAPType(solver, args->rap_type);
   HYPRE_StructPFMGSetNumPreRelax(solver, args->num_pre_relax);
   HYPRE_StructPFMGSetNumPostRelax(solver, args->num_post_relax);
   HYPRE_StructPFMGSetSkipRelax(solver, args->skip_relax);
   HYPRE_StructPFMGSetLogging(solver, args->logging);
   HYPRE_StructPFMGSetPrintLevel(solver, args->print_level);
   if (role == HYPREDRV_STRUCTURED_PRECON) HYPRE_StructPFMGSetZeroGuess(solver);
   else HYPRE_StructPFMGSetNonZeroGuess(solver);
   *solver_ptr = (HYPRE_Solver)solver;
}

#else

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_STUBS(PFMG)
// clang-format on

#endif /* HYPREDRV_HAVE_STRUCTURED_STRUCT */
