/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/syspfmg.h"
#include <string.h>
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
#include "HYPRE_sstruct_ls.h"
#endif

/*-----------------------------------------------------------------------------
 * Schema. Defaults are the standalone-solver ones (the preconditioner role
 * switches to one cycle with zero tolerance); method defaults match hypre's.
 *-----------------------------------------------------------------------------*/

#define SysPFMG_FIELDS(_X, _p)                               \
   _X(_p, max_iter, hypredrv_FieldTypeNonNegIntSet, 100)     \
   _X(_p, print_level, hypredrv_FieldTypeIntSet, 0)          \
   _X(_p, logging, hypredrv_FieldTypeIntSet, 0)              \
   _X(_p, rel_change, hypredrv_FieldTypeIntSet, 0)           \
   _X(_p, relax_type, hypredrv_FieldTypeIntSet, 1)           \
   _X(_p, num_pre_relax, hypredrv_FieldTypeNonNegIntSet, 1)  \
   _X(_p, num_post_relax, hypredrv_FieldTypeNonNegIntSet, 1) \
   _X(_p, skip_relax, hypredrv_FieldTypeIntSet, 1)           \
   _X(_p, relative_tol, hypredrv_FieldTypeDoubleSet, 1.0e-6) \
   _X(_p, jacobi_weight, hypredrv_FieldTypeDoubleSet, -1.0)

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_SCHEMA(SysPFMG)
// clang-format on

StrIntMapArray
hypredrv_SysPFMGGetValidValues(const char *key)
{
   if (hypredrv_StructuredIsOnOffKey(key)) return STR_INT_MAP_ARRAY_CREATE_ON_OFF();
   if (!strcmp(key, "relax_type"))
   {
      static StrIntMap map[] = {{"jacobi", 0}, {"weighted-jacobi", 1}, {"rb-gs", 2}};
      return STR_INT_MAP_ARRAY_CREATE(map);
   }
   return STR_INT_MAP_ARRAY_VOID();
}

const char *
hypredrv_SysPFMGArgsProblem(const SysPFMG_args *args, hypredrv_StructuredRole role)
{
   const char *problem =
      hypredrv_StructuredStoppingProblem(args->max_iter, args->relative_tol, role);
   if (problem) return problem;
   return hypredrv_StructuredWeightProblem(
      args->jacobi_weight, "jacobi_weight must be in (0, 2], or negative for "
                           "hypre's computed weight");
}

const char *
hypredrv_SysPFMGMatrixProblem(HYPRE_Matrix matrix)
{
   if (hypredrv_AlgebraSStructNumParts(HYPREDRV_INTERFACE_SSTRUCT, matrix) != 1)
      return "SysPFMG supports a single part only (it reads part 0 and ignores the "
             "rest); use ssamg or split for multi-part systems";
   if (!hypredrv_AlgebraSStructCellCentered(HYPREDRV_INTERFACE_SSTRUCT, matrix))
      return "SysPFMG supports cell-centered variables only";
   return NULL;
}

/*-----------------------------------------------------------------------------
 * hypre wrappers
 *-----------------------------------------------------------------------------*/

#if HYPREDRV_HAVE_STRUCTURED_STRUCT

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_ADAPTERS(SysPFMG, HYPRE_SStructSysPFMG, HYPRE_SStructSolver,
                                    HYPRE_SStructMatrix, HYPRE_SStructVector)
// clang-format on

void
hypredrv_SysPFMGCreate(MPI_Comm comm, const SysPFMG_args *args,
                       hypredrv_StructuredRole role, HYPRE_Solver *solver_ptr)
{
   HYPRE_SStructSolver solver = NULL;
   *solver_ptr                = NULL;
   HYPRE_SStructSysPFMGCreate(comm, &solver);
   if (!solver) return;
   HYPRE_SStructSysPFMGSetMaxIter(solver, args->max_iter);
   HYPRE_SStructSysPFMGSetTol(solver, args->relative_tol);
   HYPRE_SStructSysPFMGSetRelChange(solver, args->rel_change);
   HYPRE_SStructSysPFMGSetRelaxType(solver, args->relax_type);
   if (args->jacobi_weight > 0.0)
      HYPRE_SStructSysPFMGSetJacobiWeight(solver, args->jacobi_weight);
   HYPRE_SStructSysPFMGSetNumPreRelax(solver, args->num_pre_relax);
   HYPRE_SStructSysPFMGSetNumPostRelax(solver, args->num_post_relax);
   HYPRE_SStructSysPFMGSetSkipRelax(solver, args->skip_relax);
   HYPRE_SStructSysPFMGSetLogging(solver, args->logging);
   HYPRE_SStructSysPFMGSetPrintLevel(solver, args->print_level);
   if (role == HYPREDRV_STRUCTURED_PRECON) HYPRE_SStructSysPFMGSetZeroGuess(solver);
   else HYPRE_SStructSysPFMGSetNonZeroGuess(solver);
   *solver_ptr = (HYPRE_Solver)solver;
}

#else

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_STUBS(SysPFMG)
// clang-format on

#endif /* HYPREDRV_HAVE_STRUCTURED_STRUCT */
