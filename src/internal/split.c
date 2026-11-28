/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/split.h"
#include <string.h>
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
#include "HYPRE_sstruct_ls.h"
#endif

/*-----------------------------------------------------------------------------
 * Schema. Defaults are the standalone-solver ones (the preconditioner role
 * switches to one cycle with zero tolerance); method defaults match hypre's.
 *-----------------------------------------------------------------------------*/

/* Diagonal Struct solver ids, as defined by HYPRE_sstruct_ls.h. */
enum
{
   SPLIT_STRUCT_PFMG   = 10,
   SPLIT_STRUCT_SMG    = 11,
   SPLIT_STRUCT_JACOBI = 17
};

#define Split_FIELDS(_X, _p)                                         \
   _X(_p, max_iter, hypredrv_FieldTypeNonNegIntSet, 100)             \
   _X(_p, print_level, hypredrv_FieldTypeIntSet, 0)                  \
   _X(_p, logging, hypredrv_FieldTypeIntSet, 0)                      \
   _X(_p, struct_solver, hypredrv_FieldTypeIntSet, SPLIT_STRUCT_SMG) \
   _X(_p, relative_tol, hypredrv_FieldTypeDoubleSet, 1.0e-6)

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_SCHEMA(Split)
// clang-format on

StrIntMapArray
hypredrv_SplitGetValidValues(const char *key)
{
   if (!strcmp(key, "struct_solver"))
   {
      static StrIntMap map[] = {{"smg", SPLIT_STRUCT_SMG},
                                {"pfmg", SPLIT_STRUCT_PFMG},
                                {"jacobi", SPLIT_STRUCT_JACOBI}};
      return STR_INT_MAP_ARRAY_CREATE(map);
   }
   return STR_INT_MAP_ARRAY_VOID();
}

const char *
hypredrv_SplitArgsProblem(const Split_args *args, hypredrv_StructuredRole role)
{
   return hypredrv_StructuredStoppingProblem(args->max_iter, args->relative_tol, role);
}

/*-----------------------------------------------------------------------------
 * hypre wrappers
 *-----------------------------------------------------------------------------*/

#if HYPREDRV_HAVE_STRUCTURED_STRUCT

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_ADAPTERS(Split, HYPRE_SStructSplit, HYPRE_SStructSolver,
                                    HYPRE_SStructMatrix, HYPRE_SStructVector)
// clang-format on

void
hypredrv_SplitCreate(MPI_Comm comm, const Split_args *args, hypredrv_StructuredRole role,
                     HYPRE_Solver *solver_ptr)
{
   HYPRE_SStructSolver solver = NULL;
   *solver_ptr                = NULL;
   HYPRE_SStructSplitCreate(comm, &solver);
   if (!solver) return;
   HYPRE_SStructSplitSetMaxIter(solver, args->max_iter);
   HYPRE_SStructSplitSetTol(solver, args->relative_tol);
   HYPRE_SStructSplitSetStructSolver(solver, args->struct_solver);
   HYPRE_SStructSplitSetLogging(solver, args->logging);
   HYPRE_SStructSplitSetPrintLevel(solver, args->print_level);
   /* Split reads the guess mode during setup, so it is fixed here. */
   if (role == HYPREDRV_STRUCTURED_PRECON) HYPRE_SStructSplitSetZeroGuess(solver);
   else HYPRE_SStructSplitSetNonZeroGuess(solver);
   *solver_ptr = (HYPRE_Solver)solver;
}

#else

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_STUBS(Split)
// clang-format on

#endif /* HYPREDRV_HAVE_STRUCTURED_STRUCT */
