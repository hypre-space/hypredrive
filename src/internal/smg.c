/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/smg.h"
#include <string.h>
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
#include "HYPRE_struct_ls.h"
#endif

/*-----------------------------------------------------------------------------
 * Schema. Defaults are the standalone-solver ones (the preconditioner role
 * switches to one cycle with zero tolerance); method defaults match hypre's.
 *-----------------------------------------------------------------------------*/

#define SMG_FIELDS(_X, _p)                                   \
   _X(_p, max_iter, hypredrv_FieldTypeNonNegIntSet, 100)     \
   _X(_p, print_level, hypredrv_FieldTypeIntSet, 0)          \
   _X(_p, logging, hypredrv_FieldTypeIntSet, 0)              \
   _X(_p, rel_change, hypredrv_FieldTypeIntSet, 0)           \
   _X(_p, memory_use, hypredrv_FieldTypeNonNegIntSet, 0)     \
   _X(_p, num_pre_relax, hypredrv_FieldTypeNonNegIntSet, 1)  \
   _X(_p, num_post_relax, hypredrv_FieldTypeNonNegIntSet, 1) \
   _X(_p, relative_tol, hypredrv_FieldTypeDoubleSet, 1.0e-6)

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_SCHEMA(SMG)
// clang-format on

StrIntMapArray
hypredrv_SMGGetValidValues(const char *key)
{
   if (hypredrv_StructuredIsOnOffKey(key)) return STR_INT_MAP_ARRAY_CREATE_ON_OFF();
   return STR_INT_MAP_ARRAY_VOID();
}

const char *
hypredrv_SMGArgsProblem(const SMG_args *args, hypredrv_StructuredRole role)
{
   return hypredrv_StructuredStoppingProblem(args->max_iter, args->relative_tol, role);
}

/*-----------------------------------------------------------------------------
 * hypre wrappers
 *-----------------------------------------------------------------------------*/

#if HYPREDRV_HAVE_STRUCTURED_STRUCT

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_ADAPTERS(SMG, HYPRE_StructSMG, HYPRE_StructSolver,
                                    HYPRE_StructMatrix, HYPRE_StructVector)
// clang-format on

void
hypredrv_SMGCreate(MPI_Comm comm, const SMG_args *args, hypredrv_StructuredRole role,
                   HYPRE_Solver *solver_ptr)
{
   HYPRE_StructSolver solver = NULL;
   *solver_ptr               = NULL;
   HYPRE_StructSMGCreate(comm, &solver);
   if (!solver) return;
   HYPRE_StructSMGSetMemoryUse(solver, args->memory_use);
   HYPRE_StructSMGSetMaxIter(solver, args->max_iter);
   HYPRE_StructSMGSetTol(solver, args->relative_tol);
   HYPRE_StructSMGSetRelChange(solver, args->rel_change);
   HYPRE_StructSMGSetNumPreRelax(solver, args->num_pre_relax);
   HYPRE_StructSMGSetNumPostRelax(solver, args->num_post_relax);
   HYPRE_StructSMGSetLogging(solver, args->logging);
   HYPRE_StructSMGSetPrintLevel(solver, args->print_level);
   if (role == HYPREDRV_STRUCTURED_PRECON) HYPRE_StructSMGSetZeroGuess(solver);
   else HYPRE_StructSMGSetNonZeroGuess(solver);
   *solver_ptr = (HYPRE_Solver)solver;
}

#else

// clang-format off
HYPREDRV_STRUCTURED_DEFINE_STUBS(SMG)
// clang-format on

#endif /* HYPREDRV_HAVE_STRUCTURED_STRUCT */
