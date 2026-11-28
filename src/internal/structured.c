/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/structured.h"
#include <string.h>
#include "internal/error.h"

const char *
hypredrv_StructuredStoppingProblem(HYPRE_Int max_iter, HYPRE_Real tol,
                                   hypredrv_StructuredRole role)
{
   /* NaN fails the first comparison without raising on an ordered compare. */
   if (tol != tol || tol < 0.0 || tol >= 1.0) return "relative_tol must be in [0, 1)";
   if (role == HYPREDRV_STRUCTURED_SOLVER && max_iter == 0)
      return "max_iter must be positive for a standalone solver";
   return NULL;
}

const char *
hypredrv_StructuredWeightProblem(HYPRE_Real weight, const char *message)
{
   return (weight != weight || weight == 0.0 || weight > 2.0) ? message : NULL;
}

bool
hypredrv_StructuredIsOnOffKey(const char *key)
{
   return (bool)(!strcmp(key, "rel_change") || !strcmp(key, "skip_relax") ||
                 !strcmp(key, "non_galerkin_rap"));
}

void
hypredrv_StructuredUnavailable(HYPRE_Solver *solver_ptr)
{
   *solver_ptr = NULL;
   hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
   hypredrv_ErrorMsgAdd("Native Struct/SStruct solvers require hypre >= 3.0.0");
}
