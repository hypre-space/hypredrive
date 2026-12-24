/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/ilu.h"
#include "internal/gen_macros.h"
#include "internal/precision.h"

FIELD_MAP(k_ilu_type, {"bj-iluk", 0}, {"bj-ilut", 1}, {"gmres-iluk", 10},
          {"gmres-ilut", 11}, {"nsh-iluk", 20}, {"nsh-ilut", 21}, {"ras-iluk", 30},
          {"ras-ilut", 31}, {"ddpq-gmres-iluk", 40}, {"ddpq-gmres-ilut", 41},
          {"rap-mod-ilu0", 50});

#define ILU_FIELDS(_X, _s)                                        \
   PRECISION_FIELD(_X, _s)                                        \
   _X(_s, max_iter, FIELD_INT, .i = 1, .check = FIELD_GT0)        \
   _X(_s, print_level, FIELD_INT)                                 \
   _X(_s, type, FIELD_INT, .values = &k_ilu_type)                 \
   _X(_s, fill_level, FIELD_INT)                                  \
   _X(_s, reordering, FIELD_INT)                                  \
   _X(_s, tri_solve, FIELD_INT, .i = 1)                           \
   _X(_s, lower_jac_iters, FIELD_INT, .i = 5, .check = FIELD_GT0) \
   _X(_s, upper_jac_iters, FIELD_INT, .i = 5, .check = FIELD_GT0) \
   _X(_s, max_row_nnz, FIELD_INT, .i = 200, .check = FIELD_GE0)   \
   _X(_s, schur_max_iter, FIELD_INT, .i = 3)                      \
   _X(_s, droptol, FIELD_REAL, .r = 1.0e-02)                      \
   _X(_s, nsh_droptol, FIELD_REAL, .r = 1.0e-02)                  \
   _X(_s, tolerance, FIELD_REAL)

FIELD_SCHEMA(ILU, ILU_args)

void
hypredrv_ILUCreate(const ILU_args *args, HYPRE_Solver *precon_ptr)
{
   HYPRE_Solver precon = NULL;

   HYPRE_ILUCreate(&precon);

   HYPRE_ILUSetType(precon, args->type);
   HYPRE_ILUSetLevelOfFill(precon, args->fill_level);
#if HYPREDRV_HYPRE_RELEASE_NUMBER == 22900
   /* hypre 2.29.0's host triangular solve dereferences a NULL permutation
    * when local reordering is disabled. Request its supported local ordering
    * for the default-zero case; hypre 2.30.0 fixes the identity path. */
   HYPRE_ILUSetLocalReordering(precon, args->reordering ? args->reordering : 1);
#else
   HYPRE_ILUSetLocalReordering(precon, args->reordering);
#endif
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   HYPRE_ILUSetTriSolve(precon, args->tri_solve);
   HYPRE_ILUSetLowerJacobiIters(precon, args->lower_jac_iters);
   HYPRE_ILUSetUpperJacobiIters(precon, args->upper_jac_iters);
#endif
   HYPRE_ILUSetPrintLevel(precon, hypredrv_PrecisionPrintLevel(args->print_level));
   HYPRE_ILUSetMaxIter(precon, args->max_iter);
   HYPRE_ILUSetTol(precon, args->tolerance);
   HYPRE_ILUSetMaxNnzPerRow(precon, args->max_row_nnz);
   HYPRE_ILUSetDropThreshold(precon, args->droptol);

   HYPRE_Int t = args->type;
   if (t == 10 || t == 11 || t == 20 || t == 21 || t == 40 || t == 41 || t == 50)
      HYPRE_ILUSetSchurMaxIter(precon, args->schur_max_iter);
   if (t == 20 || t == 21) HYPRE_ILUSetNSHDropThreshold(precon, args->nsh_droptol);

   *precon_ptr = precon;
}
