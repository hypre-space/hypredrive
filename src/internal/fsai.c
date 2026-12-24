/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/fsai.h"
#include "internal/gen_macros.h"
#include "internal/precision.h"

FIELD_MAP(k_fsai_algo, {"bj-afsai", 1}, {"bj-afsai-omp", 2}, {"bj-sfsai", 3});

#define FSAI_FIELDS(_X, _s)                                     \
   PRECISION_FIELD(_X, _s)                                      \
   _X(_s, max_iter, FIELD_INT, .i = 1)                          \
   _X(_s, print_level, FIELD_INT)                               \
   _X(_s, algo_type, FIELD_INT, .i = 1, .values = &k_fsai_algo) \
   _X(_s, ls_type, FIELD_INT, .i = 1)                           \
   _X(_s, max_steps, FIELD_INT, .i = 5)                         \
   _X(_s, max_step_size, FIELD_INT, .i = 3)                     \
   _X(_s, max_nnz_row, FIELD_INT, .i = 15)                      \
   _X(_s, num_levels, FIELD_INT, .i = 1)                        \
   _X(_s, eig_max_iters, FIELD_INT, .i = 5)                     \
   _X(_s, threshold, FIELD_REAL, .r = 1.0e-3)                   \
   _X(_s, kap_tolerance, FIELD_REAL, .r = 1.0e-3)               \
   _X(_s, tolerance, FIELD_REAL)

FIELD_SCHEMA(FSAI, FSAI_args)

void
hypredrv_FSAICreate(const FSAI_args *args, HYPRE_Solver *precon_ptr)
{
#if !HYPRE_CHECK_MIN_VERSION(22500, 0)
   (void)args;
   hypredrv_ErrorFail(ERROR_INVALID_PRECON, "FSAI requires hypre >= 2.25.0");
   *precon_ptr = NULL;
   return;
#else
   HYPRE_Solver precon = NULL;

   HYPRE_FSAICreate(&precon);

   HYPRE_FSAISetAlgoType(precon, args->algo_type);
   HYPRE_FSAISetMaxSteps(precon, args->max_steps);
   HYPRE_FSAISetMaxStepSize(precon, args->max_step_size);
   HYPRE_FSAISetEigMaxIters(precon, args->eig_max_iters);
   HYPRE_FSAISetKapTolerance(precon, args->kap_tolerance);
#if HYPRE_CHECK_MIN_VERSION(23000, 0)
   HYPRE_FSAISetLocalSolveType(precon, args->ls_type);
   HYPRE_FSAISetMaxNnzRow(precon, args->max_nnz_row);
   HYPRE_FSAISetNumLevels(precon, args->num_levels);
   HYPRE_FSAISetThreshold(precon, args->threshold);
#endif
   HYPRE_FSAISetMaxIterations(precon, args->max_iter);
   HYPRE_FSAISetTolerance(precon, args->tolerance);
   HYPRE_FSAISetPrintLevel(precon, hypredrv_PrecisionPrintLevel(args->print_level));

   *precon_ptr = precon;
#endif
}
