/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/precision.h"
#include "internal/utils.h"

#if HYPRE_CHECK_MIN_VERSION(30100, 55)

#include "HYPRE_parcsr_ls.h"
#include "internal/gen_macros.h"
#include "internal/schwarz.h"

FIELD_MAP(k_schwarz_variant, {"mp", 0}, {"ad", 1}, {"par-ad", 2}, {"par-mp", 3},
          {"mp-fw", 4}, {"ras-iluk", 10}, {"as-iluk", 11}, {"ras-ilut", 20},
          {"as-ilut", 21}, {"ras-amg", 30}, {"as-amg", 31}, {"ras-spdirect", 40},
          {"as-spdirect", 41});
FIELD_MAP(k_schwarz_local, {"iluk", 0}, {"ilut", 1}, {"amg", 2}, {"spdirect", 3},
          {"superlu", 3});

#define Schwarz_FIELDS(_X, _s)                                       \
   PRECISION_FIELD(_X, _s)                                           \
   _X(_s, variant, FIELD_INT, .i = 10, .values = &k_schwarz_variant) \
   _X(_s, overlap, FIELD_INT, .i = 1)                                \
   _X(_s, domain_type, FIELD_INT, .i = 2)                            \
   _X(_s, num_functions, FIELD_INT, .i = 1)                          \
   _X(_s, use_nonsymm, FIELD_INT)                                    \
   _X(_s, local_solver_type, FIELD_INT, .values = &k_schwarz_local)  \
   _X(_s, iluk_level_of_fill, FIELD_INT)                             \
   _X(_s, ilut_max_nnz_row, FIELD_INT, .i = 1000)                    \
   _X(_s, max_iter, FIELD_INT, .i = 1, .check = FIELD_GT0)           \
   _X(_s, print_level, FIELD_INT)                                    \
   _X(_s, logging, FIELD_INT)                                        \
   _X(_s, relax_weight, FIELD_REAL, .r = 1.0)                        \
   _X(_s, ilut_droptol, FIELD_REAL, .r = 1.0e-2)                     \
   _X(_s, tolerance, FIELD_REAL)

FIELD_SCHEMA(Schwarz, Schwarz_args)

void
hypredrv_SchwarzCreate(const Schwarz_args *args, HYPRE_Solver *precon_ptr)
{
   HYPRE_Solver precon = NULL;

   HYPRE_SchwarzCreate(&precon);
   HYPRE_SchwarzSetVariant(precon, args->variant);
   HYPRE_SchwarzSetOverlap(precon, args->overlap);
   HYPRE_SchwarzSetDomainType(precon, args->domain_type);
   HYPRE_SchwarzSetRelaxWeight(precon, args->relax_weight);
   HYPRE_SchwarzSetNumFunctions(precon, args->num_functions);
   HYPRE_SchwarzSetNonSymm(precon, args->use_nonsymm);
   HYPRE_SchwarzSetLocalSolverType(precon, args->local_solver_type);
   HYPRE_SchwarzSetILUKLevelOfFill(precon, args->iluk_level_of_fill);
   HYPRE_SchwarzSetILUTMaxNnzPerRow(precon, args->ilut_max_nnz_row);
   HYPRE_SchwarzSetILUTDroptol(precon, args->ilut_droptol);
   HYPRE_SchwarzSetMaxIter(precon, args->max_iter);
   HYPRE_SchwarzSetTol(precon, args->tolerance);
   HYPRE_SchwarzSetPrintLevel(precon, hypredrv_PrecisionPrintLevel(args->print_level));
   HYPRE_SchwarzSetLogging(precon, args->logging);

   *precon_ptr = precon;
}

#endif /* HYPRE_CHECK_MIN_VERSION(30100, 55) */
