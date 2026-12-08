/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_DSUPERLU_HEADER
#define HYPREDRV_DSUPERLU_HEADER

#include "internal/direct_solver.h"

/* Only configuration data lives here. Native headers and owning pointers stay
 * in the implementation so solver_args remains copyable by value. */
typedef struct DSuperLU_args_struct
{
   DirectOptions common;
   uint32_t      provided;
   int           nprow, npcol;
   int           column_permutation, row_permutation;
   int           equilibration, replace_tiny_pivots, iterative_refinement;
   int           parallel_symbolic, diagonal_inverse;
   int           num_lookaheads, lookahead_etree, symmetric_pattern;
   int           relaxed_supernode_size, max_supernode_size, print_statistics;
} DSuperLU_args;

void           hypredrv_DSuperLUDefaults(void *);
StrArray       hypredrv_DSuperLUGetValidKeys(void);
StrIntMapArray hypredrv_DSuperLUGetValidValues(const char *);
bool           hypredrv_DSuperLUParse(void *, YAMLnode *, const YAMLnode *);
/* Disabled builds still validate configuration. Selecting the method reports
 * the missing dependency through DirectBackend.available. */
bool                       hypredrv_DSuperLUOptionsAgree(MPI_Comm, const DSuperLU_args *);
bool                       hypredrv_DSuperLUValidate(const void *);
extern const DirectBackend hypredrv_DSuperLUBackend;

#endif
