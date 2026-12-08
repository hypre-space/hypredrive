/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/cheby.h"
#include "internal/gen_macros.h"

#define Cheby_FIELDS(_X, _s)           \
   _X(_s, order, FIELD_INT, .i = 2)    \
   _X(_s, eig_est, FIELD_INT, .i = 10) \
   _X(_s, variant, FIELD_INT)          \
   _X(_s, scale, FIELD_INT, .i = 1)    \
   _X(_s, fraction, FIELD_REAL, .r = 0.3)

FIELD_SCHEMA(Cheby, Cheby_args)
