/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_BRIDGE_ROW_BOUNDS_HEADER
#define HYPREDRV_BRIDGE_ROW_BOUNDS_HEADER

#include "internal/compatibility.h"

typedef uint32_t (*hypredrv_BridgeBigIntFromI64Fn)(int64_t, const char *, HYPRE_BigInt *);

static inline uint32_t
hypredrv_BridgeRowBoundsFromI64(int64_t row_start_i64, int64_t row_end_i64,
                                HYPRE_BigInt *row_start, HYPRE_BigInt *row_end,
                                hypredrv_BridgeBigIntFromI64Fn convert)
{
   uint32_t code = convert(row_start_i64, "row_start", row_start);
   return code ? code : convert(row_end_i64, "row_end", row_end);
}

#endif /* HYPREDRV_BRIDGE_ROW_BOUNDS_HEADER */
