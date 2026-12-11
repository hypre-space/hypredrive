/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_BRIDGE_INTERFACE_HEADER
#define HYPREDRV_BRIDGE_INTERFACE_HEADER

#include <stdint.h>

/* Language bridges offer array conveniences (row ranges, local lengths, value
 * copies) that read the driver's matrix and vectors as IJ objects. That is
 * valid only under the default `linear_system.interface: ij`: under `struct`
 * or `sstruct` the same getters return Struct/SStruct handles, which must stay
 * opaque. The bridges see only the public API, which has no interface query,
 * so they ask through an IJ-only entry point instead.
 *
 * hypredrive rejects every IJ-only entry point under a Struct/SStruct interface with
 * this bit set next to the invalid-value bit; no IJ code path of those entry
 * points sets it. */
#define HYPREDRV_BRIDGE_STRUCTURED_INTERFACE_BIT 0x00000400u /* ERROR_UNEXPECTED_VAL */

/* Returns 0 when the object uses the IJ interface, and otherwise the error code
 * of the rejected call, whose message names the interface. `probe` is a call
 * to an IJ-only entry point with arguments that have no side effects, e.g.
 * HYPREDRV_LinearSystemCopySolutionValues(h, 0, NULL). An IJ-side failure of
 * the probe (such as a missing solution) is not an interface error: `clear`
 * (HYPREDRV_ErrorCodeClear) discards it. */
static inline uint32_t
hypredrv_BridgeRequireIJ(uint32_t probe, void (*clear)(void))
{
   if (probe & HYPREDRV_BRIDGE_STRUCTURED_INTERFACE_BIT)
   {
      return probe;
   }
   if (probe != 0u)
   {
      clear();
   }
   return 0u;
}

#endif /* HYPREDRV_BRIDGE_INTERFACE_HEADER */
