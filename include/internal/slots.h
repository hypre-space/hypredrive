/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_SLOTS_HEADER
#define HYPREDRV_SLOTS_HEADER

#include <stdbool.h>
#include <stddef.h>
#include "HYPRE_IJ_mv.h"
#include "internal/algebra.h"

/* An attachment records the opaque handle the application supplied, whether
 * the object owns it, and the interface it was attached under. The kind is
 * fixed at attachment and is never reinterpreted from later configuration.
 * `kind` stays last so positional {handle, owned} initializers select IJ. */
typedef struct
{
   HYPRE_Matrix       handle;
   bool               owned;
   hypredrv_Interface kind;
} hypredrv_MatrixSlot;

typedef struct
{
   HYPRE_Vector       handle;
   bool               owned;
   hypredrv_Interface kind;
} hypredrv_VectorSlot;

static inline bool
hypredrv_AttachmentIsOwned(bool library_mode)
{
   return (bool)!library_mode;
}

/* Checked IJ accessors: the only way to use a slot handle as an IJ object.
 * A slot attached under a Struct/SStruct interface yields NULL, so IJ-only code paths
 * see a missing object instead of misreading a Struct/SStruct handle. */
static inline HYPRE_IJMatrix
hypredrv_MatrixSlotIJ(const hypredrv_MatrixSlot *slot)
{
   return slot->kind == HYPREDRV_INTERFACE_IJ ? (HYPRE_IJMatrix)slot->handle : NULL;
}

static inline HYPRE_IJVector
hypredrv_VectorSlotIJ(const hypredrv_VectorSlot *slot)
{
   return slot->kind == HYPREDRV_INTERFACE_IJ ? (HYPRE_IJVector)slot->handle : NULL;
}

static inline void
hypredrv_MatrixSlotRelease(hypredrv_MatrixSlot *slot)
{
   if (slot->handle && slot->owned)
   {
      hypredrv_AlgebraMatrixDestroy(slot->kind, slot->handle);
   }
   slot->handle = NULL;
   slot->owned  = false;
   slot->kind   = HYPREDRV_INTERFACE_IJ;
}

static inline void
hypredrv_VectorSlotRelease(hypredrv_VectorSlot *slot)
{
   if (slot->handle && slot->owned)
   {
      hypredrv_AlgebraVectorDestroy(slot->kind, slot->handle);
   }
   slot->handle = NULL;
   slot->owned  = false;
   slot->kind   = HYPREDRV_INTERFACE_IJ;
}

#endif
