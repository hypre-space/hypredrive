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

/* An attachment: the application's handle, whether the object owns it, and the
 * interface it was attached under (fixed at attachment). `kind` is last, so
 * {handle, owned} initializers select IJ. */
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

/* The only way to read a slot as an IJ object: a Struct/SStruct slot yields NULL. */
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

static inline bool
hypredrv_AttachmentIsOwned(bool library_mode)
{
   return (bool)!library_mode;
}

static inline void
hypredrv_MatrixSlotRelease(hypredrv_MatrixSlot *slot)
{
   if (slot->owned) hypredrv_AlgebraMatrixDestroy(slot->kind, slot->handle);
   *slot = (hypredrv_MatrixSlot){NULL, false, HYPREDRV_INTERFACE_IJ};
}

static inline void
hypredrv_VectorSlotRelease(hypredrv_VectorSlot *slot)
{
   if (slot->owned) hypredrv_AlgebraVectorDestroy(slot->kind, slot->handle);
   *slot = (hypredrv_VectorSlot){NULL, false, HYPREDRV_INTERFACE_IJ};
}

#endif
