/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "vector_tags.h"
#include <stdlib.h>
#include "_hypre_parcsr_mv.h"
#include "internal/error.h"
#include "internal/linsys.h"
#include "internal/utils.h"
#include "object.h"

#if HYPRE_CHECK_MIN_VERSION(30000, 0)
typedef struct
{
   hypre_Vector *vector;
   HYPRE_Int    *tags;
   HYPRE_Int     owns_tags;
   HYPRE_Int     num_tags;
} VectorTagAttachment;

struct hypredrv_VectorTags
{
   HYPRE_Int          *data;
   VectorTagAttachment attachments[4];
   int                 count;
};

static bool
SolverPrintsBlockResiduals(const input_args *args)
{
   if (!args || args->general.exec_policy) return false;
   if (args->solver.method == SOLVER_GMRES) return (bool)(args->solver.print_level > 2);
   if (args->solver.method == SOLVER_FGMRES) return (bool)(args->solver.print_level > 1);
   return false;
}

static bool
VectorTagsLayoutValid(hypredrv_t *h)
{
   HYPRE_IJVector vecs[] = {
      hypredrv_VectorSlotIJ(&h->vec_b), hypredrv_VectorSlotIJ(&h->vec_x),
      hypredrv_VectorSlotIJ(&h->vec_x0), hypredrv_VectorSlotIJ(&h->vec_xref)};
   for (size_t i = 0; i < sizeof(vecs) / sizeof(vecs[0]); i++)
   {
      if (!vecs[i]) continue;
      hypre_ParVector *par = (hypre_ParVector *)hypredrv_IJVectorParVector(vecs[i]);
      if (!par ||
          (size_t)hypre_VectorSize(hypre_ParVectorLocalVector(par)) != h->dofmap->size)
         return false;
   }
   return true;
}

static void
VectorTagsAttach(hypredrv_VectorTags *ctx, HYPRE_IJVector ij, HYPRE_Int num_tags)
{
   if (!ij) return;
   hypre_Vector *local =
      hypre_ParVectorLocalVector((hypre_ParVector *)hypredrv_IJVectorParVector(ij));
   for (int i = 0; i < ctx->count; i++)
      if (ctx->attachments[i].vector == local) return;
   ctx->attachments[ctx->count++] =
      (VectorTagAttachment){.vector    = local,
                            .tags      = hypre_VectorTags(local),
                            .owns_tags = hypre_VectorOwnsTags(local),
                            .num_tags  = hypre_VectorNumTags(local)};
   HYPRE_IJVectorSetTags(ij, 0, num_tags, ctx->data);
}
#endif

void
hypredrv_VectorTagsClear(hypredrv_t *h)
{
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   hypredrv_VectorTags *ctx = h->vector_tags;
   if (!ctx) return;
   for (int i = 0; i < ctx->count; i++)
   {
      VectorTagAttachment *att          = &ctx->attachments[i];
      hypre_VectorTags(att->vector)     = att->tags;
      hypre_VectorOwnsTags(att->vector) = att->owns_tags;
      hypre_VectorNumTags(att->vector)  = att->num_tags;
   }
   free(ctx->data);
   free(ctx);
   h->vector_tags = NULL;
#else
   (void)h;
#endif
}

uint32_t
hypredrv_VectorTagsSet(hypredrv_t *h)
{
#if HYPRE_CHECK_MIN_VERSION(30000, 0)
   hypredrv_VectorTagsClear(h);
   if (!SolverPrintsBlockResiduals(h->iargs)) return ERROR_NONE;

   int valid     = (h->dofmap && (h->dofmap->data || !h->dofmap->size)) ? 1 : 0;
   int all_valid = 0;
   if (valid && !VectorTagsLayoutValid(h)) valid = -1;
   MPI_Allreduce(&valid, &all_valid, 1, MPI_INT, MPI_MIN, h->comm);
   if (all_valid < 0)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "Vector tag layout does not match the local dofmap");
   if (!all_valid) return ERROR_NONE;

   hypredrv_VectorTags *ctx =
      (hypredrv_VectorTags *)hypredrv_Calloc(1, sizeof(*ctx), "vector tag context");
   if (ctx)
      ctx->data =
         (HYPRE_Int *)hypredrv_Calloc(h->dofmap->size, sizeof(*ctx->data), "vector tags");
   if (!hypredrv_CommAllOk(h->comm, ctx && ctx->data))
   {
      if (ctx) free(ctx->data);
      free(ctx);
      return hypredrv_AllocationFailure("Memory allocation failed");
   }
   for (size_t i = 0; i < h->dofmap->size; i++)
      ctx->data[i] = (HYPRE_Int)h->dofmap->data[i];
   HYPRE_Int num_tags =
      h->dofmap->g_unique_size
         ? (HYPRE_Int)h->dofmap->g_unique_data[h->dofmap->g_unique_size - 1] + 1
         : 1;
   VectorTagsAttach(ctx, hypredrv_VectorSlotIJ(&h->vec_b), num_tags);
   VectorTagsAttach(ctx, hypredrv_VectorSlotIJ(&h->vec_x), num_tags);
   VectorTagsAttach(ctx, hypredrv_VectorSlotIJ(&h->vec_x0), num_tags);
   VectorTagsAttach(ctx, hypredrv_VectorSlotIJ(&h->vec_xref), num_tags);
   h->vector_tags = ctx;
#else
   (void)h;
#endif
   return ERROR_NONE;
}
