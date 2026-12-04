/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <stdint.h>
#include "HYPRE.h"
#include "HYPRE_IJ_mv.h"
#include "HYPRE_parcsr_mv.h"
#include "_hypre_parcsr_mv.h"
#include "_hypre_utilities.h" // for hypre_TAlloc, hypre_TMemcpy, hypre_TFree
#include "internal/linsys.h"
#include "internal/utils.h"
#include "object.h"

enum
{
   IJVECTOR_MAX_PART_NROWS = 200u * 1000u * 1000u,
};

static int
IJVectorCallSucceeded(HYPRE_Int code)
{
   if (code)
   {
      char message[HYPRE_MAX_MSG_LEN];
      HYPRE_DescribeError(code, message);
      hypredrv_ErrorCodeSet(ERROR_HYPRE_INTERNAL);
      hypredrv_ErrorMsgAdd("Cannot access vector data: %s", message);
      return 0;
   }
   return 1;
}

static hypre_ParVector *
IJVectorReadInput(HYPRE_IJVector vec)
{
   void *object = NULL;
   if (!IJVectorCallSucceeded(HYPRE_IJVectorGetObject(vec, &object))) return NULL;
   hypre_ParVector *par   = (hypre_ParVector *)object;
   hypre_Vector    *local = par ? hypre_ParVectorLocalVector(par) : NULL;
   if (!local || hypre_VectorSize(local) < 0 ||
       (hypre_VectorSize(local) > 0 && !hypre_VectorData(local)))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Cannot access an uninitialized vector");
      return NULL;
   }
   return par;
}

HYPRE_Complex *
hypredrv_IJVectorData(HYPRE_IJVector vec, HYPRE_MemoryLocation location)
{
   hypre_ParVector *par = IJVectorReadInput(vec);
   if (!par) return NULL;
   if (location != HYPRE_MEMORY_UNDEFINED &&
       !IJVectorCallSucceeded(hypre_ParVectorMigrate(par, location)))
   {
      return NULL;
   }
   /* Migration replaces the local vector while preserving the ParVector. */
   return hypre_VectorData(hypre_ParVectorLocalVector(par));
}

uint32_t
hypredrv_LinearSystemGetSolutionValues(hypredrv_t *hypredrv, HYPRE_Complex **values,
                                       HYPRE_MemoryLocation *location)
{
   *values              = NULL;
   *location            = HYPRE_MEMORY_UNDEFINED;
   hypre_ParVector *par = IJVectorReadInput(hypredrv->vec_x.handle);
   if (!par) return hypredrv_ErrorCodeGet();
   hypre_Vector *local = hypre_ParVectorLocalVector(par);
   *values             = hypre_VectorData(local);
   *location           = hypre_VectorMemoryLocation(local);
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_LinearSystemCopySolutionValues(hypredrv_t *hypredrv, HYPRE_BigInt count,
                                        HYPRE_Complex *values)
{
   hypre_ParVector *par = IJVectorReadInput(hypredrv->vec_x.handle);
   if (!par) return hypredrv_ErrorCodeGet();
   hypre_Vector *local = hypre_ParVectorLocalVector(par);
   if (count > hypre_VectorSize(local))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("Copy count exceeds the local solution length");
      return hypredrv_ErrorCodeGet();
   }
   if (count)
   {
#ifdef HYPRE_USING_GPU
      if (hypre_GetActualMemLocation(hypre_VectorMemoryLocation(local)) !=
          hypre_MEMORY_HOST)
      {
#if HYPRE_CHECK_MIN_VERSION(23300, 0)
         if (!IJVectorCallSucceeded(hypre_ForceSyncComputeStream()))
            return hypredrv_ErrorCodeGet();
#elif HYPRE_CHECK_MIN_VERSION(22500, 0)
         if (!IJVectorCallSucceeded(hypre_ForceSyncComputeStream(hypre_handle())))
            return hypredrv_ErrorCodeGet();
#elif HYPRE_CHECK_MIN_VERSION(22400, 0)
         if (!IJVectorCallSucceeded(hypre_SyncComputeStream(hypre_handle())))
            return hypredrv_ErrorCodeGet();
#else
         if (!IJVectorCallSucceeded(hypre_SyncCudaDevice(hypre_handle())))
            return hypredrv_ErrorCodeGet();
#endif
      }
#endif
      hypre_TMemcpy(values, hypre_VectorData(local), HYPRE_Complex, count,
                    HYPRE_MEMORY_HOST, hypre_VectorMemoryLocation(local));
      IJVectorCallSucceeded(HYPRE_GetError());
   }
   return hypredrv_ErrorCodeGet();
}

/*-----------------------------------------------------------------------------
 * Source-driven IJ vector builder
 *
 * Parts come from a hypredrv_IJVectorPartSource one at a time: a metadata pass
 * sizes the local row range, then a values pass validates/widens each part's
 * values (in place when widths match) and inserts them at the part's
 * concatenation offset, through device staging buffers for device vectors.
 * Collective over `comm`.
 *-----------------------------------------------------------------------------*/

static int
IJVectorSourceLoad(const hypredrv_IJVectorPartSource *src, uint32_t p, int want_values,
                   hypredrv_IJVectorMemPart *part)
{
   if (src->load(src->ctx, p, want_values, part))
   {
      return 1;
   }
   if (!hypredrv_ErrorCodeActive())
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_ErrorMsgAdd("Could not load vector part %u", (unsigned)p);
   }
   return 0;
}

typedef struct
{
   HYPRE_BigInt  *indices;
   HYPRE_BigInt  *d_indices;
   HYPRE_Complex *d_vals;
} IJVectorSourceBuffers;

static void
IJVectorSourceScanMetadata(const hypredrv_IJVectorPartSource *src,
                           hypredrv_IJVectorMemPart *parts, uint64_t *nrows_sum,
                           uint64_t *nrows_max)
{
   for (uint32_t p = 0; p < src->nparts; p++)
   {
      hypredrv_IJVectorMemPart *meta = &parts[p];
      if (!IJVectorSourceLoad(src, p, 0, meta))
      {
         break;
      }
      if ((meta->value_size != sizeof(float) && meta->value_size != sizeof(double)) ||
          meta->nrows > (uint64_t)IJVECTOR_MAX_PART_NROWS)
      {
         hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
         hypredrv_ErrorMsgAdd("Invalid vector part metadata in %s",
                              meta->label ? meta->label : "(unknown)");
         break;
      }
      *nrows_sum += meta->nrows;
      *nrows_max = (meta->nrows > *nrows_max) ? meta->nrows : *nrows_max;
   }
}

/* Widens one part's values and inserts them at its concatenation offset. */
static void
IJVectorSourceInsertPart(HYPRE_IJVector vec, HYPRE_MemoryLocation memory_location,
                         hypredrv_IJVectorMemPart *part, HYPRE_BigInt ilower,
                         uint64_t row, IJVectorSourceBuffers *buffers)
{
   if (!hypredrv_ConvertCoefficients(&part->vals, part->value_size, part->nrows, "vector",
                                     part->label))
      return;
   HYPRE_Complex *vals = part->vals;
   for (uint64_t i = 0; i < part->nrows; i++)
   {
      buffers->indices[i] = ilower + (HYPRE_BigInt)(row + i);
   }

   HYPRE_BigInt  *set_indices = buffers->indices;
   HYPRE_Complex *set_vals    = vals;
#ifdef HYPRE_USING_GPU
   /* GCOVR_EXCL_START */
   if (memory_location == HYPRE_MEMORY_DEVICE)
   {
      hypre_TMemcpy(buffers->d_indices, buffers->indices, HYPRE_BigInt, part->nrows,
                    HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);
      hypre_TMemcpy(buffers->d_vals, vals, HYPRE_Complex, part->nrows,
                    HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);
      set_indices = buffers->d_indices;
      set_vals    = buffers->d_vals;
   }
   /* GCOVR_EXCL_STOP */
#else
   (void)memory_location;
#endif
   hypredrv_RecordHypreError(
      "Set vector part values",
      HYPRE_IJVectorSetValues(vec, (HYPRE_Int)part->nrows, set_indices, set_vals));
}

static void
IJVectorSourceBuffersCreate(uint64_t nrows_max, HYPRE_MemoryLocation memory_location,
                            IJVectorSourceBuffers *buffers)
{
   buffers->indices = (HYPRE_BigInt *)hypredrv_Calloc(
      (size_t)nrows_max, sizeof(HYPRE_BigInt), "vector indices");

#ifdef HYPRE_USING_GPU
   if (memory_location == HYPRE_MEMORY_DEVICE)
   {
      buffers->d_indices = hypre_TAlloc(HYPRE_BigInt, nrows_max, memory_location);
      buffers->d_vals    = hypre_TAlloc(HYPRE_Complex, nrows_max, memory_location);
      if (!buffers->d_indices || !buffers->d_vals)
         hypredrv_AllocationFailure("Could not allocate device vector part buffers");
   }
#endif
#ifndef HYPRE_USING_GPU
   (void)memory_location;
#endif
}

void
hypredrv_IJVectorBuildFromSource(MPI_Comm comm, const hypredrv_IJVectorPartSource *src,
                                 HYPRE_MemoryLocation memory_location,
                                 HYPRE_IJVector      *vec_ptr)
{
   const uint32_t        nparts    = src->nparts;
   uint64_t              nrows_sum = 0, nrows_max = 0, row = 0;
   HYPRE_BigInt          ilower = 0, iupper = 0;
   HYPRE_IJVector        vec     = NULL;
   IJVectorSourceBuffers buffers = {0};

   *vec_ptr = NULL;

   /* 1) Metadata: validate every part and size the local row range. */
   hypredrv_IJVectorMemPart *parts =
      hypredrv_Calloc(nparts, sizeof(*parts), "vector part metadata");
   if (parts) IJVectorSourceScanMetadata(src, parts, &nrows_sum, &nrows_max);
   if (!hypredrv_PartRowRange(comm, nrows_sum, &ilower, &iupper)) goto cleanup;
   if (nrows_max > 0)
   {
      IJVectorSourceBuffersCreate(nrows_max, memory_location, &buffers);
   }
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      goto cleanup;
   }

   HYPRE_Int code = HYPRE_IJVectorCreate(comm, ilower, iupper, &vec);
   if (!code) code = HYPRE_IJVectorSetObjectType(vec, HYPRE_PARCSR);
   if (!code) code = HYPRE_IJVectorInitialize_v2(vec, memory_location);
   hypredrv_RecordHypreError("Initialize multipart vector", code);

   /* 2) Values: explicit indices keep each part at its concatenation offset. */
   for (uint32_t p = 0; p < nparts && !hypredrv_ErrorCodeActive(); p++)
   {
      hypredrv_IJVectorMemPart part = {0};

      if (IJVectorSourceLoad(src, p, 1, &part))
      {
         if (part.nrows != parts[p].nrows || part.value_size != parts[p].value_size ||
             (part.nrows && !part.vals))
         {
            hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
            hypredrv_ErrorMsgAdd("Vector part changed between read passes in %s",
                                 part.label ? part.label : "(unknown)");
         }
         else if (part.nrows)
         {
            IJVectorSourceInsertPart(vec, memory_location, &part, ilower, row, &buffers);
            row += part.nrows;
         }
      }
      free(part.vals);
   }
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      goto cleanup;
   }

   hypredrv_RecordHypreError("Assemble multipart vector", HYPRE_IJVectorAssemble(vec));
   if (hypredrv_DistributedErrorStateSync(comm)) goto cleanup;
   *vec_ptr = vec;
   vec      = NULL;

cleanup:
   free(parts);
#ifdef HYPRE_USING_GPU
   hypre_TFree(buffers.d_indices, memory_location);
   hypre_TFree(buffers.d_vals, memory_location);
#endif
   if (vec)
   {
      HYPRE_IJVectorDestroy(vec);
   }
   free(buffers.indices);
}

/*-----------------------------------------------------------------------------
 * Multipart binary files: "<prefix>.<partid:05d>.bin" = 8-word header, values.
 *-----------------------------------------------------------------------------*/

static int
IJVectorFileLoad(void *ctx, uint32_t p, int want_values, hypredrv_IJVectorMemPart *part)
{
   hypredrv_PartFiles *files = ctx;
   uint64_t            header[8];
   FILE               *fp = hypredrv_PartFileOpen(files, p, header, 8);
   if (!fp) return 0;
   part->nrows      = header[5];
   part->value_size = header[1];
   part->label      = files->filename;
   int ok           = 1;
   if (part->nrows > IJVECTOR_MAX_PART_NROWS ||
       (part->value_size != sizeof(float) && part->value_size != sizeof(double)))
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_ErrorMsgAdd("Invalid vector part metadata in %s", files->filename);
      ok = 0;
   }
   else if (want_values)
   {
      ok = hypredrv_PartFileRead(fp, part->nrows, part->value_size, &part->vals,
                                 "coefficients", files->filename);
   }
   fclose(fp);
   return ok;
}

void
hypredrv_IJVectorReadMultipartBinary(const char *prefixname, MPI_Comm comm,
                                     uint64_t             g_nparts,
                                     HYPRE_MemoryLocation memory_location,
                                     HYPRE_IJVector      *vec_ptr)
{
   hypredrv_PartFiles files = {0};
   uint32_t           local = hypredrv_PartFilesInit(&files, comm, prefixname, g_nparts);
   *vec_ptr                 = NULL;
   if (!local) return;
   hypredrv_IJVectorPartSource src = {&files, local, IJVectorFileLoad};
   hypredrv_IJVectorBuildFromSource(comm, &src, memory_location, vec_ptr);
}
