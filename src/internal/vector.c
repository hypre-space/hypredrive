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
#include "_hypre_IJ_mv.h"
#include "_hypre_parcsr_mv.h"
#include "_hypre_utilities.h"
#include "internal/linsys.h"
#include "internal/utils.h"
#include "object.h"

enum
{
   IJVECTOR_MAX_PART_NROWS = 200u * 1000u * 1000u
};

static hypre_Vector *
ParVectorValidLocal(hypre_ParVector *par)
{
   hypre_Vector *local = par ? hypre_ParVectorLocalVector(par) : NULL;
   if (!local || hypre_VectorSize(local) < 0 ||
       (hypre_VectorSize(local) > 0 && !hypre_VectorData(local)))
      return NULL;
   return local;
}

HYPRE_ParVector
hypredrv_IJVectorParVector(HYPRE_IJVector vec)
{
   /* GetObject returns hypre's sticky error flag, which a benign leftover (e.g. the
    * HYPRE_ERROR_CONV of an inner solver) keeps set: the object alone tells. */
   void *obj = NULL;
   if (vec) HYPRE_IJVectorGetObject(vec, &obj);
   return (HYPRE_ParVector)obj;
}

uint32_t
hypredrv_IJVectorValidate(HYPRE_IJVector vec, bool single_comp, const char *label,
                          HYPRE_ParVector *par_out)
{
   if (par_out) *par_out = NULL;
   HYPRE_Int type = -1;
   void     *obj  = NULL;
   uint32_t  st =
      hypredrv_RecordHypreError(label, HYPRE_IJVectorGetObjectType(vec, &type));
   if (st) return st;
   if (type != HYPRE_PARCSR)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s: vector must be a ParCSR IJVector",
                                label);
   st = hypredrv_RecordHypreError(label, HYPRE_IJVectorGetObject(vec, &obj));
   if (st) return st;
   hypre_ParVector *par   = (hypre_ParVector *)obj;
   hypre_Vector    *local = ParVectorValidLocal(par);
   HYPRE_Int        nvec  = local ? hypre_VectorNumVectors(local) : 0;
   if (!local || (single_comp ? nvec != 1 : nvec < 1))
      return hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s: vector must be initialized%s",
                                label, single_comp ? " and single-component" : "");
   if (par_out) *par_out = (HYPRE_ParVector)par;
   return ERROR_NONE;
}

bool
hypredrv_IJVectorLayoutsMatch(HYPRE_IJVector a, HYPRE_IJVector b, const char *label)
{
   HYPRE_BigInt af = 0, al = -1, bf = 0, bl = -1;
   if (hypredrv_RecordHypreError(label, HYPRE_IJVectorGetLocalRange(a, &af, &al)) ||
       hypredrv_RecordHypreError(label, HYPRE_IJVectorGetLocalRange(b, &bf, &bl)))
      return false;
   hypre_ParVector *pa = (hypre_ParVector *)hypredrv_IJVectorParVector(a);
   hypre_ParVector *pb = (hypre_ParVector *)hypredrv_IJVectorParVector(b);
   if (pa && pb && af == bf && al == bl &&
       hypre_ParVectorGlobalSize(pa) == hypre_ParVectorGlobalSize(pb) &&
       hypre_ParVectorFirstIndex(pa) == hypre_ParVectorFirstIndex(pb) &&
       hypre_ParVectorLastIndex(pa) == hypre_ParVectorLastIndex(pb) &&
       hypre_VectorSize(hypre_ParVectorLocalVector(pa)) ==
          hypre_VectorSize(hypre_ParVectorLocalVector(pb)) &&
       hypre_ParVectorNumVectors(pa) == hypre_ParVectorNumVectors(pb))
      return true;
   hypredrv_ErrorFail(
      ERROR_INVALID_VAL,
      "%s: vector row ranges, global sizes, and component counts must match", label);
   return false;
}

HYPRE_ParVector
hypredrv_IJVectorRequireLocal(HYPRE_IJVector vec, const char *err_msg)
{
   void     *obj  = NULL;
   HYPRE_Int code = vec ? HYPRE_IJVectorGetObject(vec, &obj) : 0;
   if (code)
   {
      hypredrv_RecordHypreError("Cannot access vector data", code);
      return NULL;
   }
   hypre_ParVector *par = (hypre_ParVector *)obj;
   if (!ParVectorValidLocal(par))
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s",
                         err_msg ? err_msg : "Cannot access an uninitialized vector");
      return NULL;
   }
   return (HYPRE_ParVector)par;
}

/* hypre frees only IJ objects that have an object type. The type is stored here even when
 * Create or SetObjectType reports a failure (e.g. a pending hypre error), so the caller
 * can always destroy the handle. */
HYPRE_Int
hypredrv_IJVectorCreateTyped(MPI_Comm comm, HYPRE_BigInt ilower, HYPRE_BigInt iupper,
                             HYPRE_IJVector *vec_ptr)
{
   HYPRE_Int code = HYPRE_IJVectorCreate(comm, ilower, iupper, vec_ptr);
   if (!*vec_ptr) return code;
   code |= HYPRE_IJVectorSetObjectType(*vec_ptr, HYPRE_PARCSR);
   hypre_IJVectorObjectType((hypre_IJVector *)*vec_ptr) = HYPRE_PARCSR;
   return code;
}

HYPRE_Int
hypredrv_IJVectorCreateParCSR(MPI_Comm comm, HYPRE_BigInt ilower, HYPRE_BigInt iupper,
                              HYPRE_MemoryLocation location, HYPRE_IJVector *vec_ptr)
{
   HYPRE_Int code = hypredrv_IJVectorCreateTyped(comm, ilower, iupper, vec_ptr);
   if (!code) code = HYPRE_IJVectorInitialize_v2(*vec_ptr, location);
   return code;
}

HYPRE_Int
hypredrv_SyncDeviceStream(void)
{
#ifdef HYPRE_USING_GPU
#if HYPRE_CHECK_MIN_VERSION(23300, 0)
   return hypre_ForceSyncComputeStream();
#elif HYPRE_CHECK_MIN_VERSION(22500, 0)
   return hypre_ForceSyncComputeStream(hypre_handle());
#elif HYPRE_CHECK_MIN_VERSION(22400, 0)
   return hypre_SyncComputeStream(hypre_handle());
#else
   return hypre_SyncCudaDevice(hypre_handle());
#endif
#else
   return 0;
#endif
}

HYPRE_Complex *
hypredrv_IJVectorData(HYPRE_IJVector vec, HYPRE_MemoryLocation location)
{
   hypre_ParVector *par = (hypre_ParVector *)hypredrv_IJVectorRequireLocal(vec, NULL);
   if (!par) return NULL;
   if (location != HYPRE_MEMORY_UNDEFINED &&
       hypredrv_RecordHypreError("Cannot access vector data",
                                 hypre_ParVectorMigrate(par, location)))
      return NULL;
   return hypre_VectorData(hypre_ParVectorLocalVector(par));
}

uint32_t
hypredrv_LinearSystemGetSolutionValues(hypredrv_t *hypredrv, HYPRE_Complex **values,
                                       HYPRE_MemoryLocation *location)
{
   *values              = NULL;
   *location            = HYPRE_MEMORY_UNDEFINED;
   hypre_ParVector *par = (hypre_ParVector *)hypredrv_IJVectorRequireLocal(
      hypredrv_VectorSlotIJ(&hypredrv->vec_x), NULL);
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
   hypre_ParVector *par = (hypre_ParVector *)hypredrv_IJVectorRequireLocal(
      hypredrv_VectorSlotIJ(&hypredrv->vec_x), NULL);
   if (!par) return hypredrv_ErrorCodeGet();
   hypre_Vector *local = hypre_ParVectorLocalVector(par);
   if (count > hypre_VectorSize(local))
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "Copy count exceeds the local solution length");
   if (count)
   {
#ifdef HYPRE_USING_GPU
      if (hypre_GetActualMemLocation(hypre_VectorMemoryLocation(local)) !=
             hypre_MEMORY_HOST &&
          hypredrv_RecordHypreError("Cannot access vector data",
                                    hypredrv_SyncDeviceStream()))
         return hypredrv_ErrorCodeGet();
#endif
      hypre_TMemcpy(values, hypre_VectorData(local), HYPRE_Complex, count,
                    HYPRE_MEMORY_HOST, hypre_VectorMemoryLocation(local));
      hypredrv_RecordHypreError("Cannot access vector data", HYPRE_GetError());
   }
   return hypredrv_ErrorCodeGet();
}

static bool
IJVectorMetaValid(uint64_t nrows, uint64_t value_size, const char *label)
{
   if (nrows <= (uint64_t)IJVECTOR_MAX_PART_NROWS &&
       (value_size == sizeof(float) || value_size == sizeof(double)))
      return true;
   hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY, "Invalid vector part metadata in %s",
                      label ? label : "(unknown)");
   return false;
}

typedef struct
{
   HYPRE_BigInt  *indices, *d_indices;
   HYPRE_Complex *d_vals;
} IJVectorSourceBuffers;

static void
IJVectorSourceInsertPart(HYPRE_IJVector vec, HYPRE_MemoryLocation memloc,
                         hypredrv_IJVectorMemPart *part, HYPRE_BigInt ilower,
                         uint64_t row, IJVectorSourceBuffers *buf)
{
   if (!hypredrv_ConvertCoefficients(&part->vals, part->value_size, part->nrows, "vector",
                                     part->label))
      return;
   for (uint64_t i = 0; i < part->nrows; i++)
      buf->indices[i] = ilower + (HYPRE_BigInt)(row + i);

   HYPRE_BigInt  *set_idx  = buf->indices;
   HYPRE_Complex *set_vals = (HYPRE_Complex *)part->vals;
#ifdef HYPRE_USING_GPU
   if (memloc == HYPRE_MEMORY_DEVICE)
   {
      hypre_TMemcpy(buf->d_indices, buf->indices, HYPRE_BigInt, part->nrows,
                    HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);
      hypre_TMemcpy(buf->d_vals, set_vals, HYPRE_Complex, part->nrows,
                    HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);
      set_idx  = buf->d_indices;
      set_vals = buf->d_vals;
   }
#else
   (void)memloc;
#endif
   hypredrv_RecordHypreError(
      "Set vector part values",
      HYPRE_IJVectorSetValues(vec, (HYPRE_Int)part->nrows, set_idx, set_vals));
}

static void
IJVectorSourceReadValues(const hypredrv_IJVectorPartSource *src,
                         const hypredrv_IJVectorMemPart *parts, HYPRE_IJVector vec,
                         HYPRE_BigInt ilower, HYPRE_MemoryLocation memory_location,
                         IJVectorSourceBuffers *buf)
{
   uint64_t row = 0;
   for (uint32_t p = 0; p < src->nparts && !hypredrv_ErrorCodeActive(); p++)
   {
      hypredrv_IJVectorMemPart part = {0};
      if (!hypredrv_PartLoadCheck(src->load(src->ctx, p, 1, &part), "vector", p))
      {
         free(part.vals);
         continue;
      }
      if (part.nrows != parts[p].nrows || part.value_size != parts[p].value_size ||
          (part.nrows && !part.vals))
      {
         hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY,
                            "Vector part changed between read passes in %s",
                            (part.label) ? part.label : "(unknown)");
      }
      else if (part.nrows)
      {
         IJVectorSourceInsertPart(vec, memory_location, &part, ilower, row, buf);
         row += part.nrows;
      }
      free(part.vals);
   }
}

void
hypredrv_IJVectorBuildFromSource(MPI_Comm comm, const hypredrv_IJVectorPartSource *src,
                                 HYPRE_MemoryLocation memory_location,
                                 HYPRE_IJVector      *vec_ptr)
{
   const uint32_t        nparts    = src->nparts;
   uint64_t              nrows_sum = 0, nrows_max = 0;
   HYPRE_BigInt          ilower = 0, iupper = 0;
   HYPRE_IJVector        vec = NULL;
   IJVectorSourceBuffers buf = {0};

   *vec_ptr                        = NULL;
   hypredrv_IJVectorMemPart *parts = (hypredrv_IJVectorMemPart *)hypredrv_Calloc(
      nparts, sizeof(*parts), "vector part metadata");
   for (uint32_t p = 0; parts && p < nparts; p++)
   {
      if (!hypredrv_PartLoadCheck(src->load(src->ctx, p, 0, &parts[p]), "vector", p) ||
          !IJVectorMetaValid(parts[p].nrows, parts[p].value_size, parts[p].label))
         break;
      nrows_sum += parts[p].nrows;
      if (parts[p].nrows > nrows_max) nrows_max = parts[p].nrows;
   }
   if (!hypredrv_PartRowRange(comm, nrows_sum, &ilower, &iupper)) goto cleanup;

   if (nrows_max > 0)
   {
      buf.indices = (HYPRE_BigInt *)hypredrv_Calloc(
         (size_t)nrows_max, sizeof(HYPRE_BigInt), "vector indices");
#ifdef HYPRE_USING_GPU
      if (memory_location == HYPRE_MEMORY_DEVICE)
      {
         buf.d_indices = hypre_TAlloc(HYPRE_BigInt, nrows_max, memory_location);
         buf.d_vals    = hypre_TAlloc(HYPRE_Complex, nrows_max, memory_location);
         if (!buf.d_indices || !buf.d_vals)
            hypredrv_AllocationFailure("Could not allocate device vector part buffers");
      }
#endif
   }
   if (hypredrv_DistributedErrorStateSync(comm)) goto cleanup;

   hypredrv_RecordHypreError(
      "Initialize multipart vector",
      hypredrv_IJVectorCreateParCSR(comm, ilower, iupper, memory_location, &vec));

   IJVectorSourceReadValues(src, parts, vec, ilower, memory_location, &buf);
   if (hypredrv_DistributedErrorStateSync(comm)) goto cleanup;

   hypredrv_RecordHypreError("Assemble multipart vector", HYPRE_IJVectorAssemble(vec));
   if (hypredrv_DistributedErrorStateSync(comm)) goto cleanup;
   *vec_ptr = vec;
   vec      = NULL;

cleanup:
   free(parts);
#ifdef HYPRE_USING_GPU
   hypre_TFree(buf.d_indices, memory_location);
   hypre_TFree(buf.d_vals, memory_location);
#endif
   if (vec) HYPRE_IJVectorDestroy(vec);
   free(buf.indices);
}

static int
IJVectorFileLoad(void *ctx, uint32_t p, int want_values, hypredrv_IJVectorMemPart *part)
{
   hypredrv_PartFiles *files = (hypredrv_PartFiles *)ctx;
   uint64_t            header[8];
   FILE               *fp = hypredrv_PartFileOpen(files, p, header, 8);
   if (!fp) return 0;
   part->nrows      = header[5];
   part->value_size = header[1];
   part->label      = files->filename;
   bool ok          = IJVectorMetaValid(part->nrows, part->value_size, files->filename);
   if (ok && want_values)
      ok = (bool)(hypredrv_PartFileRead(fp, part->nrows, part->value_size, &part->vals,
                                        "coefficients", files->filename) != 0);
   fclose(fp);
   return (int)ok;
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
