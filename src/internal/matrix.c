/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <limits.h>
#include <stdint.h>
#include "HYPRE.h"
#include "HYPRE_IJ_mv.h"
#include "HYPRE_parcsr_mv.h"
#include "_hypre_IJ_mv.h"
#include "_hypre_utilities.h"
#include "internal/linsys.h"
#include "internal/utils.h"

#define MAT_FAIL(...) \
   (hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY, __VA_ARGS__), false)

enum
{
   IJMATRIX_MAX_PART_NNZ   = 200u * 1000u * 1000u,
   IJMATRIX_MAX_PART_NROWS = 200u * 1000u * 1000u
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert((size_t)IJMATRIX_MAX_PART_NNZ <= SIZE_MAX / sizeof(HYPRE_BigInt), "nnz");
_Static_assert((size_t)IJMATRIX_MAX_PART_NNZ <= SIZE_MAX / sizeof(HYPRE_Complex), "vals");
_Static_assert((size_t)IJMATRIX_MAX_PART_NROWS <= SIZE_MAX / sizeof(HYPRE_Int), "nrows");
_Static_assert((HYPRE_BigInt)-1 < 0, "signed HYPRE_BigInt");
_Static_assert(sizeof(HYPRE_BigInt) == sizeof(uint32_t) ||
                  sizeof(HYPRE_BigInt) == sizeof(uint64_t),
               "HYPRE_BigInt width");
#else
typedef char hypredrv_matrix_signed_bigint[((HYPRE_BigInt)-1 < 0) ? 1 : -1];
#endif

HYPRE_ParCSRMatrix
hypredrv_IJMatrixParCSR(HYPRE_IJMatrix mat)
{
   /* GetObject returns hypre's sticky error flag; the object alone tells. */
   void *obj = NULL;
   if (mat) HYPRE_IJMatrixGetObject(mat, &obj);
   return (HYPRE_ParCSRMatrix)obj;
}

uint32_t
hypredrv_IJMatrixValidate(HYPRE_IJMatrix matrix, const char *operation)
{
   HYPRE_Int type = -1, code = 0;
   void     *object = NULL;
   if (matrix)
   {
      code = HYPRE_IJMatrixGetObjectType(matrix, &type);
      if (!code) code = HYPRE_IJMatrixGetObject(matrix, &object);
   }
   if (code) return hypredrv_RecordHypreError(operation, code);
   if (!matrix || type != HYPRE_PARCSR || !object ||
       !hypre_IJMatrixAssembleFlag((hypre_IJMatrix *)matrix))
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL, "%s: matrix must be an assembled ParCSR IJMatrix", operation);
   return ERROR_NONE;
}

static bool
IJMatrixValidateEntry(HYPRE_BigInt row, HYPRE_BigInt col, uint64_t n, const char *label)
{
   if ((uint64_t)row < n && (uint64_t)col < n) return true;
   bool      bad_row = (bool)(row < 0 || (uint64_t)row >= n);
   long long idx     = bad_row ? (long long)row : (long long)col;
   return MAT_FAIL("Detected %s matrix %s %lld while reading %s",
                   idx < 0 ? "negative" : "out-of-bounds", bad_row ? "row" : "column",
                   idx, label ? label : "(unknown)");
}

static bool
IJMatrixIndexArrayToBigInt(void **data, uint64_t nnz, uint64_t isize)
{
   if (isize == sizeof(HYPRE_BigInt) || !nnz || !*data) return true;
   HYPRE_BigInt *dst =
      (isize > sizeof(HYPRE_BigInt))
         ? (HYPRE_BigInt *)*data
         : (HYPRE_BigInt *)hypredrv_Calloc((size_t)nnz, sizeof(HYPRE_BigInt),
                                           "matrix index conversion");
   if (!dst) return false;
   const uint8_t *src = (const uint8_t *)*data;
   for (size_t i = 0; i < (size_t)nnz; i++)
   {
      uint64_t v = 0;
      if (isize == sizeof(uint32_t))
      {
         uint32_t v32 = 0;
         memcpy(&v32, src + (i * sizeof(v32)), sizeof(v32));
         v = v32;
      }
      else
      {
         memcpy(&v, src + (i * sizeof(v)), sizeof(v));
         if ((uint64_t)(HYPRE_BigInt)v != v)
         {
            if ((void *)dst != *data) free(dst);
            return MAT_FAIL("Matrix index %llu does not fit HYPRE_BigInt",
                            (unsigned long long)v);
         }
      }
      dst[i] = (HYPRE_BigInt)v;
   }
   if ((void *)dst != *data)
   {
      free(*data);
      *data = dst;
   }
   else
   {
      void *shrunk = realloc(*data, (size_t)nnz * sizeof(HYPRE_BigInt));
      if (shrunk) *data = shrunk;
   }
   return true;
}

static HYPRE_Int *
IJMatrixRowRuns(HYPRE_BigInt *rows, uint64_t nnz, HYPRE_Int *nruns_ptr)
{
   size_t nruns = 1;
   for (size_t k = 1; k < (size_t)nnz; k++) nruns += (rows[k] != rows[k - 1]);
   HYPRE_Int *ncols =
      (HYPRE_Int *)hypredrv_Calloc(nruns, sizeof(HYPRE_Int), "matrix row runs");
   if (!ncols) return NULL;
   size_t r = 0;
   ncols[0] = 1;
   for (size_t k = 1; k < (size_t)nnz; k++)
   {
      if (rows[k] == rows[r])
      {
         ncols[r]++;
      }
      else
      {
         rows[++r] = rows[k];
         ncols[r]  = 1;
      }
   }
   *nruns_ptr = (HYPRE_Int)nruns;
   return ncols;
}

static void
IJMatrixMemPartFree(hypredrv_IJMatrixMemPart *part)
{
   free(part->rows);
   free(part->cols);
   free(part->vals);
   part->rows = part->cols = part->vals = NULL;
}

bool
hypredrv_PartLoadCheck(int loaded, const char *what, uint32_t p)
{
   if (!loaded && !hypredrv_ErrorCodeActive())
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY, "Could not load %s part %u", what,
                         (unsigned)p);
   return (bool)loaded;
}

static bool
IJMatrixLoadPart(const hypredrv_IJMatrixPartSource *src, uint32_t p, int want,
                 const hypredrv_IJMatrixMemPart *meta, hypredrv_IJMatrixMemPart *part)
{
   if (!hypredrv_PartLoadCheck(src->load(src->ctx, p, want, part), "matrix", p))
      return false;
   if (part->nnz != meta->nnz || part->nrows != meta->nrows ||
       part->index_size != meta->index_size || part->value_size != meta->value_size)
      return MAT_FAIL("Matrix part changed between read passes in %s",
                      meta->label ? meta->label : "(unknown)");
   if (part->nnz &&
       (!part->rows || !part->cols || ((want & HYPREDRV_PART_VALUES) && !part->vals)))
      return MAT_FAIL("Missing matrix part data at %s",
                      part->label ? part->label : "(unknown)");
   return true;
}

typedef struct
{
   hypredrv_IJMatrixMemPart *meta;
   size_t                    cached_index_bytes;
   uint64_t                  nrows_sum, nrows, nnz_max;
   HYPRE_BigInt              ilower, iupper;
   HYPRE_IJMatrix            mat;
   HYPRE_Int                *sizes;
   HYPRE_BigInt             *d_rows, *d_cols;
   HYPRE_Complex            *d_vals;
   uint32_t                  nparts;
   HYPRE_MemoryLocation      memory_location;
   bool                      host;
} IJMatrixSourceBuild;

static void
IJMatrixSourceScanMetadata(const hypredrv_IJMatrixPartSource *src, IJMatrixSourceBuild *b)
{
   for (uint32_t p = 0; b->meta && p < src->nparts && !hypredrv_ErrorCodeActive(); p++)
   {
      hypredrv_IJMatrixMemPart *m = &b->meta[p];
      if (!hypredrv_PartLoadCheck(src->load(src->ctx, p, 0, m), "matrix", p)) break;
      if ((m->index_size != sizeof(uint32_t) && m->index_size != sizeof(uint64_t)) ||
          (m->value_size != sizeof(float) && m->value_size != sizeof(double) &&
           m->value_size != sizeof(HYPRE_Real)) ||
          m->nnz > (uint64_t)IJMATRIX_MAX_PART_NNZ ||
          m->nrows > (uint64_t)IJMATRIX_MAX_PART_NROWS)
      {
         hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY,
                            "Invalid matrix part metadata in %s",
                            m->label ? m->label : "(unknown)");
         break;
      }
      b->nrows_sum += m->nrows;
      if (m->nnz > b->nnz_max) b->nnz_max = m->nnz;
   }
}

static void
IJMatrixSourceReadIndices(const hypredrv_IJMatrixPartSource *src, IJMatrixSourceBuild *b)
{
   if (b->host)
      b->sizes = (HYPRE_Int *)hypredrv_Calloc(
         2u * (size_t)b->nrows_sum, sizeof(HYPRE_Int), "matrix sparsity buffers");
   HYPRE_Int *dsizes = b->sizes;
   HYPRE_Int *osizes = dsizes ? dsizes + (size_t)b->nrows_sum : NULL;

   for (uint32_t p = 0; p < src->nparts && !hypredrv_ErrorCodeActive(); p++)
   {
      hypredrv_IJMatrixMemPart part = {0};
      if (!IJMatrixLoadPart(src, p, HYPREDRV_PART_INDICES, &b->meta[p], &part) ||
          !IJMatrixIndexArrayToBigInt(&part.rows, part.nnz, part.index_size) ||
          !IJMatrixIndexArrayToBigInt(&part.cols, part.nnz, part.index_size))
      {
         IJMatrixMemPartFree(&part);
         break;
      }
      const HYPRE_BigInt *rows = (const HYPRE_BigInt *)part.rows;
      const HYPRE_BigInt *cols = (const HYPRE_BigInt *)part.cols;
      for (size_t k = 0; k < (size_t)part.nnz; k++)
      {
         if (!IJMatrixValidateEntry(rows[k], cols[k], b->nrows, part.label)) break;
         if (b->host && rows[k] >= b->ilower && rows[k] <= b->iupper)
            ((cols[k] >= b->ilower && cols[k] <= b->iupper)
                ? dsizes
                : osizes)[rows[k] - b->ilower]++;
      }
      size_t index_bytes = (size_t)part.nnz * 2u * sizeof(HYPRE_BigInt);
      if (index_bytes <= ((size_t)64 * 1024u * 1024u) - b->cached_index_bytes)
      {
         b->meta[p].rows = part.rows;
         b->meta[p].cols = part.cols;
         part.rows = part.cols = NULL;
         b->cached_index_bytes += index_bytes;
      }
      IJMatrixMemPartFree(&part);
   }
   if (b->host && !hypredrv_ErrorCodeActive())
      HYPRE_SAFE_CALL(HYPRE_IJMatrixSetDiagOffdSizes(b->mat, dsizes, osizes));
}

static void
IJMatrixSourceInsertPart(IJMatrixSourceBuild *b, const hypredrv_IJMatrixMemPart *part,
                         HYPRE_Complex *vals)
{
   HYPRE_BigInt *rows = (HYPRE_BigInt *)part->rows, *cols = (HYPRE_BigInt *)part->cols;
   if (b->host)
   {
      HYPRE_Int  nruns = 0;
      HYPRE_Int *ncols = IJMatrixRowRuns(rows, part->nnz, &nruns);
      if (!ncols) return;
      HYPRE_Int code = HYPRE_IJMatrixSetValues(b->mat, nruns, ncols, rows, cols, vals);
      free(ncols);
      hypredrv_RecordHypreError("Set matrix part values", code);
      return;
   }
   HYPRE_BigInt  *set_rows = rows, *set_cols = cols;
   HYPRE_Complex *set_vals = vals;
#ifdef HYPRE_USING_GPU
   hypre_TMemcpy(b->d_rows, rows, HYPRE_BigInt, part->nnz, HYPRE_MEMORY_DEVICE,
                 HYPRE_MEMORY_HOST);
   hypre_TMemcpy(b->d_cols, cols, HYPRE_BigInt, part->nnz, HYPRE_MEMORY_DEVICE,
                 HYPRE_MEMORY_HOST);
   hypre_TMemcpy(b->d_vals, vals, HYPRE_Complex, part->nnz, HYPRE_MEMORY_DEVICE,
                 HYPRE_MEMORY_HOST);
   set_rows = b->d_rows;
   set_cols = b->d_cols;
   set_vals = b->d_vals;
#endif
   HYPRE_SAFE_CALL(HYPRE_IJMatrixSetValues(b->mat, (HYPRE_Int)part->nnz, NULL, set_rows,
                                           set_cols, set_vals));
}

#ifdef HYPRE_USING_GPU
static bool
IJMatrixSourceAllocateDeviceBuffers(IJMatrixSourceBuild *b)
{
   if (!b->host)
   {
      b->d_rows = hypre_TAlloc(HYPRE_BigInt, b->nnz_max, b->memory_location);
      b->d_cols = hypre_TAlloc(HYPRE_BigInt, b->nnz_max, b->memory_location);
      b->d_vals = hypre_TAlloc(HYPRE_Complex, b->nnz_max, b->memory_location);
      if (b->nnz_max && (!b->d_rows || !b->d_cols || !b->d_vals))
      {
         hypredrv_AllocationFailure("Could not allocate device matrix part buffers");
         return false;
      }
   }
   return true;
}
#endif

static void
IJMatrixSourceReadValues(const hypredrv_IJMatrixPartSource *src, IJMatrixSourceBuild *b)
{
   HYPRE_SAFE_CALL(HYPRE_IJMatrixInitialize_v2(b->mat, b->memory_location));
#ifdef HYPRE_USING_GPU
   if (!IJMatrixSourceAllocateDeviceBuffers(b)) return;
#endif
   for (uint32_t p = 0; p < src->nparts && !hypredrv_ErrorCodeActive(); p++)
   {
      hypredrv_IJMatrixMemPart part   = {0};
      bool                     cached = (bool)(b->meta[p].rows || !b->meta[p].nnz);
      bool                     ok     = false;
      if (cached)
      {
         part            = b->meta[p];
         b->meta[p].rows = b->meta[p].cols = NULL;
         ok = IJMatrixLoadPart(src, p, HYPREDRV_PART_VALUES, &b->meta[p], &part);
      }
      else
      {
         ok =
            (bool)(IJMatrixLoadPart(src, p, HYPREDRV_PART_INDICES | HYPREDRV_PART_VALUES,
                                    &b->meta[p], &part) &&
                   IJMatrixIndexArrayToBigInt(&part.rows, part.nnz, part.index_size) &&
                   IJMatrixIndexArrayToBigInt(&part.cols, part.nnz, part.index_size));
      }
      if (ok && part.nnz)
      {
         const HYPRE_BigInt *rows = (const HYPRE_BigInt *)part.rows;
         const HYPRE_BigInt *cols = (const HYPRE_BigInt *)part.cols;
         for (size_t k = 0; !cached && k < (size_t)part.nnz; k++)
            if (!IJMatrixValidateEntry(rows[k], cols[k], b->nrows, part.label)) break;
         if (!hypredrv_ErrorCodeActive() &&
             hypredrv_ConvertCoefficients(&part.vals, part.value_size, part.nnz, "matrix",
                                          part.label))
            IJMatrixSourceInsertPart(b, &part, (HYPRE_Complex *)part.vals);
      }
      IJMatrixMemPartFree(&part);
      if (!ok) break;
   }
}

/* The matrix counterpart of hypredrv_IJVectorCreateTyped. */
HYPRE_Int
hypredrv_IJMatrixCreateTyped(MPI_Comm comm, HYPRE_BigInt ilower, HYPRE_BigInt iupper,
                             HYPRE_IJMatrix *mat_ptr)
{
   HYPRE_Int code = HYPRE_IJMatrixCreate(comm, ilower, iupper, ilower, iupper, mat_ptr);
   if (!*mat_ptr) return code;
   code |= HYPRE_IJMatrixSetObjectType(*mat_ptr, HYPRE_PARCSR);
   hypre_IJMatrixObjectType((hypre_IJMatrix *)*mat_ptr) = HYPRE_PARCSR;
   return code;
}

void
hypredrv_IJMatrixBuildFromSource(MPI_Comm comm, const hypredrv_IJMatrixPartSource *src,
                                 HYPRE_MemoryLocation memory_location,
                                 HYPRE_IJMatrix      *mat_ptr)
{
   IJMatrixSourceBuild b = {.nparts          = src->nparts,
                            .memory_location = memory_location,
                            .host = (bool)(memory_location == HYPRE_MEMORY_HOST)};
   *mat_ptr              = NULL;
   b.meta = (hypredrv_IJMatrixMemPart *)hypredrv_Calloc(b.nparts, sizeof(*b.meta),
                                                        "matrix part metadata");
   IJMatrixSourceScanMetadata(src, &b);
   if (!hypredrv_PartRowRange(comm, b.nrows_sum, &b.ilower, &b.iupper)) goto cleanup;

   MPI_Allreduce(&b.nrows_sum, &b.nrows, 1, MPI_UINT64_T, MPI_SUM, comm);
   hypredrv_RecordHypreError(
      "Create multipart matrix",
      hypredrv_IJMatrixCreateTyped(comm, b.ilower, b.iupper, &b.mat));

   if (!hypredrv_ErrorCodeActive()) IJMatrixSourceReadIndices(src, &b);
   if (hypredrv_DistributedErrorStateSync(comm)) goto cleanup;

   IJMatrixSourceReadValues(src, &b);
   if (hypredrv_DistributedErrorStateSync(comm)) goto cleanup;

   hypredrv_RecordHypreError("Assemble multipart matrix", HYPRE_IJMatrixAssemble(b.mat));
   if (hypredrv_DistributedErrorStateSync(comm)) goto cleanup;
   *mat_ptr = b.mat;
   b.mat    = NULL;

cleanup:
#ifdef HYPRE_USING_GPU
   hypre_TFree(b.d_rows, b.memory_location);
   hypre_TFree(b.d_cols, b.memory_location);
   hypre_TFree(b.d_vals, b.memory_location);
#endif
   if (b.mat) HYPRE_IJMatrixDestroy(b.mat);
   for (uint32_t p = 0; b.meta && p < b.nparts; p++) IJMatrixMemPartFree(&b.meta[p]);
   free(b.meta);
   free(b.sizes);
}

static bool
IJMatrixValidateHeader(const uint64_t *h, const char *filename)
{
   const char *name = filename ? filename : "(unknown)";
   if (h[2] != sizeof(float) && h[2] != sizeof(double))
      return MAT_FAIL("Invalid coefficient data type size %llu at %s",
                      (unsigned long long)h[2], name);
   if (h[8] < h[7])
      return MAT_FAIL(
         "Invalid matrix row range in %s: row_upper (%llu) < row_lower (%llu)", name,
         (unsigned long long)h[8], (unsigned long long)h[7]);
   if (h[8] - h[7] >= (uint64_t)IJMATRIX_MAX_PART_NROWS)
      return MAT_FAIL("Matrix row count exceeds per-part limit in %s", name);
   if (h[6] > (uint64_t)IJMATRIX_MAX_PART_NNZ)
      return MAT_FAIL("Matrix nnz exceeds per-part limit in %s (%llu entries)", name,
                      (unsigned long long)h[6]);
   return true;
}

static int
IJMatrixFileLoad(void *ctx, uint32_t p, int want, hypredrv_IJMatrixMemPart *part)
{
   hypredrv_PartFiles *fs = (hypredrv_PartFiles *)ctx;
   uint64_t            header[11];
   FILE               *fp = hypredrv_PartFileOpen(fs, p, header, 11);
   bool                ok = (bool)(fp && IJMatrixValidateHeader(header, fs->filename));
   if (ok)
   {
      part->nrows      = header[8] - header[7] + 1u;
      part->nnz        = header[6];
      part->index_size = header[1];
      part->value_size = header[2];
      part->label      = fs->filename;
   }
   if (ok && want && part->index_size != sizeof(uint32_t) &&
       part->index_size != sizeof(uint64_t))
      ok = MAT_FAIL("Invalid row/col data type size %lld at %s",
                    (long long)part->index_size, fs->filename);
   if (ok && (want & HYPREDRV_PART_INDICES))
   {
      ok = (bool)(hypredrv_PartFileRead(fp, part->nnz, part->index_size, &part->rows,
                                        "row indices", fs->filename) &&
                  hypredrv_PartFileRead(fp, part->nnz, part->index_size, &part->cols,
                                        "column indices", fs->filename));
   }
   else if (ok && (want & HYPREDRV_PART_VALUES))
   {
      for (uint64_t rem = 2u * part->nnz * part->index_size; ok && rem;)
      {
         long step = rem > (uint64_t)LONG_MAX ? LONG_MAX : (long)rem;
         ok        = (bool)(fseek(fp, step, SEEK_CUR) == 0);
         rem -= (uint64_t)step;
      }
   }
   if (ok && (want & HYPREDRV_PART_VALUES))
      ok = (bool)(hypredrv_PartFileRead(fp, part->nnz, part->value_size, &part->vals,
                                        "coefficients", fs->filename) != 0);
   if (fp) fclose(fp);
   return (int)ok;
}

void
hypredrv_IJMatrixReadMultipartBinary(const char *prefixname, MPI_Comm comm,
                                     uint64_t             g_nparts,
                                     HYPRE_MemoryLocation memory_location,
                                     HYPRE_IJMatrix      *mat_ptr)
{
   hypredrv_PartFiles files = {0};
   uint32_t           local = hypredrv_PartFilesInit(&files, comm, prefixname, g_nparts);
   *mat_ptr                 = NULL;
   if (!local) return;
   hypredrv_IJMatrixPartSource src = {&files, local, IJMatrixFileLoad};
   hypredrv_IJMatrixBuildFromSource(comm, &src, memory_location, mat_ptr);
}
