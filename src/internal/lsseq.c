/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/lsseq.h"
#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _MSC_VER
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif
#include "internal/error.h"
#include "internal/linsys.h"
#include "internal/utils.h"

#define LSSEQ_FAIL(code, ...) (hypredrv_ErrorFail((code), __VA_ARGS__), false)
#define LSSEQ_BAD(...) LSSEQ_FAIL(ERROR_FILE_UNEXPECTED_ENTRY, __VA_ARGS__)

enum
{
   LSSEQ_INFO_PAYLOAD_MAX_BYTES = 16u * 1024u * 1024u,
   LSSEQ_MAX_META_BYTES         = 512u * 1024u * 1024u,
   LSSEQ_MAX_BLOB_BYTES         = 512u * 1024u * 1024u,
   LSSEQ_MAX_PARTS              = 1024u * 1024u,
   LSSEQ_MAX_SYSTEMS            = 1024u * 1024u,
   LSSEQ_MAX_PATTERNS           = 1024u * 1024u,
   LSSEQ_STREAM_CACHE_SIZE      = 8
};

typedef enum
{
   LSSEQ_BLOB_VALUES = 0,
   LSSEQ_BLOB_RHS    = 1,
   LSSEQ_BLOB_DOF    = 2
} LSSeqBlobSlot;

typedef struct
{
   uint64_t offset, size;
} LSSeqBlobSpan;

typedef struct
{
   LSSeqBlobSpan slots[3];
} LSSeqPartBlobs;

typedef struct LSSeqData_struct
{
   FILE                 *fp;
   LSSeqHeader           header;
   LSSeqInfoHeader       info_header;
   char                 *info_payload;
   size_t                info_payload_size;
   LSSeqPartMeta        *parts;
   LSSeqPatternMeta     *patterns;
   LSSeqSystemPartMeta  *sys_parts;
   LSSeqPartBlobs       *part_blobs;
   LSSeqTimestepEntry   *timesteps;
   const LSSeqPartMeta **part_order;
   uint32_t              first_part, num_local_parts;
   int                   ls_id;
} LSSeqData;

typedef char hypredrv_lsseq_requires_32_bit_int[sizeof(int) == sizeof(int32_t) ? 1 : -1];
typedef char hypredrv_lsseq_part_blobs_layout
   [sizeof(LSSeqPartBlobs) == LSSEQ_PART_BLOB_ENTRIES * sizeof(uint64_t) ? 1 : -1];

static bool
LSSeqCheckedMulSize(size_t a, size_t b, size_t *result, const char *what)
{
   if (a && b > SIZE_MAX / a)
      return LSSEQ_BAD("LSSeq size overflow while computing %s (%zu * %zu)", what, a, b);
   *result = a * b;
   return true;
}

static bool
LSSeqCheckedAddU64(uint64_t a, uint64_t b, uint64_t *result, const char *what)
{
   if (UINT64_MAX - a < b)
      return LSSEQ_BAD("LSSeq offset overflow while computing %s", what);
   *result = a + b;
   return true;
}

static bool
LSSeqReadAt(FILE *fp, uint64_t offset, void *buffer, size_t nbytes, const char *what)
{
#ifdef _MSC_VER
   bool seek_err = (bool)(offset > (uint64_t)INT64_MAX ||
                          _fseeki64(fp, (int64_t)offset, SEEK_SET) != 0);
#else
   off_t seek_off = (off_t)offset;
   bool  seek_err = (bool)(seek_off < 0 || (uint64_t)seek_off != offset ||
                          fseeko(fp, seek_off, SEEK_SET) != 0);
#endif
   if (seek_err)
      return LSSEQ_BAD("Could not seek to offset %llu while reading %s",
                       (unsigned long long)offset, what);
   if (nbytes && fread(buffer, 1, nbytes, fp) != nbytes)
      return LSSEQ_BAD("Could not read %s (%zu bytes)", what, nbytes);
   return true;
}

static void
LSSeqDataDestroy(LSSeqData *seq)
{
   if (seq->fp) fclose(seq->fp);
   free(seq->part_order);
   free(seq->info_payload);
   free(seq->parts);
   free(seq->patterns);
   free(seq->sys_parts);
   free(seq->part_blobs);
   free(seq->timesteps);
   memset(seq, 0, sizeof(*seq));
}

static void *
LSSeqReadMetadata(FILE *fp, uint64_t offset, size_t count, size_t width, const char *what)
{
   size_t nbytes = 0;
   if (!LSSeqCheckedMulSize(count, width, &nbytes, what)) return NULL;
   if (nbytes > LSSEQ_MAX_META_BYTES)
   {
      (void)LSSEQ_BAD("LSSeq %s exceeds limit (%zu > %u bytes)", what, nbytes,
                      (unsigned)LSSEQ_MAX_META_BYTES);
      return NULL;
   }
   void *data = hypredrv_Malloc(nbytes, what);
   if (!data || LSSeqReadAt(fp, offset, data, nbytes, what)) return data;
   free(data);
   return NULL;
}

static bool
LSSeqLoadInfoHeader(LSSeqData *seq, const char *filename)
{
   const uint64_t info_off = (uint64_t)sizeof(LSSeqHeader);
   const uint64_t pay_off  = info_off + (uint64_t)sizeof(LSSeqInfoHeader);
   uint64_t       pay_end  = 0;
   if (!(seq->header.flags & LSSEQ_FLAG_HAS_INFO))
      return LSSEQ_BAD("Missing mandatory LSSeq info header in '%s'", filename);
   if (seq->header.offset_part_meta < pay_off)
      return LSSEQ_BAD("Invalid LSSeq info offsets in '%s' (offset_part_meta=%llu)",
                       filename, (unsigned long long)seq->header.offset_part_meta);
   if (!LSSeqReadAt(seq->fp, info_off, &seq->info_header, sizeof(seq->info_header),
                    "info header"))
      return false;
   const LSSeqInfoHeader *ih = &seq->info_header;
   if (ih->magic != LSSEQ_INFO_MAGIC || ih->version != LSSEQ_INFO_VERSION)
      return LSSEQ_BAD("Invalid LSSeq info header in '%s' (magic=%llu version=%u)",
                       filename, (unsigned long long)ih->magic, ih->version);
   if (ih->endian_tag != UINT32_C(0x01020304))
      return LSSEQ_BAD("Unsupported LSSeq info endianness tag in '%s' (tag=0x%08x)",
                       filename, (unsigned int)ih->endian_tag);
   if (ih->payload_size > (uint64_t)LSSEQ_INFO_PAYLOAD_MAX_BYTES ||
       ih->payload_size > (uint64_t)SIZE_MAX - 1u)
      return LSSEQ_BAD("LSSeq info payload too large in '%s' (%llu bytes)", filename,
                       (unsigned long long)ih->payload_size);
   if (!LSSeqCheckedAddU64(pay_off, ih->payload_size, &pay_end, "info payload end"))
      return false;
   if (seq->header.offset_part_meta < pay_end)
      return LSSEQ_BAD("LSSeq info payload overlaps part metadata in '%s' "
                       "(payload_end=%llu part_off=%llu)",
                       filename, (unsigned long long)pay_end,
                       (unsigned long long)seq->header.offset_part_meta);
   if (!ih->payload_size) return true;

   seq->info_payload_size = (size_t)ih->payload_size;
   seq->info_payload =
      (char *)hypredrv_Malloc(seq->info_payload_size + 1u, "LSSeq info payload");
   if (!seq->info_payload || !LSSeqReadAt(seq->fp, pay_off, seq->info_payload,
                                          seq->info_payload_size, "info payload"))
      return false;
   seq->info_payload[seq->info_payload_size] = '\0';

   uint64_t hash = UINT64_C(1469598103934665603);
   for (size_t i = 0; i < seq->info_payload_size; i++)
      hash = (hash ^ (unsigned char)seq->info_payload[i]) * UINT64_C(1099511628211);
   if (hash != ih->payload_hash_fnv1a64)
      return LSSEQ_BAD("LSSeq info payload hash mismatch in '%s'", filename);
   return true;
}

static bool
LSSeqOpenHeader(const char *filename, LSSeqData *seq)
{
   if (!filename) return LSSEQ_FAIL(ERROR_INVALID_VAL, "Missing sequence filename");
   seq->fp = fopen(filename, "rb");
   if (!seq->fp)
      return LSSEQ_FAIL(ERROR_FILE_NOT_FOUND, "Could not open sequence file '%s'",
                        filename);
   if (!LSSeqReadAt(seq->fp, 0, &seq->header, sizeof(seq->header), "lsseq header"))
      return false;
   const LSSeqHeader *h = &seq->header;
   if (h->magic != LSSEQ_MAGIC)
      return LSSEQ_BAD("Invalid LSSeq magic for file '%s'", filename);
   if (h->version != LSSEQ_VERSION)
      return LSSEQ_BAD("Unsupported LSSeq version %u in '%s'", h->version, filename);
   if (!h->offset_part_blob_table)
      return LSSEQ_BAD(
         "LSSeq format requires part blob table (offset_part_blob_table) in '%s'",
         filename);
   if (!h->num_systems || !h->num_parts)
      return LSSEQ_BAD("Invalid LSSeq shape in '%s': num_systems=%u, num_parts=%u",
                       filename, h->num_systems, h->num_parts);
   if (h->num_parts > LSSEQ_MAX_PARTS || h->num_systems > LSSEQ_MAX_SYSTEMS ||
       h->num_patterns > LSSEQ_MAX_PATTERNS || h->num_timesteps > LSSEQ_MAX_TIMESTEPS)
      return LSSEQ_BAD("LSSeq dimensions exceed limits in '%s' (systems=%u parts=%u "
                       "patterns=%u timesteps=%u)",
                       filename, h->num_systems, h->num_parts, h->num_patterns,
                       h->num_timesteps);
   if (h->codec > (uint32_t)COMP_BLOSC)
      return LSSEQ_BAD("Invalid LSSeq compression codec id %u in '%s'", h->codec,
                       filename);
   return true;
}

static bool
LSSeqDataLoad(const char *filename, LSSeqData *seq)
{
   size_t n_sys_parts = 0;
   memset(seq, 0, sizeof(*seq));
   const LSSeqHeader *h = &seq->header;
   if (!LSSeqOpenHeader(filename, seq) || !LSSeqLoadInfoHeader(seq, filename)) goto fail;

   seq->parts = (LSSeqPartMeta *)LSSeqReadMetadata(
      seq->fp, h->offset_part_meta, h->num_parts, sizeof(*seq->parts), "part metadata");
   if (!seq->parts) goto fail;
   for (uint32_t p = 0; p < h->num_parts; p++)
   {
      const LSSeqPartMeta *part = &seq->parts[p];
      if (!part->nrows || part->row_upper < part->row_lower ||
          part->nrows - 1 != part->row_upper - part->row_lower)
      {
         (void)LSSEQ_BAD("Invalid LSSeq part %u row range [%llu, %llu] for %llu rows", p,
                         (unsigned long long)part->row_lower,
                         (unsigned long long)part->row_upper,
                         (unsigned long long)part->nrows);
         goto fail;
      }
   }
   if (h->num_patterns)
   {
      seq->patterns = (LSSeqPatternMeta *)LSSeqReadMetadata(
         seq->fp, h->offset_pattern_meta, h->num_patterns, sizeof(*seq->patterns),
         "pattern metadata");
      if (!seq->patterns) goto fail;
   }
   if (!LSSeqCheckedMulSize(h->num_systems, h->num_parts, &n_sys_parts,
                            "system-part count"))
      goto fail;
   seq->sys_parts = (LSSeqSystemPartMeta *)LSSeqReadMetadata(
      seq->fp, h->offset_sys_part_meta, n_sys_parts, sizeof(*seq->sys_parts),
      "system-part metadata");
   seq->part_blobs = (LSSeqPartBlobs *)LSSeqReadMetadata(
      seq->fp, h->offset_part_blob_table, h->num_parts, sizeof(*seq->part_blobs),
      "part blob table");
   if (!seq->sys_parts || !seq->part_blobs) goto fail;
   if ((h->flags & LSSEQ_FLAG_HAS_TIMESTEPS) && h->num_timesteps)
   {
      seq->timesteps = (LSSeqTimestepEntry *)LSSeqReadMetadata(
         seq->fp, h->offset_timestep_meta, h->num_timesteps, sizeof(*seq->timesteps),
         "timestep metadata");
      if (!seq->timesteps) goto fail;
   }
   return true;

fail:
   LSSeqDataDestroy(seq);
   return false;
}

typedef struct
{
   uint64_t      dev, ino, size, mtime_sec, mtime_nsec, blob_offset, blob_size, codec;
   unsigned char head[128], tail[128];
} LSSeqStreamKey;

typedef struct
{
   hypredrv_SliceStream *stream;
   unsigned long         used;
   LSSeqStreamKey        key;
} LSSeqStreamEntry;

static LSSeqStreamEntry g_lsseq_streams[LSSEQ_STREAM_CACHE_SIZE];
static unsigned long    g_lsseq_stream_clock;

static bool
LSSeqStreamKeyMake(FILE *fp, comp_alg_t codec, uint64_t offset, uint64_t size,
                   LSSeqStreamKey *key)
{
#if defined(_WIN32)
   (void)fp;
   (void)codec;
   (void)offset;
   (void)size;
   (void)key;
   return false;
#else
   struct stat st;
   if (fstat(fileno(fp), &st) != 0) return false;
   *key = (LSSeqStreamKey){.dev       = (uint64_t)st.st_dev,
                           .ino       = (uint64_t)st.st_ino,
                           .size      = (uint64_t)st.st_size,
                           .mtime_sec = (uint64_t)st.st_mtime,
#if defined(__linux__)
                           .mtime_nsec = (uint64_t)st.st_mtim.tv_nsec,
#endif
                           .blob_offset = offset,
                           .blob_size   = size,
                           .codec       = (uint64_t)codec};
   size_t n = size < sizeof(key->head) ? (size_t)size : sizeof(key->head);
   return (bool)(LSSeqReadAt(fp, offset, key->head, n, "blob fingerprint") &&
                 LSSeqReadAt(fp, offset + size - n, key->tail, n, "blob fingerprint"));
#endif
}

static hypredrv_SliceStream *
LSSeqStreamCacheLookupOrInsert(FILE *fp, comp_alg_t codec, uint64_t blob_offset,
                               uint64_t blob_size, const hypredrv_SliceSource *src)
{
   LSSeqStreamKey key;
   if (!LSSeqStreamKeyMake(fp, codec, blob_offset, blob_size, &key)) return NULL;
   int victim = 0;
   for (int i = 0; i < LSSEQ_STREAM_CACHE_SIZE; i++)
   {
      if (g_lsseq_streams[i].stream &&
          !memcmp(&g_lsseq_streams[i].key, &key, sizeof(key)))
      {
         g_lsseq_streams[i].used = ++g_lsseq_stream_clock;
         return g_lsseq_streams[i].stream;
      }
      if (g_lsseq_streams[i].used < g_lsseq_streams[victim].used) victim = i;
   }
   hypredrv_SliceStream *stream =
      hypredrv_SliceStreamCreate(codec, (size_t)blob_size, src);
   if (!stream) return NULL;
   hypredrv_SliceStreamDestroy(&g_lsseq_streams[victim].stream);
   g_lsseq_streams[victim] = (LSSeqStreamEntry){stream, ++g_lsseq_stream_clock, key};
   return stream;
}

void
hypredrv_LSSeqReleaseCaches(void)
{
   for (int i = 0; i < LSSEQ_STREAM_CACHE_SIZE; i++)
   {
      hypredrv_SliceStreamDestroy(&g_lsseq_streams[i].stream);
      g_lsseq_streams[i].used = 0;
   }
   g_lsseq_stream_clock = 0;
}

typedef struct
{
   FILE    *fp;
   uint64_t base;
} LSSeqFileBlob;

static int
LSSeqFileBlobRead(void *ctx, uint64_t offset, void *buffer, size_t size)
{
   const LSSeqFileBlob *blob = (const LSSeqFileBlob *)ctx;
   return (int)LSSeqReadAt(blob->fp, blob->base + offset, buffer, size, "blob payload");
}

static bool
LSSeqReadCompressedBlob(const LSSeqData *seq, comp_alg_t codec, uint64_t blob_offset,
                        uint64_t blob_size, uint64_t slice_offset, uint64_t slice_size,
                        bool whole_blob, void **output)
{
   uint64_t declared = 0;
   if (blob_size < sizeof(declared) ||
       !LSSeqReadAt(seq->fp, blob_offset, &declared, sizeof(declared),
                    "decoded blob size") ||
       declared > (uint64_t)LSSEQ_MAX_BLOB_BYTES ||
       (whole_blob && declared != slice_size))
      return LSSEQ_BAD(
         "Invalid decoded blob size (%llu bytes; expected/limit %llu)",
         (unsigned long long)declared,
         (unsigned long long)(whole_blob ? slice_size : (uint64_t)LSSEQ_MAX_BLOB_BYTES));

   uint8_t *blob = (uint8_t *)hypredrv_Malloc((size_t)blob_size, "blob");
   if (!blob) return false;
   bool ok = LSSeqReadAt(seq->fp, blob_offset, blob, (size_t)blob_size, "blob payload");
   if (ok && whole_blob)
   {
      size_t decoded_size = 0;
      hypredrv_decompress(codec, (size_t)blob_size, blob, &decoded_size, output);
      ok = (bool)(!hypredrv_ErrorCodeActive() && *output != NULL);
      if (ok && decoded_size != (size_t)slice_size)
      {
         free(*output);
         *output = NULL;
         ok      = LSSEQ_BAD("Decoded blob size mismatch: expected=%llu got=%zu",
                             (unsigned long long)slice_size, decoded_size);
      }
   }
   else if (ok)
   {
      ok = (bool)(hypredrv_decompress_slice(codec, (size_t)blob_size, blob,
                                            (size_t)slice_offset, (size_t)slice_size,
                                            output) != 0);
   }
   free(blob);
   return ok;
}

static bool
LSSeqReadSlice(const LSSeqData *seq, uint64_t blob_offset, uint64_t blob_size,
               uint64_t slice_offset, uint64_t slice_size, bool whole_blob, void **output)
{
   *output = NULL;
   if (slice_offset > (uint64_t)SIZE_MAX || slice_size > (uint64_t)SIZE_MAX ||
       slice_size > (uint64_t)LSSEQ_MAX_BLOB_BYTES)
      return LSSEQ_BAD("Requested decoded slice exceeds limits (offset=%llu size=%llu)",
                       (unsigned long long)slice_offset, (unsigned long long)slice_size);
   if (!blob_size)
      return (
         bool)(!slice_size ||
               LSSEQ_BAD(
                  "Encountered empty blob for non-empty expected payload (%llu bytes)",
                  (unsigned long long)slice_size));
   if (blob_size > (uint64_t)SIZE_MAX || blob_size > (uint64_t)LSSEQ_MAX_BLOB_BYTES)
      return LSSEQ_BAD("Blob size exceeds limit (%llu bytes)",
                       (unsigned long long)blob_size);

   comp_alg_t codec = (comp_alg_t)seq->header.codec;
   if (codec == COMP_NONE)
   {
      if (whole_blob && blob_size != slice_size)
         return LSSEQ_BAD("Decoded blob size mismatch: expected=%llu got=%llu",
                          (unsigned long long)slice_size, (unsigned long long)blob_size);
      if (slice_offset > blob_size || slice_size > blob_size - slice_offset)
         return LSSEQ_BAD("Raw blob slice exceeds its part blob");
      if (!slice_size) return true;
      uint8_t *buf = (uint8_t *)hypredrv_Malloc((size_t)slice_size, "blob payload");
      if (!buf) return false;
      if (!LSSeqReadAt(seq->fp, blob_offset + slice_offset, buf, (size_t)slice_size,
                       "blob payload"))
      {
         free(buf);
         return false;
      }
      *output = buf;
      return true;
   }
   if (!whole_blob)
   {
      LSSeqFileBlob         fb  = {seq->fp, blob_offset};
      hypredrv_SliceSource  src = {LSSeqFileBlobRead, &fb};
      hypredrv_SliceStream *st =
         LSSeqStreamCacheLookupOrInsert(seq->fp, codec, blob_offset, blob_size, &src);
      if (st)
         return (bool)(hypredrv_SliceStreamRead(st, &src, (size_t)slice_offset,
                                                (size_t)slice_size, output) != 0);
      if (hypredrv_ErrorCodeActive()) return false;
   }
   return LSSeqReadCompressedBlob(seq, codec, blob_offset, blob_size, slice_offset,
                                  slice_size, whole_blob, output);
}

static bool
LSSeqReadPartSlot(const LSSeqData *seq, uint32_t part_id, LSSeqBlobSlot slot,
                  uint64_t slice_offset, uint64_t slice_size, void **output)
{
   LSSeqBlobSpan span = seq->part_blobs[part_id].slots[slot];
   uint64_t      off = 0, end = 0;
   if (span.size && (!LSSeqCheckedAddU64(seq->header.offset_blob_data, span.offset, &off,
                                         "part blob offset") ||
                     !LSSeqCheckedAddU64(off, span.size, &end, "part blob end")))
      return false;
   return LSSeqReadSlice(seq, off, span.size, slice_offset, slice_size, false, output);
}

static bool
LSSeqSyncMPI(MPI_Comm comm, bool local_ok, hypredrv_error_t fallback_code,
             const char *fallback_msg)
{
   if (!local_ok && !hypredrv_ErrorCodeActive())
      hypredrv_ErrorFail(fallback_code, "%s",
                         fallback_msg ? fallback_msg : "LSSeq MPI read failed");
   if (hypredrv_CommAllOk(comm, (int)local_ok)) return true;
   (void)hypredrv_DistributedErrorStateSync(comm);
   return false;
}

static bool
LSSeqSliceSizeMatches(uint64_t got, uint64_t count, uint64_t width, int ls_id,
                      uint32_t part_id, const char *what)
{
   size_t expected = 0;
   if (!LSSeqCheckedMulSize((size_t)count, (size_t)width, &expected, what)) return false;
   if (got != (uint64_t)expected)
      return LSSEQ_BAD("LSSeq %s for system %d part %u has %llu bytes, expected %zu",
                       what, ls_id, part_id, (unsigned long long)got, expected);
   return true;
}

static uint32_t
LSSeqLocalPartId(const LSSeqData *seq, uint32_t local_part)
{
   uint32_t p = seq->first_part + local_part;
   return seq->part_order ? (uint32_t)(seq->part_order[p] - seq->parts) : p;
}

static const LSSeqSystemPartMeta *
LSSeqSysPart(const LSSeqData *seq, uint32_t part_id)
{
   return &seq->sys_parts[((size_t)seq->ls_id * (size_t)seq->header.num_parts) + part_id];
}

static int
LSSeqCompareRanges(const LSSeqPartMeta *a, const LSSeqPartMeta *b)
{
   if (a->row_lower != b->row_lower) return a->row_lower < b->row_lower ? -1 : 1;
   if (a->row_upper != b->row_upper) return a->row_upper < b->row_upper ? -1 : 1;
   return (a > b) - (a < b);
}

static int
LSSeqCompareParts(const void *a, const void *b)
{
   return LSSeqCompareRanges(*(const LSSeqPartMeta *const *)a,
                             *(const LSSeqPartMeta *const *)b);
}

static bool
LSSeqPrepareRead(MPI_Comm comm, LSSeqData *seq, int ls_id)
{
   if (ls_id < 0 || ls_id >= (int)seq->header.num_systems)
      return LSSEQ_FAIL(ERROR_INVALID_VAL,
                        "Invalid sequence linear-system id %d (max: %u)", ls_id,
                        seq->header.num_systems);
   int nprocs = 0, myid = 0;
   MPI_Comm_size(comm, &nprocs);
   MPI_Comm_rank(comm, &myid);
   if (seq->header.num_parts < (uint32_t)nprocs)
      return LSSEQ_BAD("Invalid number of sequence parts (%u) for communicator size %d",
                       seq->header.num_parts, nprocs);
   uint64_t first = 0, nlocal = 0;
   hypredrv_MultipartRange(seq->header.num_parts, nprocs, myid, &first, &nlocal);
   seq->first_part      = (uint32_t)first;
   seq->num_local_parts = (uint32_t)nlocal;
   seq->ls_id           = ls_id;
   uint32_t n           = seq->header.num_parts;
   for (uint32_t p = 1; p < n; p++)
   {
      if (LSSeqCompareRanges(&seq->parts[p - 1], &seq->parts[p]) > 0)
      {
         seq->part_order = (const LSSeqPartMeta **)hypredrv_Malloc(
            (size_t)n * sizeof(*seq->part_order), "part order");
         if (!seq->part_order) return false;
         for (uint32_t i = 0; i < n; i++) seq->part_order[i] = &seq->parts[i];
         qsort(seq->part_order, n, sizeof(*seq->part_order), LSSeqCompareParts);
         break;
      }
   }
   return true;
}

static int
LSSeqMatrixSourceLoad(void *ctx, uint32_t p, int want, hypredrv_IJMatrixMemPart *out)
{
   const LSSeqData           *seq     = (const LSSeqData *)ctx;
   uint32_t                   part_id = LSSeqLocalPartId(seq, p);
   const LSSeqPartMeta       *part    = &seq->parts[part_id];
   const LSSeqSystemPartMeta *sys     = LSSeqSysPart(seq, part_id);
   if (sys->pattern_id >= seq->header.num_patterns)
      return (int)LSSEQ_BAD("Invalid pattern id %u for system %d part %u",
                            sys->pattern_id, seq->ls_id, part_id);
   const LSSeqPatternMeta *pat = &seq->patterns[sys->pattern_id];
   if (pat->part_id != part_id)
      return (int)LSSEQ_BAD(
         "Pattern-part mismatch for system %d part %u (pattern part=%u)", seq->ls_id,
         part_id, pat->part_id);

   out->nrows      = part->nrows;
   out->nnz        = pat->nnz;
   out->index_size = part->row_index_size;
   out->value_size = part->value_size;
   out->label      = "LSSeq matrix part";

   size_t idx_bytes = 0;
   if (want & HYPREDRV_PART_INDICES)
   {
      if (!LSSeqCheckedMulSize((size_t)pat->nnz, (size_t)part->row_index_size, &idx_bytes,
                               "matrix index blob size"))
         return 0;
      if (idx_bytes > LSSEQ_MAX_BLOB_BYTES)
         return (int)LSSEQ_BAD("LSSeq matrix index blob exceeds limit (%zu > %u bytes)",
                               idx_bytes, (unsigned)LSSEQ_MAX_BLOB_BYTES);
      if (!LSSeqReadSlice(seq, pat->rows_blob_offset, pat->rows_blob_size, 0, idx_bytes,
                          true, &out->rows) ||
          !LSSeqReadSlice(seq, pat->cols_blob_offset, pat->cols_blob_size, 0, idx_bytes,
                          true, &out->cols))
         return 0;
   }
   if ((want & HYPREDRV_PART_VALUES) &&
       !(LSSeqSliceSizeMatches(sys->values_blob_size, out->nnz, out->value_size,
                               seq->ls_id, part_id, "matrix values") &&
         LSSeqReadPartSlot(seq, part_id, LSSEQ_BLOB_VALUES, sys->values_blob_offset,
                           sys->values_blob_size, &out->vals)))
      return 0;
   return 1;
}

static int
LSSeqRHSSourceLoad(void *ctx, uint32_t p, int want_values, hypredrv_IJVectorMemPart *out)
{
   const LSSeqData           *seq     = (const LSSeqData *)ctx;
   uint32_t                   part_id = LSSeqLocalPartId(seq, p);
   const LSSeqSystemPartMeta *sys     = LSSeqSysPart(seq, part_id);
   out->nrows                         = seq->parts[part_id].nrows;
   out->value_size                    = seq->parts[part_id].value_size;
   out->label                         = "LSSeq RHS part";
   return !want_values ||
          (LSSeqSliceSizeMatches(sys->rhs_blob_size, out->nrows, out->value_size,
                                 seq->ls_id, part_id, "RHS values") &&
           LSSeqReadPartSlot(seq, part_id, LSSEQ_BLOB_RHS, sys->rhs_blob_offset,
                             sys->rhs_blob_size, &out->vals));
}

int
hypredrv_LSSeqReadSummary(const char *filename, int *num_systems, int *num_patterns,
                          int *has_dofmap, int *has_timesteps)
{
   LSSeqData   seq    = {0};
   bool        ok     = LSSeqOpenHeader(filename, &seq);
   LSSeqHeader header = seq.header;
   LSSeqDataDestroy(&seq);
   if (!ok) return 0;
   if (num_systems) *num_systems = (int)header.num_systems;
   if (num_patterns) *num_patterns = (int)header.num_patterns;
   if (has_dofmap) *has_dofmap = ((header.flags & LSSEQ_FLAG_HAS_DOFMAP) != 0);
   if (has_timesteps) *has_timesteps = ((header.flags & LSSEQ_FLAG_HAS_TIMESTEPS) != 0);
   return 1;
}

int
hypredrv_LSSeqReadInfo(const char *filename, char **payload_ptr, size_t *payload_size)
{
   if (!payload_ptr || !payload_size)
      return (int)LSSEQ_FAIL(ERROR_INVALID_VAL, "Invalid LSSeqReadInfo outputs");
   *payload_ptr  = NULL;
   *payload_size = 0;
   LSSeqData seq = {0};
   int       ok  = 0;
   if (LSSeqOpenHeader(filename, &seq) && LSSeqLoadInfoHeader(&seq, filename))
   {
      if (!seq.info_payload)
         seq.info_payload = (char *)hypredrv_Calloc(1, 1, "seq.info_payload");
      if (seq.info_payload)
      {
         *payload_ptr     = seq.info_payload;
         *payload_size    = seq.info_payload_size;
         seq.info_payload = NULL;
         ok               = 1;
      }
   }
   LSSeqDataDestroy(&seq);
   return ok;
}

static int
LSSeqReadIJ(MPI_Comm comm, const char *filename, int ls_id,
            HYPRE_MemoryLocation memory_location, HYPRE_IJMatrix *mat_ptr,
            HYPRE_IJVector *vec_ptr)
{
   bool is_matrix = (bool)(mat_ptr != NULL);
   if (is_matrix) *mat_ptr = NULL;
   else *vec_ptr = NULL;
   LSSeqData seq = {0};
   bool      ok  = false;
   if (LSSeqSyncMPI(
          comm,
          (bool)(LSSeqDataLoad(filename, &seq) && LSSeqPrepareRead(comm, &seq, ls_id)),
          ERROR_FILE_UNEXPECTED_ENTRY,
          is_matrix ? "LSSeq matrix local decode failed"
                    : "LSSeq RHS local decode failed"))
   {
      if (is_matrix)
      {
         hypredrv_IJMatrixPartSource src = {&seq, seq.num_local_parts,
                                            LSSeqMatrixSourceLoad};
         hypredrv_IJMatrixBuildFromSource(comm, &src, memory_location, mat_ptr);
      }
      else
      {
         hypredrv_IJVectorPartSource src = {&seq, seq.num_local_parts,
                                            LSSeqRHSSourceLoad};
         hypredrv_IJVectorBuildFromSource(comm, &src, memory_location, vec_ptr);
      }
      bool has_obj = (bool)(is_matrix ? (*mat_ptr != NULL) : (*vec_ptr != NULL));
      ok =
         LSSeqSyncMPI(comm, (bool)(has_obj && !hypredrv_ErrorCodeActive()), ERROR_UNKNOWN,
                      is_matrix ? "LSSeq matrix collective import failed"
                                : "LSSeq RHS collective import failed");
   }
   LSSeqDataDestroy(&seq);
   if (!ok)
   {
      if (is_matrix && *mat_ptr)
      {
         HYPRE_IJMatrixDestroy(*mat_ptr);
         *mat_ptr = NULL;
      }
      else if (!is_matrix && *vec_ptr)
      {
         HYPRE_IJVectorDestroy(*vec_ptr);
         *vec_ptr = NULL;
      }
   }
   return (int)ok;
}

int
hypredrv_LSSeqReadMatrix(MPI_Comm comm, const char *filename, int ls_id,
                         HYPRE_MemoryLocation memory_location, HYPRE_IJMatrix *matrix_ptr)
{
   if (!matrix_ptr)
      return (int)LSSEQ_FAIL(ERROR_INVALID_VAL,
                             "Null matrix pointer for LSSeqReadMatrix");
   return LSSeqReadIJ(comm, filename, ls_id, memory_location, matrix_ptr, NULL);
}

int
hypredrv_LSSeqReadRHS(MPI_Comm comm, const char *filename, int ls_id,
                      HYPRE_MemoryLocation memory_location, HYPRE_IJVector *rhs_ptr)
{
   if (!rhs_ptr)
      return (int)LSSEQ_FAIL(ERROR_INVALID_VAL, "Null RHS pointer for LSSeqReadRHS");
   return LSSeqReadIJ(comm, filename, ls_id, memory_location, NULL, rhs_ptr);
}

static bool
LSSeqGatherLocalDofmap(const LSSeqData *seq, int **local_ptr, size_t *count_ptr)
{
   size_t max_entries = SIZE_MAX / sizeof(int);
   if (max_entries > (size_t)INT_MAX) max_entries = (size_t)INT_MAX;
   for (uint32_t i = 0; i < seq->num_local_parts; i++)
   {
      uint32_t                   part_id = LSSeqLocalPartId(seq, i);
      const LSSeqSystemPartMeta *sys     = LSSeqSysPart(seq, part_id);
      if (sys->dof_num_entries > LSSEQ_MAX_BLOB_BYTES / sizeof(int32_t))
         return LSSEQ_BAD("LSSeq dofmap part %u exceeds the payload limit", part_id);
      if (!LSSeqSliceSizeMatches(sys->dof_blob_size, sys->dof_num_entries,
                                 sizeof(int32_t), seq->ls_id, part_id, "dofmap"))
         return false;
      size_t entries = (size_t)sys->dof_num_entries;
      if (!entries) continue;
      if (entries > max_entries - *count_ptr)
         return LSSEQ_BAD("LSSeq local dofmap exceeds the supported entry count");
      void *dof_data = NULL;
      if (!LSSeqReadPartSlot(seq, part_id, LSSEQ_BLOB_DOF, sys->dof_blob_offset,
                             entries * sizeof(int32_t), &dof_data) ||
          !dof_data)
      {
         free(dof_data);
         return false;
      }
      int *grown = (int *)realloc(*local_ptr, (*count_ptr + entries) * sizeof(int));
      if (!grown)
      {
         free(dof_data);
         hypredrv_AllocationFailure("Failed to allocate LSSeq dofmap buffer");
         return false;
      }
      memcpy(grown + *count_ptr, dof_data, entries * sizeof(int));
      *local_ptr = grown;
      *count_ptr += entries;
      free(dof_data);
   }
   return true;
}

int
hypredrv_LSSeqReadDofmap(MPI_Comm comm, const char *filename, int ls_id,
                         IntArray **dofmap_ptr)
{
   if (!dofmap_ptr)
      return (int)LSSEQ_FAIL(ERROR_INVALID_VAL,
                             "Null dofmap pointer for LSSeqReadDofmap");
   if (*dofmap_ptr) hypredrv_IntArrayDestroy(dofmap_ptr);
   LSSeqData seq   = {0};
   int      *local = NULL, has_dofmap = 0, root_has = 0;
   size_t    count = 0;
   bool      ok = false, local_ok = LSSeqDataLoad(filename, &seq);
   has_dofmap = root_has = (seq.header.flags & LSSEQ_FLAG_HAS_DOFMAP) != 0;
   MPI_Bcast(&root_has, 1, MPI_INT, 0, comm);
   if (local_ok && root_has != has_dofmap)
      local_ok = LSSEQ_BAD("Inconsistent LSSeq dofmap flag across ranks");
   if (local_ok && has_dofmap)
   {
      local_ok = (bool)(LSSeqPrepareRead(comm, &seq, ls_id) &&
                        LSSeqGatherLocalDofmap(&seq, &local, &count));
   }
   else if (local_ok)
   {
      *dofmap_ptr = hypredrv_IntArrayCreate(0);
      local_ok    = (bool)(*dofmap_ptr != NULL);
   }
   if (LSSeqSyncMPI(comm, local_ok, ERROR_FILE_UNEXPECTED_ENTRY,
                    "LSSeq dofmap local decode failed"))
   {
      if (!has_dofmap)
      {
         ok = true;
      }
      else
      {
         hypredrv_IntArrayBuild(comm, (int)count, local, dofmap_ptr);
         ok = LSSeqSyncMPI(comm, (bool)(!hypredrv_ErrorCodeActive() && *dofmap_ptr),
                           ERROR_UNKNOWN, "LSSeq dofmap collective import failed");
      }
   }
   if (!ok && *dofmap_ptr) hypredrv_IntArrayDestroy(dofmap_ptr);
   free(local);
   LSSeqDataDestroy(&seq);
   return (int)ok;
}

int
hypredrv_LSSeqReadTimestepsWithIds(const char *filename, IntArray **timestep_ids,
                                   IntArray **timestep_starts)
{
   if (!timestep_starts)
      return (int)LSSEQ_FAIL(ERROR_INVALID_VAL,
                             "Invalid output pointer for LSSeqReadTimesteps");
   if (timestep_ids && *timestep_ids) hypredrv_IntArrayDestroy(timestep_ids);
   if (*timestep_starts) hypredrv_IntArrayDestroy(timestep_starts);
   LSSeqData seq = {0};
   if (!LSSeqDataLoad(filename, &seq)) return 0;

   int ok = 0;
   if (!(seq.header.flags & LSSEQ_FLAG_HAS_TIMESTEPS) || !seq.header.num_timesteps)
   {
      LSSeqDataDestroy(&seq);
      return 0;
   }
   size_t    n      = (size_t)seq.header.num_timesteps;
   IntArray *ids    = timestep_ids ? hypredrv_IntArrayCreate(n) : NULL;
   IntArray *starts = (!timestep_ids || ids) ? hypredrv_IntArrayCreate(n) : NULL;
   if (!starts)
   {
      hypredrv_IntArrayDestroy(&ids);
      hypredrv_AllocationFailure("Failed to allocate LSSeq timestep arrays");
   }
   else
   {
      for (size_t i = 0; i < n; i++)
      {
         if (ids) ids->data[i] = seq.timesteps[i].timestep;
         starts->data[i] = seq.timesteps[i].ls_start;
      }
      if (timestep_ids) *timestep_ids = ids;
      *timestep_starts = starts;
      ok               = 1;
   }
   LSSeqDataDestroy(&seq);
   return ok;
}
