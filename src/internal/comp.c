/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/comp.h"
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "HYPREDRV_config.h"
#include "internal/error.h"
#include "internal/utils.h"

#ifdef HYPREDRV_USING_ZLIB
#include <zlib.h>
#define COMP_ZLIB_ON true
#else
#define COMP_ZLIB_ON false
#endif
#ifdef HYPREDRV_USING_ZSTD
#include <zstd.h>
#define COMP_ZSTD_ON true
#else
#define COMP_ZSTD_ON false
#endif
#ifdef HYPREDRV_USING_LZ4
#include <lz4.h>
#include <lz4hc.h>
#endif
#ifdef HYPREDRV_USING_BLOSC
#include <blosc.h>
#define COMP_BLOSC_MAX BLOSC_MAX_BUFFERSIZE
#else
#define COMP_BLOSC_MAX 0
#endif

#ifndef HYPREDRV_MAX_DECOMPRESSED_BYTES
#define HYPREDRV_MAX_DECOMPRESSED_BYTES ((size_t)16ULL * 1024ULL * 1024ULL * 1024ULL)
#endif
#define COMP_FAIL(ret, code, ...) (hypredrv_ErrorFail((code), __VA_ARGS__), (ret))

enum
{
   SLICE_STREAM_WINDOW_SIZE = 1 << 17,
   SLICE_STREAM_INPUT_SIZE  = 1 << 18
};

struct hypredrv_SliceStream_struct
{
   size_t   payload, orig_size, pos, in_fed;
   uint8_t *input, *window;
   union
   {
#ifdef HYPREDRV_USING_ZSTD
      struct
      {
         ZSTD_DCtx    *dctx;
         ZSTD_inBuffer zin;
      } zstd;
#endif
#ifdef HYPREDRV_USING_ZLIB
      z_stream zs;
#endif
      int unused;
   } u;
   comp_alg_t algo;
   bool       started;
};

typedef struct
{
   const char *name, *ext, *lib;
   bool        enabled;
   size_t      max_in, max_out;
} CodecMeta;

static const CodecMeta k_codecs[] = {
   [COMP_NONE] = {"none", ".bin", NULL, true, SIZE_MAX, SIZE_MAX},
   [COMP_ZLIB] = {"zlib", ".zlib.bin", "ZLIB", COMP_ZLIB_ON, ULONG_MAX, ULONG_MAX},
   [COMP_ZSTD] = {"zstd", ".zst.bin", "ZSTD", COMP_ZSTD_ON, SIZE_MAX, SIZE_MAX},
#ifdef HYPREDRV_USING_LZ4
   [COMP_LZ4]   = {"lz4", ".lz4.bin", "LZ4", true, INT_MAX, INT_MAX},
   [COMP_LZ4HC] = {"lz4hc", ".lz4hc.bin", "LZ4", true, INT_MAX, INT_MAX},
#else
   [COMP_LZ4]   = {NULL, NULL, "LZ4", false, 0, 0},
   [COMP_LZ4HC] = {NULL, NULL, "LZ4", false, 0, 0},
#endif
#ifdef HYPREDRV_USING_BLOSC
   [COMP_BLOSC] = {"blosc", ".blosc.bin", "BLOSC", true, INT_MAX, COMP_BLOSC_MAX}
#else
   [COMP_BLOSC] = {NULL, NULL, "BLOSC", false, 0, 0}
#endif
};

static const CodecMeta *
CodecLookup(comp_alg_t algo)
{
   size_t idx = (size_t)algo;
   return idx < sizeof(k_codecs) / sizeof(k_codecs[0]) ? &k_codecs[idx] : NULL;
}

static const CodecMeta *
CodecRequire(comp_alg_t algo, const char *dir)
{
   const CodecMeta *c = CodecLookup(algo);
   if (!c)
      return COMP_FAIL(NULL, ERROR_UNKNOWN, "Unknown or unsupported %s algorithm: %d",
                       dir, (int)algo);
   if (!c->enabled)
      return COMP_FAIL(NULL, ERROR_MISSING_LIB, "%s %s not enabled during build time!",
                       c->lib, dir);
   return c;
}

const char *
hypredrv_compression_get_name(comp_alg_t algo)
{
   const CodecMeta *c = CodecLookup(algo);
   return (c && c->name) ? c->name : "unknown";
}

const char *
hypredrv_compression_get_extension(comp_alg_t algo)
{
   const CodecMeta *c = CodecLookup(algo);
   return (c && c->ext) ? c->ext : ".bin";
}

static bool
CodecArgsValid(size_t isize, const void *input, size_t *osize_ptr, void **output_ptr,
               const char *caller)
{
   if (osize_ptr) *osize_ptr = 0;
   if (output_ptr) *output_ptr = NULL;
   if (!osize_ptr || !output_ptr || (!input && isize > 0))
      return COMP_FAIL(false, ERROR_INVALID_VAL, "Invalid arguments to %s", caller);
   return true;
}

static uint8_t *
CopyBytes(const uint8_t *base, size_t offset, size_t size)
{
   uint8_t *copy = (uint8_t *)hypredrv_Malloc(size ? size : 1, "uncompressed buffer");
   if (copy && size) memcpy(copy, base + offset, size);
   return copy;
}

static size_t
CodecCompressBound(comp_alg_t algo, size_t isize)
{
   (void)algo;
   (void)isize;
#ifdef HYPREDRV_USING_ZLIB
   if (algo == COMP_ZLIB && isize <= ULONG_MAX)
      return (size_t)compressBound((uLong)isize);
#endif
#ifdef HYPREDRV_USING_ZSTD
   if (algo == COMP_ZSTD)
   {
      size_t b = ZSTD_compressBound(isize);
      return ZSTD_isError(b) ? 0 : b;
   }
#endif
#ifdef HYPREDRV_USING_LZ4
   if ((algo == COMP_LZ4 || algo == COMP_LZ4HC) && isize <= LZ4_MAX_INPUT_SIZE)
      return (size_t)LZ4_compressBound((int)isize);
#endif
#ifdef HYPREDRV_USING_BLOSC
   if (algo == COMP_BLOSC && isize <= BLOSC_MAX_BUFFERSIZE)
      return isize + BLOSC_MAX_OVERHEAD;
#endif
   return 0;
}

static bool
CodecCompressPayload(const CodecMeta *c, comp_alg_t algo, const uint8_t *in, size_t isize,
                     uint8_t *dst, size_t bound, int compression_level, size_t *comp_size)
{
   bool ok = false;
   (void)c;
   (void)in;
   (void)isize;
   (void)dst;
   (void)bound;
   (void)comp_size;
   (void)compression_level;
#if defined(HYPREDRV_USING_ZLIB) || defined(HYPREDRV_USING_LZ4) || \
   defined(HYPREDRV_USING_BLOSC) || defined(HYPREDRV_USING_ZSTD)
   switch (algo)
   {
#ifdef HYPREDRV_USING_ZLIB
      case COMP_ZLIB:
      {
         uLongf sz  = (uLongf)bound;
         int    err = compress(dst, &sz, in, (uLong)isize);
         ok         = (bool)(err == Z_OK);
         *comp_size = (size_t)sz;
         if (!ok) hypredrv_ErrorMsgAdd("ZLIB compression error: %d", err);
         break;
      }
#endif
#ifdef HYPREDRV_USING_ZSTD
      case COMP_ZSTD:
      {
         int lv = compression_level < 0 ? 5 : compression_level;
         if (lv < 1) lv = 1;
         else if (lv > 22) lv = 22;
         *comp_size = ZSTD_compress(dst, bound, in, isize, lv);
         ok         = (bool)!ZSTD_isError(*comp_size);
         if (!ok)
            hypredrv_ErrorMsgAdd("ZSTD compression error: %s",
                                 ZSTD_getErrorName(*comp_size));
         break;
      }
#endif
#ifdef HYPREDRV_USING_LZ4
      case COMP_LZ4:
      case COMP_LZ4HC:
      {
         int sz = (algo == COMP_LZ4)
                     ? LZ4_compress_default((const char *)in, (char *)dst, (int)isize,
                                            (int)bound)
                     : LZ4_compress_HC((const char *)in, (char *)dst, (int)isize,
                                       (int)bound, LZ4HC_CLEVEL_DEFAULT);
         ok     = (bool)(sz > 0);
         if (ok) *comp_size = (size_t)sz;
         else hypredrv_ErrorMsgAdd("%s compression failed", c->name);
         break;
      }
#endif
#ifdef HYPREDRV_USING_BLOSC
      case COMP_BLOSC:
      {
         blosc_init();
         blosc_set_compressor("blosclz");
         int sz = blosc_compress(9, 1, 1, isize, in, dst, bound);
         blosc_destroy();
         ok = (bool)(sz > 0);
         if (ok) *comp_size = (size_t)sz;
         else hypredrv_ErrorMsgAdd("Blosc compression failed");
         break;
      }
#endif
      default:
         break;
   }
#else
   (void)algo;
#endif
   return ok;
}

void
hypredrv_compress(comp_alg_t algo, size_t isize, const void *input, size_t *osize_ptr,
                  void **output_ptr, int compression_level)
{
   if (!CodecArgsValid(isize, input, osize_ptr, output_ptr, "hypredrv_compress")) return;
   const uint8_t *in = (input) ? (const uint8_t *)input : (const uint8_t *)"";
   if (algo == COMP_NONE)
   {
      uint8_t *out = CopyBytes(in, 0, isize);
      if (!out) return;
      *output_ptr = out;
      *osize_ptr  = isize;
      return;
   }

   const CodecMeta *c = CodecRequire(algo, "compression");
   if (!c) return;
   const size_t hdr   = sizeof(uint64_t);
   size_t       bound = ((uint64_t)isize == isize) ? CodecCompressBound(algo, isize) : 0;
   if (!bound || bound < isize || bound > SIZE_MAX - hdr)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Input size exceeds %s compression limits (%zu bytes)", c->name,
                         isize);
      return;
   }

   uint8_t *out = (uint8_t *)hypredrv_Malloc(hdr + bound, "compressed buffer");
   if (!out) return;
   uint64_t orig = (uint64_t)isize;
   memcpy(out, &orig, hdr);

   size_t comp_size = 0;
   bool ok = CodecCompressPayload(c, algo, in, isize, out + hdr, bound, compression_level,
                                  &comp_size);
   if (!ok)
   {
      free(out);
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      return;
   }
   *output_ptr = out;
   *osize_ptr  = hdr + comp_size;
}

typedef struct
{
   size_t offset, size;
} DecompressSlice;

static bool
SliceValid(const DecompressSlice *s, size_t total)
{
   if (s->offset <= total && s->size <= total - s->offset) return true;
   return COMP_FAIL(false, ERROR_INVALID_VAL,
                    "Requested slice [%zu, +%zu) exceeds decoded payload", s->offset,
                    s->size);
}

static bool
CodecDecompressPayload(comp_alg_t algo, const uint8_t *payload, size_t psize,
                       uint8_t *out, size_t orig_size, size_t *dec_size)
{
   (void)payload;
   (void)psize;
   (void)out;
   (void)orig_size;
   *dec_size = 0;
#if defined(HYPREDRV_USING_ZLIB) || defined(HYPREDRV_USING_LZ4) || \
   defined(HYPREDRV_USING_BLOSC) || defined(HYPREDRV_USING_ZSTD)
   switch (algo)
   {
#ifdef HYPREDRV_USING_ZLIB
      case COMP_ZLIB:
      {
         uLongf sz  = (uLongf)orig_size;
         int    err = uncompress(out, &sz, payload, (uLong)psize);
         *dec_size  = (size_t)sz;
         if (err != Z_OK) hypredrv_ErrorMsgAdd("ZLIB decompression error: %d", err);
         return (bool)(err == Z_OK);
      }
#endif
#ifdef HYPREDRV_USING_ZSTD
      case COMP_ZSTD:
         *dec_size = ZSTD_decompress(out, orig_size, payload, psize);
         if (ZSTD_isError(*dec_size))
         {
            hypredrv_ErrorMsgAdd("ZSTD decompression error: %s",
                                 ZSTD_getErrorName(*dec_size));
            return false;
         }
         return true;
#endif
#ifdef HYPREDRV_USING_LZ4
      case COMP_LZ4:
      case COMP_LZ4HC:
      {
         int sz = LZ4_decompress_safe((const char *)payload, (char *)out, (int)psize,
                                      (int)orig_size);
         if (sz >= 0)
         {
            *dec_size = (size_t)sz;
            return true;
         }
         hypredrv_ErrorMsgAdd("LZ4 decompression failed");
         return false;
      }
#endif
#ifdef HYPREDRV_USING_BLOSC
      case COMP_BLOSC:
      {
         blosc_init();
         int sz = blosc_decompress(payload, out, orig_size);
         blosc_destroy();
         if (sz > 0 || (sz == 0 && orig_size == 0))
         {
            *dec_size = (size_t)sz;
            return true;
         }
         hypredrv_ErrorMsgAdd("Blosc decompression failed");
         return false;
      }
#endif
      default:
         return false;
   }
#else
   (void)algo;
   return false;
#endif
}

static int
DecompressNone(const uint8_t *in, size_t isize, const DecompressSlice *slice,
               size_t *osize_ptr, void **output_ptr)
{
   if (slice && !SliceValid(slice, isize)) return 0;
   size_t size   = slice ? slice->size : isize;
   size_t offset = slice ? slice->offset : 0;
   if (size > HYPREDRV_MAX_DECOMPRESSED_BYTES)
      return COMP_FAIL(0, ERROR_INVALID_VAL, "Invalid or excessive none payload size");
   if (slice && !size) return 1;
   uint8_t *out = CopyBytes(in, offset, size);
   if (!out) return 0;
   *output_ptr = out;
   *osize_ptr  = size;
   return 1;
}

static int
DecompressOutput(comp_alg_t algo, const uint8_t *payload, size_t psize, size_t orig_size,
                 const DecompressSlice *slice, size_t *osize_ptr, void **output_ptr)
{
   if (slice && !slice->size) return 1;
   uint8_t *out =
      (uint8_t *)hypredrv_Malloc((orig_size) ? orig_size : 1, "decompressed buffer");
   if (!out) return 0;
   size_t dec_size = 0;
   bool   ok = CodecDecompressPayload(algo, payload, psize, out, orig_size, &dec_size);
   if (!ok || dec_size != orig_size)
   {
      free(out);
      if (!ok) hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      else
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "Decoded size mismatch: declared=%zu actual=%zu", orig_size,
                            dec_size);
      return 0;
   }
   if (slice)
   {
      uint8_t *sel = CopyBytes(out, slice->offset, slice->size);
      free(out);
      if (!sel) return 0;
      out      = sel;
      dec_size = slice->size;
   }
   *output_ptr = out;
   *osize_ptr  = dec_size;
   return 1;
}

static int
DecompressBuffer(comp_alg_t algo, size_t isize, const void *input, size_t *osize_ptr,
                 void **output_ptr, const DecompressSlice *slice)
{
   if (!CodecArgsValid(isize, input, osize_ptr, output_ptr, "hypredrv_decompress"))
      return 0;
   const uint8_t *in = (const uint8_t *)input;
   if (algo == COMP_NONE) return DecompressNone(in, isize, slice, osize_ptr, output_ptr);

   const size_t hdr = sizeof(uint64_t);
   if (isize < hdr)
      return COMP_FAIL(0, ERROR_INVALID_VAL, "Compressed buffer too small (%zu bytes)",
                       isize);
   uint64_t declared = 0;
   memcpy(&declared, in, hdr);
   if (declared > SIZE_MAX || declared > HYPREDRV_MAX_DECOMPRESSED_BYTES)
      return COMP_FAIL(0, ERROR_INVALID_VAL, "Invalid or excessive %s payload size",
                       hypredrv_compression_get_name(algo));
   size_t           orig_size = (size_t)declared;
   const CodecMeta *c         = CodecRequire(algo, "decompression");
   if (!c || (slice && !SliceValid(slice, orig_size))) return 0;
   const uint8_t *payload = in + hdr;
   size_t         psize   = isize - hdr;
   if (psize > c->max_in || orig_size > c->max_out)
      return COMP_FAIL(0, ERROR_INVALID_VAL, "Invalid or excessive %s payload size",
                       c->name);
#ifdef HYPREDRV_USING_BLOSC
   size_t bsize = 0;
   if (algo == COMP_BLOSC &&
       (blosc_cbuffer_validate(payload, psize, &bsize) != 0 || bsize != orig_size))
      return COMP_FAIL(0, ERROR_INVALID_VAL,
                       "Invalid Blosc payload or inconsistent decoded size");
#endif
   return DecompressOutput(algo, payload, psize, orig_size, slice, osize_ptr, output_ptr);
}

void
hypredrv_decompress(comp_alg_t algo, size_t isize, const void *input, size_t *osize_ptr,
                    void **output_ptr)
{
   DecompressBuffer(algo, isize, input, osize_ptr, output_ptr, NULL);
}

static int
SliceSourceReadMemory(void *ctx, uint64_t offset, void *buffer, size_t size)
{
   memcpy(buffer, (const uint8_t *)ctx + offset, size);
   return 1;
}

static HYPREDRV_MAYBE_UNUSED size_t
SliceStreamRefill(hypredrv_SliceStream *st, const hypredrv_SliceSource *src)
{
   size_t n = st->payload - st->in_fed;
   if (n > SLICE_STREAM_INPUT_SIZE) n = SLICE_STREAM_INPUT_SIZE;
   if (!n || !src->read_at(src->ctx, sizeof(uint64_t) + st->in_fed, st->input, n))
      return 0;
   st->in_fed += n;
   return n;
}

#ifdef HYPREDRV_USING_ZLIB
static size_t
SliceStreamStepZlib(hypredrv_SliceStream *st, const hypredrv_SliceSource *src,
                    uint8_t *dst, size_t avail)
{
   const uInt chunk = avail > UINT_MAX ? UINT_MAX : (uInt)avail;
   for (;;)
   {
      if (!st->u.zs.avail_in && st->in_fed < st->payload)
      {
         size_t got = SliceStreamRefill(st, src);
         if (!got) return 0;
         st->u.zs.next_in  = st->input;
         st->u.zs.avail_in = (uInt)got;
      }
      uInt in_before     = st->u.zs.avail_in;
      st->u.zs.next_out  = dst;
      st->u.zs.avail_out = chunk;
      int    ret         = inflate(&st->u.zs, Z_NO_FLUSH);
      size_t produced    = chunk - st->u.zs.avail_out;
      if (ret != Z_OK && ret != Z_STREAM_END && ret != Z_BUF_ERROR) return 0;
      if (produced || ret == Z_STREAM_END) return produced;
      if (!st->u.zs.avail_in && st->in_fed < st->payload) continue;
      if (st->u.zs.avail_in == in_before) return 0;
   }
}
#endif

#ifdef HYPREDRV_USING_ZSTD
static size_t
SliceStreamStepZstd(hypredrv_SliceStream *st, const hypredrv_SliceSource *src,
                    uint8_t *dst, size_t avail)
{
   for (;;)
   {
      if (st->u.zstd.zin.pos == st->u.zstd.zin.size && st->in_fed < st->payload)
      {
         size_t got = SliceStreamRefill(st, src);
         if (!got) return 0;
         st->u.zstd.zin = (ZSTD_inBuffer){st->input, got, 0};
      }
      size_t         pos_before = st->u.zstd.zin.pos;
      ZSTD_outBuffer o          = {dst, avail, 0};
      size_t         ret = ZSTD_decompressStream(st->u.zstd.dctx, &o, &st->u.zstd.zin);
      if (ZSTD_isError(ret)) return 0;
      if (o.pos) return o.pos;
      if (st->u.zstd.zin.pos == st->u.zstd.zin.size && st->in_fed < st->payload) continue;
      if (st->u.zstd.zin.pos == pos_before) return 0;
   }
}
#endif

static size_t
SliceStreamStep(hypredrv_SliceStream *st, const hypredrv_SliceSource *src, uint8_t *dst,
                size_t avail)
{
   (void)st;
   (void)src;
   (void)dst;
   (void)avail;
#ifdef HYPREDRV_USING_ZLIB
   if (st->algo == COMP_ZLIB) return SliceStreamStepZlib(st, src, dst, avail);
#endif
#ifdef HYPREDRV_USING_ZSTD
   if (st->algo == COMP_ZSTD) return SliceStreamStepZstd(st, src, dst, avail);
#endif
   return 0;
}

static void
SliceStreamEnd(hypredrv_SliceStream *st)
{
   if (!st->started) return;
#ifdef HYPREDRV_USING_ZLIB
   if (st->algo == COMP_ZLIB) inflateEnd(&st->u.zs);
#endif
#ifdef HYPREDRV_USING_ZSTD
   if (st->algo == COMP_ZSTD)
   {
      ZSTD_freeDCtx(st->u.zstd.dctx);
      st->u.zstd.dctx = NULL;
   }
#endif
   st->started = false;
   st->pos     = 0;
}

static bool
SliceStreamRestart(hypredrv_SliceStream *st)
{
   SliceStreamEnd(st);
   st->in_fed = 0;
#ifdef HYPREDRV_USING_ZLIB
   if (st->algo == COMP_ZLIB)
   {
      memset(&st->u.zs, 0, sizeof(st->u.zs));
      st->u.zs.next_in = st->input;
      st->started      = (bool)(inflateInit(&st->u.zs) == Z_OK);
   }
#endif
#ifdef HYPREDRV_USING_ZSTD
   if (st->algo == COMP_ZSTD)
   {
      st->u.zstd.dctx = ZSTD_createDCtx();
      st->u.zstd.zin  = (ZSTD_inBuffer){st->input, 0, 0};
      st->started     = (bool)(st->u.zstd.dctx != NULL);
   }
#endif
   return st->started;
}

hypredrv_SliceStream *
hypredrv_SliceStreamCreate(comp_alg_t algo, size_t isize, const hypredrv_SliceSource *src)
{
   if ((algo != COMP_ZLIB && algo != COMP_ZSTD) ||
       !CodecRequire(algo, "slice decompression"))
      return NULL;
   if (!src || !src->read_at || isize < sizeof(uint64_t))
      return COMP_FAIL(NULL, ERROR_INVALID_VAL,
                       "Invalid source or compressed size for slice decoder");
   uint64_t orig = 0;
   if (!src->read_at(src->ctx, 0, &orig, sizeof(orig)))
   {
      if (!hypredrv_ErrorCodeActive())
         hypredrv_ErrorFail(ERROR_UNKNOWN, "Unable to read slice decoder size header");
      return NULL;
   }
   if (orig > SIZE_MAX)
      return COMP_FAIL(NULL, ERROR_INVALID_VAL,
                       "Decoded size exceeds addressable slice offsets");

   hypredrv_SliceStream *st =
      (hypredrv_SliceStream *)hypredrv_Calloc(1, sizeof(*st), "slice decoder");
   if (!st) return NULL;
   st->algo      = algo;
   st->payload   = isize - sizeof(uint64_t);
   st->orig_size = (size_t)orig;
   st->input     = (uint8_t *)hypredrv_Malloc(
      SLICE_STREAM_INPUT_SIZE + SLICE_STREAM_WINDOW_SIZE, "slice decoder buffers");
   if (!st->input)
   {
      free(st);
      return NULL;
   }
   st->window = st->input + SLICE_STREAM_INPUT_SIZE;
   return st;
}

static void
SliceStreamDecode(hypredrv_SliceStream *st, const hypredrv_SliceSource *src,
                  size_t offset, size_t size, uint8_t *out)
{
   while (st->pos < offset + size)
   {
      bool     skip   = (bool)(st->pos < offset);
      size_t   avail  = (skip) ? offset - st->pos : offset + size - st->pos;
      uint8_t *target = (skip) ? st->window : out + (st->pos - offset);
      if (skip && avail > SLICE_STREAM_WINDOW_SIZE) avail = SLICE_STREAM_WINDOW_SIZE;
      size_t n = SliceStreamStep(st, src, target, avail);
      if (!n) break;
      st->pos += n;
   }
}

int
hypredrv_SliceStreamRead(hypredrv_SliceStream *st, const hypredrv_SliceSource *src,
                         size_t offset, size_t size, void **output)
{
   if (output) *output = NULL;
   if (!st || !src || !src->read_at || !output)
      return COMP_FAIL(0, ERROR_INVALID_VAL,
                       "Invalid arguments to hypredrv_SliceStreamRead");
   if (offset > st->orig_size || size > st->orig_size - offset ||
       size > HYPREDRV_MAX_DECOMPRESSED_BYTES)
      return COMP_FAIL(0, ERROR_INVALID_VAL,
                       "Requested slice [%zu, +%zu) exceeds decoded bounds (%zu bytes) "
                       "or allocation limit",
                       offset, size, st->orig_size);
   if (!size) return 1;

   uint8_t *out = (uint8_t *)hypredrv_Malloc(size, "slice buffer");
   if (!out) return 0;
   if ((!st->started || offset < st->pos) && !SliceStreamRestart(st))
   {
      free(out);
      return COMP_FAIL(0, ERROR_UNKNOWN, "%s decoder initialization failed",
                       hypredrv_compression_get_name(st->algo));
   }
   SliceStreamDecode(st, src, offset, size, out);
   if (st->pos < offset + size)
   {
      free(out);
      SliceStreamEnd(st);
      return COMP_FAIL(0, ERROR_UNKNOWN, "%s decompression of slice failed",
                       hypredrv_compression_get_name(st->algo));
   }
   *output = out;
   return 1;
}

void
hypredrv_SliceStreamDestroy(hypredrv_SliceStream **st_ptr)
{
   if (!st_ptr || !*st_ptr) return;
   SliceStreamEnd(*st_ptr);
   free((*st_ptr)->input);
   free(*st_ptr);
   *st_ptr = NULL;
}

int
hypredrv_decompress_slice(comp_alg_t algo, size_t isize, const void *input, size_t offset,
                          size_t size, void **output)
{
   if (algo == COMP_ZLIB || algo == COMP_ZSTD)
   {
      if (output) *output = NULL;
      if (!output || (!input && isize > 0))
         return COMP_FAIL(0, ERROR_INVALID_VAL,
                          "Invalid arguments to hypredrv_decompress_slice");
      hypredrv_SliceSource  src    = {SliceSourceReadMemory, (void *)(uintptr_t)input};
      hypredrv_SliceStream *stream = hypredrv_SliceStreamCreate(algo, isize, &src);
      if (!stream) return 0;
      int ok = hypredrv_SliceStreamRead(stream, &src, offset, size, output);
      hypredrv_SliceStreamDestroy(&stream);
      return ok;
   }
   const DecompressSlice slice        = {offset, size};
   size_t                decoded_size = 0;
   return DecompressBuffer(algo, isize, input, &decoded_size, output, &slice);
}
