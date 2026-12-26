/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <stdlib.h>
#include <string.h>

#include "HYPREDRV_config.h"
#include "internal/comp.h"
#include "internal/error.h"
#include "test_helpers.h"

static const comp_alg_t available_codecs[] = {
   COMP_NONE,
#ifdef HYPREDRV_USING_ZLIB
   COMP_ZLIB,
#endif
#ifdef HYPREDRV_USING_ZSTD
   COMP_ZSTD,
#endif
#ifdef HYPREDRV_USING_LZ4
   COMP_LZ4,   COMP_LZ4HC,
#endif
#ifdef HYPREDRV_USING_BLOSC
   COMP_BLOSC,
#endif
};

static void
test_comp_metadata_and_missing_codecs(void)
{
   ASSERT_STREQ(hypredrv_compression_get_name((comp_alg_t)999), "unknown");
   ASSERT_STREQ(hypredrv_compression_get_extension((comp_alg_t)999), ".bin");
   ASSERT_STREQ(hypredrv_compression_get_name(COMP_NONE), "none");
   ASSERT_STREQ(hypredrv_compression_get_extension(COMP_NONE), ".bin");
   ASSERT_STREQ(hypredrv_compression_get_name(COMP_ZLIB), "zlib");
   ASSERT_STREQ(hypredrv_compression_get_extension(COMP_ZLIB), ".zlib.bin");
   ASSERT_STREQ(hypredrv_compression_get_name(COMP_ZSTD), "zstd");
   ASSERT_STREQ(hypredrv_compression_get_extension(COMP_ZSTD), ".zst.bin");
#ifdef HYPREDRV_USING_LZ4
   ASSERT_STREQ(hypredrv_compression_get_name(COMP_LZ4), "lz4");
   ASSERT_STREQ(hypredrv_compression_get_extension(COMP_LZ4), ".lz4.bin");
   ASSERT_STREQ(hypredrv_compression_get_name(COMP_LZ4HC), "lz4hc");
   ASSERT_STREQ(hypredrv_compression_get_extension(COMP_LZ4HC), ".lz4hc.bin");
#else
   ASSERT_STREQ(hypredrv_compression_get_name(COMP_LZ4), "unknown");
   ASSERT_STREQ(hypredrv_compression_get_extension(COMP_LZ4), ".bin");
   ASSERT_STREQ(hypredrv_compression_get_name(COMP_LZ4HC), "unknown");
   ASSERT_STREQ(hypredrv_compression_get_extension(COMP_LZ4HC), ".bin");
#endif
#ifdef HYPREDRV_USING_BLOSC
   ASSERT_STREQ(hypredrv_compression_get_name(COMP_BLOSC), "blosc");
   ASSERT_STREQ(hypredrv_compression_get_extension(COMP_BLOSC), ".blosc.bin");
#else
   ASSERT_STREQ(hypredrv_compression_get_name(COMP_BLOSC), "unknown");
   ASSERT_STREQ(hypredrv_compression_get_extension(COMP_BLOSC), ".bin");
#endif

   /* Unknown algorithm */
   unsigned char buf[32] = {0};
   void         *out     = NULL;
   size_t        sz      = 0;
   hypredrv_ErrorStateReset();
   hypredrv_compress((comp_alg_t)88, 4, buf, &sz, &out, -1);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_UNKNOWN) != 0);
   free(out);
   out = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_decompress((comp_alg_t)88, 16, buf, &sz, &out);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_UNKNOWN) != 0);
   free(out);
   out = NULL;

   /* Optional codecs compiled out must report ERROR_MISSING_LIB */
#if !defined(HYPREDRV_USING_LZ4)
   const comp_alg_t missing_lz4[] = {COMP_LZ4, COMP_LZ4HC};
   for (size_t i = 0; i < 2; i++)
   {
      hypredrv_ErrorStateReset();
      hypredrv_compress(missing_lz4[i], 8, buf, &sz, &out, -1);
      ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_MISSING_LIB) != 0);
      free(out);
      out = NULL;
   }
   hypredrv_ErrorStateReset();
   hypredrv_decompress(COMP_LZ4, 8, buf, &sz, &out);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_MISSING_LIB) != 0);
   free(out);
   out = NULL;
#endif
#if !defined(HYPREDRV_USING_BLOSC)
   hypredrv_ErrorStateReset();
   hypredrv_compress(COMP_BLOSC, 8, buf, &sz, &out, -1);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_MISSING_LIB) != 0);
   free(out);
   out = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_decompress(COMP_BLOSC, 8, buf, &sz, &out);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_MISSING_LIB) != 0);
   free(out);
#endif
   hypredrv_ErrorStateReset();
}

static void
test_comp_roundtrips_unaligned_and_empty(void)
{
   const size_t   nbytes = 1024;
   unsigned char *input  = (unsigned char *)malloc(nbytes);
   ASSERT_NOT_NULL(input);
   for (size_t i = 0; i < nbytes; i++) input[i] = (unsigned char)(i % 251);

   for (size_t c = 0; c < sizeof(available_codecs) / sizeof(available_codecs[0]); c++)
   {
      comp_alg_t algo = available_codecs[c];
      void      *blob = NULL, *decoded = NULL;
      size_t     blob_sz = 0, dec_sz = 0;

      /* Standard roundtrip */
      hypredrv_ErrorStateReset();
      hypredrv_compress(algo, nbytes, input, &blob_sz, &blob, -1);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(blob);
      ASSERT_TRUE(blob_sz > 0);

      /* Unaligned input buffer roundtrip */
      unsigned char *unaligned = (unsigned char *)malloc(blob_sz + 1);
      ASSERT_NOT_NULL(unaligned);
      memcpy(unaligned + 1, blob, blob_sz);
      hypredrv_decompress(algo, blob_sz, unaligned + 1, &dec_sz, &decoded);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_EQ_SIZE(dec_sz, nbytes);
      ASSERT_EQ(memcmp(input, decoded, nbytes), 0);
      free(decoded);
      free(unaligned);
      free(blob);

      /* Empty payload roundtrip */
      blob    = NULL;
      decoded = NULL;
      blob_sz = 0;
      dec_sz  = 1;
      hypredrv_ErrorStateReset();
      hypredrv_compress(algo, 0, NULL, &blob_sz, &blob, -1);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(blob);
      hypredrv_decompress(algo, blob_sz, blob, &dec_sz, &decoded);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(decoded);
      ASSERT_EQ_SIZE(dec_sz, 0);
      free(decoded);
      free(blob);
   }

   /* COMP_NONE zero-size NULL decompress directly */
   void  *out = NULL;
   size_t sz  = 0;
   hypredrv_ErrorStateReset();
   hypredrv_decompress(COMP_NONE, 0, NULL, &sz, &out);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(out);
   ASSERT_EQ_SIZE(sz, 0);
   free(out);

#ifdef HYPREDRV_USING_ZSTD
   const int zstd_levels[] = {0, 99};
   for (size_t i = 0; i < 2; i++)
   {
      void  *zblob = NULL;
      size_t zsz   = 0;
      hypredrv_ErrorStateReset();
      hypredrv_compress(COMP_ZSTD, 32, input, &zsz, &zblob, zstd_levels[i]);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      free(zblob);
   }
#endif
   free(input);
}

static void
test_comp_invalid_and_corrupt_inputs(void)
{
   size_t sz  = 99;
   char   buf = 0;
   void  *out = &buf;

   /* Invalid arguments */
   hypredrv_ErrorStateReset();
   hypredrv_compress(COMP_ZLIB, 10, NULL, &sz, &out, -1);
   ASSERT_EQ_SIZE(sz, 0);
   ASSERT_NULL(out);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   sz  = 99;
   out = &buf;
   hypredrv_ErrorStateReset();
   hypredrv_decompress(COMP_ZSTD, 0, NULL, &sz, &out);
   ASSERT_EQ_SIZE(sz, 0);
   ASSERT_NULL(out);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

   hypredrv_ErrorStateReset();
   hypredrv_decompress(COMP_ZSTD, 1, NULL, &sz, &out);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_compress(COMP_NONE, 1, &buf, NULL, &out, -1);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_compress(COMP_NONE, 1, &buf, &sz, NULL, -1);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_decompress(COMP_NONE, 1, &buf, NULL, &out);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
   hypredrv_decompress(COMP_NONE, 1, &buf, &sz, NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());

#ifdef HYPREDRV_USING_ZLIB
   char tiny[4] = {0};
   hypredrv_ErrorStateReset();
   hypredrv_decompress(COMP_ZLIB, 4, tiny, &sz, &out);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
#endif

   /* Corrupt payload, forged declared size, and unrepresentable sizes across codecs */
   unsigned char sample[37];
   for (size_t i = 0; i < sizeof(sample); i++) sample[i] = (unsigned char)(i + 1);
   unsigned char corrupt[64];
   uint64_t      orig = 8;
   memcpy(corrupt, &orig, sizeof(orig));
   memset(corrupt + sizeof(orig), 0xFF, sizeof(corrupt) - sizeof(orig));
   const uint64_t bad_sizes[] = {sizeof(sample) + 1, sizeof(sample) - 1, 0};
   uint64_t       oversized   = UINT64_MAX;

   for (size_t c = 1; c < sizeof(available_codecs) / sizeof(available_codecs[0]); c++)
   {
      comp_alg_t algo = available_codecs[c];
      out             = NULL;
      sz              = 0;
      hypredrv_ErrorStateReset();
      hypredrv_decompress(algo, sizeof(corrupt), corrupt, &sz, &out);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      free(out);

      void  *blob    = NULL;
      size_t blob_sz = 0;
      hypredrv_ErrorStateReset();
      hypredrv_compress(algo, sizeof(sample), sample, &blob_sz, &blob, -1);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      for (size_t i = 0; i < sizeof(bad_sizes) / sizeof(bad_sizes[0]); i++)
      {
         memcpy(blob, &bad_sizes[i], sizeof(bad_sizes[i]));
         out = NULL;
         sz  = 0;
         hypredrv_ErrorStateReset();
         hypredrv_decompress(algo, blob_sz, blob, &sz, &out);
         ASSERT_TRUE(hypredrv_ErrorCodeActive());
         ASSERT_NULL(out);
         ASSERT_EQ_SIZE(sz, 0);
      }
      free(blob);

      out = NULL;
      sz  = 0;
      hypredrv_ErrorStateReset();
      hypredrv_compress(algo, SIZE_MAX, &buf, &sz, &out, -1);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      ASSERT_NULL(out);
      hypredrv_ErrorStateReset();
      hypredrv_decompress(algo, sizeof(oversized), &oversized, &sz, &out);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      ASSERT_NULL(out);
   }

#ifdef HYPREDRV_USING_BLOSC
   void  *bblob    = NULL;
   size_t bblob_sz = 0;
   hypredrv_ErrorStateReset();
   hypredrv_compress(COMP_BLOSC, sizeof(sample), sample, &bblob_sz, &bblob, -1);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   for (size_t n = sizeof(uint64_t); n < bblob_sz; n++)
   {
      out = NULL;
      sz  = 0;
      hypredrv_ErrorStateReset();
      hypredrv_decompress(COMP_BLOSC, n, bblob, &sz, &out);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(out);
   }
   free(bblob);
#endif
   hypredrv_ErrorStateReset();
}

static void
run_slice_checks(comp_alg_t algo)
{
   const size_t   nbytes      = (size_t)1 << 20;
   unsigned char *input       = (unsigned char *)malloc(nbytes);
   void          *blob        = NULL;
   size_t         blob_size   = 0;
   const size_t   ranges[][2] = {
      {0, 1000}, {131000, 2000}, {300000, 400000}, {nbytes - 10, 10}, {nbytes, 0},
   };

   ASSERT_NOT_NULL(input);
   for (size_t i = 0; i < nbytes; i++)
   {
      input[i] = (unsigned char)((i * 2654435761u) >> 24);
   }

   hypredrv_ErrorCodeResetAll();
   if (algo == COMP_NONE)
   {
      blob      = input;
      blob_size = nbytes;
   }
   else
   {
      hypredrv_compress(algo, nbytes, input, &blob_size, &blob, -1);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
   }

   for (size_t r = 0; r < sizeof(ranges) / sizeof(ranges[0]); r++)
   {
      void *slice = NULL;
      ASSERT_EQ(hypredrv_decompress_slice(algo, blob_size, blob, ranges[r][0],
                                          ranges[r][1], &slice),
                1);
      if (ranges[r][1] == 0)
      {
         ASSERT_NULL(slice);
         continue;
      }
      ASSERT_NOT_NULL(slice);
      ASSERT_EQ(memcmp(slice, input + ranges[r][0], ranges[r][1]), 0);
      free(slice);
   }

   void *slice = NULL;
   ASSERT_EQ(hypredrv_decompress_slice(algo, blob_size, blob, nbytes - 5, 10, &slice), 0);
   ASSERT_NULL(slice);
   hypredrv_ErrorStateReset();

   if (blob != input) free(blob);
   free(input);
}

static void
test_comp_decompress_slice(void)
{
   for (size_t c = 0; c < sizeof(available_codecs) / sizeof(available_codecs[0]); c++)
   {
      run_slice_checks(available_codecs[c]);
   }
}

static void
test_comp_slice_invalid_arguments(void)
{
   unsigned char byte   = 0;
   uint64_t      header = 0;
   void         *output = &byte;
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(hypredrv_decompress_slice(COMP_NONE, 1, NULL, 0, 1, &output), 0);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_NULL(output);
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(hypredrv_decompress_slice(COMP_NONE, 1, &byte, 0, 1, NULL), 0);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(hypredrv_decompress_slice(COMP_NONE, SIZE_MAX, &byte, 1, SIZE_MAX, &output),
             0);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_NULL(output);
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(
      hypredrv_decompress_slice((comp_alg_t)88, sizeof(header), &header, 0, 0, &output),
      0);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_UNKNOWN);
   ASSERT_NULL(output);

   unsigned char malformed[16] = {0};
   uint64_t      declared      = 37;
   memcpy(malformed, &declared, sizeof(declared));
   for (size_t c = 1; c < sizeof(available_codecs) / sizeof(available_codecs[0]); c++)
   {
      hypredrv_ErrorCodeResetAll();
      ASSERT_EQ(hypredrv_decompress_slice(available_codecs[c], sizeof(malformed),
                                          malformed, (size_t)declared, 1, &output),
                0);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      ASSERT_NULL(output);
   }
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(hypredrv_SliceStreamRead(NULL, NULL, 0, 0, &output), 0);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   ASSERT_NULL(output);
   hypredrv_ErrorCodeResetAll();
   ASSERT_EQ(hypredrv_decompress_slice(COMP_NONE, 1, &byte, 1, 0, &output), 1);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(output);
}

typedef struct
{
   const unsigned char *data;
   uint64_t             limit;
} ShortSource;

static int
ShortSourceRead(void *ctx, uint64_t offset, void *buffer, size_t size)
{
   const ShortSource *src = (const ShortSource *)ctx;
   if (offset > src->limit || size > src->limit - offset) return 0;
   memcpy(buffer, src->data + offset, size);
   return 1;
}

static HYPREDRV_MAYBE_UNUSED void
run_slice_stream_checks(comp_alg_t algo)
{
   const size_t   nbytes      = (size_t)1 << 20;
   unsigned char *input       = (unsigned char *)malloc(nbytes);
   void          *blob        = NULL;
   size_t         blob_size   = 0;
   const size_t   ranges[][2] = {
      {1000, 5000}, {200000, 300000}, {900000, 1000}, {50, 100}, {500000, 10},
   };

   ASSERT_NOT_NULL(input);
   uint32_t state = 2463534242u;
   for (size_t i = 0; i < nbytes; i++)
   {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      input[i] = (unsigned char)(state >> 24);
   }
   hypredrv_ErrorCodeResetAll();
   hypredrv_compress(algo, nbytes, input, &blob_size, &blob, -1);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   ShortSource           memory = {blob, blob_size};
   hypredrv_SliceSource  src    = {ShortSourceRead, &memory};
   hypredrv_SliceStream *st     = hypredrv_SliceStreamCreate(algo, blob_size, &src);
   ASSERT_NOT_NULL(st);

   for (size_t r = 0; r < sizeof(ranges) / sizeof(ranges[0]); r++)
   {
      void *slice = NULL;
      ASSERT_EQ(hypredrv_SliceStreamRead(st, &src, ranges[r][0], ranges[r][1], &slice),
                1);
      ASSERT_NOT_NULL(slice);
      ASSERT_EQ(memcmp(slice, input + ranges[r][0], ranges[r][1]), 0);
      free(slice);
   }

   void *slice = NULL;
   ASSERT_EQ(hypredrv_SliceStreamRead(st, &src, nbytes, 1, &slice), 0);
   ASSERT_NULL(slice);
   hypredrv_ErrorStateReset();
   hypredrv_SliceStreamDestroy(&st);
   ASSERT_NULL(st);

   ShortSource          short_ctx = {blob, 1u << 16};
   hypredrv_SliceSource failing   = {ShortSourceRead, &short_ctx};
   st                             = hypredrv_SliceStreamCreate(algo, blob_size, &failing);
   ASSERT_NOT_NULL(st);
   ASSERT_EQ(hypredrv_SliceStreamRead(st, &failing, nbytes - 1000, 1000, &slice), 0);
   ASSERT_NULL(slice);
   hypredrv_ErrorStateReset();
   hypredrv_SliceStreamDestroy(&st);

   ASSERT_NULL(hypredrv_SliceStreamCreate(COMP_NONE, nbytes, &src));
   short_ctx.limit = sizeof(uint64_t) - 1;
   ASSERT_NULL(hypredrv_SliceStreamCreate(algo, blob_size, &failing));
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorCodeResetAll();
   short_ctx.limit = blob_size;
   st              = hypredrv_SliceStreamCreate(algo, blob_size, &failing);
   ASSERT_NOT_NULL(st);
   hypredrv_SliceSource no_reader = {NULL, &short_ctx};
   const struct
   {
      const hypredrv_SliceSource *src;
      size_t                      offset, size;
      void                      **out;
   } bad_reads[] = {{NULL, 0, 1, &slice},
                    {&no_reader, 0, 1, &slice},
                    {&failing, 0, 1, NULL},
                    {&failing, nbytes + 1, 0, &slice},
                    {&failing, 1, nbytes, &slice}};
   for (size_t i = 0; i < sizeof(bad_reads) / sizeof(bad_reads[0]); i++)
   {
      hypredrv_ErrorCodeResetAll();
      ASSERT_EQ(hypredrv_SliceStreamRead(st, bad_reads[i].src, bad_reads[i].offset,
                                         bad_reads[i].size, bad_reads[i].out),
                0);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      ASSERT_NULL(slice);
   }
   hypredrv_SliceStreamDestroy(&st);
   hypredrv_SliceStreamDestroy(&st);
   hypredrv_SliceStreamDestroy(NULL);
   hypredrv_ErrorCodeResetAll();
   ASSERT_NULL(hypredrv_SliceStreamCreate(algo, blob_size, &no_reader));
   ASSERT_NULL(hypredrv_SliceStreamCreate(algo, sizeof(uint64_t) - 1, &failing));

   /* A stream that ends before, or is corrupt within, its declared size. */
   uint64_t       declared = 0;
   unsigned char *bytes    = (unsigned char *)blob;
   memcpy(&declared, blob, sizeof(declared));
   declared += 100;
   memcpy(blob, &declared, sizeof(declared));
   for (int corrupt = 0; corrupt < 2; corrupt++)
   {
      if (corrupt) memset(bytes + sizeof(declared), 0xff, 4096);
      hypredrv_ErrorCodeResetAll();
      st = hypredrv_SliceStreamCreate(algo, blob_size, &failing);
      ASSERT_NOT_NULL(st);
      ASSERT_EQ(hypredrv_SliceStreamRead(st, &failing, nbytes, 100, &slice), 0);
      ASSERT_NULL(slice);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_SliceStreamDestroy(&st);
   }
   hypredrv_ErrorCodeResetAll();
   ASSERT_NULL(hypredrv_SliceStreamCreate(algo, blob_size, NULL));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorCodeResetAll();
   free(blob);
   free(input);
}

static void
test_comp_slice_stream_zero_output_steps(void)
{
   const size_t   nbytes = 4096;
   unsigned char *input  = (unsigned char *)malloc(nbytes);
   ASSERT_NOT_NULL(input);
   for (size_t i = 0; i < nbytes; i++)
      input[i] = (unsigned char)((i * 37u + 13u) & 0xffu);

#ifdef HYPREDRV_USING_ZLIB
   {
      void  *blob      = NULL;
      size_t blob_size = 0;
      hypredrv_ErrorCodeResetAll();
      hypredrv_compress(COMP_ZLIB, nbytes, input, &blob_size, &blob, -1);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE(blob_size > sizeof(uint64_t) + 2);

      /* Insert a valid 5-byte non-final empty stored deflate block right after
       * the 2-byte zlib header so inflate() can consume input without emitting
       * output on an intermediate step. */
      static const unsigned char empty_stored[5] = {0x00, 0x00, 0x00, 0xff, 0xff};
      size_t                     patched_size    = blob_size + sizeof(empty_stored);
      unsigned char             *patched         = (unsigned char *)malloc(patched_size);
      ASSERT_NOT_NULL(patched);
      memcpy(patched, blob, sizeof(uint64_t) + 2);
      memcpy(patched + sizeof(uint64_t) + 2, empty_stored, sizeof(empty_stored));
      memcpy(patched + sizeof(uint64_t) + 2 + sizeof(empty_stored),
             (const unsigned char *)blob + sizeof(uint64_t) + 2,
             blob_size - (sizeof(uint64_t) + 2));

      ShortSource           mem = {patched, patched_size};
      hypredrv_SliceSource  src = {ShortSourceRead, &mem};
      hypredrv_SliceStream *st =
         hypredrv_SliceStreamCreate(COMP_ZLIB, patched_size, &src);
      void *slice = NULL;
      ASSERT_NOT_NULL(st);
      ASSERT_EQ(hypredrv_SliceStreamRead(st, &src, 512, 1024, &slice), 1);
      ASSERT_NOT_NULL(slice);
      ASSERT_EQ(memcmp(slice, input + 512, 1024), 0);
      free(slice);
      hypredrv_SliceStreamDestroy(&st);
      free(patched);
      free(blob);
   }
#endif

#ifdef HYPREDRV_USING_ZSTD
   {
      void  *blob      = NULL;
      size_t blob_size = 0;
      hypredrv_ErrorCodeResetAll();
      hypredrv_compress(COMP_ZSTD, nbytes, input, &blob_size, &blob, -1);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_TRUE(blob_size > sizeof(uint64_t));

      /* Prepend a valid 12-byte Zstd skippable frame so ZSTD_decompressStream()
       * returns 0 output bytes while still holding the real compressed frame in
       * its input buffer. */
      static const unsigned char skippable[12] = {0x50, 0x2a, 0x4d, 0x18, 0x04, 0x00,
                                                  0x00, 0x00, 0xde, 0xad, 0xbe, 0xef};
      size_t                     patched_size  = blob_size + sizeof(skippable);
      unsigned char             *patched       = (unsigned char *)malloc(patched_size);
      ASSERT_NOT_NULL(patched);
      memcpy(patched, blob, sizeof(uint64_t));
      memcpy(patched + sizeof(uint64_t), skippable, sizeof(skippable));
      memcpy(patched + sizeof(uint64_t) + sizeof(skippable),
             (const unsigned char *)blob + sizeof(uint64_t),
             blob_size - sizeof(uint64_t));

      ShortSource           mem = {patched, patched_size};
      hypredrv_SliceSource  src = {ShortSourceRead, &mem};
      hypredrv_SliceStream *st =
         hypredrv_SliceStreamCreate(COMP_ZSTD, patched_size, &src);
      void *slice = NULL;
      ASSERT_NOT_NULL(st);
      ASSERT_EQ(hypredrv_SliceStreamRead(st, &src, 512, 1024, &slice), 1);
      ASSERT_NOT_NULL(slice);
      ASSERT_EQ(memcmp(slice, input + 512, 1024), 0);
      free(slice);
      hypredrv_SliceStreamDestroy(&st);
      free(patched);
      free(blob);
   }
#endif

   free(input);
}

static void
test_comp_slice_stream(void)
{
#ifdef HYPREDRV_USING_ZLIB
   run_slice_stream_checks(COMP_ZLIB);
#endif
#ifdef HYPREDRV_USING_ZSTD
   run_slice_stream_checks(COMP_ZSTD);
#endif
}

int
main(void)
{
   RUN_TEST(test_comp_metadata_and_missing_codecs);
   RUN_TEST(test_comp_roundtrips_unaligned_and_empty);
   RUN_TEST(test_comp_invalid_and_corrupt_inputs);
   RUN_TEST(test_comp_decompress_slice);
   RUN_TEST(test_comp_slice_invalid_arguments);
   RUN_TEST(test_comp_slice_stream);
   RUN_TEST(test_comp_slice_stream_zero_output_steps);
   return 0;
}
