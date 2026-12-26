/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/containers.h"
#include <limits.h>
#include <stdarg.h>
#include "internal/error.h"
#include "internal/utils.h"

static const char k_array_delims[] = "[], \t\r\n";

uint32_t
hypredrv_IntArrayWriteAsciiByRank(MPI_Comm comm, const IntArray *ia, const char *filename)
{
   if (!ia || (ia->size > 0 && !ia->data)) return ERROR_NONE;
   int  myid = 0;
   char fname[MAX_FILENAME_LENGTH];
   MPI_Comm_rank(comm, &myid);
   int n = snprintf(fname, sizeof(fname), "%s.%05d", filename, myid);
   if (n < 0 || (size_t)n >= sizeof(fname))
      return hypredrv_ErrorFail(ERROR_INVALID_VAL, "Dofmap output filename is too long");

   FILE *fp = hypredrv_FopenCreateRestricted(fname, 0, 0);
   if (!fp)
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_NOT_FOUND);
      hypredrv_ErrorMsgAddInvalidFilename(fname);
      return ERROR_FILE_NOT_FOUND;
   }
   fprintf(fp, "%zu\n", ia->size);
   for (size_t i = 0; i < ia->size; i++) fprintf(fp, "%d\n", ia->data[i]);
   bool ok = (bool)(!ferror(fp));
   ok      = (bool)(fclose(fp) == 0 && ok);
   return ok ? ERROR_NONE
             : hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY,
                                  "Could not write dofmap file: %s", fname);
}

#define DEFINE_ARRAY_CREATE(Name, Elem)                                                \
   Name *hypredrv_##Name##Create(size_t size)                                          \
   {                                                                                   \
      Elem *data = (size > SIZE_MAX / sizeof(Elem))                                    \
                      ? (hypredrv_AllocationFailure("Memory allocation failed"), NULL) \
                      : (Elem *)hypredrv_Calloc(size, sizeof(Elem), #Name " values");  \
      Name *arr  = data ? (Name *)hypredrv_Calloc(1, sizeof(*arr), #Name) : NULL;      \
      if (!arr)                                                                        \
      {                                                                                \
         free(data);                                                                   \
         return NULL;                                                                  \
      }                                                                                \
      arr->data = data;                                                                \
      arr->size = size;                                                                \
      return arr;                                                                      \
   }

DEFINE_ARRAY_CREATE(IntArray, int)
DEFINE_ARRAY_CREATE(DoubleArray, double)
#undef DEFINE_ARRAY_CREATE

void
hypredrv_IntArrayDestroy(IntArray **ptr)
{
   IntArray *arr = *ptr;
   if (!arr) return;
   free(arr->data);
   free(arr->unique_data);
   free(arr->g_unique_data);
   free(arr);
   *ptr = NULL;
}

void
hypredrv_DoubleArrayDestroy(DoubleArray **ptr)
{
   DoubleArray *arr = *ptr;
   if (!arr) return;
   free(arr->data);
   free(arr);
   *ptr = NULL;
}

static bool
NextArrayToken(const char **cursor, const char **tok, size_t *len)
{
   const char *p = *cursor + strspn(*cursor, k_array_delims);
   if (!*p)
   {
      *cursor = p;
      return false;
   }
   size_t n = strcspn(p, k_array_delims);
   *tok     = p;
   *len     = n;
   *cursor  = p + n;
   return true;
}

static size_t
CountArrayTokens(const char *s)
{
   size_t      count = 0, len = 0;
   const char *p = s, *tok = NULL;
   while (NextArrayToken(&p, &tok, &len)) count++;
   return count;
}

static bool
ParseArrayTokens(const char *s, int *ints, double *dbls)
{
   const char *p = s, *tok = NULL;
   size_t      len = 0, idx = 0;
   char        buf[128] = {0};
   while (NextArrayToken(&p, &tok, &len))
   {
      char *heap =
         len >= sizeof(buf) ? (char *)hypredrv_Malloc(len + 1, "array token") : NULL;
      if (len >= sizeof(buf) && !heap) return false;
      char *dst = heap ? heap : buf;
      memcpy(dst, tok, len);
      dst[len] = '\0';
      bool ok  = false;
      if (ints) ok = hypredrv_ParseInt(dst, &ints[idx++]);
      else ok = hypredrv_ParseDouble(dst, &dbls[idx++]);
      if (!ok)
         hypredrv_ErrorFail(ERROR_INVALID_VAL, "Invalid %s array entry '%s'",
                            ints ? "integer" : "floating-point", dst);
      free(heap);
      if (!ok) return false;
   }
   return true;
}

void
hypredrv_StrToIntArray(const char *string, IntArray **out_ptr)
{
   *out_ptr = NULL;
   if (!string)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      return;
   }
   IntArray *arr = hypredrv_IntArrayCreate(CountArrayTokens(string));
   if (arr && !ParseArrayTokens(string, arr->data, NULL)) hypredrv_IntArrayDestroy(&arr);
   *out_ptr = arr;
}

void
hypredrv_StrToDoubleArray(const char *string, DoubleArray **out_ptr)
{
   *out_ptr = NULL;
   if (!string)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      return;
   }
   DoubleArray *arr = hypredrv_DoubleArrayCreate(CountArrayTokens(string));
   if (arr && !ParseArrayTokens(string, NULL, arr->data))
      hypredrv_DoubleArrayDestroy(&arr);
   *out_ptr = arr;
}

void
hypredrv_StrToStackIntArray(const char *string, StackIntArray *out)
{
   if (!string)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      return;
   }
   size_t count = CountArrayTokens(string);
   if (count > MAX_STACK_ARRAY_LENGTH)
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Integer array exceeds %d entries",
                         MAX_STACK_ARRAY_LENGTH);
      return;
   }
   StackIntArray parsed = STACK_INTARRAY_CREATE();
   if (ParseArrayTokens(string, parsed.data, NULL))
   {
      parsed.size = count;
      *out        = parsed;
   }
}

static size_t
IntArrayCompact(int *data, size_t size)
{
   if (!size) return 0;
   size_t count = 0;
   int    lo = data[0], hi = data[0];
   for (size_t i = 1; i < size; i++)
   {
      if (data[i] < lo) lo = data[i];
      if (data[i] > hi) hi = data[i];
   }
   uint64_t       range = (uint64_t)((int64_t)hi - lo) + 1u;
   unsigned char *seen  = (range <= size && range <= ((size_t)1 << 20))
                             ? (unsigned char *)calloc((size_t)range, 1)
                             : NULL;
   if (seen)
   {
      for (size_t i = 0; i < size; i++) seen[(size_t)((int64_t)data[i] - lo)] = 1;
      for (size_t v = 0; v < range; v++)
         if (seen[v]) data[count++] = (int)((int64_t)lo + (int64_t)v);
      free(seen);
      return count;
   }
   qsort(data, size, sizeof(int), hypredrv_IntCompare);
   for (size_t i = 0; i < size; i++)
      if (!count || data[i] != data[count - 1]) data[count++] = data[i];
   return count;
}

static IntArray *
IntArrayAllocCollective(MPI_Comm comm, size_t size)
{
   IntArray *arr = hypredrv_IntArrayCreate(size);
   if (hypredrv_CommStatusSync(comm, arr ? ERROR_NONE : ERROR_ALLOCATION, NULL))
      hypredrv_IntArrayDestroy(&arr);
   return arr;
}

static uint32_t
IntArrayRootAllocGathered(int nprocs, const int *counts, int *displs, int *total_out,
                          int **gathered_out)
{
   int total = 0;
   for (int i = 0; i < nprocs; i++)
   {
      if (counts[i] > INT_MAX - total) return ERROR_OUT_OF_BOUNDS;
      displs[i] = total;
      total += counts[i];
   }
   *total_out    = total;
   *gathered_out = ((size_t)total <= SIZE_MAX / sizeof(int))
                      ? (int *)malloc((size_t)(total ? total : 1) * sizeof(int))
                      : NULL;
   return *gathered_out ? ERROR_NONE : ERROR_ALLOCATION;
}

static bool
IntArrayUnique(MPI_Comm comm, IntArray *array)
{
   int  rank = 0, nprocs = 0, global_count = 0, total = 0;
   int *counts = NULL, *displs = NULL, *gathered = NULL;
   int *scratch = (int *)hypredrv_Calloc(array->size, sizeof(int), "local dof labels");
   bool ok      = false;
   uint32_t err = ERROR_NONE;

   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &nprocs);
   if (hypredrv_CommStatusSync(comm, scratch ? ERROR_NONE : ERROR_ALLOCATION, NULL))
      goto cleanup;

   memcpy(scratch, array->data, array->size * sizeof(int));
   array->unique_size = IntArrayCompact(scratch, array->size);
   array->unique_data =
      (int *)malloc((array->unique_size ? array->unique_size : 1) * sizeof(int));
   if (rank == 0)
   {
      counts = (int *)malloc(2u * (size_t)nprocs * sizeof(int));
      displs = counts ? counts + nprocs : NULL;
   }
   if (!array->unique_data || (rank == 0 && !counts)) err = ERROR_ALLOCATION;
   else if (array->unique_size > INT_MAX) err = ERROR_OUT_OF_BOUNDS;
   if (hypredrv_CommStatusSync(comm, err, NULL)) goto cleanup;

   memcpy(array->unique_data, scratch, array->unique_size * sizeof(int));
   free(scratch);
   scratch = NULL;

   int local_count = (int)array->unique_size;
   MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, 0, comm);
   if (rank == 0)
      err = IntArrayRootAllocGathered(nprocs, counts, displs, &total, &gathered);
   if (hypredrv_CommStatusSync(comm, err, NULL)) goto cleanup;

   MPI_Gatherv(array->unique_data, local_count, MPI_INT, gathered, counts, displs,
               MPI_INT, 0, comm);
   if (rank == 0) global_count = (int)IntArrayCompact(gathered, (size_t)total);
   MPI_Bcast(&global_count, 1, MPI_INT, 0, comm);

   array->g_unique_size = (size_t)global_count;
   array->g_unique_data =
      (int *)malloc((size_t)(global_count ? global_count : 1) * sizeof(int));
   if (hypredrv_CommStatusSync(comm, array->g_unique_data ? ERROR_NONE : ERROR_ALLOCATION,
                               NULL))
      goto cleanup;
   if (rank == 0)
      memcpy(array->g_unique_data, gathered, (size_t)global_count * sizeof(int));
   MPI_Bcast(array->g_unique_data, global_count, MPI_INT, 0, comm);
   ok = true;

cleanup:
   free(scratch);
   free(counts);
   free(gathered);
   return ok;
}

static void
IntArrayFinalize(MPI_Comm comm, IntArray *arr, IntArray **out_ptr)
{
   if (arr && !IntArrayUnique(comm, arr)) hypredrv_IntArrayDestroy(&arr);
   *out_ptr = arr;
}

static bool
IntArrayReadPartFile(const char *prefix, uint64_t part, bool binary, int *dst,
                     size_t remain, size_t *sz_out)
{
   char filename[MAX_FILENAME_LENGTH];
   int  n = snprintf(filename, sizeof(filename), "%s.%05d%s", prefix, (int)part,
                    (binary) ? ".bin" : "");
   if (n < 0 || (size_t)n >= sizeof(filename))
   {
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY, "Dofmap filename is too long");
      return false;
   }
   FILE *fp = fopen(filename, binary ? "rb" : "r");
   if (!fp)
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_NOT_FOUND);
      hypredrv_ErrorMsgAddInvalidFilename(filename);
      return false;
   }
   size_t sz = 0;
   size_t cnt =
      binary ? fread(&sz, sizeof(size_t), 1, fp) : (size_t)(fscanf(fp, "%zu", &sz) == 1);
   bool ok = (bool)(cnt == 1 && sz <= remain);
   if (!ok)
   {
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY,
                         "Invalid or oversized dofmap header in '%s'", filename);
   }
   else if (dst)
   {
      if (binary)
      {
         cnt = fread(dst, sizeof(int), sz, fp);
      }
      else
      {
         cnt = 0;
         while (cnt < sz && fscanf(fp, "%d", &dst[cnt]) == 1) cnt++;
      }
      ok = (bool)(cnt == sz);
      if (!ok)
         hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY,
                            "Expected %zu, but found %zu coefficients in '%s'", sz, cnt,
                            filename);
   }
   fclose(fp);
   *sz_out = sz;
   return ok;
}

static bool
IntArrayReadPass(const char *prefix, uint64_t first, uint64_t nparts, bool binary,
                 int *data, size_t cap, size_t *total_out)
{
   size_t pos = 0;
   for (uint64_t p = first; p < first + nparts; p++)
   {
      size_t sz = 0;
      if (!IntArrayReadPartFile(prefix, p, binary, data ? data + pos : NULL, cap - pos,
                                &sz))
         return false;
      pos += sz;
   }
   *total_out = pos;
   return true;
}

void
hypredrv_IntArrayParRead(MPI_Comm comm, const char *prefix, IntArray **out_ptr)
{
   *out_ptr = NULL;
   if (hypredrv_CommStatusSync(comm,
                               hypredrv_BinaryPathPrefixIsSafe(prefix)
                                  ? ERROR_NONE
                                  : ERROR_FILE_UNEXPECTED_ENTRY,
                               NULL))
      return;

   int rank = 0, nprocs = 0;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &nprocs);
   int num_parts = hypredrv_CountNumberOfPartitions(prefix);
   if (hypredrv_CommStatusSync(
          comm, num_parts < nprocs ? ERROR_FILE_UNEXPECTED_ENTRY : ERROR_NONE, NULL))
   {
      hypredrv_ErrorMsgAdd("Invalid dofmap filename \"%s\" or invalid number of parts!",
                           prefix);
      return;
   }

   uint64_t first = 0, nparts = 0;
   hypredrv_MultipartRange((uint64_t)num_parts, nprocs, rank, &first, &nparts);
   bool   binary = (bool)(hypredrv_CheckBinaryDataExists(prefix) != 0);
   size_t total = 0, read_total = 0;
   bool ok = IntArrayReadPass(prefix, first, nparts, binary, NULL, SIZE_MAX / sizeof(int),
                              &total);
   if (hypredrv_CommStatusSync(comm, ok ? ERROR_NONE : hypredrv_ErrorCodeGet(), NULL))
      return;

   IntArray *arr = IntArrayAllocCollective(comm, total);
   if (!arr) return;

   ok = IntArrayReadPass(prefix, first, nparts, binary, arr->data, total, &read_total);
   if (ok && read_total != total)
   {
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY,
                         "Dofmap size changed between sizing and read passes");
      ok = false;
   }
   if (hypredrv_CommStatusSync(comm, ok ? ERROR_NONE : hypredrv_ErrorCodeGet(), NULL))
      hypredrv_IntArrayDestroy(&arr);
   IntArrayFinalize(comm, arr, out_ptr);
}

void
hypredrv_IntArrayBuild(MPI_Comm comm, int size, const int *dofmap, IntArray **out_ptr)
{
   *out_ptr = NULL;
   if (hypredrv_CommStatusSync(
          comm, (size < 0 || (size > 0 && !dofmap)) ? ERROR_INVALID_VAL : ERROR_NONE,
          NULL))
      return;
   IntArray *arr = IntArrayAllocCollective(comm, (size_t)size);
   if (!arr) return;
   if (size > 0) memcpy(arr->data, dofmap, (size_t)size * sizeof(int));
   IntArrayFinalize(comm, arr, out_ptr);
}

void
hypredrv_IntArrayBuildPattern(MPI_Comm comm, int num_local_blocks, int num_dof_types,
                              bool interleaved, IntArray **out_ptr)
{
   *out_ptr     = NULL;
   uint32_t err = ERROR_NONE;
   if (num_local_blocks < 0 || num_dof_types < 0) err = ERROR_INVALID_VAL;
   else if (num_dof_types > 0 && num_local_blocks > INT_MAX / num_dof_types)
      err = ERROR_OUT_OF_BOUNDS;
   if (hypredrv_CommStatusSync(comm, err, NULL)) return;

   int       size = num_local_blocks * num_dof_types;
   IntArray *arr  = IntArrayAllocCollective(comm, (size_t)size);
   if (!arr) return;
   for (int i = 0; i < size; i++)
      arr->data[i] = interleaved ? i % num_dof_types : i / num_local_blocks;
   IntArrayFinalize(comm, arr, out_ptr);
}

const StrIntMapArray hypredrv_OnOffMapArray = {
   .data =
      (const StrIntMap[]){
         {"on", 1}, {"yes", 1}, {"true", 1}, {"off", 0}, {"no", 0}, {"false", 0}},
   .size = 6};

bool
hypredrv_IntArrayEntryExists(const IntArray *arr, int value)
{
   if (!arr || !arr->data) return false;
   for (size_t i = 0; i < arr->size; i++)
      if (arr->data[i] == value) return true;
   return false;
}

bool
hypredrv_StrArrayEntryExists(const StrArray valid, const char *string)
{
   for (size_t i = 0; i < valid.size; i++)
      if (!strcmp(valid.data[i], string)) return true;
   return false;
}

bool
hypredrv_StrIntMapArrayLookup(const StrIntMapArray valid, const char *string, int *value)
{
   if (!string) return false;
   int  number = 0;
   bool is_int = hypredrv_ParseInt(string, &number);
   for (size_t i = 0; i < valid.size; i++)
   {
      if (is_int ? (valid.data[i].num == number) : !strcmp(valid.data[i].str, string))
      {
         if (value) *value = valid.data[i].num;
         return true;
      }
   }
   return false;
}

typedef struct
{
   char  *data;
   size_t len, cap;
} StrBuf;

static bool StrBufPrintf(StrBuf *, const char *, ...) HYPREDRV_PRINTF_FORMAT(2, 3);

static bool
StrBufPrintf(StrBuf *sb, const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   int needed = vsnprintf(NULL, 0, fmt, ap);
   va_end(ap);
   if (needed < 0) return false;

   size_t req = sb->len + (size_t)needed + 1;
   if (req > sb->cap)
   {
      size_t ncap = sb->cap ? sb->cap : 64;
      while (ncap < req) ncap *= 2;
      char *buf = (char *)realloc(sb->data, ncap);
      if (!buf)
      {
         free(sb->data);
         sb->data = NULL;
         return false;
      }
      sb->data = buf;
      sb->cap  = ncap;
   }
   va_start(ap, fmt);
   vsnprintf(sb->data + sb->len, sb->cap - sb->len, fmt, ap);
   va_end(ap);
   sb->len += (size_t)needed;
   return true;
}

static bool
MapNumSeenBefore(const StrIntMapArray valid, size_t limit, int num)
{
   for (size_t j = 0; j < limit; j++)
      if (valid.data[j].num == num && valid.data[j].str && valid.data[j].str[0])
         return true;
   return false;
}

char *
hypredrv_StrIntMapArrayDomainToString(const StrIntMapArray valid)
{
   StrBuf sb = {0};
   for (size_t i = 0; i < valid.size; i++)
   {
      const char *str = valid.data[i].str;
      int         num = valid.data[i].num;
      if (!str || !str[0] || MapNumSeenBefore(valid, i, num)) continue;
      if (!StrBufPrintf(&sb, "%s%s", sb.len ? ", " : "", str)) return NULL;
      for (size_t j = i + 1; j < valid.size; j++)
         if (valid.data[j].num == num && valid.data[j].str && valid.data[j].str[0])
            if (!StrBufPrintf(&sb, "/%s", valid.data[j].str)) return NULL;
      if (!StrBufPrintf(&sb, " (%d)", num)) return NULL;
   }
   return sb.data;
}

char *
hypredrv_StrArrayToString(const StrArray valid)
{
   StrBuf sb = {0};
   for (size_t i = 0; i < valid.size; i++)
      if (valid.data[i] && valid.data[i][0] &&
          !StrBufPrintf(&sb, "%s%s", sb.len ? ", " : "", valid.data[i]))
         return NULL;
   return sb.data;
}

DofLabelMap *
hypredrv_DofLabelMapCreate(void)
{
   DofLabelMap   *map  = (DofLabelMap *)malloc(sizeof(*map));
   DofLabelEntry *data = map ? (DofLabelEntry *)malloc(8 * sizeof(*data)) : NULL;
   if (!data)
   {
      free(map);
      return NULL;
   }
   map->capacity = 8;
   map->size     = 0;
   map->data     = data;
   return map;
}

void
hypredrv_DofLabelMapAdd(DofLabelMap *map, const char *name, int value)
{
   if (!map || !name) return;
   if (map->size >= map->capacity)
   {
      size_t         ncap  = map->capacity * 2;
      DofLabelEntry *ndata = (DofLabelEntry *)realloc(map->data, ncap * sizeof(*ndata));
      if (!ndata)
      {
         hypredrv_AllocationFailure("Memory allocation failed");
         return;
      }
      map->data     = ndata;
      map->capacity = ncap;
   }
   snprintf(map->data[map->size].name, sizeof(map->data[map->size].name), "%s", name);
   map->data[map->size++].value = value;
}

int
hypredrv_DofLabelMapLookup(const DofLabelMap *map, const char *name)
{
   if (!map || !name) return -1;
   for (size_t i = 0; i < map->size; i++)
      if (!strcmp(map->data[i].name, name)) return map->data[i].value;
   return -1;
}

void
hypredrv_DofLabelMapDestroy(DofLabelMap **map_ptr)
{
   if (!map_ptr || !*map_ptr) return;
   free((*map_ptr)->data);
   free(*map_ptr);
   *map_ptr = NULL;
}
