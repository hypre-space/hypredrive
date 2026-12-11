/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef CONTAINERS_HEADER
#define CONTAINERS_HEADER

#include <mpi.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum
{
   MAX_FILENAME_LENGTH    = 2048,
   MAX_STACK_ARRAY_LENGTH = 128
};

typedef struct StackIntArray_struct
{
   int    data[MAX_STACK_ARRAY_LENGTH];
   size_t size;
} StackIntArray;

#define STACK_INTARRAY_CREATE() ((StackIntArray){.data = {0}, .size = 0})

typedef struct IntArray_struct
{
   int   *data;
   size_t size;
   int   *unique_data;
   size_t unique_size;
   int   *g_unique_data;
   size_t g_unique_size;
} IntArray;

static inline int
hypredrv_IntCompare(const void *a, const void *b)
{
   int lhs = *(const int *)a, rhs = *(const int *)b;
   return (lhs > rhs) - (lhs < rhs);
}

IntArray *hypredrv_IntArrayCreate(size_t);
void      hypredrv_IntArrayDestroy(IntArray **);
void      hypredrv_IntArrayBuild(MPI_Comm, int, const int *, IntArray **);
void      hypredrv_IntArrayBuildPattern(MPI_Comm, int, int, bool, IntArray **);
void      hypredrv_IntArrayParRead(MPI_Comm, const char *, IntArray **);
uint32_t  hypredrv_IntArrayWriteAsciiByRank(MPI_Comm, const IntArray *, const char *);
bool      hypredrv_IntArrayEntryExists(const IntArray *, int);

typedef struct DoubleArray_struct
{
   double *data;
   size_t  size;
} DoubleArray;

DoubleArray *hypredrv_DoubleArrayCreate(size_t);
void         hypredrv_DoubleArrayDestroy(DoubleArray **);

typedef struct StrArray_struct
{
   const char **data;
   size_t       size;
} StrArray;

// clang-format off
#define STR_ARRAY_CREATE(_str) (StrArray){.data = _str, .size = sizeof(_str) / sizeof(_str[0])}
#define STR_ARRAY_VOID() (StrArray){.data = NULL, .size = 0}
// clang-format on

bool  hypredrv_StrArrayEntryExists(StrArray, const char *);
char *hypredrv_StrArrayToString(StrArray);
void  hypredrv_StrToIntArray(const char *, IntArray **);
void  hypredrv_StrToDoubleArray(const char *, DoubleArray **);
void  hypredrv_StrToStackIntArray(const char *, StackIntArray *);

typedef struct StrIntMap_struct
{
   const char *str;
   int         num;
} StrIntMap;

typedef struct StrIntMapArray_struct
{
   const StrIntMap *data;
   size_t           size;
} StrIntMapArray;

// clang-format off
#define STR_INT_MAP_ARRAY_CREATE(map) (StrIntMapArray){.data = map, .size = sizeof(map) / sizeof(map[0])}
#define STR_INT_MAP_ARRAY_VOID() (StrIntMapArray){.data = NULL, .size = 0}
// clang-format on
#define STR_INT_MAP_ARRAY_CREATE_ON_OFF() hypredrv_OnOffMapArray

extern const StrIntMapArray hypredrv_OnOffMapArray;

bool  hypredrv_StrIntMapArrayLookup(StrIntMapArray, const char *, int *);
char *hypredrv_StrIntMapArrayDomainToString(StrIntMapArray);

typedef struct DofLabelEntry_struct
{
   char name[64];
   int  value;
} DofLabelEntry;

typedef struct DofLabelMap_struct
{
   DofLabelEntry *data;
   size_t         size, capacity;
} DofLabelMap;

DofLabelMap *hypredrv_DofLabelMapCreate(void);
void         hypredrv_DofLabelMapAdd(DofLabelMap *, const char *, int);
int          hypredrv_DofLabelMapLookup(const DofLabelMap *, const char *);
void         hypredrv_DofLabelMapDestroy(DofLabelMap **);

#endif /* CONTAINERS_HEADER */
