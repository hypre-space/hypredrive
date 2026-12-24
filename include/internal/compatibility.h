/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_COMPATIBILITY_HEADER
#define HYPREDRV_COMPATIBILITY_HEADER

#include <stdint.h>
#include "HYPRE_utilities.h"

#if defined(_MSC_VER)
#include <direct.h>
#include <io.h>
#include <process.h>
#include <string.h>
#define access(...) _access(__VA_ARGS__)
#define close(...) _close(__VA_ARGS__)
#define dup(...) _dup(__VA_ARGS__)
#define dup2(...) _dup2(__VA_ARGS__)
#define fdopen(...) _fdopen(__VA_ARGS__)
#define fileno(...) _fileno(__VA_ARGS__)
#define getpid(...) _getpid(__VA_ARGS__)
#define open(...) _open(__VA_ARGS__)
#define read(...) _read(__VA_ARGS__)
#define rmdir(...) _rmdir(__VA_ARGS__)
#define strdup(...) _strdup(__VA_ARGS__)
#define strtok_r(...) strtok_s(__VA_ARGS__)
#define strcasecmp(...) _stricmp(__VA_ARGS__)
#define strncasecmp(...) _strnicmp(__VA_ARGS__)
#define unlink(...) _unlink(__VA_ARGS__)
#define write(...) _write(__VA_ARGS__)
#endif

#ifndef HYPREDRV_HYPRE_RELEASE_NUMBER
#ifdef HYPRE_RELEASE_NUMBER
#define HYPREDRV_HYPRE_RELEASE_NUMBER HYPRE_RELEASE_NUMBER
#else
#define HYPREDRV_HYPRE_RELEASE_NUMBER 0
#endif
#endif

/* A mixed-precision hypre promotes the real scalars of its C API to long double. */
#ifdef HYPRE_MIXED_PRECISION
typedef hypre_long_double hypredrv_RealArg;
#else
typedef HYPRE_Real hypredrv_RealArg;
#endif

/* Struct/SStruct interfaces need the vector algebra and SSAMG of hypre 3.0.0. */
#define HYPREDRV_HAVE_STRUCTURED (HYPREDRV_HYPRE_RELEASE_NUMBER >= 30000)

#ifndef HYPREDRV_HYPRE_DEVELOP_NUMBER
#ifdef HYPRE_DEVELOP_NUMBER
#define HYPREDRV_HYPRE_DEVELOP_NUMBER HYPRE_DEVELOP_NUMBER
#else
#define HYPREDRV_HYPRE_DEVELOP_NUMBER 0
#endif
#endif

#ifndef HYPRE_MAX_MSG_LEN
#define HYPRE_MAX_MSG_LEN 256
#endif

static inline int
hypredrv_BigIntFromI64(int64_t value, HYPRE_BigInt *out)
{
   if (!out) return 0;
   HYPRE_BigInt converted = (HYPRE_BigInt)value;
   if ((int64_t)converted != value) return 0;
   *out = converted;
   return 1;
}

static inline int
hypredrv_BigIntFromU64(uint64_t value, HYPRE_BigInt *out)
{
   if (!out) return 0;
   HYPRE_BigInt converted = (HYPRE_BigInt)value;
   if (converted < 0 || (uint64_t)converted != value) return 0;
   *out = converted;
   return 1;
}

/* hypre < 3.0.0 has no runtime-precision infrastructure, so HYPRE_Precision and
 * the HYPRE_REAL_* values don't exist. Provide equivalents so the precision
 * fields in hypredrive's args structs stay compilable; the actual
 * mixed-precision code paths are additionally guarded by HYPRE_MIXED_PRECISION,
 * which those releases never define. */
#if HYPREDRV_HYPRE_RELEASE_NUMBER < 30000
typedef enum
{
   HYPRE_REAL_SINGLE,
   HYPRE_REAL_DOUBLE,
   HYPRE_REAL_LONGDOUBLE
} HYPRE_Precision;

/* Precision of the objects this hypre build creates by default. */
#if defined(HYPRE_SINGLE)
#define HYPRE_OBJECT_PRECISION HYPRE_REAL_SINGLE
#elif defined(HYPRE_LONG_DOUBLE)
#define HYPRE_OBJECT_PRECISION HYPRE_REAL_LONGDOUBLE
#else
#define HYPRE_OBJECT_PRECISION HYPRE_REAL_DOUBLE
#endif
#endif

/* Selecting a preconditioner precision at runtime needs a hypre built with
 * mixed precision that also ships the ParCSR conversion API used by the
 * precision adapter (HYPRE_ParCSRMatrixClone_mp), first released in 3.2.0.
 * Guard every such code path with this single macro. */
#if defined(HYPRE_MIXED_PRECISION) && HYPREDRV_HYPRE_RELEASE_NUMBER >= 30200
#define HYPREDRV_HAVE_MIXED_PRECISION 1
#endif

#endif /* HYPREDRV_COMPATIBILITY_HEADER */
