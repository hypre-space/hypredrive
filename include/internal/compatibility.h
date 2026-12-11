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
/* Mixed-precision installs of hypre ship no Struct/SStruct headers for user builds. */
#if HYPREDRV_HYPRE_RELEASE_NUMBER >= 30000 && !defined(HYPRE_MIXED_PRECISION)
#define HYPREDRV_HAVE_STRUCTURED 1
#else
#define HYPREDRV_HAVE_STRUCTURED 0
#endif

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

#endif /* HYPREDRV_COMPATIBILITY_HEADER */
