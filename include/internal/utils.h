/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef UTILS_HEADER
#define UTILS_HEADER

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "HYPRE_utilities.h"
#include "internal/compatibility.h"
#include "internal/containers.h"
#include "internal/error.h"

#ifndef HYPRE_SAFE_CALL
#define HYPRE_SAFE_CALL(call)                                                \
   do                                                                        \
   {                                                                         \
      if (hypredrv_RecordHypreError(__func__, (call)) != ERROR_NONE) return; \
   } while (0)
#endif

char *hypredrv_StrToLowerCase(char *);
char *hypredrv_StrTrim(char *);
void  hypredrv_TrimTrailingWhitespace(char *);
void  hypredrv_NormalizeWhitespace(char *);
int   hypredrv_CheckBinaryDataExists(const char *);
int   hypredrv_CountNumberOfPartitions(const char *);
int   hypredrv_BinaryPathPrefixIsSafe(const char *);
FILE *hypredrv_FopenCreateRestricted(const char *, int, int);
int   hypredrv_ComputeNumberOfDigits(int);
void  hypredrv_SplitFilename(const char *, char **, char **);
void  hypredrv_CombineFilename(const char *, const char *, char **);
char *hypredrv_Realpath(const char *);
char *hypredrv_Mkdtemp(char *);
bool  hypredrv_IsYAMLFilename(const char *);
bool  hypredrv_PathIsUnderRoot(const char *, const char *);
bool  hypredrv_ParseInt(const char *, int *);
bool  hypredrv_ParseReal(const char *, size_t, void *);
bool  hypredrv_ParseDouble(const char *, double *);
/* Collective; every rank must pass the same count. */
bool hypredrv_CommIntsAgree(MPI_Comm, const int *, int);

static inline bool
hypredrv_CommAllOk(MPI_Comm comm, int local_ok)
{
   int send = local_ok ? 1 : 0, all = 0;
   MPI_Allreduce(&send, &all, 1, MPI_INT, MPI_MIN, comm);
   return (bool)(all != 0 && local_ok != 0);
}

static inline uint32_t
hypredrv_CommStatusSync(MPI_Comm comm, uint32_t status, const char *remote_msg)
{
   const uint32_t local = status;
   uint32_t       coll  = ERROR_NONE;
   MPI_Allreduce(&local, &coll, 1, MPI_UINT32_T, MPI_BOR, comm);
   coll |= status;
   if (coll != status && remote_msg)
      hypredrv_ErrorFail((hypredrv_error_t)coll, "%s", remote_msg);
   else if (coll && !remote_msg) hypredrv_ErrorAdoptMask(coll);
   return coll;
}

static inline void
hypredrv_MultipartRange(uint64_t num_parts, int num_procs, int rank, uint64_t *first_part,
                        uint64_t *num_local_parts)
{
   if (!first_part || !num_local_parts) return;
   if (num_procs <= 0 || rank < 0 || rank >= num_procs)
   {
      *first_part = *num_local_parts = 0;
      return;
   }
   uint64_t base    = num_parts / (uint64_t)num_procs;
   uint64_t rem     = num_parts % (uint64_t)num_procs;
   uint64_t urank   = (uint64_t)rank;
   *first_part      = (urank * base) + (urank < rem ? urank : rem);
   *num_local_parts = base + (urank < rem ? 1u : 0u);
}

typedef struct
{
   const char *prefix;
   uint64_t    first;
   char        filename[MAX_FILENAME_LENGTH + 32];
} hypredrv_PartFiles;

uint32_t hypredrv_PartFilesInit(hypredrv_PartFiles *, MPI_Comm, const char *, uint64_t);
FILE    *hypredrv_PartFileOpen(hypredrv_PartFiles *, uint32_t, uint64_t *, size_t);
int      hypredrv_PartFileRead(FILE *, uint64_t, uint64_t, void **, const char *,
                               const char *);
bool     hypredrv_PartRowRange(MPI_Comm, uint64_t, HYPRE_BigInt *, HYPRE_BigInt *);
uint32_t hypredrv_HypreConsumeErrors(MPI_Comm);
uint32_t hypredrv_RecordHypreError(const char *, HYPRE_Int);
void     hypredrv_HypreClearConvergenceErrors(void);
void     hypredrv_FormatReason(char *, size_t, const char *, ...)
   HYPREDRV_PRINTF_FORMAT(3, 4);
#ifndef _WIN32
int  hypredrv_SubprocessOpen(const char *, char *const[], bool, long *);
bool hypredrv_SubprocessWait(long);
#endif
bool hypredrv_ConvertCoefficients(void **, uint64_t, uint64_t, const char *,
                                  const char *);

static inline int
hypredrv_FloatIsFinite(float value)
{
   uint32_t bits = 0;
   memcpy(&bits, &value, sizeof(bits));
   return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}

static inline int
hypredrv_DoubleIsFinite(double value)
{
   uint64_t bits = 0;
   memcpy(&bits, &value, sizeof(bits));
   return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}

#define HYPRE_DEVELOP_NUMBER_GE(develop) (HYPREDRV_HYPRE_DEVELOP_NUMBER >= (develop))
#define HYPRE_RELEASE_NUMBER_GT(release) (HYPREDRV_HYPRE_RELEASE_NUMBER > (release))
#define HYPRE_RELEASE_NUMBER_EQ_AND_DEVELOP_NUMBER_GE(release, develop) \
   (HYPREDRV_HYPRE_RELEASE_NUMBER == (release) && HYPRE_DEVELOP_NUMBER_GE(develop))
#define HYPREDRV_HAS_MGR_DEV_FEATURES \
   HYPRE_RELEASE_NUMBER_EQ_AND_DEVELOP_NUMBER_GE(30100, 71)
#define HYPRE_CHECK_MIN_VERSION(release, develop)  \
   (HYPRE_RELEASE_NUMBER_GT(release) ||            \
    (HYPREDRV_HYPRE_RELEASE_NUMBER == (release) && \
     ((develop) == 0 || HYPRE_DEVELOP_NUMBER_GE(develop))))

#if defined(__GNUC__) || defined(__clang__) || defined(__NVCOMPILER)
#define HYPREDRV_MAYBE_UNUSED __attribute__((unused))
#else
#define HYPREDRV_MAYBE_UNUSED
#endif

enum
{
   GB_TO_BYTES        = (1 << 30),
   MAX_DIVISOR_LENGTH = 87
};

static inline void
PrintLine(char ch, size_t len)
{
   for (size_t i = 0; i < len; i++) putchar(ch);
   putchar('\n');
}

#define PRINT_DASHED_LINE(_l) PrintLine('-', (_l))
#define PRINT_EQUAL_LINE(_l) PrintLine('=', (_l))

#endif /* UTILS_HEADER */
