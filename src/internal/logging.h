/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_LOGGING_HEADER
#define HYPREDRV_LOGGING_HEADER

#include <mpi.h>
#include <stdbool.h>
#include <stddef.h>
#include "internal/error.h"
#include "internal/object_fwd.h"

enum
{
   HYPREDRV_LOG_LEVEL_OFF = 0,
   HYPREDRV_LOG_LEVEL_MAX = 4
};

void hypredrv_LogInitializeFromEnv(void);
void hypredrv_LogReset(void);

int  hypredrv_LogLevelGet(void);
bool hypredrv_LogEnabled(int level);
int  hypredrv_LogRankFromComm(MPI_Comm comm);
void hypredrv_Logf(int level, int mypid, const char *object_name, int ls_id,
                   const char *fmt, ...) HYPREDRV_PRINTF_FORMAT(5, 6);
void hypredrv_LogObjectf(int level, hypredrv_t *hypredrv, const char *fmt, ...)
   HYPREDRV_PRINTF_FORMAT(3, 4);
void hypredrv_LogTextBlock(int level, int mypid, const char *object_name, int ls_id,
                           const char *header, const char *text);
const char *hypredrv_FormatLogObjectId(int object_id, char *buffer, size_t buffer_size);
const char *hypredrv_ResolveLogObjectName(const hypredrv_t *hypredrv,
                                          char             *default_object_name,
                                          size_t            default_object_name_size);

#define HYPREDRV_LOG_GUARD(_level, _stmt) \
   do                                     \
   {                                      \
      if (hypredrv_LogEnabled((_level)))  \
      {                                   \
         _stmt;                           \
      }                                   \
   } while (0)

#define HYPREDRV_LOGF(_level, _mypid, _obj, _ls, _fmt, ...) \
   HYPREDRV_LOG_GUARD(                                      \
      (_level), hypredrv_Logf((_level), (_mypid), (_obj), (_ls), (_fmt), ##__VA_ARGS__))

#define HYPREDRV_LOG_COMMF(_level, _comm, _obj, _ls, _fmt, ...)                      \
   HYPREDRV_LOGF((_level), hypredrv_LogRankFromComm((_comm)), (_obj), (_ls), (_fmt), \
                 ##__VA_ARGS__)

#define HYPREDRV_LOG_OBJECTF(_level, _hypredrv, _fmt, ...) \
   HYPREDRV_LOG_GUARD((_level),                            \
                      hypredrv_LogObjectf((_level), (_hypredrv), (_fmt), ##__VA_ARGS__))

#define HYPREDRV_LOG_TEXTBLOCK(_level, _mypid, _obj, _ls, _hdr, _txt)                    \
   HYPREDRV_LOG_GUARD((_level), hypredrv_LogTextBlock((_level), (_mypid), (_obj), (_ls), \
                                                      (_hdr), (_txt)))

#endif /* HYPREDRV_LOGGING_HEADER */
