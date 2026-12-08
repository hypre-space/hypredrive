/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "logging.h"
#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "internal/utils.h"
#include "object.h"

static int  g_log_level  = HYPREDRV_LOG_LEVEL_OFF;
static bool g_log_stdout = false;

#define LOG_STREAM (g_log_stdout ? stdout : stderr)

static int
LogLevelParse(const char *text)
{
   /* strtol saturates out-of-range input, so huge levels clamp to the maximum */
   char *end = NULL;
   long  val = text ? strtol(text, &end, 10) : HYPREDRV_LOG_LEVEL_OFF;
   if (!text || end == text || end[strspn(end, " \t\r\n\f\v")] != '\0' ||
       val < HYPREDRV_LOG_LEVEL_OFF)
      return HYPREDRV_LOG_LEVEL_OFF;
   return val > HYPREDRV_LOG_LEVEL_MAX ? HYPREDRV_LOG_LEVEL_MAX : (int)val;
}

static bool
EqualsTrimmedIgnoreCase(const char *text, const char *expected)
{
   if (!text) return false;
   while (isspace((unsigned char)*text)) text++;
   size_t elen = strlen(expected);
   if (strncasecmp(text, expected, elen) != 0) return false;
   text += elen;
   while (isspace((unsigned char)*text)) text++;
   return (bool)(*text == '\0');
}

static void
LogPrintPrefix(FILE *stream, int level, const char *object_name, int ls_id)
{
   const char *name = (object_name && object_name[0]) ? object_name : "unnamed";
   if (ls_id > 0)
      (void)fprintf(stream, "[HYPREDRV][L%d][%s][ls=%d] ", level, name, ls_id);
   else (void)fprintf(stream, "[HYPREDRV][L%d][%s] ", level, name);
}

static void
LogVf(int level, int mypid, const char *object_name, int ls_id, const char *fmt,
      va_list args)
{
   if (mypid != 0 || !hypredrv_LogEnabled(level)) return;
   FILE *stream = LOG_STREAM;
   LogPrintPrefix(stream, level, object_name, ls_id);
   (void)vfprintf(stream, fmt, args);
   (void)fputc('\n', stream);
   (void)fflush(stream);
}

void
hypredrv_LogInitializeFromEnv(void)
{
   g_log_level  = LogLevelParse(getenv("HYPREDRV_LOG_LEVEL"));
   g_log_stdout = EqualsTrimmedIgnoreCase(getenv("HYPREDRV_LOG_STREAM"), "stdout");
}

void
hypredrv_LogReset(void)
{
   g_log_level  = HYPREDRV_LOG_LEVEL_OFF;
   g_log_stdout = false;
}

int
hypredrv_LogLevelGet(void)
{
   return g_log_level;
}

bool
hypredrv_LogEnabled(int level)
{
   return (bool)(level > HYPREDRV_LOG_LEVEL_OFF && level <= g_log_level);
}

int
hypredrv_LogRankFromComm(MPI_Comm comm)
{
   if (comm == MPI_COMM_NULL) return -1;
   int init = 0, fin = 0, mypid = -1;
   MPI_Initialized(&init);
   if (!init) return -1;
   MPI_Finalized(&fin);
   if (fin) return -1;
   return MPI_Comm_rank(comm, &mypid) == MPI_SUCCESS ? mypid : -1;
}

void
hypredrv_Logf(int level, int mypid, const char *object_name, int ls_id, const char *fmt,
              ...)
{
   va_list args;
   va_start(args, fmt);
   LogVf(level, mypid, object_name, ls_id, fmt, args);
   va_end(args);
}

void
hypredrv_LogObjectf(int level, hypredrv_t *hypredrv, const char *fmt, ...)
{
   char        buf[32] = "";
   int         mypid   = hypredrv ? hypredrv->mypid : -1;
   int         ls_id   = (hypredrv && hypredrv->stats)
                            ? hypredrv_StatsGetLinearSystemID(hypredrv->stats)
                            : 0;
   const char *name =
      hypredrv ? hypredrv_ResolveLogObjectName(hypredrv, buf, sizeof(buf)) : NULL;
   va_list args;
   va_start(args, fmt);
   LogVf(level, mypid, name, ls_id, fmt, args);
   va_end(args);
}

void
hypredrv_LogTextBlock(int level, int mypid, const char *object_name, int ls_id,
                      const char *header, const char *text)
{
   if (!hypredrv_LogEnabled(level) || mypid != 0 || !text) return;
   FILE *stream = LOG_STREAM;
   if (header)
   {
      LogPrintPrefix(stream, level, object_name, ls_id);
      (void)fprintf(stream, "%s\n", header);
   }
   for (const char *line = text; *line;)
   {
      const char *eol = strchr(line, '\n');
      int         len = eol ? (int)(eol - line) : (int)strlen(line);
      LogPrintPrefix(stream, level, object_name, ls_id);
      (void)fprintf(stream, "  %.*s\n", len, line);
      if (!eol) break;
      line = eol + 1;
   }
   (void)fflush(stream);
}

const char *
hypredrv_FormatLogObjectId(int object_id, char *buffer, size_t buffer_size)
{
   if (object_id <= 0) return NULL;
   snprintf(buffer, buffer_size, "obj-%d", object_id);
   return buffer;
}

const char *
hypredrv_ResolveLogObjectName(const hypredrv_t *hypredrv, char *default_object_name,
                              size_t default_object_name_size)
{
   if (!hypredrv) return NULL;
   if (hypredrv->stats)
      return hypredrv_StatsGetLogObjectName(hypredrv->stats, default_object_name,
                                            default_object_name_size);
   return hypredrv_FormatLogObjectId(hypredrv->runtime_object_id, default_object_name,
                                     default_object_name_size);
}
