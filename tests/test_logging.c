/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif

#include "HYPREDRV.h"
#include "internal/stats.h"
#include "logging.h"
#include "object.h"
#include "test_helpers.h"

typedef void (*capture_fn)(void *);

static void
capture_stderr_output(capture_fn fn, void *context, char *buffer, size_t buf_len)
{
   FILE *tmp = tmpfile();
   ASSERT_NOT_NULL(tmp);

   int tmp_fd    = fileno(tmp);
   int saved_err = dup(fileno(stderr));
   ASSERT_TRUE(saved_err != -1);

   fflush(stderr);
   ASSERT_TRUE(dup2(tmp_fd, fileno(stderr)) != -1);

   fn(context);
   fflush(stderr);

   fseek(tmp, 0, SEEK_SET);
   size_t read_bytes  = fread(buffer, 1, buf_len - 1, tmp);
   buffer[read_bytes] = '\0';

   ASSERT_TRUE(dup2(saved_err, fileno(stderr)) != -1);
   close(saved_err);
   fclose(tmp);
}

static void
reset_log_env(void)
{
   hypredrv_LogReset();
   unsetenv("HYPREDRV_LOG_LEVEL");
   unsetenv("HYPREDRV_LOG_STREAM");
}

static void
test_LogRankFromComm_before_MPI_Init(void)
{
   ASSERT_EQ(hypredrv_LogRankFromComm(MPI_COMM_WORLD), -1);
}

static void
test_LogRankFromComm_and_env_parsing(void)
{
   ASSERT_EQ(hypredrv_LogRankFromComm(MPI_COMM_NULL), -1);
   int r0 = hypredrv_LogRankFromComm(MPI_COMM_SELF);
   int r1 = hypredrv_LogRankFromComm(MPI_COMM_SELF);
   ASSERT_EQ(r0, r1);

   static const struct
   {
      const char *level;
      const char *stream;
      int         expected;
   } env_cases[] = {
      {NULL, "stderr", HYPREDRV_LOG_LEVEL_OFF},
      {"", "stderr", HYPREDRV_LOG_LEVEL_OFF},
      {"not_a_number", "stderr", HYPREDRV_LOG_LEVEL_OFF},
      {"3x", "stderr", HYPREDRV_LOG_LEVEL_OFF},
      {"  2  ", "stderr", 2},
      {"-5", "stderr", HYPREDRV_LOG_LEVEL_OFF},
      {"99", "stderr", HYPREDRV_LOG_LEVEL_MAX},
      {"99999999999999999999", "stderr", HYPREDRV_LOG_LEVEL_MAX},
      {"-99999999999999999999", "stderr", HYPREDRV_LOG_LEVEL_OFF},
      {"1", "std", 1},
      {"1", "stdoutx", 1},
      {"1", "  StdOut  ", 1},
      {"3", "stderr", 3},
   };
   for (size_t i = 0; i < sizeof(env_cases) / sizeof(env_cases[0]); i++)
   {
      reset_log_env();
      if (env_cases[i].level) setenv("HYPREDRV_LOG_LEVEL", env_cases[i].level, 1);
      if (env_cases[i].stream) setenv("HYPREDRV_LOG_STREAM", env_cases[i].stream, 1);
      hypredrv_LogInitializeFromEnv();
      ASSERT_EQ(hypredrv_LogLevelGet(), env_cases[i].expected);
   }

   reset_log_env();
   setenv("HYPREDRV_LOG_STREAM", "stderr", 1);
   setenv("HYPREDRV_LOG_LEVEL", "2", 1);
   hypredrv_LogInitializeFromEnv();
   ASSERT_EQ(hypredrv_LogLevelGet(), 2);
   ASSERT_FALSE(hypredrv_LogEnabled(0));
   ASSERT_FALSE(hypredrv_LogEnabled(HYPREDRV_LOG_LEVEL_OFF));
   ASSERT_FALSE(hypredrv_LogEnabled(3));
   ASSERT_TRUE(hypredrv_LogEnabled(1));
   ASSERT_TRUE(hypredrv_LogEnabled(2));
   reset_log_env();
}

static void
test_Log_disabled_early_returns_and_name_helpers(void)
{
   reset_log_env();
   setenv("HYPREDRV_LOG_LEVEL", "0", 1);
   setenv("HYPREDRV_LOG_STREAM", "stderr", 1);
   hypredrv_LogInitializeFromEnv();

   hypredrv_LogObjectf(3, NULL, "off");
   hypredrv_Logf(2, hypredrv_LogRankFromComm(MPI_COMM_SELF), "n", 0, "should not print");
   hypredrv_Logf(2, 0, "n", 0, "should not print");
   reset_log_env();

   char name[32] = "";
   ASSERT_NULL(hypredrv_FormatLogObjectId(0, name, sizeof(name)));
   ASSERT_NULL(hypredrv_ResolveLogObjectName(NULL, name, sizeof(name)));
   ASSERT_STREQ(hypredrv_FormatLogObjectId(7, name, sizeof(name)), "obj-7");
}

struct log_emit_ctx
{
   int         kind;
   int         mode;
   const char *header;
   const char *text;
   int         mypid;
};

static void
run_log_emit(void *ctx)
{
   struct log_emit_ctx *c = (struct log_emit_ctx *)ctx;
   hypredrv_LogReset();
   setenv("HYPREDRV_LOG_LEVEL", "3", 1);
   setenv("HYPREDRV_LOG_STREAM", "stderr", 1);
   hypredrv_LogInitializeFromEnv();

   if (c->kind == 0)
   {
      HYPREDRV_LOG_COMMF(3, MPI_COMM_SELF, "commobj", 2, "ls branch");
   }
   else if (c->kind == 1)
   {
      if (c->mode == 0)
      {
         hypredrv_LogObjectf(3, NULL, "null handle");
      }
      else
      {
         hypredrv_t stub;
         memset(&stub, 0, sizeof(stub));
         stub.mypid             = 0;
         stub.stats             = NULL;
         stub.runtime_object_id = (c->mode == 1) ? 0 : 7;
         hypredrv_LogObjectf(3, &stub,
                             (c->mode == 1) ? "stats NULL" : "obj id fallback");
      }
   }
   else
   {
      hypredrv_LogTextBlock(3, c->mypid, "obj", 0, c->header, c->text);
   }
   reset_log_env();
}

static void
test_Log_formatting_and_text_block(void)
{
   char                buf[4096];
   struct log_emit_ctx ctx = {0};

   ctx.kind = 0;
   capture_stderr_output(run_log_emit, &ctx, buf, sizeof(buf));
   ASSERT_NOT_NULL(strstr(buf, "[ls=2]"));
   ASSERT_NOT_NULL(strstr(buf, "ls branch"));

   ctx.kind = 1;
   ctx.mode = 0;
   capture_stderr_output(run_log_emit, &ctx, buf, sizeof(buf));
   ASSERT_STREQ(buf, "");

   ctx.mode = 1;
   capture_stderr_output(run_log_emit, &ctx, buf, sizeof(buf));
   ASSERT_NOT_NULL(strstr(buf, "stats NULL"));

   ctx.mode = 2;
   capture_stderr_output(run_log_emit, &ctx, buf, sizeof(buf));
   ASSERT_NOT_NULL(strstr(buf, "obj-7"));

   ctx.kind   = 2;
   ctx.header = "Header line";
   ctx.text   = "line1\nline2\n";
   ctx.mypid  = 0;
   capture_stderr_output(run_log_emit, &ctx, buf, sizeof(buf));
   ASSERT_NOT_NULL(strstr(buf, "Header line"));
   ASSERT_NOT_NULL(strstr(buf, "line1"));

   ctx.header = NULL;
   ctx.text   = "only\nno final newline";
   ctx.mypid  = 0;
   capture_stderr_output(run_log_emit, &ctx, buf, sizeof(buf));
   ASSERT_NOT_NULL(strstr(buf, "no final newline"));

   ctx.header = "H";
   ctx.text   = "x";
   ctx.mypid  = 1;
   capture_stderr_output(run_log_emit, &ctx, buf, sizeof(buf));
   ASSERT_STREQ(buf, "");

   ctx.header = "h";
   ctx.text   = NULL;
   ctx.mypid  = 0;
   capture_stderr_output(run_log_emit, &ctx, buf, sizeof(buf));
   ASSERT_STREQ(buf, "");
}

int
main(int argc, char **argv)
{
   /* Must run before MPI_Init for !MPI_Initialized() branch in LogRankFromComm */
   RUN_TEST(test_LogRankFromComm_before_MPI_Init);

   MPI_Init(&argc, &argv);

   RUN_TEST(test_LogRankFromComm_and_env_parsing);
   RUN_TEST(test_Log_disabled_early_returns_and_name_helpers);
   RUN_TEST(test_Log_formatting_and_text_block);

   MPI_Finalize();
   return 0;
}
