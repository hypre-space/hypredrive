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
#include "_hypre_utilities.h"
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/mgr.h"
#include "internal/yaml.h"
#include "test_helpers.h"

static void
capture_error_output(void (*print_fn)(void), char *buffer, size_t buf_len)
{
   FILE *tmp = tmpfile();

#ifdef __APPLE__
   if (!tmp)
   {
      char path[256];
      test_scratch_path(path, sizeof(path), "hypredrv_test_error_XXXXXX");
      int fd = mkstemp(path);
      ASSERT_TRUE(fd != -1);
      tmp = fdopen(fd, "w+");
      unlink(path);
   }
#endif

   ASSERT_NOT_NULL(tmp);

   int tmp_fd    = fileno(tmp);
   int saved_err = dup(fileno(stderr));
   ASSERT_TRUE(saved_err != -1);

   fflush(stderr);
   ASSERT_TRUE(dup2(tmp_fd, fileno(stderr)) != -1);

   print_fn();
   fflush(stderr);

   fseek(tmp, 0, SEEK_SET);
   size_t read_bytes  = fread(buffer, 1, buf_len - 1, tmp);
   buffer[read_bytes] = '\0';

   fflush(tmp);
   ASSERT_TRUE(dup2(saved_err, fileno(stderr)) != -1);
   close(saved_err);
   fclose(tmp);
}

static uint32_t g_consume_status;

static void
consume_hypre_errors(void)
{
   g_consume_status = hypredrv_HypreConsumeErrors(MPI_COMM_WORLD);
}

static void
test_checked_allocation(void)
{
   hypredrv_ErrorStateReset();
   void *empty = hypredrv_Calloc(0, sizeof(int), "empty test array");
   ASSERT_NOT_NULL(empty);
   free(empty);
   ASSERT_NULL(hypredrv_Calloc(SIZE_MAX, 2, "overflow test array"));
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_ALLOCATION);
   hypredrv_ErrorStateReset();
}

static void
test_ErrorCode_operations_and_hypre_consume(void)
{
   for (uint32_t bit = 1; bit != 0; bit <<= 1)
   {
      hypredrv_ErrorStateReset();
      hypredrv_ErrorCodeSet((hypredrv_error_t)bit);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), bit);
      ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_ErrorCodeReset(bit);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
   }

   hypredrv_ErrorCodeSet(ERROR_INVALID_KEY);
   hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_KEY);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorMsgAdd("Message before state reset");
   hypredrv_ErrorReportSetCollective(true);
   ASSERT_TRUE(hypredrv_ErrorReportIsCollective());

   hypredrv_ErrorStateReset();
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_NONE);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_FALSE(hypredrv_ErrorReportIsCollective());

   char buffer[512];
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   ASSERT_NULL(strstr(buffer, "Message before state reset"));

   hypredrv_ErrorReportSetCollective(true);
   hypredrv_ErrorCodeResetAll();
   ASSERT_FALSE(hypredrv_ErrorReportIsCollective());

   /* Classify soft vs hard HYPRE error flags */
   TEST_HYPRE_INIT();
   hypredrv_ErrorStateReset();
   HYPRE_ClearAllErrors();

   ASSERT_EQ(hypredrv_HypreConsumeErrors(MPI_COMM_WORLD), ERROR_NONE);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());

   hypre_error(HYPRE_ERROR_CONV);
   ASSERT_EQ(hypredrv_HypreConsumeErrors(MPI_COMM_WORLD), ERROR_NONE);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(HYPRE_GetError(), 0);

   /* A bare argument flag is not fatal but is reported, not silently cleared */
   hypre_error(HYPRE_ERROR_ARG);
   capture_error_output(consume_hypre_errors, buffer, sizeof(buffer));
   ASSERT_EQ(g_consume_status, ERROR_NONE);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(HYPRE_GetError(), 0);
   ASSERT_NOT_NULL(strstr(buffer, "WARNING: HYPRE reported an argument error"));

   /* An argument flag that names the argument is a hard error */
   hypre_error_in_arg(3);
   capture_error_output(consume_hypre_errors, buffer, sizeof(buffer));
   ASSERT_EQ(g_consume_status, ERROR_HYPRE_INTERNAL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_HYPRE_INTERNAL);
   ASSERT_EQ(HYPRE_GetError(), 0);
   hypredrv_ErrorStateReset();

   hypre_error(HYPRE_ERROR_GENERIC | HYPRE_ERROR_ARG);
   ASSERT_EQ(hypredrv_HypreConsumeErrors(MPI_COMM_WORLD), ERROR_HYPRE_INTERNAL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_HYPRE_INTERNAL);
   ASSERT_EQ(HYPRE_GetError(), 0);

   hypredrv_ErrorStateReset();
   hypredrv_ErrorCodeSet(ERROR_MISSING_DOFMAP);
   ASSERT_EQ(hypredrv_HypreConsumeErrors(MPI_COMM_WORLD), ERROR_NONE);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet(), ERROR_MISSING_DOFMAP);
   hypredrv_ErrorStateReset();
   TEST_HYPRE_FINALIZE();
}

static void
test_ErrorMsg_helpers_and_deduplication(void)
{
   char buffer[2048];

   /* Empty print */
   hypredrv_ErrorStateReset();
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));

   /* NULL format and NULL arguments to helper adders */
   hypredrv_ErrorMsgAdd(NULL);
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   ASSERT_NOT_NULL(strstr(buffer, "(null format)"));
   hypredrv_ErrorMsgClear();

   hypredrv_ErrorMsgAddMissingKey(NULL);
   hypredrv_ErrorMsgAddExtraKey(NULL);
   hypredrv_ErrorMsgAddUnexpectedVal(NULL);
   hypredrv_ErrorMsgAddInvalidFilename(NULL);
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   ASSERT_NOT_NULL(strstr(buffer, "(null)"));
   hypredrv_ErrorMsgClear();

   /* Non-null helper adders do not mutate error code */
   hypredrv_ErrorMsgAddMissingKey("missing_key");
   hypredrv_ErrorMsgAddExtraKey("extra_key");
   hypredrv_ErrorMsgAddUnexpectedVal("unexpected_value");
   hypredrv_ErrorMsgAddInvalidFilename("invalid_file.txt");
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorMsgClear();

   /* AddCodeWithCount with NULL suffix */
   hypredrv_ErrorCodeSet(ERROR_INVALID_KEY);
   hypredrv_ErrorMsgAddCodeWithCount(ERROR_INVALID_KEY, NULL);
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   ASSERT_NOT_NULL(strstr(buffer, "Found 1 (null)"));
   hypredrv_ErrorStateReset();

   /* AddUnique deduplication */
   hypredrv_ErrorMsgAddUnique("Available values for \"%s\": %s", "k", "a (0), b (1)");
   hypredrv_ErrorMsgAddUnique("Available values for \"%s\": %s", "k", "a (0), b (1)");
   hypredrv_ErrorMsgAddUnique("some other message");
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   char *first = strstr(buffer, "Available values for \"k\": a (0), b (1)");
   ASSERT_NOT_NULL(first);
   ASSERT_NULL(strstr(first + 1, "Available values for \"k\""));
   ASSERT_NOT_NULL(strstr(buffer, "some other message"));
   hypredrv_ErrorStateReset();
}

static void
test_ErrorCodeDescribe_and_available_values(void)
{
   static const struct
   {
      uint32_t    code_mask;
      const char *expect;
   } cases[] = {
      {ERROR_YAML_INVALID_INDENT, "invalid indentation"},
      {ERROR_YAML_INVALID_DIVISOR, "invalid divisor"},
      {ERROR_INVALID_VAL, "invalid value"},
      {ERROR_UNEXPECTED_VAL, "unexpected value"},
      {ERROR_MAYBE_INVALID_VAL, "possibly invalid value"},
      {ERROR_MISSING_DOFMAP, "Missing dofmap info needed by MGR!"},
      {ERROR_UNKNOWN_HYPREDRV_OBJ, "HYPREDRV object is not set properly!!"},
      {ERROR_HYPREDRV_NOT_INITIALIZED, "HYPREDRV is not initialized!!"},
      {ERROR_HYPRE_INTERNAL, "HYPRE internal error"},
   };
   char buffer[4096];

   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      hypredrv_ErrorStateReset();
      hypredrv_ErrorCodeSet((hypredrv_error_t)cases[i].code_mask);
      hypredrv_ErrorCodeDescribe(hypredrv_ErrorCodeGet());
      capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
      ASSERT_NOT_NULL(strstr(buffer, cases[i].expect));
   }

   /* Plural, singular, and combined describe masks */
   hypredrv_ErrorStateReset();
   hypredrv_ErrorCodeSet(ERROR_INVALID_KEY);
   hypredrv_ErrorCodeSet(ERROR_INVALID_KEY);
   hypredrv_ErrorCodeDescribe(hypredrv_ErrorCodeGet());
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   ASSERT_NOT_NULL(strstr(buffer, "Found 2 invalid keys"));

   hypredrv_ErrorStateReset();
   hypredrv_ErrorCodeSet(ERROR_INVALID_KEY);
   hypredrv_ErrorCodeDescribe(hypredrv_ErrorCodeGet());
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   ASSERT_NOT_NULL(strstr(buffer, "Found 1 invalid key"));

   /* A combined mask counts every code it carries */
   hypredrv_ErrorStateReset();
   hypredrv_ErrorCodeSet(ERROR_INVALID_KEY | ERROR_MAYBE_INVALID_VAL);
   hypredrv_ErrorMsgAddCodeWithCount(ERROR_INVALID_KEY, "invalid key");
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   ASSERT_NOT_NULL(strstr(buffer, "Found 1 invalid key"));

   hypredrv_ErrorStateReset();
   hypredrv_ErrorCodeSet(ERROR_YAML_INVALID_INDENT);
   hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
   hypredrv_ErrorCodeSet(ERROR_UNEXPECTED_VAL);
   hypredrv_ErrorCodeDescribe(hypredrv_ErrorCodeGet());
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   ASSERT_NOT_NULL(strstr(buffer, "invalid indentation"));
   ASSERT_NOT_NULL(strstr(buffer, "invalid value"));
   ASSERT_NOT_NULL(strstr(buffer, "unexpected value"));

   /* Flat MGR schema validation emits deduplicated available values in LIFO order */
   MGRfrlx_args frlx;
   hypredrv_FieldDefaults(&hypredrv_MGRfrlxSchema, &frlx);
   hypredrv_ErrorStateReset();
   YAMLnode *node = hypredrv_YAMLnodeCreate("f_relaxation", "not_a_relax_type", 0);
   hypredrv_FieldParse(&hypredrv_MGRfrlxSchema, &frlx, node, NULL);
   ASSERT_EQ(node->valid, YAML_NODE_INVALID_VAL);
   ASSERT_STREQ(node->key, "f_relaxation");
   ASSERT_TRUE(node->avail_vals.size > 0);
   hypredrv_YAMLnodeValidate(node);
   hypredrv_YAMLnodeValidate(node);
   hypredrv_ErrorCodeDescribe(hypredrv_ErrorCodeGet());
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   char *found = strstr(
      buffer, "Available values for \"f_relaxation\": none (-1), single/jacobi (7)");
   ASSERT_NOT_NULL(found);
   ASSERT_NULL(strstr(found + 1, "Available values for \"f_relaxation\""));
   char *count_line = strstr(buffer, "invalid value");
   ASSERT_NOT_NULL(count_line);
   ASSERT_TRUE(count_line < found);
   hypredrv_YAMLnodeDestroy(node);
   hypredrv_ErrorStateReset();
}

static void
test_DistributedError_sync(void)
{
   char buffer[4096];

   hypredrv_ErrorStateReset();
   ASSERT_FALSE(hypredrv_DistributedErrorCodeActive(MPI_COMM_SELF));
   hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
   ASSERT_TRUE(hypredrv_DistributedErrorCodeActive(MPI_COMM_SELF));

   hypredrv_ErrorMsgAdd("first message");
   hypredrv_ErrorMsgAdd("second message");
   ASSERT_TRUE(hypredrv_DistributedErrorStateSync(MPI_COMM_SELF));
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
   char *pos_second = strstr(buffer, "second message");
   char *pos_first  = strstr(buffer, "first message");
   ASSERT_NOT_NULL(pos_second);
   ASSERT_NOT_NULL(pos_first);
   ASSERT_TRUE(pos_second < pos_first);
   hypredrv_ErrorStateReset();

   int nprocs = 0, myid = 0;
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   if (nprocs >= 2)
   {
      if (myid == 0)
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
         hypredrv_ErrorMsgAdd("rank0 detail");
      }
      else if (myid == 1)
      {
         hypredrv_ErrorCodeSet(ERROR_HYPRE_INTERNAL);
      }
      ASSERT_TRUE(hypredrv_DistributedErrorStateSync(MPI_COMM_WORLD));
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
      ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_HYPRE_INTERNAL);
      capture_error_output(hypredrv_ErrorMsgPrint, buffer, sizeof(buffer));
      ASSERT_NOT_NULL(strstr(buffer, "rank0 detail"));
      ASSERT_NOT_NULL(strstr(buffer, "HYPRE internal error"));
      hypredrv_ErrorStateReset();
   }
}

#ifdef __linux__
static void
call_ErrorBacktracePrint(void)
{
   hypredrv_ErrorBacktracePrint();
}
#endif

static void
test_ErrorBacktracePrint(void)
{
#ifdef __linux__
   char buffer[4096];
   hypredrv_ErrorStateReset();
   capture_error_output(call_ErrorBacktracePrint, buffer, sizeof(buffer));
   const char *bt = strstr(buffer, "Backtrace:");
   ASSERT_NOT_NULL(bt);

   int         found_file_line = 0;
   const char *dot_c           = strstr(bt, ".c:");
   if (dot_c && dot_c[3] >= '0' && dot_c[3] <= '9') found_file_line = 1;
   if (!found_file_line)
   {
      const char *at_pos = strstr(bt, " at ");
      const char *colon  = at_pos ? strchr(at_pos, ':') : NULL;
      if (colon && colon[1] >= '0' && colon[1] <= '9') found_file_line = 1;
   }
   (void)found_file_line;

   /* HYPREDRV_NO_BACKTRACE=1 suppresses output */
   setenv("HYPREDRV_NO_BACKTRACE", "1", 1);
   capture_error_output(call_ErrorBacktracePrint, buffer, sizeof(buffer));
   ASSERT_NULL(strstr(buffer, "Backtrace:"));
   unsetenv("HYPREDRV_NO_BACKTRACE");
   hypredrv_ErrorStateReset();
#endif
}

int
main(int argc, char **argv)
{
   RUN_TEST(test_checked_allocation);
   MPI_Init(&argc, &argv);

   RUN_TEST(test_ErrorCode_operations_and_hypre_consume);
   RUN_TEST(test_ErrorMsg_helpers_and_deduplication);
   RUN_TEST(test_ErrorCodeDescribe_and_available_values);
   RUN_TEST(test_DistributedError_sync);
   RUN_TEST(test_ErrorBacktracePrint);

   hypredrv_ErrorStateReset();
   MPI_Finalize();
   return 0;
}
