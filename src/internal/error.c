/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/error.h"
#include <limits.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "HYPREDRV_utils.h"
#include "internal/compatibility.h"
#include "internal/utils.h"

#ifdef __linux__

#include <errno.h>
#include <execinfo.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

/* GCOVR_EXCL_START */
static void
ReadExeLink(const char *link_path, char *out, size_t out_size)
{
   ssize_t len            = readlink(link_path, out, out_size - 1);
   out[len > 0 ? len : 0] = '\0';
}

static unsigned long
BacktraceBaseAddress(const char *exe_path)
{
   FILE *fp = exe_path[0] ? fopen("/proc/self/maps", "r") : NULL;
   if (!fp) return 0;
   unsigned long base = 0;
   char          line[512];
   while (fgets(line, sizeof(line), fp))
   {
      char *dash = strstr(line, exe_path) ? strchr(line, '-') : NULL;
      if (dash)
      {
         *dash = '\0';
         base  = strtoul(line, NULL, 16);
         break;
      }
   }
   fclose(fp);
   return base;
}

static unsigned long
BacktraceOffset(const char *symbol, const void *trace, unsigned long base_addr)
{
   if (symbol)
   {
      const char *plus = strstr(symbol, "(+0x");
      if (!plus) plus = strstr(symbol, "[+0x");
      if (plus) return strtoul(plus + 4, NULL, 16);
   }
   unsigned long addr = (unsigned long)trace;
   return (base_addr > 0 && addr >= base_addr) ? (addr - base_addr) : 0;
}

static int
BacktracePrintWithAddr2line(char *exe_path, char **symbols, const unsigned long *offsets,
                            int nptrs)
{
#define BT_MAX_FRAMES 100
   char  offset_bufs[BT_MAX_FRAMES][24];
   char *argv[5 + BT_MAX_FRAMES + 1] = {"addr2line", "-e", exe_path, "-f", "-C"};
   int   frame_map[BT_MAX_FRAMES], argc = 5, nres = 0;

   for (int i = 0; i < nptrs && i < BT_MAX_FRAMES; i++)
   {
      if (!offsets[i]) continue;
      snprintf(offset_bufs[nres], sizeof(offset_bufs[nres]), "0x%lx", offsets[i]);
      argv[argc++]      = offset_bufs[nres];
      frame_map[nres++] = i;
   }
   if (!nres) return 0;
   argv[argc] = NULL;

   long pid = 0;
   int  fd  = hypredrv_SubprocessOpen("addr2line", argv, true, &pid);
   if (fd < 0) return 0;
   FILE *fp  = fdopen(fd, "r");
   int   saw = 0;
   if (fp)
   {
      for (int k = 0; k < nres; k++)
      {
         char func[256] = "", file[256] = "";
         if (!fgets(func, sizeof(func), fp) || !fgets(file, sizeof(file), fp)) break;
         func[strcspn(func, "\n")] = '\0';
         file[strcspn(file, "\n")] = '\0';
         int frame                 = frame_map[k];
         if (func[0] && file[0] && strcmp(func, "??") != 0 && strcmp(file, "??:0") != 0)
         {
            saw = 1;
            fprintf(stderr, "#%d %s at %s\n", frame, func, file);
         }
         else if (symbols[frame] && strstr(symbols[frame], "hypredrive"))
         {
            saw = 1;
            fprintf(stderr, "#%d %s\n", frame, symbols[frame]);
         }
      }
      fclose(fp);
   }
   else
   {
      close(fd);
   }
   (void)hypredrv_SubprocessWait(pid);
   return saw;
#undef BT_MAX_FRAMES
}

static void
ErrorBacktraceSymbolsPrint(void)
{
   void  *trace[100];
   int    nptrs   = backtrace(trace, 100);
   char **symbols = backtrace_symbols(trace, nptrs);
   if (!symbols)
   {
      backtrace_symbols_fd(trace, nptrs, STDERR_FILENO);
      return;
   }
   char exe_path[4096];
   ReadExeLink("/proc/self/exe", exe_path, sizeof(exe_path));
   if (exe_path[0] && nptrs > 0)
   {
      unsigned long base = BacktraceBaseAddress(exe_path), offsets[100];
      for (int i = 0; i < nptrs; i++)
         offsets[i] = BacktraceOffset(symbols[i], trace[i], base);
      if (BacktracePrintWithAddr2line(exe_path, symbols, offsets, nptrs))
      {
         free(symbols);
         return;
      }
   }
   free(symbols);
   backtrace_symbols_fd(trace, nptrs, STDERR_FILENO);
}

static bool
ProcessIsTraced(void)
{
   FILE *f = fopen("/proc/self/status", "r");
   if (!f) return true;
   char line[256];
   bool traced = false;
   while (fgets(line, sizeof(line), f))
   {
      if (strncmp(line, "TracerPid:", 10) != 0) continue;
      traced = strtol(line + 10, NULL, 10) != 0;
      break;
   }
   fclose(f);
   return traced;
}

static void
AttachInteractiveDebugger(void)
{
   if (ProcessIsTraced()) return;
   int lock[2] = {-1, -1};
   (void)!pipe(lock);
   const pid_t parent_pid = getpid(), child_pid = fork();
   if (child_pid < 0)
   {
      close(lock[0]);
      close(lock[1]);
      return;
   }
   if (child_pid == 0)
   {
      char attach_cmd[64], pid_str[16], proc_exe[64], resolved_exe[4096];
      snprintf(attach_cmd, sizeof(attach_cmd), "attach %d", (int)parent_pid);
      snprintf(pid_str, sizeof(pid_str), "%d", (int)parent_pid);
      snprintf(proc_exe, sizeof(proc_exe), "/proc/%d/exe", (int)parent_pid);
      close(lock[1]);
      (void)!read(lock[0], lock, 1);
      close(lock[0]);
      ReadExeLink(proc_exe, resolved_exe, sizeof(resolved_exe));
      char *gdb_argv[16] = {"gdb", "-nx",
                            "-ex", "set style enabled on",
                            "-ex", "set confirm off",
                            "-ex", "set pagination off",
                            "-ex", attach_cmd,
                            "-ex", "continue",
                            NULL};
      if (resolved_exe[0])
      {
         memmove(&gdb_argv[3], &gdb_argv[2], 11 * sizeof(gdb_argv[0]));
         gdb_argv[2] = resolved_exe;
      }
      execvp("gdb", gdb_argv);
      execlp("lldb", "lldb", "-o", "bt", "-o", "quit", "-p", pid_str, (char *)NULL);
      ErrorBacktraceSymbolsPrint();
      _Exit(0);
   }
   prctl(PR_SET_PTRACER, child_pid);
   close(lock[0]);
   close(lock[1]);
   usleep(100000);
   raise(SIGTRAP);
   // cppcheck-suppress unreachableCode
   waitpid(child_pid, NULL, 0);
}
/* GCOVR_EXCL_STOP */

void
hypredrv_ErrorBacktracePrint(void)
{
   if (getenv("HYPREDRV_NO_BACKTRACE")) return;
   fprintf(stderr, "\nBacktrace:\n");
   const char *debug_env = getenv("HYPREDRV_DEBUG");
   if (debug_env && strcmp(debug_env, "1") == 0)
   {
      AttachInteractiveDebugger(); /* GCOVR_EXCL_LINE */
      return;                      /* GCOVR_EXCL_LINE */
   }
   ErrorBacktraceSymbolsPrint();
}

#else

void
hypredrv_ErrorBacktracePrint(void)
{
}

#endif /* __linux__ */

enum
{
   ERROR_CODE_NUM_ENTRIES = 32
};

typedef struct ErrorState
{
   uint32_t code, dropped_msg_count, code_count[ERROR_CODE_NUM_ENTRIES];
   char   **msgs;
   size_t   msg_count, msg_cap;
   bool     collective_report;
} ErrorState;

static ErrorState g_error_state = {0};

static int
ErrorCodeToIndex(uint32_t code)
{
   if (code == ERROR_NONE) return -1; /* GCOVR_EXCL_LINE */
   int index = 0;
   while (code >>= 1) index++;
   return index;
}

static void
ErrorCodeCountIncrement(hypredrv_error_t code)
{
   for (uint32_t i = 0; i < ERROR_CODE_NUM_ENTRIES; i++)
      if ((uint32_t)code & (1u << i)) g_error_state.code_count[i]++;
}

/* GCOVR_EXCL_START */
static void
RecordMessageDrop(void)
{
   g_error_state.code |= (uint32_t)ERROR_ALLOCATION;
   ErrorCodeCountIncrement(ERROR_ALLOCATION);
   g_error_state.dropped_msg_count++;
}
/* GCOVR_EXCL_STOP */

static char *
FormatMessageV(const char *format, va_list args)
{
   const char *fmt = format ? format : "(null format)",
              *fb  = "(error formatting message)";
   va_list copy;
   va_copy(copy, args);
   int length = vsnprintf(NULL, 0, fmt, copy);
   va_end(copy);
   /* GCOVR_EXCL_START */
   if (length < 0)
   {
      fmt    = NULL;
      length = (int)strlen(fb);
   }
   /* GCOVR_EXCL_STOP */
   char *msg = (char *)malloc((size_t)length + 1);
   if (!msg)
   {
      RecordMessageDrop(); /* GCOVR_EXCL_LINE */
      return NULL;         /* GCOVR_EXCL_LINE */
   }
   if (!fmt || vsnprintf(msg, (size_t)length + 1, fmt, args) < 0)
      snprintf(msg, (size_t)length + 1, "%s", fb); /* GCOVR_EXCL_LINE */
   return msg;
}

static void
PushFormattedMessage(char *msg)
{
   if (!msg) return;
   if (g_error_state.msg_count == g_error_state.msg_cap)
   {
      size_t new_cap = g_error_state.msg_cap ? g_error_state.msg_cap * 2 : 8;
      char **grown   = (char **)realloc(g_error_state.msgs, new_cap * sizeof(*grown));
      if (!grown)
      {
         free(msg);           /* GCOVR_EXCL_LINE */
         RecordMessageDrop(); /* GCOVR_EXCL_LINE */
         return;              /* GCOVR_EXCL_LINE */
      }
      g_error_state.msgs    = grown;
      g_error_state.msg_cap = new_cap;
   }
   g_error_state.msgs[g_error_state.msg_count++] = msg;
}

void
hypredrv_ErrorCodeSet(hypredrv_error_t code)
{
   g_error_state.code |= (uint32_t)code;
   ErrorCodeCountIncrement(code);
}

void
hypredrv_ErrorAdoptMask(uint32_t mask)
{
   for (uint32_t i = 0; i < ERROR_CODE_NUM_ENTRIES; i++)
      if (mask & (1u << i))
      {
         g_error_state.code |= 1u << i;
         if (!g_error_state.code_count[i]) g_error_state.code_count[i] = 1;
      }
}

static uint32_t
ErrorFailV(hypredrv_error_t code, const char *fmt, va_list args)
{
   hypredrv_ErrorCodeSet(code);
   if (fmt) PushFormattedMessage(FormatMessageV(fmt, args));
   return (uint32_t)code;
}

uint32_t
hypredrv_ErrorFail(hypredrv_error_t code, const char *fmt, ...)
{
   va_list args;
   va_start(args, fmt);
   uint32_t rc = ErrorFailV(code, fmt, args);
   va_end(args);
   return rc;
}

uint32_t
hypredrv_AllocationFailure(const char *format, ...)
{
   va_list args;
   va_start(args, format);
   uint32_t rc = ErrorFailV(ERROR_ALLOCATION, format, args);
   va_end(args);
   return rc;
}

// clang-format off
uint32_t hypredrv_ErrorCodeGet(void) { return g_error_state.code; }
bool hypredrv_ErrorCodeActive(void) { return g_error_state.code != ERROR_NONE; }
void hypredrv_ErrorReportSetCollective(bool c) { g_error_state.collective_report = c; }
bool hypredrv_ErrorReportIsCollective(void) { return g_error_state.collective_report; }
// clang-format on

void
hypredrv_SafeCallHandleError(uint32_t error_code, MPI_Comm comm, const char *file,
                             int line, const char *func)
{
   /* GCOVR_EXCL_BR_START */
   if (!error_code) return;
   bool collective = g_error_state.collective_report;
   int  myid       = 0;
   if (collective) MPI_Comm_rank(comm, &myid);
   if (!collective || !myid)
   {
      (void)fprintf(stderr, "At %s:%d in %s():\n", file, line, func);
      hypredrv_ErrorCodeDescribe(error_code);
      hypredrv_ErrorMsgPrint();
      hypredrv_ErrorMsgClear();
      hypredrv_ErrorBacktracePrint();
   }
   if (collective) MPI_Barrier(comm);
   const char *debug_env = getenv("HYPREDRV_DEBUG");
   if (debug_env && strcmp(debug_env, "1") == 0)
   {
#ifdef SIGTRAP
      raise(SIGTRAP);
#else
      raise(SIGABRT);
#endif
      return;
   }
   int status = (int)(error_code & 0xffu);
   if (!status) status = EXIT_FAILURE;
   MPI_Abort(comm, status);
   exit(status);
   /* GCOVR_EXCL_BR_STOP */
}

bool
hypredrv_DistributedErrorCodeActive(MPI_Comm comm)
{
   uint32_t flag = 0, code = g_error_state.code;
   MPI_Allreduce(&code, &flag, 1, MPI_UINT32_T, MPI_BOR, comm);
   return flag != ERROR_NONE;
}

static char *
SerializeMessages(uint64_t *size_out)
{
   *size_out = 0;
   if (!g_error_state.msg_count) return NULL;
   size_t total = 0;
   for (size_t i = 0; i < g_error_state.msg_count; i++)
      total += strlen(g_error_state.msgs[i]) + 1;
   char *buf = (char *)malloc(total);
   if (!buf) return NULL; /* GCOVR_EXCL_LINE */
   for (size_t i = 0, pos = 0; i < g_error_state.msg_count; i++)
   {
      size_t len = strlen(g_error_state.msgs[i]) + 1;
      memcpy(buf + pos, g_error_state.msgs[i], len);
      pos += len;
   }
   *size_out = (uint64_t)total;
   return buf;
}

static void
ApplySynchronizedState(uint32_t global_code, uint32_t root_code, const char *buf,
                       size_t buf_size)
{
   hypredrv_ErrorStateReset();
   hypredrv_ErrorAdoptMask(global_code);
   for (size_t off = 0; buf && off < buf_size;)
   {
      const char *msg = buf + off;
      const char *nul = (const char *)memchr(msg, '\0', buf_size - off);
      size_t      len = nul ? (size_t)(nul - msg) : (buf_size - off);
      if (len > 0) hypredrv_ErrorMsgAdd("%.*s", (int)len, msg);
      off += len + 1;
   }
   uint32_t extra = g_error_state.msg_count ? (global_code & ~root_code) : global_code;
   if (extra != ERROR_NONE) hypredrv_ErrorCodeDescribe(extra);
}

bool
hypredrv_DistributedErrorStateSync(MPI_Comm comm)
{
   uint32_t local_code = g_error_state.code, global_code = ERROR_NONE;
   MPI_Allreduce(&local_code, &global_code, 1, MPI_UINT32_T, MPI_BOR, comm);
   if (global_code == ERROR_NONE) return false;

   int myid = 0, root = INT_MAX;
   MPI_Comm_rank(comm, &myid);
   int candidate = local_code ? myid : INT_MAX;
   MPI_Allreduce(&candidate, &root, 1, MPI_INT, MPI_MIN, comm);
   if (root == INT_MAX) root = 0; /* GCOVR_EXCL_LINE */

   uint32_t root_code = (myid == root) ? local_code : ERROR_NONE;
   MPI_Bcast(&root_code, 1, MPI_UINT32_T, root, comm);

   uint64_t text_size = 0;
   char    *text      = (myid == root) ? SerializeMessages(&text_size) : NULL;
   if (text_size > (uint64_t)INT_MAX)
   {
      free(text);
      text      = NULL;
      text_size = 0;
   }
   MPI_Bcast(&text_size, 1, MPI_UINT64_T, root, comm);
   if (text_size > 0)
   {
      if (myid != root) text = (char *)malloc((size_t)text_size);
      char sink[256] = {0};
      for (size_t offset = 0; offset < (size_t)text_size;)
      {
         size_t rem   = (size_t)text_size - offset;
         int    chunk = (int)(rem > sizeof(sink) ? sizeof(sink) : rem);
         MPI_Bcast(text ? text + offset : sink, chunk, MPI_CHAR, root, comm);
         offset += (size_t)chunk;
      }
   }
   ApplySynchronizedState(global_code, root_code, text, text ? (size_t)text_size : 0u);
   free(text);
   return true;
}

void
hypredrv_ErrorCodeDescribe(uint32_t code)
{
   static const struct
   {
      const char      *text;
      hypredrv_error_t bit;
      bool             counted;
   } k_descs[] = {
      {"invalid indentation", ERROR_YAML_INVALID_INDENT, true},
      {"invalid divisor", ERROR_YAML_INVALID_DIVISOR, true},
      {"invalid key", ERROR_INVALID_KEY, true},
      {"invalid value", ERROR_INVALID_VAL, true},
      {"unexpected value", ERROR_UNEXPECTED_VAL, true},
      {"possibly invalid value", ERROR_MAYBE_INVALID_VAL, true},
      {"Missing dofmap info needed by MGR!", ERROR_MISSING_DOFMAP, false},
      {"HYPREDRV object is not set properly!!", ERROR_UNKNOWN_HYPREDRV_OBJ, false},
      {"HYPREDRV is not initialized!!", ERROR_HYPREDRV_NOT_INITIALIZED, false},
      {"HYPRE internal error", ERROR_HYPRE_INTERNAL, true}};
   for (size_t i = 0; i < sizeof(k_descs) / sizeof(k_descs[0]); i++)
   {
      if (!(code & (uint32_t)k_descs[i].bit)) continue;
      if (k_descs[i].counted)
         hypredrv_ErrorMsgAddCodeWithCount(k_descs[i].bit, k_descs[i].text);
      else hypredrv_ErrorMsgAdd("%s", k_descs[i].text);
   }
}

void
hypredrv_ErrorCodeReset(uint32_t code)
{
   for (uint32_t i = 0; i < ERROR_CODE_NUM_ENTRIES; i++)
      if (code & (1u << i))
      {
         g_error_state.code &= ~(1u << i);
         g_error_state.code_count[i] = 0;
      }
}

void
hypredrv_ErrorCodeResetAll(void)
{
   hypredrv_ErrorCodeReset(0xFFFFFFFFu);
   g_error_state.collective_report = false;
}

void
hypredrv_ErrorStateReset(void)
{
   hypredrv_ErrorMsgClear();
   hypredrv_ErrorCodeResetAll();
}

void
hypredrv_ErrorMsgAdd(const char *format, ...)
{
   va_list args;
   va_start(args, format);
   PushFormattedMessage(FormatMessageV(format, args));
   va_end(args);
}

void
hypredrv_ErrorMsgAddUnique(const char *format, ...)
{
   va_list args;
   va_start(args, format);
   char *msg = FormatMessageV(format, args);
   va_end(args);
   if (!msg) return;
   for (size_t i = 0; i < g_error_state.msg_count; i++)
      if (!strcmp(g_error_state.msgs[i], msg))
      {
         free(msg);
         return;
      }
   PushFormattedMessage(msg);
}

void
hypredrv_ErrorMsgAddCodeWithCount(hypredrv_error_t code, const char *suffix)
{
   int      idx   = ErrorCodeToIndex((uint32_t)code);
   uint32_t count = idx >= 0 ? g_error_state.code_count[idx] : 0u;
   hypredrv_ErrorMsgAdd("Found %d %s%s!", (int)count, suffix ? suffix : "(null)",
                        count > 1 ? "s" : "");
}

// clang-format off
#define ERR_ADD_STR(fn, fmt) \
   void fn(const char *s) { hypredrv_ErrorMsgAdd((fmt), s ? s : "(null)"); }
ERR_ADD_STR(hypredrv_ErrorMsgAddMissingKey, "Missing key: %s")
ERR_ADD_STR(hypredrv_ErrorMsgAddExtraKey, "Extra (unused) key: %s")
ERR_ADD_STR(hypredrv_ErrorMsgAddUnexpectedVal, "Unexpected value associated with %s key")
ERR_ADD_STR(hypredrv_ErrorMsgAddInvalidFilename, "Invalid filename: %s")
// clang-format on

void
hypredrv_ErrorMsgPrint(void)
{
   static const char k_bar[] = "========================================================="
                               "===========================";
   fprintf(stderr, "%s\n                                HYPREDRIVE Failure!!!\n%s\n",
           k_bar, k_bar);
   if (!g_error_state.msg_count && !g_error_state.dropped_msg_count) return;
   fprintf(stderr, "\nError details:\n");
   /* GCOVR_EXCL_START */
   if (g_error_state.dropped_msg_count > 0)
      fprintf(stderr, "  --> Dropped %u error message%s due to allocation failure.\n",
              g_error_state.dropped_msg_count,
              g_error_state.dropped_msg_count > 1 ? "s" : "");
   /* GCOVR_EXCL_STOP */
   for (size_t i = g_error_state.msg_count; i-- > 0;)
      fprintf(stderr, "  --> %s\n", g_error_state.msgs[i]);
   fprintf(stderr, "\n%s\n\n", k_bar);
}

void
hypredrv_ErrorMsgClear(void)
{
   for (size_t i = 0; i < g_error_state.msg_count; i++) free(g_error_state.msgs[i]);
   free(g_error_state.msgs);
   g_error_state.msgs              = NULL;
   g_error_state.msg_count         = 0;
   g_error_state.msg_cap           = 0;
   g_error_state.dropped_msg_count = 0;
}

static void *
AllocationCheck(void *ptr, const char *what)
{
   if (!ptr)
      hypredrv_AllocationFailure("Failed to allocate %s", what); /* GCOVR_EXCL_BR_LINE */
   return ptr;
}

void *
hypredrv_Calloc(size_t count, size_t size, const char *what)
{
   void *ptr = (!size || count <= SIZE_MAX / size)
                  ? calloc(count ? count : 1u, size ? size : 1u)
                  : NULL;
   return AllocationCheck(ptr, what);
}

void *
hypredrv_Malloc(size_t size, const char *what)
{
   return AllocationCheck(malloc(size ? size : 1u), what);
}
