/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/utils.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <string.h>
#if defined(__linux__) && defined(HYPRE_USING_FPE_TRAP)
#include <fenv.h>
#endif
#ifndef _MSC_VER
#include <unistd.h>
#endif
#ifndef _WIN32
#include <sys/wait.h>
#endif
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#endif
#include "internal/containers.h"
#include "logging.h"

bool
hypredrv_ParseInt(const char *text, int *value)
{
   if (!text || !value) return false;
   char *end = NULL;
   errno     = 0;
   long v    = strtol(text, &end, 10);
   if (end == text || end[strspn(end, " \t\r\n\f\v")] != '\0' || errno == ERANGE ||
       v < INT_MIN || v > INT_MAX)
      return false;
   *value = (int)v;
   return true;
}

bool
hypredrv_ParseReal(const char *text, size_t size, void *value)
{
   union
   {
      float       f;
      double      d;
      long double ld;
   } parsed;
   if (!text || !value ||
       (size != sizeof(float) && size != sizeof(double) && size != sizeof(long double)))
      return false;
#if defined(__linux__) && defined(HYPRE_USING_FPE_TRAP)
   fenv_t env;
   if (feholdexcept(&env) != 0) return false;
#endif
   char *end   = NULL;
   errno       = 0;
   bool finite = false;
   if (size == sizeof(float))
   {
      parsed.f = strtof(text, &end);
      finite   = hypredrv_FloatIsFinite(parsed.f) != 0;
   }
   else if (size == sizeof(double))
   {
      parsed.d = strtod(text, &end);
      finite   = hypredrv_DoubleIsFinite(parsed.d) != 0;
   }
   else
   {
      parsed.ld = strtold(text, &end);
      finite    = isfinite(parsed.ld) != 0;
   }
   bool range_error = (errno == ERANGE);
#if defined(__linux__) && defined(HYPRE_USING_FPE_TRAP)
   (void)fesetenv(&env);
#endif
   if (end == text || end[strspn(end, " \t\r\n\f\v")] != '\0' || range_error || !finite)
      return false;
   memcpy(value, &parsed, size);
   return true;
}

bool
hypredrv_ParseDouble(const char *text, double *value)
{
   return hypredrv_ParseReal(text, sizeof(*value), value);
}

bool
hypredrv_CommIntsAgree(MPI_Comm comm, const int *vals, int count)
{
   enum
   {
      CHUNK_SIZE = 256
   };
   int minimum[CHUNK_SIZE], maximum[CHUNK_SIZE];
   while (count > 0)
   {
      int n = (count < CHUNK_SIZE) ? count : CHUNK_SIZE;
      MPI_Allreduce(vals, minimum, n, MPI_INT, MPI_MIN, comm);
      MPI_Allreduce(vals, maximum, n, MPI_INT, MPI_MAX, comm);
      if (memcmp(minimum, maximum, (size_t)n * sizeof(int)) != 0) return false;
      vals += n;
      count -= n;
   }
   return true;
}

uint32_t
hypredrv_RecordHypreError(const char *label, HYPRE_Int code)
{
   if (!code) return ERROR_NONE;
   char message[HYPRE_MAX_MSG_LEN];
   HYPRE_DescribeError(code, message);
   return hypredrv_ErrorFail(ERROR_HYPRE_INTERNAL, "%s: HYPRE call failed: %s", label,
                             message);
}

void
hypredrv_HypreClearConvergenceErrors(void)
{
   HYPRE_Int e = HYPRE_GetError();
   if (e && !(e & ~HYPRE_ERROR_CONV)) HYPRE_ClearAllErrors();
}

/* Turns hypre's global error flag into hypredrive errors and clears it. Convergence
 * flags are expected and dropped. An argument flag that names an argument (hypre stores
 * the index in bits 3-7 of the flag) is a hard error like any other flag. A bare
 * argument flag, which some hypre setup paths raise for inputs they then handle, does
 * not fail the call but is reported as a warning, with hypre's message where it keeps
 * one, so a rejected parameter in an assembly or read does not go unnoticed. */
uint32_t
hypredrv_HypreConsumeErrors(MPI_Comm comm)
{
   HYPRE_Int hypre_error = HYPRE_GetError();
   HYPRE_Int hard_error  = hypre_error & ~(HYPRE_ERROR_CONV | HYPRE_ERROR_ARG);
   HYPRE_Int arg_error   = hypre_error & HYPRE_ERROR_ARG;
#if HYPRE_CHECK_MIN_VERSION(22900, 0)
   int local_report = hard_error || arg_error, global_report = 0;
   MPI_Allreduce(&local_report, &global_report, 1, MPI_INT, MPI_LOR, comm);
#endif
   if (hard_error)
   {
      char msg[HYPRE_MAX_MSG_LEN];
      fprintf(stderr, "[HYPREDRV] HYPRE hard error flags=0x%x, argument=%d\n",
              (unsigned)hypre_error, (int)HYPRE_GetErrorArg());
      fflush(stderr);
      HYPRE_DescribeError(hypre_error, msg);
      hypredrv_ErrorCodeSet(ERROR_HYPRE_INTERNAL);
      hypredrv_ErrorMsgAddUnique("HYPRE reported error 0x%x: %s", (unsigned)hypre_error,
                                 msg);
   }
   else if (arg_error && hypredrv_LogRankFromComm(comm) <= 0)
   {
      fprintf(stderr,
              "WARNING: HYPRE reported an argument error (flags=0x%x); continuing\n",
              (unsigned)hypre_error);
      fflush(stderr);
   }
#if HYPRE_CHECK_MIN_VERSION(22900, 0)
   if (global_report)
   {
      HYPRE_PrintErrorMessages(comm);
      fflush(stderr);
   }
#endif
#if HYPRE_CHECK_MIN_VERSION(23300, 0)
   HYPRE_ClearErrorMessages();
#endif
   if (hypre_error) HYPRE_ClearAllErrors();
   return hard_error ? ERROR_HYPRE_INTERNAL : ERROR_NONE;
}

char *
hypredrv_StrToLowerCase(char *str)
{
   for (char *p = str; p && *p; p++) *p = (char)tolower((unsigned char)*p);
   return str;
}

char *
hypredrv_StrTrim(char *str)
{
   if (!str) return NULL;
   size_t len = strlen(str);
   while (len > 0 && str[len - 1] == ' ') str[--len] = '\0';
   return str;
}

void
hypredrv_TrimTrailingWhitespace(char *str)
{
   if (!str) return;
   size_t len = strlen(str);
   while (len > 0 && isspace((unsigned char)str[len - 1])) str[--len] = '\0';
}

void
hypredrv_NormalizeWhitespace(char *str)
{
   if (!str) return;
   char *src = str, *dst = str;
   bool  saw_space = false;
   while (*src)
   {
      unsigned char c = (unsigned char)*src++;
      if (isspace(c))
      {
         saw_space = true;
         continue;
      }
      if (saw_space && dst != str) *dst++ = ' ';
      *dst++    = (char)c;
      saw_space = false;
   }
   *dst = '\0';
}

int
hypredrv_BinaryPathPrefixIsSafe(const char *prefix)
{
   return prefix && prefix[0] && strlen(prefix) < (size_t)MAX_FILENAME_LENGTH &&
          !strstr(prefix, "..");
}

static bool
FormatPartFilename(char *buf, size_t buf_size, const char *prefix, uint64_t part,
                   bool binary)
{
   int n = snprintf(buf, buf_size, "%s.%05llu%s", prefix, (unsigned long long)part,
                    (binary) ? ".bin" : "");
   return (bool)(n >= 0 && (size_t)n < buf_size);
}

uint32_t
hypredrv_PartFilesInit(hypredrv_PartFiles *files, MPI_Comm comm, const char *prefix,
                       uint64_t num_parts)
{
   int      rank = 0, size = 1;
   uint64_t local_parts = 0;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &size);
   files->prefix = prefix;
   hypredrv_MultipartRange(num_parts, size, rank, &files->first, &local_parts);
   if (num_parts < (uint64_t)size || local_parts > UINT32_MAX)
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY, "Invalid number of parts!");
   if (!hypredrv_BinaryPathPrefixIsSafe(prefix))
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY, "Invalid binary data path prefix");
   return hypredrv_DistributedErrorStateSync(comm) ? 0u : (uint32_t)local_parts;
}

FILE *
hypredrv_PartFileOpen(hypredrv_PartFiles *files, uint32_t part, uint64_t *header,
                      size_t words)
{
   (void)FormatPartFilename(files->filename, sizeof(files->filename), files->prefix,
                            files->first + part, true);
   FILE *fp = fopen(files->filename, "rb");
   if (!fp)
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_NOT_FOUND);
      hypredrv_ErrorMsgAddInvalidFilename(files->filename);
      return NULL;
   }
   if (fread(header, sizeof(*header), words, fp) != words)
   {
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY, "Could not read header from %s",
                         files->filename);
      fclose(fp);
      return NULL;
   }
   return fp;
}

int
hypredrv_PartFileRead(FILE *fp, uint64_t count, uint64_t width, void **out,
                      const char *what, const char *filename)
{
   *out = NULL;
   if (!count) return 1;
   if (!width || count > SIZE_MAX / width)
   {
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY, "Invalid %s size in %s", what,
                         filename);
      return 0;
   }
   *out = hypredrv_Malloc((size_t)count * (size_t)width, what);
   if (!*out) return 0;
   if (fread(*out, (size_t)width, (size_t)count, fp) != count)
   {
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY, "Could not read %s from %s", what,
                         filename);
      free(*out);
      *out = NULL;
      return 0;
   }
   return 1;
}

bool
hypredrv_PartRowRange(MPI_Comm comm, uint64_t local_rows, HYPRE_BigInt *first,
                      HYPRE_BigInt *last)
{
   uint64_t end = 0;
   MPI_Scan(&local_rows, &end, 1, MPI_UINT64_T, MPI_SUM, comm);
   const uint64_t local_max = (UINT64_C(1) << ((sizeof(HYPRE_Int) * CHAR_BIT) - 1)) - 1;
   const uint64_t global_max =
      (UINT64_C(1) << ((sizeof(HYPRE_BigInt) * CHAR_BIT) - 1)) - 1;
   if (local_rows > local_max || end > global_max || end < local_rows)
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY,
                         "Multipart row count exceeds the HYPRE index range");
   if (hypredrv_DistributedErrorStateSync(comm)) return false;
   *first = (HYPRE_BigInt)(end - local_rows);
   *last  = (HYPRE_BigInt)end - 1;
   return true;
}

FILE *
hypredrv_FopenCreateRestricted(const char *path, int append, int binary)
{
   static const char *const k_modes[4] = {"w", "wb", "a", "ab"};
   if (!path || !path[0]) return NULL;
   int fd = open(path, O_WRONLY | O_CREAT | (append ? O_APPEND : O_TRUNC), 0600);
   if (fd < 0) return NULL;
   FILE *fp = fdopen(fd, k_modes[(append ? 2 : 0) | (binary ? 1 : 0)]);
   if (!fp) (void)close(fd);
   return fp;
}

static bool
PartitionFileExists(const char *prefix, int partition, bool binary)
{
   char filename[MAX_FILENAME_LENGTH];
   if (!FormatPartFilename(filename, sizeof(filename), prefix, (uint64_t)partition,
                           binary))
      return false;
   FILE *fp = fopen(filename, "r");
   if (fp) fclose(fp);
   return (bool)(fp != NULL);
}

int
hypredrv_CheckBinaryDataExists(const char *prefix)
{
   return hypredrv_BinaryPathPrefixIsSafe(prefix) && PartitionFileExists(prefix, 0, true);
}

int
hypredrv_CountNumberOfPartitions(const char *prefix)
{
   if (!hypredrv_BinaryPathPrefixIsSafe(prefix)) return 0;
   int n = 0;
   while (PartitionFileExists(prefix, n, true) || PartitionFileExists(prefix, n, false))
      n++;
   return n;
}

int
hypredrv_ComputeNumberOfDigits(int number)
{
   int ndigits = 0;
   for (; number; number /= 10) ndigits++;
   return ndigits;
}

void
hypredrv_SplitFilename(const char *filename, char **dirname_ptr, char **basename_ptr)
{
   const char *last_slash = strrchr(filename, '/');
#ifdef _WIN32
   const char *last_bs = strrchr(filename, '\\');
   if (last_bs && (!last_slash || last_bs > last_slash)) last_slash = last_bs;
#endif
   if (!last_slash)
   {
      *dirname_ptr  = strdup(".");
      *basename_ptr = strdup(filename);
      return;
   }
   int dlen = (int)(last_slash - filename);
   if (!dlen) dlen = 1;
#ifdef _WIN32
   else if (dlen == 2 && filename[1] == ':') dlen = 3;
#endif
   char *dirname = (char *)malloc((size_t)dlen + 1);
   if (dirname)
   {
      memcpy(dirname, filename, (size_t)dlen);
      dirname[dlen] = '\0';
   }
   *dirname_ptr  = dirname;
   *basename_ptr = strdup(last_slash + 1);
}

void
hypredrv_CombineFilename(const char *dirname, const char *basename, char **filename_ptr)
{
   size_t dir_len     = strlen(dirname);
   bool   needs_slash = (bool)(dir_len > 0 && dirname[dir_len - 1] != '/');
   size_t length      = dir_len + strlen(basename) + (size_t)needs_slash + 1;
   char  *filename    = (char *)malloc(length);
   if (filename)
      snprintf(filename, length, "%s%s%s", dirname, needs_slash ? "/" : "", basename);
   *filename_ptr = filename;
}

char *
hypredrv_Realpath(const char *path)
{
   if (!path) return NULL;
#ifdef _WIN32
   if (_access(path, 0) != 0) return NULL;
   char *resolved = _fullpath(NULL, path, 0);
   for (char *p = resolved; p && *p; p++)
      if (*p == '\\') *p = '/';
   return resolved;
#else
   return realpath(path, NULL);
#endif
}

char *
hypredrv_Mkdtemp(char *path_template)
{
   if (!path_template) return NULL;
#ifdef _WIN32
   size_t len = strlen(path_template);
   if (len < 6 || strcmp(path_template + len - 6, "XXXXXX") != 0 ||
       _mktemp_s(path_template, len + 1) != 0 || _mkdir(path_template) != 0)
      return NULL;
   return path_template;
#else
   return mkdtemp(path_template);
#endif
}

bool
hypredrv_IsYAMLFilename(const char *str)
{
   if (!str || !*str || strchr(str, ' ')) return false;
   const char *dot = strrchr(str, '.');
   return (bool)(dot && dot != str &&
                 (!strcasecmp(dot + 1, "yaml") || !strcasecmp(dot + 1, "yml")));
}

bool
hypredrv_PathIsUnderRoot(const char *path, const char *root)
{
   if (!path || !root) return false;
   size_t root_len = strlen(root);
   if (!root_len) return false;
#ifdef _WIN32
   if (_strnicmp(path, root, root_len) != 0) return false;
   char rlast = root[root_len - 1], pnext = path[root_len];
   return rlast == '/' || rlast == '\\' || pnext == '\0' || pnext == '/' || pnext == '\\';
#else
   if (strncmp(path, root, root_len) != 0) return false;
   return (bool)(root[root_len - 1] == '/' || !path[root_len] || path[root_len] == '/');
#endif
}

static size_t
ConvertDoubleCoefficients(HYPRE_Complex *out, const double *in, size_t count)
{
   size_t i = 0;
   for (; i < count && hypredrv_DoubleIsFinite(in[i]); i++)
   {
#ifdef HYPRE_SINGLE
      if (in[i] > HYPRE_REAL_MAX || in[i] < -HYPRE_REAL_MAX) break;
#endif
      if ((const void *)in != (const void *)out) out[i] = (HYPRE_Complex)in[i];
   }
   return i;
}

bool
hypredrv_ConvertCoefficients(void **data, uint64_t vsize, uint64_t count,
                             const char *kind, const char *label)
{
   const void    *src = *data;
   HYPRE_Complex *out = (HYPRE_Complex *)*data;
   size_t         i   = 0;
#ifndef HYPRE_COMPLEX
   if (vsize != sizeof(*out))
#endif
   {
      out = (HYPRE_Complex *)hypredrv_Calloc((size_t)count, sizeof(*out),
                                             "converted coefficients");
      if (!out) return false;
   }
   if (vsize == sizeof(float))
   {
      const float *in = (const float *)src;
      for (; i < (size_t)count && hypredrv_FloatIsFinite(in[i]); i++)
         out[i] = (HYPRE_Complex)in[i];
   }
#ifdef HYPRE_LONG_DOUBLE
   else if (vsize == sizeof(long double) && vsize != sizeof(double))
   {
      const long double *in = (const long double *)src;
      for (; i < (size_t)count && isfinite(in[i]); i++) out[i] = in[i];
   }
#endif
   else
   {
      i = ConvertDoubleCoefficients(out, (const double *)src, (size_t)count);
   }
   if (i < (size_t)count)
   {
      hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY,
                         "%s coefficient is non-finite or out of range while reading %s",
                         kind, label ? label : "(unknown)");
      if (out != src) free(out);
      return false;
   }
   if (out != src)
   {
      free(*data);
      *data = out;
   }
   return true;
}

#ifndef _WIN32
int
hypredrv_SubprocessOpen(const char *prog, char *const argv[], bool use_path,
                        long *pid_out)
{
   int pipefd[2];
   if (pipe(pipefd) != 0) return -1;
   pid_t pid = fork();
   if (pid < 0)
   {
      close(pipefd[0]);
      close(pipefd[1]);
      return -1;
   }
   if (pid == 0)
   {
      close(pipefd[0]);
      if (dup2(pipefd[1], STDOUT_FILENO) < 0) _Exit(127);
      int devnull = open("/dev/null", O_WRONLY);
      if (devnull >= 0)
      {
         (void)dup2(devnull, STDERR_FILENO);
         close(devnull);
      }
      close(pipefd[1]);
      if (use_path) execvp(prog, argv);
      else execv(prog, argv);
      _Exit(127);
   }
   close(pipefd[1]);
   *pid_out = (long)pid;
   return pipefd[0];
}

bool
hypredrv_SubprocessWait(long pid)
{
   int status = 0;
   while (waitpid((pid_t)pid, &status, 0) < 0)
      if (errno != EINTR) return false;
   return (bool)(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
#endif

void
hypredrv_FormatReason(char *reason, size_t reason_size, const char *fmt, ...)
{
   if (!reason || !reason_size) return;
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(reason, reason_size, fmt, ap);
   va_end(ap);
}
