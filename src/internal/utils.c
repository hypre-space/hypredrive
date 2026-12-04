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
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#endif
#include "internal/containers.h"

bool
hypredrv_ParseInt(const char *text, int *value)
{
   char *end = NULL;
   long  parsed;

   if (!text || !value)
   {
      return false;
   }
   errno  = 0;
   parsed = strtol(text, &end, 10);
   if (end == text || end[strspn(end, " \t\r\n\f\v")] != '\0' || errno == ERANGE ||
       parsed < INT_MIN || parsed > INT_MAX)
   {
      return false;
   }
   *value = (int)parsed;
   return true;
}

/* Parse at the destination width so both rounding and range errors match the
 * requested field. A failed conversion leaves its storage untouched. */
bool
hypredrv_ParseReal(const char *text, size_t size, void *value)
{
   union
   {
      float       f;
      double      d;
      long double ld;
   } parsed;
   char *end = NULL;
   if (!text || !value ||
       (size != sizeof(float) && size != sizeof(double) && size != sizeof(long double)))
      return false;
#if defined(__linux__) && defined(HYPRE_USING_FPE_TRAP)
   fenv_t env;
   if (feholdexcept(&env) != 0) return false;
#endif
   errno = 0;
   int finite;
   if (size == sizeof(float))
   {
      parsed.f = strtof(text, &end);
      finite   = hypredrv_FloatIsFinite(parsed.f);
   }
   else if (size == sizeof(double))
   {
      parsed.d = strtod(text, &end);
      finite   = hypredrv_DoubleIsFinite(parsed.d);
   }
   else
   {
      parsed.ld = strtold(text, &end);
      finite    = isfinite(parsed.ld);
   }
   int range_error = errno == ERANGE;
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
hypredrv_RanksAgreeOnInts(MPI_Comm comm, const int *values, int count)
{
   int agree = 1;
   while (count > 0)
   {
      int root[16];
      int n = count < 16 ? count : 16;
      memcpy(root, values, (size_t)n * sizeof(int));
      if (MPI_Bcast(root, n, MPI_INT, 0, comm) != MPI_SUCCESS ||
          memcmp(root, values, (size_t)n * sizeof(int)) != 0)
         agree = 0;
      values += n;
      count -= n;
   }
   return MPI_Allreduce(MPI_IN_PLACE, &agree, 1, MPI_INT, MPI_MIN, comm) == MPI_SUCCESS &&
          agree;
}

/* Local calls only record failures. Each builder reaches the next collective
 * agreement point before any rank can leave its current construction phase. */
uint32_t
hypredrv_RecordHypreError(const char *label, HYPRE_Int code)
{
   if (code)
   {
      char message[HYPRE_MAX_MSG_LEN];
      HYPRE_DescribeError(code, message);
      hypredrv_ErrorCodeSet(ERROR_HYPRE_INTERNAL);
      hypredrv_ErrorMsgAdd("%s: HYPRE call failed: %s", label, message);
      return ERROR_HYPRE_INTERNAL;
   }
   return ERROR_NONE;
}

/*-----------------------------------------------------------------------------
 * hypredrv_HypreClearConvergenceErrors / hypredrv_HypreConsumeErrors
 *-----------------------------------------------------------------------------*/

void
hypredrv_HypreClearConvergenceErrors(void)
{
   HYPRE_Int hypre_error = HYPRE_GetError();

   /* Nested / inexact solvers often leave HYPRE_ERROR_CONV sticky. Clear that
    * soft failure so it does not poison later hypre calls, but keep any harder
    * error bits for the caller. */
   if (hypre_error && !(hypre_error & ~HYPRE_ERROR_CONV))
   {
      HYPRE_ClearAllErrors();
   }
}

uint32_t
hypredrv_HypreConsumeErrors(MPI_Comm comm)
{
   (void)comm; /* Diagnostics are local on older hypre releases. */
   HYPRE_Int hypre_error = HYPRE_GetError();
   HYPRE_Int hard_error  = hypre_error & ~(HYPRE_ERROR_CONV | HYPRE_ERROR_ARG);

#if HYPRE_CHECK_MIN_VERSION(22900, 0)
   int local_hard_error  = hard_error != 0;
   int global_hard_error = 0;
   MPI_Allreduce(&local_hard_error, &global_hard_error, 1, MPI_INT, MPI_LOR, comm);
#endif

   if (!hypre_error)
   {
#if HYPRE_CHECK_MIN_VERSION(23300, 0)
      /* HYPRE routines can raise and then clear an error internally. Discard
       * any diagnostics retained by print mode 1 even when no sticky flag is
       * left for us to consume. */
      HYPRE_ClearErrorMessages();
#endif
#if HYPRE_CHECK_MIN_VERSION(22900, 0)
      if (global_hard_error)
      {
         HYPRE_PrintErrorMessages(comm);
         fflush(stderr);
      }
#endif
      return ERROR_NONE;
   }

   if (hard_error)
   {
      char hypre_err_msg[HYPRE_MAX_MSG_LEN];
      fprintf(stderr, "[HYPREDRV] HYPRE hard error flags=0x%x, argument=%d\n",
              (unsigned)hypre_error, (int)HYPRE_GetErrorArg());
      fflush(stderr);
      HYPRE_DescribeError(hypre_error, hypre_err_msg);
      hypredrv_ErrorCodeSet(ERROR_HYPRE_INTERNAL);
      hypredrv_ErrorMsgAddUnique("HYPRE reported error 0x%x: %s", (unsigned)hypre_error,
                                 hypre_err_msg);
   }
#if HYPRE_CHECK_MIN_VERSION(22900, 0)
   /* HYPRE_PrintErrorMessages is collective; print local diagnostics only
    * after all ranks have agreed that at least one hard error occurred. */
   if (global_hard_error)
   {
      HYPRE_PrintErrorMessages(comm);
      fflush(stderr);
   }
#endif
#if HYPRE_CHECK_MIN_VERSION(23300, 0)
   /* HYPRE_ClearErrorMessages was added in 2.33.0. Clear both soft-warning
    * diagnostics and the hard-error messages printed above. */
   HYPRE_ClearErrorMessages();
#endif

   /* Consume the sticky hypre state after preserving every hard error in
    * HypreDrive's error state. Convergence failures and argument-flag warnings
    * (for example ILUT's usable zero-row factorization) remain soft results. */
   HYPRE_ClearAllErrors();
   return hard_error ? ERROR_HYPRE_INTERNAL : ERROR_NONE;
}

/*-----------------------------------------------------------------------------
 * hypredrv_StrToLowerCase
 *-----------------------------------------------------------------------------*/

char *
hypredrv_StrToLowerCase(char *str)
{
   if (!str)
   {
      return str;
   }
   for (int i = 0; str[i]; i++)
   {
      str[i] = (char)tolower((unsigned char)str[i]);
   }
   return str;
}

/*-----------------------------------------------------------------------------
 * hypredrv_StrTrim
 *-----------------------------------------------------------------------------*/

char *
hypredrv_StrTrim(char *str)
{
   if (!str)
   {
      return NULL;
   }

   for (int i = (int)strlen(str) - 1; i >= 0 && str[i] == ' '; i--)
   {
      str[i] = '\0';
   }

   return str;
}

/*-----------------------------------------------------------------------------
 * hypredrv_TrimTrailingWhitespace
 *-----------------------------------------------------------------------------*/

void
hypredrv_TrimTrailingWhitespace(char *str)
{
   if (!str)
   {
      return;
   }

   size_t len = strlen(str);
   while (len > 0 && isspace((unsigned char)str[len - 1]))
   {
      str[--len] = '\0';
   }
}

/*-----------------------------------------------------------------------------
 * hypredrv_NormalizeWhitespace
 *-----------------------------------------------------------------------------*/

void
hypredrv_NormalizeWhitespace(char *str)
{
   if (!str)
   {
      return;
   }

   char *src       = str;
   char *dst       = str;
   int   saw_space = 0;

   while (*src)
   {
      unsigned char c = (unsigned char)*src++;
      if (isspace(c))
      {
         saw_space = 1;
         continue;
      }

      if (saw_space && dst != str)
      {
         *dst++ = ' ';
      }
      *dst++    = (char)c;
      saw_space = 0;
   }
   *dst = '\0';
}

/*-----------------------------------------------------------------------------
 * hypredrv_BinaryPathPrefixIsSafe
 *-----------------------------------------------------------------------------*/

int
hypredrv_BinaryPathPrefixIsSafe(const char *prefix)
{
   size_t len;

   if (!prefix || prefix[0] == '\0')
   {
      return 0;
   }
   len = strlen(prefix);
   if (len == 0 || len >= (size_t)MAX_FILENAME_LENGTH)
   {
      return 0;
   }
   if (strstr(prefix, "..") != NULL)
   {
      return 0;
   }
   return 1;
}

uint32_t
hypredrv_PartFilesInit(hypredrv_PartFiles *files, MPI_Comm comm, const char *prefix,
                       uint64_t num_parts)
{
   int      rank, size;
   uint64_t local_parts;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &size);
   files->prefix = prefix;
   hypredrv_MultipartRange(num_parts, size, rank, &files->first, &local_parts);
   if (num_parts < (uint64_t)size || local_parts > UINT32_MAX)
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_ErrorMsgAdd("Invalid number of parts!");
   }
   if (!hypredrv_BinaryPathPrefixIsSafe(prefix))
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_ErrorMsgAdd("Invalid binary data path prefix");
   }
   return hypredrv_DistributedErrorStateSync(comm) ? 0 : (uint32_t)local_parts;
}

FILE *
hypredrv_PartFileOpen(hypredrv_PartFiles *files, uint32_t part, uint64_t *header,
                      size_t words)
{
   snprintf(files->filename, sizeof(files->filename), "%s.%05llu.bin", files->prefix,
            (unsigned long long)files->first + part);
   FILE *fp = fopen(files->filename, "rb");
   if (!fp)
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_NOT_FOUND);
      hypredrv_ErrorMsgAddInvalidFilename(files->filename);
   }
   else if (fread(header, sizeof(*header), words, fp) != words)
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_ErrorMsgAdd("Could not read header from %s", files->filename);
      fclose(fp);
      fp = NULL;
   }
   return fp;
}

/* Reads `count` entries of `width` bytes into a new array (*out). */
int
hypredrv_PartFileRead(FILE *fp, uint64_t count, uint64_t width, void **out,
                      const char *what, const char *filename)
{
   *out = NULL;
   if (count == 0)
   {
      return 1;
   }
   if (!width || count > SIZE_MAX / width)
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_ErrorMsgAdd("Invalid %s size in %s", what, filename);
      return 0;
   }
   *out = hypredrv_Malloc((size_t)count * (size_t)width, what);
   if (!*out) return 0;
   if (fread(*out, (size_t)width, (size_t)count, fp) != count)
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_ErrorMsgAdd("Could not read %s from %s", what, filename);
      free(*out);
      *out = NULL;
      return 0;
   }
   return 1;
}

/* Each part fits the local IJ type. The concatenated local range and the
 * global exclusive end must also fit before HYPRE sizes its storage. */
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
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_ErrorMsgAdd("Multipart row count exceeds the HYPRE index range");
   }
   if (hypredrv_DistributedErrorStateSync(comm)) return false;
   *first = (HYPRE_BigInt)(end - local_rows);
   *last  = (HYPRE_BigInt)end - 1;
   return true;
}

static int
FormatPartitionFilename(char *filename, size_t filename_size, const char *prefix,
                        int partition, int binary)
{
   const char *extension = binary ? ".bin" : "";
   int         written =
      snprintf(filename, filename_size, "%s.%05d%s", prefix, partition, extension);

   return written >= 0 && (size_t)written < filename_size;
}

/*-----------------------------------------------------------------------------
 * hypredrv_FopenCreateRestricted
 *
 * Create or open for write with mode 0600 (subject to umask). binary: use "wb"/"ab".
 *-----------------------------------------------------------------------------*/

FILE *
hypredrv_FopenCreateRestricted(const char *path, int append, int binary)
{
   int         fd;
   int         flags = O_WRONLY | O_CREAT;
   const char *fdmode;

   if (!path || path[0] == '\0')
   {
      return NULL;
   }
   if (append)
   {
      flags |= O_APPEND;
   }
   else
   {
      flags |= O_TRUNC;
   }
   fd = open(path, flags, 0600);
   if (fd < 0)
   {
      return NULL;
   }
   if (append)
   {
      fdmode = binary ? "ab" : "a";
   }
   else
   {
      fdmode = binary ? "wb" : "w";
   }
   {
      FILE *fp = fdopen(fd, fdmode);
      if (!fp)
      {
         (void)close(fd);
         return NULL;
      }
      return fp;
   }
}

/* Whether partition `partition` of `prefix` exists (binary: with ".bin"). */
static int
PartitionFileExists(const char *prefix, int partition, int binary)
{
   char  filename[MAX_FILENAME_LENGTH] = {0};
   FILE *fp                            = NULL;

   if (!FormatPartitionFilename(filename, sizeof(filename), prefix, partition, binary))
   {
      return 0;
   }
   fp = fopen(filename, "r");
   if (!fp)
   {
      return 0;
   }
   fclose(fp);

   return 1;
}

/*-----------------------------------------------------------------------------
 * hypredrv_CheckBinaryDataExists
 *-----------------------------------------------------------------------------*/

int
hypredrv_CheckBinaryDataExists(const char *prefix)
{
   return hypredrv_BinaryPathPrefixIsSafe(prefix) && PartitionFileExists(prefix, 0, 1);
}

/*-----------------------------------------------------------------------------
 * hypredrv_CountNumberOfPartitions
 *-----------------------------------------------------------------------------*/

int
hypredrv_CountNumberOfPartitions(const char *prefix)
{
   int num_files = 0;

   if (prefix == NULL || !hypredrv_BinaryPathPrefixIsSafe(prefix))
   {
      return 0;
   }

   while (PartitionFileExists(prefix, num_files, 1) ||
          PartitionFileExists(prefix, num_files, 0))
   {
      num_files++;
   }

   return num_files;
}

/*-----------------------------------------------------------------------------
 * hypredrv_ComputeNumberOfDigits
 *-----------------------------------------------------------------------------*/

int
hypredrv_ComputeNumberOfDigits(int number)
{
   int ndigits = 0;

   while (number)
   {
      number /= 10;
      ndigits++;
   }

   return ndigits;
}

/*-----------------------------------------------------------------------------
 * hypredrv_SplitFilename
 *-----------------------------------------------------------------------------*/

void
hypredrv_SplitFilename(const char *filename, char **dirname_ptr, char **basename_ptr)
{
   const char *last_slash = strrchr(filename, '/');
#ifdef _WIN32
   const char *last_backslash = strrchr(filename, '\\');
   if (last_backslash && (!last_slash || last_backslash > last_slash))
   {
      last_slash = last_backslash;
   }
#endif
   char *dirname  = NULL;
   char *basename = NULL;

   if (last_slash != NULL)
   {
      /* Allocate memory and copy dirname */
      int dirname_length = (int)(last_slash - filename);
      if (dirname_length == 0)
      {
         dirname_length = 1; /* Preserve the filesystem root. */
      }
#ifdef _WIN32
      else if (dirname_length == 2 && filename[1] == ':')
      {
         dirname_length = 3; /* Preserve a drive root (C:\\). */
      }
#endif

      dirname = (char *)malloc((size_t)dirname_length + 1);
      if (dirname)
      {
         snprintf(dirname, (size_t)dirname_length + 1, "%.*s", dirname_length, filename);
      }

      /* Allocate memory and copy basename */
      basename = (char *)malloc(strlen(last_slash + 1) + 1);
      if (basename)
      {
         snprintf(basename, strlen(last_slash + 1) + 1, "%s", last_slash + 1);
      }
   }
   else
   {
      /* No slash found, assume current directory and filename is the basename */
      dirname  = strdup(".");
      basename = strdup(filename);
   }

   /* Set output pointers */
   *dirname_ptr  = dirname;
   *basename_ptr = basename;
}

/*-----------------------------------------------------------------------------
 * hypredrv_CombineFilename
 *-----------------------------------------------------------------------------*/

void
hypredrv_CombineFilename(const char *dirname, const char *basename, char **filename_ptr)
{
   size_t length   = 0;
   char  *filename = NULL;

   /* Compute filename length. +2 for the slash and null terminator */
   length = strlen(dirname) + strlen(basename) + 2;

   /* Allocate space for the filename */
   filename = (char *)malloc(length);

   /* Combine dirname and basename */
   if (filename != NULL)
   {
      snprintf(filename, length, "%s", dirname);

      /* Add a slash only if dirname is not empty and does not already end in a slash */
      if (dirname[0] != '\0' && dirname[strlen(dirname) - 1] != '/')
      {
         strncat(filename, "/", length - strlen(filename) - 1);
      }

      strncat(filename, basename, length - strlen(filename) - 1);
   }

   /* Set output pointer */
   *filename_ptr = filename;
}

/*-----------------------------------------------------------------------------
 * hypredrv_Realpath
 *
 * Resolve an existing path and return a newly allocated canonical spelling.
 * MinGW does not provide the POSIX realpath(path, NULL) extension, so use the
 * corresponding CRT routine there and normalize its directory separators for
 * the path-security checks shared with Unix.
 *-----------------------------------------------------------------------------*/

char *
hypredrv_Realpath(const char *path)
{
   if (!path)
   {
      return NULL;
   }

#ifdef _WIN32
   if (_access(path, 0) != 0)
   {
      return NULL;
   }

   char *resolved = _fullpath(NULL, path, 0);
   if (resolved)
   {
      for (char *p = resolved; *p; p++)
      {
         if (*p == '\\')
         {
            *p = '/';
         }
      }
   }
   return resolved;
#else
   return realpath(path, NULL);
#endif
}

/*-----------------------------------------------------------------------------
 * hypredrv_Mkdtemp
 *
 * Create a unique temporary directory from a template ending in XXXXXX.
 *-----------------------------------------------------------------------------*/

char *
hypredrv_Mkdtemp(char *path_template)
{
   if (!path_template)
   {
      return NULL;
   }

#ifdef _WIN32
   size_t length = strlen(path_template);
   if (length < 6 || strcmp(path_template + length - 6, "XXXXXX") != 0)
   {
      return NULL;
   }
   if (_mktemp_s(path_template, length + 1) != 0 || _mkdir(path_template) != 0)
   {
      return NULL;
   }
   return path_template;
#else
   return mkdtemp(path_template);
#endif
}

/*-----------------------------------------------------------------------------
 * hypredrv_IsYAMLFilename
 *
 * Returns true if string is a filename (no spaces) with a YAML extension
 * (.yaml or .yml)
 *-----------------------------------------------------------------------------*/

bool
hypredrv_IsYAMLFilename(const char *str)
{
   if (!str || *str == '\0')
   {
      return false;
   }

   /* Check for spaces - filenames should not contain spaces */
   if (strchr(str, ' ') != NULL)
   {
      return false;
   }

   const char *dot = strrchr(str, '.');
   if (!dot || dot == str)
   {
      return false;
   }

   /* Check for .yaml or .yml extension */
   const char *ext          = dot + 1;
   char        lower_ext[5] = {0};
   size_t      len          = strlen(ext);
   if (len != 3 && len != 4)
   {
      return false;
   }
   for (size_t i = 0; i < len; i++)
   {
      lower_ext[i] = (char)tolower((unsigned char)ext[i]);
   }
   return (strcmp(lower_ext, "yaml") == 0 || strcmp(lower_ext, "yml") == 0) != 0;
}

bool
hypredrv_PathIsUnderRoot(const char *path, const char *root)
{
   if (!path || !root)
   {
      return false;
   }

   size_t root_len = strlen(root);
   if (root_len == 0 ||
#ifdef _WIN32
       _strnicmp(path, root, root_len) != 0
#else
       strncmp(path, root, root_len) != 0
#endif
   )
   {
      return false;
   }

   /* A root that ends in a separator already establishes the boundary. */
   return (root[root_len - 1] == '/' ||
#ifdef _WIN32
           root[root_len - 1] == '\\' ||
#endif
           path[root_len] == '\0' || path[root_len] == '/' ||
#ifdef _WIN32
           path[root_len] == '\\'
#else
           0
#endif
           ) != 0;
}

static size_t
ConvertDoubleCoefficients(const double *in, HYPRE_Complex *out, size_t count)
{
   size_t i = 0;
   if ((const void *)in == (const void *)out)
   {
      while (i < count && hypredrv_DoubleIsFinite(in[i]))
      {
         i++;
      }
      return i;
   }

   for (; i < count && hypredrv_DoubleIsFinite(in[i]); i++)
   {
#ifdef HYPRE_SINGLE
      if (in[i] > HYPRE_REAL_MAX || in[i] < -HYPRE_REAL_MAX) break;
#endif
      out[i] = (HYPRE_Complex)in[i];
   }
   return i;
}

/* Validate stored coefficients and replace the owned buffer only when the
 * native representation differs. On failure the caller still owns *data. */
bool
hypredrv_ConvertCoefficients(void **data, uint64_t vsize, uint64_t count,
                             const char *kind, const char *label)
{
   const void    *src = *data;
   HYPRE_Complex *out = *data;
   size_t         i   = 0;
#ifndef HYPRE_COMPLEX
   if (vsize != sizeof(*out))
#endif
   {
      out = hypredrv_Calloc((size_t)count, sizeof(*out), "converted coefficients");
      if (!out) return false;
   }

   /* One loop per stored width: the finiteness test and copy stay branch-free. */
   if (vsize == sizeof(float))
   {
      const float *in = (const float *)src;
      for (; i < (size_t)count && hypredrv_FloatIsFinite(in[i]); i++)
      {
         out[i] = (HYPRE_Complex)in[i];
      }
   }
#ifdef HYPRE_LONG_DOUBLE
   else if (vsize == sizeof(long double) && vsize != sizeof(double))
   {
      const long double *in = src;
      for (; i < (size_t)count && isfinite(in[i]); i++) out[i] = in[i];
   }
#endif
   else
   {
      i = ConvertDoubleCoefficients(src, out, (size_t)count);
   }
   if (i < (size_t)count)
   {
      hypredrv_ErrorCodeSet(ERROR_FILE_UNEXPECTED_ENTRY);
      hypredrv_ErrorMsgAdd(
         "%s coefficient is non-finite or out of range while reading %s", kind,
         label ? label : "(unknown)");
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

/*-----------------------------------------------------------------------------
 * Formats a diagnostic reason into `reason` (size `reason_size`). Safe to call
 * without a sink (NULL or zero size), so callers need not guard every call.
 *-----------------------------------------------------------------------------*/

void
hypredrv_FormatReason(char *reason, size_t reason_size, const char *fmt, ...)
{
   va_list ap;

   /* GCOVR_EXCL_BR_START */
   if (!reason || reason_size == 0) /* GCOVR_EXCL_BR_STOP */
   {
      return;
   }

   va_start(ap, fmt);
   vsnprintf(reason, reason_size, fmt, ap);
   va_end(ap);
}
