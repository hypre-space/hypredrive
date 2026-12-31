/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <assert.h>
#include "_hypre_IJ_mv.h"
#include "_hypre_parcsr_mv.h"

#undef PACKAGE_NAME
#undef PACKAGE_BUGREPORT
#undef PACKAGE_STRING
#undef PACKAGE_TARNAME
#undef PACKAGE_URL
#undef PACKAGE_VERSION

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "internal/algebra.h"
#include "internal/compatibility.h"
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "internal/lsseq.h"
#include "internal/utils.h"
#include "logging.h"
#include "object.h"

#ifdef HYPRE_USING_GPU
static inline void
CopyHostToDevice(void *dst, const void *src, size_t bytes)
{
   hypre_Memcpy(dst, (void *)(uintptr_t)src, bytes, HYPRE_MEMORY_DEVICE,
                HYPRE_MEMORY_HOST);
}
#endif

#ifdef HYPRE_SINGLE
#define HYPREDRV_NULLSPACE_DEP_TOL (8.0 * FLT_EPSILON)
#else
#define HYPREDRV_NULLSPACE_DEP_TOL 1.0e-12
#endif
#define HYPREDRV_HAVE_MEMORY_APIS (HYPREDRV_HYPRE_RELEASE_NUMBER >= 22000)

enum
{
   HYPREDRV_BLOCK_NORM_MAX_LABELS      = 128,
   HYPREDRV_BLOCK_NORM_MAX_LABEL_SLOTS = 1048576
};

typedef enum
{
   MATRIX_INPUT_ASCII,
   MATRIX_INPUT_BINARY,
   MATRIX_INPUT_MARKET
} MatrixInputFormat;

typedef enum
{
   RHS_SRC_SEQ  = -1,
   RHS_SRC_FILE = -2
} RHSSourceKind;

typedef enum
{
   GUESS_SRC_UNKNOWN  = -3,
   GUESS_SRC_VECTOR   = -2,
   GUESS_SRC_FILE     = -1,
   GUESS_SRC_ZEROS    = 0,
   GUESS_SRC_ONES     = 1,
   GUESS_SRC_RANDOM   = 3,
   GUESS_SRC_PREVIOUS = 4
} GuessSourceKind;

typedef enum
{
   PRECMAT_MAIN,
   PRECMAT_FILE_INPUT,
   PRECMAT_SEQUENCE
} PrecMatrixSource;

typedef enum
{
   DOFMAP_FILE_NONE = 0,
   DOFMAP_FILE_TEXT = 1,
   DOFMAP_FILE_SEQ  = 2
} DofmapFileKind;

#define LS_SYNC(c, s) \
   hypredrv_CommStatusSync((c), (s), "Linear-system construction failed on another rank")
#define LS_LOG(lvl, h, id, ...)                                                      \
   HYPREDRV_LOG_COMMF((lvl), (h)->comm,                                              \
                      hypredrv_StatsGetLogObjectName((h)->stats, (char[32]){0}, 32), \
                      (id), __VA_ARGS__)

#define LINSYS_HYPRE_CALL(label, call)                                               \
   do                                                                                \
   {                                                                                 \
      if (status == ERROR_NONE) status = hypredrv_RecordHypreError((label), (call)); \
   } while (0)
#define MEMLOC_GET(a) \
   (((a) && (a)->exec_policy) ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST)
#ifdef HYPRE_USING_GPU
#define OBJ_MEMLOC(h) MEMLOC_GET((h)->iargs ? &(h)->iargs->ls : NULL)
#else
#define OBJ_MEMLOC(h) HYPRE_MEMORY_HOST
#endif
#define HAS_CACHED_PRECMAT(h)                \
   ((h)->mat_M.handle && (h)->mat_M.owned && \
    (h)->precmat_sequence_cache_args == (h)->iargs)
#define FILL_GEN_VEC(v, m)                               \
   ((m) == 3 ? HYPRE_ParVectorSetRandomValues((v), 2023) \
             : HYPRE_ParVectorSetConstantValues((v), (m) == 0 ? 0.0 : 1.0))

static void
SetSuffixField(void *field, YAMLnode *node)
{
   IntArray  **ptr = (IntArray **)field;
   const char *val = hypredrv_YAMLnodeValue(node);
   hypredrv_IntArrayDestroy(ptr);
   if (val && val[0]) hypredrv_StrToIntArray(val, ptr);
}

static bool
DofLabelAddParsed(DofLabelMap *map, const char *key, const char *val)
{
   int parsed = 0;
   if (!hypredrv_ParseInt(val, &parsed))
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "dof_labels: expected integer value for label '%s', got '%s'",
                         key, val);
      return false;
   }
   char lower[64];
   snprintf(lower, sizeof(lower), "%s", key);
   hypredrv_StrToLowerCase(hypredrv_StrTrim(lower));
   hypredrv_DofLabelMapAdd(map, lower, parsed);
   return true;
}

static void
DofLabelsSet(void *field, YAMLnode *child)
{
   DofLabelMap **labels = (DofLabelMap **)field;
   hypredrv_DofLabelMapDestroy(labels);
   *labels = hypredrv_DofLabelMapCreate();
   if (child->children)
   {
      YAML_NODE_ITERATE(child, entry)
      {
         if (!DofLabelAddParsed(*labels, entry->key, entry->val)) break;
         YAML_NODE_SET_VALID(entry);
      }
   }
   else if (child->val && child->val[0] == '{')
   {
      for (const char *p = child->val + 1; *p && *p != '}';)
      {
         p += strspn(p, " ,");
         size_t      len   = strcspn(p, ",}");
         const char *colon = (const char *)memchr(p, ':', len);
         if (colon)
         {
            char kbuf[64], vbuf[64];
            snprintf(kbuf, sizeof(kbuf), "%.*s", (int)(colon - p), p);
            snprintf(vbuf, sizeof(vbuf), "%.*s", (int)(len - (size_t)(colon - p) - 1u),
                     colon + 1);
            if (!DofLabelAddParsed(*labels, hypredrv_StrTrim(kbuf),
                                   hypredrv_StrTrim(vbuf)))
               break;
         }
         p += len + (p[len] == ',');
      }
   }
   YAML_NODE_SET_VALID(child);
}

FIELD_MAP(k_ls_type, {"online", 0}, {"ij", 1}, {"parcsr", 2}, {"mtx", 3});
FIELD_MAP(k_ls_rhs, {"zeros", 0}, {"ones", 1}, {"file", 2}, {"random", 3},
          {"randsol", 4});
FIELD_MAP(k_ls_guess, {"zeros", 0}, {"ones", 1}, {"file", 2}, {"random", 3},
          {"previous", 4});

#ifdef HYPRE_USING_GPU
#define LS_GPU_DEFAULT 1
#else
#define LS_GPU_DEFAULT 0
#endif

static void
LinearSystemInitState(void *args)
{
   LS_args *ls     = (LS_args *)args;
   ls->num_systems = 1;
   ls->exec_policy = LS_GPU_DEFAULT;
   hypredrv_PrintSystemSetDefaultArgs(&ls->print_system);
}

#define LinearSystem_FIELDS(_X, _s)                                       \
   _X(_s, dirname, FIELD_STRING)                                          \
   _X(_s, sequence_filename, FIELD_STRING)                                \
   _X(_s, precmat_sequence_filename, FIELD_STRING)                        \
   _X(_s, precmat_sequence_system_id, FIELD_INT, .i = -1)                 \
   _X(_s, matrix_filename, FIELD_STRING)                                  \
   _X(_s, matrix_basename, FIELD_STRING)                                  \
   _X(_s, precmat_filename, FIELD_STRING)                                 \
   _X(_s, precmat_basename, FIELD_STRING)                                 \
   _X(_s, rhs_filename, FIELD_STRING)                                     \
   _X(_s, rhs_basename, FIELD_STRING)                                     \
   _X(_s, xref_filename, FIELD_STRING)                                    \
   _X(_s, xref_basename, FIELD_STRING)                                    \
   _X(_s, x0_filename, FIELD_STRING)                                      \
   _X(_s, sol_filename, FIELD_STRING)                                     \
   _X(_s, dofmap_filename, FIELD_STRING)                                  \
   _X(_s, timestep_filename, FIELD_STRING)                                \
   _X(_s, dofmap_basename, FIELD_STRING)                                  \
   _X(_s, digits_suffix, FIELD_INT, .i = 5)                               \
   _X(_s, init_suffix, FIELD_INT, .i = -1)                                \
   _X(_s, last_suffix, FIELD_INT, .i = -1)                                \
   _X(_s, set_suffix, FIELD_CUSTOM, .set = SetSuffixField)                \
   _X(_s, init_guess_mode, FIELD_INT, .values = &k_ls_guess)              \
   _X(_s, rhs_mode, FIELD_INT, .i = 2, .values = &k_ls_rhs)               \
   _X(_s, type, FIELD_INT, .i = 1, .values = &k_ls_type)                  \
   _X(_s, print_system, FIELD_CUSTOM, .set = hypredrv_PrintSystemSetArgs) \
   _X(_s, eigspec, FIELD_NESTED, .schema = &hypredrv_EigSpecSchema)       \
   _X(_s, dof_labels, FIELD_NOOP)                                         \
   _X##_AS(_s, iface, "interface", FIELD_INT, .values = &hypredrv_InterfaceMap)

// NOLINTNEXTLINE(bugprone-sizeof-expression): descriptors record each member's size.
FIELD_SCHEMA(LinearSystem, LS_args, .init = LinearSystemInitState)

void
hypredrv_LinearSystemSetArgsFromYAML(LS_args *args, YAMLnode *parent)
{
   YAML_NODE_ITERATE(parent, child)
   {
      size_t field = hypredrv_FieldValidate(&hypredrv_LinearSystemSchema, child);
      if (!strcmp(child->key, "dof_labels")) DofLabelsSet(&args->dof_labels, child);
      else if (field != SIZE_MAX)
         hypredrv_FieldAssign(&hypredrv_LinearSystemSchema.fields[field], args, child);
   }
   if (args->set_suffix && args->set_suffix->size &&
       (args->init_suffix >= 0 || args->last_suffix >= 0))
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "linear_system: set_suffix cannot be used with init_suffix or last_suffix");
   if (args->precmat_sequence_filename[0] &&
       (args->precmat_filename[0] || args->precmat_basename[0]))
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "linear_system: precmat_sequence_filename cannot be used with "
                         "precmat_filename or precmat_basename");
   if (args->precmat_sequence_system_id < -1)
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "linear_system: precmat_sequence_system_id must be -1 or nonnegative");
   if (args->precmat_sequence_system_id >= 0 && !args->precmat_sequence_filename[0])
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "linear_system: precmat_sequence_system_id requires precmat_sequence_filename");
}

void
hypredrv_LinearSystemSetNumSystems(LS_args *args)
{
   if (args->sequence_filename[0])
   {
      int n = 0;
      if (hypredrv_LSSeqReadSummary(args->sequence_filename, &n, NULL, NULL, NULL))
         args->num_systems = (HYPRE_Int)n;
      return;
   }
   args->num_systems = (args->set_suffix && args->set_suffix->size)
                          ? (HYPRE_Int)args->set_suffix->size
                          : args->last_suffix - args->init_suffix + 1;
}

int
hypredrv_LinearSystemGetSuffix(const LS_args *args, int ls_id)
{
   if (!args) return ls_id;
   if (args->set_suffix && ls_id >= 1 && (size_t)(ls_id - 1) < args->set_suffix->size)
      return args->set_suffix->data[ls_id - 1];
   return (int)args->init_suffix + ls_id;
}

MPI_Comm
hypredrv_IJVectorComm(HYPRE_IJVector vec)
{
   return vec ? hypre_IJVectorComm((hypre_IJVector *)vec) : MPI_COMM_NULL;
}

MPI_Comm
hypredrv_IJSystemComm(HYPRE_IJMatrix A, HYPRE_IJVector b, HYPRE_IJVector x)
{
   HYPRE_ParCSRMatrix par = hypredrv_IJMatrixParCSR(A);
   if (par) return hypre_ParCSRMatrixComm((hypre_ParCSRMatrix *)par);
   return hypredrv_IJVectorComm(b ? b : x);
}

HYPRE_Int
hypredrv_ParCSRMatrixMigrate(HYPRE_ParCSRMatrix A, HYPRE_MemoryLocation location)
{
   if (!A) return 0;
#if !HYPRE_CHECK_MIN_VERSION(23200, 37)
   hypre_CSRMatrix *parts[2] = {hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)A),
                                hypre_ParCSRMatrixOffd((hypre_ParCSRMatrix *)A)};
   for (int i = 0; i < 2; i++)
      if (parts[i] && hypre_CSRMatrixRownnz(parts[i]))
      {
         hypre_TFree(hypre_CSRMatrixRownnz(parts[i]),
                     hypre_CSRMatrixMemoryLocation(parts[i]));
         hypre_CSRMatrixNumRownnz(parts[i]) = hypre_CSRMatrixNumRows(parts[i]);
      }
#endif
   return hypre_ParCSRMatrixMigrate((hypre_ParCSRMatrix *)A, location);
}

HYPRE_Int
hypredrv_IJMatrixMigrate(HYPRE_IJMatrix mat, HYPRE_MemoryLocation location)
{
   return hypredrv_ParCSRMatrixMigrate(hypredrv_IJMatrixParCSR(mat), location);
}

HYPRE_Int
hypredrv_IJVectorMigrate(HYPRE_IJVector vec, HYPRE_MemoryLocation location)
{
#if HYPRE_CHECK_MIN_VERSION(23200, 24)
   return HYPRE_IJVectorMigrate(vec, location);
#else
   HYPRE_ParVector par = hypredrv_IJVectorParVector(vec);
   return par ? hypre_ParVectorMigrate((hypre_ParVector *)par, location) : 0;
#endif
}

long long int
hypredrv_LinearSystemMatrixGetNumRows(HYPRE_IJMatrix matrix)
{
   HYPRE_ParCSRMatrix par = hypredrv_IJMatrixParCSR(matrix);
   if (!par) return 0;
   HYPRE_BigInt nrows = 0, ncols = 0;
   HYPRE_ParCSRMatrixGetDims(par, &nrows, &ncols);
   return (long long int)nrows;
}

long long int
hypredrv_LinearSystemMatrixGetNumNonzeros(HYPRE_IJMatrix matrix)
{
   HYPRE_ParCSRMatrix par = hypredrv_IJMatrixParCSR(matrix);
   if (!par) return 0;
   hypre_ParCSRMatrixSetDNumNonzeros(par);
   return (long long int)par->d_num_nonzeros;
}

static HYPRE_Int
HostVectorTransfer(HYPRE_IJVector vec, HYPRE_Int n, HYPRE_Complex *values, bool is_set)
{
#if defined(HYPRE_USING_GPU) && HYPREDRV_HAVE_MEMORY_APIS
   if (n > 0 && hypre_GetActualMemLocation(hypre_IJVectorMemoryLocation(vec)) ==
                   hypre_MEMORY_DEVICE)
   {
      HYPRE_Complex *d_vals = hypre_TAlloc(HYPRE_Complex, n, HYPRE_MEMORY_DEVICE);
      if (!d_vals) return HYPRE_ERROR_MEMORY;
      if (is_set) CopyHostToDevice(d_vals, values, sizeof(HYPRE_Complex) * (size_t)n);
      HYPRE_Int ierr = is_set ? HYPRE_IJVectorSetValues(vec, n, NULL, d_vals)
                              : HYPRE_IJVectorGetValues(vec, n, NULL, d_vals);
      if (!is_set)
         hypre_TMemcpy(values, d_vals, HYPRE_Complex, n, HYPRE_MEMORY_HOST,
                       HYPRE_MEMORY_DEVICE);
      hypre_TFree(d_vals, HYPRE_MEMORY_DEVICE);
      return ierr;
   }
#endif
   return is_set ? HYPRE_IJVectorSetValues(vec, n, NULL, values)
                 : HYPRE_IJVectorGetValues(vec, n, NULL, values);
}

#ifdef HYPRE_COMPLEX
typedef double _Complex NullSpaceScalar;
#define NULLSPACE_MPI_SCALAR MPI_C_DOUBLE_COMPLEX
#else
typedef double NullSpaceScalar;
#define NULLSPACE_MPI_SCALAR MPI_DOUBLE
#endif

static NullSpaceScalar
NullSpaceDot(MPI_Comm comm, const HYPRE_Complex *basis, const HYPRE_Complex *v, int n)
{
   NullSpaceScalar sum = 0.0;
   for (int i = 0; i < n; i++) sum += (NullSpaceScalar)hypre_conj(basis[i]) * v[i];
   if (comm != MPI_COMM_NULL)
      MPI_Allreduce(MPI_IN_PLACE, &sum, 1, NULLSPACE_MPI_SCALAR, MPI_SUM, comm);
   return sum;
}

static uint32_t
NullSpaceOrthonormalize(MPI_Comm comm, HYPRE_Complex *modes, int num_entries,
                        int num_components)
{
   for (int k = 0; k < num_components; k++)
   {
      HYPRE_Complex *zk        = modes + ((size_t)k * (size_t)num_entries);
      double         norm_orig = sqrt((double)NullSpaceDot(comm, zk, zk, num_entries));
      for (int j = 0; j < k; j++)
      {
         const HYPRE_Complex *zj  = modes + ((size_t)j * (size_t)num_entries);
         NullSpaceScalar      dot = NullSpaceDot(comm, zj, zk, num_entries);
         for (int i = 0; i < num_entries; i++) zk[i] -= dot * zj[i];
      }
      double dot = sqrt((double)NullSpaceDot(comm, zk, zk, num_entries));
      if (!isfinite(norm_orig) || !isfinite(dot) ||
          dot <= HYPREDRV_NULLSPACE_DEP_TOL * norm_orig)
         return hypredrv_ErrorFail(
            ERROR_INVALID_VAL,
            "Null space modes must be linearly independent (mode %d, rel norm %e)", k,
            norm_orig > 0.0 ? dot / norm_orig : 0.0);
      for (int i = 0; i < num_entries; i++) zk[i] /= dot;
   }
   return ERROR_NONE;
}

static uint32_t
NullSpaceValidateValues(const HYPRE_Complex *values, size_t total, const char *label)
{
   for (size_t i = 0; values && i < total; i++)
      if (!isfinite((double)hypre_creal(values[i])) ||
          !isfinite((double)hypre_cimag(values[i])))
         return hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s: mode values must be finite",
                                   label);
   return ERROR_NONE;
}

static bool
NullSpaceRangeMatches(int num_entries, HYPRE_BigInt first, HYPRE_BigInt last)
{
   return (bool)((!num_entries) ? (last < first)
                                : (last >= first && (uintmax_t)last - (uintmax_t)first ==
                                                       (uintmax_t)num_entries - 1));
}

static uint32_t
NullSpaceValidate(hypredrv_t *hypredrv, bool exact, int num_entries, int num_components,
                  const HYPRE_Complex *values, const char *label, HYPRE_BigInt *jlower,
                  HYPRE_BigInt *jupper, size_t *total_out, HYPRE_Complex **scratch_out)
{
   if (!hypredrv->mat_A.handle || num_entries < 0 || (exact && num_entries && !values))
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "%s: set the matrix first and provide a nonnegative local entry count and "
         "values for nonempty exact modes",
         label);
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
   if (exact && num_components > 1)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "Multiple null space modes require hypre >= 2.26.0");
#endif
   HYPRE_BigInt ilower = 0, iupper = 0;
   uint32_t     status = hypredrv_RecordHypreError(
      label, HYPRE_IJMatrixGetLocalRange(hypredrv_MatrixSlotIJ(&hypredrv->mat_A), &ilower,
                                             &iupper, jlower, jupper));
   if (status) return status;
   if (!NullSpaceRangeMatches(num_entries, *jlower, *jupper))
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "%s: local entry count %d does not match matrix columns [%lld, %lld]", label,
         num_entries, (long long)*jlower, (long long)*jupper);
   if (num_entries &&
       (size_t)num_components > SIZE_MAX / sizeof(HYPRE_Complex) / (size_t)num_entries)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "%s: mode buffer size overflows size_t", label);
   size_t total = (size_t)num_entries * (size_t)num_components;
   status       = NullSpaceValidateValues(values, total, label);
   if (status) return status;
   *total_out = total;
   if (exact || !values)
   {
      *scratch_out =
         hypredrv_Calloc(exact ? total : (size_t)num_entries, sizeof(**scratch_out),
                         exact ? "exact null space modes" : "zero modes");
      if (!*scratch_out) return ERROR_ALLOCATION;
   }
   return ERROR_NONE;
}

static uint32_t
NullSpaceBuildVector(MPI_Comm comm, HYPRE_BigInt jlower, HYPRE_BigInt jupper,
                     int num_entries, int num_components, const HYPRE_Complex *values,
                     const HYPRE_Complex *scratch, bool migrate_device, const char *label,
                     HYPRE_IJVector *out)
{
   uint32_t status = ERROR_NONE;
   LINSYS_HYPRE_CALL(label, hypredrv_IJVectorCreateTyped(comm, jlower, jupper, out));
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   LINSYS_HYPRE_CALL(label, HYPRE_IJVectorSetNumComponents(*out, num_components));
#endif
   LINSYS_HYPRE_CALL(label, HYPRE_IJVectorInitialize_v2(*out, HYPRE_MEMORY_HOST));
   for (int c = 0; !status && c < num_components; c++)
   {
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
      LINSYS_HYPRE_CALL(label, HYPRE_IJVectorSetComponent(*out, c));
#endif
      if (num_entries)
         LINSYS_HYPRE_CALL(
            label, HYPRE_IJVectorSetValues(
                      *out, num_entries, NULL,
                      values ? values + ((size_t)c * (size_t)num_entries) : scratch));
   }
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) return status;
   LINSYS_HYPRE_CALL(label, HYPRE_IJVectorAssemble(*out));
   if (migrate_device)
      LINSYS_HYPRE_CALL(label, hypredrv_IJVectorMigrate(*out, HYPRE_MEMORY_DEVICE));
   return status;
}

static void
NullSpaceInstall(hypredrv_t *hypredrv, bool exact, int num_components,
                 HYPRE_IJVector *replacement)
{
   if (exact)
   {
      if (hypredrv->vec_ns) HYPRE_IJVectorDestroy(hypredrv->vec_ns);
      hypredrv->vec_ns = *replacement;
      *replacement     = NULL;
      hypredrv->num_ns = num_components;
      return;
   }
   const hypredrv_VectorUpdate upd =
      hypredrv_IJUpdate(&hypredrv->vec_nn, *replacement, true);
   hypredrv_ObjectInstallVectors(hypredrv, 1, &upd);
   *replacement = NULL;
   if (hypredrv->iargs &&
       hypredrv_InputArgsActivePrecon(hypredrv->iargs)->method == PRECON_MGR)
      hypredrv_MGRSetNearNullSpace(&hypredrv_InputArgsActivePrecon(hypredrv->iargs)->mgr,
                                   hypredrv_VectorSlotIJ(&hypredrv->vec_nn));
}

uint32_t
hypredrv_LinearSystemSetNullSpaceModes(hypredrv_t *hypredrv, bool exact, int num_entries,
                                       int num_components, const HYPRE_Complex *values)
{
   MPI_Comm       comm        = hypredrv->comm;
   uint32_t       status      = ERROR_NONE;
   HYPRE_IJVector replacement = NULL;
   HYPRE_BigInt   jlower = 0, jupper = 0;
   HYPRE_Complex *scratch = NULL;
   size_t         total   = 0;
   const char    *label   = exact ? "SetAuxVectorFromArray(nullspace)"
                                  : "SetAuxVectorFromArray(near_nullspace)";
   const int      req[2]  = {(int)exact, num_components};
   if (!hypredrv_CommIntsAgree(comm, req, 2) || num_components < 0)
      status = hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "%s: mode type and nonnegative component count must agree across ranks", label);
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE || !num_components) goto cleanup;
   status = NullSpaceValidate(hypredrv, exact, num_entries, num_components, values, label,
                              &jlower, &jupper, &total, &scratch);
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) goto cleanup;
   if (exact)
   {
      assert(scratch);
      if (total && values && scratch) memcpy(scratch, values, total * sizeof(*scratch));
      status = NullSpaceOrthonormalize(comm, scratch, num_entries, num_components);
      if (status) goto cleanup;
      values = scratch;
   }
   hypredrv_ObjectApplyRuntimeSettings(hypredrv);
   status = NullSpaceBuildVector(
      comm, jlower, jupper, num_entries, num_components, values, scratch,
      (bool)(!exact && hypredrv->iargs && hypredrv->iargs->ls.exec_policy), label,
      &replacement);
cleanup:
   free(scratch);
   status = LS_SYNC(comm, status | hypredrv_HypreConsumeErrors(comm));
   if (!status) NullSpaceInstall(hypredrv, exact, num_components, &replacement);
   if (replacement) HYPRE_IJVectorDestroy(replacement);
   return status;
}

uint32_t
hypredrv_LinearSystemSetAuxVectorFromArray(hypredrv_t *hypredrv, const char *key,
                                           int num_entries, int num_components,
                                           const HYPRE_Complex *values)
{
   int kind = -1;
   if (key && !strcmp(key, "near_nullspace")) kind = 0;
   else if (key && !strcmp(key, "nullspace")) kind = 1;
   if (!hypredrv_CommIntsAgree(hypredrv->comm, &kind, 1) || kind < 0)
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Invalid or mismatched auxiliary vector array key '%s' (valid keys: "
         "near_nullspace, nullspace)",
         key ? key : "(null)");
   return hypredrv_LinearSystemSetNullSpaceModes(hypredrv, kind == 1, num_entries,
                                                 num_components, values);
}

static uint32_t
NullSpaceVectorShape(HYPRE_IJVector vec, int *num_entries_out, int *num_components_out)
{
   uint32_t status =
      hypredrv_IJVectorValidate(vec, false, "SetAuxVector(nullspace)", NULL);
   if (status) return status;

   HYPRE_BigInt jlower = 0, jupper = -1;
   status = hypredrv_RecordHypreError("SetAuxVector(nullspace)",
                                      HYPRE_IJVectorGetLocalRange(vec, &jlower, &jupper));
   if (status) return status;

   int num_entries = 0;
   if (jupper >= jlower)
   {
      uintmax_t span = (uintmax_t)jupper - (uintmax_t)jlower + 1u;
      if (span > (uintmax_t)INT_MAX)
         return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                   "SetAuxVector(nullspace): local range exceeds int");
      num_entries = (int)span;
   }
   int num_components = 1;
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   num_components = (int)hypre_IJVectorNumComponents(vec);
   if (num_components < 1) num_components = 1;
#endif
   *num_entries_out    = num_entries;
   *num_components_out = num_components;
   return ERROR_NONE;
}

static uint32_t
NullSpaceVectorExtractHost(HYPRE_IJVector vec, int num_entries, int num_components,
                           HYPRE_Complex **buf_out)
{
   if (num_entries <= 0) return ERROR_NONE;
   if ((size_t)num_components > SIZE_MAX / sizeof(**buf_out) / (size_t)num_entries)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "SetAuxVector(nullspace): mode buffer overflows size_t");

   HYPRE_Complex *host_buf = hypredrv_Calloc((size_t)num_entries * (size_t)num_components,
                                             sizeof(*host_buf), "nullspace vector copy");
   if (!host_buf) return ERROR_ALLOCATION;
   *buf_out = host_buf;

   uint32_t status = ERROR_NONE;
   for (int c = 0; !status && c < num_components; c++)
   {
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
      status = hypredrv_RecordHypreError("SetAuxVector(nullspace)",
                                         HYPRE_IJVectorSetComponent(vec, c));
#endif
      if (!status)
         status = hypredrv_RecordHypreError(
            "SetAuxVector(nullspace)",
            HostVectorTransfer(vec, num_entries,
                               host_buf + ((size_t)c * (size_t)num_entries), false));
   }
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   if (num_components > 1) HYPRE_IJVectorSetComponent(vec, 0);
#endif
   return status;
}

uint32_t
hypredrv_LinearSystemSetNullSpaceFromVector(hypredrv_t *hypredrv, HYPRE_IJVector vec)
{
   MPI_Comm comm    = hypredrv->comm;
   int      has_vec = vec ? 1 : 0;
   if (!hypredrv_CommIntsAgree(comm, &has_vec, 1))
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "SetAuxVector(nullspace): NULL and non-NULL handles must agree across ranks");
   if (!has_vec)
      return hypredrv_LinearSystemSetNullSpaceModes(hypredrv, true, 0, 0, NULL);

   int            num_entries    = 0;
   int            num_components = 1;
   HYPRE_Complex *host_buf       = NULL;
   uint32_t       status = NullSpaceVectorShape(vec, &num_entries, &num_components);
   if (!status)
      status = NullSpaceVectorExtractHost(vec, num_entries, num_components, &host_buf);
   status = LS_SYNC(comm, status | hypredrv_HypreConsumeErrors(comm));
   if (!status)
      status = hypredrv_LinearSystemSetNullSpaceModes(hypredrv, true, num_entries,
                                                      num_components, host_buf);
   free(host_buf);
   if (!status && !hypredrv->lib_mode &&
       !hypredrv_ObjectHasVectorHandle(hypredrv, (HYPRE_Vector)vec))
      HYPRE_IJVectorDestroy(vec);
   return status;
}

void
hypredrv_LinearSystemProjectOutNullSpace(HYPRE_IJVector vec_ns, int num_ns,
                                         HYPRE_IJVector vec)
{
   if (!vec_ns || num_ns < 1 || !vec) return;
   MPI_Comm     comm   = hypredrv_IJVectorComm(vec_ns);
   HYPRE_BigInt jlower = 0, jupper = 0, xlower = 0, xupper = 0;
   HYPRE_IJVectorGetLocalRange(vec_ns, &jlower, &jupper);
   HYPRE_IJVectorGetLocalRange(vec, &xlower, &xupper);
   int num_entries = (int)(jupper - jlower + 1);
   if (!hypredrv_CommAllOk(comm, xlower == jlower && xupper == jupper))
   {
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Null space modes are incompatible with the current linear system; call "
         "HYPREDRV_LinearSystemSetAuxVectorFromArray(\"nullspace\", ...) again (or "
         "clear the modes with num_components = 0) after changing the system size or "
         "distribution");
      return;
   }
   HYPRE_Complex *buf = hypredrv_Calloc((size_t)num_entries * 2u, sizeof(*buf), "nsbuf");
   NullSpaceScalar *dots = hypredrv_Calloc((size_t)num_ns, sizeof(*dots), "dots");
   if (!hypredrv_CommAllOk(comm, buf && dots))
   {
      hypredrv_ErrorCodeSet(ERROR_ALLOCATION);
      goto cleanup;
   }
#if defined(HYPRE_USING_GPU)
   HYPRE_MemoryLocation orig_loc = hypre_VectorMemoryLocation(
      hypre_ParVectorLocalVector(hypredrv_IJVectorParVector(vec)));
   if (orig_loc != HYPRE_MEMORY_HOST) hypredrv_IJVectorMigrate(vec, HYPRE_MEMORY_HOST);
#endif
   HYPRE_Complex *xbuf = buf, *zbuf = buf + num_entries;
   HostVectorTransfer(vec, num_entries, xbuf, false);
   for (int pass = 0; pass < 2; pass++)
   {
      for (int k = 0; k < num_ns; k++)
      {
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
         HYPRE_IJVectorSetComponent(vec_ns, k);
#endif
         HYPRE_IJVectorGetValues(vec_ns, num_entries, NULL, zbuf);
         if (!pass) dots[k] = NullSpaceDot(MPI_COMM_NULL, zbuf, xbuf, num_entries);
         else
            for (int i = 0; i < num_entries; i++) xbuf[i] -= dots[k] * zbuf[i];
      }
      if (!pass)
         MPI_Allreduce(MPI_IN_PLACE, dots, num_ns, NULLSPACE_MPI_SCALAR, MPI_SUM, comm);
   }
   HostVectorTransfer(vec, num_entries, xbuf, true);
   HYPRE_IJVectorAssemble(vec);
#if defined(HYPRE_USING_GPU)
   if (orig_loc != HYPRE_MEMORY_HOST) hypredrv_IJVectorMigrate(vec, orig_loc);
#endif
cleanup:
   free(buf);
   free(dots);
}

typedef struct
{
   bool is_real;
   union
   {
      const HYPRE_Real    *real;
      const HYPRE_Complex *complex;
   } u;
} CSRValues;

static const HYPRE_Complex *
RealValuesToComplex(const HYPRE_Real *values, HYPRE_Int count, HYPRE_Complex **storage)
{
#ifdef HYPRE_COMPLEX
   *storage =
      hypredrv_Calloc((size_t)count, sizeof(**storage), "real coefficient import");
   if (*storage)
      for (HYPRE_Int i = 0; i < count; i++) (*storage)[i] = values[i];
   return *storage;
#else
   (void)count;
   (void)storage;
   return values;
#endif
}

static bool
ArrayRowCount(const char *label, HYPRE_BigInt first, HYPRE_BigInt last, HYPRE_Int *count)
{
   const uintmax_t max_count = (UINTMAX_C(1) << ((sizeof(HYPRE_Int) * CHAR_BIT) - 1)) - 1;
   const uintmax_t span      = (uintmax_t)last - (uintmax_t)first;
   if (last < first || span >= max_count)
   {
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "%s: row range [%lld, %lld] has no positive HYPRE_Int-sized count", label,
         (long long)first, (long long)last);
      return false;
   }
   *count = (HYPRE_Int)(span + 1);
   return true;
}

typedef struct
{
   HYPRE_Int     nrows, nnz;
   HYPRE_BigInt  offset;
   HYPRE_Int    *counts, *diag, *offd;
   HYPRE_BigInt *ids;
} CSRAssemblyRows;

#define CSR_FAIL_IF(cond, ...)                                             \
   do                                                                      \
   {                                                                       \
      if (cond) return hypredrv_ErrorFail(ERROR_INVALID_VAL, __VA_ARGS__); \
   } while (0)
static uint32_t
CSRFillAssemblyRows(CSRAssemblyRows *rows, bool host, HYPRE_BigInt row_start,
                    HYPRE_BigInt row_end, const HYPRE_BigInt *indptr,
                    const HYPRE_BigInt *col_indices, long long global_end,
                    const char *label)
{
   HYPRE_Int  nrows   = rows->nrows;
   HYPRE_Int *int_buf = rows->counts =
      hypre_CTAlloc(HYPRE_Int, (size_t)nrows * ((host) ? 3u : 1u), HYPRE_MEMORY_HOST);
   HYPRE_BigInt *row_ids = rows->ids =
      hypre_TAlloc(HYPRE_BigInt, nrows, HYPRE_MEMORY_HOST);
   if (!int_buf || !row_ids)
      return hypredrv_AllocationFailure(
         "Failed to allocate CSR construction scratch arrays");
   HYPRE_Int *diag_s = rows->diag = (host) ? int_buf + nrows : NULL;
   HYPRE_Int *offd_s = rows->offd = (host) ? int_buf + ((size_t)2 * (size_t)nrows) : NULL;
   for (HYPRE_Int r = 0; r < nrows; r++)
   {
      CSR_FAIL_IF(indptr[r + 1] < indptr[r] || indptr[r + 1] > indptr[nrows],
                  "%s: invalid row offset at row %lld", label, (long long)r);
      int_buf[r] = (HYPRE_Int)(indptr[r + 1] - indptr[r]);
      row_ids[r] = row_start + (HYPRE_BigInt)r;
      for (HYPRE_BigInt e = indptr[r]; e < indptr[r + 1]; e++)
      {
         HYPRE_BigInt col = col_indices[e];
         CSR_FAIL_IF(col < 0 || (long long)col > global_end,
                     "%s: column %lld is outside [0, %lld]", label, (long long)col,
                     global_end);
         if (host) ((col >= row_start && col <= row_end) ? diag_s : offd_s)[r]++;
      }
   }
   return ERROR_NONE;
}

static uint32_t
CSRPrepareAssemblyRows(MPI_Comm comm, int mypid, HYPRE_BigInt row_start,
                       HYPRE_BigInt row_end, const HYPRE_BigInt *indptr,
                       const HYPRE_BigInt *col_indices, CSRValues values, bool host,
                       const char *label, CSRAssemblyRows *rows)
{
   const long long local_end = (long long)row_end;
   long long       prev_end = -1, global_end = -1;
   uint32_t        status = (ArrayRowCount(label, row_start, row_end, &rows->nrows))
                               ? ERROR_NONE
                               : ERROR_INVALID_VAL;
   MPI_Exscan(&local_end, &prev_end, 1, MPI_LONG_LONG, MPI_MAX, comm);
   MPI_Allreduce(&local_end, &global_end, 1, MPI_LONG_LONG, MPI_MAX, comm);
   if (status) return status;
   const uintmax_t max_rows =
      (UINTMAX_C(1) << ((sizeof(HYPRE_BigInt) * CHAR_BIT) - 1)) - 1;
   CSR_FAIL_IF(global_end < 0 || (uintmax_t)global_end >= max_rows ||
                  (mypid && prev_end == LLONG_MAX),
               "%s: global row count is out of range", label);
   long long expected = mypid ? prev_end + 1 : 0;
   CSR_FAIL_IF((long long)row_start != expected,
               "%s: rank %d row range [%lld, %lld] does not continue the global "
               "partition at %lld",
               label, mypid, (long long)row_start, local_end, expected);
   CSR_FAIL_IF(!indptr, "%s: indptr must be non-NULL", label);
   HYPRE_Int    nrows  = rows->nrows;
   HYPRE_BigInt offset = indptr[0];
   CSR_FAIL_IF(offset < 0 || indptr[nrows] < offset, "%s: invalid first/last row offsets",
               label);
   HYPRE_BigInt nnz_big = indptr[nrows] - offset;
   CSR_FAIL_IF((HYPRE_BigInt)((HYPRE_Int)nnz_big) != nnz_big,
               "%s: local nonzero count exceeds HYPRE_Int range", label);
   HYPRE_Int nnz = (HYPRE_Int)nnz_big;
   bool      has_data =
      (bool)(values.is_real ? values.u.real != NULL : values.u.complex != NULL);
   CSR_FAIL_IF(nnz && (!col_indices || !has_data),
               "%s: col_indices/data must be non-NULL when nnz > 0", label);
   rows->nnz    = nnz;
   rows->offset = offset;
   return CSRFillAssemblyRows(rows, host, row_start, row_end, indptr, col_indices,
                              global_end, label);
}
#undef CSR_FAIL_IF

static uint32_t
CSRAssembleIJMatrix(MPI_Comm comm, int mypid, HYPRE_BigInt row_start,
                    HYPRE_BigInt row_end, const HYPRE_BigInt *indptr,
                    const HYPRE_BigInt *col_indices, CSRValues values,
                    HYPRE_MemoryLocation memloc, const char *label,
                    HYPRE_IJMatrix *matrix_out)
{
   HYPRE_IJMatrix  matrix  = NULL;
   HYPRE_Complex  *storage = NULL;
   const bool      host    = hypre_GetActualMemLocation(memloc) != hypre_MEMORY_DEVICE;
   CSRAssemblyRows rows    = {0};
   uint32_t status = CSRPrepareAssemblyRows(comm, mypid, row_start, row_end, indptr,
                                            col_indices, values, host, label, &rows);
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) goto cleanup;
   LINSYS_HYPRE_CALL(label,
                     hypredrv_IJMatrixCreateTyped(comm, row_start, row_end, &matrix));
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) goto cleanup;
   if (host)
      LINSYS_HYPRE_CALL(label,
                        HYPRE_IJMatrixSetDiagOffdSizes(matrix, rows.diag, rows.offd));
   LINSYS_HYPRE_CALL(label, HYPRE_IJMatrixInitialize_v2(matrix, memloc));
   if (rows.nnz && !status)
   {
      const HYPRE_Complex *slab =
         (values.is_real)
            ? RealValuesToComplex(values.u.real + rows.offset, rows.nnz, &storage)
            : values.u.complex + rows.offset;
      if (!slab) status = ERROR_ALLOCATION;
#ifdef HYPRE_USING_GPU
      if (!host && !status)
      {
         HYPRE_Int     *d_nc = hypre_TAlloc(HYPRE_Int, rows.nrows, HYPRE_MEMORY_DEVICE);
         HYPRE_BigInt  *d_r = hypre_TAlloc(HYPRE_BigInt, rows.nrows, HYPRE_MEMORY_DEVICE);
         HYPRE_BigInt  *d_c = hypre_TAlloc(HYPRE_BigInt, rows.nnz, HYPRE_MEMORY_DEVICE);
         HYPRE_Complex *d_v = hypre_TAlloc(HYPRE_Complex, rows.nnz, HYPRE_MEMORY_DEVICE);
         if (!d_nc || !d_r || !d_c || !d_v)
            status = hypredrv_AllocationFailure(
               "Failed to allocate device CSR staging buffers");
         else
         {
            hypre_TMemcpy(d_nc, rows.counts, HYPRE_Int, rows.nrows, HYPRE_MEMORY_DEVICE,
                          HYPRE_MEMORY_HOST);
            hypre_TMemcpy(d_r, rows.ids, HYPRE_BigInt, rows.nrows, HYPRE_MEMORY_DEVICE,
                          HYPRE_MEMORY_HOST);
            CopyHostToDevice(d_c, col_indices + rows.offset,
                             sizeof(HYPRE_BigInt) * (size_t)rows.nnz);
            CopyHostToDevice(d_v, slab, sizeof(HYPRE_Complex) * (size_t)rows.nnz);
            LINSYS_HYPRE_CALL(
               label, HYPRE_IJMatrixSetValues(matrix, rows.nrows, d_nc, d_r, d_c, d_v));
         }
         hypre_TFree(d_nc, HYPRE_MEMORY_DEVICE);
         hypre_TFree(d_r, HYPRE_MEMORY_DEVICE);
         hypre_TFree(d_c, HYPRE_MEMORY_DEVICE);
         hypre_TFree(d_v, HYPRE_MEMORY_DEVICE);
      }
      else
#endif
         LINSYS_HYPRE_CALL(
            label, HYPRE_IJMatrixSetValues(matrix, rows.nrows, rows.counts, rows.ids,
                                           col_indices + rows.offset, slab));
   }
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) goto cleanup;
   LINSYS_HYPRE_CALL(label, HYPRE_IJMatrixAssemble(matrix));
cleanup:
   free(storage);
   hypre_TFree(rows.counts, HYPRE_MEMORY_HOST);
   hypre_TFree(rows.ids, HYPRE_MEMORY_HOST);
   status = LS_SYNC(comm, status | hypredrv_HypreConsumeErrors(comm));
   if (!status)
   {
      *matrix_out = matrix;
      matrix      = NULL;
   }
   if (matrix) HYPRE_IJMatrixDestroy(matrix);
   return status;
}

static uint32_t
FileNotFound(const char *filename)
{
   hypredrv_ErrorCodeSet(ERROR_FILE_NOT_FOUND);
   hypredrv_ErrorMsgAddInvalidFilename(filename);
   return ERROR_FILE_NOT_FOUND;
}

/* hypre's IJ text readers (HYPRE_IJMatrixRead, HYPRE_IJMatrixReadMM, HYPRE_IJVectorRead,
 * HYPRE_IJVectorReadBinary) format "<name>.<rank>[.bin]" into a 255-byte stack buffer
 * without a bounds check, so a longer name overflows it and crashes the process. The
 * margin covers a rank suffix of up to ten digits and the ".bin" extension. */
enum
{
   HYPRE_READER_NAME_BUFFER = 255,
   HYPRE_READER_NAME_MARGIN = 16
};

static bool
HypreReaderNameFits(const char *filename)
{
   size_t len = strlen(filename);
   if (len + HYPRE_READER_NAME_MARGIN < (size_t)HYPRE_READER_NAME_BUFFER) return true;
   hypredrv_ErrorFail(ERROR_INVALID_VAL,
                      "File name is %zu characters long; hypre's file readers accept at "
                      "most %d (use a shorter path or binary input): '%s'",
                      len, HYPRE_READER_NAME_BUFFER - HYPRE_READER_NAME_MARGIN - 1,
                      filename);
   return false;
}

/* hypre's readers report failures only through its global error flag. A flag left over
 * from an earlier call would be taken for a failure of the next read, so clear it before
 * reading. hypredrive consumes the flags it cares about where they are raised. */
static void
HypreReadBegin(void)
{
   if (HYPRE_GetError()) HYPRE_ClearAllErrors();
}

/* Reports a read of an existing file that hypre flagged or that produced no object. */
static uint32_t
HypreReadCheck(const char *what, const char *filename, bool have_object)
{
   HYPRE_Int code = HYPRE_GetError();
   if (!code && have_object) return ERROR_NONE;
   char msg[HYPRE_MAX_MSG_LEN];
   if (code) HYPRE_DescribeError(code, msg);
   else snprintf(msg, sizeof(msg), "no %s was created", what);
   for (size_t n = strlen(msg); n > 0 && isspace((unsigned char)msg[n - 1]); n--)
      msg[n - 1] = '\0';
   HYPRE_ClearAllErrors();
   return hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY,
                             "Failed to read %s file '%s': %s", what, filename, msg);
}

/* hypre's IJ text readers do not check the header line of a part file: with a malformed
 * header they create an object from uninitialized bounds and can crash. Check the first
 * line of this rank's part first. A part that cannot be opened is left to the caller. */
static bool
IJTextHeaderValid(const char *what, const char *filename, int rank, int count)
{
   char part[MAX_FILENAME_LENGTH + 32];
   snprintf(part, sizeof(part), "%s.%05d", filename, rank);
   FILE *fp = fopen(part, "r");
   if (!fp) return true;
   char      line[256] = {0};
   long long b[4]      = {0, 0, 0, 0};
   int       got       = fgets(line, sizeof(line), fp)
                            ? sscanf(line, "%lld %lld %lld %lld", &b[0], &b[1], &b[2], &b[3])
                            : 0;
   fclose(fp);
   if (got >= count) return true;
   hypredrv_ErrorFail(ERROR_FILE_UNEXPECTED_ENTRY,
                      "Failed to read %s file '%s': the first line must hold %d integer "
                      "bounds",
                      what, part, count);
   return false;
}

static bool
DataFilenameResolve(const LS_args *args, int ls_id, const char *filename,
                    const char *basename, char *resolved, size_t resolved_size,
                    bool fail_not_found)
{
   int len     = -1;
   resolved[0] = '\0';
   if (args->dirname[0] && filename[0])
      len = snprintf(resolved, resolved_size, "%s_%0*d/%s", args->dirname,
                     (int)args->digits_suffix,
                     hypredrv_LinearSystemGetSuffix(args, ls_id), filename);
   else if (filename[0]) len = snprintf(resolved, resolved_size, "%s", filename);
   else if (basename[0])
      len =
         snprintf(resolved, resolved_size, "%s_%0*d", basename, (int)args->digits_suffix,
                  hypredrv_LinearSystemGetSuffix(args, ls_id));
   if (len < 0 || (size_t)len >= resolved_size)
   {
      if (len >= 0)
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "Data file path exceeds %zu characters: '%s'",
                            resolved_size - 1, resolved);
      resolved[0] = '\0';
      if (fail_not_found) FileNotFound(resolved);
      return false;
   }
   return true;
}

static uint32_t
CreateVector(MPI_Comm comm, HYPRE_BigInt first, HYPRE_BigInt last,
             HYPRE_MemoryLocation memloc, const char *label, HYPRE_Int count,
             const HYPRE_Complex *values, HYPRE_IJVector *vec)
{
   uint32_t status = ERROR_NONE;
   LINSYS_HYPRE_CALL(label,
                     hypredrv_IJVectorCreateParCSR(comm, first, last, memloc, vec));
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) return status;
   if (values)
      LINSYS_HYPRE_CALL(label, HostVectorTransfer(
                                  *vec, count, (HYPRE_Complex *)(uintptr_t)values, true));
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) return status;
   LINSYS_HYPRE_CALL(label, HYPRE_IJVectorAssemble(*vec));
   return LS_SYNC(comm, status);
}

static uint32_t
CreateAssembledVector(hypredrv_t *hypredrv, HYPRE_BigInt first, HYPRE_BigInt last,
                      HYPRE_IJVector *vec)
{
   return CreateVector(hypredrv->comm, first, last,
                       MEMLOC_GET(hypredrv->iargs ? &hypredrv->iargs->ls : NULL),
                       "Solution allocation", 0, NULL, vec);
}

static uint32_t
PrepareUserVector(hypredrv_t *hypredrv, HYPRE_IJVector vec, bool single_comp,
                  const char *label)
{
   uint32_t status = hypredrv_IJVectorValidate(vec, single_comp, label, NULL);
   if (!status)
   {
      hypredrv_ObjectPrepareExecution(hypredrv, vec, 0);
      status = hypredrv_RecordHypreError(label, HYPRE_GetError());
   }
   return status;
}

static uint32_t
VectorsFinish(hypredrv_t *hypredrv, bool collective, uint32_t status, int count,
              const hypredrv_VectorUpdate *updates)
{
   MPI_Comm comm = collective ? hypredrv->comm : MPI_COMM_SELF;
   status        = LS_SYNC(comm, status | hypredrv_HypreConsumeErrors(comm));
   if (!status) hypredrv_ObjectInstallVectors(hypredrv, count, updates);
   else if (collective)
      for (int i = 0; i < count; i++)
         hypredrv_AlgebraVectorDestroy(updates[i].kind, updates[i].handle);
   return status;
}

static int
RHSUpdates(hypredrv_t *hypredrv, HYPRE_IJVector rhs, bool owned,
           hypredrv_VectorUpdate updates[2])
{
   updates[0] = hypredrv_IJUpdate(&hypredrv->vec_b, rhs, owned);
   updates[1] = hypredrv_IJUpdate(&hypredrv->vec_xref, NULL, false);
   if (hypredrv->vec_b.handle != (HYPRE_Vector)rhs && hypredrv->vec_b.owned &&
       hypredrv->vec_xref.handle == hypredrv->vec_b.handle)
      return 2;
   return 1;
}

static uint32_t
RHSRange(hypredrv_t *hypredrv, const char *missing, const char *label,
         HYPRE_BigInt *first, HYPRE_BigInt *last)
{
   if (!hypredrv->vec_b.handle)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s", missing);
   return hypredrv_RecordHypreError(
      label,
      HYPRE_IJVectorGetLocalRange(hypredrv_VectorSlotIJ(&hypredrv->vec_b), first, last));
}

static uint32_t
IJVectorReadFromFile(MPI_Comm comm, const char *filename, HYPRE_MemoryLocation memloc,
                     HYPRE_IJVector *vector_ptr)
{
   if (hypredrv_DistributedErrorStateSync(comm)) return hypredrv_ErrorCodeGet();
   int       binary = hypredrv_CheckBinaryDataExists(filename);
   int       nparts = hypredrv_CountNumberOfPartitions(filename);
   const int req[2] = {binary, nparts};
   int       nprocs = 1, rank = 0;
   MPI_Comm_size(comm, &nprocs);
   MPI_Comm_rank(comm, &rank);
   if (!hypredrv_CommIntsAgree(comm, req, 2))
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Vector input format and partition count must agree across ranks");
   if (!binary && nparts && nparts != nprocs)
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "ASCII input '%s' has %d part(s) but runs on %d MPI rank(s); use matching "
         "ranks or binary input",
         filename, nparts, nprocs);
   bool use_multipart = (bool)(binary && nparts >= nprocs);
   bool use_hypre_bin = false;
#if HYPRE_CHECK_MIN_VERSION(23000, 0)
   use_hypre_bin = (bool)(binary && !use_multipart);
#endif
   if (!use_multipart)
   {
      if (HypreReaderNameFits(filename))
      {
         char part[MAX_FILENAME_LENGTH + 32];
         snprintf(part, sizeof(part), "%s.%05d%s", filename, rank,
                  use_hypre_bin ? ".bin" : "");
         FILE *fp = fopen(part, "r");
         if (!fp)
         {
            FileNotFound(filename);
         }
         else
         {
            fclose(fp);
            if (!binary) IJTextHeaderValid("vector", filename, rank, 2);
         }
      }
   }
   if (hypredrv_DistributedErrorStateSync(comm)) return hypredrv_ErrorCodeGet();
   HypreReadBegin();
   if (use_multipart)
      hypredrv_IJVectorReadMultipartBinary(filename, comm, (uint64_t)nparts, memloc,
                                           vector_ptr);
#if HYPRE_CHECK_MIN_VERSION(23000, 0)
   else if (use_hypre_bin)
      HYPRE_IJVectorReadBinary(filename, comm, HYPRE_PARCSR, vector_ptr);
#endif
   else HYPRE_IJVectorRead(filename, comm, HYPRE_PARCSR, vector_ptr);

   if (!hypredrv_ErrorCodeActive())
      HypreReadCheck("vector", filename, *vector_ptr != NULL);
   return LS_SYNC(comm, hypredrv_ErrorCodeGet());
}

#if HYPRE_CHECK_MIN_VERSION(22600, 0)
static uint32_t
MatrixMarketReadSerialCSR(const char *filename, HYPRE_BigInt dims[2],
                          HYPRE_BigInt **indptr, HYPRE_BigInt **cols,
                          HYPRE_Complex **vals)
{
   HYPRE_IJMatrix ij_A = NULL;
   HypreReadBegin();
   HYPRE_IJMatrixReadMM(filename, MPI_COMM_SELF, HYPRE_PARCSR, &ij_A);
   uint32_t code = HypreReadCheck("matrix", filename, ij_A != NULL);
   if (code) goto done;
   HYPRE_ParCSRMatrix par_A    = hypredrv_IJMatrixParCSR(ij_A);
   HYPRE_BigInt       num_rows = 0, num_cols = 0;
   if (!par_A || HYPRE_ParCSRMatrixGetDims(par_A, &num_rows, &num_cols) ||
       num_rows <= 0 || num_rows != num_cols)
   {
      code = hypredrv_ErrorFail(
         par_A ? ERROR_INVALID_VAL : ERROR_HYPRE_INTERNAL,
         par_A ? "MPI Matrix Market input must be a nonempty square matrix"
               : "Could not access the serial Matrix Market matrix");
      goto done;
   }
   hypredrv_ParCSRMatrixMigrate(par_A, HYPRE_MEMORY_HOST);
   hypre_CSRMatrix *diag      = hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)par_A);
   HYPRE_Int        nnz       = hypre_CSRMatrixNumNonzeros(diag);
   size_t           nnz_alloc = nnz > 0 ? (size_t)nnz : 1u;
   *indptr = hypre_TAlloc(HYPRE_BigInt, (size_t)num_rows + 1u, HYPRE_MEMORY_HOST);
   *cols   = hypre_TAlloc(HYPRE_BigInt, nnz_alloc, HYPRE_MEMORY_HOST);
   *vals   = hypre_TAlloc(HYPRE_Complex, nnz_alloc, HYPRE_MEMORY_HOST);
   if (!*indptr || !*cols || !*vals)
   {
      code = hypredrv_ErrorFail(ERROR_UNKNOWN,
                                "Could not allocate the serial Matrix Market CSR");
      goto done;
   }
   const HYPRE_Int *di = hypre_CSRMatrixI(diag), *dj = hypre_CSRMatrixJ(diag);
   for (HYPRE_BigInt r = 0; r <= num_rows; r++) (*indptr)[r] = (HYPRE_BigInt)di[r];
   for (HYPRE_Int e = 0; e < nnz; e++) (*cols)[e] = (HYPRE_BigInt)dj[e];
   if (nnz) memcpy(*vals, hypre_CSRMatrixData(diag), (size_t)nnz * sizeof(**vals));
   dims[0] = num_rows;
   dims[1] = (HYPRE_BigInt)nnz;
done:
   if (ij_A) HYPRE_IJMatrixDestroy(ij_A);
   return code;
}

static uint32_t
MatrixMarketScatterRanges(uint64_t num_rows, const HYPRE_BigInt *g_indptr, int nprocs,
                          int *meta)
{
   uint32_t status = ERROR_NONE;
   int     *rc = meta, *rd = meta + nprocs;
   int     *nc = meta + (2u * (size_t)nprocs), *nd = meta + (3u * (size_t)nprocs);
   for (int p = 0; !status && p < nprocs; p++)
   {
      uint64_t ps = 0, pr = 0;
      hypredrv_MultipartRange(num_rows, nprocs, p, &ps, &pr);
      HYPRE_BigInt ns = g_indptr[ps], nn = g_indptr[ps + pr] - ns;
      if (pr + 1 > INT_MAX || ps > INT_MAX || ns > INT_MAX || nn > INT_MAX)
         status = hypredrv_ErrorFail(
            ERROR_INVALID_VAL,
            "Matrix Market row or nonzero partition exceeds MPI Scatterv limits");
      rc[p] = (int)(pr + 1);
      rd[p] = (int)ps;
      nc[p] = (int)nn;
      nd[p] = (int)ns;
   }
   return status;
}

static uint32_t
MatrixMarketReadDistributed(MPI_Comm comm, HYPRE_MemoryLocation memloc,
                            const char *filename, HYPRE_IJMatrix *matrix_ptr)
{
   int            rank = 0, nprocs = 1, local_nnz = 0;
   uint32_t       status   = ERROR_NONE;
   HYPRE_BigInt   dims[2]  = {0, 0};
   HYPRE_BigInt  *g_indptr = NULL, *g_cols = NULL, *l_indptr = NULL, *l_cols = NULL;
   HYPRE_Complex *g_vals = NULL, *l_vals = NULL;
   int           *meta = NULL, *rc = NULL, *rd = NULL, *nc = NULL, *nd = NULL;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &nprocs);

   if (!rank)
      status = MatrixMarketReadSerialCSR(filename, dims, &g_indptr, &g_cols, &g_vals);
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) goto cleanup;
   MPI_Bcast(dims, 2, HYPRE_MPI_BIG_INT, 0, comm);
   if (dims[0] < nprocs || dims[0] >= INT_MAX || dims[1] > INT_MAX)
   {
      status = hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "MPI Matrix Market distribution requires a square matrix with at least one row "
         "per rank and fewer than INT_MAX rows and entries");
      goto cleanup;
   }

   uint64_t p_start = 0, p_rows = 0;
   hypredrv_MultipartRange((uint64_t)dims[0], nprocs, rank, &p_start, &p_rows);
   HYPRE_BigInt row_start = (HYPRE_BigInt)p_start, local_rows = (HYPRE_BigInt)p_rows;
   if (!rank)
   {
      meta = hypre_TAlloc(int, (size_t)nprocs * 4u, HYPRE_MEMORY_HOST);
      if (!meta) status = ERROR_ALLOCATION;
   }
   if (!rank && !status)
   {
      rc     = meta;
      rd     = meta + nprocs;
      nc     = meta + ((size_t)2 * (size_t)nprocs);
      nd     = meta + ((size_t)3 * (size_t)nprocs);
      status = MatrixMarketScatterRanges((uint64_t)dims[0], g_indptr, nprocs, meta);
   }
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) goto cleanup;

   MPI_Scatter(nc, 1, MPI_INT, &local_nnz, 1, MPI_INT, 0, comm);
   size_t l_nnz_alloc = local_nnz > 0 ? (size_t)local_nnz : 1u;
   l_indptr = hypre_TAlloc(HYPRE_BigInt, (size_t)local_rows + 1u, HYPRE_MEMORY_HOST);
   l_cols   = hypre_TAlloc(HYPRE_BigInt, l_nnz_alloc, HYPRE_MEMORY_HOST);
   l_vals   = hypre_TAlloc(HYPRE_Complex, l_nnz_alloc, HYPRE_MEMORY_HOST);
   if (!l_indptr || !l_cols || !l_vals)
      status = hypredrv_ErrorFail(
         ERROR_UNKNOWN, "Could not allocate the local Matrix Market CSR partition");
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) goto cleanup;

   MPI_Scatterv(g_indptr, rc, rd, HYPRE_MPI_BIG_INT, l_indptr, (int)local_rows + 1,
                HYPRE_MPI_BIG_INT, 0, comm);
   for (HYPRE_BigInt i = 0, base = l_indptr[0]; i <= local_rows; i++) l_indptr[i] -= base;
   MPI_Scatterv(g_cols, nc, nd, HYPRE_MPI_BIG_INT, l_cols, local_nnz, HYPRE_MPI_BIG_INT,
                0, comm);
   MPI_Scatterv(g_vals, nc, nd, HYPRE_MPI_COMPLEX, l_vals, local_nnz, HYPRE_MPI_COMPLEX,
                0, comm);
   CSRValues vals = {.is_real = false, .u.complex = l_vals};
   status =
      CSRAssembleIJMatrix(comm, rank, row_start, row_start + local_rows - 1, l_indptr,
                          l_cols, vals, memloc, "Matrix Market", matrix_ptr);

cleanup:
   hypre_TFree(l_indptr, HYPRE_MEMORY_HOST);
   hypre_TFree(l_cols, HYPRE_MEMORY_HOST);
   hypre_TFree(l_vals, HYPRE_MEMORY_HOST);
   hypre_TFree(g_indptr, HYPRE_MEMORY_HOST);
   hypre_TFree(g_cols, HYPRE_MEMORY_HOST);
   hypre_TFree(g_vals, HYPRE_MEMORY_HOST);
   hypre_TFree(meta, HYPRE_MEMORY_HOST);
   return status;
}

#endif

static bool
MatrixInputReadable(MatrixInputFormat fmt, const char *filename, int rank, int nparts,
                    int nprocs)
{
   char        part[MAX_FILENAME_LENGTH + 32];
   const char *check_path = filename;
   if (fmt == MATRIX_INPUT_ASCII)
   {
      snprintf(part, sizeof(part), "%s.%05d", filename, rank);
      check_path = part;
      if (nparts && nparts != nprocs)
         hypredrv_ErrorFail(
            ERROR_INVALID_VAL,
            "ASCII input '%s' has %d part(s) but runs on %d MPI rank(s); use matching "
            "ranks or binary input",
            filename, nparts, nprocs);
   }
   bool readable = (bool)(nparts >= nprocs);
   if (fmt != MATRIX_INPUT_BINARY)
   {
      FILE *fp = fopen(check_path, "r");
      readable = (bool)(fp != NULL);
      if (fp) fclose(fp);
   }
   return readable;
}

static bool
MatrixInputValidate(MPI_Comm comm, MatrixInputFormat fmt, const LS_args *args,
                    const char *filename, int rank, int nparts, int nprocs)
{
   const int req[3] = {(int)fmt, nparts, (int)args->type};
   if (!hypredrv_CommIntsAgree(comm, req, 3))
   {
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Matrix input format and partition count must agree across ranks");
      return false;
   }
#if !HYPRE_CHECK_MIN_VERSION(22600, 0)
   if (args->type == 3)
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Matrix Market input (type: mtx) needs hypre >= 2.26.0: '%s'",
                         filename);
   else
#endif
      if (fmt == MATRIX_INPUT_BINARY || HypreReaderNameFits(filename))
   {
      if (!MatrixInputReadable(fmt, filename, rank, nparts, nprocs))
         FileNotFound(filename);
      else if (fmt == MATRIX_INPUT_ASCII) IJTextHeaderValid("matrix", filename, rank, 4);
   }
   return (bool)(!hypredrv_DistributedErrorStateSync(comm));
}

static void
IJMatrixReadFromFile(MPI_Comm comm, const LS_args *args, const char *filename,
                     HYPRE_IJMatrix *matrix_ptr)
{
   MatrixInputFormat fmt = args->type == 1 && hypredrv_CheckBinaryDataExists(filename)
                              ? MATRIX_INPUT_BINARY
                              : MATRIX_INPUT_ASCII;
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   if (args->type == 3) fmt = MATRIX_INPUT_MARKET;
#endif
   int nparts =
      fmt == MATRIX_INPUT_MARKET ? 0 : hypredrv_CountNumberOfPartitions(filename);
   int nprocs = 1, rank = 0;
   MPI_Comm_size(comm, &nprocs);
   MPI_Comm_rank(comm, &rank);
   if (!MatrixInputValidate(comm, fmt, args, filename, rank, nparts, nprocs)) return;
   HYPRE_MemoryLocation location =
      (args->exec_policy) ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST;
   /* The file exists on every rank (checked above), so a failure from here on is a
    * read error, reported with hypre's description rather than as a missing file. */
   HypreReadBegin();
   if (fmt == MATRIX_INPUT_BINARY)
   {
      hypredrv_IJMatrixReadMultipartBinary(filename, comm, (uint64_t)nparts, location,
                                           matrix_ptr);
   }
#if HYPRE_CHECK_MIN_VERSION(22600, 0)
   else if (fmt == MATRIX_INPUT_MARKET && nprocs > 1)
   {
      if (MatrixMarketReadDistributed(comm, location, filename, matrix_ptr)) return;
   }
   else if (fmt == MATRIX_INPUT_MARKET)
   {
      HYPRE_IJMatrixReadMM(filename, comm, HYPRE_PARCSR, matrix_ptr);
   }
#endif
   else
   {
      HYPRE_IJMatrixRead(filename, comm, HYPRE_PARCSR, matrix_ptr);
   }
   if (hypredrv_ErrorCodeActive() ||
       HypreReadCheck("matrix", filename, *matrix_ptr != NULL))
      return;
#if HYPREDRV_HAVE_MEMORY_APIS
   if (args->exec_policy) hypredrv_IJMatrixMigrate(*matrix_ptr, HYPRE_MEMORY_DEVICE);
#endif
}

/* Struct/SStruct attachments are caller-built handles, admitted rank-locally here; their
 * layouts are checked together when a solver workflow starts. */
static uint32_t
StructuredReject(const hypredrv_t *hypredrv, const char *label, const char *problem)
{
   return hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s (linear_system.interface: %s): %s",
                             label, hypredrv_InterfaceName(hypredrv->iface), problem);
}

static uint32_t
StructuredAttachMatrix(hypredrv_t *hypredrv, hypredrv_MatrixSlot *slot, HYPRE_Matrix A,
                       const char *label)
{
   const char *problem =
      hypredrv_AlgebraMatrixProblem(hypredrv->iface, hypredrv->comm, A);
   uint32_t status = problem ? StructuredReject(hypredrv, label, problem) : ERROR_NONE;
   status |= hypredrv_HypreConsumeErrors(MPI_COMM_SELF);
   if (status) return status;
   hypredrv_ObjectReplaceMatrix(
      hypredrv, slot, A, hypredrv_AttachmentIsOwned(hypredrv->lib_mode), hypredrv->iface);
   hypredrv->precmat_sequence_cache_args = NULL;
   return hypredrv_ErrorCodeGet();
}

static uint32_t
StructuredAttachVector(hypredrv_t *hypredrv, hypredrv_VectorSlot *slot, HYPRE_Vector v,
                       bool owned, const char *label)
{
   const char *problem =
      hypredrv_AlgebraVectorProblem(hypredrv->iface, hypredrv->comm, v);
   uint32_t status = problem ? StructuredReject(hypredrv, label, problem) : ERROR_NONE;
   status |= hypredrv_HypreConsumeErrors(MPI_COMM_SELF);
   if (status) return status;
   const hypredrv_VectorUpdate update = {slot, v, owned, hypredrv->iface};
   hypredrv_ObjectInstallVectors(hypredrv, 1, &update);
   return hypredrv_ErrorCodeGet();
}

/* Collective: a zero vector laid out like the installed RHS. */
static uint32_t
StructuredCreateLikeRHS(hypredrv_t *hypredrv, const char *label, HYPRE_Vector *created)
{
   uint32_t status = ERROR_NONE;
   *created        = NULL;
   if (!hypredrv->vec_b.handle)
      status = hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s: RHS must be set first", label);
   if ((status = LS_SYNC(hypredrv->comm, status)) != ERROR_NONE) return status;
   LINSYS_HYPRE_CALL(label, hypredrv_AlgebraVectorCreateLike(
                               hypredrv->iface, hypredrv->vec_b.handle, created));
   return LS_SYNC(hypredrv->comm, status | hypredrv_HypreConsumeErrors(hypredrv->comm));
}

/* A caller's matrix (local), or by default the system matrix (collective). */
static uint32_t
StructuredSetPrecMatrix(hypredrv_t *hypredrv, HYPRE_Matrix matrix)
{
   if (matrix)
      return StructuredAttachMatrix(hypredrv, &hypredrv->mat_M, matrix, "SetPrecMatrix");
   if (!hypredrv->mat_A.handle)
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Default preconditioner matrix requires an installed system matrix");
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) return hypredrv_ErrorCodeGet();
   hypredrv_ObjectReplaceMatrix(hypredrv, &hypredrv->mat_M, hypredrv->mat_A.handle, false,
                                hypredrv->iface);
   hypredrv->precmat_sequence_cache_args = NULL;
   return hypredrv_ErrorCodeGet();
}

static void
InstallMainMatrix(hypredrv_t *hypredrv, HYPRE_IJMatrix mat, bool owned, bool keep_M)
{
   if (!keep_M) hypredrv->precmat_sequence_cache_args = NULL;
   hypredrv_ObjectReplaceIJMatrix(hypredrv, &hypredrv->mat_A, mat, owned);
   if (!keep_M) hypredrv_ObjectReplaceIJMatrix(hypredrv, &hypredrv->mat_M, mat, false);
}

static uint32_t
ValidateAndPrepareMatrix(hypredrv_t *hypredrv, HYPRE_IJMatrix matrix, const char *label)
{
   uint32_t status = matrix ? hypredrv_IJMatrixValidate(matrix, label) : ERROR_NONE;
   if (!status) hypredrv_ObjectPrepareExecution(hypredrv, matrix, 1);
   return status | hypredrv_HypreConsumeErrors(MPI_COMM_SELF);
}

uint32_t
hypredrv_LinearSystemSetMatrix(hypredrv_t *hypredrv, HYPRE_Matrix handle)
{
   if (hypredrv_InterfaceIsStructured(hypredrv->iface))
   {
      uint32_t status =
         StructuredAttachMatrix(hypredrv, &hypredrv->mat_A, handle, "SetMatrix");
      if (!status)
         hypredrv_ObjectReplaceMatrix(hypredrv, &hypredrv->mat_M, handle, false,
                                      hypredrv->iface);
      return status;
   }
   HYPRE_IJMatrix matrix = (HYPRE_IJMatrix)handle;
   uint32_t       status = ValidateAndPrepareMatrix(hypredrv, matrix, "SetMatrix");
   if (!status)
      InstallMainMatrix(hypredrv, matrix, hypredrv_AttachmentIsOwned(hypredrv->lib_mode),
                        false);
   return status ? status : hypredrv_ErrorCodeGet();
}

static bool
LoadConfiguredMatrix(hypredrv_t *hypredrv, int ls_id, const char *tag, bool is_seq,
                     const char *path, int seq_id, HYPRE_IJMatrix *out)
{
   MPI_Comm       comm = hypredrv->comm;
   const LS_args *args = &hypredrv->iargs->ls;
   if (is_seq)
   {
      LS_LOG(3, hypredrv, ls_id, "%s source: sequence file '%s', system %d", tag, path,
             seq_id);
      hypredrv_LSSeqReadMatrix(comm, path, seq_id, MEMLOC_GET(args), out);
   }
   else
   {
      LS_LOG(3, hypredrv, ls_id, "%s source: '%s'", tag, path);
      IJMatrixReadFromFile(comm, args, path, out);
   }
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      if (*out) HYPRE_IJMatrixDestroy(*out);
      *out = NULL;
      LS_LOG(2, hypredrv, ls_id, "%s read failed from '%s'", tag, path);
      return false;
   }
   return true;
}

uint32_t
hypredrv_LinearSystemReadMatrix(hypredrv_t *hypredrv)
{
   MPI_Comm comm = hypredrv->comm;
   if (!hypredrv->iargs)
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "Matrix input requires parsed arguments");
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_DistributedErrorStateSync(comm)) return hypredrv_ErrorCodeGet();

   const LS_args *args   = &hypredrv->iargs->ls;
   int            ls_id  = hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1;
   const int      req[2] = {args->sequence_filename[0] != '\0', ls_id};
   if (!hypredrv_CommIntsAgree(comm, req, 2))
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Matrix source and system index must agree across ranks");
   char filename[MAX_FILENAME_LENGTH] = {0};
   if (!req[0])
      DataFilenameResolve(args, ls_id, args->matrix_filename, args->matrix_basename,
                          filename, sizeof(filename), true);
   if (hypredrv_DistributedErrorStateSync(comm)) return hypredrv_ErrorCodeGet();
   hypredrv_ObjectApplyRuntimeSettings(hypredrv);
   hypredrv_StatsAnnotate(hypredrv->stats, HYPREDRV_ANNOTATE_BEGIN, "matrix");
   LS_LOG(3, hypredrv, ls_id, "matrix read begin");
   HYPRE_IJMatrix repl = NULL;
   bool           ok =
      LoadConfiguredMatrix(hypredrv, ls_id, "matrix", (bool)req[0],
                           req[0] ? args->sequence_filename : filename, ls_id, &repl);
   hypredrv_StatsAnnotate(hypredrv->stats, HYPREDRV_ANNOTATE_END, "matrix");
   if (!ok) return hypredrv_ErrorCodeGet();
   InstallMainMatrix(hypredrv, repl, true, (bool)HAS_CACHED_PRECMAT(hypredrv));
   LS_LOG(3, hypredrv, ls_id, "matrix read end");
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_LinearSystemSetMatrixFromCSR(hypredrv_t *hypredrv, HYPRE_BigInt row_start,
                                      HYPRE_BigInt row_end, const HYPRE_BigInt *indptr,
                                      const HYPRE_BigInt *col_indices,
                                      const HYPRE_Real   *data)
{
   hypredrv_ObjectApplyRuntimeSettings(hypredrv);
   HYPRE_IJMatrix matrix = NULL;
   CSRValues      vals   = {.is_real = true, .u.real = data};
   uint32_t       status = CSRAssembleIJMatrix(
      hypredrv->comm, hypredrv->mypid, row_start, row_end, indptr, col_indices, vals,
      OBJ_MEMLOC(hypredrv), "SetMatrixFromCSR", &matrix);
   if (!status) InstallMainMatrix(hypredrv, matrix, true, false);
   return status;
}

uint32_t
hypredrv_LinearSystemSetRHSFromArray(hypredrv_t *hypredrv, HYPRE_BigInt row_start,
                                     HYPRE_BigInt row_end, const HYPRE_Real *values)
{
   MPI_Comm              comm    = hypredrv->comm;
   uint32_t              status  = ERROR_NONE;
   HYPRE_Complex        *storage = NULL;
   const HYPRE_Complex  *native  = NULL;
   HYPRE_Int             nrows   = 0;
   HYPRE_IJVector        rhs     = NULL;
   hypredrv_VectorUpdate updates[2];
   hypredrv_ObjectApplyRuntimeSettings(hypredrv);
   if (!values)
      status = hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                  "SetRHSFromArray: values must be non-NULL");
   if (!ArrayRowCount("SetRHSFromArray", row_start, row_end, &nrows))
      status = ERROR_INVALID_VAL;
   if (!hypredrv->mat_A.handle)
   {
      status = hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "HYPREDRV_LinearSystemSetRHSFromArray: matrix must be set before RHS");
   }
   else
   {
      HYPRE_BigInt ilower = 0, iupper = -1, jlower = 0, jupper = -1;
      HYPRE_Int    code = HYPRE_IJMatrixGetLocalRange(
         hypredrv_MatrixSlotIJ(&hypredrv->mat_A), &ilower, &iupper, &jlower, &jupper);
      status |=
         hypredrv_RecordHypreError("SetRHSFromArray: query matrix local range", code);
      if (!code && (row_start != ilower || row_end != iupper))
         status |= hypredrv_ErrorFail(
            ERROR_INVALID_VAL,
            "HYPREDRV_LinearSystemSetRHSFromArray: RHS row range [%lld, %lld] does not "
            "match matrix row range [%lld, %lld]",
            (long long)row_start, (long long)row_end, (long long)ilower,
            (long long)iupper);
   }
   if (!status)
   {
      native = RealValuesToComplex(values, nrows, &storage);
      if (!native) status = ERROR_ALLOCATION;
   }
   if ((status = LS_SYNC(comm, status)) == ERROR_NONE)
      status = CreateVector(comm, row_start, row_end, OBJ_MEMLOC(hypredrv),
                            "SetRHSFromArray", nrows, native, &rhs);
   free(storage);
   return VectorsFinish(hypredrv, true, status, RHSUpdates(hypredrv, rhs, true, updates),
                        updates);
}

static bool
MatrixMarketReadVectorOnRoot(const char *filename, HYPRE_BigInt rows,
                             HYPRE_Complex **values)
{
   FILE *fp = fopen(filename, "r");
   if (!fp)
   {
      hypredrv_ErrorFail(ERROR_FILE_NOT_FOUND, "Cannot open file %s", filename);
      return false;
   }
   char line[1024];
   bool ok = false;
   do
      if (!fgets(line, sizeof(line), fp)) goto bad_size;
   while (line[0] == '%');

   char *next = NULL, *end = NULL;
   errno       = 0;
   long long m = strtoll(line, &next, 10);
   long long n =
      (m > 0 && m == rows && isspace((unsigned char)*next)) ? strtoll(next, &end, 10) : 0;
   if (n != 1 || errno == ERANGE || end[strspn(end, " \t\r\n\f\v")] != '\0')
      goto bad_size;
   *values = hypredrv_Calloc((size_t)rows, sizeof(**values), "Matrix Market RHS");
   if (!*values) goto cleanup;
   for (HYPRE_BigInt i = 0; i < rows; i++)
   {
      HYPRE_Real val = 0;
      if (!fgets(line, sizeof(line), fp) ||
          !hypredrv_ParseReal(line, sizeof(val), &val) ||
          (!strchr(line, '\n') && !feof(fp)))
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL,
                            "Invalid or missing RHS value at index %lld in %s",
                            (long long)i, filename);
         goto cleanup;
      }
      (*values)[i] = (HYPRE_Complex)val;
   }
   ok = true;
   goto cleanup;

bad_size:
   hypredrv_ErrorFail(ERROR_INVALID_VAL, "Expected a %lld by 1 RHS vector in %s",
                      (long long)rows, filename);
cleanup:
   fclose(fp);
   return ok;
}

static bool
RHSMatrixMarketRead(MPI_Comm comm, HYPRE_MemoryLocation memloc, HYPRE_IJMatrix mat,
                    const char *filename, HYPRE_IJVector *rhs_ptr)
{
   const char    *label    = "Matrix Market RHS";
   uint32_t       status   = ERROR_NONE;
   HYPRE_Complex *all_vals = NULL, *local_vals = NULL;
   int           *meta = NULL, *counts = NULL, *offsets = NULL;
   int            rank = 0, size = 1;
   HYPRE_Int      count = 0;
   HYPRE_BigInt   first = 0, last = -1, jlower = 0, jupper = -1, rows = 0, cols = 0;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &size);

   HYPRE_ParCSRMatrix par = hypredrv_IJMatrixParCSR(mat);
   LINSYS_HYPRE_CALL(label, par ? HYPRE_ParCSRMatrixGetDims(par, &rows, &cols) : 1);
   LINSYS_HYPRE_CALL(label,
                     HYPRE_IJMatrixGetLocalRange(mat, &first, &last, &jlower, &jupper));
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) goto cleanup;

   if (last >= first && !ArrayRowCount(label, first, last, &count))
      status = ERROR_INVALID_VAL;
   if (count > INT_MAX)
      status =
         hypredrv_ErrorFail(ERROR_INVALID_VAL, "Local RHS size exceeds MPI int range");
   local_vals = hypredrv_Calloc((size_t)count, sizeof(*local_vals), label);
   if (!local_vals) status |= ERROR_ALLOCATION;
   if (!rank)
   {
      meta    = hypredrv_Calloc((size_t)size * 2u, sizeof(*meta), label);
      counts  = meta;
      offsets = meta ? meta + size : NULL;
      if (!meta) status |= ERROR_ALLOCATION;
   }
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) goto cleanup;

   int icount = (int)count;
   MPI_Gather(&icount, 1, MPI_INT, counts, 1, MPI_INT, 0, comm);
   if (!rank)
   {
      uintmax_t off = 0;
      for (int i = 0; i < size && !status; i++)
      {
         if (counts[i] && off > INT_MAX)
            status = hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                        "RHS partition does not fit MPI_Scatterv");
         offsets[i] = counts[i] ? (int)off : 0;
         off += (unsigned int)counts[i];
      }
      if (!status && !MatrixMarketReadVectorOnRoot(filename, rows, &all_vals))
         status = hypredrv_ErrorCodeGet();
   }
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) goto cleanup;
   MPI_Scatterv(all_vals, counts, offsets, HYPRE_MPI_COMPLEX, local_vals, icount,
                HYPRE_MPI_COMPLEX, 0, comm);
   status = CreateVector(comm, first, last, memloc, label, count, local_vals, rhs_ptr);
cleanup:
   free(all_vals);
   free(local_vals);
   free(meta);
   return (bool)(status == ERROR_NONE);
}

static uint32_t
RHSReadConfigured(hypredrv_t *hypredrv, const LS_args *args, HYPRE_BigInt first,
                  HYPRE_BigInt last, HYPRE_IJVector *rhs)
{
   MPI_Comm comm   = hypredrv->comm;
   uint32_t status = ERROR_NONE;
   int      ls_id  = hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1;
   bool     ok     = false;
   if (args->sequence_filename[0])
   {
      HYPREDRV_LOG_OBJECTF(3, hypredrv, "rhs source: sequence file '%s'",
                           args->sequence_filename);
      ok = (bool)hypredrv_LSSeqReadRHS(comm, args->sequence_filename, ls_id,
                                       MEMLOC_GET(args), rhs);
   }
   else
   {
      char filename[MAX_FILENAME_LENGTH] = {0};
      if (!DataFilenameResolve(args, ls_id, args->rhs_filename, args->rhs_basename,
                               filename, sizeof(filename), true))
         status = ERROR_FILE_NOT_FOUND;
      if ((status = LS_SYNC(comm, status)) != ERROR_NONE) return status;
      HYPREDRV_LOG_OBJECTF(3, hypredrv, "rhs source: '%s'", filename);
      if (args->type == 3)
         ok = RHSMatrixMarketRead(comm, MEMLOC_GET(args),
                                  hypredrv_MatrixSlotIJ(&hypredrv->mat_A), filename, rhs);
      else
         ok = (bool)((status = IJVectorReadFromFile(comm, filename, MEMLOC_GET(args),
                                                    rhs)) == ERROR_NONE);
   }
   status |= hypredrv_ErrorCodeGet();
   if (!ok || !*rhs || HYPRE_GetError())
      status |= hypredrv_ErrorFail(ERROR_FILE_NOT_FOUND,
                                   "Could not read the configured RHS vector");
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) return status;
   HYPRE_BigInt vf = 0, vl = -1;
   status = hypredrv_IJVectorValidate(*rhs, true, "RHS file", NULL);
   LINSYS_HYPRE_CALL("RHS file", HYPRE_IJVectorGetLocalRange(*rhs, &vf, &vl));
   if (!status && (vf != first || vl != last))
      status = hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "RHS file must have one component and match the matrix row range");
   LINSYS_HYPRE_CALL("SetRHS", hypredrv_IJVectorMigrate(*rhs, MEMLOC_GET(args)));
   return status;
}

static uint32_t
RHSGenerate(hypredrv_t *hypredrv, const LS_args *args, int mode, HYPRE_BigInt first,
            HYPRE_BigInt last, HYPRE_BigInt col_first, HYPRE_BigInt col_last,
            HYPRE_IJVector *rhs, HYPRE_IJVector *reference)
{
   HYPREDRV_LOG_OBJECTF(3, hypredrv, "rhs source: generated mode=%d", mode);
   uint32_t        status  = CreateAssembledVector(hypredrv, first, last, rhs);
   HYPRE_ParVector par_rhs = hypredrv_IJVectorParVector(*rhs);
   if (mode != 4)
   {
      LINSYS_HYPRE_CALL("SetRHS", FILL_GEN_VEC(par_rhs, mode));
      return status;
   }
   if ((status = LS_SYNC(hypredrv->comm, status)) != ERROR_NONE) return status;
   status = CreateAssembledVector(hypredrv, col_first, col_last, reference);
   HYPRE_ParVector    par_ref = hypredrv_IJVectorParVector(*reference);
   HYPRE_ParCSRMatrix par_A =
      hypredrv_IJMatrixParCSR(hypredrv_MatrixSlotIJ(&hypredrv->mat_A));
   if (!status)
      status = hypredrv_IJMatrixValidate(hypredrv_MatrixSlotIJ(&hypredrv->mat_A),
                                         "Random-solution RHS");
   if ((status = LS_SYNC(hypredrv->comm, status)) != ERROR_NONE) return status;
   HYPRE_MemoryLocation orig_loc =
      hypre_ParCSRMatrixMemoryLocation((hypre_ParCSRMatrix *)par_A);
   HYPRE_MemoryLocation target = MEMLOC_GET(args);
   if (orig_loc != target)
      LINSYS_HYPRE_CALL("SetRHS", hypredrv_ParCSRMatrixMigrate(par_A, target));
   LINSYS_HYPRE_CALL("SetRHS", HYPRE_ParVectorSetRandomValues(par_ref, 2023));
   if ((status = LS_SYNC(hypredrv->comm, status)) == ERROR_NONE)
      LINSYS_HYPRE_CALL("SetRHS",
                        HYPRE_ParCSRMatrixMatvec(1.0, par_A, par_ref, 0.0, par_rhs));
   if (orig_loc != target)
      status |= hypredrv_RecordHypreError("SetRHS: restore matrix storage",
                                          hypredrv_ParCSRMatrixMigrate(par_A, orig_loc));
   return status;
}

uint32_t
hypredrv_LinearSystemSetRHS(hypredrv_t *hypredrv, HYPRE_Vector handle)
{
   if (hypredrv_InterfaceIsStructured(hypredrv->iface))
      return handle
                ? StructuredAttachVector(hypredrv, &hypredrv->vec_b, handle,
                                         hypredrv_AttachmentIsOwned(hypredrv->lib_mode),
                                         "SetRHS")
                : StructuredReject(hypredrv, "SetRHS(NULL)",
                                   "generating or reading a right-hand side is not "
                                   "supported; attach a vector assembled with hypre");
   HYPRE_IJVector        vector = (HYPRE_IJVector)handle;
   hypredrv_VectorUpdate updates[2];
   if (vector)
   {
      int count = RHSUpdates(hypredrv, vector,
                             hypredrv_AttachmentIsOwned(hypredrv->lib_mode), updates);
      return VectorsFinish(hypredrv, false,
                           PrepareUserVector(hypredrv, vector, true, "SetRHS"), count,
                           updates);
   }
   MPI_Comm comm = hypredrv->comm;
   if (!hypredrv->iargs)
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "SetRHS(NULL): input arguments not parsed");
   if (!hypredrv->mat_A.handle)
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "SetRHS(NULL): matrix must be set first");
   if (hypredrv_DistributedErrorStateSync(comm)) return hypredrv_ErrorCodeGet();

   const LS_args *args   = &hypredrv->iargs->ls;
   uint32_t       status = ERROR_NONE;
   HYPRE_IJVector rhs = NULL, reference = NULL;
   HYPRE_BigInt   first = 0, last = -1, col_first = 0, col_last = -1;
   int            mode = (int)args->rhs_mode, src = mode;
   if (mode == 2) src = args->sequence_filename[0] ? RHS_SRC_SEQ : RHS_SRC_FILE;
   const int req[2] = {src, src == RHS_SRC_FILE && args->type == 3};

   hypredrv_StatsAnnotate(hypredrv->stats, HYPREDRV_ANNOTATE_BEGIN, "rhs");
   HYPREDRV_LOG_OBJECTF(3, hypredrv, "rhs setup begin (rhs_mode=%d)", mode);
   if (!hypredrv_CommIntsAgree(comm, req, 2))
      status = hypredrv_ErrorFail(
         ERROR_INVALID_VAL, "RHS source, mode, and file format must agree across ranks");
   hypredrv_ObjectApplyRuntimeSettings(hypredrv);
   LINSYS_HYPRE_CALL("SetRHS",
                     HYPRE_IJMatrixGetLocalRange(hypredrv_MatrixSlotIJ(&hypredrv->mat_A),
                                                 &first, &last, &col_first, &col_last));
   if ((status = LS_SYNC(comm, status)) == ERROR_NONE)
      status = mode == 2 ? RHSReadConfigured(hypredrv, args, first, last, &rhs)
                         : RHSGenerate(hypredrv, args, mode, first, last, col_first,
                                       col_last, &rhs, &reference);
   updates[0] = hypredrv_IJUpdate(&hypredrv->vec_b, rhs, true);
   updates[1] = hypredrv_IJUpdate(&hypredrv->vec_xref, reference, true);
   status     = VectorsFinish(hypredrv, true, status, 2, updates);
   hypredrv_StatsAnnotate(hypredrv->stats, HYPREDRV_ANNOTATE_END, "rhs");
   HYPREDRV_LOG_OBJECTF(3, hypredrv, "rhs setup end (status=0x%x)", status);
   return status;
}

uint32_t
hypredrv_LinearSystemSetSolution(hypredrv_t *hypredrv, HYPRE_Vector handle)
{
   if (hypredrv_InterfaceIsStructured(hypredrv->iface))
   {
      /* A caller-supplied solution buffer is always borrowed. */
      if (handle)
         return StructuredAttachVector(hypredrv, &hypredrv->vec_x, handle, false,
                                       "SetSolution");
      HYPRE_Vector created = NULL;
      uint32_t status = StructuredCreateLikeRHS(hypredrv, "SetSolution(NULL)", &created);
      const hypredrv_VectorUpdate update = {&hypredrv->vec_x, created, true,
                                            hypredrv->iface};
      if (!status) hypredrv_ObjectInstallVectors(hypredrv, 1, &update);
      else hypredrv_AlgebraVectorDestroy(hypredrv->iface, created);
      return status;
   }
   HYPRE_IJVector        vector = (HYPRE_IJVector)handle;
   hypredrv_VectorUpdate update = hypredrv_IJUpdate(&hypredrv->vec_x, vector, false);
   if (vector)
      return VectorsFinish(hypredrv, false,
                           PrepareUserVector(hypredrv, vector, false, "SetSolution"), 1,
                           &update);
   HYPRE_BigInt first = 0, last = -1;
   uint32_t     status = RHSRange(hypredrv, "SetSolution(NULL): RHS must be set first",
                                  "SetSolution: RHS", &first, &last);
   if ((status = LS_SYNC(hypredrv->comm, status)) == ERROR_NONE)
   {
      hypredrv_ObjectApplyRuntimeSettings(hypredrv);
      status = CreateAssembledVector(hypredrv, first, last, &vector);
   }
   update = hypredrv_IJUpdate(&hypredrv->vec_x, vector, true);
   return VectorsFinish(hypredrv, true, status, 1, &update);
}

static uint32_t
CheckGuess(hypredrv_t *hypredrv, HYPRE_IJVector guess, const char *label, uint32_t status)
{
   status |= hypredrv_IJVectorValidate(guess, false, label, NULL);
   if (!status && !hypredrv_IJVectorLayoutsMatch(hypredrv_VectorSlotIJ(&hypredrv->vec_b),
                                                 guess, label))
      status = hypredrv_ErrorCodeGet();
   return status;
}

static uint32_t
GuessStage(hypredrv_t *hypredrv, const LS_args *args, HYPRE_IJVector vector, int source,
           HYPRE_BigInt first, HYPRE_BigInt last, HYPRE_IJVector *guess,
           HYPRE_IJVector *solution)
{
   MPI_Comm comm   = hypredrv->comm;
   uint32_t status = ERROR_NONE;
   if (!vector && source == GUESS_SRC_FILE)
   {
      HYPREDRV_LOG_OBJECTF(3, hypredrv, "initial guess source: '%s'", args->x0_filename);
      status = IJVectorReadFromFile(comm, args->x0_filename, MEMLOC_GET(args), guess);
      if (status) return status;
      status = CheckGuess(hypredrv, *guess, "Initial guess file", ERROR_NONE);
   }
   else if (!vector)
   {
      status                    = CreateAssembledVector(hypredrv, first, last, guess);
      HYPRE_ParVector par_guess = hypredrv_IJVectorParVector(*guess);
      if (source == GUESS_SRC_ONES || source == GUESS_SRC_RANDOM)
      {
         LINSYS_HYPRE_CALL("Initial guess", FILL_GEN_VEC(par_guess, source));
      }
      else if (source == GUESS_SRC_PREVIOUS)
      {
         int compat = 0;
         if (!status && hypredrv->vec_x.handle)
         {
            uint32_t saved = hypredrv_ErrorCodeGet();
            compat         = (int)hypredrv_IJVectorLayoutsMatch(
               hypredrv_VectorSlotIJ(&hypredrv->vec_b),
               hypredrv_VectorSlotIJ(&hypredrv->vec_x), "Previous solution");
            if (!compat) hypredrv_ErrorCodeReset(hypredrv_ErrorCodeGet() & ~saved);
         }
         if ((status = LS_SYNC(comm, status)) != ERROR_NONE) return status;
         if (hypredrv_CommAllOk(comm, compat))
            LINSYS_HYPRE_CALL(
               "Initial guess",
               HYPRE_ParVectorCopy(
                  hypredrv_IJVectorParVector(hypredrv_VectorSlotIJ(&hypredrv->vec_x)),
                  par_guess));
         else
            HYPREDRV_LOG_OBJECTF(2, hypredrv,
                                 "no compatible previous solution; using zeros");
      }
   }
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) return status;
   status = CreateAssembledVector(hypredrv, first, last, solution);
   if (args && (vector || source == GUESS_SRC_FILE))
      LINSYS_HYPRE_CALL("Initial guess",
                        hypredrv_IJVectorMigrate(*guess, MEMLOC_GET(args)));
   return status;
}

/* Struct/SStruct guess staging: the configuration admits only zeros, ones and the
 * previous solution. Collective. */
static uint32_t
StructuredGuessStage(hypredrv_t *hypredrv, HYPRE_Vector vector, int source,
                     HYPRE_Vector *guess, HYPRE_Vector *solution)
{
   MPI_Comm           comm   = hypredrv->comm;
   hypredrv_Interface kind   = hypredrv->iface;
   HYPRE_Vector       b      = hypredrv->vec_b.handle;
   uint32_t           status = ERROR_NONE;
   if (!vector)
   {
      LINSYS_HYPRE_CALL("Initial guess",
                        hypredrv_AlgebraVectorCreateLike(kind, b, guess));
      if (source == GUESS_SRC_ONES)
         LINSYS_HYPRE_CALL("Initial guess",
                           hypredrv_AlgebraVectorFill(kind, *guess, 1.0));
      int compat =
         (int)(source == GUESS_SRC_PREVIOUS && !status && hypredrv->vec_x.handle &&
               !hypredrv_AlgebraVectorsMismatch(kind, b, hypredrv->vec_x.handle));
      if ((status = LS_SYNC(comm, status)) != ERROR_NONE) return status;
      if (source == GUESS_SRC_PREVIOUS && hypredrv_CommAllOk(comm, compat))
         LINSYS_HYPRE_CALL("Initial guess", hypredrv_AlgebraVectorCopy(
                                               kind, hypredrv->vec_x.handle, *guess));
      else if (source == GUESS_SRC_PREVIOUS)
         HYPREDRV_LOG_OBJECTF(2, hypredrv,
                              "no compatible previous solution; using zeros");
   }
   if ((status = LS_SYNC(comm, status)) != ERROR_NONE) return status;
   LINSYS_HYPRE_CALL("Initial guess",
                     hypredrv_AlgebraVectorCreateLike(kind, b, solution));
   return status;
}

/* Rank-local check of the RHS and a caller-supplied guess. */
static uint32_t
StructuredGuessCheck(hypredrv_t *hypredrv, HYPRE_Vector vector)
{
   if (!hypredrv->vec_b.handle)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "Initial guess: RHS must be set first");
   const char *problem =
      hypredrv_AlgebraVectorProblem(hypredrv->iface, hypredrv->comm, vector);
   if (!problem)
      problem =
         hypredrv_AlgebraVectorsMismatch(hypredrv->iface, hypredrv->vec_b.handle, vector);
   return problem ? StructuredReject(hypredrv, "Initial guess", problem) : ERROR_NONE;
}

uint32_t
hypredrv_LinearSystemSetInitialGuess(hypredrv_t *hypredrv, hypredrv_GuessUpdate update,
                                     HYPRE_Vector handle)
{
   MPI_Comm           comm       = hypredrv->comm;
   hypredrv_Interface kind       = hypredrv->iface;
   bool               structured = hypredrv_InterfaceIsStructured(kind);
   HYPRE_IJVector     vector     = (HYPRE_IJVector)handle;
   uint32_t           status     = ERROR_NONE;
   bool install = (bool)(update == GUESS_REPLACE || !hypredrv->vec_x.handle);
   if (update == GUESS_ENSURE_SOLUTION && hypredrv_CommAllOk(comm, !install))
      return LS_SYNC(comm, hypredrv_ErrorCodeGet() | hypredrv_HypreConsumeErrors(comm));
   const LS_args *args  = hypredrv->iargs ? &hypredrv->iargs->ls : NULL;
   HYPRE_BigInt   first = 0, last = -1;
   HYPRE_Vector   guess = handle, solution = NULL;
   int            source = GUESS_SRC_UNKNOWN;
   if (vector) source = GUESS_SRC_VECTOR;
   else if (args)
      source = args->x0_filename[0] ? GUESS_SRC_FILE : (int)args->init_guess_mode;
   else
      status = hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                  "Initial guess(NULL): input arguments not parsed");

   HYPREDRV_LOG_OBJECTF(3, hypredrv, "initial guess setup begin (source=%d)", source);
   if (!hypredrv_CommIntsAgree(comm, &source, 1))
      status = hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                  "Initial guess source/mode must agree across ranks");
   if (structured)
   {
      status |= StructuredGuessCheck(hypredrv, handle);
   }
   else
   {
      status |= RHSRange(hypredrv, "Initial guess: RHS must be set first",
                         "Initial guess: RHS", &first, &last);
      if (vector) status = CheckGuess(hypredrv, vector, "Initial guess", status);
   }
   if ((status = LS_SYNC(comm, status)) == ERROR_NONE && structured)
   {
      status = StructuredGuessStage(hypredrv, handle, source, &guess, &solution);
   }
   else if (status == ERROR_NONE)
   {
      HYPRE_IJVector ij_guess = vector, ij_solution = NULL;
      hypredrv_ObjectApplyRuntimeSettings(hypredrv);
      status =
         GuessStage(hypredrv, args, vector, source, first, last, &ij_guess, &ij_solution);
      guess    = (HYPRE_Vector)ij_guess;
      solution = (HYPRE_Vector)ij_solution;
   }
   status = LS_SYNC(comm, status | hypredrv_HypreConsumeErrors(comm));
   if (!status && install)
   {
      const hypredrv_VectorUpdate updates[] = {
         {&hypredrv->vec_x0, guess,
          (bool)(!handle || hypredrv_AttachmentIsOwned(hypredrv->lib_mode)), kind},
         {&hypredrv->vec_x, solution, true, kind}};
      hypredrv_ObjectInstallVectors(hypredrv, 2, updates);
      guess = solution = NULL;
   }
   if (!handle) hypredrv_AlgebraVectorDestroy(kind, guess);
   hypredrv_AlgebraVectorDestroy(kind, solution);
   HYPREDRV_LOG_OBJECTF(3, hypredrv, "initial guess setup end (status=0x%x)", status);
   return status;
}

uint32_t
hypredrv_LinearSystemSetReferenceSolution(hypredrv_t *hypredrv, HYPRE_Vector handle)
{
   bool structured = hypredrv_InterfaceIsStructured(hypredrv->iface);
   if (structured && handle)
      return StructuredAttachVector(hypredrv, &hypredrv->vec_xref, handle,
                                    hypredrv_AttachmentIsOwned(hypredrv->lib_mode),
                                    "Reference solution");
   HYPRE_IJVector        vector = (HYPRE_IJVector)handle;
   hypredrv_VectorUpdate update = hypredrv_IJUpdate(
      &hypredrv->vec_xref, vector, hypredrv_AttachmentIsOwned(hypredrv->lib_mode));
   if (vector)
      return VectorsFinish(
         hypredrv, false, PrepareUserVector(hypredrv, vector, true, "Reference solution"),
         1, &update);
   const LS_args *args = hypredrv->iargs ? &hypredrv->iargs->ls : NULL;
   int source = args ? (int)(args->xref_filename[0] || args->xref_basename[0]) : -1;
   if (!args)
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Reference solution(NULL): input arguments not parsed");
   if (!hypredrv_CommIntsAgree(hypredrv->comm, &source, 1))
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Reference solution source must agree across ranks");
   if (hypredrv_DistributedErrorStateSync(hypredrv->comm)) return hypredrv_ErrorCodeGet();
   if (!source) return ERROR_NONE;
   if (structured)
      return StructuredReject(hypredrv, "Reference solution(NULL)",
                              "reading a reference solution from file is not supported; "
                              "attach a vector assembled with hypre");

   uint32_t status                        = ERROR_NONE;
   char     filename[MAX_FILENAME_LENGTH] = {0};
   int      ls_id = hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1;
   hypredrv_ObjectApplyRuntimeSettings(hypredrv);
   if (!DataFilenameResolve(args, ls_id, args->xref_filename, args->xref_basename,
                            filename, sizeof(filename), true))
      status = ERROR_FILE_NOT_FOUND;
   HYPREDRV_LOG_OBJECTF(3, hypredrv, "reference solution source: '%s'", filename);
   status |= hypredrv_RecordHypreError("Reference solution", HYPRE_GetError());
   if ((status = LS_SYNC(hypredrv->comm, status)) == ERROR_NONE)
      status = IJVectorReadFromFile(hypredrv->comm, filename, MEMLOC_GET(args), &vector);
   if (!status) status = PrepareUserVector(hypredrv, vector, true, "Reference solution");
   update = hypredrv_IJUpdate(&hypredrv->vec_xref, vector, true);
   return VectorsFinish(hypredrv, true, status, 1, &update);
}

uint32_t
hypredrv_LinearSystemResetInitialGuess(hypredrv_t *hypredrv)
{
   uint32_t status = ERROR_NONE;
   Stats   *stats  = hypredrv->stats;
   int      ls_id  = hypredrv_StatsGetLinearSystemID(stats);
   if (ls_id < 0) ls_id = 0;

   hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_BEGIN, "reset_x0");
   LS_LOG(3, hypredrv, ls_id, "initial guess reset begin");
   hypredrv_Interface kind = hypredrv->iface;
   if (!hypredrv->vec_x0.handle || !hypredrv->vec_x.handle)
   {
      status = hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "ResetInitialGuess: guess and working solution must be set first");
   }
   else if (hypredrv_InterfaceIsStructured(kind))
   {
      if (hypredrv_AlgebraVectorsMismatch(kind, hypredrv->vec_x0.handle,
                                          hypredrv->vec_x.handle))
         status = hypredrv_ErrorFail(
            ERROR_INVALID_VAL,
            "ResetInitialGuess: guess and solution layouts must match");
      LINSYS_HYPRE_CALL("ResetInitialGuess",
                        hypredrv_AlgebraVectorCopy(kind, hypredrv->vec_x0.handle,
                                                   hypredrv->vec_x.handle));
   }
   else if (!hypredrv_IJVectorLayoutsMatch(hypredrv_VectorSlotIJ(&hypredrv->vec_x0),
                                           hypredrv_VectorSlotIJ(&hypredrv->vec_x),
                                           "ResetInitialGuess"))
   {
      status = hypredrv_ErrorCodeGet();
   }
   if (!status && !hypredrv_InterfaceIsStructured(kind))
   {
      hypre_ParVector *gp = (hypre_ParVector *)hypredrv_IJVectorParVector(
         hypredrv_VectorSlotIJ(&hypredrv->vec_x0));
      hypre_ParVector *sp = (hypre_ParVector *)hypredrv_IJVectorParVector(
         hypredrv_VectorSlotIJ(&hypredrv->vec_x));
      if (gp != sp && hypre_VectorData(hypre_ParVectorLocalVector(gp)) !=
                         hypre_VectorData(hypre_ParVectorLocalVector(sp)))
         LINSYS_HYPRE_CALL("ResetInitialGuess",
                           HYPRE_ParVectorCopy((HYPRE_ParVector)gp, (HYPRE_ParVector)sp));
      hypredrv_ScalingApplyToVector(hypredrv->scaling_ctx,
                                    hypredrv_VectorSlotIJ(&hypredrv->vec_x),
                                    SCALING_VECTOR_INITIAL_GUESS);
   }
   hypredrv_HypreConsumeErrors(MPI_COMM_SELF);
   hypredrv_StatsAnnotate(stats, HYPREDRV_ANNOTATE_END, "reset_x0");
   LS_LOG(3, hypredrv, ls_id, "initial guess reset end");
   return hypredrv_ErrorCodeGet();
}
#undef LINSYS_HYPRE_CALL

static PrecMatrixSource
ResolvePrecMatrixSource(const LS_args *args, int ls_id, int pm_id, char *filename)
{
   char             main_file[MAX_FILENAME_LENGTH] = {0};
   PrecMatrixSource source                         = PRECMAT_MAIN;
   if (args->precmat_sequence_filename[0])
   {
      if (!args->sequence_filename[0] ||
          strcmp(args->precmat_sequence_filename, args->sequence_filename) != 0 ||
          pm_id != ls_id)
         source = PRECMAT_SEQUENCE;
   }
   else
   {
      DataFilenameResolve(args, ls_id, args->precmat_filename, args->precmat_basename,
                          filename, MAX_FILENAME_LENGTH, false);
      DataFilenameResolve(args, ls_id, args->matrix_filename, args->matrix_basename,
                          main_file, sizeof(main_file), false);
      if (filename[0] && strcmp(filename, main_file) != 0) source = PRECMAT_FILE_INPUT;
   }
   return source;
}

static uint32_t
AttachPrecMatrix(hypredrv_t *hypredrv, HYPRE_IJMatrix mat)
{
   if (hypredrv_ErrorCodeActive()) return hypredrv_ErrorCodeGet();
   uint32_t status = ValidateAndPrepareMatrix(hypredrv, mat, "SetPrecMatrix");
   if (status) return status;
   hypredrv_ObjectReplaceIJMatrix(hypredrv, &hypredrv->mat_M, mat,
                                  hypredrv_AttachmentIsOwned(hypredrv->lib_mode));
   hypredrv->precmat_sequence_cache_args = NULL;
   return hypredrv_ErrorCodeGet();
}

uint32_t
hypredrv_LinearSystemSetPrecMatrix(hypredrv_t *hypredrv, HYPRE_Matrix handle)
{
   MPI_Comm       comm = hypredrv->comm;
   HYPRE_IJMatrix mat  = (HYPRE_IJMatrix)handle;
   if (!hypredrv->iargs)
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Preconditioner matrix input requires parsed arguments");
   if (hypredrv_InterfaceIsStructured(hypredrv->iface))
      return StructuredSetPrecMatrix(hypredrv, handle);
   if (mat) return AttachPrecMatrix(hypredrv, mat);
   hypredrv_HypreConsumeErrors(comm);
   if (hypredrv_DistributedErrorStateSync(comm)) return hypredrv_ErrorCodeGet();

   const LS_args *args  = &hypredrv->iargs->ls;
   int            ls_id = hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1;
   int            pm_id = args->precmat_sequence_system_id >= 0
                             ? (int)args->precmat_sequence_system_id
                             : ls_id;
   bool           fixed =
      (bool)(args->precmat_sequence_filename[0] && args->precmat_sequence_system_id >= 0);
   char             filename[MAX_FILENAME_LENGTH] = {0};
   PrecMatrixSource source = ResolvePrecMatrixSource(args, ls_id, pm_id, filename);
   const int req[3] = {(int)source, source == PRECMAT_SEQUENCE ? pm_id : 0, (int)fixed};
   if (!hypredrv_CommIntsAgree(comm, req, 3))
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Preconditioner matrix source and system index must agree across ranks");
   if (source == PRECMAT_MAIN && !hypredrv->mat_A.handle)
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Default preconditioner matrix requires an installed system matrix");
   if (hypredrv_DistributedErrorStateSync(comm)) return hypredrv_ErrorCodeGet();

   if (hypredrv_CommAllOk(comm, fixed && HAS_CACHED_PRECMAT(hypredrv)))
   {
      HYPREDRV_LOG_OBJECTF(
         3, hypredrv,
         "reusing fixed preconditioner matrix from sequence file '%s', system %d",
         args->precmat_sequence_filename, pm_id);
      return hypredrv_ErrorCodeGet();
   }
   hypredrv_ObjectApplyRuntimeSettings(hypredrv);
   LS_LOG(3, hypredrv, ls_id, "preconditioner matrix setup begin");
   HYPRE_IJMatrix repl = NULL;
   if (source == PRECMAT_MAIN)
   {
      repl = hypredrv_MatrixSlotIJ(&hypredrv->mat_A);
      LS_LOG(3, hypredrv, ls_id, "preconditioner matrix source: reusing main %smatrix",
             args->precmat_sequence_filename[0] ? "sequence " : "");
   }
   else if (!LoadConfiguredMatrix(
               hypredrv, ls_id, "preconditioner matrix",
               (bool)(source == PRECMAT_SEQUENCE),
               source == PRECMAT_SEQUENCE ? args->precmat_sequence_filename : filename,
               pm_id, &repl))
   {
      return hypredrv_ErrorCodeGet();
   }
   hypredrv_ObjectReplaceIJMatrix(
      hypredrv, &hypredrv->mat_M, repl,
      (bool)(repl != hypredrv_MatrixSlotIJ(&hypredrv->mat_A)));
   hypredrv->precmat_sequence_cache_args =
      fixed && hypredrv->mat_M.owned ? hypredrv->iargs : NULL;
   LS_LOG(3, hypredrv, ls_id, "preconditioner matrix setup end");
   return hypredrv_ErrorCodeGet();
}

static bool
DofmapInvalidatesPrecon(const hypredrv_t *h)
{
   if (!h->precon) return false;
   if (h->precon->args->method == PRECON_MGR) return true;
   return (bool)(h->precon->args->method == PRECON_BOOMERAMG &&
                 hypredrv_InputArgsActivePrecon(h->iargs)->amg.coarsening.num_functions >
                    1);
}

static void
DofmapReadConfigured(hypredrv_t *hypredrv, const LS_args *args, DofmapFileKind fkind,
                     IntArray **repl)
{
   MPI_Comm comm  = hypredrv->comm;
   int      ls_id = hypredrv_StatsGetLinearSystemID(hypredrv->stats) + 1;
   LS_LOG(3, hypredrv, ls_id, "dofmap read begin");
   hypredrv_StatsAnnotate(hypredrv->stats, HYPREDRV_ANNOTATE_BEGIN, "dofmap");
   if (fkind == DOFMAP_FILE_SEQ)
   {
      LS_LOG(3, hypredrv, ls_id, "dofmap source: sequence file '%s'",
             args->sequence_filename);
      hypredrv_LSSeqReadDofmap(comm, args->sequence_filename, ls_id, repl);
   }
   else if (fkind == DOFMAP_FILE_TEXT)
   {
      char filename[MAX_FILENAME_LENGTH] = {0};
      if (!DataFilenameResolve(args, ls_id, args->dofmap_filename, args->dofmap_basename,
                               filename, sizeof(filename), false))
         hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      if (!hypredrv_DistributedErrorStateSync(comm))
      {
         LS_LOG(3, hypredrv, ls_id, "dofmap source: '%s'", filename);
         hypredrv_IntArrayParRead(comm, filename, repl);
      }
   }
   else
   {
      *repl = hypredrv_IntArrayCreate(0);
      LS_LOG(3, hypredrv, ls_id, "dofmap source: default empty");
   }
   hypredrv_StatsAnnotate(hypredrv->stats, HYPREDRV_ANNOTATE_END, "dofmap");
   LS_LOG(3, hypredrv, ls_id, "dofmap read end");
}

static void
DofmapInstall(hypredrv_t *hypredrv, IntArray *repl)
{
   IntArray *prev = hypredrv->dofmap;
   bool      unchanged =
      (bool)(prev && prev->size == repl->size &&
             (!repl->size || !memcmp(prev->data, repl->data, repl->size * sizeof(int))));
   if (!hypredrv_CommAllOk(hypredrv->comm, (int)unchanged) &&
       DofmapInvalidatesPrecon(hypredrv))
      hypredrv_ObjectDestroySolvers(hypredrv);

   hypredrv_VectorTagsClear(hypredrv);
   hypredrv->dofmap = repl;
   if (hypredrv->iargs && hypredrv->iargs->num_precon_variants &&
       hypredrv_InputArgsActivePrecon(hypredrv->iargs)->method == PRECON_MGR)
      hypredrv_MGRSetDofmap(&hypredrv_InputArgsActivePrecon(hypredrv->iargs)->mgr, repl);
   hypredrv_IntArrayDestroy(&prev);
}

uint32_t
hypredrv_LinearSystemSetDofmap(hypredrv_t *hypredrv, hypredrv_DofmapSource source,
                               int size, int num_dof_types, const int *labels)
{
   MPI_Comm comm = hypredrv->comm;
   if (hypredrv_DistributedErrorStateSync(comm)) return hypredrv_ErrorCodeGet();

   const LS_args *args  = hypredrv->iargs ? &hypredrv->iargs->ls : NULL;
   DofmapFileKind fkind = DOFMAP_FILE_NONE;
   if (source == DOFMAP_FROM_INPUT && args)
   {
      if (args->sequence_filename[0]) fkind = DOFMAP_FILE_SEQ;
      else if (args->dofmap_filename[0] || args->dofmap_basename[0])
         fkind = DOFMAP_FILE_TEXT;
   }
   const int req[2] = {(int)source, (int)fkind};
   if (!hypredrv_CommIntsAgree(comm, req, 2) || source < DOFMAP_FROM_ARRAY ||
       source > DOFMAP_FROM_INPUT || (source == DOFMAP_FROM_INPUT && !args))
      hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "Dofmap sources must agree across ranks; configured input requires parsed "
         "arguments");
   if (hypredrv_DistributedErrorStateSync(comm)) return hypredrv_ErrorCodeGet();
   IntArray *repl = NULL;
   if (source == DOFMAP_FROM_ARRAY) hypredrv_IntArrayBuild(comm, size, labels, &repl);
   else if (source == DOFMAP_INTERLEAVED || source == DOFMAP_CONTIGUOUS)
      hypredrv_IntArrayBuildPattern(comm, size, num_dof_types,
                                    (bool)(source == DOFMAP_INTERLEAVED), &repl);
   else DofmapReadConfigured(hypredrv, args, fkind, &repl);
   if (!repl && !hypredrv_ErrorCodeActive())
      hypredrv_AllocationFailure("Failed to construct the DOF map");
   if (hypredrv_DistributedErrorStateSync(comm))
   {
      hypredrv_IntArrayDestroy(&repl);
      return hypredrv_ErrorCodeGet();
   }
   DofmapInstall(hypredrv, repl);
   return ERROR_NONE;
}

static HYPRE_Int
CloneVectorLayout(HYPRE_IJVector src, HYPRE_IJVector *dst)
{
   HYPRE_BigInt jlower = 0, jupper = -1;
   HYPRE_IJVectorGetLocalRange(src, &jlower, &jupper);
#if HYPREDRV_HAVE_MEMORY_APIS
   HYPRE_MemoryLocation loc = hypre_IJVectorMemoryLocation(src);
#else
   HYPRE_MemoryLocation loc = HYPRE_MEMORY_HOST;
#endif
   return hypredrv_IJVectorCreateParCSR(hypredrv_IJVectorComm(src), jlower, jupper, loc,
                                        dst);
}

static double
VectorHostNorm(HYPRE_ParVector par, const HYPRE_Complex *data, HYPRE_Int size, bool is_l1)
{
   double val = 0.0;
   for (HYPRE_Int i = 0; i < size; i++)
   {
      double v = (double)hypre_cabs(data[i]);
      val      = (is_l1) ? (val + v) : fmax(val, v);
   }
   MPI_Allreduce(MPI_IN_PLACE, &val, 1, MPI_DOUBLE, (is_l1) ? MPI_SUM : MPI_MAX,
                 hypre_ParVectorComm(par));
   return val;
}

void
hypredrv_LinearSystemComputeVectorNorm(HYPRE_IJVector vec, const char *norm_type,
                                       double *norm)
{
   if (!vec || !norm)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      return;
   }
   *norm                     = -1.0;
   HYPRE_ParVector      par  = hypredrv_IJVectorParVector(vec);
   hypre_Vector        *seq  = par ? hypre_ParVectorLocalVector(par) : NULL;
   HYPRE_Int            size = seq ? hypre_VectorSize(seq) : -1;
   const HYPRE_Complex *data = seq ? hypre_VectorData(seq) : NULL;
   if (!seq || size < 0 || (size > 0 && !data))
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      return;
   }
   if (!strcasecmp(norm_type, "l2"))
   {
      *norm = sqrt((double)hypre_ParVectorInnerProd(par, par));
      return;
   }
   bool is_l1  = (bool)!strcasecmp(norm_type, "l1");
   bool is_inf = (bool)(!strcasecmp(norm_type, "inf") || !strcasecmp(norm_type, "linf"));
   if (!is_l1 && !is_inf) return;
#if defined(HYPRE_USING_GPU)
   HYPRE_MemoryLocation orig_loc = hypre_VectorMemoryLocation(seq);
   if (orig_loc != HYPRE_MEMORY_HOST)
   {
      hypredrv_IJVectorMigrate(vec, HYPRE_MEMORY_HOST);
      data = hypre_VectorData(hypre_ParVectorLocalVector(par));
   }
#endif
   *norm = VectorHostNorm(par, data, size, is_l1);
#if defined(HYPRE_USING_GPU)
   if (orig_loc != HYPRE_MEMORY_HOST) hypredrv_IJVectorMigrate(vec, orig_loc);
#endif
}

void
hypredrv_LinearSystemComputeErrorNorm(HYPRE_IJVector vec_xref, HYPRE_IJVector vec_x,
                                      const char *norm_type, double *e_norm)
{
   HYPRE_IJVector vec_e = NULL;
   CloneVectorLayout(vec_x, &vec_e);
   HYPRE_ParVector par_e = hypredrv_IJVectorParVector(vec_e);
   HYPRE_ParVector par_x = hypredrv_IJVectorParVector(vec_x);
   HYPRE_ParVector par_r = hypredrv_IJVectorParVector(vec_xref);
   if (!hypredrv_CommAllOk(hypredrv_IJVectorComm(vec_x), par_e && par_x && par_r))
   {
      if (vec_e) HYPRE_IJVectorDestroy(vec_e);
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      *e_norm = -1.0;
      return;
   }
#if HYPRE_CHECK_MIN_VERSION(22800, 0)
   hypre_ParVectorAxpyz(1.0, par_x, -1.0, par_r, par_e);
#else
   hypre_ParVectorCopy(par_x, par_e);
   hypre_ParVectorAxpy(-1.0, par_r, par_e);
#endif
   hypredrv_LinearSystemComputeVectorNorm(vec_e, norm_type, e_norm);
   HYPRE_IJVectorDestroy(vec_e);
}

/* A non-NULL workspace already passed collective validation for this system. */
static bool
BuildResidual(HYPRE_IJMatrix mat_A, HYPRE_IJVector vec_b, HYPRE_IJVector vec_x,
              HYPRE_IJVector *work)
{
   HYPRE_ParCSRMatrix par_A = (mat_A) ? hypre_IJMatrixObject(mat_A) : NULL;
   HYPRE_ParVector    par_b = (vec_b) ? hypre_IJVectorObject(vec_b) : NULL;
   HYPRE_ParVector    par_x = (vec_x) ? hypre_IJVectorObject(vec_x) : NULL;
   HYPRE_ParVector    par_r;
   if (!*work)
   {
      MPI_Comm comm = hypredrv_IJVectorComm(vec_b);
      if (!hypredrv_CommAllOk(comm, par_A && par_b && par_x)) return false;
      HYPRE_IJVector vec_r = NULL;
      HYPRE_Int      ierr  = CloneVectorLayout(vec_b, &vec_r);
      par_r                = hypredrv_IJVectorParVector(vec_r);
      if (!hypredrv_CommAllOk(comm, !ierr && par_r))
      {
         if (vec_r) HYPRE_IJVectorDestroy(vec_r);
         return false;
      }
      *work = vec_r;
   }
   else
   {
      par_r = hypre_IJVectorObject(*work);
   }
   HYPRE_Int code = HYPRE_ParVectorCopy(par_b, par_r);
   if (!code) code = HYPRE_ParCSRMatrixMatvec(-1.0, par_A, par_x, 1.0, par_r);
   return hypredrv_CommAllOk(hypredrv_IJVectorComm(vec_b), !code);
}

void
hypredrv_LinearSystemComputeResidualNormWork(HYPRE_IJMatrix mat_A, HYPRE_IJVector vec_b,
                                             HYPRE_IJVector vec_x, const char *norm_type,
                                             HYPRE_IJVector *work_ptr, double *res_norm)
{
   if (!BuildResidual(mat_A, vec_b, vec_x, work_ptr))
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      *res_norm = -1.0;
      return;
   }
   hypredrv_LinearSystemComputeVectorNorm(*work_ptr, norm_type, res_norm);
}

typedef struct
{
   MPI_Comm    comm;
   const char *log_name;
   int         ls_id, num_blocks, num_label_slots;
   int        *label_to_pos;
   char        names[HYPREDRV_BLOCK_NORM_MAX_LABELS][96];
} BlockDiag;

#define BLOCK_LOG(bd, ...) \
   HYPREDRV_LOG_COMMF(3, (bd)->comm, (bd)->log_name, (bd)->ls_id, __VA_ARGS__)

static bool
BlockDiagAgree(const BlockDiag *bd, bool local_valid, const char *reason)
{
   bool ok = hypredrv_CommAllOk(bd->comm, (int)local_valid);
   if (!ok && reason) BLOCK_LOG(bd, "%s", reason);
   return ok;
}

static bool
BlockDiagLabelsValid(const IntArray *dofmap, int *max_label_out)
{
   if (!dofmap || !dofmap->g_unique_data || !dofmap->g_unique_size ||
       dofmap->g_unique_size > HYPREDRV_BLOCK_NORM_MAX_LABELS)
      return false;
   int max_label = -1;
   for (size_t i = 0; i < dofmap->g_unique_size; i++)
   {
      int lbl = dofmap->g_unique_data[i];
      if (lbl < 0 || lbl >= HYPREDRV_BLOCK_NORM_MAX_LABEL_SLOTS) return false;
      if (lbl > max_label) max_label = lbl;
      for (size_t j = 0; j < i; j++)
         if (dofmap->g_unique_data[j] == lbl) return false;
   }
   *max_label_out = max_label;
   return true;
}

static bool
BlockDiagBegin(BlockDiag *bd, bool local_ready, const IntArray *dofmap,
               const DofLabelMap *dof_labels, const char *tag)
{
   int max_label = -1;
   if (!hypredrv_CommAllOk(bd->comm, (int)hypredrv_LogEnabled(3))) return false;
   if (!BlockDiagAgree(bd,
                       (bool)(local_ready && BlockDiagLabelsValid(dofmap, &max_label)),
                       "block diagnostics skipped: invalid dofmap labels"))
      return false;
   int meta[HYPREDRV_BLOCK_NORM_MAX_LABELS + 2] = {(int)dofmap->g_unique_size, max_label};
   memcpy(meta + 2, dofmap->g_unique_data, dofmap->g_unique_size * sizeof(int));
   if (!hypredrv_CommIntsAgree(bd->comm, meta, HYPREDRV_BLOCK_NORM_MAX_LABELS + 2))
   {
      BLOCK_LOG(bd, "%s diagnostics skipped: inconsistent dofmap metadata", tag);
      return false;
   }
   bd->num_blocks      = (int)dofmap->g_unique_size;
   bd->num_label_slots = max_label + 1;
   bd->label_to_pos    = hypre_TAlloc(int, bd->num_label_slots, HYPRE_MEMORY_HOST);
   if (!BlockDiagAgree(bd, (bool)(bd->label_to_pos != NULL),
                       "block diagnostics skipped: allocation failed"))
   {
      hypre_TFree(bd->label_to_pos, HYPRE_MEMORY_HOST);
      return false;
   }
   memset(bd->label_to_pos, -1, (size_t)bd->num_label_slots * sizeof(int));
   for (int i = 0; i < bd->num_blocks; i++)
   {
      int         label = dofmap->g_unique_data[i];
      const char *rn    = NULL;
      for (size_t k = 0; dof_labels && !rn && k < dof_labels->size; k++)
         if (dof_labels->data[k].value == label) rn = dof_labels->data[k].name;
      bd->label_to_pos[label] = i;
      if (rn) snprintf(bd->names[i], sizeof(bd->names[i]), "%s(id=%d)", rn, label);
      else snprintf(bd->names[i], sizeof(bd->names[i]), "%d", label);
   }
   return true;
}

typedef struct
{
   HYPRE_Int     *i, *j;
   HYPRE_Complex *a;
   bool           owned;
} CSRHostView;

static void
CSRHostViewRelease(CSRHostView *v)
{
   if (!v->owned) return;
   hypre_TFree(v->i, HYPRE_MEMORY_HOST);
   hypre_TFree(v->j, HYPRE_MEMORY_HOST);
   hypre_TFree(v->a, HYPRE_MEMORY_HOST);
   *v = (CSRHostView){0};
}

static bool
CSRHostViewAcquire(hypre_CSRMatrix *mat, CSRHostView *v)
{
   *v            = (CSRHostView){0};
   HYPRE_Int nnz = hypre_CSRMatrixNumNonzeros(mat);
#ifdef HYPRE_USING_GPU
   HYPRE_Int            nr  = hypre_CSRMatrixNumRows(mat);
   HYPRE_MemoryLocation loc = hypre_CSRMatrixMemoryLocation(mat);
   if (hypre_GetActualMemLocation(loc) != hypre_MEMORY_HOST)
   {
      v->owned = true;
      v->i     = hypre_TAlloc(HYPRE_Int, nr + 1, HYPRE_MEMORY_HOST);
      v->j     = hypre_TAlloc(HYPRE_Int, nnz, HYPRE_MEMORY_HOST);
      v->a     = hypre_TAlloc(HYPRE_Complex, nnz, HYPRE_MEMORY_HOST);
      if (!v->i || (nnz > 0 && (!v->j || !v->a)))
      {
         CSRHostViewRelease(v);
         return false;
      }
      hypre_TMemcpy(v->i, hypre_CSRMatrixI(mat), HYPRE_Int, nr + 1, HYPRE_MEMORY_HOST,
                    loc);
      if (nnz > 0)
      {
         hypre_TMemcpy(v->j, hypre_CSRMatrixJ(mat), HYPRE_Int, nnz, HYPRE_MEMORY_HOST,
                       loc);
         hypre_TMemcpy(v->a, hypre_CSRMatrixData(mat), HYPRE_Complex, nnz,
                       HYPRE_MEMORY_HOST, loc);
      }
      return true;
   }
#endif
   v->i = hypre_CSRMatrixI(mat);
   v->j = hypre_CSRMatrixJ(mat);
   v->a = hypre_CSRMatrixData(mat);
   return (bool)(v->i && (!nnz || (v->j && v->a)));
}

static HYPRE_BigInt
AccumulateBlockNorms(HYPRE_Int nr, const CSRHostView *v, const int *rlabels,
                     const int *clabels, const BlockDiag *bd, double *stats,
                     long long *counts, size_t npairs)
{
   HYPRE_BigInt ignored = 0;
   for (HYPRE_Int r = 0; r < nr; r++)
   {
      int rl = rlabels[r];
      int rp = (rl >= 0 && rl < bd->num_label_slots) ? bd->label_to_pos[rl] : -1;
      for (HYPRE_Int e = v->i[r]; e < v->i[r + 1]; e++)
      {
         int cl = clabels[v->j[e]];
         int cp = (cl >= 0 && cl < bd->num_label_slots) ? bd->label_to_pos[cl] : -1;
         if (rp < 0 || cp < 0)
         {
            ignored++;
            continue;
         }
         size_t idx = ((size_t)rp * (size_t)bd->num_blocks) + (size_t)cp;
         double mag = (double)hypre_cabs(v->a[e]), val = (double)hypre_creal(v->a[e]);
         stats[idx] += mag * mag;
         stats[npairs + idx] += val;
         stats[(2u * npairs) + idx] += mag;
         counts[idx]++;
         size_t sign_slot = 3u - (2u * (size_t)(val > 0.0)) - (size_t)(val < 0.0);
         counts[(sign_slot * npairs) + idx]++;
      }
   }
   return ignored;
}

static void
BlockFrobeniusReport(const BlockDiag *bd, const double *gstats, const long long *gcounts)
{
   const int    B      = bd->num_blocks;
   const size_t npairs = (size_t)B * (size_t)B, cap = 256u + ((size_t)B * 256u);
   char        *line = hypre_TAlloc(char, cap, HYPRE_MEMORY_HOST);
   if (!line) return;
   static const char *const k_hdrs[3] = {
      "block Frobenius row %s:", "block signed-sum row %s:",
      "block relative-coupling row %s:"};
   for (int r = 0; r < B; r++)
   {
      double rdiag = gstats[((size_t)r * (size_t)B) + (size_t)r];
      for (int kind = 0; kind < 3; kind++)
      {
         size_t off = (size_t)snprintf(line, cap, k_hdrs[kind], bd->names[r]);
         for (int c = 0; c < B && off < cap; c++)
         {
            size_t idx = ((size_t)r * (size_t)B) + (size_t)c;
            if (kind == 0)
               off += (size_t)snprintf(line + off, cap - off, " %s=%.6e(nnz=%lld)",
                                       bd->names[c], gstats[idx], gcounts[idx]);
            else if (kind == 1)
               off += (size_t)snprintf(
                  line + off, cap - off,
                  " %s=sum:%.6e/abs:%.6e(pos=%lld,neg=%lld,zero=%lld)", bd->names[c],
                  gstats[npairs + idx], gstats[(2u * npairs) + idx],
                  gcounts[npairs + idx], gcounts[(2u * npairs) + idx],
                  gcounts[(3u * npairs) + idx]);
            else
               off += (size_t)snprintf(
                  line + off, cap - off, " %s=%.6e", bd->names[c],
                  rdiag * gstats[((size_t)c * (size_t)B) + (size_t)c] > 0.0
                     ? gstats[idx] /
                          sqrt(rdiag * gstats[((size_t)c * (size_t)B) + (size_t)c])
                     : 0.0);
         }
         BLOCK_LOG(bd, "%s", line);
      }
   }
   hypre_TFree(line, HYPRE_MEMORY_HOST);
}

static bool
BlockHaloExchange(const BlockDiag *bd, hypre_ParCSRMatrix *par, const IntArray *dofmap,
                  HYPRE_Int nco, int **offd_blbl_out)
{
   if (!hypre_ParCSRMatrixCommPkg(par)) hypre_MatvecCommPkgCreate(par);
   hypre_ParCSRCommPkg *cpkg = hypre_ParCSRMatrixCommPkg(par);
   if (!BlockDiagAgree(bd, (bool)(cpkg || !nco),
                       "block Frobenius diagnostics skipped: matrix halo unavailable"))
      return false;
   HYPRE_Int send_size =
      cpkg ? hypre_ParCSRCommPkgSendMapStart(cpkg, hypre_ParCSRCommPkgNumSends(cpkg)) : 0;
   size_t     halo_size = (size_t)send_size + (size_t)nco;
   HYPRE_Int *halo_lbl =
      (halo_size) ? hypre_TAlloc(HYPRE_Int, halo_size, HYPRE_MEMORY_HOST) : NULL;
   int *offd_blbl = cpkg ? hypre_TAlloc(int, nco, HYPRE_MEMORY_HOST) : NULL;
   if (!BlockDiagAgree(bd, (bool)((!halo_size || halo_lbl) && (!nco || offd_blbl)),
                       "block Frobenius diagnostics skipped: halo allocation failed"))
   {
      hypre_TFree(halo_lbl, HYPRE_MEMORY_HOST);
      hypre_TFree(offd_blbl, HYPRE_MEMORY_HOST);
      return false;
   }
   if (cpkg)
   {
      HYPRE_Int  empty    = 0;
      HYPRE_Int *send_lbl = (halo_lbl) ? halo_lbl : &empty;
      HYPRE_Int *offd_lbl = send_lbl + send_size;
      for (HYPRE_Int i = 0; i < send_size; i++)
         send_lbl[i] = (HYPRE_Int)dofmap->data[hypre_ParCSRCommPkgSendMapElmt(cpkg, i)];
      hypre_ParCSRCommHandleDestroy(
         hypre_ParCSRCommHandleCreate(11, cpkg, send_lbl, offd_lbl));
      for (HYPRE_Int i = 0; i < nco; i++) offd_blbl[i] = (int)offd_lbl[i];
      hypre_TFree(halo_lbl, HYPRE_MEMORY_HOST);
   }
   *offd_blbl_out = offd_blbl;
   return true;
}

void
hypredrv_LinearSystemLogBlockFrobenius(MPI_Comm comm, HYPRE_IJMatrix matrix,
                                       const IntArray    *dofmap,
                                       const DofLabelMap *dof_labels,
                                       const char *log_name, int ls_id)
{
   hypre_ParCSRMatrix *par   = (hypre_ParCSRMatrix *)hypredrv_IJMatrixParCSR(matrix);
   hypre_CSRMatrix    *diag  = (par) ? hypre_ParCSRMatrixDiag(par) : NULL;
   hypre_CSRMatrix    *offd  = (par) ? hypre_ParCSRMatrixOffd(par) : NULL;
   HYPRE_Int           nr    = (diag) ? hypre_CSRMatrixNumRows(diag) : -1;
   HYPRE_Int           ncd   = (diag) ? hypre_CSRMatrixNumCols(diag) : -1;
   HYPRE_Int           nco   = (offd) ? hypre_CSRMatrixNumCols(offd) : 0;
   bool                ready = (bool)(par && dofmap && dofmap->size == (size_t)nr &&
                       dofmap->size == (size_t)ncd && (!nr || dofmap->data));
   BlockDiag           bd    = {.comm = comm, .log_name = log_name, .ls_id = ls_id};
   if (!BlockDiagBegin(&bd, ready, dofmap, dof_labels, "block Frobenius")) return;

   size_t      npairs = (size_t)bd.num_blocks * (size_t)bd.num_blocks;
   size_t      nstats = 3u * npairs, ncounts = (4u * npairs) + 1u;
   double     *stats     = hypre_CTAlloc(double, nstats, HYPRE_MEMORY_HOST);
   long long  *counts    = hypre_CTAlloc(long long, ncounts, HYPRE_MEMORY_HOST);
   int        *offd_blbl = NULL;
   CSRHostView diag_view = {0}, offd_view = {0};

   if (!BlockDiagAgree(&bd, (bool)(stats && counts),
                       "block Frobenius diagnostics skipped: allocation failed") ||
       !BlockHaloExchange(&bd, par, dofmap, nco, &offd_blbl) ||
       !BlockDiagAgree(&bd,
                       (bool)(CSRHostViewAcquire(diag, &diag_view) &&
                              CSRHostViewAcquire(offd, &offd_view)),
                       "block Frobenius diagnostics skipped: CSR host copy failed"))
      goto cleanup;

   HYPRE_BigInt ignored = AccumulateBlockNorms(nr, &diag_view, dofmap->data, dofmap->data,
                                               &bd, stats, counts, npairs);
   if (nco > 0)
      ignored += AccumulateBlockNorms(nr, &offd_view, dofmap->data, offd_blbl, &bd, stats,
                                      counts, npairs);
   counts[4u * npairs] = (long long)ignored;
   MPI_Allreduce(MPI_IN_PLACE, stats, (int)nstats, MPI_DOUBLE, MPI_SUM, comm);
   MPI_Allreduce(MPI_IN_PLACE, counts, (int)ncounts, MPI_LONG_LONG, MPI_SUM, comm);

   double mat_norm_sq = 0.0;
   for (size_t i = 0; i < npairs; i++)
   {
      mat_norm_sq += stats[i];
      stats[i] = sqrt(stats[i]);
   }
   BLOCK_LOG(&bd,
             "matrix block Frobenius norms: blocks=%d matrix_norm=%.6e ignored_nnz=%lld",
             bd.num_blocks, sqrt(mat_norm_sq), counts[4u * npairs]);
   BlockFrobeniusReport(&bd, stats, counts);

cleanup:
   CSRHostViewRelease(&diag_view);
   CSRHostViewRelease(&offd_view);
   hypre_TFree(offd_blbl, HYPRE_MEMORY_HOST);
   hypre_TFree(bd.label_to_pos, HYPRE_MEMORY_HOST);
   hypre_TFree(stats, HYPRE_MEMORY_HOST);
   hypre_TFree(counts, HYPRE_MEMORY_HOST);
}

void
hypredrv_LinearSystemLogBlockResidualNorms(MPI_Comm comm, HYPRE_IJMatrix mat_A,
                                           HYPRE_IJVector vec_b, HYPRE_IJVector vec_x,
                                           const IntArray    *dofmap,
                                           const DofLabelMap *dof_labels,
                                           const char *log_name, int ls_id)
{
   BlockDiag bd = {.comm = comm, .log_name = log_name, .ls_id = ls_id};
   if (!BlockDiagBegin(&bd, (bool)(mat_A && vec_b && vec_x), dofmap, dof_labels,
                       "block residual"))
      return;
   HYPRE_IJVector  vec_r   = NULL;
   bool            built   = BuildResidual(mat_A, vec_b, vec_x, &vec_r);
   hypre_Vector   *local_b = (built)
                                ? hypre_ParVectorLocalVector(
                                   (hypre_ParVector *)hypredrv_IJVectorParVector(vec_b))
                                : NULL;
   hypre_Vector   *local_r = (built)
                                ? hypre_ParVectorLocalVector(
                                   (hypre_ParVector *)hypredrv_IJVectorParVector(vec_r))
                                : NULL;
   const HYPRE_Int size    = (local_r) ? hypre_VectorSize(local_r) : 0;
   const int       B       = bd.num_blocks;
   double         *norms   = NULL;
   HYPRE_Complex  *host    = NULL;

   if (!BlockDiagAgree(&bd, (bool)(built && dofmap->size == (size_t)size), NULL))
      goto cleanup;
   norms = hypre_CTAlloc(double, 4u * (size_t)B, HYPRE_MEMORY_HOST);
   host  = hypre_TAlloc(HYPRE_Complex, 2u * (size_t)size, HYPRE_MEMORY_HOST);
   if (!BlockDiagAgree(&bd, (bool)(norms && (!size || host)), NULL)) goto cleanup;

   double        *lnorms = norms, *gnorms = norms + ((size_t)2 * (size_t)B);
   HYPRE_Complex *host_r = host, *host_b = host + size;
   hypre_TMemcpy(host_r, hypre_VectorData(local_r), HYPRE_Complex, size,
                 HYPRE_MEMORY_HOST, hypre_VectorMemoryLocation(local_r));
   hypre_TMemcpy(host_b, hypre_VectorData(local_b), HYPRE_Complex, size,
                 HYPRE_MEMORY_HOST, hypre_VectorMemoryLocation(local_b));
   for (HYPRE_Int i = 0; i < size; i++)
   {
      int lbl = dofmap->data[i];
      if (lbl < 0 || lbl >= bd.num_label_slots || bd.label_to_pos[lbl] < 0) continue;
      int    pos = bd.label_to_pos[lbl];
      double r = (double)hypre_cabs(host_r[i]), b = (double)hypre_cabs(host_b[i]);
      lnorms[pos] += r * r;
      lnorms[B + pos] += b * b;
   }
   MPI_Allreduce(lnorms, gnorms, 2 * B, MPI_DOUBLE, MPI_SUM, comm);
   BLOCK_LOG(&bd, "block residual L2 norms begin");
   for (int i = 0; i < B; i++)
   {
      double rnorm = sqrt(gnorms[i]), bnorm = sqrt(gnorms[B + i]);
      BLOCK_LOG(&bd, "  %s: ||r_i||_2=%.6e ||b_i||_2=%.6e rel=%.6e", bd.names[i], rnorm,
                bnorm, bnorm > 0.0 ? rnorm / bnorm : rnorm);
   }
   BLOCK_LOG(&bd, "block residual L2 norms end");

cleanup:
   hypre_TFree(bd.label_to_pos, HYPRE_MEMORY_HOST);
   hypre_TFree(norms, HYPRE_MEMORY_HOST);
   hypre_TFree(host, HYPRE_MEMORY_HOST);
   if (vec_r) HYPRE_IJVectorDestroy(vec_r);
}

uint32_t
hypredrv_LinearSystemLoadTimestepSchedule(const char *filename, IntArray **timestep_ids,
                                          IntArray **timestep_starts)
{
   if (!timestep_starts)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "Invalid output pointer for timestep schedule");
   if (timestep_ids) hypredrv_IntArrayDestroy(timestep_ids);
   hypredrv_IntArrayDestroy(timestep_starts);
   if (!filename || !filename[0])
      return hypredrv_ErrorFail(ERROR_INVALID_VAL, "Missing timestep schedule filename");
   FILE *fp = fopen(filename, "r");
   if (!fp)
      return hypredrv_ErrorFail(ERROR_FILE_NOT_FOUND,
                                "Could not open timestep file: '%s'", filename);
   uint32_t  status = ERROR_NONE;
   IntArray *ids = NULL, *starts = NULL;
   char      count_text[64];
   int       total = 0;
   if (fscanf(fp, "%63s", count_text) != 1 || !hypredrv_ParseInt(count_text, &total) ||
       total <= 0 || total > (int)LSSEQ_MAX_TIMESTEPS)
   {
      status = hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                  "Invalid timestep file header in '%s'", filename);
      goto cleanup;
   }
   ids    = timestep_ids ? hypredrv_IntArrayCreate((size_t)total) : NULL;
   starts = hypredrv_IntArrayCreate((size_t)total);
   if ((timestep_ids && !ids) || !starts)
   {
      status = hypredrv_AllocationFailure("Failed to allocate timestep schedule arrays");
      goto cleanup;
   }
   for (int i = 0; i < total; i++)
   {
      int timestep = 0, ls_start = 0;
      if (fscanf(fp, "%d %d", &timestep, &ls_start) != 2 || ls_start < 0)
      {
         status = hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                     "Invalid timestep entry in '%s' at line %d",
                                     filename, i + 2);
         goto cleanup;
      }
      if (ids) ids->data[i] = timestep;
      starts->data[i] = ls_start;
   }
   if (timestep_ids) *timestep_ids = ids;
   *timestep_starts = starts;
   ids = starts = NULL;
cleanup:
   fclose(fp);
   hypredrv_IntArrayDestroy(&ids);
   hypredrv_IntArrayDestroy(&starts);
   return status;
}
