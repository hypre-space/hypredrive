/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. SPDX-License-Identifier: MIT
 ******************************************************************************/
#include "internal/mumps.h"
#include "HYPREDRV_config.h"
#include "internal/field.h"
#include "logging.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

#if defined(HYPREDRV_ENABLE_MUMPS) && HYPREDRV_ENABLE_MUMPS
#include <dmumps_c.h>
#endif

FIELD_MAP(k_matrix_types, {"unsymmetric", 0}, {"spd", 1}, {"symmetric", 2});
FIELD_MAP(k_analysis, {"auto", 0}, {"sequential", 1}, {"parallel", 2});
FIELD_MAP(k_ordering, {"amd", 0}, {"amf", 2}, {"scotch", 3}, {"pord", 4}, {"metis", 5},
          {"qamd", 6}, {"auto", 7});
FIELD_MAP(k_parallel_ordering, {"auto", 0}, {"ptscotch", 1}, {"parmetis", 2});
FIELD_MAP(k_scaling, {"none", 0}, {"iterative", 7}, {"iterative_rigorous", 8},
          {"auto", 77});
FIELD_MAP(k_blr, {"off", 0}, {"auto", 1}, {"factors", 2}, {"factorization_only", 3});

/* This table is the sole whitelist for named and raw native controls. Indices
 * use the one-based numbering of the MUMPS manual. A control with a value map
 * accepts exactly the values of that map, by name or by number. */
typedef struct
{
   int                   index;
   bool                  real;
   double                minimum, maximum;
   int                   version;
   const char           *name;
   const StrIntMapArray *values;
} MUMPSControl;

/* One list per native array: the controls and the raw keys of the help derive from it. */
#define MUMPS_ICNTL(_X)                                               \
   _X(4, 0, 4, 50300, "print_level", NULL)                            \
   _X(7, 0, 7, 50300, "ordering", &k_ordering)                        \
   _X(8, 0, 77, 50300, "scaling", &k_scaling)                         \
   _X(13, INT_MIN, INT_MAX, 50300, NULL, NULL)                        \
   _X(14, 0, INT_MAX, 50300, "workspace_growth_percent", NULL)        \
   _X(16, 0, INT_MAX, 50300, "omp_num_threads", NULL)                 \
   _X(22, 0, 1, 50300, "out_of_core", &hypredrv_OnOffMapArray)        \
   _X(23, 0, INT_MAX, 50300, "memory_limit_mb", NULL)                 \
   _X(24, 0, 1, 50300, "detect_null_pivots", &hypredrv_OnOffMapArray) \
   _X(28, 0, 2, 50300, "analysis", &k_analysis)                       \
   _X(29, 0, 2, 50300, "parallel_ordering", &k_parallel_ordering)     \
   _X(35, 0, 3, 50300, "blr", &k_blr)                                 \
   _X(36, 0, 1, 50300, NULL, NULL)                                    \
   _X(37, 0, 1, 50300, NULL, NULL)                                    \
   _X(38, 0, 1000, 50300, NULL, NULL)                                 \
   _X(39, 0, 1000, 50300, NULL, NULL)                                 \
   _X(48, 0, INT_MAX, 50700, NULL, NULL)                              \
   _X(49, 0, 2, 50600, NULL, NULL)                                    \
   _X(51, 0, INT_MAX, 50900, NULL, NULL)                              \
   _X(56, 0, 2, 50700, NULL, NULL)                                    \
   _X(58, 1, 2, 50500, NULL, NULL)
#define MUMPS_CNTL(_X)                          \
   _X(1, -1, 1, 50300, "pivot_threshold", NULL) \
   _X(3, -DBL_MAX, DBL_MAX, 50300, NULL, NULL)  \
   _X(4, -DBL_MAX, DBL_MAX, 50300, NULL, NULL)  \
   _X(5, -DBL_MAX, DBL_MAX, 50300, NULL, NULL)  \
   _X(7, 0, DBL_MAX, 50300, "blr_tolerance", NULL)
#define MUMPS_ICNTL_ROW(_i, ...) {_i, false, __VA_ARGS__},
#define MUMPS_CNTL_ROW(_i, ...) {_i, true, __VA_ARGS__},
#define MUMPS_INDEX(_i, ...) #_i,

static const MUMPSControl controls[] = {MUMPS_ICNTL(MUMPS_ICNTL_ROW)
                                           MUMPS_CNTL(MUMPS_CNTL_ROW)};

StrArray
hypredrv_MUMPSGetICNTLKeys(void)
{
   static const char *keys[] = {MUMPS_ICNTL(MUMPS_INDEX)};
   return STR_ARRAY_CREATE(keys);
}

StrArray
hypredrv_MUMPSGetCNTLKeys(void)
{
   static const char *keys[] = {MUMPS_CNTL(MUMPS_INDEX)};
   return STR_ARRAY_CREATE(keys);
}

static bool
MUMPSInvalid(YAMLnode *node, const char *reason)
{
   node->valid = YAML_NODE_INVALID_VAL;
   hypredrv_ErrorFail(ERROR_INVALID_VAL, "MUMPS option '%s': %s", node->key, reason);
   return false;
}

static bool
MUMPSReject(const char *message)
{
   hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s", message);
   return false;
}

void
hypredrv_MUMPSDefaults(void *vargs)
{
   MUMPS_args *args = vargs;
   memset(args, 0, sizeof(*args));
   args->common = DIRECT_DEFAULT_OPTIONS;
}

/* Entries are looked up by name for the named keys and by native index for the
 * entries of the icntl/cntl maps. */
static const MUMPSControl *
MUMPSFindControl(const char *name, bool real, long index)
{
   for (size_t i = 0; i < sizeof(controls) / sizeof(controls[0]); i++)
   {
      const MUMPSControl *control = controls + i;
      if (name ? (control->name && !strcmp(control->name, name))
               : (control->real == real && control->index == index))
         return control;
   }
   return NULL;
}

StrIntMapArray
hypredrv_MUMPSGetValidValues(const char *key)
{
   const MUMPSControl *control = MUMPSFindControl(key, false, 0);
   if (control && control->values) return *control->values;
   if (!strcmp(key, "reuse")) return hypredrv_DirectReuseNoOrdering;
   if (!strcmp(key, "matrix_type")) return k_matrix_types;
   return STR_INT_MAP_ARRAY_VOID();
}

static bool
MUMPSProvided(const MUMPS_args *args, const MUMPSControl *control)
{
   int      slot     = control->index - 1;
   uint64_t provided = control->real ? args->cntl_provided : args->icntl_provided;
   return ((provided >> slot) & 1u) != 0;
}

static bool
MUMPSControlOutOfRange(const MUMPSControl *control, double value)
{
   bool listed = control->values == NULL;
   for (size_t i = 0; !listed && i < control->values->size; i++)
      listed = control->values->data[i].num == value;
   return (value < control->minimum || value > control->maximum || !listed) != 0;
}

/* Raw entries pass no names: only the named keys accept the value names. */
static bool
MUMPSAssignControl(MUMPS_args *args, YAMLnode *node, const MUMPSControl *control,
                   const StrIntMapArray *names)
{
   if (node->children) return MUMPSInvalid(node, "expected one control value");
   double value  = 0;
   int    mapped = 0;
   if (names && hypredrv_StrIntMapArrayLookup(*names, node->val, &mapped)) value = mapped;
   else if (!hypredrv_ParseDouble(node->val, &value) ||
            (!control->real && trunc(value) != value))
      return MUMPSInvalid(node, "expected a finite value of the control's type");
   if (MUMPSControlOutOfRange(control, value))
      return MUMPSInvalid(node, "control value is outside the supported range");
   if (MUMPSProvided(args, control))
      return MUMPSInvalid(node, control->real
                                   ? "CNTL control was provided more than once"
                                   : "ICNTL control was provided more than once");
   int slot = control->index - 1;
   if (control->real)
   {
      args->cntl_provided |= (uint16_t)(1u << slot);
      args->cntl[slot] = value;
   }
   else
   {
      args->icntl_provided |= UINT64_C(1) << slot;
      args->icntl[slot] = (int)value;
   }
   node->valid = YAML_NODE_VALID;
   return true;
}

#if defined(HYPREDRV_ENABLE_MUMPS) && HYPREDRV_ENABLE_MUMPS
static int
MUMPSVersion(void)
{
   int major = 0, minor = 0, patch = 0;
   sscanf(MUMPS_VERSION, "%d.%d.%d", &major, &minor, &patch);
   return 10000 * major + 100 * minor + patch;
}
#endif

/* Value of an explicitly provided ICNTL entry, or the fallback. */
static int
MUMPSIcntl(const MUMPS_args *args, int index, int fallback)
{
   return (args->icntl_provided >> (index - 1) & 1) ? args->icntl[index - 1] : fallback;
}

bool
hypredrv_MUMPSValidate(const void *vargs)
{
   const MUMPS_args *args              = vargs;
   bool              parallel_analysis = MUMPSIcntl(args, 28, 0) == 2;
   if (args->common.reuse == DIRECT_REUSE_ORDERING)
      return MUMPSReject("MUMPS reuse accepts none, symbolic or factors");
   if (MUMPSIcntl(args, 7, 7) != 7 && parallel_analysis)
      return MUMPSReject("MUMPS sequential ordering conflicts with parallel analysis");
   /* MUMPS ignores ICNTL(29) unless ICNTL(28) selects the parallel analysis;
    * its default and its automatic choice are both sequential. */
   if (MUMPSIcntl(args, 29, 0) != 0 && !parallel_analysis)
      return MUMPSReject("MUMPS parallel_ordering requires analysis: parallel");
#if defined(HYPREDRV_ENABLE_MUMPS) && HYPREDRV_ENABLE_MUMPS
   /* The public C structure grew its OOC buffers between supported releases. */
   if (strlen(args->ooc_directory) >= sizeof(((DMUMPS_STRUC_C *)0)->ooc_tmpdir) ||
       strlen(args->ooc_prefix) >= sizeof(((DMUMPS_STRUC_C *)0)->ooc_prefix))
   {
      hypredrv_ErrorFail(ERROR_INVALID_VAL,
                         "Out-of-core directory or prefix exceeds the MUMPS %s limit",
                         MUMPS_VERSION);
      return false;
   }
   int version = MUMPSVersion();
   for (size_t i = 0; i < sizeof(controls) / sizeof(controls[0]); i++)
   {
      const MUMPSControl *control = controls + i;
      if (MUMPSProvided(args, control) && version < control->version)
      {
         hypredrv_ErrorFail(
            ERROR_INVALID_VAL, "MUMPS %s(%d) requires version %d.%d.%d; installed %s",
            control->real ? "CNTL" : "ICNTL", control->index, control->version / 10000,
            control->version / 100 % 100, control->version % 100, MUMPS_VERSION);
         return false;
      }
   }
#endif
   return true;
}

static bool
MUMPSParseCommon(MUMPS_args *args, YAMLnode *node)
{
   return hypredrv_DirectParseCommon(&args->common, node,
                                     &hypredrv_DirectReuseNoOrdering);
}

static bool
MUMPSParseNamed(MUMPS_args *args, YAMLnode *node)
{
   const MUMPSControl *control = MUMPSFindControl(node->key, false, 0);
   return MUMPSAssignControl(args, node, control, control->values);
}

static bool
MUMPSParseControlMap(MUMPS_args *args, YAMLnode *node)
{
   bool real  = strcmp(node->key, "cntl") == 0;
   bool valid = (!node->val[0] || MUMPSInvalid(node, "expected a control map")) != 0;
   YAML_NODE_ITERATE(node, entry)
   {
      char               *end     = NULL;
      long                index   = strtol(entry->key, &end, 10);
      const MUMPSControl *control = *end ? NULL : MUMPSFindControl(NULL, real, index);
      if (control) valid &= MUMPSAssignControl(args, entry, control, NULL);
      else valid &= MUMPSInvalid(entry, "unsupported native control index");
   }
   return valid;
}

static bool
MUMPSParsePath(MUMPS_args *args, YAMLnode *node)
{
   bool   directory = strcmp(node->key, "ooc_directory") == 0;
   char  *dest      = directory ? args->ooc_directory : args->ooc_prefix;
   size_t capacity  = directory ? sizeof(args->ooc_directory) : sizeof(args->ooc_prefix);
   if (node->children || !node->val[0] || strlen(node->val) >= capacity)
      return MUMPSInvalid(node, "path or prefix is empty or exceeds the native limit");
   memcpy(dest, node->val, strlen(node->val) + 1);
   return true;
}

/* Names only: the number lookup of the map would also accept the values. */
static bool
MUMPSParseMatrixType(MUMPS_args *args, YAMLnode *node)
{
   int type = 0;
   if (node->children || hypredrv_ParseInt(node->val, &type) ||
       !hypredrv_StrIntMapArrayLookup(k_matrix_types, node->val, &type))
      return MUMPSInvalid(node, "unknown matrix type");
   args->matrix_type = type;
   return true;
}

/* Help order. The first two keys are the common direct-solver options. */
#define MUMPS_OPTIONS(_X)                        \
   _X(reuse, MUMPSParseCommon)                   \
   _X(relative_tol, MUMPSParseCommon)            \
   _X(matrix_type, MUMPSParseMatrixType)         \
   _X(analysis, MUMPSParseNamed)                 \
   _X(ordering, MUMPSParseNamed)                 \
   _X(parallel_ordering, MUMPSParseNamed)        \
   _X(scaling, MUMPSParseNamed)                  \
   _X(pivot_threshold, MUMPSParseNamed)          \
   _X(workspace_growth_percent, MUMPSParseNamed) \
   _X(memory_limit_mb, MUMPSParseNamed)          \
   _X(out_of_core, MUMPSParseNamed)              \
   _X(ooc_directory, MUMPSParsePath)             \
   _X(ooc_prefix, MUMPSParsePath)                \
   _X(omp_num_threads, MUMPSParseNamed)          \
   _X(blr, MUMPSParseNamed)                      \
   _X(blr_tolerance, MUMPSParseNamed)            \
   _X(detect_null_pivots, MUMPSParseNamed)       \
   _X(print_level, MUMPSParseNamed)              \
   _X(icntl, MUMPSParseControlMap)               \
   _X(cntl, MUMPSParseControlMap)
#define MUMPS_KEY(_key, _parse) #_key,
#define MUMPS_PARSE(_key, _parse) _parse,

static const char *k_keys[]                              = {MUMPS_OPTIONS(MUMPS_KEY)};
static bool (*const k_parse[])(MUMPS_args *, YAMLnode *) = {MUMPS_OPTIONS(MUMPS_PARSE)};

StrArray
hypredrv_MUMPSGetValidKeys(void)
{
   return STR_ARRAY_CREATE(k_keys);
}

bool
hypredrv_MUMPSParse(void *vargs, YAMLnode *parent, const YAMLnode *ignored_child)
{
   MUMPS_args candidate = *(MUMPS_args *)vargs;
   /* A replacement body is parsed as a fresh set of explicit controls. */
   candidate.icntl_provided = 0;
   candidate.cntl_provided  = 0;
   bool     valid           = true;
   uint32_t seen            = 0;
   YAML_NODE_ITERATE(parent, node)
   {
      if (node == ignored_child) continue;
      size_t key = 0;
      while (key < sizeof(k_keys) / sizeof(k_keys[0]) &&
             strcmp(k_keys[key], node->key) != 0)
         key++;
      if (key == sizeof(k_keys) / sizeof(k_keys[0]))
      {
         node->valid = YAML_NODE_INVALID_KEY;
         hypredrv_ErrorFail(ERROR_INVALID_KEY, "Unknown MUMPS option '%s'", node->key);
         valid = false;
      }
      else if (seen & (UINT32_C(1) << key))
      {
         valid = MUMPSInvalid(node, "option was provided more than once");
      }
      else
      {
         seen |= UINT32_C(1) << key;
         node->valid = YAML_NODE_VALID;
         valid &= k_parse[key](&candidate, node);
      }
   }
   valid = (hypredrv_MUMPSValidate(&candidate) && valid) != 0;
   if (valid) *(MUMPS_args *)vargs = candidate;
   return valid;
}

#if defined(HYPREDRV_ENABLE_MUMPS) && HYPREDRV_ENABLE_MUMPS

typedef struct
{
   DMUMPS_STRUC_C id;
   MPI_Comm       comm;
   bool           initialized;
   int            size;
   HYPRE_Int      rows;
   HYPRE_BigInt   first;
   size_t         nnz;
   int            solution_count;
   int            analysis_threads;
   long long     *starts;
   int           *send_counts, *recv_counts, *send_displs, *recv_displs;
   int           *send_slots, *recv_offsets;
   double        *send_values, *recv_values;
   bool           route_valid;
} MUMPSState;

static void
MUMPSError(const char *phase, long long code)
{
   hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
   hypredrv_ErrorMsgAdd("MUMPS %s %s failed (status %lld)", MUMPS_VERSION, phase, code);
}

/* Report a local failure, then agree on it across ranks. */
static bool
MUMPSAgree(MPI_Comm comm, bool ok, const char *phase, long long code)
{
   if (!ok) MUMPSError(phase, code);
   return hypredrv_CommAllOk(comm, ok);
}

static bool
MUMPSCheck(MUMPSState *state, const char *phase)
{
   long long global = state->id.infog[0], local = state->id.info[0];
   bool      ok = global >= 0 && local >= 0;
   if (!ok)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd(
         "MUMPS %s %s failed (INFOG(1)=%lld, INFOG(2)=%lld, INFO(1)=%lld, INFO(2)=%lld)",
         MUMPS_VERSION, phase, global, (long long)state->id.infog[1], local,
         (long long)state->id.info[1]);
   }
   else if (global > 0 || local > 0)
   {
      HYPREDRV_LOG_COMMF(1, state->comm, "mumps", -1,
                         "MUMPS %s %s warning (INFOG(1)=%lld, INFOG(2)=%lld)",
                         MUMPS_VERSION, phase, global, (long long)state->id.infog[1]);
   }
   return hypredrv_CommAllOk(state->comm, ok);
}

/* Run one phase without judging its status. */
static void
MUMPSRun(MUMPSState *state, int job, const char *phase)
{
   state->id.job = job;
   double start  = MPI_Wtime();
   dmumps_c(&state->id);
   double seconds = MPI_Wtime() - start;
   double maximum = 0;
   MPI_Allreduce(&seconds, &maximum, 1, MPI_DOUBLE, MPI_MAX, state->comm);
   HYPREDRV_LOG_COMMF(3, state->comm, "direct", 0,
                      "MUMPS phase=%s status=%lld seconds=%.9g", phase,
                      (long long)state->id.infog[0], maximum);
}

/* Under tree parallelism (ICNTL(48)), factorization and solve fail with
 * INFO(1)=-58 when the OpenMP thread count differs from the one at analysis.
 * The host application may change that count between calls. */
static bool
MUMPSThreadsChanged(const MUMPSState *state)
{
   bool changed = state->id.info[0] == -58 || state->id.infog[0] == -58;
   return !hypredrv_CommAllOk(state->comm, !changed);
}

static void
MUMPSClearRoute(MUMPSState *state)
{
   free(state->send_counts);
   free(state->recv_counts);
   free(state->send_displs);
   free(state->recv_displs);
   free(state->send_slots);
   free(state->recv_offsets);
   free(state->send_values);
   free(state->recv_values);
   state->send_counts = state->recv_counts = NULL;
   state->send_displs = state->recv_displs = NULL;
   state->send_slots = state->recv_offsets = NULL;
   state->send_values = state->recv_values = NULL;
   state->route_valid                      = false;
}

static void
MUMPSDestroy(void **vstate)
{
   MUMPSState *state = *vstate;
   if (!state) return;
   if (state->initialized)
   {
      state->id.job = -2;
      dmumps_c(&state->id);
   }
   free(state->id.irn_loc);
   free(state->id.jcn_loc);
   free(state->id.a_loc);
   free(state->id.irhs_loc);
   free(state->id.rhs_loc);
   free(state->id.isol_loc);
   free(state->id.sol_loc);
   free(state->starts);
   MUMPSClearRoute(state);
   free(state);
   *vstate = NULL;
}

static const long long mumps_int_min =
   sizeof(MUMPS_INT) == sizeof(int) ? INT_MIN : LLONG_MIN;
static const long long mumps_int_max =
   sizeof(MUMPS_INT) == sizeof(int) ? INT_MAX : LLONG_MAX;

static void
MUMPSConfigure(MUMPSState *state, const MUMPS_args *args, bool device)
{
   MPI_Comm comm = state->comm;
   for (size_t i = 0; i < sizeof(controls) / sizeof(controls[0]); i++)
   {
      const MUMPSControl *control = controls + i;
      int                 slot    = control->index - 1;
      if (control->real)
      {
         if (args->cntl_provided & (1u << slot)) state->id.cntl[slot] = args->cntl[slot];
      }
      else if (args->icntl_provided & (UINT64_C(1) << slot))
      {
         state->id.icntl[slot] = (MUMPS_INT)args->icntl[slot];
      }
   }
   /* Distributed assembled input and output are invariant adapter settings. */
   state->id.icntl[4]  = 0;
   state->id.icntl[5]  = 0;
   state->id.icntl[17] = 3;
   state->id.icntl[19] = 10;
   state->id.icntl[20] = 1;
   state->id.icntl[8]  = 1;
   state->id.icntl[9]  = 0;
   state->id.icntl[10] = 0;
   /* A device execution policy offloads factorization BLAS to one GPU per rank
    * (ICNTL(51), MUMPS 5.9.0+). Explicit ICNTL(51) values take precedence. MUMPS
    * builds without USE_GPU ignore the control and factor on the host. */
   bool gpu_provided = (args->icntl_provided & (UINT64_C(1) << 50)) != 0;
   if (device && !gpu_provided && MUMPSVersion() >= 50900) state->id.icntl[50] = 1;
   if (device || gpu_provided)
   {
      HYPREDRV_LOG_COMMF(1, comm, "mumps", -1, "GPU offload ICNTL(51)=%lld (%s)",
                         (MUMPSVersion() >= 50900) ? (long long)state->id.icntl[50] : 0LL,
                         (gpu_provided)             ? "user setting"
                         : (MUMPSVersion() < 50900) ? "requires MUMPS 5.9.0"
                                                    : "device execution policy");
   }
   /* Native diagnostic streams stay quiet unless verbosity is requested. */
   int verbosity = (args->icntl_provided & (UINT64_C(1) << 3)) ? args->icntl[3] : 0;
   for (int stream = 0; stream < 3; stream++)
      state->id.icntl[stream] = (verbosity > stream) ? 6 : -1;
   if (args->ooc_directory[0])
      memcpy(state->id.ooc_tmpdir, args->ooc_directory, strlen(args->ooc_directory) + 1);
   /* MUMPS reads MUMPS_OOC_PREFIX only when it receives no prefix. */
   if (args->ooc_prefix[0])
      memcpy(state->id.ooc_prefix, args->ooc_prefix, strlen(args->ooc_prefix) + 1);
   else if (!getenv("MUMPS_OOC_PREFIX"))
      snprintf(state->id.ooc_prefix, sizeof(state->id.ooc_prefix), "hypredrv-%ld-%lld",
               (long)getpid(), (long long)state->id.instance_number);
}

static void
MUMPSLogControls(const MUMPSState *state, const MUMPS_args *args)
{
   MPI_Comm comm = state->comm;
   HYPREDRV_LOG_COMMF(3, comm, "direct", 0,
                      "MUMPS version=%s matrix_type=%d distributed assembled input; "
                      "distributed RHS and solution; refinement=0",
                      MUMPS_VERSION, args->matrix_type);
   for (size_t i = 0; i < sizeof(controls) / sizeof(controls[0]); i++)
   {
      const MUMPSControl *control = controls + i;
      size_t              slot    = (size_t)control->index - 1;
      if (control->real)
         HYPREDRV_LOG_COMMF(3, comm, "direct", 0, "MUMPS CNTL(%d)=%.17g", control->index,
                            (double)state->id.cntl[slot]);
      else
         HYPREDRV_LOG_COMMF(3, comm, "direct", 0, "MUMPS ICNTL(%d)=%lld", control->index,
                            (long long)state->id.icntl[slot]);
   }
}

static bool
MUMPSInitializeRHS(MUMPSState *state, const DirectMatrix *matrix)
{
   MPI_Comm comm = state->comm;
   state->rows   = matrix->rows;
   state->first  = matrix->first;
   state->starts =
      hypredrv_Calloc((size_t)state->size + 1, sizeof(long long), "MUMPS row partition");
   state->id.irhs_loc =
      hypredrv_Calloc((size_t)state->rows, sizeof(MUMPS_INT), "MUMPS RHS indices");
   state->id.rhs_loc =
      hypredrv_Calloc((size_t)state->rows, sizeof(double), "MUMPS RHS values");
   if (!hypredrv_CommAllOk(comm,
                           state->starts && state->id.irhs_loc && state->id.rhs_loc))
      return false;
   long long first = (long long)matrix->first;
   int       rc =
      MPI_Allgather(&first, 1, MPI_LONG_LONG, state->starts, 1, MPI_LONG_LONG, comm);
   if (!MUMPSAgree(comm, rc == MPI_SUCCESS, "row partition exchange", rc)) return false;
   state->starts[state->size] = (long long)matrix->n;
   for (HYPRE_Int i = 0; i < state->rows; i++)
      state->id.irhs_loc[i] = (MUMPS_INT)(matrix->first + i + 1);
   state->id.nrhs     = 1;
   state->id.nloc_rhs = (MUMPS_INT)state->rows;
   state->id.lrhs_loc = (state->rows > 0) ? (MUMPS_INT)state->rows : 1;
   return true;
}

static bool
MUMPSInitialize(void **vstate, MPI_Comm comm, const MUMPS_args *args,
                const DirectMatrix *matrix, bool device)
{
   MUMPSState *state = hypredrv_Calloc(1, sizeof(*state), "MUMPS context");
   if (!hypredrv_CommAllOk(comm, state != NULL))
   {
      free(state);
      return false;
   }
   *vstate     = state;
   state->comm = comm;
   MPI_Comm_size(comm, &state->size);
   MPI_Fint fortran_comm = MPI_Comm_c2f(comm);
   if (!MUMPSAgree(comm,
                   (long long)fortran_comm >= mumps_int_min &&
                      (long long)fortran_comm <= mumps_int_max,
                   "communicator conversion", -1))
      return false;
   state->id.par          = 1;
   state->id.sym          = (MUMPS_INT)args->matrix_type;
   state->id.comm_fortran = (MUMPS_INT)fortran_comm;
   /* JOB=-1 may allocate native resources even when it reports failure. */
   state->initialized = true;
   MUMPSRun(state, -1, "initialization");
   if (!MUMPSCheck(state, "initialization")) return false;
   MUMPSConfigure(state, args, device);
   MUMPSLogControls(state, args);
   return MUMPSInitializeRHS(state, matrix);
}

static bool
MUMPSSetCoordinates(MUMPSState *state, const MUMPS_args *args, const DirectMatrix *matrix,
                    DirectAction action)
{
   MPI_Comm comm = state->comm;
   size_t   nnz  = 0;
   for (HYPRE_Int row = 0; row < matrix->rows; row++)
      for (size_t k = matrix->rowptr[row]; k < matrix->rowptr[row + 1]; k++)
         if (!args->matrix_type || matrix->colind[k] <= matrix->first + row) nnz++;
   if (action == DIRECT_FRESH || !state->id.irn_loc)
   {
      state->id.irn_loc =
         hypredrv_Calloc(nnz, sizeof(MUMPS_INT), "MUMPS coordinate rows");
      state->id.jcn_loc =
         hypredrv_Calloc(nnz, sizeof(MUMPS_INT), "MUMPS coordinate columns");
      state->id.a_loc = hypredrv_Calloc(nnz, sizeof(double), "MUMPS coordinate values");
      state->nnz      = nnz;
   }
   bool ok =
      state->id.irn_loc && state->id.jcn_loc && state->id.a_loc && state->nnz == nnz;
   if (!hypredrv_CommAllOk(comm, ok)) return false;
   size_t entry = 0;
   for (HYPRE_Int row = 0; row < matrix->rows; row++)
   {
      for (size_t k = matrix->rowptr[row]; k < matrix->rowptr[row + 1]; k++)
      {
         if (args->matrix_type && matrix->colind[k] > matrix->first + row) continue;
         state->id.irn_loc[entry] = (MUMPS_INT)(matrix->first + row + 1);
         state->id.jcn_loc[entry] = (MUMPS_INT)(matrix->colind[k] + 1);
         state->id.a_loc[entry++] = matrix->values[k];
      }
   }
   state->id.n       = (MUMPS_INT)matrix->n;
   state->id.nnz_loc = (MUMPS_INT8)nnz;
   return true;
}

static bool
MUMPSAnalyze(MUMPSState *state, const MUMPS_args *args)
{
   MPI_Comm comm = state->comm;
   MUMPSRun(state, 1, "analysis");
   if (!MUMPSCheck(state, "analysis")) return false;
   int result[2] = {(int)state->id.infog[31], (int)state->id.infog[6]};
   int rc        = MPI_Bcast(result, 2, MPI_INT, 0, comm);
   if (rc != MPI_SUCCESS) MUMPSError("ordering broadcast", rc);
   int analysis        = result[0];
   int actual_ordering = result[1];
#ifdef _OPENMP
   state->analysis_threads = omp_get_max_threads();
#else
   state->analysis_threads = 1;
#endif
   bool named_ordering =
      (args->icntl_provided & (UINT64_C(1) << 6)) && args->icntl[6] != 7;
   bool parallel_ordering =
      (args->icntl_provided & (UINT64_C(1) << 28)) && args->icntl[28] != 0;
   /* With fewer than two working processes or at most 50 unknowns, MUMPS
    * runs a requested parallel analysis sequentially, with SCOTCH (3) in
    * place of PT-SCOTCH (1) and METIS (5) in place of ParMETIS (2). */
   bool reverted = parallel_ordering && analysis == 1 &&
                   actual_ordering == ((args->icntl[28] == 1) ? 3 : 5);
   bool ok = (!named_ordering || (analysis == 1 && actual_ordering == args->icntl[6])) &&
             (!parallel_ordering || reverted ||
              (analysis == 2 && actual_ordering == args->icntl[28]));
   if (reverted)
      HYPREDRV_LOG_COMMF(1, comm, "mumps", -1,
                         "parallel analysis ran sequentially with ordering %d",
                         actual_ordering);
   if (!ok)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd(
         "MUMPS substituted requested ordering (analysis %d, ordering %d)", analysis,
         actual_ordering);
   }
   return hypredrv_CommAllOk(comm, ok && rc == MPI_SUCCESS);
}

static bool
MUMPSAllocateSolution(MUMPSState *state)
{
   MPI_Comm comm = state->comm;
   if (MUMPSVersion() >= 50900 && state->id.icntl[50] > 0)
   {
      /* RINFOG(22)/RINFOG(23): factorization flops and seconds on GPUs. Both stay
       * zero for small fronts and for MUMPS builds without USE_GPU. */
      HYPREDRV_LOG_COMMF(1, comm, "mumps", -1, "GPU factorization flops=%g seconds=%g%s",
                         (double)state->id.rinfog[21], (double)state->id.rinfog[22],
                         (state->id.rinfog[21] > 0)
                            ? ""
                            : " (no work offloaded: fronts below the GPU threshold or "
                              "a MUMPS build without USE_GPU)");
   }
   MUMPSClearRoute(state);
   free(state->id.isol_loc);
   free(state->id.sol_loc);
   state->id.isol_loc = NULL;
   state->id.sol_loc  = NULL;
   long long count    = (long long)state->id.info[22];
   if (!MUMPSAgree(comm, count >= 0 && count <= INT_MAX, "distributed solution size",
                   count))
      return false;
   state->solution_count = (int)count;
   state->id.lsol_loc    = (count > 0) ? (MUMPS_INT)count : 1;
   state->id.isol_loc =
      hypredrv_Calloc((size_t)count, sizeof(MUMPS_INT), "MUMPS solution indices");
   state->id.sol_loc =
      hypredrv_Calloc((size_t)count, sizeof(double), "MUMPS solution values");
   return hypredrv_CommAllOk(comm, state->id.isol_loc && state->id.sol_loc);
}

static bool
MUMPSSetup(void **vstate, MPI_Comm comm, const void *vargs, const DirectMatrix *matrix,
           DirectAction action, bool device)
{
   const MUMPS_args *args = vargs;
   if (!MUMPSAgree(comm,
                   matrix->n <= mumps_int_max && matrix->first <= mumps_int_max &&
                      matrix->rows <= mumps_int_max && matrix->nnz <= LLONG_MAX,
                   "matrix index conversion", -1))
      return false;
   if (action == DIRECT_FRESH) MUMPSDestroy(vstate);
   if (!*vstate && !MUMPSInitialize(vstate, comm, args, matrix, device)) return false;
   MUMPSState *state = *vstate;
   if (!MUMPSSetCoordinates(state, args, matrix, action)) return false;
   if (action == DIRECT_FRESH && !MUMPSAnalyze(state, args)) return false;
   MUMPSRun(state, 2, "factorization");
   if (action != DIRECT_FRESH && MUMPSThreadsChanged(state))
   {
      /* Tree parallelism is fixed at analysis, so only a new analysis can
       * adopt the current thread count. */
      HYPREDRV_LOG_COMMF(1, comm, "mumps", -1,
                         "OpenMP thread count changed since analysis; analyzing again");
      return MUMPSSetup(vstate, comm, vargs, matrix, DIRECT_FRESH, device);
   }
   if (!MUMPSCheck(state, "factorization")) return false;
   return MUMPSAllocateSolution(state);
}

/* Partition boundaries can coincide on empty ranks. Select the last boundary
 * no larger than the global row so that the selected owner has a nonempty row. */
static int
MUMPSOwner(const MUMPSState *state, long long row)
{
   int low = 0, high = state->size;
   while (low + 1 < high)
   {
      int middle = low + (high - low) / 2;
      if (state->starts[middle] <= row) low = middle;
      else high = middle;
   }
   return low;
}

static bool
MUMPSRouteCounts(MUMPSState *state)
{
   int  size  = state->size;
   int  count = state->solution_count;
   bool ok    = true;
   for (int i = 0; i < count; i++)
   {
      long long row = (long long)state->id.isol_loc[i] - 1;
      if (row < 0 || row >= state->starts[size]) ok = false;
      else state->send_counts[MUMPSOwner(state, row)]++;
   }
   if (!MUMPSAgree(state->comm, ok, "solution ownership validation", -1)) return false;
   ok = MPI_Alltoall(state->send_counts, 1, MPI_INT, state->recv_counts, 1, MPI_INT,
                     state->comm) == MPI_SUCCESS;
   long long recv_total = 0;
   for (int rank = 0; ok && rank < size; rank++)
   {
      if (rank)
         state->send_displs[rank] =
            state->send_displs[rank - 1] + state->send_counts[rank - 1];
      if (recv_total > INT_MAX) ok = false;
      else state->recv_displs[rank] = (int)recv_total;
      recv_total += state->recv_counts[rank];
   }
   ok = ok && recv_total == state->rows && recv_total <= INT_MAX;
   return MUMPSAgree(state->comm, ok, "solution routing counts", -1);
}

static bool
MUMPSRouteIndices(MUMPSState *state, long long *send_indices)
{
   int       size  = state->size;
   int       count = state->solution_count;
   HYPRE_Int rows  = state->rows;
   state->recv_offsets =
      hypredrv_Calloc((size_t)rows, sizeof(int), "MUMPS routing local offsets");
   state->recv_values =
      hypredrv_Calloc((size_t)rows, sizeof(double), "MUMPS routing receive values");
   long long *recv_indices =
      hypredrv_Calloc((size_t)rows, sizeof(long long), "MUMPS received indices");
   int *cursor = hypredrv_Calloc((size_t)size, sizeof(int), "MUMPS routing cursors");
   unsigned char *seen = hypredrv_Calloc((size_t)state->rows, sizeof(unsigned char),
                                         "MUMPS routing coverage");
   bool ok = state->recv_offsets && state->recv_values && recv_indices && cursor && seen;
   if (!hypredrv_CommAllOk(state->comm, ok))
   {
      free(recv_indices);
      free(cursor);
      free(seen);
      return false;
   }
   memcpy(cursor, state->send_displs, (size_t)size * sizeof(int));
   for (int i = 0; i < count; i++)
   {
      long long row           = (long long)state->id.isol_loc[i] - 1;
      int       slot          = cursor[MUMPSOwner(state, row)]++;
      state->send_slots[slot] = i;
      send_indices[slot]      = row;
   }
   ok = MPI_Alltoallv(send_indices, state->send_counts, state->send_displs, MPI_LONG_LONG,
                      recv_indices, state->recv_counts, state->recv_displs, MPI_LONG_LONG,
                      state->comm) == MPI_SUCCESS;
   for (int i = 0; ok && i < (int)rows; i++)
   {
      long long offset = recv_indices[i] - (long long)state->first;
      if (offset < 0 || offset >= state->rows || seen[offset]) ok = false;
      else
      {
         state->recv_offsets[i] = (int)offset;
         seen[offset]           = 1;
      }
   }
   free(recv_indices);
   free(cursor);
   free(seen);
   state->route_valid = MUMPSAgree(state->comm, ok, "solution routing coverage", -1);
   return state->route_valid;
}

static bool
MUMPSBuildRoute(MUMPSState *state)
{
   MUMPSClearRoute(state);
   int size  = state->size;
   int count = state->solution_count;
   state->send_counts =
      hypredrv_Calloc((size_t)size, sizeof(int), "MUMPS routing send counts");
   state->recv_counts =
      hypredrv_Calloc((size_t)size, sizeof(int), "MUMPS routing receive counts");
   state->send_displs =
      hypredrv_Calloc((size_t)size, sizeof(int), "MUMPS routing send offsets");
   state->recv_displs =
      hypredrv_Calloc((size_t)size, sizeof(int), "MUMPS routing receive offsets");
   state->send_slots =
      hypredrv_Calloc((size_t)count, sizeof(int), "MUMPS routing solution positions");
   state->send_values =
      hypredrv_Calloc((size_t)count, sizeof(double), "MUMPS routing send values");
   long long *send_indices =
      hypredrv_Calloc((size_t)count, sizeof(long long), "MUMPS routing indices");
   bool ok = state->send_counts && state->recv_counts && state->send_displs &&
             state->recv_displs && state->send_slots && state->send_values &&
             send_indices;
   if (!hypredrv_CommAllOk(state->comm, ok))
   {
      free(send_indices);
      MUMPSClearRoute(state);
      return false;
   }
   ok = MUMPSRouteCounts(state) && MUMPSRouteIndices(state, send_indices);
   free(send_indices);
   if (!ok) MUMPSClearRoute(state);
   return ok;
}

static bool
MUMPSSolve(void *vstate, MPI_Comm comm, const double *rhs, double *solution)
{
   MUMPSState *state = vstate;
   memcpy(state->id.rhs_loc, rhs, (size_t)state->rows * sizeof(double));
   MUMPSRun(state, 3, "solve");
   if (MUMPSThreadsChanged(state))
   {
      /* MUMPS reads ICNTL(48) again at each solve. Solve once without tree
       * parallelism instead of discarding factors that are still valid. */
      HYPREDRV_LOG_COMMF(1, comm, "mumps", -1,
                         "OpenMP thread count changed since analysis; solving "
                         "without tree parallelism (ICNTL(48)=0)");
      MUMPS_INT tree_parallelism = state->id.icntl[47];
      state->id.icntl[47]        = 0;
      memcpy(state->id.rhs_loc, rhs, (size_t)state->rows * sizeof(double));
      MUMPSRun(state, 3, "solve");
      state->id.icntl[47] = tree_parallelism;
   }
   if (!MUMPSCheck(state, "solve")) return false;
   if (!state->route_valid && !MUMPSBuildRoute(state)) return false;
   int count = state->solution_count;
   for (int i = 0; i < count; i++)
      state->send_values[i] = state->id.sol_loc[state->send_slots[i]];
   int rc = MPI_Alltoallv(state->send_values, state->send_counts, state->send_displs,
                          MPI_DOUBLE, state->recv_values, state->recv_counts,
                          state->recv_displs, MPI_DOUBLE, comm);
   if (rc != MPI_SUCCESS)
   {
      MUMPSError("solution exchange", rc);
      return false;
   }
   for (HYPRE_Int i = 0; i < state->rows; i++)
      solution[state->recv_offsets[i]] = state->recv_values[i];
   return true;
}

static bool
MUMPSRefresh(const void *vstate)
{
   const MUMPSState *state = vstate;
#ifdef _OPENMP
   return state->id.icntl[47] > 0 && state->analysis_threads != omp_get_max_threads();
#else
   (void)state;
   return false;
#endif
}

const DirectBackend hypredrv_MUMPSBackend = {
   .name          = "MUMPS",
   .enable_option = "HYPREDRV_ENABLE_MUMPS",
   .available     = true,
   .setup         = MUMPSSetup,
   .solve         = MUMPSSolve,
   .destroy       = MUMPSDestroy,
   .refresh       = MUMPSRefresh,
};

#else

const DirectBackend hypredrv_MUMPSBackend = {
   .name          = "MUMPS",
   .enable_option = "HYPREDRV_ENABLE_MUMPS",
   .available     = false,
};

#endif
