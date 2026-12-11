/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/dsuperlu.h"
#include "HYPREDRV_config.h"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/utils.h"
#include "logging.h"

#if HYPREDRV_ENABLE_DSUPERLU
#include "superlu_ddefs.h"
#endif

/* These values are adapter configuration values, independent of vendor enums. */
enum
{
   COL_NATURAL,
   COL_MMD_ATA,
   COL_MMD_AT_PLUS_A,
   COL_COLAMD,
   COL_METIS_AT_PLUS_A,
   COL_PARMETIS
};
enum
{
   ROW_NONE,
   ROW_MC64,
   ROW_HWPM
};

FIELD_MAP(k_columns, {"natural", COL_NATURAL}, {"mmd_ata", COL_MMD_ATA},
          {"mmd_at_plus_a", COL_MMD_AT_PLUS_A}, {"colamd", COL_COLAMD},
          {"metis_at_plus_a", COL_METIS_AT_PLUS_A}, {"parmetis", COL_PARMETIS});
FIELD_MAP(k_rows, {"none", ROW_NONE}, {"mc64", ROW_MC64}, {"hwpm", ROW_HWPM});
FIELD_MAP(k_refinement, {"none", 0}, {"double", 1});

/* Every option stored as an int, with the range both YAML and typed callers must
 * respect. One list yields the schema rows and the parallel limits. */
#define DSUPERLU_DESC(_X, _s, _f, _lo, _hi, ...) _X(_s, _f, FIELD_INT, __VA_ARGS__)
#define DSUPERLU_LIMIT(_X, _s, _f, _lo, _hi, ...) {_lo, _hi},
#define DSUPERLU_ROWS(_R, _X, _s)                                                  \
   _R(_X, _s, nprow, 0, INT_MAX)                                                   \
   _R(_X, _s, npcol, 0, INT_MAX)                                                   \
   _R(_X, _s, column_permutation, COL_NATURAL, COL_PARMETIS, .values = &k_columns) \
   _R(_X, _s, row_permutation, ROW_NONE, ROW_HWPM, .values = &k_rows)              \
   _R(_X, _s, equilibration, 0, 1, FIELD_ONOFF)                                    \
   _R(_X, _s, replace_tiny_pivots, 0, 1, FIELD_ONOFF)                              \
   _R(_X, _s, iterative_refinement, 0, 1, .values = &k_refinement)                 \
   _R(_X, _s, parallel_symbolic, 0, 1, FIELD_ONOFF)                                \
   _R(_X, _s, diagonal_inverse, 0, 1, FIELD_ONOFF)                                 \
   _R(_X, _s, num_lookaheads, 0, 49)                                               \
   _R(_X, _s, lookahead_etree, 0, 1, FIELD_ONOFF)                                  \
   _R(_X, _s, symmetric_pattern, 0, 1, FIELD_ONOFF)                                \
   _R(_X, _s, relaxed_supernode_size, 1, 512)                                      \
   _R(_X, _s, max_supernode_size, 1, 512)                                          \
   _R(_X, _s, print_statistics, 0, 1, FIELD_ONOFF)

/* The two common options come first and live in DirectOptions, the first member. */
#define DSuperLU_FIELDS(_X, _s)                                            \
   _X(DirectOptions, reuse, FIELD_INT, .values = &hypredrv_DirectReuseAny) \
   _X(DirectOptions, relative_tol, FIELD_REAL, .r = DIRECT_DEFAULT_TOL)    \
   DSUPERLU_ROWS(DSUPERLU_DESC, _X, _s)

FIELD_SCHEMA(DSuperLU, DSuperLU_args)

static const int k_limits[][2] = {DSUPERLU_ROWS(DSUPERLU_LIMIT, , )};

/* Schema index of the first option with limits, after the two common ones. */
enum
{
   DSUPERLU_FIRST = (sizeof(DSuperLU_keys) / sizeof(DSuperLU_keys[0])) -
                    (sizeof(k_limits) / sizeof(k_limits[0]))
};

_Static_assert(offsetof(DSuperLU_args, common) == 0,
               "schema offsets are relative to common");

static int
DSuperLUValue(const DSuperLU_args *args, size_t index)
{
   return *(const int *)((const char *)args +
                         hypredrv_DSuperLUSchema.fields[index].offset);
}

/* Bit i of provided belongs to the i-th option after the common ones. */
static bool
DSuperLUProvided(const DSuperLU_args *args, const char *key)
{
   StrArray keys = hypredrv_DSuperLUGetValidKeys();
   for (size_t i = DSUPERLU_FIRST; i < keys.size; i++)
      if (!strcmp(keys.data[i], key))
         return (args->provided >> (i - DSUPERLU_FIRST) & 1) != 0;
   return false;
}

bool
hypredrv_DSuperLUOptionsAgree(MPI_Comm comm, const DSuperLU_args *args)
{
   int values[1 + (sizeof(k_limits) / sizeof(k_limits[0]))] = {(int)args->provided};
   for (size_t i = 1; i < sizeof(values) / sizeof(values[0]); i++)
      values[i] = DSuperLUValue(args, DSUPERLU_FIRST + i - 1);
   return hypredrv_CommIntsAgree(comm, values, (int)(sizeof(values) / sizeof(values[0])));
}

static bool
DSuperLUInvalid(const char *message)
{
   hypredrv_ErrorFail(ERROR_INVALID_VAL, "SuperLU_DIST: %s", message);
   return false;
}

void
hypredrv_DSuperLUDefaults(void *options)
{
   hypredrv_FieldDefaults(&hypredrv_DSuperLUSchema, options);
}

#if HYPREDRV_ENABLE_DSUPERLU
static bool
DSuperLUValidateBuild(const DSuperLU_args *args)
{
   superlu_dist_options_t defaults;
   memset(&defaults, 0, sizeof(defaults));
   set_default_options_dist(&defaults);
   int maxsup = (DSuperLUProvided(args, "max_supernode_size")) ? args->max_supernode_size
                                                               : defaults.superlu_maxsup;
   if (DSuperLUProvided(args, "relaxed_supernode_size") &&
       args->relaxed_supernode_size > maxsup)
      return DSuperLUInvalid("relaxed_supernode_size exceeds max_supernode_size");
#ifndef HAVE_COLAMD
   if (DSuperLUProvided(args, "column_permutation") &&
       args->column_permutation == COL_COLAMD)
      return DSuperLUInvalid("column_permutation: colamd requires HAVE_COLAMD");
#endif
#ifndef HAVE_PARMETIS
   if (DSuperLUProvided(args, "column_permutation") &&
       (args->column_permutation == COL_METIS_AT_PLUS_A ||
        args->column_permutation == COL_PARMETIS))
      return DSuperLUInvalid("requested column permutation requires HAVE_PARMETIS");
   if (args->parallel_symbolic)
      return DSuperLUInvalid("parallel_symbolic requires HAVE_PARMETIS");
#endif
#ifndef HAVE_COMBBLAS
   if (DSuperLUProvided(args, "row_permutation") && args->row_permutation == ROW_HWPM)
      return DSuperLUInvalid("row_permutation: hwpm requires HAVE_COMBBLAS");
#endif
#ifndef SLU_HAVE_LAPACK
   if (args->diagonal_inverse)
      return DSuperLUInvalid("diagonal_inverse requires SLU_HAVE_LAPACK");
#endif
   if (DSuperLUProvided(args, "num_lookaheads") && args->num_lookaheads >= MAX_LOOKAHEADS)
      return DSuperLUInvalid("num_lookaheads exceeds this build's limit");
   if ((DSuperLUProvided(args, "max_supernode_size") &&
        args->max_supernode_size > MAX_SUPER_SIZE) ||
       (DSuperLUProvided(args, "relaxed_supernode_size") &&
        args->relaxed_supernode_size > MAX_SUPER_SIZE))
      return DSuperLUInvalid("supernode size exceeds this build's limit");
   return true;
}
#endif

bool
hypredrv_DSuperLUValidate(const void *options)
{
   const DSuperLU_args *args = options;
   if (!isfinite(args->common.relative_tol) || args->common.relative_tol < 0 ||
       args->common.relative_tol >= 1)
      return DSuperLUInvalid("relative_tol must be finite and in [0, 1)");
   for (size_t i = DSUPERLU_FIRST; i < hypredrv_DSuperLUSchema.keys.size; i++)
   {
      const int *limit = k_limits[i - DSUPERLU_FIRST];
      int        value = DSuperLUValue(args, i);
      if ((args->provided >> (i - DSUPERLU_FIRST) & 1) &&
          (value < limit[0] || value > limit[1]))
      {
         hypredrv_ErrorFail(ERROR_INVALID_VAL, "SuperLU_DIST: %s must be in [%d, %d]",
                            hypredrv_DSuperLUSchema.keys.data[i], limit[0], limit[1]);
         return false;
      }
   }
   if (args->parallel_symbolic && args->common.reuse != DIRECT_REUSE_NONE)
      return DSuperLUInvalid("parallel_symbolic requires reuse: none");
   /* pdgssvx builds the separator tree for parallel symbolic factorization only
    * for these orderings. Others leave its arrays unset. */
   if (args->parallel_symbolic && DSuperLUProvided(args, "column_permutation") &&
       args->column_permutation != COL_NATURAL &&
       args->column_permutation != COL_PARMETIS)
      return DSuperLUInvalid(
         "parallel_symbolic requires column_permutation: natural or parmetis");
   if (DSuperLUProvided(args, "relaxed_supernode_size") &&
       DSuperLUProvided(args, "max_supernode_size") &&
       args->relaxed_supernode_size > args->max_supernode_size)
      return DSuperLUInvalid("relaxed_supernode_size exceeds max_supernode_size");
#if HYPREDRV_ENABLE_DSUPERLU
   return DSuperLUValidateBuild(args);
#else
   return true;
#endif
}

static bool
DSuperLUAssign(DSuperLU_args *args, size_t index, YAMLnode *node)
{
   const int *limit = k_limits[index - DSUPERLU_FIRST];
   int        value = 0;
   if (!hypredrv_ParseInt(node->mapped_val, &value) || value < limit[0] ||
       value > limit[1])
   {
      node->valid = YAML_NODE_INVALID_VAL;
      hypredrv_ErrorFail(ERROR_INVALID_VAL, "SuperLU_DIST: invalid value '%s' for %s",
                         node->val, node->key);
      return false;
   }
   *(int *)((char *)args + hypredrv_DSuperLUSchema.fields[index].offset) = value;
   args->provided |= 1u << (index - DSUPERLU_FIRST);
   return true;
}

bool
hypredrv_DSuperLUParse(void *options, YAMLnode *parent, const YAMLnode *ignored_child)
{
   DSuperLU_args candidate = *(DSuperLU_args *)options;
   bool          valid     = true;
   uint32_t      seen      = 0;
   YAML_NODE_ITERATE(parent, node)
   {
      if (node == ignored_child) continue;
      size_t index = hypredrv_FieldValidate(&hypredrv_DSuperLUSchema, node);
      if (index == SIZE_MAX || node->children)
      {
         if (index != SIZE_MAX) node->valid = YAML_NODE_INVALID_VAL;
         /* Tree validation describes the node. Without an error code the caller
          * keeps its default Krylov method and asks for a preconditioner. */
         hypredrv_ErrorCodeSet(node->valid == YAML_NODE_INVALID_KEY ? ERROR_INVALID_KEY
                                                                    : ERROR_INVALID_VAL);
         valid = false;
      }
      else if (seen & (UINT32_C(1) << index))
      {
         node->valid = YAML_NODE_INVALID_VAL;
         valid       = DSuperLUInvalid("an option was provided more than once");
      }
      else
      {
         seen |= UINT32_C(1) << index;
         if (index < DSUPERLU_FIRST)
            valid &= hypredrv_DirectParseCommon(
               &candidate.common, node, hypredrv_DSuperLUSchema.fields[index].values);
         else valid &= DSuperLUAssign(&candidate, index, node);
      }
   }
   if (!valid || !hypredrv_DSuperLUValidate(&candidate)) return false;
   *(DSuperLU_args *)options = candidate;
   return true;
}

#if HYPREDRV_ENABLE_DSUPERLU

typedef struct
{
   superlu_dist_options_t options;
   gridinfo_t             grid;
   dScalePermstruct_t     scale;
   dLUstruct_t            lu;
   dSOLVEstruct_t         solve;
   SuperMatrix            matrix;
   SuperLUStat_t          statistics;
   bool                   initialized, factors_allocated, print_statistics;
   bool                   statistics_requested;
   int_t                  n;
   int                    rows;
} DSuperLUState;

/* Finalize before every numeric refactorization, including SameRowPerm.
 * Otherwise FACTORED refinement retains communication for the old values. */
static void
DSuperLUReleaseMatrix(DSuperLUState *state)
{
   if (state->options.SolveInitialized) dSolveFinalize(&state->options, &state->solve);
   if (state->matrix.Store)
   {
      Destroy_CompRowLoc_Matrix_dist(&state->matrix);
      state->matrix.Store = NULL;
   }
}

static void
DSuperLUDestroy(void **state_ptr)
{
   DSuperLUState *state = *state_ptr;
   if (!state) return;
   DSuperLUReleaseMatrix(state);
   if (state->factors_allocated) dDestroy_LU(state->n, &state->grid, &state->lu);
   else if (state->initialized)
   {
      /* Symbolic allocation can fail before distributed factors exist. */
      SUPERLU_FREE(state->lu.Glu_persist->xsup);
      SUPERLU_FREE(state->lu.Glu_persist->supno);
   }
   if (state->initialized)
   {
      dScalePermstructFree(&state->scale);
      dLUstructFree(&state->lu);
      PStatFree(&state->statistics);
      superlu_gridexit(&state->grid);
   }
   free(state);
   *state_ptr = NULL;
}

static bool
DSuperLUGrid(MPI_Comm comm, const DSuperLU_args *args, int *nprow, int *npcol)
{
   int size;
   MPI_Comm_size(comm, &size);
   *nprow = args->nprow;
   *npcol = args->npcol;
   if (!*nprow && !*npcol)
   {
      *nprow = 1;
      for (int i = 1; i <= size / i; i++)
         if (size % i == 0) *nprow = i;
      *npcol = size / *nprow;
   }
   else if (!*nprow && *npcol) *nprow = size / *npcol;
   else if (!*npcol && *nprow) *npcol = size / *nprow;
   if (*nprow <= 0 || *npcol <= 0 || (long long)*nprow * *npcol != size)
      return DSuperLUInvalid("nprow * npcol must equal the matrix communicator size");
   return true;
}

static void
DSuperLUOptions(DSuperLUState *state, const DSuperLU_args *args, bool device)
{
   static const colperm_t columns[] = {NATURAL, MMD_ATA,         MMD_AT_PLUS_A,
                                       COLAMD,  METIS_AT_PLUS_A, PARMETIS};
   static const rowperm_t rows[]    = {NOROWPERM, LargeDiag_MC64, LargeDiag_HWPM};
   set_default_options_dist(&state->options);
   if (DSuperLUProvided(args, "column_permutation"))
      state->options.ColPerm = columns[args->column_permutation];
   else if (args->parallel_symbolic) state->options.ColPerm = PARMETIS;
   if (DSuperLUProvided(args, "row_permutation"))
      state->options.RowPerm = rows[args->row_permutation];
#define SLU_OPTION(key, native) \
   if (DSuperLUProvided(args, #key)) state->options.native = args->key
   SLU_OPTION(equilibration, Equil);
   SLU_OPTION(replace_tiny_pivots, ReplaceTinyPivot);
   SLU_OPTION(parallel_symbolic, ParSymbFact);
   SLU_OPTION(diagonal_inverse, DiagInv);
   SLU_OPTION(num_lookaheads, num_lookaheads);
   SLU_OPTION(lookahead_etree, lookahead_etree);
   SLU_OPTION(symmetric_pattern, SymPattern);
   SLU_OPTION(relaxed_supernode_size, superlu_relax);
   SLU_OPTION(max_supernode_size, superlu_maxsup);
   SLU_OPTION(print_statistics, PrintStat);
#undef SLU_OPTION
   if (DSuperLUProvided(args, "iterative_refinement"))
      state->options.IterRefine = args->iterative_refinement ? SLU_DOUBLE : NOREFINE;
   state->print_statistics = state->options.PrintStat == YES;
   state->statistics_requested =
      DSuperLUProvided(args, "print_statistics") && args->print_statistics;
   /* The native driver prints directly to stdout. Report its statistics through
    * hypredrive logging instead. */
   state->options.PrintStat = NO;
   /* GPU builds offload Schur-complement updates under a device execution policy.
    * The SUPERLU_ACC_OFFLOAD environment variable still overrides this choice. */
   state->options.superlu_acc_offload = device ? 1 : 0;
}

static bool
DSuperLUStatus(MPI_Comm comm, const char *phase, int info, int_t n)
{
   if (info)
   {
      const char *detail = info < 0    ? "invalid argument"
                           : info <= n ? "singular factor"
                                       : "memory allocation failed";
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("SuperLU_DIST %d.%d.%d %s failed: %s (INFO=%d)",
                           SUPERLU_DIST_MAJOR_VERSION, SUPERLU_DIST_MINOR_VERSION,
                           SUPERLU_DIST_PATCH_VERSION, phase, detail, info);
   }
   return hypredrv_CommAllOk(comm, info == 0);
}

static void
DSuperLUStatistics(DSuperLUState *state, MPI_Comm comm, const char *phase)
{
   if (!state->print_statistics) return;
   double local[]    = {state->statistics.utime[SYMBFAC], state->statistics.utime[FACT],
                        state->statistics.utime[SOLVE], state->statistics.utime[REFINE]};
   double maximum[4] = {0};
   int    rank       = 0;
   char   report[256];
   MPI_Reduce(local, maximum, 4, MPI_DOUBLE, MPI_MAX, 0, comm);
   MPI_Comm_rank(comm, &rank);
   snprintf(report, sizeof(report),
            "%s native times analysis=%g factor=%g solve=%g refine=%g, "
            "tiny_pivots=%d refinement_steps=%d",
            phase, maximum[0], maximum[1], maximum[2], maximum[3],
            state->statistics.TinyPivots, state->statistics.RefineSteps);
   /* The native default leaves statistics on, which only the log reports. An
    * explicit print_statistics: on does not depend on the log level. */
   if (!state->statistics_requested)
      HYPREDRV_LOG_COMMF(1, comm, "dsuperlu", -1, "%s", report);
   else if (!rank)
   {
      printf("[SuperLU_DIST] %s\n", report);
      fflush(stdout);
   }
}

static bool
DSuperLUValidateMatrix(MPI_Comm comm, const DSuperLU_args *args,
                       const DirectMatrix *matrix)
{
   uint64_t local_nnz = (uint64_t)matrix->nnz, global_nnz = 0;
   MPI_Allreduce(&local_nnz, &global_nnz, 1, MPI_UINT64_T, MPI_SUM, comm);
   /* pdgssvx gathers the global matrix with int MPI counts and displacements,
    * except under parallel symbolic factorization without a row permutation.
    * Only then does a 64-bit int_t raise the global nonzero limit. Dimensions
    * and local counts pass through int arguments in every configuration. The
    * partition checks of DirectSetup bound the dimensions by n. */
   bool gathered = !args->parallel_symbolic ||
                   !DSuperLUProvided(args, "row_permutation") ||
                   args->row_permutation != ROW_NONE;
   uint64_t nnz_maximum = (gathered || sizeof(int_t) == sizeof(int))
                             ? (uint64_t)INT_MAX
                             : (uint64_t)INT64_MAX;
   if (matrix->n >= INT_MAX || global_nnz > nnz_maximum || matrix->nnz > INT_MAX ||
       matrix->nnz > SIZE_MAX / sizeof(int_t) || matrix->nnz > SIZE_MAX / sizeof(double))
      return DSuperLUInvalid("matrix exceeds the supported index/count range");
   return true;
}

static bool
DSuperLUInitialize(DSuperLUState *state, MPI_Comm comm, const DSuperLU_args *args,
                   int nprow, int npcol, int_t n, bool device)
{
   DSuperLUOptions(state, args, device);
#ifdef GPU_ACC
   /* The GPU triangular solve (SUPERLU_ACC_SOLVE) keeps device solve buffers
    * that pdgssvx releases alongside its own solve finalization. This adapter
    * finalizes the solve itself, so the triangular solve stays on the host. */
   bool valid = !get_acc_solve();
   if (!valid)
      DSuperLUInvalid("SUPERLU_ACC_SOLVE is unsupported; the triangular solve "
                      "runs on the host");
   if (!hypredrv_CommAllOk(comm, valid)) return false;
   if (device || get_acc_offload(&state->options))
      HYPREDRV_LOG_COMMF(1, comm, "dsuperlu", -1, "GPU offload factorization=%d%s",
                         get_acc_offload(&state->options),
                         (getenv("SUPERLU_ACC_OFFLOAD"))
                            ? " (SUPERLU_ACC_OFFLOAD overrides the execution policy)"
                            : "");
#else
   if (device)
      HYPREDRV_LOG_COMMF(1, comm, "dsuperlu", -1,
                         "GPU offload unavailable: SuperLU_DIST was built without "
                         "CUDA or HIP; factoring on the host");
#endif
   int  maxsup = sp_ienv_dist(3, &state->options);
   int  relax  = sp_ienv_dist(2, &state->options);
   bool supernodes_ok =
      maxsup > 0 && maxsup <= MAX_SUPER_SIZE && relax > 0 && relax <= maxsup;
   if (!supernodes_ok)
      DSuperLUInvalid("effective supernode settings are outside supported limits");
   if (!hypredrv_CommAllOk(comm, supernodes_ok)) return false;
   superlu_gridinit(comm, nprow, npcol, &state->grid);
   state->n = n;
   dScalePermstructInit(state->n, state->n, &state->scale);
   dLUstructInit(state->n, &state->lu);
   /* The vendor initializer leaves these child structures uninitialized. */
   memset(state->lu.Glu_persist, 0, sizeof(*state->lu.Glu_persist));
   memset(state->lu.Llu, 0, sizeof(*state->lu.Llu));
   PStatInit(&state->statistics);
   state->initialized = true;
   HYPREDRV_LOG_COMMF(1, comm, "dsuperlu", -1,
                      "2D grid=%dx%d, effective relaxed_supernode_size=%d "
                      "max_supernode_size=%d num_lookaheads=%d",
                      nprow, npcol, relax, maxsup, state->options.num_lookaheads);
   return true;
}

static bool
DSuperLUSetMatrix(DSuperLUState *state, MPI_Comm comm, const DirectMatrix *matrix,
                  DirectAction action)
{
   int_t  *rowptr = SUPERLU_MALLOC(((size_t)matrix->rows + 1) * sizeof(*rowptr));
   size_t  count  = (matrix->nnz) ? matrix->nnz : 1;
   int_t  *colind = SUPERLU_MALLOC(count * sizeof(*colind));
   double *values = SUPERLU_MALLOC(count * sizeof(*values));
   bool    valid  = rowptr && colind && values;
   if (!valid) hypredrv_AllocationFailure("SuperLU_DIST matrix arrays");
   if (!hypredrv_CommAllOk(comm, valid))
   {
      SUPERLU_FREE(rowptr);
      SUPERLU_FREE(colind);
      SUPERLU_FREE(values);
      return false;
   }
   for (HYPRE_Int i = 0; i <= matrix->rows; i++) rowptr[i] = (int_t)matrix->rowptr[i];
   for (size_t i = 0; i < matrix->nnz; i++)
   {
      colind[i] = (int_t)matrix->colind[i];
      values[i] = matrix->values[i];
   }
   DSuperLUReleaseMatrix(state);
   if (action == DIRECT_ORDERING && state->factors_allocated)
   {
      dDestroy_LU(state->n, &state->grid, &state->lu);
      memset(state->lu.Glu_persist, 0, sizeof(*state->lu.Glu_persist));
      memset(state->lu.Llu, 0, sizeof(*state->lu.Llu));
      state->factors_allocated = false;
   }
   if (action == DIRECT_SYMBOLIC)
   {
      dZeroLblocks(state->grid.iam, state->n, &state->grid, &state->lu);
      dZeroUblocks(state->grid.iam, state->n, &state->grid, &state->lu);
   }
   dCreate_CompRowLoc_Matrix_dist(&state->matrix, state->n, state->n, (int_t)matrix->nnz,
                                  (int_t)matrix->rows, (int_t)matrix->first, values,
                                  colind, rowptr, SLU_NR_loc, SLU_D, SLU_GE);
   return true;
}

/* Factor (nrhs == 0) or solve in place; every rank reports the same status. */
static bool
DSuperLURun(DSuperLUState *state, MPI_Comm comm, fact_t fact, double *rhs, int nrhs,
            const char *phase, const char *what)
{
   double backward_error = 0.0;
   int    info           = 0;
   state->options.Fact   = fact;
   PStatClear(&state->statistics);
   pdgssvx(&state->options, &state->matrix, &state->scale, rhs,
           state->rows ? state->rows : 1, nrhs, &state->grid, &state->lu, &state->solve,
           &backward_error, &state->statistics, &info);
   DSuperLUStatistics(state, comm, phase);
   return DSuperLUStatus(comm, what, info, state->n);
}

static bool
DSuperLUSetup(void **state_ptr, MPI_Comm comm, const void *options,
              const DirectMatrix *matrix, DirectAction action, bool device)
{
   const DSuperLU_args *args  = options;
   int                  nprow = 0, npcol = 0;
   bool                 valid = DSuperLUGrid(comm, args, &nprow, &npcol);
   /* The vendor HWPM warns about other grids but still hands them to CombBLAS,
    * which aborts the job on a non-square communicator. */
   if (valid && DSuperLUProvided(args, "row_permutation") &&
       args->row_permutation == ROW_HWPM && nprow != npcol)
      valid = DSuperLUInvalid("row_permutation: hwpm requires a square process grid");
   valid = DSuperLUValidateMatrix(comm, args, matrix) && valid;
   if (!hypredrv_CommAllOk(comm, valid)) return false;
   if (action == DIRECT_FRESH) DSuperLUDestroy(state_ptr);
   DSuperLUState *state = *state_ptr;
   if (!state)
   {
      state      = hypredrv_Calloc(1, sizeof(*state), "SuperLU_DIST state");
      *state_ptr = state;
      if (!hypredrv_CommAllOk(comm, state != NULL)) return false;
      if (!DSuperLUInitialize(state, comm, args, nprow, npcol, (int_t)matrix->n, device))
         return false;
   }
   if (!DSuperLUSetMatrix(state, comm, matrix, action)) return false;
   state->rows      = (int)matrix->rows;
   double dummy_rhs = 0.0;
   bool   ok        = DSuperLURun(state, comm,
                         action == DIRECT_ORDERING   ? SamePattern
                                  : action == DIRECT_SYMBOLIC ? SamePattern_SameRowPerm
                                                              : DOFACT,
                                  &dummy_rhs, 0, "setup", "factorization");
   /* Numeric failures retain distributed factors for cleanup. Symbolic memory
    * failures can return before those structures have been allocated. */
   state->factors_allocated = state->lu.Llu->ToSendR != NULL;
   return ok;
}

static bool
DSuperLUSolve(void *native, MPI_Comm comm, const double *rhs, double *solution)
{
   DSuperLUState *state = native;
   memcpy(solution, rhs, (size_t)state->rows * sizeof(*solution));
   return DSuperLURun(state, comm, FACTORED, solution, 1, "apply", "solve");
}

const DirectBackend hypredrv_DSuperLUBackend = {.name      = "SuperLU_DIST",
                                                .available = true,
                                                .enable_option =
                                                   "HYPREDRV_ENABLE_DSUPERLU",
                                                .setup   = DSuperLUSetup,
                                                .solve   = DSuperLUSolve,
                                                .destroy = DSuperLUDestroy};

#else

const DirectBackend hypredrv_DSuperLUBackend = {.name      = "SuperLU_DIST",
                                                .available = false,
                                                .enable_option =
                                                   "HYPREDRV_ENABLE_DSUPERLU"};

#endif
