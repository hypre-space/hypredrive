/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/direct.h"

#include <fenv.h>
#include "_hypre_parcsr_mv.h"
#include "internal/stats.h"
#include "logging.h"

typedef struct
{
   const DirectBackend *backend;
   void                *args;
   DirectReuse          reuse;
   MPI_Comm             comm;
   void                *native;
   DirectMatrix         key;
   double              *rhs, *solution;
   unsigned long        analyses, factorizations, applies, hits, fallbacks;
   bool                 factors_valid, ready;
} DirectContext;

bool
hypredrv_DirectCollectiveOK(MPI_Comm comm, bool local_ok)
{
   int local = local_ok, global = 0;
   return MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm) == MPI_SUCCESS &&
          global;
}

StrIntMapArray
hypredrv_DirectReuseValues(bool allow_ordering)
{
   static StrIntMap values[] = {{"none", DIRECT_REUSE_NONE},
                                {"symbolic", DIRECT_REUSE_SYMBOLIC},
                                {"factors", DIRECT_REUSE_FACTORS},
                                {"ordering", DIRECT_REUSE_ORDERING}};
   StrIntMapArray   map      = STR_INT_MAP_ARRAY_CREATE(values);
   if (!allow_ordering) map.size--;
   return map;
}

bool
hypredrv_DirectParseCommon(DirectOptions *options, YAMLnode *node, bool allow_ordering)
{
   if (!node->children && !strcmp(node->key, "reuse"))
   {
      int reuse;
      node->avail_vals = hypredrv_DirectReuseValues(allow_ordering);
      if (hypredrv_StrIntMapArrayLookup(node->avail_vals, node->val, &reuse))
      {
         options->reuse = (DirectReuse)reuse;
         YAML_NODE_SET_VALID(node);
         return true;
      }
   }
   else if (!node->children && !strcmp(node->key, "relative_tol"))
   {
      HYPRE_Real tol;
      if (hypredrv_ParseReal(node->val, sizeof(tol), &tol) && tol >= 0.0 && tol < 1.0)
      {
         options->relative_tol = tol;
         YAML_NODE_SET_VALID(node);
         return true;
      }
   }
   node->valid = YAML_NODE_INVALID_VAL;
   hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
   hypredrv_ErrorMsgAdd("Invalid direct solver %s: '%s'", node->key, node->val);
   return false;
}

/* Native factorization may encounter a zero pivot before returning its status.
 * Preserve the caller's floating-point environment around native operations. */
static bool
DirectHoldExceptions(MPI_Comm comm, fenv_t *env)
{
   bool held = feholdexcept(env) == 0;
   if (hypredrv_DirectCollectiveOK(comm, held)) return true;
   if (held) fesetenv(env);
   hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
   hypredrv_ErrorMsgAdd(
      "Could not save the floating-point environment for a direct solve");
   return false;
}

void
hypredrv_DirectCreate(const DirectBackend *backend, const DirectOptions *options,
                      const void *args, size_t size, HYPRE_Solver *solver)
{
   *solver = NULL;
   if (!backend->available)
   {
      hypredrv_ErrorCodeSet(ERROR_MISSING_LIB);
      hypredrv_ErrorMsgAdd("%s requires a build with %s=ON", backend->name,
                           backend->enable_option);
      return;
   }
#if defined(HYPRE_COMPLEX) || defined(HYPRE_SINGLE) || defined(HYPRE_LONG_DOUBLE)
   hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
   hypredrv_ErrorMsgAdd("%s requires real, double-precision hypre", backend->name);
   return;
#endif
   DirectContext *ctx = hypredrv_Calloc(1, sizeof(*ctx), "direct solver context");
   if (!ctx) return;
   ctx->args = hypredrv_Malloc(size, "direct solver options");
   if (!ctx->args)
   {
      free(ctx);
      return;
   }
   memcpy(ctx->args, args, size);
   ctx->backend = backend;
   ctx->reuse   = options->reuse;
   ctx->comm    = MPI_COMM_NULL;
   *solver      = (HYPRE_Solver)ctx;
}

static void
DirectMatrixFree(DirectMatrix *matrix)
{
   free(matrix->rowptr);
   free(matrix->colind);
   free(matrix->values);
   *matrix = (DirectMatrix){0};
}

static void
DirectReset(DirectContext *ctx)
{
   if (ctx->native) ctx->backend->destroy(&ctx->native);
   if (ctx->comm != MPI_COMM_NULL) MPI_Comm_free(&ctx->comm);
   DirectMatrixFree(&ctx->key);
   free(ctx->rhs);
   free(ctx->solution);
   ctx->rhs = ctx->solution = NULL;
   ctx->factors_valid = ctx->ready = false;
}

HYPRE_Int
hypredrv_DirectDestroy(HYPRE_Solver solver)
{
   DirectContext *ctx = (DirectContext *)solver;
   if (ctx)
   {
      DirectReset(ctx);
      free(ctx->args);
      free(ctx);
   }
   return 0;
}

bool
hypredrv_DirectRelease(HYPRE_Solver solver)
{
   DirectContext *ctx = (DirectContext *)solver;
   ctx->ready         = false;
   return ctx->reuse != DIRECT_REUSE_NONE;
}

static bool
DirectCongruent(MPI_Comm a, MPI_Comm b)
{
   int comparison;
   return MPI_Comm_compare(a, b, &comparison) == MPI_SUCCESS &&
          (comparison == MPI_IDENT || comparison == MPI_CONGRUENT);
}

static bool
DirectLayout(hypre_ParCSRMatrix *A, DirectMatrix *matrix)
{
   const HYPRE_BigInt *row  = hypre_ParCSRMatrixRowStarts(A);
   const HYPRE_BigInt *col  = hypre_ParCSRMatrixColStarts(A);
   hypre_CSRMatrix    *diag = hypre_ParCSRMatrixDiag(A);
   matrix->n                = hypre_ParCSRMatrixGlobalNumRows(A);
   if (!diag || matrix->n <= 0 || matrix->n != hypre_ParCSRMatrixGlobalNumCols(A) ||
       row[0] < 0 || row[0] > row[1] || row[1] > matrix->n || row[0] != col[0] ||
       row[1] != col[1] || row[1] - row[0] != hypre_CSRMatrixNumRows(diag) ||
       row[1] - row[0] != hypre_CSRMatrixNumCols(diag))
      return false;
   matrix->first = row[0];
   matrix->rows  = hypre_CSRMatrixNumRows(diag);
   return true;
}

static bool
DirectCheckPartition(MPI_Comm comm, const DirectMatrix *matrix)
{
   int count;
   MPI_Comm_size(comm, &count);
   HYPRE_BigInt *parts =
      hypredrv_Calloc((size_t)count, 3 * sizeof(*parts), "direct solver partition");
   if (!hypredrv_DirectCollectiveOK(comm, parts != NULL))
   {
      free(parts);
      return false;
   }
   HYPRE_BigInt local[] = {matrix->first, matrix->first + matrix->rows, matrix->n};
   bool valid = MPI_Allgather(local, 3, HYPRE_MPI_BIG_INT, parts, 3, HYPRE_MPI_BIG_INT,
                              comm) == MPI_SUCCESS;
   HYPRE_BigInt end = 0;
   for (int rank = 0; valid && rank < count; rank++)
   {
      const HYPRE_BigInt *part = parts + 3 * (size_t)rank;
      valid                    = part[0] == end && part[2] == matrix->n;
      end                      = part[1];
   }
   free(parts);
   return valid && end == matrix->n;
}

static bool
DirectValidCSR(hypre_CSRMatrix *block, HYPRE_Int rows)
{
   if (!block || hypre_CSRMatrixNumRows(block) != rows ||
       hypre_CSRMatrixNumCols(block) < 0)
      return false;
   HYPRE_Int        nnz = hypre_CSRMatrixNumNonzeros(block);
   const HYPRE_Int *ptr = hypre_CSRMatrixI(block);
   if (!rows && !nnz && !ptr) return true;
   return nnz >= 0 && ptr && ptr[0] == 0 && ptr[rows] == nnz &&
          (!nnz || (hypre_CSRMatrixJ(block) && hypre_CSRMatrixData(block)));
}

static int
DirectCompareIndex(const void *left, const void *right)
{
   HYPRE_BigInt a = *(const HYPRE_BigInt *)left, b = *(const HYPRE_BigInt *)right;
   return (a > b) - (a < b);
}

/* Off-diagonal indices may be stored in any order. Verify the map's IDs are
 * distinct so a marker indexed by the local column can detect duplicate
 * entries across the entire row. */
static bool
DirectValidOffdMap(const DirectMatrix *matrix, const HYPRE_BigInt *map, size_t count)
{
   if (count && !map) return false;
   bool increasing = true;
   for (size_t i = 0; i < count; i++)
   {
      if (map[i] < 0 || map[i] >= matrix->n ||
          (map[i] >= matrix->first && map[i] < matrix->first + matrix->rows))
         return false;
      if (i && map[i] <= map[i - 1]) increasing = false;
   }
   if (increasing) return true;
   HYPRE_BigInt *sorted = hypredrv_Calloc(count, sizeof(*sorted), "direct column map");
   if (!sorted) return false;
   memcpy(sorted, map, count * sizeof(*sorted));
   qsort(sorted, count, sizeof(*sorted), DirectCompareIndex);
   bool distinct = true;
   for (size_t i = 1; i < count; i++) distinct &= sorted[i] != sorted[i - 1];
   free(sorted);
   return distinct;
}

static bool
DirectPack(hypre_ParCSRMatrix *A, DirectMatrix *out)
{
   hypre_CSRMatrix    *blocks[] = {hypre_ParCSRMatrixDiag(A), hypre_ParCSRMatrixOffd(A)};
   const HYPRE_BigInt *map      = hypre_ParCSRMatrixColMapOffd(A);
   if (!DirectValidCSR(blocks[0], out->rows) || !DirectValidCSR(blocks[1], out->rows))
      return false;
   size_t rows      = (size_t)out->rows;
   size_t offd_cols = (size_t)hypre_CSRMatrixNumCols(blocks[1]);
   size_t diag_nnz  = (size_t)hypre_CSRMatrixNumNonzeros(blocks[0]);
   size_t offd_nnz  = (size_t)hypre_CSRMatrixNumNonzeros(blocks[1]);
   if (offd_cols > SIZE_MAX - rows || offd_nnz > SIZE_MAX - diag_nnz ||
       !DirectValidOffdMap(out, map, offd_cols))
      return false;

   out->nnz    = diag_nnz + offd_nnz;
   out->rowptr = hypredrv_Calloc(rows + 1, sizeof(*out->rowptr), "direct row pointers");
   out->colind = hypredrv_Calloc(out->nnz, sizeof(*out->colind), "direct columns");
   out->values = hypredrv_Calloc(out->nnz, sizeof(*out->values), "direct values");
   size_t *marker =
      hypredrv_Calloc(rows + offd_cols, sizeof(*marker), "direct row markers");
   bool valid = out->rowptr && out->colind && out->values && marker;

   size_t next = 0;
   for (size_t row = 0; valid && row < rows; row++)
   {
      for (size_t block = 0; valid && block < 2; block++)
      {
         hypre_CSRMatrix     *csr    = blocks[block];
         const HYPRE_Int     *ptr    = hypre_CSRMatrixI(csr);
         const HYPRE_Int     *col    = hypre_CSRMatrixJ(csr);
         const HYPRE_Complex *values = hypre_CSRMatrixData(csr);
         HYPRE_Int            start = ptr[row], end = ptr[row + 1];
         if (start < 0 || end < start || end > hypre_CSRMatrixNumNonzeros(csr))
         {
            valid = false;
            break;
         }
         for (HYPRE_Int k = start; k < end; k++)
         {
            HYPRE_Int j = col[k];
            if (j < 0 || j >= hypre_CSRMatrixNumCols(csr) || next >= out->nnz ||
                !hypredrv_DoubleIsFinite((double)values[k]))
            {
               valid = false;
               break;
            }
            size_t index = (size_t)j + (block ? rows : 0);
            if (marker[index] == row + 1)
            {
               valid = false;
               break;
            }
            marker[index]       = row + 1;
            out->colind[next]   = block ? map[j] : out->first + j;
            out->values[next++] = (double)values[k];
         }
      }
      out->rowptr[row + 1] = next;
   }
   free(marker);
   return valid && next == out->nnz;
}

static DirectAction
DirectChooseAction(DirectContext *ctx, const DirectMatrix *candidate, const char **reason)
{
   if (ctx->reuse == DIRECT_REUSE_NONE || !ctx->factors_valid) return DIRECT_FRESH;

   const DirectMatrix *key = &ctx->key;
   bool                same_graph =
      candidate->n == key->n && candidate->first == key->first &&
      candidate->rows == key->rows && candidate->nnz == key->nnz &&
      !memcmp(candidate->rowptr, key->rowptr,
              ((size_t)key->rows + 1) * sizeof(*key->rowptr)) &&
      !memcmp(candidate->colind, key->colind, key->nnz * sizeof(*key->colind));
   if (!hypredrv_DirectCollectiveOK(ctx->comm, same_graph))
   {
      *reason = "graph changed";
      return DIRECT_FRESH;
   }
   bool refresh = ctx->backend->refresh && ctx->backend->refresh(ctx->native);
   if (!hypredrv_DirectCollectiveOK(ctx->comm, !refresh))
   {
      *reason = "analysis settings changed";
      return DIRECT_FRESH;
   }
   if (ctx->reuse == DIRECT_REUSE_ORDERING) return DIRECT_ORDERING;
   if (ctx->reuse == DIRECT_REUSE_FACTORS)
   {
      bool same_values =
         !memcmp(candidate->values, key->values, key->nnz * sizeof(*key->values));
      if (hypredrv_DirectCollectiveOK(ctx->comm, same_values)) return DIRECT_KEEP;
      *reason = "values changed";
   }
   return DIRECT_SYMBOLIC;
}

static void
DirectLog(DirectContext *ctx, const char *phase, const char *reason, double seconds)
{
   if (!hypredrv_DirectCollectiveOK(ctx->comm, hypredrv_LogEnabled(2))) return;
   double maximum = 0.0;
   MPI_Reduce(&seconds, &maximum, 1, MPI_DOUBLE, MPI_MAX, 0, ctx->comm);
   HYPREDRV_LOG_COMMF(2, ctx->comm, NULL, 0,
                      "%s %s%s%s: %.6g s, analyses=%lu factorizations=%lu "
                      "applies=%lu reuse_hits=%lu fallbacks=%lu",
                      ctx->backend->name, phase, reason ? ", " : "", reason ? reason : "",
                      maximum, ctx->analyses, ctx->factorizations, ctx->applies,
                      ctx->hits, ctx->fallbacks);
}

HYPRE_Int
hypredrv_DirectSetup(HYPRE_Solver solver, HYPRE_ParCSRMatrix matrix, HYPRE_ParVector b,
                     HYPRE_ParVector x)
{
   (void)b;
   (void)x;
   DirectContext *ctx = (DirectContext *)solver;
   ctx->ready         = false;
   if (!matrix)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("%s setup requires an assembled ParCSR matrix",
                           ctx->backend->name);
      return -1;
   }
   double              start     = MPI_Wtime();
   hypre_ParCSRMatrix *A         = (hypre_ParCSRMatrix *)matrix;
   MPI_Comm            comm      = hypre_ParCSRMatrixComm(A);
   DirectMatrix        packed    = {0};
   const char         *reason    = NULL;
   bool                layout_ok = DirectLayout(A, &packed);
   if (!hypredrv_DirectCollectiveOK(comm, layout_ok) ||
       !DirectCheckPartition(comm, &packed))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("%s requires a nonempty square matrix with contiguous, "
                           "matching row and column ownership",
                           ctx->backend->name);
      goto fail;
   }
   bool same_comm = ctx->comm != MPI_COMM_NULL && DirectCongruent(ctx->comm, comm);
   if (!hypredrv_DirectCollectiveOK(comm, same_comm))
   {
      if (ctx->comm != MPI_COMM_NULL) reason = "communicator changed";
      DirectReset(ctx);
      if (!hypredrv_DirectCollectiveOK(comm,
                                       MPI_Comm_dup(comm, &ctx->comm) == MPI_SUCCESS))
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
         hypredrv_ErrorMsgAdd("%s could not duplicate the matrix communicator",
                              ctx->backend->name);
         goto fail;
      }
   }

   double              conversion_start = MPI_Wtime();
   hypre_ParCSRMatrix *host             = NULL;
#ifdef HYPRE_USING_GPU
   if (hypre_ParCSRMatrixMemoryLocation(A) != HYPRE_MEMORY_HOST)
   {
      host = hypre_ParCSRMatrixClone_v2(A, 1, HYPRE_MEMORY_HOST);
      A    = host;
   }
#endif
   HYPREDRV_ANNOTATE_REGION_BEGIN("%s pack", ctx->backend->name);
   bool packed_ok = A && DirectPack(A, &packed);
   HYPREDRV_ANNOTATE_REGION_END("%s pack", ctx->backend->name);
   if (host) hypre_ParCSRMatrixDestroy(host);
   hypredrv_HypreConsumeErrors(comm);
   if (!hypredrv_DirectCollectiveOK(comm, packed_ok && !hypredrv_ErrorCodeActive()))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd(
         "%s setup could not pack the ParCSR matrix: check row pointers, "
         "column bounds, duplicate entries, and finite values",
         ctx->backend->name);
      goto fail;
   }

   DirectLog(ctx, "matrix conversion", NULL, MPI_Wtime() - conversion_start);

   static const char *actions[] = {"fresh analysis and factorization", "ordering reuse",
                                   "symbolic reuse", "factor reuse"};
   DirectAction       action    = DirectChooseAction(ctx, &packed, &reason);
   if (reason) ctx->fallbacks++;
   if (action != DIRECT_FRESH) ctx->hits++;
   if (action != DIRECT_KEEP)
   {
      ctx->factors_valid = false;
      if (!ctx->rhs || ctx->key.rows != packed.rows)
      {
         free(ctx->rhs);
         free(ctx->solution);
         ctx->rhs = hypredrv_Calloc((size_t)packed.rows, sizeof(*ctx->rhs), "direct RHS");
         ctx->solution = hypredrv_Calloc((size_t)packed.rows, sizeof(*ctx->solution),
                                         "direct solution");
      }
      if (!hypredrv_DirectCollectiveOK(comm, ctx->rhs && ctx->solution)) goto fail;
      fenv_t env;
      if (!DirectHoldExceptions(ctx->comm, &env)) goto fail;
      HYPREDRV_ANNOTATE_REGION_BEGIN("%s %s", ctx->backend->name, actions[action]);
      bool native_ok =
         ctx->backend->setup(&ctx->native, ctx->comm, ctx->args, &packed, action);
      HYPREDRV_ANNOTATE_REGION_END("%s %s", ctx->backend->name, actions[action]);
      fesetenv(&env);
      if (!hypredrv_DirectCollectiveOK(comm, native_ok)) goto fail;
      if (action == DIRECT_FRESH) ctx->analyses++;
      ctx->factorizations++;
      DirectMatrixFree(&ctx->key);
      ctx->key = packed;
      packed   = (DirectMatrix){0};
      if (ctx->reuse != DIRECT_REUSE_FACTORS)
      {
         free(ctx->key.values);
         ctx->key.values = NULL;
      }
      if (ctx->reuse == DIRECT_REUSE_NONE)
      {
         free(ctx->key.rowptr);
         free(ctx->key.colind);
         ctx->key.rowptr = NULL;
         ctx->key.colind = NULL;
      }
   }
   DirectMatrixFree(&packed);
   ctx->factors_valid = ctx->ready = true;
   DirectLog(ctx, actions[action], reason, MPI_Wtime() - start);
   return 0;

fail:
   DirectMatrixFree(&packed);
   DirectReset(ctx);
   if (!hypredrv_ErrorCodeActive()) hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
   return -1;
}

static hypre_Vector *
DirectLocalVector(MPI_Comm comm, const DirectMatrix *matrix, HYPRE_ParVector vector)
{
   hypre_ParVector *par = (hypre_ParVector *)vector;
   if (!par || !DirectCongruent(comm, hypre_ParVectorComm(par)) ||
       hypre_ParVectorGlobalSize(par) != matrix->n ||
       hypre_ParVectorFirstIndex(par) != matrix->first)
      return NULL;
   hypre_Vector *local = hypre_ParVectorLocalVector(par);
   if (!local || hypre_VectorNumVectors(local) != 1 ||
       hypre_VectorSize(local) != matrix->rows ||
       (matrix->rows && !hypre_VectorData(local)))
      return NULL;
   return local;
}

bool
hypredrv_DirectValidateApply(HYPRE_Solver solver, MPI_Comm comm,
                             HYPRE_ParCSRMatrix matrix, HYPRE_ParVector b,
                             HYPRE_ParVector x)
{
   DirectContext      *ctx = (DirectContext *)solver;
   hypre_ParCSRMatrix *A   = (hypre_ParCSRMatrix *)matrix;
   if (!hypredrv_DirectCollectiveOK(comm, ctx->ready))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("%s apply requires a successful setup", ctx->backend->name);
      return false;
   }
   DirectMatrix layout = {0};
   bool matrix_ok      = A && DirectCongruent(ctx->comm, hypre_ParCSRMatrixComm(A)) &&
                         DirectLayout(A, &layout) && layout.n == ctx->key.n &&
                         layout.first == ctx->key.first && layout.rows == ctx->key.rows;
   hypre_Vector *rhs   = DirectLocalVector(comm, &ctx->key, b);
   hypre_Vector *solution = DirectLocalVector(comm, &ctx->key, x);
   bool          valid    = matrix_ok && rhs && solution && b != x;
   if (valid && ctx->key.rows)
   {
      uintptr_t rb    = (uintptr_t)hypre_VectorData(rhs);
      uintptr_t xb    = (uintptr_t)hypre_VectorData(solution);
      size_t    bytes = (size_t)ctx->key.rows * sizeof(double);
      valid           = (rb < xb ? xb - rb : rb - xb) >= bytes;
   }
   if (!hypredrv_DirectCollectiveOK(comm, valid))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("%s apply requires distinct single vectors matching the "
                           "setup matrix partition and communicator",
                           ctx->backend->name);
      return false;
   }
   return true;
}

HYPRE_Int
hypredrv_DirectSolve(HYPRE_Solver solver, HYPRE_ParCSRMatrix matrix, HYPRE_ParVector b,
                     HYPRE_ParVector x)
{
   DirectContext      *ctx  = (DirectContext *)solver;
   hypre_ParCSRMatrix *A    = (hypre_ParCSRMatrix *)matrix;
   MPI_Comm            comm = A ? hypre_ParCSRMatrixComm(A) : ctx->comm;
   if (comm == MPI_COMM_NULL)
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
      hypredrv_ErrorMsgAdd("%s apply requires a successful setup", ctx->backend->name);
      return -1;
   }
   if (!hypredrv_DirectValidateApply(solver, comm, matrix, b, x)) return -1;
   double        start    = MPI_Wtime();
   hypre_Vector *rhs      = hypre_ParVectorLocalVector((hypre_ParVector *)b);
   hypre_Vector *solution = hypre_ParVectorLocalVector((hypre_ParVector *)x);
   size_t        rows     = (size_t)ctx->key.rows;
   if (rows)
   {
      hypre_TMemcpy(ctx->rhs, hypre_VectorData(rhs), double, rows, HYPRE_MEMORY_HOST,
                    hypre_VectorMemoryLocation(rhs));
   }
   bool finite = true;
   for (size_t i = 0; i < rows; i++) finite &= hypredrv_DoubleIsFinite(ctx->rhs[i]) != 0;
   hypredrv_HypreConsumeErrors(comm);
   if (!hypredrv_DirectCollectiveOK(comm, finite && !hypredrv_ErrorCodeActive()))
   {
      hypredrv_ErrorCodeSet(ERROR_INVALID_VAL);
      hypredrv_ErrorMsgAdd("%s apply requires finite RHS values", ctx->backend->name);
      return -1;
   }
   fenv_t env;
   if (!DirectHoldExceptions(ctx->comm, &env)) return -1;
   HYPREDRV_ANNOTATE_REGION_BEGIN("%s solve", ctx->backend->name);
   bool solved = ctx->backend->solve(ctx->native, ctx->comm, ctx->rhs, ctx->solution);
   HYPREDRV_ANNOTATE_REGION_END("%s solve", ctx->backend->name);
   fesetenv(&env);
   if (solved)
   {
      for (size_t i = 0; i < rows; i++)
         solved &= hypredrv_DoubleIsFinite(ctx->solution[i]) != 0;
   }
   if (!hypredrv_DirectCollectiveOK(comm, solved))
   {
      if (!hypredrv_ErrorCodeActive())
      {
         hypredrv_ErrorCodeSet(ERROR_INVALID_SOLVER);
         hypredrv_ErrorMsgAdd("%s solve failed or produced nonfinite values",
                              ctx->backend->name);
      }
      DirectReset(ctx);
      return -1;
   }
   if (rows)
   {
      hypre_TMemcpy(hypre_VectorData(solution), ctx->solution, double, rows,
                    hypre_VectorMemoryLocation(solution), HYPRE_MEMORY_HOST);
   }
   ctx->applies++;
   DirectLog(ctx, "apply", NULL, MPI_Wtime() - start);
   return 0;
}
