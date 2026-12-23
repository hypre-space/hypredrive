/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "_hypre_IJ_mv.h"
#include "_hypre_parcsr_mv.h"

#undef PACKAGE_NAME
#undef PACKAGE_BUGREPORT
#undef PACKAGE_STRING
#undef PACKAGE_TARNAME
#undef PACKAGE_URL
#undef PACKAGE_VERSION

#include <limits.h>
#include <math.h>
#include "internal/eigspec.h"
#include "internal/error.h"
#include "internal/gen_macros.h"
#include "internal/linsys.h"
#include "internal/stats.h"
#include "internal/utils.h"
#include "logging.h"
#include "object.h"

#define EigSpec_FIELDS(_X, _s)                    \
   _X(_s, enable, FIELD_INT, FIELD_ONOFF)         \
   _X(_s, vectors, FIELD_INT, FIELD_ONOFF)        \
   _X(_s, hermitian, FIELD_INT, FIELD_ONOFF)      \
   _X(_s, preconditioned, FIELD_INT, FIELD_ONOFF) \
   _X(_s, output_prefix, FIELD_STRING, .s = "eig")

FIELD_SCHEMA(EigSpec, EigSpec_args)

#ifdef HYPREDRV_ENABLE_EIGSPEC

extern void dgeev_(char *jobvl, char *jobvr, int *n, double *a, int *lda, double *wr,
                   double *wi, double *vl, int *ldvl, double *vr, int *ldvr, double *work,
                   int *lwork, int *info);
extern void dsyev_(char *jobz, char *uplo, int *n, double *a, int *lda, double *w,
                   double *work, int *lwork, int *info);

typedef struct
{
   const EigSpec_args *eargs;
   MPI_Comm            comm;
   HYPRE_IJMatrix      mat_A;
   hypre_ParCSRMatrix *par_A;
   double             *A_cm;
   HYPRE_BigInt        ilower, iupper, jlower, jupper;
   int                 myid, n, local_rows, local_cols;
} EigSpecContext;

static uint32_t
EigSpecCloseOutput(FILE *fp, const char *path)
{
   bool ok = (bool)(!ferror(fp));
   ok      = (bool)(fclose(fp) == 0 && ok);
   return ok ? ERROR_NONE
             : hypredrv_ErrorFail(ERROR_UNKNOWN, "Could not write '%s'", path);
}

static uint32_t
EigSpecMatrixValidate(EigSpecContext *ctx)
{
   uint32_t status = ERROR_NONE;
   if (!ctx->mat_A)
   {
      status = hypredrv_ErrorFail(ERROR_FILE_NOT_FOUND,
                                  "Matrix not built yet for eigenspectrum computation");
   }
   else
   {
      HYPRE_BigInt nrows = 0, ncols = 0;
      ctx->par_A = (hypre_ParCSRMatrix *)hypredrv_IJMatrixParCSR(ctx->mat_A);
      if (!ctx->par_A ||
          HYPRE_ParCSRMatrixGetDims((HYPRE_ParCSRMatrix)ctx->par_A, &nrows, &ncols) ||
          HYPRE_IJMatrixGetLocalRange(ctx->mat_A, &ctx->ilower, &ctx->iupper,
                                      &ctx->jlower, &ctx->jupper))
      {
         status = hypredrv_ErrorFail(ERROR_HYPRE_INTERNAL,
                                     "Could not inspect the eigenspectrum matrix");
      }
      else if (nrows != ncols || nrows <= 0 || nrows > 20000)
      {
         status = hypredrv_ErrorFail(ERROR_OUT_OF_BOUNDS,
                                     "Eigenspectrum requires a square matrix with 1 to "
                                     "20000 rows: got %lld x %lld",
                                     (long long)nrows, (long long)ncols);
      }
      else if ((size_t)nrows > SIZE_MAX / sizeof(double) / (size_t)nrows)
      {
         status = hypredrv_ErrorFail(
            ERROR_INVALID_VAL, "Eigenspectrum dense allocation would overflow size_t");
      }
      else
      {
         ctx->n          = (int)nrows;
         ctx->local_rows = (int)(ctx->iupper - ctx->ilower + 1);
         ctx->local_cols = (int)(ctx->jupper - ctx->jlower + 1);
      }
   }
#ifdef HYPRE_COMPLEX
   status |= hypredrv_ErrorFail(
      ERROR_INVALID_VAL,
      "The dense LAPACK eigenspectrum requires real matrix coefficients");
#endif
   return hypredrv_CommStatusSync(ctx->comm, status, NULL);
}

static void
EigSpecCSRToDense(EigSpecContext *ctx, const hypre_CSRMatrix *seq_A)
{
   const HYPRE_Int     *di   = hypre_CSRMatrixI(seq_A);
   const HYPRE_Int     *dj   = hypre_CSRMatrixJ(seq_A);
   const HYPRE_Complex *vals = hypre_CSRMatrixData(seq_A);
   for (int i = 0; i < ctx->n; i++)
      for (HYPRE_Int e = di[i]; e < di[i + 1]; e++)
         ctx->A_cm[(size_t)i + ((size_t)dj[e] * (size_t)ctx->n)] =
            (double)hypre_creal(vals[e]);
}

static uint32_t
EigSpecGatherDense(EigSpecContext *ctx)
{
   hypre_ParCSRMatrix *host_A = NULL, *gather_A = ctx->par_A;
   uint32_t            status = ERROR_NONE;
#ifdef HYPRE_USING_GPU
   if (hypre_ParCSRMatrixMemoryLocation(ctx->par_A) != HYPRE_MEMORY_HOST)
   {
      host_A = gather_A = hypre_ParCSRMatrixClone_v2(ctx->par_A, 1, HYPRE_MEMORY_HOST);
      if (!host_A)
         status =
            hypredrv_AllocationFailure("Could not clone eigenspectrum matrix to host");
   }
#endif
   if ((status = hypredrv_CommStatusSync(ctx->comm, status, NULL)) != ERROR_NONE)
   {
      if (host_A) hypre_ParCSRMatrixDestroy(host_A);
      return status;
   }

   hypre_CSRMatrix *seq_A = hypre_ParCSRMatrixToCSRMatrixAll(gather_A);
   if (host_A) hypre_ParCSRMatrixDestroy(host_A);
   if ((!seq_A && ctx->local_rows > 0) ||
       (seq_A && hypre_CSRMatrixNumRows(seq_A) != ctx->n))
      status = hypredrv_ErrorFail(ERROR_HYPRE_INTERNAL,
                                  "Failed to gather the eigenspectrum matrix");
   ctx->A_cm = (double *)calloc((size_t)ctx->n * (size_t)ctx->n, sizeof(double));
   if (!ctx->A_cm)
      status |=
         hypredrv_AllocationFailure("Could not allocate eigenspectrum dense matrix");

   if ((status = hypredrv_CommStatusSync(ctx->comm, status, NULL)) != ERROR_NONE)
   {
      if (seq_A) hypre_CSRMatrixDestroy(seq_A);
      return status;
   }

   int gather_rank = seq_A ? ctx->myid : INT_MAX;
   MPI_Allreduce(MPI_IN_PLACE, &gather_rank, 1, MPI_INT, MPI_MIN, ctx->comm);
   if (gather_rank == INT_MAX)
   {
      if (seq_A) hypre_CSRMatrixDestroy(seq_A);
      return hypredrv_ErrorFail(ERROR_HYPRE_INTERNAL,
                                "No rank received the eigenspectrum matrix");
   }
   if (ctx->myid == gather_rank) EigSpecCSRToDense(ctx, seq_A);
   if (seq_A) hypre_CSRMatrixDestroy(seq_A);
   MPI_Bcast(ctx->A_cm, ctx->n * ctx->n, MPI_DOUBLE, gather_rank, ctx->comm);
   return ERROR_NONE;
}

/* Agree before moving on to the next vector's collective creation or assembly. */
static uint32_t
EigSpecCreateWorkVector(MPI_Comm comm, HYPRE_BigInt lower, HYPRE_BigInt upper,
                        HYPRE_MemoryLocation location, HYPRE_IJVector *vector)
{
   uint32_t status = ERROR_NONE;
   if (hypredrv_IJVectorCreateParCSR(comm, lower, upper, location, vector))
      status = hypredrv_ErrorFail(ERROR_HYPRE_INTERNAL,
                                  "Could not initialize eigenspectrum work vectors");
   return hypredrv_CommStatusSync(comm, status, NULL);
}

static uint32_t
EigSpecPreconOperatorBuild(hypredrv_t *hypredrv, EigSpecContext *ctx)
{
   const int      n       = ctx->n;
   double        *B_cm    = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
   size_t         vec_len = (size_t)ctx->local_rows + (size_t)ctx->local_cols;
   HYPRE_Complex *vbuf =
      (HYPRE_Complex *)hypredrv_Calloc(vec_len, sizeof(*vbuf), "eigenspectrum work");
   HYPRE_IJVector rhs = NULL, sol = NULL;
   uint32_t       status = ERROR_NONE;

   if (!B_cm || !vbuf)
      status = hypredrv_AllocationFailure(
         "Could not allocate preconditioned eigenspectrum buffers");
   if ((status = hypredrv_CommStatusSync(ctx->comm, status, NULL)) != ERROR_NONE)
      goto cleanup;

   HYPRE_MemoryLocation loc = hypre_ParCSRMatrixMemoryLocation(ctx->par_A);
   status = EigSpecCreateWorkVector(ctx->comm, ctx->ilower, ctx->iupper, loc, &rhs);
   if (status) goto cleanup;
   status = EigSpecCreateWorkVector(ctx->comm, ctx->jlower, ctx->jupper, loc, &sol);
   if (status) goto cleanup;

   HYPRE_Int ierr = HYPRE_IJVectorAssemble(rhs);
   ierr |= HYPRE_IJVectorAssemble(sol);
   hypre_ParVector *par_rhs =
      !ierr ? (hypre_ParVector *)hypredrv_IJVectorParVector(rhs) : NULL;
   hypre_ParVector *par_sol =
      !ierr ? (hypre_ParVector *)hypredrv_IJVectorParVector(sol) : NULL;
   if (ierr || !par_rhs || !par_sol)
      status = hypredrv_ErrorFail(ERROR_HYPRE_INTERNAL,
                                  "Could not assemble eigenspectrum work vectors");
   if ((status = hypredrv_CommStatusSync(ctx->comm, status, NULL)) != ERROR_NONE)
      goto cleanup;

   HYPRE_Complex *rhs_vals = vbuf;
   HYPRE_Complex *sol_vals = vbuf + ctx->local_rows;
   hypre_Vector  *loc_rhs  = hypre_ParVectorLocalVector(par_rhs);
   hypre_Vector  *loc_sol  = hypre_ParVectorLocalVector(par_sol);
   for (int col = 0; col < n; col++)
   {
      for (int row = 0; row < ctx->local_rows; row++)
         rhs_vals[row] =
            (HYPRE_Complex)
               ctx->A_cm[(size_t)ctx->ilower + (size_t)row + ((size_t)col * (size_t)n)];
      if (ctx->local_rows)
         hypre_TMemcpy(hypre_VectorData(loc_rhs), rhs_vals, HYPRE_Complex,
                       ctx->local_rows, hypre_VectorMemoryLocation(loc_rhs),
                       HYPRE_MEMORY_HOST);
      HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)par_sol, 0.0);
      status = hypredrv_CommStatusSync(
         ctx->comm,
         hypredrv_ObjectPreconApply(hypredrv, (HYPRE_Vector)rhs, (HYPRE_Vector)sol),
         NULL);
      if (status) goto cleanup;
      if (ctx->local_cols)
         hypre_TMemcpy(sol_vals, hypre_VectorData(loc_sol), HYPRE_Complex,
                       ctx->local_cols, HYPRE_MEMORY_HOST,
                       hypre_VectorMemoryLocation(loc_sol));
      for (int row = 0; row < ctx->local_cols; row++)
         B_cm[(size_t)ctx->jlower + (size_t)row + ((size_t)col * (size_t)n)] =
            (double)hypre_creal(sol_vals[row]);
   }
   MPI_Allreduce(MPI_IN_PLACE, B_cm, n * n, MPI_DOUBLE, MPI_SUM, ctx->comm);
   free(ctx->A_cm);
   ctx->A_cm = B_cm;
   B_cm      = NULL;

cleanup:
   if (rhs) HYPRE_IJVectorDestroy(rhs);
   if (sol) HYPRE_IJVectorDestroy(sol);
   free(vbuf);
   free(B_cm);
   return status;
}

static int
EigSpecLapackCall(const EigSpecContext *ctx, double *wr, double *wi, double *vr,
                  double *work, int lwork)
{
   char jobz = ctx->eargs->vectors ? 'V' : 'N', jobvl = 'N', uplo = 'U';
   int  n = ctx->n, lda = n, ldv = n, info = 0;
   if (ctx->eargs->hermitian)
      dsyev_(&jobz, &uplo, &n, ctx->A_cm, &lda, wr, work, &lwork, &info);
   else
      dgeev_(&jobvl, &jobz, &n, ctx->A_cm, &lda, wr, wi, NULL, &ldv, vr, &ldv, work,
             &lwork, &info);
   return info;
}

static FILE *
EigSpecOpenOutput(const EigSpecContext *ctx, const char *suffix, const char *mode,
                  char *path, size_t path_sz)
{
   snprintf(path, path_sz, "%s.%s",
            ctx->eargs->output_prefix[0] ? ctx->eargs->output_prefix : "eig", suffix);
   FILE *fp = fopen(path, mode);
   if (!fp)
      hypredrv_ErrorFail(ERROR_FILE_NOT_FOUND, "Could not open '%s' for writing", path);
   return fp;
}

static uint32_t
EigSpecWriteOutputs(const EigSpecContext *ctx, const double *wr, const double *wi,
                    const double *vr)
{
   char  path[MAX_FILENAME_LENGTH + 32];
   FILE *fp = EigSpecOpenOutput(ctx, "values.txt", "w", path, sizeof(path));
   if (!fp) return ERROR_FILE_NOT_FOUND;
   for (int i = 0; i < ctx->n; i++)
      if (wi) fprintf(fp, "%.17g %.17g\n", wr[i], wi[i]);
      else fprintf(fp, "%.17g\n", wr[i]);
   uint32_t status = EigSpecCloseOutput(fp, path);
   if (status || !ctx->eargs->vectors) return status;

   fp = EigSpecOpenOutput(ctx, "vectors.bin", "wb", path, sizeof(path));
   if (!fp) return ERROR_FILE_NOT_FOUND;
   const size_t n = (size_t)ctx->n;
   if (ctx->eargs->hermitian)
   {
      fwrite(ctx->A_cm, sizeof(double), n * n, fp);
      return EigSpecCloseOutput(fp, path);
   }
   for (size_t ev = 0; ev < n;)
   {
      bool   cplx = (bool)(wi[ev] > 0.0 && ev + 1 < n);
      size_t step = cplx ? 2u : 1u;
      for (size_t c = 0; c < step; c++)
         for (size_t i = 0; i < n; i++)
         {
            double im = cplx ? (1.0 - (2.0 * (double)c)) * vr[i + ((ev + 1) * n)] : 0.0;
            const double pair[2] = {vr[i + (ev * n)], im};
            fwrite(pair, sizeof(double), 2, fp);
         }
      ev += step;
   }
   return EigSpecCloseOutput(fp, path);
}

static uint32_t
EigSpecSolveAndWrite(EigSpecContext *ctx)
{
   const bool   herm   = (bool)(ctx->eargs->hermitian != 0);
   const size_t n      = (size_t)ctx->n;
   size_t       total  = herm ? n : (2u * n) + (ctx->eargs->vectors ? n * n : 0u);
   double      *buf    = (double *)malloc(total * sizeof(double));
   double      *work   = NULL;
   uint32_t     status = ERROR_NONE;
   if (!buf)
      return hypredrv_AllocationFailure(
         "Could not allocate LAPACK eigenvalue/vector buffers");

   double     *wr      = buf;
   double     *wi      = herm ? NULL : buf + n;
   double     *vr      = (!herm && ctx->eargs->vectors) ? buf + (2u * n) : NULL;
   const char *routine = herm ? "dsyev" : "dgeev";
   double      opt     = 0.0;
   int         info    = EigSpecLapackCall(ctx, wr, wi, vr, &opt, -1);
   if (info || !isfinite(opt) || opt < 1.0 || opt > INT_MAX ||
       opt > (double)(SIZE_MAX / sizeof(double)))
   {
      status = hypredrv_ErrorFail(ERROR_UNKNOWN,
                                  "Invalid %s workspace query: info=%d, size=%.17g",
                                  routine, info, opt);
      goto cleanup;
   }
   work = (double *)malloc((size_t)(int)opt * sizeof(double));
   if (!work)
   {
      status = hypredrv_AllocationFailure("Could not allocate LAPACK workspace");
      goto cleanup;
   }
   info = EigSpecLapackCall(ctx, wr, wi, vr, work, (int)opt);
   status =
      info ? hypredrv_ErrorFail(ERROR_UNKNOWN, "%s failed with info=%d", routine, info)
           : EigSpecWriteOutputs(ctx, wr, wi, vr);

cleanup:
   free(work);
   free(buf);
   return status;
}

#endif /* HYPREDRV_ENABLE_EIGSPEC */

uint32_t
hypredrv_EigSpecCompute(hypredrv_t *hypredrv)
{
   uint32_t status = ERROR_NONE;
#ifdef HYPREDRV_ENABLE_EIGSPEC
   const EigSpec_args *eargs = &hypredrv->iargs->ls.eigspec;
   MPI_Comm            comm  = hypredrv->comm;
   EigSpecContext      ctx   = {.eargs  = eargs,
                                .comm   = comm,
                                .mat_A  = hypredrv_MatrixSlotIJ(&hypredrv->mat_A),
                                .iupper = -1,
                                .jupper = -1,
                                .myid   = hypredrv->mypid};
   bool                timed = false;
   if (!eargs->enable)
   {
      HYPREDRV_LOG_OBJECTF(
         2, hypredrv,
         "eigenspectrum computation skipped: linear_system.eigspec.enable=0");
      goto done;
   }
   if (!ctx.myid)
   {
      printf("[EigenSpectrum] | mode=%s | vectors=%s | prefix='%s'\n",
             eargs->hermitian ? "Hermitian" : "General", eargs->vectors ? "on" : "off",
             eargs->output_prefix[0] ? eargs->output_prefix : "eig");
      fflush(stdout);
   }

   if ((status = EigSpecMatrixValidate(&ctx)) != ERROR_NONE) goto cleanup;
   HYPREDRV_LOG_OBJECTF(2, hypredrv,
                        "eigenspectrum computation path: %spreconditioned operator",
                        eargs->preconditioned ? "" : "un");
   if (eargs->preconditioned)
   {
      status = hypredrv_CommStatusSync(comm, hypredrv_ObjectPreconCreate(hypredrv), NULL);
      if (!status) status = hypredrv_ObjectPreconSetup(hypredrv);
      if (status) goto cleanup;
   }

   status = hypredrv_StatsAnnotate(hypredrv->stats, HYPREDRV_ANNOTATE_BEGIN, "solve");
   timed  = (bool)(status == ERROR_NONE);
   if ((status = hypredrv_CommStatusSync(comm, status, NULL)) != ERROR_NONE) goto cleanup;
   if ((status = EigSpecGatherDense(&ctx)) != ERROR_NONE) goto cleanup;
   if (eargs->preconditioned &&
       (status = EigSpecPreconOperatorBuild(hypredrv, &ctx)) != ERROR_NONE)
      goto cleanup;
   if (!ctx.myid) status = EigSpecSolveAndWrite(&ctx);

cleanup:
   free(ctx.A_cm);
   if (timed)
      status |= hypredrv_StatsAnnotate(hypredrv->stats, HYPREDRV_ANNOTATE_END, "solve");
   status = hypredrv_CommStatusSync(comm, status, NULL);
done:
#else
   static bool warned = false;
   if (!warned && !hypredrv->mypid)
   {
      fprintf(stderr,
              "[HYPREDRV] Warning: HYPREDRV_LinearSystemComputeEigenspectrum called "
              "but eigenspectrum support is disabled. "
              "Reconfigure with -DHYPREDRV_ENABLE_EIGSPEC=ON to enable it.\n");
      fflush(stderr);
      warned = true;
      HYPREDRV_LOG_OBJECTF(2, hypredrv,
                           "eigenspectrum support disabled in build; emitted warning");
   }
   else
   {
      HYPREDRV_LOG_OBJECTF(
         2, hypredrv, "eigenspectrum support disabled in build; warning already emitted");
   }
#endif
   HYPREDRV_LOG_OBJECTF(
      1, hypredrv, "HYPREDRV_LinearSystemComputeEigenspectrum end (code=0x%x)", status);
   return status;
}
