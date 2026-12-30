/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

/* Single-fault injection. The linker redirects (--wrap) the allocation and hypre
 * calls listed below, so a scenario can be replayed with its first, second, third,
 * ... call failing. Every replay must either report an error or still produce the
 * fault-free answer, and must leave the library usable. */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "HYPRE.h"
#include "HYPREDRV.h"
#include "HYPRE_IJ_mv.h"
#include "HYPRE_parcsr_mv.h"
#include "_hypre_utilities.h"
#include "internal/error.h"
#include "test_helpers.h"
#include "test_lsseq_helpers.h"
#if HYPREDRV_HAVE_STRUCTURED
#include "test_structured_helpers.h"
#endif

/*-----------------------------------------------------------------------------
 * Fault schedule
 *-----------------------------------------------------------------------------*/

typedef enum
{
   FAULT_NONE,
   FAULT_ALLOC,
   FAULT_HYPRE
} FaultKind;

static FaultKind g_fault_kind;
static int       g_fault_countdown;
static bool      g_fault_hit;

static bool
fault_due(FaultKind kind)
{
   if (kind != g_fault_kind || g_fault_hit || --g_fault_countdown > 0) return false;
   g_fault_hit = true;
   return true;
}

static HYPRE_Int
fault_raise(void)
{
   hypre_error(HYPRE_ERROR_GENERIC);
   return HYPRE_GetError();
}

/*-----------------------------------------------------------------------------
 * Wrapped calls
 *-----------------------------------------------------------------------------*/

#define WRAP(kind, failure, type, name, params, args) \
   type __real_##name params;                         \
   type __wrap_##name params;                         \
   type __wrap_##name params                          \
   {                                                  \
      if (fault_due(kind)) return (failure);          \
      return __real_##name args;                      \
   }
#define WRAP_ALLOC(type, name, params, args) \
   WRAP(FAULT_ALLOC, NULL, type, name, params, args)
#define WRAP_HYPRE(name, params, args) \
   WRAP(FAULT_HYPRE, fault_raise(), HYPRE_Int, name, params, args)

WRAP_ALLOC(void *, malloc, (size_t size), (size))
WRAP_ALLOC(void *, calloc, (size_t count, size_t size), (count, size))
WRAP_ALLOC(void *, realloc, (void *ptr, size_t size), (ptr, size))
WRAP_ALLOC(char *, strdup, (const char *text), (text))

WRAP_HYPRE(HYPRE_IJMatrixCreate,
           (MPI_Comm comm, HYPRE_BigInt il, HYPRE_BigInt iu, HYPRE_BigInt jl,
            HYPRE_BigInt ju, HYPRE_IJMatrix *A),
           (comm, il, iu, jl, ju, A))
WRAP_HYPRE(HYPRE_IJMatrixSetObjectType, (HYPRE_IJMatrix A, HYPRE_Int type), (A, type))
WRAP_HYPRE(HYPRE_IJMatrixInitialize_v2, (HYPRE_IJMatrix A, HYPRE_MemoryLocation loc),
           (A, loc))
WRAP_HYPRE(HYPRE_IJMatrixSetDiagOffdSizes,
           (HYPRE_IJMatrix A, const HYPRE_Int *diag, const HYPRE_Int *offd),
           (A, diag, offd))
WRAP_HYPRE(HYPRE_IJMatrixSetValues,
           (HYPRE_IJMatrix A, HYPRE_Int nrows, HYPRE_Int *ncols, const HYPRE_BigInt *rows,
            const HYPRE_BigInt *cols, const HYPRE_Complex *values),
           (A, nrows, ncols, rows, cols, values))
WRAP_HYPRE(HYPRE_IJMatrixAssemble, (HYPRE_IJMatrix A), (A))
WRAP_HYPRE(HYPRE_IJMatrixGetLocalRange,
           (HYPRE_IJMatrix A, HYPRE_BigInt *il, HYPRE_BigInt *iu, HYPRE_BigInt *jl,
            HYPRE_BigInt *ju),
           (A, il, iu, jl, ju))
WRAP_HYPRE(HYPRE_IJVectorCreate,
           (MPI_Comm comm, HYPRE_BigInt jl, HYPRE_BigInt ju, HYPRE_IJVector *x),
           (comm, jl, ju, x))
WRAP_HYPRE(HYPRE_IJVectorSetObjectType, (HYPRE_IJVector x, HYPRE_Int type), (x, type))
WRAP_HYPRE(HYPRE_IJVectorInitialize_v2, (HYPRE_IJVector x, HYPRE_MemoryLocation loc),
           (x, loc))
WRAP_HYPRE(HYPRE_IJVectorSetValues,
           (HYPRE_IJVector x, HYPRE_Int n, const HYPRE_BigInt *rows,
            const HYPRE_Complex *values),
           (x, n, rows, values))
WRAP_HYPRE(HYPRE_IJVectorAssemble, (HYPRE_IJVector x), (x))
WRAP_HYPRE(HYPRE_IJVectorGetLocalRange,
           (HYPRE_IJVector x, HYPRE_BigInt *jl, HYPRE_BigInt *ju), (x, jl, ju))
WRAP_HYPRE(HYPRE_IJVectorSetNumComponents, (HYPRE_IJVector x, HYPRE_Int n), (x, n))
WRAP_HYPRE(HYPRE_IJVectorSetComponent, (HYPRE_IJVector x, HYPRE_Int c), (x, c))
WRAP_HYPRE(HYPRE_ParVectorCopy, (HYPRE_ParVector x, HYPRE_ParVector y), (x, y))
WRAP_HYPRE(HYPRE_ParVectorSetConstantValues, (HYPRE_ParVector x, HYPRE_Complex value),
           (x, value))
WRAP_HYPRE(HYPRE_ParCSRMatrixMatvec,
           (HYPRE_Complex alpha, HYPRE_ParCSRMatrix A, HYPRE_ParVector x,
            HYPRE_Complex beta, HYPRE_ParVector y),
           (alpha, A, x, beta, y))

WRAP_HYPRE(HYPRE_ParVectorSetRandomValues, (HYPRE_ParVector x, HYPRE_Int seed), (x, seed))
WRAP_HYPRE(HYPRE_ParCSRMatrixGetDims,
           (HYPRE_ParCSRMatrix A, HYPRE_BigInt *M, HYPRE_BigInt *N), (A, M, N))
#if HYPREDRV_HAVE_STRUCTURED
WRAP_HYPRE(HYPRE_StructVectorClone, (HYPRE_StructVector x, HYPRE_StructVector *y), (x, y))
WRAP_HYPRE(HYPRE_StructVectorCopy, (HYPRE_StructVector x, HYPRE_StructVector y), (x, y))
WRAP_HYPRE(HYPRE_StructVectorSetConstantValues,
           (HYPRE_StructVector x, HYPRE_Complex value), (x, value))
WRAP_HYPRE(HYPRE_StructVectorAxpy,
           (HYPRE_Complex alpha, HYPRE_StructVector x, HYPRE_Complex beta,
            HYPRE_StructVector y),
           (alpha, x, beta, y))
WRAP_HYPRE(HYPRE_StructVectorInnerProd,
           (HYPRE_StructVector x, HYPRE_StructVector y, HYPRE_Real *result),
           (x, y, result))
WRAP_HYPRE(HYPRE_StructMatrixMatvec,
           (HYPRE_Complex alpha, HYPRE_StructMatrix A, HYPRE_StructVector x,
            HYPRE_Complex beta, HYPRE_StructVector y),
           (alpha, A, x, beta, y))
WRAP_HYPRE(HYPRE_SStructVectorCopy, (HYPRE_SStructVector x, HYPRE_SStructVector y),
           (x, y))
WRAP_HYPRE(HYPRE_SStructVectorSetConstantValues,
           (HYPRE_SStructVector x, HYPRE_Complex value), (x, value))
WRAP_HYPRE(HYPRE_SStructVectorInnerProd,
           (HYPRE_SStructVector x, HYPRE_SStructVector y, HYPRE_Real *result),
           (x, y, result))
#endif

/*-----------------------------------------------------------------------------
 * Replay driver
 *-----------------------------------------------------------------------------*/

/* Runs a scenario; returns the first error code and stores a scalar result. */
typedef uint32_t (*Scenario)(const void *config, double *result);

static void
replay_with_faults(FaultKind kind, Scenario scenario, const void *config)
{
   double reference = 0.0;
   ASSERT_EQ_U32(scenario(config, &reference), ERROR_NONE);
   int reported = 0;
   for (int n = 1;; n++)
   {
      double result     = 0.0;
      g_fault_kind      = kind;
      g_fault_countdown = n;
      g_fault_hit       = false;
      uint32_t code     = scenario(config, &result);
      g_fault_kind      = FAULT_NONE;
      HYPREDRV_ErrorCodeClear();
      HYPRE_ClearAllErrors();
      if (!g_fault_hit)
      {
         /* The schedule is exhausted: this was a complete, fault-free run. */
         ASSERT_EQ_U32(code, ERROR_NONE);
         ASSERT_EQ_DOUBLE(result, reference, TEST_REAL_TOL);
         break;
      }
      if (code) reported++;
      else ASSERT_EQ_DOUBLE(result, reference, 1.0e-6);
   }
   ASSERT_GT(reported, 0);
}

#define STEP(call)                            \
   do                                         \
   {                                          \
      if ((code = (call)) != 0) goto cleanup; \
   } while (0)

/*-----------------------------------------------------------------------------
 * Library-mode IJ system: CSR input, dofmap, null space, states, solve
 *-----------------------------------------------------------------------------*/

enum
{
   NUM_BLOCKS = 6,
   NUM_ROWS   = 2 * NUM_BLOCKS
};

static uint32_t
solve_library_system(const void *config, double *result)
{
   HYPRE_BigInt  indptr[NUM_ROWS + 1] = {0}, cols[3 * NUM_ROWS];
   HYPRE_Real    data[3 * NUM_ROWS], rhs[NUM_ROWS];
   HYPRE_Complex mode[NUM_ROWS];
   HYPRE_BigInt  nnz = 0;
   for (int i = 0; i < NUM_ROWS; i++)
   {
      for (int j = i - 1; j <= i + 1; j++)
      {
         if (j < 0 || j >= NUM_ROWS) continue;
         cols[nnz]   = j;
         data[nnz++] = i == j ? 4.0 : -1.0;
      }
      indptr[i + 1] = nnz;
      rhs[i]        = 1.0 + i;
      mode[i]       = 1.0;
   }

   uint32_t   code    = 0;
   HYPREDRV_t obj     = NULL;
   char      *argv[1] = {(char *)config};
   STEP(HYPREDRV_Create(MPI_COMM_SELF, &obj));
   STEP(HYPREDRV_SetLibraryMode(obj));
   STEP(HYPREDRV_ObjectSetName(obj, "faults"));
   STEP(HYPREDRV_InputArgsParse(1, argv, obj));
   STEP(HYPREDRV_LinearSystemSetMatrixFromCSR(obj, 0, NUM_ROWS - 1, indptr, cols, data));
   STEP(HYPREDRV_LinearSystemSetInterleavedDofmap(obj, NUM_BLOCKS, 2));
   STEP(HYPREDRV_LinearSystemSetRHSFromArray(obj, 0, NUM_ROWS - 1, rhs));
   STEP(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL));
   STEP(HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, HYPREDRV_AUX_VEC_NEAR_NULLSPACE,
                                                   NUM_ROWS, 1, mode));
   STEP(HYPREDRV_LinearSystemSetAuxVectorFromArray(obj, HYPREDRV_AUX_VEC_NULLSPACE,
                                                   NUM_ROWS, 1, mode));
   STEP(HYPREDRV_LinearSystemSetPrecMatrix(obj, NULL));
   STEP(HYPREDRV_AnnotateLevelBegin(obj, 0, "timestep", 0));
   STEP(HYPREDRV_LinearSolverCreate(obj));
   STEP(HYPREDRV_LinearSolverSetup(obj));
   STEP(HYPREDRV_LinearSystemResetInitialGuess(obj));
   STEP(HYPREDRV_LinearSolverApply(obj));
   STEP(HYPREDRV_AnnotateLevelEnd(obj, 0, "timestep", 0));
   STEP(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L2", result));
   STEP(HYPREDRV_LinearSolverDestroy(obj));

cleanup:
   HYPREDRV_ErrorCodeClear();
   HYPRE_ClearAllErrors();
   if (obj) ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   return code;
}

static void
test_library_faults(void)
{
   static const char *configs[] = {
      "general:\n  statistics: 1\n"
      "solver:\n  pcg:\n    max_iter: 50\n    relative_tol: 1.0e-10\n"
      "preconditioner:\n  amg:\n    print_level: 0\n    coarsening:\n"
      "      num_functions: 2\n",
      "general:\n  statistics: 2\n"
      "linear_system:\n  dof_labels: {u: 0, p: 1}\n"
      "solver:\n  gmres:\n    max_iter: 50\n    relative_tol: 1.0e-10\n"
      "preconditioner:\n  mgr:\n    max_iter: 1\n    level:\n      0:\n"
      "        f_dofs: [u]\n        f_relaxation:\n          gmres:\n"
      "            max_iter: 2\n            preconditioner: amg\n"
      "        g_relaxation: ilu\n        prolongation_type: jacobi\n"
      "    coarsest_level: amg\n",
      "general:\n  statistics: 1\n"
      "solver:\n  fgmres:\n    max_iter: 50\n    relative_tol: 1.0e-10\n"
      "  scaling:\n    enabled: on\n    type: dofmap_mag\n"
      "preconditioner:\n  ilu:\n    type: bj-iluk\n",
      "solver:\n  pcg:\n    max_iter: 50\n    relative_tol: 1.0e-10\n"
      "  scaling:\n    enabled: on\n    type: dofmap_custom\n"
      "    custom_values: [2.0, 0.5]\n"
      "preconditioner: jacobi\n"};
   for (size_t i = 0; i < sizeof(configs) / sizeof(configs[0]); i++)
   {
      replay_with_faults(FAULT_ALLOC, solve_library_system, configs[i]);
      replay_with_faults(FAULT_HYPRE, solve_library_system, configs[i]);
   }
}

/*-----------------------------------------------------------------------------
 * File-driven IJ systems
 *-----------------------------------------------------------------------------*/

typedef struct
{
   const char *yaml;
   int         num_systems;
} FileConfig;

static uint32_t
solve_file_systems(const void *config, double *result)
{
   const FileConfig *cfg     = (const FileConfig *)config;
   uint32_t          code    = 0;
   HYPREDRV_t        obj     = NULL;
   char             *argv[1] = {(char *)cfg->yaml};
   STEP(HYPREDRV_Create(MPI_COMM_SELF, &obj));
   STEP(HYPREDRV_InputArgsParse(1, argv, obj));
   for (int ls = 0; ls < cfg->num_systems; ls++)
   {
      double norm = 0.0;
      STEP(HYPREDRV_LinearSystemBuild(obj));
      STEP(HYPREDRV_PreconCreate(obj));
      STEP(HYPREDRV_LinearSolverCreate(obj));
      STEP(HYPREDRV_LinearSolverSetup(obj));
      STEP(HYPREDRV_LinearSolverApply(obj));
      STEP(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L2", &norm));
      *result += norm;
      STEP(HYPREDRV_PreconDestroy(obj));
      STEP(HYPREDRV_LinearSolverDestroy(obj));
   }
   STEP(HYPREDRV_StatsPrint(obj));

cleanup:
   HYPREDRV_ErrorCodeClear();
   HYPRE_ClearAllErrors();
   if (obj) ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   return code;
}

static FILE *
fault_file(const char *name)
{
   char  path[PATH_MAX];
   FILE *fp = fopen(test_scratch_path(path, sizeof(path), name), "w");
   ASSERT_NOT_NULL(fp);
   return fp;
}

static void
test_file_faults(void)
{
   FILE *mat = fault_file("A.00000"), *mm = fault_file("A.mtx");
   FILE *vec = fault_file("v.00000"), *mv = fault_file("b.mtx");
   FILE *dof = fault_file("dof.00000"), *ts = fault_file("steps.txt");
   fprintf(mat, "0 %d 0 %d\n", NUM_ROWS - 1, NUM_ROWS - 1);
   fprintf(mm, "%%%%MatrixMarket matrix coordinate real general\n%d %d %d\n", NUM_ROWS,
           NUM_ROWS, 3 * NUM_ROWS - 2);
   fprintf(vec, "0 %d\n", NUM_ROWS - 1);
   fprintf(mv, "%%%%MatrixMarket matrix array real general\n%d 1\n", NUM_ROWS);
   fprintf(dof, "%d\n", NUM_ROWS);
   fprintf(ts, "1\n0 0\n");
   for (int i = 0; i < NUM_ROWS; i++)
   {
      for (int j = i - 1; j <= i + 1; j++)
      {
         if (j < 0 || j >= NUM_ROWS) continue;
         fprintf(mat, "%d %d %g\n", i, j, i == j ? 4.0 : -1.0);
         fprintf(mm, "%d %d %g\n", i + 1, j + 1, i == j ? 4.0 : -1.0);
      }
      fprintf(vec, "%d %g\n", i, 1.0 + i);
      fprintf(mv, "%g\n", 1.0 + i);
      fprintf(dof, "%d\n", i % 2);
   }
   FILE *files[] = {mat, mm, vec, mv, dof, ts};
   for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) fclose(files[i]);
   char path[PATH_MAX];
   write_lsseq_two_systems_fixture(test_scratch_path(path, sizeof(path), "two.lsseq"));

   /* "@" stands for the scratch directory. */
   static const FileConfig configs[] = {
      {"general:\n  statistics: 1\n"
       "linear_system:\n  matrix_filename: @/A\n  rhs_filename: @/v\n"
       "  x0_filename: @/v\n  xref_filename: @/v\n  dofmap_filename: @/dof\n"
       "  precmat_filename: @/A\n  timestep_filename: @/steps.txt\n"
       "  print_system:\n    enabled: on\n    overwrite: on\n    stage: all\n"
       "    output_dir: @/dump\n    artifacts: all\n    type: selectors\n"
       "    selectors:\n      - basis: linear_system\n        ids: [0, 1]\n"
       "      - basis: timestep\n        ranges:\n          - [0, 1]\n"
       "solver:\n  gmres:\n    max_iter: 50\n    relative_tol: 1.0e-10\n"
       "preconditioner:\n  amg:\n    print_level: 0\n",
       1},
      {"linear_system:\n  type: mtx\n  matrix_filename: @/A.mtx\n"
       "  rhs_filename: @/b.mtx\n  init_guess_mode: ones\n"
       "solver: pcg\npreconditioner: jacobi\n",
       1},
      {"linear_system:\n  matrix_filename: @/A\n  rhs_mode: randsol\n"
       "  init_guess_mode: random\n"
       "solver:\n  pcg:\n    max_iter: 50\n    relative_tol: 1.0e-10\n"
       "preconditioner:\n  amg:\n    print_level: 0\n",
       1},
      {"general:\n  statistics: 2\n"
       "linear_system:\n  sequence_filename: @/two.lsseq\n  rhs_mode: file\n"
       "  init_guess_mode: previous\n"
       "solver:\n  gmres:\n    max_iter: 50\n    relative_tol: 1.0e-10\n"
       "preconditioner:\n  ilu:\n    type: bj-iluk\n  reuse:\n    type: adaptive\n"
       "    guards:\n      rebuild_on_new_level: [0]\n",
       2}};
   char scratch[PATH_MAX];
   test_scratch_path(scratch, sizeof(scratch), "");
   scratch[strlen(scratch) - 1] = '\0';
   for (size_t i = 0; i < sizeof(configs) / sizeof(configs[0]); i++)
   {
      size_t size = strlen(configs[i].yaml) + 16 * strlen(scratch) + 1, used = 0;
      char  *yaml = (char *)malloc(size);
      ASSERT_NOT_NULL(yaml);
      for (const char *c = configs[i].yaml; *c; c++)
      {
         if (*c == '@') used += (size_t)snprintf(yaml + used, size - used, "%s", scratch);
         else yaml[used++] = *c;
      }
      yaml[used]     = '\0';
      FileConfig cfg = {yaml, configs[i].num_systems};
      /* MinGW links its fscanf statically, so --wrap redirects the malloc in there
       * too, and that code crashes when it fails. */
#ifndef __MINGW32__
      replay_with_faults(FAULT_ALLOC, solve_file_systems, &cfg);
#endif
      replay_with_faults(FAULT_HYPRE, solve_file_systems, &cfg);
      free(yaml);
   }
}

#if HYPREDRV_HAVE_STRUCTURED
/*-----------------------------------------------------------------------------
 * Struct and SStruct systems
 *-----------------------------------------------------------------------------*/

typedef struct
{
   const char  *yaml;
   HYPRE_Matrix A;
   HYPRE_Vector b, xref;
} StructuredConfig;

static uint32_t
solve_structured_system(const void *config, double *result)
{
   const StructuredConfig *cfg     = (const StructuredConfig *)config;
   uint32_t                code    = 0;
   HYPREDRV_t              obj     = NULL;
   char                   *argv[1] = {(char *)cfg->yaml};
   STEP(HYPREDRV_Create(MPI_COMM_WORLD, &obj));
   STEP(HYPREDRV_SetLibraryMode(obj));
   STEP(HYPREDRV_InputArgsParse(1, argv, obj));
   STEP(HYPREDRV_LinearSystemSetMatrix(obj, cfg->A));
   STEP(HYPREDRV_LinearSystemSetRHS(obj, cfg->b));
   STEP(HYPREDRV_LinearSystemSetInitialGuess(obj, NULL));
   STEP(HYPREDRV_LinearSystemSetReferenceSolution(obj, cfg->xref));
   STEP(HYPREDRV_LinearSystemSetPrecMatrix(obj, NULL));
   STEP(HYPREDRV_LinearSolverCreate(obj));
   STEP(HYPREDRV_LinearSolverSetup(obj));
   STEP(HYPREDRV_LinearSystemResetInitialGuess(obj));
   STEP(HYPREDRV_LinearSolverApply(obj));
   STEP(HYPREDRV_LinearSystemGetSolutionNorm(obj, "L2", result));
   STEP(HYPREDRV_LinearSolverDestroy(obj));

cleanup:
   HYPREDRV_ErrorCodeClear();
   HYPRE_ClearAllErrors();
   if (obj) ASSERT_EQ(HYPREDRV_Destroy(&obj), ERROR_NONE);
   return code;
}

static void
test_structured_faults(void)
{
   TestStructSystem  st;
   TestSStructSystem ss;
   test_struct_system_create(8, &st);
   test_sstruct_two_part_create(8, HYPRE_SSTRUCT, &ss);
   const StructuredConfig configs[] = {
      {"general:\n  statistics: 1\nlinear_system:\n  interface: struct\n"
       "  init_guess_mode: ones\n"
       "solver:\n  pcg:\n    max_iter: 50\n    relative_tol: 1.0e-10\n"
       "preconditioner:\n  pfmg:\n    max_iter: 1\n",
       (HYPRE_Matrix)st.A, (HYPRE_Vector)st.b, (HYPRE_Vector)st.xref},
      {"general:\n  statistics: 1\nlinear_system:\n  interface: sstruct\n"
       "solver:\n  pcg:\n    max_iter: 50\n    relative_tol: 1.0e-10\n"
       "preconditioner:\n  ssamg:\n    max_iter: 1\n",
       (HYPRE_Matrix)ss.A, (HYPRE_Vector)ss.b, (HYPRE_Vector)ss.xref}};
   for (size_t i = 0; i < sizeof(configs) / sizeof(configs[0]); i++)
   {
      replay_with_faults(FAULT_ALLOC, solve_structured_system, &configs[i]);
      replay_with_faults(FAULT_HYPRE, solve_structured_system, &configs[i]);
   }
   test_sstruct_system_destroy(&ss);
   test_struct_system_destroy(&st);
}
#endif

int
main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   ASSERT_EQ(HYPREDRV_Initialize(), ERROR_NONE);

#ifndef HYPRE_SINGLE /* the solves check tolerances down to 1e-10 */
   RUN_TEST(test_library_faults);
   RUN_TEST(test_file_faults);
#if HYPREDRV_HAVE_STRUCTURED
   RUN_TEST(test_structured_faults);
#endif
#endif

   ASSERT_EQ(HYPREDRV_Finalize(), ERROR_NONE);
   cleanup_temp_files();
   MPI_Finalize();
   return 0;
}
