/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef SOLVER_HEADER
#define SOLVER_HEADER

#include "HYPRE_krylov.h"
#include "HYPRE_parcsr_ls.h"
#include "internal/dsuperlu.h"
#include "internal/mumps.h"
#include "internal/precon.h"

#if HYPRE_CHECK_MIN_VERSION(23100, 9) && !HYPRE_CHECK_MIN_VERSION(30201, 8)
#include "_hypre_parcsr_ls.h"
#endif

typedef enum solver_type_enum
{
   SOLVER_PCG,
   SOLVER_GMRES,
   SOLVER_FGMRES,
   SOLVER_BICGSTAB,
   SOLVER_DSUPERLU,
   SOLVER_MUMPS
} solver_t;

/* Tagged by method: Krylov methods use the anonymous fields, direct methods their own. */
typedef struct
{
   solver_t method;
   union
   {
      struct
      {
         HYPRE_Int  min_iter, max_iter, two_norm, stop_crit, rel_change;
         HYPRE_Int  recompute_res, skip_real_res_check, krylov_dim, logging, print_level;
         HYPRE_Real relative_tol, absolute_tol, residual_tol, conv_fac_tol;
      };
      DSuperLU_args dsuperlu;
      MUMPS_args    mumps;
   };
} solver_args;

static inline HYPRE_Real *
hypredrv_SolverArgsRelativeTol(solver_args *args)
{
   switch (args->method)
   {
      case SOLVER_DSUPERLU:
         return &args->dsuperlu.common.relative_tol;
      case SOLVER_MUMPS:
         return &args->mumps.common.relative_tol;
      case SOLVER_PCG:
      case SOLVER_GMRES:
      case SOLVER_FGMRES:
      case SOLVER_BICGSTAB:
         break;
   }
   return &args->relative_tol;
}

StrArray       hypredrv_PCGGetValidKeys(void);
StrIntMapArray hypredrv_PCGGetValidValues(const char *);
StrArray       hypredrv_GMRESGetValidKeys(void);
StrIntMapArray hypredrv_GMRESGetValidValues(const char *);
StrArray       hypredrv_FGMRESGetValidKeys(void);
StrIntMapArray hypredrv_FGMRESGetValidValues(const char *);
StrArray       hypredrv_BiCGSTABGetValidKeys(void);
StrIntMapArray hypredrv_BiCGSTABGetValidValues(const char *);
StrArray       hypredrv_SolverGetValidKeys(void);
StrIntMapArray hypredrv_SolverGetValidTypeIntMap(void);

bool hypredrv_SolverSetArgsFromYAML(solver_args *, YAMLnode *, const YAMLnode *);
bool hypredrv_SolverArgsFromPreset(const char *, solver_args *);
void hypredrv_SolverArgsSetDefaultsForMethod(solver_t, solver_args *);

typedef struct hypredrv_Solver_struct hypredrv_Solver;

void hypredrv_SolverCreate(MPI_Comm, const solver_args *, hypredrv_Solver **);
void hypredrv_SolverSetupWithReuse(hypredrv_Solver *, HYPRE_Precon, HYPRE_IJMatrix,
                                   HYPRE_IJVector, HYPRE_IJVector, HYPRE_IJVector,
                                   Stats *, int);
void hypredrv_SolverGetConverged(hypredrv_Solver *, HYPRE_Int *);
void hypredrv_SolverGetFinalRelativeResidualNorm(hypredrv_Solver *, HYPRE_Real *);
struct Scaling_context_struct;
int  hypredrv_SolverApplyWithScaling(hypredrv_Solver *, HYPRE_IJMatrix, HYPRE_IJVector,
                                     HYPRE_IJVector, HYPRE_IJVector, Stats *,
                                     struct Scaling_context_struct *);
void hypredrv_SolverApply(hypredrv_Solver *, HYPRE_IJMatrix, HYPRE_IJVector,
                          HYPRE_IJVector, HYPRE_IJVector, Stats *);
HYPRE_Int hypredrv_SolverSolveOnly(hypredrv_Solver *, HYPRE_IJMatrix, HYPRE_IJVector,
                                   HYPRE_IJVector, HYPRE_IJVector);
HYPRE_Int hypredrv_SolverSolveTimed(hypredrv_Solver *, HYPRE_IJMatrix, HYPRE_IJVector,
                                    HYPRE_IJVector, HYPRE_IJVector, Stats *);
void      hypredrv_SolverDestroy(hypredrv_Solver **);
bool      hypredrv_SolverIsDirect(solver_t);
bool      hypredrv_SolverValidateAvailable(solver_t);
bool      hypredrv_SolverOptionsAgree(MPI_Comm, const solver_args *);
void      hypredrv_SolverInvalidate(hypredrv_Solver *);
void      hypredrv_SolverRelease(hypredrv_Solver **, hypredrv_Solver **);
bool      hypredrv_SolverValidateDirectSystem(hypredrv_Solver *, HYPRE_IJMatrix,
                                              HYPRE_IJVector, HYPRE_IJVector, bool);
void      hypredrv_SolverSetRelativeTol(hypredrv_Solver *, HYPRE_Real);

typedef struct
{
   HYPRE_PtrToSolverFcn setup, solve;
   HYPRE_Int (*destroy)(HYPRE_Solver);
   HYPRE_Int is_setup;
} hypredrv_SolverBase;

struct NestedKrylovRuntime_struct;

typedef struct NestedKrylov_args_struct
{
   hypredrv_SolverBase base;
#if HYPRE_CHECK_MIN_VERSION(23100, 9) && !HYPRE_CHECK_MIN_VERSION(30201, 8)
   /* Older hypre reads BoomerAMG fields when inspecting a custom MGR F-solver.
    * Keep those reads in zeroed storage, before any solver options. */
   unsigned char
      legacy_amg_padding[sizeof(hypre_ParAMGData) - sizeof(hypredrv_SolverBase)];
#endif
   int                                is_set, has_precon;
   solver_args                        solver;
   precon_args                        precon;
   struct NestedKrylovRuntime_struct *runtime;
} NestedKrylov_args;

void      hypredrv_NestedKrylovSetDefaultArgs(NestedKrylov_args *);
void      hypredrv_NestedKrylovSetArgsFromYAML(NestedKrylov_args *, YAMLnode *);
bool      hypredrv_NestedKrylovCreate(MPI_Comm, NestedKrylov_args *, IntArray *,
                                      HYPRE_IJVector);
HYPRE_Int hypredrv_NestedKrylovSetup(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,
                                     HYPRE_Vector);
HYPRE_Int hypredrv_NestedKrylovSolve(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,
                                     HYPRE_Vector);
/* Per-cycle teardown preserves a direct runtime when its reuse policy permits it.
 * The next application requires a successful setup on the current operator. */
void hypredrv_NestedKrylovRelease(NestedKrylov_args *);
void hypredrv_NestedKrylovDestroy(NestedKrylov_args *);

#endif /* SOLVER_HEADER */
