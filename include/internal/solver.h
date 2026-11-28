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
#include "internal/algebra.h"
#include "internal/pfmg.h"
#include "internal/precon.h"
#include "internal/smg.h"
#include "internal/split.h"
#include "internal/ssamg.h"
#include "internal/structured.h"
#include "internal/syspfmg.h"

/*--------------------------------------------------------------------------
 * Solver types enum
 *--------------------------------------------------------------------------*/

typedef enum solver_type_enum
{
   SOLVER_PCG,
   SOLVER_GMRES,
   SOLVER_FGMRES,
   SOLVER_BICGSTAB,
   /* Struct/SStruct multigrid run as standalone solvers (no Krylov, no preconditioner).
    */
   SOLVER_PFMG,    /* interface: struct */
   SOLVER_SMG,     /* interface: struct */
   SOLVER_SYSPFMG, /* interface: sstruct */
   SOLVER_SPLIT,   /* interface: sstruct */
   SOLVER_SSAMG,   /* interface: sstruct */
   /* A ParCSR preconditioner method (amg, mgr, ilu, fsai, ams, ads, schwarz) run as
    * a standalone solver (`solver: amg`). The method and its arguments live in the
    * preconditioner slot of the configuration, with solver stopping defaults; the
    * solver runtime borrows the preconditioner object. Interface: ij. */
   SOLVER_PRECON,
} solver_t;

typedef struct PCG_args_struct
{
   HYPRE_Int  max_iter;
   HYPRE_Int  two_norm;
   HYPRE_Int  stop_crit;
   HYPRE_Int  rel_change;
   HYPRE_Int  print_level;
   HYPRE_Int  recompute_res;
   HYPRE_Real relative_tol;
   HYPRE_Real absolute_tol;
   HYPRE_Real residual_tol;
   HYPRE_Real conv_fac_tol;
} PCG_args;

typedef struct GMRES_args_struct
{
   HYPRE_Int  min_iter;
   HYPRE_Int  max_iter;
   HYPRE_Int  stop_crit;
   HYPRE_Int  skip_real_res_check;
   HYPRE_Int  krylov_dim;
   HYPRE_Int  rel_change;
   HYPRE_Int  logging;
   HYPRE_Int  print_level;
   HYPRE_Real relative_tol;
   HYPRE_Real absolute_tol;
   HYPRE_Real conv_fac_tol;
} GMRES_args;

typedef struct FGMRES_args_struct
{
   HYPRE_Int  min_iter;
   HYPRE_Int  max_iter;
   HYPRE_Int  krylov_dim;
   HYPRE_Int  logging;
   HYPRE_Int  print_level;
   HYPRE_Real relative_tol;
   HYPRE_Real absolute_tol;
} FGMRES_args;

typedef struct BiCGSTAB_args_struct
{
   HYPRE_Int  min_iter;
   HYPRE_Int  max_iter;
   HYPRE_Int  stop_crit;
   HYPRE_Int  logging;
   HYPRE_Int  print_level;
   HYPRE_Real relative_tol;
   HYPRE_Real absolute_tol;
   HYPRE_Real conv_fac_tol;
} BiCGSTAB_args;

/*--------------------------------------------------------------------------
 * Generic solver arguments struct
 *--------------------------------------------------------------------------*/

typedef union solver_args_union
{
   PCG_args      pcg;
   GMRES_args    gmres;
   FGMRES_args   fgmres;
   BiCGSTAB_args bicgstab;
   PFMG_args     pfmg;
   SMG_args      smg;
   SysPFMG_args  syspfmg;
   Split_args    split;
   SSAMG_args    ssamg;
} solver_args;

/*--------------------------------------------------------------------------
 * Public prototypes
 *--------------------------------------------------------------------------*/

/* Method schemas are shared with the help printer. Parsing and creation stay
 * behind the generic solver interface below. */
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
StrIntMapArray hypredrv_SolverGetValidSectionTypeIntMap(void);

/* Parse a solver section or a typed method body. The optional child belongs to
 * another schema. A scalar section selects quiet defaults; typed bodies retain
 * method defaults. Both operations publish the method and arguments together
 * on success and preserve the caller's configuration on rejection. */
bool hypredrv_SolverSetArgsFromYAML(solver_t *, solver_args *, YAMLnode *,
                                    const YAMLnode *);
bool hypredrv_SolverArgsFromPreset(const char *, solver_t *, solver_args *);
void hypredrv_SolverArgsSetDefaultsForMethod(solver_t, solver_args *);
/* Interface a method runs on. Krylov methods run on any interface and report
 * `standalone` false; Struct/SStruct multigrid methods report their one interface and
 * `standalone` true (no outer Krylov solver, no external preconditioner). */
hypredrv_Interface hypredrv_SolverMethodInterface(solver_t, bool *standalone);
const char        *hypredrv_SolverMethodName(solver_t);
/* NULL, or a static description of an invalid option of a standalone method
 * (including max_iter: 0). Krylov methods always return NULL. */
const char *hypredrv_SolverArgsProblem(solver_t, const solver_args *);
/* Rank-local admission of the operator for a standalone method (hypre does not
 * check these restrictions itself). NULL when admissible. */
const char *hypredrv_SolverMatrixProblem(solver_t, HYPRE_Matrix);

/* A live runtime binds its hypre operations and its interface at creation, and
 * keeps a private copy of the method arguments. Configuration tags are not
 * needed by setup, execution, queries or destruction.
 *
 * The IJ entry points are the original API. The `System` entry points take the
 * opaque handles of the runtime's interface:
 *  - Krylov on IJ sets up with M and solves with A (unchanged).
 *  - Krylov on Struct/SStruct sets up with A (matvec state) and binds the
 *    borrowed M to the preconditioner, which ignores the matrix it is handed.
 *  - Standalone Struct/SStruct methods set up and solve with A. Setup records the
 *    hierarchy construction in the "prec" statistics region, and a repeated
 *    setup recreates the hypre object first. Convergence is the verified L2
 *    relative residual computed once by SolverApplySystem. */
typedef struct hypredrv_Solver_struct hypredrv_Solver;
/* True for SOLVER_PRECON: the method is created and owned by the preconditioner
 * slot, and the solver runtime borrows it (SolverBindPrecon, SolverSetup). */
bool hypredrv_SolverMethodUsesPrecon(solver_t);
/* True for a standalone method that owns its hierarchy (Struct/SStruct). It is
 * rebuilt at every setup and takes no preconditioner object. */
bool hypredrv_SolverMethodOwnsHierarchy(solver_t);
bool hypredrv_SolverOwnsHierarchy(const hypredrv_Solver *);
/* Borrow the preconditioner object a SOLVER_PRECON runtime iterates with, and
 * read its stopping options. Other methods ignore the call. */
void      hypredrv_SolverBindPrecon(hypredrv_Solver *, HYPRE_Precon);
void hypredrv_SolverCreate(MPI_Comm, solver_t, const solver_args *, hypredrv_Solver **);
void      hypredrv_SolverCreateForInterface(MPI_Comm, hypredrv_Interface, solver_t,
                                            const solver_args *, hypredrv_Solver **);
bool      hypredrv_SolverIsStandalone(const hypredrv_Solver *);
void hypredrv_SolverSetupWithReuse(hypredrv_Solver *, HYPRE_Precon, HYPRE_IJMatrix,
                                   HYPRE_IJVector, HYPRE_IJVector, HYPRE_IJVector,
                                   Stats *, int);
void      hypredrv_SolverSetupSystem(hypredrv_Solver *, HYPRE_Precon, HYPRE_Matrix A,
                                     HYPRE_Matrix M, HYPRE_Vector b, HYPRE_Vector x,
                                     HYPRE_Vector reference, Stats *, int skip_precon_setup);
void hypredrv_SolverGetConverged(hypredrv_Solver *, HYPRE_Int *);
void hypredrv_SolverGetFinalRelativeResidualNorm(hypredrv_Solver *, HYPRE_Real *);
void hypredrv_SolverApply(hypredrv_Solver *, HYPRE_IJMatrix, HYPRE_IJVector,
                          HYPRE_IJVector, HYPRE_IJVector, Stats *);
void      hypredrv_SolverApplySystem(hypredrv_Solver *, HYPRE_Matrix, HYPRE_Vector,
                                     HYPRE_Vector, HYPRE_Vector reference, Stats *);
HYPRE_Int hypredrv_SolverSolveOnly(hypredrv_Solver *, HYPRE_IJMatrix, HYPRE_IJVector,
                                   HYPRE_IJVector, HYPRE_IJVector);
void      hypredrv_SolverDestroy(hypredrv_Solver **);
/* Record the verified status of a standalone method: `relative` is the relative
 * L2 residual of the original system after the solve, or negative when it could not
 * be computed. SolverApply does this itself; a caller that solves through
 * SolverSolveOnly (the scaled path) reports the residual it computed. Other
 * methods ignore the call. */
void hypredrv_SolverRecordStandaloneStatus(hypredrv_Solver *, HYPRE_Int iters,
                                           double relative);
/* Change the relative tolerance of a live solver; tol must be finite and in [0, 1).
 * The runtime's private arguments are updated too, so the tolerance survives a
 * hierarchy recreation. */
void hypredrv_SolverSetRelativeTol(hypredrv_Solver *, HYPRE_Real);
/* Change the relative tolerance stored in the arguments used to (re)create solvers. */
void hypredrv_SolverArgsSetRelativeTol(solver_t, solver_args *, HYPRE_Real);

/* Native MGR component callback prefix. Newer hypre also reads readiness
 * immediately after the three callbacks; older releases ignore that field. */
typedef struct
{
   HYPRE_PtrToSolverFcn setup, solve;
   HYPRE_Int (*destroy)(HYPRE_Solver);
   HYPRE_Int is_setup;
} hypredrv_SolverBase;

/* Nested Krylov configuration and lifecycle for MGR components. */
struct NestedKrylovRuntime_struct;
typedef struct NestedKrylov_args_struct
{
   hypredrv_SolverBase base;
   int                 is_set;
   solver_t            solver_method;
   solver_args         solver;

   int         has_precon;
   precon_t    precon_method;
   precon_args precon;

   struct NestedKrylovRuntime_struct *runtime; /* owned; native state stays private */
} NestedKrylov_args;

void hypredrv_NestedKrylovSetDefaultArgs(NestedKrylov_args *);
/* Check the full solver/preconditioner candidate before replacing runtime or
 * owned configuration. Rejection preserves both; an omitted preconditioner
 * retains the existing configuration. */
void hypredrv_NestedKrylovSetArgsFromYAML(NestedKrylov_args *, YAMLnode *);
/* Ensure one runtime exists. Repeated creation preserves its setup and native
 * handles; parsing accepted configuration retires it before publishing changes. */
bool      hypredrv_NestedKrylovCreate(MPI_Comm, NestedKrylov_args *, IntArray *,
                                      HYPRE_IJVector);
HYPRE_Int hypredrv_NestedKrylovSetup(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,
                                     HYPRE_Vector);
HYPRE_Int hypredrv_NestedKrylovSolve(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,
                                     HYPRE_Vector);
void      hypredrv_NestedKrylovDestroy(NestedKrylov_args *);

#endif /* SOLVER_HEADER */
