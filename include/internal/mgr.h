/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef MGR_HEADER
#define MGR_HEADER

#include <stdbool.h>
#include "internal/ads.h"
#include "internal/amg.h"
#include "internal/compatibility.h"
#include "internal/containers.h"
#include "internal/fsai.h"
#include "internal/ilu.h"
#include "internal/precon_reuse.h"
#include "internal/slots.h"
#include "internal/utils.h"
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
#include "internal/schwarz.h"
#endif

struct NestedKrylov_args_struct;
struct Stats_struct;
typedef struct MGR_args_struct MGR_args;

enum
{
   MAX_MGR_LEVELS                 = 32,
   MGR_FRLX_TYPE_CUSTOM_SOLVER_CB = 2,
   MGR_FRLX_TYPE_NESTED_MGR       = 202,
   MGR_GRLX_TYPE_USER_SMOOTHER    = -1,
   MGR_SOLVER_TYPE_SCHWARZ        = 34,
   MGR_SOLVER_TYPE_ADS            = 36,
   MGR_SOLVER_TYPE_PCD            = 100
};

typedef struct MGRComponentReuse_args_struct
{
   int              present, warned_runtime_unsupported;
   int              warned_policy_unsupported, warned_type_unsupported;
   PreconReuse_args args;
} MGRComponentReuse_args;

/* Pressure convection-diffusion (PCD) coarsest-level solver: s Mp^{-1} Fp Ap^{-1}, or
 * s Ap^{-1} Fp Mp^{-1} with apply_order 1, where s is schur_sign. `amg` solves with Ap
 * unless `krylov` is set. It leads, as the AMG options of the component union do.
 * `mass_solver`, if set, solves with Mp in place of the scaling of mass_inv_type. */
typedef struct MGRPCD_args_struct
{
   AMG_args                         amg;
   struct NestedKrylov_args_struct *krylov, *mass_solver;
   HYPRE_Int                        apply_order, mass_inv_type, schur_sign, reuse_ap;
} MGRPCD_args;

typedef struct MGRComponent_args_struct
{
   struct NestedKrylov_args_struct *krylov;
   MGR_args                        *mgr;
   MGRComponentReuse_args           reuse;
   HYPRE_Int                        type, num_sweeps, symmetric_diagonal_scaling;
   int                              use_krylov;
   union
   {
      AMG_args    amg;
      ILU_args    ilu;
      FSAI_args   fsai;
      ADS_args    ads;
      MGRPCD_args pcd;
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      Schwarz_args schwarz;
#endif
   };
} MGRComponent_args;

typedef MGRComponent_args MGRcls_args;
typedef MGRComponent_args MGRfrlx_args;
typedef MGRComponent_args MGRgrlx_args;

typedef struct MGRlvl_args_struct
{
   StackIntArray f_dofs;
   MGRfrlx_args  f_relaxation;
   MGRgrlx_args  g_relaxation;
   HYPRE_Int     prolongation_type, restriction_type, coarse_level_type;
   HYPRE_Int     matched_q, matched_f_backsolve;
} MGRlvl_args;

typedef struct MGRFRelaxSlotMeta_struct
{
   HYPRE_Solver bound_solver;
   HYPRE_Int (*destroy)(HYPRE_Solver);
   int kind, active_level;
} MGRFRelaxSlotMeta;

struct MGR_args_struct
{
   /* max_iter, tolerance and precision lead every method's arguments */
   HYPRE_Int                  max_iter;
   HYPRE_Real                 tolerance;
   HYPRE_Precision            precision;
   IntArray                  *dofmap;
   HYPRE_IJVector             vec_nn;
   uint64_t                   rbm_input_generation;
   const hypredrv_MatrixSlot *coarse_schur;
   const hypredrv_MatrixSlot *pcd_ops; /* Fp, Ap and Mp of the PCD coarsest solver */
   /* Discrete operators of the ADS F-relaxation, at the MGR precision. Borrowed. */
   HYPRE_ParCSRMatrix aux_grad, aux_curl;
   HYPRE_ParVector    aux_coord[3];
   /* coarse_schur operators converted to the MGR precision (NULL where they match).
    * hypre borrows them until hypredrv_MGRDestroy and tells a borrowed coarse matrix by
    * its address, so a refresh keeps each copy's address. */
   HYPRE_ParCSRMatrix coarse_schur_copy[MAX_MGR_LEVELS - 1];
   HYPRE_ParCSRMatrix pcd_copy[3]; /* pcd_ops likewise */
   /* The Ap the cached PCD solver is bound to: an identity, never dereferenced. */
   HYPRE_ParCSRMatrix pcd_ap;
   HYPRE_Real         coarse_th, interp_weight, matched_q_weight;
   MGRlvl_args        level[MAX_MGR_LEVELS - 1];
   MGRcls_args        coarsest_level;
   HYPRE_Solver       csolver;
   HYPRE_Solver       frelax[MAX_MGR_LEVELS - 1], grelax[MAX_MGR_LEVELS - 1];
   MGRFRelaxSlotMeta  frelax_meta[MAX_MGR_LEVELS - 1];
   HYPRE_Int         *point_marker_data;
   size_t             point_marker_size;
   MPI_Comm           comm;
   HYPRE_Int          non_c_to_f, pmax, interp_sweeps, injection_upcycle;
   HYPRE_Int          matched_q_sweeps, num_levels, relax_type;
   HYPRE_Int          print_level, cycle, cycle_smooth_pos, nonglk_max_elmts;
   HYPRE_Int          csolver_type, keep_csolver, num_active_levels;
   HYPRE_Int          keep_frelax[MAX_MGR_LEVELS - 1];
   HYPRE_Int          keep_grelax[MAX_MGR_LEVELS - 1];
   HYPRE_Int          active_level_map[MAX_MGR_LEVELS - 1];
};

static inline int
hypredrv_MGRNumFineLevels(const MGR_args *args)
{
   return (args->num_levels > 0 && args->num_levels <= MAX_MGR_LEVELS)
             ? (int)args->num_levels - 1
             : 0;
}

typedef bool (*MGRTreeVisitFn)(const MGR_args *, void *);

void hypredrv_MGRSetDofmap(MGR_args *, IntArray *);
void hypredrv_MGRSetDofLabels(const DofLabelMap *);
void hypredrv_MGRSetNearNullSpace(MGR_args *, HYPRE_IJVector);
void hypredrv_MGRSetCoarseSchur(MGR_args *, const hypredrv_MatrixSlot *);
void hypredrv_MGRSetPCDOperators(MGR_args *, const hypredrv_MatrixSlot *);
void hypredrv_MGRSetAuxOperators(MGR_args *, HYPRE_ParCSRMatrix G, HYPRE_ParCSRMatrix C,
                                 HYPRE_ParVector const coord[3]);
/* Whether a level of this hierarchy relaxes with ADS, and whether its coarsest solver is
 * PCD. */
bool hypredrv_MGRUsesADS(const MGR_args *);
bool hypredrv_MGRUsesPCD(const MGR_args *);
/* Bring the converted coarse operators up to date with their sources before a setup
 * or a reused application. Collective; false (with an error) when a source is gone or a
 * conversion failed. */
bool hypredrv_MGRRefreshCoarseSchurCopies(MGR_args *);
/* hypre runs a hierarchy at one precision: give every nested component the top one. */
void           hypredrv_MGRArgsForcePrecision(MGR_args *, HYPRE_Precision);
StrIntMapArray hypredrv_MGRCycleGetValidValues(void);
bool           hypredrv_MGRWalkTree(const MGR_args *, MGRTreeVisitFn, void *);
int            hypredrv_MGRHasMatchedSchurGMRES1(const MGR_args *);
int            hypredrv_MGRValidateOuterSolver(const MGR_args *, int, const char *);
void hypredrv_MGRCreate(MPI_Comm, MGR_args *, HYPRE_Solver *, const struct Stats_struct *,
                        int);
/* Before every setup: attaches the PCD operators as the application last passed them.
 * Collective; false (with an error) when it failed. */
bool      hypredrv_MGRPrepareSetup(MGR_args *, HYPRE_Solver);
HYPRE_Int hypredrv_MGRSetup(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector,
                            HYPRE_ParVector);
/* Without reduction levels, a coarsest solver other than BoomerAMG is applied once,
 * without hypre's outer MGR iteration. */
bool      hypredrv_MGRSolveBypassesHypre(const MGR_args *);
HYPRE_Int hypredrv_MGRSolve(MGR_args *, HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector,
                            HYPRE_ParVector);
int  hypredrv_MGRComponentReuseSetupMode(MGR_args *, const struct Stats_struct *, int);
void hypredrv_MGRRefreshComponentsForSetup(MGR_args *, HYPRE_Solver, const IntArray *,
                                           const struct Stats_struct *, int);
void hypredrv_MGRSelectCachedSolversToKeep(MGR_args *, const IntArray *,
                                           const struct Stats_struct *, int);
void hypredrv_MGRCountCachedSolvers(const MGR_args *, int *, int *, int *);
void hypredrv_MGRCountKeepFlags(const MGR_args *, int *, int *, int *);
void hypredrv_MGRDestroyCachedSolvers(MGR_args *, int);
void hypredrv_MGRDestroy(MGR_args *, HYPRE_Solver *, int);
void hypredrv_MGRForgetCachedSolvers(MGR_args *);
void hypredrv_MGRDestroyNestedSolverArgs(MGR_args *);

#endif /* MGR_HEADER */
