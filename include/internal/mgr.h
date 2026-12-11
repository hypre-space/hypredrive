/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef MGR_HEADER
#define MGR_HEADER

#include <stdbool.h>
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
   MGR_SOLVER_TYPE_SCHWARZ        = 34
};

typedef struct MGRComponentReuse_args_struct
{
   int              present, warned_runtime_unsupported;
   int              warned_policy_unsupported, warned_type_unsupported;
   PreconReuse_args args;
} MGRComponentReuse_args;

typedef struct MGRComponent_args_struct
{
   struct NestedKrylov_args_struct *krylov;
   MGR_args                        *mgr;
   MGRComponentReuse_args           reuse;
   HYPRE_Int                        type, num_sweeps, symmetric_diagonal_scaling;
   int                              use_krylov;
   union
   {
      AMG_args  amg;
      ILU_args  ilu;
      FSAI_args fsai;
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
   HYPRE_Int      max_iter; /* max_iter and tolerance lead every method's arguments */
   HYPRE_Real     tolerance;
   IntArray      *dofmap;
   HYPRE_IJVector vec_nn;
   uint64_t       rbm_input_generation;
   const hypredrv_MatrixSlot *coarse_schur;
   HYPRE_Real                 coarse_th, interp_weight, matched_q_weight;
   MGRlvl_args                level[MAX_MGR_LEVELS - 1];
   MGRcls_args                coarsest_level;
   HYPRE_Solver               csolver;
   HYPRE_Solver               frelax[MAX_MGR_LEVELS - 1], grelax[MAX_MGR_LEVELS - 1];
   MGRFRelaxSlotMeta          frelax_meta[MAX_MGR_LEVELS - 1];
   HYPRE_Int                 *point_marker_data;
   size_t                     point_marker_size;
   MPI_Comm                   comm;
   HYPRE_Int                  non_c_to_f, pmax, interp_sweeps, injection_upcycle;
   HYPRE_Int                  matched_q_sweeps, num_levels, relax_type;
   HYPRE_Int                  print_level, cycle, cycle_smooth_pos, nonglk_max_elmts;
   HYPRE_Int                  csolver_type, keep_csolver, num_active_levels;
   HYPRE_Int                  keep_frelax[MAX_MGR_LEVELS - 1];
   HYPRE_Int                  keep_grelax[MAX_MGR_LEVELS - 1];
   HYPRE_Int                  active_level_map[MAX_MGR_LEVELS - 1];
};

static inline int
hypredrv_MGRNumFineLevels(const MGR_args *args)
{
   return (args->num_levels > 0 && args->num_levels <= MAX_MGR_LEVELS)
             ? (int)args->num_levels - 1
             : 0;
}

typedef bool (*MGRTreeVisitFn)(const MGR_args *, void *);

void           hypredrv_MGRSetDofmap(MGR_args *, IntArray *);
void           hypredrv_MGRSetDofLabels(const DofLabelMap *);
void           hypredrv_MGRSetNearNullSpace(MGR_args *, HYPRE_IJVector);
void           hypredrv_MGRSetCoarseSchur(MGR_args *, const hypredrv_MatrixSlot *);
StrIntMapArray hypredrv_MGRCycleGetValidValues(void);
bool           hypredrv_MGRWalkTree(const MGR_args *, MGRTreeVisitFn, void *);
int            hypredrv_MGRHasMatchedSchurGMRES1(const MGR_args *);
int            hypredrv_MGRValidateOuterSolver(const MGR_args *, int, const char *);
void hypredrv_MGRCreate(MPI_Comm, MGR_args *, HYPRE_Solver *, const struct Stats_struct *,
                        int);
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
