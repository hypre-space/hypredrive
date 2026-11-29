/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef PRECON_HEADER
#define PRECON_HEADER

#include <stddef.h>
#include <stdint.h>
#include "internal/ads.h"
#include "internal/algebra.h"
#include "internal/amg.h"
#include "internal/ams.h"
#include "internal/compatibility.h"
#include "internal/field.h"
#include "internal/fsai.h"
#include "internal/ilu.h"
#include "internal/mgr.h"
#include "internal/object_fwd.h"
#include "internal/precon_reuse.h"
#include "internal/slots.h"
#include "internal/utils.h"
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
#include "internal/schwarz.h"
#endif
#include "internal/pfmg.h"
#include "internal/smg.h"
#include "internal/split.h"
#include "internal/ssamg.h"
#include "internal/stats.h"
#include "internal/structured.h"
#include "internal/syspfmg.h"
#include "internal/yaml.h"

/*--------------------------------------------------------------------------
 * Preconditioner types enum
 *--------------------------------------------------------------------------*/

typedef enum precon_type_enum
{
   PRECON_BOOMERAMG,
   PRECON_MGR,
   PRECON_ILU,
   PRECON_FSAI,
   PRECON_AMS,
   PRECON_ADS,
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
   PRECON_SCHWARZ,
#endif
   /* Struct/SStruct multigrid, one cycle per application from a zero guess. */
   PRECON_PFMG,    /* interface: struct */
   PRECON_SMG,     /* interface: struct */
   PRECON_SYSPFMG, /* interface: sstruct */
   PRECON_SPLIT,   /* interface: sstruct */
   PRECON_SSAMG,   /* interface: sstruct */
   PRECON_NONE,
} precon_t;

/*--------------------------------------------------------------------------
 * Operator inputs required by AMS/ADS (discrete gradient, discrete curl, and
 * vertex coordinate vectors). All handles are borrowed (owned by the caller).
 *--------------------------------------------------------------------------*/

typedef struct PreconOperators_struct
{
   HYPRE_IJMatrix G;        /* discrete gradient (AMS, ADS) */
   HYPRE_IJMatrix C;        /* discrete curl (ADS) */
   HYPRE_IJVector coord[3]; /* vertex coordinate vectors (AMS, ADS) */
   const hypredrv_MatrixSlot
      *coarse_schur; /* per-level app-provided MGR coarse operators */
} PreconOperators;

/* Driver operator registration is collective on a live object's communicator,
 * works before parsing, and preserves caller diagnostics. Method-specific
 * implementations remain in their AMS/ADS/MGR modules. */
typedef enum
{
   PRECON_OPERATOR_GRADIENT,
   PRECON_OPERATOR_CURL
} hypredrv_DiscreteOperator;
uint32_t hypredrv_PreconSetDiscreteOperator(hypredrv_t *, hypredrv_DiscreteOperator,
                                            HYPRE_IJMatrix);
uint32_t hypredrv_PreconSetCoordinates(hypredrv_t *, HYPRE_IJVector, HYPRE_IJVector,
                                       HYPRE_IJVector);
uint32_t hypredrv_PreconSetCoarseSchur(hypredrv_t *, int, HYPRE_IJMatrix);

/*--------------------------------------------------------------------------
 * Generic preconditioner arguments struct
 *--------------------------------------------------------------------------*/

typedef struct precon_args_struct
{
   union
   {
      AMG_args  amg;
      MGR_args  mgr;
      ILU_args  ilu;
      FSAI_args fsai;
      AMS_args  ams;
      ADS_args  ads;
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
      Schwarz_args schwarz;
#endif
      PFMG_args    pfmg;
      SMG_args     smg;
      SysPFMG_args syspfmg;
      Split_args   split;
      SSAMG_args   ssamg;
   };
   int reuse;
} precon_args;

/*--------------------------------------------------------------------------
 * Generic preconditioner struct
 *--------------------------------------------------------------------------*/

struct PreconOps_struct;

typedef struct hypre_Precon_struct
{
   HYPRE_Solver main;
   MPI_Comm     comm; /* borrowed from creation, also used for setup preflight */
   precon_t     method;
   const struct PreconOps_struct *ops; /* validated at creation */
   /* Native setup has run, even if it reported failure. MGR teardown uses
    * this ownership fact; distributed workflow readiness is tracked separately. */
   HYPRE_Int setup_called;
   /* For AMS/ADS: 1 when every operator input the method requires (discrete
    * gradient / discrete curl / coordinate vectors) has a native hypre object
    * at create time. Always 1 for methods that need no operator inputs. Setup must abort
    * with a clean error when this is 0, otherwise hypre dereferences NULL. */
   HYPRE_Int operators_ok;
   /* AMG/MGR runtime state belongs to the configuration used at creation.
    * That storage must remain live until this wrapper is destroyed. */
   precon_args         *args;
   struct Stats_struct *stats;
   /* Interface of the method's operands (IJ for every ParCSR method). */
   hypredrv_Interface kind;
   /* Struct/SStruct methods only: the borrowed preconditioning matrix bound at setup.
    * Both Krylov callbacks pass it and ignore the matrix they are handed,
    * because a Struct/SStruct multigrid apply rebinds its finest operator to whatever
    * it receives. Refreshed by every setup; never owned. */
   HYPRE_Matrix bound_matrix;
} hypre_Precon;

typedef hypre_Precon *HYPRE_Precon;

/*--------------------------------------------------------------------------
 * Public prototypes
 *--------------------------------------------------------------------------*/

StrArray       hypredrv_PreconGetValidKeys(void);
StrIntMapArray hypredrv_PreconGetValidTypeIntMap(void);
void           hypredrv_PreconSetDefaultArgs(precon_args *);
/* Initialize fresh method arguments from a real YAML body (including a
 * sequence item); an empty body selects defaults. */
void hypredrv_PreconSetMethodArgs(precon_t, precon_args *, YAMLnode *);
void hypredrv_PreconArgsSetDefaultsForMethod(precon_t, precon_args *);
void hypredrv_PreconArgsSetDefaultsForName(precon_t, const char *, precon_args *);

/* Standalone solver role of the ParCSR methods (`solver: amg`, `solver: ilu`, ...).
 * The method runs on its own, without a Krylov solver, so its stopping options
 * default to those of a solver (max_iter 100, tolerance 1e-6) instead of one
 * application per call. The `...ForSolver` variants apply those defaults before
 * the body is parsed. */
bool hypredrv_PreconMethodCanBeSolver(precon_t);
void hypredrv_PreconSetMethodArgsForSolver(precon_t, precon_args *, YAMLnode *);
void hypredrv_PreconArgsSetDefaultsForNameForSolver(precon_t, const char *,
                                                    precon_args *);
/* The stopping options of a ParCSR method used as a solver, read from and
 * written to the arguments the wrapper was created with. */
void hypredrv_PreconGetStopping(const HYPRE_Precon, HYPRE_Int *max_iter,
                                HYPRE_Real *tolerance);
void hypredrv_PreconArgsSetTolerance(precon_t, precon_args *, HYPRE_Real tolerance);
void hypredrv_PreconSetTolerance(HYPRE_Precon, HYPRE_Real tolerance);
/* Prepare methods whose own bookkeeping does not fit the solver role (FSAI keeps
 * an iteration count only with logging, and its tolerance test is not a relative
 * residual test). Call after creation and before the solve. */
void      hypredrv_PreconEnableIterationCount(HYPRE_Precon);
HYPRE_Int hypredrv_PreconGetNumIterations(HYPRE_Precon, HYPRE_Int *);
void hypredrv_PreconArgsDestroyOwnedConfig(precon_t, precon_args *);
void hypredrv_PreconArgsDestroyRuntimeState(precon_t, precon_args *);
void hypredrv_PreconCreate(MPI_Comm, precon_t, precon_args *, IntArray *, HYPRE_IJVector,
                           HYPRE_Precon *, const Stats *, int, const PreconOperators *);
/* Returns nonzero when the configured preconditioner has a complete device
 * implementation. On failure, writes an actionable description to reason. */
int hypredrv_PreconSupportsDevice(precon_t, const precon_args *, char *reason,
                                  size_t reason_size);

/* Collective setup preflight on the preconditioner's creation communicator.
 * Checks operator inputs and the matrix before any rank enters hypre setup.
 * Returns nonzero only when all ranks may proceed. */
int hypredrv_PreconValidateSetup(HYPRE_Precon, HYPRE_ParCSRMatrix);
/* Setup callbacks follow collective PreconValidateSetup admission. They receive
 * the wrapper so timing and native ownership state apply equally to standalone,
 * ordinary Krylov and nested Krylov setup. */
HYPRE_Int hypredrv_PreconKrylovSetup(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,
                                     HYPRE_Vector);
HYPRE_Int hypredrv_PreconKrylovSolve(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,
                                     HYPRE_Vector);

void hypredrv_PreconSetup(HYPRE_Precon, HYPRE_IJMatrix);
void hypredrv_PreconApply(HYPRE_Precon, HYPRE_IJMatrix, HYPRE_IJVector, HYPRE_IJVector);

/* Interface a method's operands use. PRECON_NONE runs on any interface and
 * reports `any` true. */
hypredrv_Interface hypredrv_PreconMethodInterface(precon_t, bool *any);
const char        *hypredrv_PreconMethodName(precon_t);
/* NULL, or a static description of an invalid option of a Struct/SStruct method. */
const char *hypredrv_PreconArgsProblem(precon_t, const precon_args *);
/* Rank-local admission of the operator for a Struct/SStruct method; NULL when
 * admissible. */
const char *hypredrv_PreconMatrixProblem(precon_t, HYPRE_Matrix);

/* Struct/SStruct (Struct/SStruct) counterparts of ValidateSetup/Setup/Apply.
 * BindMatrix is the collective setup preflight: it rejects a method of another
 * interface or a missing matrix on every rank, then records the borrowed
 * preconditioning matrix. Structured hierarchy setup reads the layouts of real
 * vectors, so SetupSystem takes compatible b/x. ApplySystem starts from a zero
 * guess and requires vectors laid out like the setup vectors. */
int  hypredrv_PreconBindMatrix(HYPRE_Precon, hypredrv_Interface, HYPRE_Matrix);
void hypredrv_PreconSetupSystem(HYPRE_Precon, hypredrv_Interface, HYPRE_Matrix,
                                HYPRE_Vector, HYPRE_Vector);
void hypredrv_PreconApplySystem(HYPRE_Precon, hypredrv_Interface, HYPRE_Matrix,
                                HYPRE_Vector, HYPRE_Vector);
void hypredrv_PreconDestroy(HYPRE_Precon *, const Stats *, int);

#endif /* PRECON_HEADER */
