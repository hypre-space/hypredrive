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
#include "internal/amg.h"
#include "internal/ams.h"
#include "internal/compatibility.h"
#include "internal/field.h"
#include "internal/fsai.h"
#include "internal/ilu.h"
#include "internal/mgr.h"
#include "internal/object_fwd.h"
#include "internal/precision.h"
#include "internal/precon_reuse.h"
#include "internal/slots.h"
#include "internal/utils.h"
#if HYPRE_CHECK_MIN_VERSION(30100, 55)
#include "internal/schwarz.h"
#endif
#include "internal/stats.h"
#include "internal/structured.h"
#include "internal/yaml.h"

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
   /* Struct/SStruct multigrid, in hypredrv_StructuredMethod order */
   PRECON_PFMG,
   PRECON_SMG,
   PRECON_SYSPFMG,
   PRECON_SPLIT,
   PRECON_SSAMG,
   PRECON_NONE
} precon_t;

/* The Struct/SStruct method behind a preconditioner method, if any. */
static inline bool
hypredrv_PreconStructured(precon_t method, hypredrv_StructuredMethod *structured)
{
   if (method < PRECON_PFMG || method > PRECON_SSAMG) return false;
   if (structured) *structured = (hypredrv_StructuredMethod)(method - PRECON_PFMG);
   return true;
}

/* Whether the method runs on handles of `kind`: ParCSR methods on IJ, Struct/SStruct
 * methods on their own interface, none on any. */
static inline bool
hypredrv_PreconRunsOn(precon_t method, hypredrv_Interface kind)
{
   hypredrv_StructuredMethod structured = STRUCTURED_PFMG;
   if (method == PRECON_NONE) return true;
   return (bool)(hypredrv_PreconStructured(method, &structured)
                    ? hypredrv_StructuredInterface(structured) == kind
                    : kind == HYPREDRV_INTERFACE_IJ);
}

typedef struct PreconOperators_struct
{
   HYPRE_IJMatrix             G, C;
   HYPRE_IJVector             coord[3];
   const hypredrv_MatrixSlot *coarse_schur;
   const hypredrv_MatrixSlot *pcd; /* Fp, Ap, Mp */
} PreconOperators;

typedef enum
{
   PRECON_OPERATOR_GRADIENT,
   PRECON_OPERATOR_CURL
} hypredrv_DiscreteOperator;

typedef struct precon_args_struct
{
   precon_t method;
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
      hypredrv_StructuredArgs structured;
   };
} precon_args;

/* Operands converted to the preconditioner precision; all NULL while the system's
 * precision matches. hypre keeps the b/x of a setup, so setup_b/x live until the next
 * setup; b/x are per-apply buffers reused across Krylov iterations. A_retired keeps the
 * setup copy that sparsity changes replaced until the next setup: hypre may read it.
 * apply_A converts a matrix other than the setup one (a separate preconditioning matrix)
 * until the next Krylov setup. The *_source members are identities, never dereferenced.
 */
typedef struct
{
   HYPRE_ParCSRMatrix A, A_retired, apply_A, G, C;
   HYPRE_ParCSRMatrix A_source, apply_A_source;
   HYPRE_ParVector    coord[3], b, x, setup_b, setup_x;
} PreconCopies;

struct PreconOps_struct;

typedef struct hypre_Precon_struct
{
   HYPRE_Solver                   main;
   MPI_Comm                       comm;
   const struct PreconOps_struct *ops;
   HYPRE_Int                      setup_called, operators_ok;
   /* The PCD operators changed after the last setup: set up again before the next apply,
    * whatever the reuse policy decides. */
   HYPRE_Int            operators_changed;
   HYPRE_Precision      precision;
   precon_args         *args;
   struct Stats_struct *stats;
   PreconCopies         copies;
   /* Struct/SStruct methods: the preconditioning matrix of the last setup. A Krylov
    * solver hands its own operator to the callbacks, and a Struct/SStruct multigrid
    * apply would rebind its finest level to it, so both use this one. Borrowed. */
   HYPRE_Matrix bound;
   /* AMS, ADS and MGR: the operators of creation, to recreate the object or to set it up
    * again. Borrowed: replacing one destroys the preconditioner, except for the PCD
    * operators, which are read again at every setup. */
   PreconOperators operators;
} hypre_Precon;

typedef hypre_Precon *HYPRE_Precon;

uint32_t       hypredrv_PreconSetDiscreteOperator(hypredrv_t *, hypredrv_DiscreteOperator,
                                                  HYPRE_IJMatrix);
uint32_t       hypredrv_PreconSetCoordinates(hypredrv_t *, HYPRE_IJVector, HYPRE_IJVector,
                                             HYPRE_IJVector);
uint32_t       hypredrv_PreconSetCoarseSchur(hypredrv_t *, int, HYPRE_IJMatrix);
uint32_t       hypredrv_PreconSetPCDOperators(hypredrv_t *, HYPRE_IJMatrix Fp,
                                              HYPRE_IJMatrix Ap, HYPRE_IJMatrix Mp);
StrArray       hypredrv_PreconGetValidKeys(void);
StrIntMapArray hypredrv_PreconGetValidTypeIntMap(void);
void           hypredrv_PreconSetMethodArgs(precon_t, precon_args *, YAMLnode *);
bool           hypredrv_PreconSetArgsFromYAML(precon_args *, YAMLnode *);
void           hypredrv_PreconArgsSetDefaultsForMethod(precon_t, precon_args *);
void hypredrv_PreconArgsSetDefaultsForName(precon_t, const char *, precon_args *);
void hypredrv_PreconArgsDestroyOwnedConfig(precon_args *);
void hypredrv_PreconArgsDestroyRuntimeState(precon_args *);
void hypredrv_PreconCreate(MPI_Comm, precon_args *, IntArray *, HYPRE_IJVector,
                           HYPRE_Precon *, const Stats *, int, const PreconOperators *);
int  hypredrv_PreconSupportsDevice(const precon_args *, char *, size_t);
/* Collective preflight of a setup. `matrix` is the operand hypre receives: the
 * ParCSR object of an IJ matrix, or a Struct/SStruct matrix itself. */
int hypredrv_PreconValidateSetup(HYPRE_Precon, HYPRE_Matrix matrix);
/* Krylov callbacks; operands as for hypredrv_PreconValidateSetup. */
HYPRE_Int hypredrv_PreconKrylovSetup(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,
                                     HYPRE_Vector);
HYPRE_Int hypredrv_PreconKrylovSolve(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,
                                     HYPRE_Vector);
/* Setup callback of a reused preconditioner: hypre's solves read the operator they are
 * handed, so a converted operator must follow the current system's entries. */
HYPRE_Int hypredrv_PreconKrylovReuse(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,
                                     HYPRE_Vector);
/* Standalone setup and application on attached handles (IJ for ParCSR methods).
 * A Struct/SStruct setup reads the layouts of b and x; an application starts from a
 * zero x. */
void hypredrv_PreconSetup(HYPRE_Precon, HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x);
void hypredrv_PreconApply(HYPRE_Precon, HYPRE_Matrix A, HYPRE_Vector b, HYPRE_Vector x);
void hypredrv_PreconDestroy(HYPRE_Precon *, const Stats *, int);

/* ParCSR methods as standalone solvers (`solver: amg`): a solver's stopping options
 * (max_iter 100, tolerance 1e-6) before the body, the live tolerance, and the
 * iteration count of the last solve. */
bool      hypredrv_PreconRunsAsSolver(precon_t);
void      hypredrv_PreconArgsSetSolver(precon_t, const char *name, precon_args *,
                                       YAMLnode *body);
void      hypredrv_PreconSetTolerance(HYPRE_Precon, HYPRE_Real);
void      hypredrv_PreconPrepareSolver(HYPRE_Precon);
HYPRE_Int hypredrv_PreconGetNumIterations(HYPRE_Precon, HYPRE_Int *);

#endif /* PRECON_HEADER */
