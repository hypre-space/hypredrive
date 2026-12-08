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
   PRECON_NONE
} precon_t;

typedef struct PreconOperators_struct
{
   HYPRE_IJMatrix             G, C;
   HYPRE_IJVector             coord[3];
   const hypredrv_MatrixSlot *coarse_schur;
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
   };
} precon_args;

/* Operands converted to the preconditioner precision; all NULL while the system's
 * precision matches. hypre keeps the b/x of a setup, so setup_b/x live until the next
 * setup; b/x are per-apply buffers reused across Krylov iterations. A_retired keeps the
 * setup copy a sparsity change replaced: kept MGR components still read it. apply_A
 * converts a matrix other than the setup one (a separate preconditioning matrix) until
 * the next Krylov setup. The *_source members are identities, never dereferenced. */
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
   HYPRE_Precision                precision;
   precon_args                   *args;
   struct Stats_struct           *stats;
   PreconCopies                   copies;
} hypre_Precon;

typedef hypre_Precon *HYPRE_Precon;

uint32_t       hypredrv_PreconSetDiscreteOperator(hypredrv_t *, hypredrv_DiscreteOperator,
                                                  HYPRE_IJMatrix);
uint32_t       hypredrv_PreconSetCoordinates(hypredrv_t *, HYPRE_IJVector, HYPRE_IJVector,
                                             HYPRE_IJVector);
uint32_t       hypredrv_PreconSetCoarseSchur(hypredrv_t *, int, HYPRE_IJMatrix);
StrArray       hypredrv_PreconGetValidKeys(void);
StrIntMapArray hypredrv_PreconGetValidTypeIntMap(void);
void           hypredrv_PreconSetMethodArgs(precon_t, precon_args *, YAMLnode *);
bool           hypredrv_PreconSetArgsFromYAML(precon_args *, YAMLnode *);
void           hypredrv_PreconArgsSetDefaultsForMethod(precon_t, precon_args *);
void      hypredrv_PreconArgsSetDefaultsForName(precon_t, const char *, precon_args *);
void      hypredrv_PreconArgsDestroyOwnedConfig(precon_args *);
void      hypredrv_PreconArgsDestroyRuntimeState(precon_args *);
void      hypredrv_PreconCreate(MPI_Comm, precon_args *, IntArray *, HYPRE_IJVector,
                                HYPRE_Precon *, const Stats *, int, const PreconOperators *);
int       hypredrv_PreconSupportsDevice(const precon_args *, char *, size_t);
int       hypredrv_PreconValidateSetup(HYPRE_Precon, HYPRE_ParCSRMatrix);
HYPRE_Int hypredrv_PreconKrylovSetup(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector,
                                     HYPRE_ParVector);
HYPRE_Int hypredrv_PreconKrylovSolve(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector,
                                     HYPRE_ParVector);
/* Setup callback of a reused preconditioner: hypre's solves read the operator they are
 * handed, so a converted operator must follow the current system's entries. */
HYPRE_Int hypredrv_PreconKrylovReuse(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector,
                                     HYPRE_ParVector);
void      hypredrv_PreconSetup(HYPRE_Precon, HYPRE_IJMatrix);
void hypredrv_PreconApply(HYPRE_Precon, HYPRE_IJMatrix, HYPRE_IJVector, HYPRE_IJVector);
void hypredrv_PreconDestroy(HYPRE_Precon *, const Stats *, int);

#endif /* PRECON_HEADER */
