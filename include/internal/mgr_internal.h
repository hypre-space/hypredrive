/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef MGR_INTERNAL_HEADER
#define MGR_INTERNAL_HEADER

#include <stdbool.h>
#include <stddef.h>
#include "HYPREDRV_config.h" /* HYPREDRV_HAVE_HYPRE_MGRPCD */
#include "internal/field.h"
#include "internal/mgr.h"
#include "internal/solver.h"
#include "internal/stats.h"

typedef enum
{
   MGR_COMPONENT_FRELAX = 0,
   MGR_COMPONENT_GRELAX = 1,
   MGR_COMPONENT_COARSE = 2
} MGRComponentKind;

typedef enum
{
   MGR_METHOD_NONE     = -1,
   MGR_METHOD_AMG      = 0,
   MGR_METHOD_ILU      = 1,
   MGR_METHOD_SPDIRECT = 2,
   MGR_METHOD_FSAI     = 3,
   MGR_METHOD_SCHWARZ  = 4,
   MGR_METHOD_ADS      = 5,
   MGR_METHOD_PCD      = 6,
   MGR_METHOD_COUNT    = 7
} MGRManagedMethod;

typedef struct MGRMethodSpec_struct
{
   MGRManagedMethod        method;
   HYPRE_Int               codes[3];
   const char             *name, *unavail_reason;
   HYPRE_PtrToParSolverFcn setup, solve;
   HYPRE_Int (*destroy)(HYPRE_Solver);
   const FieldSchema *schema;
} MGRMethodSpec;

typedef struct MGRComponent_struct
{
   MGRComponent_args *config;
   HYPRE_Int         *keep;
   HYPRE_Solver      *native;
   NestedKrylov_args *krylov;
   MGRComponentKind   kind;
   int                active_level, original_level, managed;
} MGRComponent;

enum
{
   MGR_MAX_COMPONENTS = (2 * (MAX_MGR_LEVELS - 1)) + 1
};

MGRManagedMethod     hypredrv_MGRResolveMethod(MGRComponentKind, HYPRE_Int);
const MGRMethodSpec *hypredrv_MGRMethodSpecGet(MGRManagedMethod);
bool hypredrv_MGRMethodCreate(MGRManagedMethod, MGRComponent_args *, HYPRE_Solver *,
                              bool);
void hypredrv_MGRReportUnavailableMethod(const char *, MGRManagedMethod, HYPRE_Int);
bool hypredrv_MGRHypreErrorOutstanding(void);
bool hypredrv_MGRAdmitCollective(MPI_Comm, int, int, int, int *, const char *);
bool hypredrv_MGRVerifyCandidate(MPI_Comm, HYPRE_Solver, HYPRE_Int (*)(HYPRE_Solver),
                                 const char *);
const char *hypredrv_MGRLogObjectName(const Stats *);
HYPRE_Int   hypredrv_MGRLevelInterpTypeCompat(HYPRE_Int, const Stats *, int, HYPRE_Int);
void        hypredrv_MGRComponentReuseSetDefaultArgs(MGRComponentReuse_args *);
void        hypredrv_MGRComponentReuseDestroyArgs(MGRComponentReuse_args *);
int         hypredrv_MGRListComponents(MGR_args *, MGRComponent[MGR_MAX_COMPONENTS]);
int         hypredrv_MGRGRelaxUsesUserSmoother(const MGRgrlx_args *);
const char *hypredrv_MGRCoarseSolverTypeName(const MGRcls_args *);
int         hypredrv_MGRBuildDofLabelPresenceMask(const IntArray *, size_t *, size_t *,
                                                  HYPRE_Int **);
int         hypredrv_MGRValidatePointMarkerRows(const MGR_args *, HYPRE_ParCSRMatrix);
int  hypredrv_MGRProjectNestedRBMs(NestedKrylov_args *, MGR_args *, const int *, size_t);
int  hypredrv_MGRProjectNestedRemainingRBMs(NestedKrylov_args *, MGR_args *, int);
bool hypredrv_MGRInstallNestedKrylov(HYPRE_Solver, MGRComponentKind, int, HYPRE_Int,
                                     NestedKrylov_args *);
HYPRE_Int hypredrv_MGRBaseParSolverSetup(HYPRE_Solver, HYPRE_ParCSRMatrix,
                                         HYPRE_ParVector, HYPRE_ParVector);
HYPRE_Int hypredrv_MGRBaseParSolverSolve(HYPRE_Solver, HYPRE_ParCSRMatrix,
                                         HYPRE_ParVector, HYPRE_ParVector);
void      hypredrv_MGRSetFSolverAtLevel(HYPRE_Solver, HYPRE_Solver, HYPRE_Int, HYPRE_Int,
                                        HYPRE_PtrToParSolverFcn, HYPRE_PtrToParSolverFcn);
HYPRE_Solver hypredrv_MGRNestedFRelaxCreate(const MGR_args *, int, const Stats *, int);
void         hypredrv_MGRNestedFRelaxDestroy(HYPRE_Solver *);
#if HYPRE_CHECK_MIN_VERSION(30100, 0)
HYPRE_Solver hypredrv_MGRFRelaxEquilWrapperCreate(MPI_Comm, HYPRE_Solver);
HYPRE_Int    hypredrv_MGRFRelaxEquilWrapperDestroy(HYPRE_Solver);
#endif
#if HYPRE_CHECK_MIN_VERSION(30100, 50)
HYPRE_Solver hypredrv_MGRADSWrapperCreate(const MGR_args *, const ADS_args *);
HYPRE_Int    hypredrv_MGRADSWrapperDestroy(HYPRE_Solver);
#endif
int  hypredrv_MGRFRelaxAttach(MGR_args *, HYPRE_Solver, int, int, const Stats *, int);
void hypredrv_MGRFRelaxDestroySlot(MGR_args *, int, int);
int  hypredrv_MGRGRelaxAttach(MGR_args *, HYPRE_Solver, int, int, const Stats *, int);
void hypredrv_MGRGRelaxDestroy(HYPRE_Solver *);
int  hypredrv_MGRCoarseSolverAttach(MGR_args *, HYPRE_Solver, int, const Stats *, int);

#endif /* MGR_INTERNAL_HEADER */
