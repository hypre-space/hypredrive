/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef LINSYS_HEADER
#define LINSYS_HEADER

#include <stddef.h>
#include "HYPRE.h"
#include "HYPRE_IJ_mv.h"
#include "HYPRE_krylov.h"
#include "HYPRE_parcsr_mv.h"
#include "HYPRE_utilities.h"
#include "internal/compatibility.h"
#include "internal/containers.h"
#include "internal/eigspec.h"
#include "internal/field.h"
#include "internal/object_fwd.h"
#include "internal/stats.h"
#include "internal/yaml.h"

typedef enum PrintSystemType_enum
{
   PRINT_SYSTEM_TYPE_ALL = 0,
   PRINT_SYSTEM_TYPE_EVERY_N_SYSTEMS,
   PRINT_SYSTEM_TYPE_EVERY_N_TIMESTEPS,
   PRINT_SYSTEM_TYPE_IDS,
   PRINT_SYSTEM_TYPE_RANGES,
   PRINT_SYSTEM_TYPE_ITERATIONS_OVER,
   PRINT_SYSTEM_TYPE_SETUP_TIME_OVER,
   PRINT_SYSTEM_TYPE_SOLVE_TIME_OVER,
   PRINT_SYSTEM_TYPE_SELECTORS
} PrintSystemType;

typedef enum PrintSystemStageBits_enum
{
   PRINT_SYSTEM_STAGE_BUILD_BIT = 1 << 0,
   PRINT_SYSTEM_STAGE_SETUP_BIT = 1 << 1,
   PRINT_SYSTEM_STAGE_APPLY_BIT = 1 << 2
} PrintSystemStageBits;

typedef enum PrintSystemStageId_enum
{
   PRINT_SYSTEM_STAGE_BUILD = 0,
   PRINT_SYSTEM_STAGE_SETUP = 1,
   PRINT_SYSTEM_STAGE_APPLY = 2
} PrintSystemStageId;

typedef enum PrintSystemBasis_enum
{
   PRINT_SYSTEM_BASIS_LINEAR_SYSTEM = 0,
   PRINT_SYSTEM_BASIS_TIMESTEP,
   PRINT_SYSTEM_BASIS_LEVEL,
   PRINT_SYSTEM_BASIS_ITERATIONS,
   PRINT_SYSTEM_BASIS_SETUP_TIME,
   PRINT_SYSTEM_BASIS_SOLVE_TIME
} PrintSystemBasis;

typedef enum PrintSystemArtifactBits_enum
{
   PRINT_SYSTEM_ARTIFACT_MATRIX   = 1 << 0,
   PRINT_SYSTEM_ARTIFACT_PRECMAT  = 1 << 1,
   PRINT_SYSTEM_ARTIFACT_RHS      = 1 << 2,
   PRINT_SYSTEM_ARTIFACT_X0       = 1 << 3,
   PRINT_SYSTEM_ARTIFACT_XREF     = 1 << 4,
   PRINT_SYSTEM_ARTIFACT_SOLUTION = 1 << 5,
   PRINT_SYSTEM_ARTIFACT_DOFMAP   = 1 << 6,
   PRINT_SYSTEM_ARTIFACT_METADATA = 1 << 7
} PrintSystemArtifactBits;

typedef struct IntRange_struct
{
   int begin, end;
} IntRange;

typedef struct IntRangeArray_struct
{
   IntRange *data;
   size_t    size;
} IntRangeArray;

typedef struct
{
   int           every;
   double        threshold;
   IntArray     *ids;
   IntRangeArray ranges;
} PrintSystemSelection;

typedef struct DumpSelector_args_struct
{
   int                  basis, level;
   PrintSystemSelection selection;
} DumpSelector_args;

typedef struct PrintSystem_args_struct
{
   int                  enabled, type, stage_mask, artifacts;
   char                 output_dir[MAX_FILENAME_LENGTH];
   int                  overwrite, next_dump_index, overwrite_prepared;
   PrintSystemSelection selection;
   DumpSelector_args   *selectors;
   size_t               num_selectors;
} PrintSystem_args;

typedef struct PrintSystemContext_struct
{
   int    stage, system_index, timestep_index, last_iter;
   int    variant_index, repetition_index, stats_ls_id;
   double last_setup_time, last_solve_time;
   int    level_ids[STATS_MAX_LEVELS];
} PrintSystemContext;

typedef struct LS_args_struct
{
   char      dirname[MAX_FILENAME_LENGTH], sequence_filename[MAX_FILENAME_LENGTH];
   char      precmat_sequence_filename[MAX_FILENAME_LENGTH];
   char      matrix_filename[MAX_FILENAME_LENGTH], matrix_basename[MAX_FILENAME_LENGTH];
   char      precmat_filename[MAX_FILENAME_LENGTH], precmat_basename[MAX_FILENAME_LENGTH];
   char      rhs_filename[MAX_FILENAME_LENGTH], rhs_basename[MAX_FILENAME_LENGTH];
   char      x0_filename[MAX_FILENAME_LENGTH], sol_filename[MAX_FILENAME_LENGTH];
   char      xref_filename[MAX_FILENAME_LENGTH], xref_basename[MAX_FILENAME_LENGTH];
   char      timestep_filename[MAX_FILENAME_LENGTH];
   char      dofmap_filename[MAX_FILENAME_LENGTH], dofmap_basename[MAX_FILENAME_LENGTH];
   HYPRE_Int digits_suffix, init_suffix, last_suffix, precmat_sequence_system_id;
   IntArray *set_suffix;
   HYPRE_Int init_guess_mode, rhs_mode, type, exec_policy, num_systems;
   HYPRE_Int iface; /* hypredrv_Interface; YAML key `interface` */
   PrintSystem_args print_system;
   EigSpec_args     eigspec;
   DofLabelMap     *dof_labels;
} LS_args;

typedef enum
{
   GUESS_REPLACE,
   GUESS_ENSURE_SOLUTION
} hypredrv_GuessUpdate;

typedef enum
{
   DOFMAP_FROM_ARRAY,
   DOFMAP_INTERLEAVED,
   DOFMAP_CONTIGUOUS,
   DOFMAP_FROM_INPUT
} hypredrv_DofmapSource;

enum
{
   HYPREDRV_PART_INDICES = 1,
   HYPREDRV_PART_VALUES  = 2
};

typedef struct
{
   uint64_t    nrows, nnz, index_size, value_size;
   void       *rows, *cols, *vals;
   const char *label;
} hypredrv_IJMatrixMemPart;

typedef struct
{
   void    *ctx;
   uint32_t nparts;
   int (*load)(void *ctx, uint32_t p, int want, hypredrv_IJMatrixMemPart *part);
} hypredrv_IJMatrixPartSource;

typedef struct
{
   uint64_t    nrows, value_size;
   void       *vals;
   const char *label;
} hypredrv_IJVectorMemPart;

typedef struct
{
   void    *ctx;
   uint32_t nparts;
   int (*load)(void *ctx, uint32_t p, int want_values, hypredrv_IJVectorMemPart *part);
} hypredrv_IJVectorPartSource;

StrArray       hypredrv_LinearSystemGetValidKeys(void);
StrIntMapArray hypredrv_LinearSystemGetValidValues(const char *);
StrArray       hypredrv_PrintSystemGetValidKeys(void);
StrArray       hypredrv_PrintSystemSelectorGetValidKeys(void);
StrIntMapArray hypredrv_PrintSystemGetValidValues(const char *);

void hypredrv_PrintSystemSetDefaultArgs(PrintSystem_args *);
void hypredrv_PrintSystemDestroyArgs(PrintSystem_args *);
void hypredrv_PrintSystemSetArgs(void *, YAMLnode *);
int  hypredrv_PrintSystemNeedsTimestepSchedule(const PrintSystem_args *);

uint32_t hypredrv_LinearSystemSetAuxVectorFromArray(hypredrv_t *, const char *, int, int,
                                                    const HYPRE_Complex *);
uint32_t hypredrv_LinearSystemSetNullSpaceFromVector(hypredrv_t *, HYPRE_IJVector);
uint32_t hypredrv_LinearSystemSetNullSpaceModes(hypredrv_t *, bool, int, int,
                                                const HYPRE_Complex *);
void     hypredrv_LinearSystemProjectOutNullSpace(HYPRE_IJVector, int, HYPRE_IJVector);
void     hypredrv_LinearSystemSetNumSystems(LS_args *);
int      hypredrv_LinearSystemGetSuffix(const LS_args *, int ls_id);
void     hypredrv_LinearSystemSetArgsFromYAML(LS_args *, YAMLnode *);
uint32_t hypredrv_LinearSystemReadMatrix(hypredrv_t *);
uint32_t hypredrv_LinearSystemSetMatrix(hypredrv_t *, HYPRE_Matrix);
uint32_t hypredrv_LinearSystemSetMatrixFromCSR(hypredrv_t *, HYPRE_BigInt, HYPRE_BigInt,
                                               const HYPRE_BigInt *, const HYPRE_BigInt *,
                                               const HYPRE_Real *);
uint32_t hypredrv_LinearSystemSetRHSFromArray(hypredrv_t *, HYPRE_BigInt, HYPRE_BigInt,
                                              const HYPRE_Real *);
uint32_t hypredrv_LinearSystemSetRHS(hypredrv_t *, HYPRE_Vector);
uint32_t hypredrv_LinearSystemSetReferenceSolution(hypredrv_t *, HYPRE_Vector);
uint32_t hypredrv_LinearSystemSetSolution(hypredrv_t *, HYPRE_Vector);
uint32_t hypredrv_LinearSystemSetInitialGuess(hypredrv_t *, hypredrv_GuessUpdate,
                                              HYPRE_Vector);
uint32_t hypredrv_LinearSystemResetInitialGuess(hypredrv_t *);
void hypredrv_LinearSystemLogBlockFrobenius(MPI_Comm, HYPRE_IJMatrix, const IntArray *,
                                            const DofLabelMap *, const char *, int);
uint32_t hypredrv_LinearSystemSetPrecMatrix(hypredrv_t *, HYPRE_Matrix);
uint32_t hypredrv_LinearSystemSetDofmap(hypredrv_t *, hypredrv_DofmapSource, int, int,
                                        const int *);

uint32_t hypredrv_IJMatrixValidate(HYPRE_IJMatrix, const char *);
uint32_t hypredrv_IJVectorValidate(HYPRE_IJVector, bool single_comp, const char *label,
                                   HYPRE_ParVector *par_out);
bool hypredrv_IJVectorLayoutsMatch(HYPRE_IJVector a, HYPRE_IJVector b, const char *label);
HYPRE_ParCSRMatrix hypredrv_IJMatrixParCSR(HYPRE_IJMatrix);
HYPRE_ParVector    hypredrv_IJVectorParVector(HYPRE_IJVector);
HYPRE_ParVector    hypredrv_IJVectorRequireLocal(HYPRE_IJVector, const char *);
HYPRE_Int          hypredrv_IJMatrixCreateTyped(MPI_Comm, HYPRE_BigInt, HYPRE_BigInt,
                                                HYPRE_IJMatrix *);
HYPRE_Int          hypredrv_IJVectorCreateTyped(MPI_Comm, HYPRE_BigInt, HYPRE_BigInt,
                                                HYPRE_IJVector *);
HYPRE_Int          hypredrv_IJVectorCreateParCSR(MPI_Comm, HYPRE_BigInt, HYPRE_BigInt,
                                                 HYPRE_MemoryLocation, HYPRE_IJVector *);
HYPRE_Int          hypredrv_SyncDeviceStream(void);
HYPRE_Complex     *hypredrv_IJVectorData(HYPRE_IJVector, HYPRE_MemoryLocation);
uint32_t           hypredrv_LinearSystemGetSolutionValues(hypredrv_t *, HYPRE_Complex **,
                                                          HYPRE_MemoryLocation *);
uint32_t           hypredrv_LinearSystemCopySolutionValues(hypredrv_t *, HYPRE_BigInt,
                                                           HYPRE_Complex *);
void hypredrv_LinearSystemComputeVectorNorm(HYPRE_IJVector, const char *, double *);
void hypredrv_LinearSystemComputeErrorNorm(HYPRE_IJVector, HYPRE_IJVector, const char *,
                                           double *);
MPI_Comm  hypredrv_IJVectorComm(HYPRE_IJVector);
HYPRE_Int hypredrv_ParCSRMatrixMigrate(HYPRE_ParCSRMatrix, HYPRE_MemoryLocation);
HYPRE_Int hypredrv_IJMatrixMigrate(HYPRE_IJMatrix, HYPRE_MemoryLocation);
HYPRE_Int hypredrv_IJVectorMigrate(HYPRE_IJVector, HYPRE_MemoryLocation);
MPI_Comm  hypredrv_IJSystemComm(HYPRE_IJMatrix A, HYPRE_IJVector b, HYPRE_IJVector x);
/* Initialize *work to NULL on every rank. Reuse it only with the same system
 * and destroy it after the last norm. */
void hypredrv_LinearSystemComputeResidualNormWork(HYPRE_IJMatrix, HYPRE_IJVector,
                                                  HYPRE_IJVector, const char *,
                                                  HYPRE_IJVector *, double *);
void hypredrv_LinearSystemLogBlockResidualNorms(MPI_Comm, HYPRE_IJMatrix, HYPRE_IJVector,
                                                HYPRE_IJVector, const IntArray *,
                                                const DofLabelMap *, const char *, int);
void hypredrv_LinearSystemPrintData(MPI_Comm, LS_args *, HYPRE_IJMatrix, HYPRE_IJVector,
                                    const IntArray *);
uint32_t hypredrv_LinearSystemDumpScheduled(MPI_Comm, LS_args *, HYPRE_IJMatrix,
                                            HYPRE_IJMatrix, HYPRE_IJVector,
                                            HYPRE_IJVector, HYPRE_IJVector,
                                            HYPRE_IJVector, const IntArray *,
                                            const PrintSystemContext *, const char *);

long long int hypredrv_LinearSystemMatrixGetNumRows(HYPRE_IJMatrix);
long long int hypredrv_LinearSystemMatrixGetNumNonzeros(HYPRE_IJMatrix);
uint32_t      hypredrv_LinearSystemLoadTimestepSchedule(const char *, IntArray **,
                                                        IntArray **);
void          hypredrv_IJVectorReadMultipartBinary(const char *, MPI_Comm, uint64_t,
                                                   HYPRE_MemoryLocation, HYPRE_IJVector *);
void          hypredrv_IJMatrixReadMultipartBinary(const char *, MPI_Comm, uint64_t,
                                                   HYPRE_MemoryLocation, HYPRE_IJMatrix *);
bool          hypredrv_PartLoadCheck(int loaded, const char *what, uint32_t p);
void hypredrv_IJMatrixBuildFromSource(MPI_Comm, const hypredrv_IJMatrixPartSource *,
                                      HYPRE_MemoryLocation, HYPRE_IJMatrix *);
void hypredrv_IJVectorBuildFromSource(MPI_Comm, const hypredrv_IJVectorPartSource *,
                                      HYPRE_MemoryLocation, HYPRE_IJVector *);

#endif /* LINSYS_HEADER */
