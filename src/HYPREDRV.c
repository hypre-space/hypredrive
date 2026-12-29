/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "internal/args.h"
#include "internal/containers.h"
#include "internal/info.h"
#include "internal/linsys.h"
#include "internal/presets.h"
#include "internal/scaling.h"
#include "internal/stats.h"
#include "internal/utils.h"
#ifdef HYPREDRV_ENABLE_CALIPER
#include <caliper/cali.h>
#endif

#undef PACKAGE_NAME
#undef PACKAGE_BUGREPORT
#undef PACKAGE_STRING
#undef PACKAGE_TARNAME
#undef PACKAGE_URL
#undef PACKAGE_VERSION

#include "HYPREDRV.h"
#include "HYPREDRV_utils.h"
#include "logging.h"
#include "object.h"

#define HYPREDRV_CHECK_INIT()                                         \
   do                                                                 \
   {                                                                  \
      hypredrv_ErrorStateReset();                                     \
      if (hypredrv_ObjectCheckInit()) return hypredrv_ErrorCodeGet(); \
   } while (0)

#define HYPREDRV_API_ENTER()                                                  \
   do                                                                         \
   {                                                                          \
      hypredrv_ErrorStateReset();                                             \
      if (hypredrv_ObjectCheckLive(hypredrv)) return hypredrv_ErrorCodeGet(); \
   } while (0)

#define HYPREDRV_CHECK_ARGS()                                                      \
   do                                                                              \
   {                                                                               \
      if (!hypredrv->iargs)                                                        \
         return hypredrv_ErrorFail(                                                \
            ERROR_INVALID_VAL,                                                     \
            "%s: input arguments not parsed (call HYPREDRV_InputArgsParse first)", \
            __func__);                                                             \
   } while (0)

/* IJ-only entry points under a Struct/SStruct interface: an actionable error, plus a bit
 * no IJ path of these calls sets, by which the language bridges recognize the rejection
 * (internal/bridge_interface.h). */
#define HYPREDRV_REQUIRE_IJ()                                                    \
   do                                                                            \
   {                                                                             \
      if (!hypredrv_InterfaceIsStructured(hypredrv->iface)) break;               \
      hypredrv_ErrorCodeSet(ERROR_UNEXPECTED_VAL);                               \
      hypredrv_ErrorFail(ERROR_INVALID_VAL,                                      \
                         "%s is not supported with linear_system.interface: %s " \
                         "(it requires interface: ij)",                          \
                         __func__, hypredrv_InterfaceName(hypredrv->iface));     \
      return hypredrv_ErrorCodeGet();                                            \
   } while (0)

#define HYPREDRV_FWD_IJ(sig, call) \
   uint32_t sig                    \
   {                               \
      HYPREDRV_API_ENTER();        \
      HYPREDRV_REQUIRE_IJ();       \
      return (call);               \
   }

#define HYPREDRV_INIT_VOID(sig, call) \
   uint32_t sig                       \
   {                                  \
      HYPREDRV_CHECK_INIT();          \
      (call);                         \
      return hypredrv_ErrorCodeGet(); \
   }

#define HYPREDRV_FWD(sig, call) \
   uint32_t sig                 \
   {                            \
      HYPREDRV_API_ENTER();     \
      return (call);            \
   }

#define HYPREDRV_FWD_VOID(sig, call)  \
   uint32_t sig                       \
   {                                  \
      HYPREDRV_API_ENTER();           \
      (call);                         \
      return hypredrv_ErrorCodeGet(); \
   }

#define HYPREDRV_GET_IARG(fn, param, expr)                            \
   uint32_t fn(HYPREDRV_t hypredrv, int *param)                       \
   {                                                                  \
      HYPREDRV_API_ENTER();                                           \
      HYPREDRV_CHECK_ARGS();                                          \
      if (!param) return hypredrv_ErrorFail(ERROR_INVALID_VAL, NULL); \
      *(param) = (expr);                                              \
      return hypredrv_ErrorCodeGet();                                 \
   }

#define HYPREDRV_GET_HANDLE(fn, type, out_name, slot)                                 \
   uint32_t fn(HYPREDRV_t hypredrv, type *out_name)                                   \
   {                                                                                  \
      HYPREDRV_API_ENTER();                                                           \
      if (!(out_name) || !(slot)) return hypredrv_ErrorFail(ERROR_INVALID_VAL, NULL); \
      *(out_name) = (type)(slot);                                                     \
      return hypredrv_ErrorCodeGet();                                                 \
   }

#define HYPREDRV_GET_STAT(fn, type, param, getter)                                       \
   uint32_t fn(HYPREDRV_t hypredrv, type *param)                                         \
   {                                                                                     \
      HYPREDRV_API_ENTER();                                                              \
      if (!(param))                                                                      \
         return hypredrv_ErrorFail(ERROR_INVALID_VAL, #param " pointer cannot be NULL"); \
      *(param) = (getter)(hypredrv->stats);                                              \
      return hypredrv_ErrorCodeGet();                                                    \
   }

#define HYPREDRV_PRESET_REG(fn, kind)                                     \
   uint32_t fn(const char *name, const char *yaml_text, const char *help) \
   {                                                                      \
      hypredrv_ErrorStateReset();                                         \
      return hypredrv_PresetRegisterTyped(name, yaml_text, help, (kind)); \
   }

#define HYPREDRV_NS_SET(fn, exact)                                                  \
   uint32_t fn(HYPREDRV_t hypredrv, int num_entries, int num_components,            \
               const HYPRE_Complex *values)                                         \
   {                                                                                \
      HYPREDRV_API_ENTER();                                                         \
      HYPREDRV_REQUIRE_IJ();                                                        \
      HYPREDRV_CHECK_ARGS();                                                        \
      return hypredrv_LinearSystemSetNullSpaceModes(hypredrv, (exact), num_entries, \
                                                    num_components, values);        \
   }

#define HYPREDRV_SOLVER_QUERY(fn, out_t, param, h_t, call)                               \
   uint32_t fn(HYPREDRV_t hypredrv, out_t *param)                                        \
   {                                                                                     \
      HYPREDRV_API_ENTER();                                                              \
      if (!(param))                                                                      \
         return hypredrv_ErrorFail(ERROR_INVALID_VAL, #param " pointer cannot be NULL"); \
      if (!hypredrv->solver)                                                             \
         return hypredrv_ErrorFail(                                                      \
            ERROR_INVALID_SOLVER,                                                        \
            "No linear solver is available; call HYPREDRV_LinearSolverApply first");     \
      h_t tmp = 0;                                                                       \
      (call)(hypredrv->solver, &tmp);                                                    \
      *(param) = (out_t)tmp;                                                             \
      return hypredrv_ErrorCodeGet();                                                    \
   }

uint32_t
HYPREDRV_Initialize(void)
{
   hypredrv_ErrorStateReset();
   hypredrv_LogInitializeFromEnv();
   HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "HYPREDRV_Initialize begin");
   hypredrv_ObjectInitialize();
   HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "HYPREDRV_Initialize end (code=0x0)");
   return ERROR_NONE;
}

uint32_t
HYPREDRV_Finalize(void)
{
   hypredrv_ErrorStateReset();
   HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "HYPREDRV_Finalize begin");
   hypredrv_ObjectFinalize();
#ifdef HYPREDRV_ENABLE_CALIPER
   cali_flush(0);
#endif
   uint32_t code = hypredrv_ErrorCodeGet();
   HYPREDRV_LOG_COMMF(1, MPI_COMM_WORLD, NULL, 0, "HYPREDRV_Finalize end (code=0x%x)",
                      code);
   return code;
}

void
HYPREDRV_ErrorCodeDescribe(uint32_t error_code)
{
   if (!error_code) return;
   hypredrv_ErrorCodeDescribe(error_code);
   hypredrv_ErrorMsgPrint();
   hypredrv_ErrorMsgClear();
   hypredrv_ErrorBacktracePrint();
}

void
HYPREDRV_ErrorCodeClear(void)
{
   hypredrv_ErrorStateReset();
}

void
HYPREDRV_SafeCallHandleError(uint32_t error_code, MPI_Comm comm, const char *file,
                             int line, const char *func)
{
   hypredrv_SafeCallHandleError(error_code, comm, file, line, func);
}

uint32_t
HYPREDRV_ErrorInvalidValue(const char *message)
{
   hypredrv_ErrorStateReset();
   return message ? hypredrv_ErrorFail(ERROR_INVALID_VAL, "%s", message)
                  : hypredrv_ErrorFail(ERROR_INVALID_VAL, NULL);
}

uint32_t
HYPREDRV_Create(MPI_Comm comm, HYPREDRV_t *hypredrv_ptr)
{
   int mypid = hypredrv_LogEnabled(1) ? hypredrv_LogRankFromComm(comm) : -1;
   HYPREDRV_LOGF(1, mypid, NULL, 0, "HYPREDRV_Create begin");
   HYPREDRV_CHECK_INIT();
   if (!hypredrv_ptr)
   {
      HYPREDRV_LOGF(1, mypid, NULL, 0, "HYPREDRV_Create failed: output pointer is NULL");
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "HYPREDRV_Create requires a non-NULL output pointer");
   }
   return hypredrv_ObjectCreate(comm, hypredrv_ptr);
}

uint32_t
HYPREDRV_Destroy(HYPREDRV_t *hypredrv_ptr)
{
   HYPREDRV_CHECK_INIT();
   if (!hypredrv_ptr)
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL, "HYPREDRV_Destroy requires a non-NULL HYPREDRV_t pointer");
   return hypredrv_ObjectDestroy(hypredrv_ptr);
}

HYPREDRV_INIT_VOID(HYPREDRV_PrintLibInfo(MPI_Comm comm, int print_datetime),
                   hypredrv_PrintLibInfo(comm, print_datetime))
HYPREDRV_INIT_VOID(HYPREDRV_PrintSystemInfo(MPI_Comm comm),
                   hypredrv_PrintSystemInfo(comm))
HYPREDRV_INIT_VOID(HYPREDRV_PrintExitInfo(MPI_Comm comm, const char *argv0),
                   hypredrv_PrintExitInfo(comm, argv0))

HYPREDRV_FWD(HYPREDRV_InputArgsParse(int argc, char **argv, HYPREDRV_t hypredrv),
             hypredrv_InputArgsParseObject(hypredrv, argc, argv))

uint32_t
HYPREDRV_SetLibraryMode(HYPREDRV_t hypredrv)
{
   HYPREDRV_API_ENTER();
   if (hypredrv_ObjectHasAttachments(hypredrv) && !hypredrv->lib_mode)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "HYPREDRV_SetLibraryMode must be called before any "
                                "matrix or vector is attached to the object");
   hypredrv->lib_mode = true;
   return hypredrv_ErrorCodeGet();
}

HYPREDRV_FWD_VOID(HYPREDRV_ObjectSetName(HYPREDRV_t hypredrv, const char *name),
                  hypredrv_StatsSetObjectName(hypredrv->stats, name))
HYPREDRV_GET_IARG(HYPREDRV_InputArgsGetWarmup, warmup, hypredrv->iargs->general.warmup)
HYPREDRV_GET_IARG(HYPREDRV_InputArgsGetNumRepetitions, num_reps,
                  hypredrv->iargs->general.num_repetitions)
HYPREDRV_GET_IARG(HYPREDRV_InputArgsGetNumLinearSystems, num_ls,
                  hypredrv->iargs->ls.num_systems)
HYPREDRV_GET_IARG(HYPREDRV_InputArgsGetNumPreconVariants, num_variants,
                  hypredrv->iargs->num_precon_variants)
HYPREDRV_FWD(HYPREDRV_InputArgsSetPreconVariant(HYPREDRV_t hypredrv, int variant_idx),
             hypredrv_InputArgsSetPreconVariant(hypredrv, variant_idx))
HYPREDRV_FWD(HYPREDRV_InputArgsSetPreconPreset(HYPREDRV_t hypredrv, const char *preset),
             hypredrv_InputArgsSetPreset(hypredrv, HYPREDRV_PRESET_PRECON, preset))
HYPREDRV_FWD(HYPREDRV_InputArgsSetSolverPreset(HYPREDRV_t hypredrv, const char *preset),
             hypredrv_InputArgsSetPreset(hypredrv, HYPREDRV_PRESET_SOLVER, preset))
HYPREDRV_PRESET_REG(HYPREDRV_SolverPresetRegister, HYPREDRV_PRESET_SOLVER)
HYPREDRV_PRESET_REG(HYPREDRV_PreconPresetRegister, HYPREDRV_PRESET_PRECON)

HYPREDRV_FWD_IJ(HYPREDRV_StateVectorSet(HYPREDRV_t hypredrv, int nstates,
                                        HYPRE_IJVector *vecs),
                hypredrv_ObjectSetStateVectors(hypredrv, nstates, vecs))

uint32_t
HYPREDRV_StateVectorGetValues(HYPREDRV_t hypredrv, int index, HYPRE_Complex **data_ptr)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_REQUIRE_IJ();
   if (index < 0 || index >= hypredrv->nstates || !data_ptr)
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "HYPREDRV_StateVectorGetValues: invalid index %d or output pointer (nstates=%d)",
         index, hypredrv->nstates);
   *data_ptr = hypredrv_IJVectorData(hypredrv->vec_s[index], HYPRE_MEMORY_HOST);
   return hypredrv_ErrorCodeGet();
}

uint32_t
HYPREDRV_StateVectorCopy(HYPREDRV_t hypredrv, int index_in, int index_out)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_REQUIRE_IJ();
   if (index_in < 0 || index_in >= hypredrv->nstates || index_out < 0 ||
       index_out >= hypredrv->nstates)
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "HYPREDRV_StateVectorCopy: index out of range (%d -> %d, nstates=%d)", index_in,
         index_out, hypredrv->nstates);
   return hypredrv_ObjectCopyStateVectors(hypredrv, index_in, index_out);
}

uint32_t
HYPREDRV_StateVectorUpdateAll(HYPREDRV_t hypredrv)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_REQUIRE_IJ();
   if (hypredrv->nstates > 1)
   {
      HYPRE_IJVector first = hypredrv->vec_s[0];
      memmove(hypredrv->vec_s, hypredrv->vec_s + 1,
              (size_t)(hypredrv->nstates - 1) * sizeof(*hypredrv->vec_s));
      hypredrv->vec_s[hypredrv->nstates - 1] = first;
   }
   HYPREDRV_LOG_OBJECTF(3, hypredrv, "rotated %d state vectors", hypredrv->nstates);
   return hypredrv_ErrorCodeGet();
}

uint32_t
HYPREDRV_StateVectorApplyCorrection(HYPREDRV_t hypredrv, int state_idx)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_REQUIRE_IJ();
   if (state_idx < 0 || state_idx >= hypredrv->nstates || !hypredrv->vec_x.handle)
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         "HYPREDRV_StateVectorApplyCorrection: invalid index %d or missing solution "
         "(nstates=%d)",
         state_idx, hypredrv->nstates);
   return hypredrv_ObjectApplyStateCorrection(hypredrv, state_idx);
}

HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemBuild(HYPREDRV_t hypredrv),
                hypredrv_ObjectLinearSystemBuild(hypredrv))
HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemReadMatrix(HYPREDRV_t hypredrv),
                hypredrv_LinearSystemReadMatrix(hypredrv))
HYPREDRV_FWD(HYPREDRV_LinearSystemSetMatrix(HYPREDRV_t hypredrv, HYPRE_Matrix mat_A),
             hypredrv_LinearSystemSetMatrix(hypredrv, mat_A))
HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemSetDiscreteGradient(HYPREDRV_t   hypredrv,
                                                         HYPRE_Matrix G),
                hypredrv_PreconSetDiscreteOperator(hypredrv, PRECON_OPERATOR_GRADIENT,
                                                   (HYPRE_IJMatrix)G))
HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemSetDiscreteCurl(HYPREDRV_t hypredrv, HYPRE_Matrix C),
                hypredrv_PreconSetDiscreteOperator(hypredrv, PRECON_OPERATOR_CURL,
                                                   (HYPRE_IJMatrix)C))
HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemSetCoordinates(HYPREDRV_t hypredrv, HYPRE_Vector x,
                                                    HYPRE_Vector y, HYPRE_Vector z),
                hypredrv_PreconSetCoordinates(hypredrv, (HYPRE_IJVector)x,
                                              (HYPRE_IJVector)y, (HYPRE_IJVector)z))
HYPREDRV_FWD(HYPREDRV_LinearSystemSetRHS(HYPREDRV_t hypredrv, HYPRE_Vector vec),
             hypredrv_LinearSystemSetRHS(hypredrv, vec))
HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemSetMatrixFromCSR(
                   HYPREDRV_t hypredrv, HYPRE_BigInt row_start, HYPRE_BigInt row_end,
                   const HYPRE_BigInt *indptr, const HYPRE_BigInt *col_indices,
                   const HYPRE_Real *data),
                hypredrv_LinearSystemSetMatrixFromCSR(hypredrv, row_start, row_end,
                                                      indptr, col_indices, data))
HYPREDRV_FWD_IJ(
   HYPREDRV_LinearSystemSetRHSFromArray(HYPREDRV_t hypredrv, HYPRE_BigInt row_start,
                                        HYPRE_BigInt row_end, const HYPRE_Real *values),
   hypredrv_LinearSystemSetRHSFromArray(hypredrv, row_start, row_end, values))
HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemSetCoarseSchur(HYPREDRV_t hypredrv, int level,
                                                    HYPRE_Matrix mat_S),
                hypredrv_PreconSetCoarseSchur(hypredrv, level, (HYPRE_IJMatrix)mat_S))
HYPREDRV_FWD_IJ(
   HYPREDRV_LinearSystemSetPCDOperators(HYPREDRV_t hypredrv, HYPRE_Matrix mat_fp,
                                        HYPRE_Matrix mat_ap, HYPRE_Matrix mat_mp),
   hypredrv_PreconSetPCDOperators(hypredrv, (HYPRE_IJMatrix)mat_fp,
                                  (HYPRE_IJMatrix)mat_ap, (HYPRE_IJMatrix)mat_mp))
HYPREDRV_FWD(HYPREDRV_LinearSystemSetInitialGuess(HYPREDRV_t hypredrv, HYPRE_Vector vec),
             hypredrv_LinearSystemSetInitialGuess(hypredrv, GUESS_REPLACE, vec))
HYPREDRV_FWD(HYPREDRV_LinearSystemSetSolution(HYPREDRV_t hypredrv, HYPRE_Vector vec),
             hypredrv_LinearSystemSetSolution(hypredrv, vec))
HYPREDRV_FWD(HYPREDRV_LinearSystemSetReferenceSolution(HYPREDRV_t   hypredrv,
                                                       HYPRE_Vector vec),
             hypredrv_LinearSystemSetReferenceSolution(hypredrv, vec))
HYPREDRV_FWD(HYPREDRV_LinearSystemResetInitialGuess(HYPREDRV_t hypredrv),
             hypredrv_LinearSystemResetInitialGuess(hypredrv))
HYPREDRV_FWD(HYPREDRV_LinearSystemSetPrecMatrix(HYPREDRV_t hypredrv, HYPRE_Matrix mat),
             hypredrv_LinearSystemSetPrecMatrix(hypredrv, mat))
HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemSetDofmap(HYPREDRV_t hypredrv, int size,
                                               const int *dofmap),
                hypredrv_LinearSystemSetDofmap(hypredrv, DOFMAP_FROM_ARRAY, size, 0,
                                               dofmap))
HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemSetInterleavedDofmap(HYPREDRV_t hypredrv,
                                                          int        num_local_blocks,
                                                          int        num_dof_types),
                hypredrv_LinearSystemSetDofmap(hypredrv, DOFMAP_INTERLEAVED,
                                               num_local_blocks, num_dof_types, NULL))
HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemSetContiguousDofmap(HYPREDRV_t hypredrv,
                                                         int        num_local_blocks,
                                                         int        num_dof_types),
                hypredrv_LinearSystemSetDofmap(hypredrv, DOFMAP_CONTIGUOUS,
                                               num_local_blocks, num_dof_types, NULL))
HYPREDRV_FWD_IJ(HYPREDRV_LinearSystemReadDofmap(HYPREDRV_t hypredrv),
                hypredrv_LinearSystemSetDofmap(hypredrv, DOFMAP_FROM_INPUT, 0, 0, NULL))
HYPREDRV_NS_SET(HYPREDRV_LinearSystemSetNearNullSpace, false)
HYPREDRV_NS_SET(HYPREDRV_LinearSystemSetNullSpace, true)

uint32_t
HYPREDRV_LinearSystemGetSolutionValues(HYPREDRV_t hypredrv, HYPRE_Complex **sol_data,
                                       HYPRE_MemoryLocation *memory_location)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_REQUIRE_IJ();
   if (!sol_data || !memory_location || !hypredrv->vec_x.handle)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL, NULL);
   return hypredrv_LinearSystemGetSolutionValues(hypredrv, sol_data, memory_location);
}

uint32_t
HYPREDRV_LinearSystemCopySolutionValues(HYPREDRV_t hypredrv, HYPRE_BigInt count,
                                        HYPRE_Complex *values)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_REQUIRE_IJ();
   if (count < 0 || (count && !values) || !hypredrv->vec_x.handle)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL, NULL);
   return hypredrv_LinearSystemCopySolutionValues(hypredrv, count, values);
}

uint32_t
HYPREDRV_LinearSystemGetSolutionLength(HYPREDRV_t hypredrv, HYPRE_BigInt *length)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_REQUIRE_IJ();
   if (!length || !hypredrv->vec_x.handle)
      return hypredrv_ErrorFail(
         ERROR_INVALID_VAL,
         length ? "HYPREDRV_LinearSystemGetSolutionLength: no solution available"
                : "HYPREDRV_LinearSystemGetSolutionLength: length must be non-NULL");
   HYPRE_BigInt ilower = 0, iupper = -1;
   uint32_t     rc = hypredrv_RecordHypreError(
      "HYPREDRV_LinearSystemGetSolutionLength",
      HYPRE_IJVectorGetLocalRange(hypredrv_VectorSlotIJ(&hypredrv->vec_x), &ilower,
                                      &iupper));
   if (!rc) *length = iupper - ilower + 1;
   return rc ? rc : hypredrv_ErrorCodeGet();
}

uint32_t
HYPREDRV_LinearSystemGetSolutionNorm(HYPREDRV_t hypredrv, const char *norm_type,
                                     double *norm)
{
   HYPREDRV_API_ENTER();
   if (!norm_type || !norm) return hypredrv_ErrorFail(ERROR_INVALID_VAL, NULL);
   if (hypredrv_InterfaceIsStructured(hypredrv->iface))
   {
      /* Struct/SStruct vectors are never flattened: only the L2 norm is available. */
      if (!hypredrv->vec_x.handle ||
          (strcmp(norm_type, "L2") != 0 && strcmp(norm_type, "l2") != 0))
         return hypredrv_ErrorFail(
            ERROR_INVALID_VAL,
            "HYPREDRV_LinearSystemGetSolutionNorm supports only the "
            "L2 norm of an installed solution with "
            "linear_system.interface: %s",
            hypredrv_InterfaceName(hypredrv->iface));
      hypredrv_AlgebraVectorNormL2(hypredrv->iface, hypredrv->vec_x.handle, norm);
      return hypredrv_ErrorCodeGet();
   }
   hypredrv_LinearSystemComputeVectorNorm(hypredrv_VectorSlotIJ(&hypredrv->vec_x),
                                          norm_type, norm);
   return hypredrv_ErrorCodeGet();
}

uint32_t
HYPREDRV_LinearSystemGetRHSValues(HYPREDRV_t hypredrv, HYPRE_Complex **rhs_data)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_REQUIRE_IJ();
   if (!rhs_data || !hypredrv->vec_b.handle)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL, NULL);
   *rhs_data = hypredrv_IJVectorData(hypredrv_VectorSlotIJ(&hypredrv->vec_b),
                                     HYPRE_MEMORY_UNDEFINED);
   return hypredrv_ErrorCodeGet();
}

HYPREDRV_GET_HANDLE(HYPREDRV_LinearSystemGetSolution, HYPRE_Vector, vec,
                    hypredrv->vec_x.handle)
HYPREDRV_GET_HANDLE(HYPREDRV_LinearSystemGetRHS, HYPRE_Vector, vec,
                    hypredrv->vec_b.handle)
HYPREDRV_GET_HANDLE(HYPREDRV_LinearSystemGetMatrix, HYPRE_Matrix, mat,
                    hypredrv->mat_A.handle)

uint32_t
HYPREDRV_LinearSystemPrintDofmap(HYPREDRV_t hypredrv, const char *filename)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_REQUIRE_IJ();
   if (!filename) return hypredrv_ErrorFail(ERROR_INVALID_VAL, "Filename cannot be NULL");
   if (!hypredrv->dofmap || !hypredrv->dofmap->data)
      return hypredrv_ErrorFail(ERROR_MISSING_DOFMAP, "DOF map not set.");
   hypredrv_IntArrayWriteAsciiByRank(hypredrv->comm, hypredrv->dofmap, filename);
   return hypredrv_ErrorCodeGet();
}

uint32_t
HYPREDRV_LinearSystemPrint(HYPREDRV_t hypredrv)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_REQUIRE_IJ();
   HYPREDRV_CHECK_ARGS();
   hypredrv_LinearSystemPrintData(
      hypredrv->comm, &hypredrv->iargs->ls, hypredrv_MatrixSlotIJ(&hypredrv->mat_A),
      hypredrv_VectorSlotIJ(&hypredrv->vec_b), hypredrv->dofmap);
   return hypredrv_ErrorCodeGet();
}

HYPREDRV_FWD(HYPREDRV_PreconCreate(HYPREDRV_t hypredrv),
             hypredrv_ObjectPreconCreate(hypredrv))
HYPREDRV_FWD(HYPREDRV_LinearSolverCreate(HYPREDRV_t hypredrv),
             hypredrv_ObjectLinearSolverCreate(hypredrv))
HYPREDRV_FWD(HYPREDRV_PreconSetup(HYPREDRV_t hypredrv),
             hypredrv_ObjectPreconSetup(hypredrv))
HYPREDRV_FWD(HYPREDRV_LinearSolverSetup(HYPREDRV_t hypredrv),
             hypredrv_ObjectLinearSolverSetup(hypredrv))
HYPREDRV_FWD(HYPREDRV_LinearSolverApply(HYPREDRV_t hypredrv),
             hypredrv_ObjectLinearSolverApply(hypredrv))
HYPREDRV_FWD(HYPREDRV_PreconApply(HYPREDRV_t hypredrv, HYPRE_Vector vec_b,
                                  HYPRE_Vector vec_x),
             hypredrv_ObjectPreconApply(hypredrv, vec_b, vec_x))
HYPREDRV_FWD(HYPREDRV_PreconDestroy(HYPREDRV_t hypredrv),
             hypredrv_ObjectPreconDestroy(hypredrv))
HYPREDRV_FWD(HYPREDRV_LinearSolverDestroy(HYPREDRV_t hypredrv),
             hypredrv_ObjectLinearSolverDestroy(hypredrv))
HYPREDRV_FWD(HYPREDRV_AnnotateBegin(HYPREDRV_t hypredrv, const char *name, int id),
             hypredrv_StatsAnnotateWithId(hypredrv->stats, HYPREDRV_ANNOTATE_BEGIN, name,
                                          id))
HYPREDRV_FWD(HYPREDRV_AnnotateEnd(HYPREDRV_t hypredrv, const char *name, int id),
             hypredrv_StatsAnnotateWithId(hypredrv->stats, HYPREDRV_ANNOTATE_END, name,
                                          id))
HYPREDRV_FWD(HYPREDRV_AnnotateLevelBegin(HYPREDRV_t hypredrv, int level, const char *name,
                                         int id),
             hypredrv_StatsAnnotateLevelWithId(hypredrv->stats, HYPREDRV_ANNOTATE_BEGIN,
                                               level, name, id))
HYPREDRV_FWD(HYPREDRV_AnnotateLevelEnd(HYPREDRV_t hypredrv, int level, const char *name,
                                       int id),
             hypredrv_StatsAnnotateLevelWithId(hypredrv->stats, HYPREDRV_ANNOTATE_END,
                                               level, name, id))
HYPREDRV_FWD(HYPREDRV_StatsLevelGetCount(HYPREDRV_t hypredrv, int level, int *count),
             hypredrv_StatsLevelGetCountChecked(hypredrv->stats, level, count,
                                                "HYPREDRV_StatsLevelGetCount"))
HYPREDRV_FWD(HYPREDRV_StatsLevelGetEntry(HYPREDRV_t hypredrv, int level, int index,
                                         int *entry_id, int *num_solves,
                                         int *linear_iters, double *setup_time,
                                         double *solve_time),
             hypredrv_StatsLevelGetEntrySummary(hypredrv->stats, level, index, entry_id,
                                                num_solves, linear_iters, setup_time,
                                                solve_time))
HYPREDRV_FWD_VOID(HYPREDRV_StatsLevelPrint(HYPREDRV_t hypredrv, int level),
                  hypredrv_StatsLevelPrint(hypredrv->stats, level))
HYPREDRV_GET_STAT(HYPREDRV_LinearSolverGetSetupTime, double, seconds,
                  hypredrv_StatsGetLastSetupTime)
HYPREDRV_GET_STAT(HYPREDRV_LinearSolverGetSolveTime, double, seconds,
                  hypredrv_StatsGetLastSolveTime)
HYPREDRV_GET_STAT(HYPREDRV_LinearSolverGetNumIter, int, iters, hypredrv_StatsGetLastIter)
HYPREDRV_SOLVER_QUERY(HYPREDRV_LinearSolverGetConverged, int, converged, HYPRE_Int,
                      hypredrv_SolverGetConverged)
HYPREDRV_SOLVER_QUERY(HYPREDRV_LinearSolverGetFinalRelativeResidualNorm, double, norm,
                      HYPRE_Real, hypredrv_SolverGetFinalRelativeResidualNorm)

uint32_t
HYPREDRV_LinearSolverSetRelativeTol(HYPREDRV_t hypredrv, double tol)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_CHECK_ARGS();
   if (tol != tol || tol < 0.0 || tol >= 1.0)
      return hypredrv_ErrorFail(ERROR_INVALID_VAL,
                                "relative tolerance must be in [0, 1)");
   if (hypredrv->iargs->solver.method == SOLVER_PRECON)
      hypredrv_InputArgsActivePrecon(hypredrv->iargs)->amg.tolerance = tol;
   else *hypredrv_SolverArgsRelativeTol(&hypredrv->iargs->solver) = tol;
   hypredrv_SolverSetRelativeTol(hypredrv->solver, tol);
   hypredrv_SolverSetRelativeTol(hypredrv->kept_solver, tol);
   return hypredrv_ErrorCodeGet();
}

uint32_t
HYPREDRV_StatsPrint(HYPREDRV_t hypredrv)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_StatsPrint");
   hypredrv_ObjectPrintStats(hypredrv,
                             hypredrv->iargs ? hypredrv->iargs->general.statistics : 0);
   hypredrv->stats_printed = true;
   return hypredrv_ErrorCodeGet();
}

uint32_t
HYPREDRV_LinearSystemComputeEigenspectrum(HYPREDRV_t hypredrv)
{
   HYPREDRV_API_ENTER();
   HYPREDRV_LOG_OBJECTF(1, hypredrv, "HYPREDRV_LinearSystemComputeEigenspectrum begin");
#ifdef HYPREDRV_ENABLE_EIGSPEC
   HYPREDRV_CHECK_ARGS();
#endif
   return hypredrv_EigSpecCompute(hypredrv);
}
