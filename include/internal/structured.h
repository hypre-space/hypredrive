/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_STRUCTURED_HEADER
#define HYPREDRV_STRUCTURED_HEADER

#include <mpi.h>
#include <stdbool.h>
#include "HYPRE.h"
#include "HYPRE_krylov.h"
#include "internal/algebra.h"
#include "internal/compatibility.h"
#include "internal/field.h"
#include "internal/gen_macros.h"
#include "internal/yaml.h"

/*--------------------------------------------------------------------------
 * Struct/SStruct multigrid methods.
 *
 * Each method lives in its own header/source pair (pfmg, smg, syspfmg, split,
 * ssamg) with one argument type, one schema and one set of hypre wrappers,
 * shared by its standalone-solver and preconditioner roles. This header holds
 * what the five have in common. The roles differ
 * only in their defaults and in the initial-guess mode chosen at creation.
 * Struct/SStruct execution needs hypre >= 3.0.0 (HYPREDRV_HAVE_STRUCTURED_STRUCT); older
 * builds keep the schemas so configuration errors stay actionable.
 *--------------------------------------------------------------------------*/

typedef enum
{
   /* Stops on `relative_tol` (1e-6) within `max_iter` (100) cycles and honors
    * the supplied initial guess. */
   HYPREDRV_STRUCTURED_SOLVER,
   /* One cycle per application from a zero guess (tolerance 0). */
   HYPREDRV_STRUCTURED_PRECON
} hypredrv_StructuredRole;

/* Per-method components (PFMG, SMG, SysPFMG, Split, SSAMG):
 *
 *   GetValidKeys / GetValidValues / FieldOffsetMap  schema, shared with help
 *   SetDefaultArgs    role-specific defaults
 *   SetArgsFromYAML   parse a method body over already-initialized arguments
 *   ArgsProblem       NULL, or a static description of an invalid option
 *   Create            configure a Struct/SStruct solver; records an error and leaves
 *                     the output NULL when it cannot (including old hypre)
 *   Setup/Solve       typed adapters with the generic HYPRE_PtrToSolverFcn shape
 *   Destroy/SetTol/GetNumIterations  typed adapters over HYPRE_Solver */
#define HYPREDRV_DECLARE_STRUCTURED_METHOD(_name)                                         \
   StrArray                    hypredrv_##_name##GetValidKeys(void);                      \
   StrIntMapArray              hypredrv_##_name##GetValidValues(const char *);            \
   extern const FieldOffsetMap hypredrv_##_name##FieldOffsetMap[];                        \
   void        hypredrv_##_name##SetDefaultArgs(_name##_args *, hypredrv_StructuredRole); \
   void        hypredrv_##_name##SetArgsFromYAML(void *, YAMLnode *);                     \
   const char *hypredrv_##_name##ArgsProblem(const _name##_args *,                        \
                                             hypredrv_StructuredRole);                    \
   void        hypredrv_##_name##Create(MPI_Comm, const _name##_args *,                   \
                                        hypredrv_StructuredRole, HYPRE_Solver *);         \
   HYPRE_Int   hypredrv_##_name##Setup(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,          \
                                       HYPRE_Vector);                                     \
   HYPRE_Int   hypredrv_##_name##Solve(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector,          \
                                       HYPRE_Vector);                                     \
   HYPRE_Int   hypredrv_##_name##Destroy(HYPRE_Solver);                                   \
   HYPRE_Int   hypredrv_##_name##SetTol(HYPRE_Solver, HYPRE_Real);                        \
   HYPRE_Int   hypredrv_##_name##GetNumIterations(HYPRE_Solver, HYPRE_Int *);

/* Option checks shared by the methods; each returns NULL when valid. */
const char *hypredrv_StructuredStoppingProblem(HYPRE_Int max_iter, HYPRE_Real tol,
                                               hypredrv_StructuredRole);
/* A negative weight keeps hypre's own value. */
const char *hypredrv_StructuredWeightProblem(HYPRE_Real weight, const char *message);
/* True for the on/off options (rel_change, skip_relax, non_galerkin_rap). */
bool hypredrv_StructuredIsOnOffKey(const char *key);
/* Records the "requires hypre >= 3.0.0" error for builds without Struct/SStruct support.
 */
void hypredrv_StructuredUnavailable(HYPRE_Solver *);

/* One generator for the schema table, key list, role defaults and body parser. */
#define HYPREDRV_STRUCTURED_DEFINE_SCHEMA(_name)                                   \
   const FieldOffsetMap hypredrv_##_name##FieldOffsetMap[] = {                     \
      _name##_FIELDS(ADD_FIELD_OFFSET_ENTRY4, _name)};                             \
   enum                                                                            \
   {                                                                               \
      _name##_NUM_FIELDS = sizeof(hypredrv_##_name##FieldOffsetMap) /              \
                           sizeof(hypredrv_##_name##FieldOffsetMap[0])             \
   };                                                                              \
   DEFINE_GET_VALID_KEYS_FUNC(hypredrv_##_name##GetValidKeys, _name##_NUM_FIELDS,  \
                              hypredrv_##_name##FieldOffsetMap)                    \
   void hypredrv_##_name##SetDefaultArgs(_name##_args           *_args,            \
                                         hypredrv_StructuredRole role)             \
   {                                                                               \
      _name##_FIELDS(ADD_FIELD_DEFAULT_ENTRY4,                                     \
                     _name) if (role == HYPREDRV_STRUCTURED_PRECON)                \
      {                                                                            \
         _args->max_iter     = 1;                                                  \
         _args->relative_tol = 0.0;                                                \
      }                                                                            \
   }                                                                               \
   void hypredrv_##_name##SetArgsFromYAML(void *vargs, YAMLnode *parent)           \
   {                                                                               \
      hypredrv_YAMLSetArgsGeneric(vargs, parent, hypredrv_##_name##GetValidKeys(), \
                                  hypredrv_##_name##GetValidValues,                \
                                  hypredrv_##_name##FieldOffsetMap, NULL);         \
   }

/* Typed adapters: the generic callback shape on the outside, the method's own
 * handle types on the inside. No function pointer is ever cast. */
#define HYPREDRV_STRUCTURED_DEFINE_ADAPTERS(_name, _hypre, _solver_t, _matrix_t,         \
                                            _vector_t)                                   \
   HYPRE_Int hypredrv_##_name##Setup(HYPRE_Solver solver, HYPRE_Matrix A,                \
                                     HYPRE_Vector b, HYPRE_Vector x)                     \
   {                                                                                     \
      return _hypre##Setup((_solver_t)solver, (_matrix_t)A, (_vector_t)b, (_vector_t)x); \
   }                                                                                     \
   HYPRE_Int hypredrv_##_name##Solve(HYPRE_Solver solver, HYPRE_Matrix A,                \
                                     HYPRE_Vector b, HYPRE_Vector x)                     \
   {                                                                                     \
      return _hypre##Solve((_solver_t)solver, (_matrix_t)A, (_vector_t)b, (_vector_t)x); \
   }                                                                                     \
   HYPRE_Int hypredrv_##_name##Destroy(HYPRE_Solver solver)                              \
   {                                                                                     \
      return _hypre##Destroy((_solver_t)solver);                                         \
   }                                                                                     \
   HYPRE_Int hypredrv_##_name##SetTol(HYPRE_Solver solver, HYPRE_Real tol)               \
   {                                                                                     \
      return _hypre##SetTol((_solver_t)solver, tol);                                     \
   }                                                                                     \
   HYPRE_Int hypredrv_##_name##GetNumIterations(HYPRE_Solver solver,                     \
                                                HYPRE_Int   *iterations)                 \
   {                                                                                     \
      return _hypre##GetNumIterations((_solver_t)solver, iterations);                    \
   }

/* Builds without Struct/SStruct support keep the entry points and fail cleanly.
 * Configuration validation rejects Struct/SStruct interfaces there, so the stubs are
 * reached only through direct internal misuse. */
#define HYPREDRV_STRUCTURED_DEFINE_STUBS(_name)                                      \
   void hypredrv_##_name##Create(MPI_Comm comm, const _name##_args *args,            \
                                 hypredrv_StructuredRole role, HYPRE_Solver *solver) \
   {                                                                                 \
      (void)comm;                                                                    \
      (void)args;                                                                    \
      (void)role;                                                                    \
      hypredrv_StructuredUnavailable(solver);                                        \
   }                                                                                 \
   HYPRE_Int hypredrv_##_name##Setup(HYPRE_Solver solver, HYPRE_Matrix A,            \
                                     HYPRE_Vector b, HYPRE_Vector x)                 \
   {                                                                                 \
      (void)solver;                                                                  \
      (void)A;                                                                       \
      (void)b;                                                                       \
      (void)x;                                                                       \
      return HYPRE_ERROR_GENERIC;                                                    \
   }                                                                                 \
   HYPRE_Int hypredrv_##_name##Solve(HYPRE_Solver solver, HYPRE_Matrix A,            \
                                     HYPRE_Vector b, HYPRE_Vector x)                 \
   {                                                                                 \
      (void)solver;                                                                  \
      (void)A;                                                                       \
      (void)b;                                                                       \
      (void)x;                                                                       \
      return HYPRE_ERROR_GENERIC;                                                    \
   }                                                                                 \
   HYPRE_Int hypredrv_##_name##Destroy(HYPRE_Solver solver)                          \
   {                                                                                 \
      (void)solver;                                                                  \
      return 0;                                                                      \
   }                                                                                 \
   HYPRE_Int hypredrv_##_name##SetTol(HYPRE_Solver solver, HYPRE_Real tol)           \
   {                                                                                 \
      (void)solver;                                                                  \
      (void)tol;                                                                     \
      return HYPRE_ERROR_GENERIC;                                                    \
   }                                                                                 \
   HYPRE_Int hypredrv_##_name##GetNumIterations(HYPRE_Solver solver,                 \
                                                HYPRE_Int   *iterations)             \
   {                                                                                 \
      (void)solver;                                                                  \
      *iterations = 0;                                                               \
      return HYPRE_ERROR_GENERIC;                                                    \
   }

#endif /* HYPREDRV_STRUCTURED_HEADER */
