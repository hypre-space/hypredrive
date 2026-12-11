/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/algebra.h"
#include <math.h>
#include "internal/error.h"
#include "internal/linsys.h"
#if HYPREDRV_HAVE_STRUCTURED
/* hypre's internal Struct/SStruct headers are confined to this adapter. */
#include "_hypre_sstruct_ls.h"
#include "_hypre_sstruct_mv.h"
#include "_hypre_struct_mv.h"
#endif

static const StrIntMap k_interface_pairs[] = {
   {"ij", HYPREDRV_INTERFACE_IJ},
#if HYPREDRV_HAVE_STRUCTURED
   {"struct", HYPREDRV_INTERFACE_STRUCT},
   {"sstruct", HYPREDRV_INTERFACE_SSTRUCT},
#endif
};
const StrIntMapArray hypredrv_InterfaceMap = {
   k_interface_pairs, sizeof(k_interface_pairs) / sizeof(k_interface_pairs[0])};

const char *
hypredrv_InterfaceName(hypredrv_Interface kind)
{
   static const char *names[] = {"ij", "struct", "sstruct"};
   return (unsigned)kind < 3u ? names[kind] : "ij";
}

static void
AlgebraNormFailure(HYPRE_Int code, const char *what, double *norm)
{
   if (!code) return;
   hypredrv_ErrorFail(ERROR_HYPRE_INTERNAL, "%s: hypre vector operation failed", what);
   *norm = -1.0;
}

#if HYPREDRV_HAVE_STRUCTURED

/* Without GPU support every location label is host memory: hypre's default label is
 * "device" even on CPU-only builds. */
static HYPRE_MemoryLocation
ActualLocation(HYPRE_MemoryLocation location)
{
#if defined(HYPRE_USING_GPU)
   return location;
#else
   return location == HYPRE_MEMORY_UNDEFINED ? location : HYPRE_MEMORY_HOST;
#endif
}

static const char *
CommProblem(MPI_Comm expected, MPI_Comm actual)
{
   int result = MPI_UNEQUAL;
   if (actual == MPI_COMM_NULL) return "object has no communicator";
   if (expected == MPI_COMM_NULL) return NULL;
   MPI_Comm_compare(expected, actual, &result);
   return (result == MPI_IDENT || result == MPI_CONGRUENT)
             ? NULL
             : "object communicator is not congruent with the HYPREDRV communicator";
}

static bool
StructGridsEqual(hypre_StructGrid *a, hypre_StructGrid *b)
{
   if (a == b) return true;
   if (!a || !b || hypre_StructGridNDim(a) != hypre_StructGridNDim(b) ||
       hypre_StructGridGlobalSize(a) != hypre_StructGridGlobalSize(b))
      return false;
   HYPRE_Int       ndim = hypre_StructGridNDim(a);
   hypre_BoxArray *ba = hypre_StructGridBoxes(a), *bb = hypre_StructGridBoxes(b);
   if (!ba || !bb || hypre_BoxArraySize(ba) != hypre_BoxArraySize(bb)) return ba == bb;
   for (HYPRE_Int d = 0; d < ndim; d++)
      if (hypre_IndexD(hypre_StructGridPeriodic(a), d) !=
          hypre_IndexD(hypre_StructGridPeriodic(b), d))
         return false;
   for (HYPRE_Int i = 0; i < hypre_BoxArraySize(ba); i++)
      for (HYPRE_Int d = 0; d < ndim; d++)
         if (hypre_BoxIMinD(hypre_BoxArrayBox(ba, i), d) !=
                hypre_BoxIMinD(hypre_BoxArrayBox(bb, i), d) ||
             hypre_BoxIMaxD(hypre_BoxArrayBox(ba, i), d) !=
                hypre_BoxIMaxD(hypre_BoxArrayBox(bb, i), d))
            return false;
   return true;
}

static bool
SStructGridsEqual(hypre_SStructGrid *a, hypre_SStructGrid *b)
{
   if (a == b) return true;
   if (!a || !b || hypre_SStructGridNDim(a) != hypre_SStructGridNDim(b) ||
       hypre_SStructGridNParts(a) != hypre_SStructGridNParts(b) ||
       hypre_SStructGridGlobalSize(a) != hypre_SStructGridGlobalSize(b))
      return false;
   for (HYPRE_Int part = 0; part < hypre_SStructGridNParts(a); part++)
   {
      hypre_SStructPGrid *pa = hypre_SStructGridPGrid(a, part);
      hypre_SStructPGrid *pb = hypre_SStructGridPGrid(b, part);
      if (hypre_SStructPGridNVars(pa) != hypre_SStructPGridNVars(pb)) return false;
      for (HYPRE_Int var = 0; var < hypre_SStructPGridNVars(pa); var++)
         if (hypre_SStructPGridVarType(pa, var) != hypre_SStructPGridVarType(pb, var) ||
             !StructGridsEqual(hypre_SStructPGridSGrid(pa, var),
                               hypre_SStructPGridSGrid(pb, var)))
            return false;
   }
   return true;
}

static bool
StructGhostsEqual(hypre_StructVector *a, hypre_StructVector *b)
{
   if (!a || !b) return a == b;
   for (HYPRE_Int i = 0; i < 2 * hypre_StructVectorNDim(a); i++)
      if (hypre_StructVectorNumGhost(a)[i] != hypre_StructVectorNumGhost(b)[i])
         return false;
   return true;
}

/* Same owned boxes can carry different ghost layouts, part by part and variable by
 * variable, exactly as for Struct vectors. */
static bool
SStructGhostsEqual(hypre_SStructVector *a, hypre_SStructVector *b)
{
   for (HYPRE_Int part = 0; part < hypre_SStructVectorNParts(a); part++)
   {
      hypre_SStructPVector *pa = hypre_SStructVectorPVector(a, part);
      hypre_SStructPVector *pb = hypre_SStructVectorPVector(b, part);
      if (!pa || !pb)
      {
         if (pa != pb) return false;
         continue;
      }
      if (hypre_SStructPVectorNVars(pa) != hypre_SStructPVectorNVars(pb)) return false;
      for (HYPRE_Int var = 0; var < hypre_SStructPVectorNVars(pa); var++)
         if (!StructGhostsEqual(hypre_SStructPVectorSVector(pa, var),
                                hypre_SStructPVectorSVector(pb, var)))
            return false;
   }
   return true;
}

static hypre_SStructGrid *
SStructMatrixGrid(hypre_SStructMatrix *matrix)
{
   hypre_SStructGraph *graph = hypre_SStructMatrixGraph(matrix);
   return graph ? hypre_SStructGraphGrid(graph) : NULL;
}

/* A grid on its own for any operand: Struct grids directly, SStruct grids wrapped. */
static bool
GridsEqual(hypredrv_Interface kind, void *a, void *b)
{
   return kind == HYPREDRV_INTERFACE_STRUCT
             ? StructGridsEqual((hypre_StructGrid *)a, (hypre_StructGrid *)b)
             : SStructGridsEqual((hypre_SStructGrid *)a, (hypre_SStructGrid *)b);
}

static void *
MatrixGrid(hypredrv_Interface kind, HYPRE_Matrix A)
{
   return kind == HYPREDRV_INTERFACE_STRUCT
             ? (void *)hypre_StructMatrixGrid((hypre_StructMatrix *)A)
             : (void *)SStructMatrixGrid((hypre_SStructMatrix *)A);
}

static void *
VectorGrid(hypredrv_Interface kind, HYPRE_Vector v)
{
   return kind == HYPREDRV_INTERFACE_STRUCT
             ? (void *)hypre_StructVectorGrid((hypre_StructVector *)v)
             : (void *)hypre_SStructVectorGrid((hypre_SStructVector *)v);
}

void
hypredrv_AlgebraVectorDestroy(hypredrv_Interface kind, HYPRE_Vector vector)
{
   if (!vector) return;
   if (kind == HYPREDRV_INTERFACE_IJ) HYPRE_IJVectorDestroy((HYPRE_IJVector)vector);
   else if (kind == HYPREDRV_INTERFACE_STRUCT)
      HYPRE_StructVectorDestroy((HYPRE_StructVector)vector);
   else HYPRE_SStructVectorDestroy((HYPRE_SStructVector)vector);
}

void
hypredrv_AlgebraMatrixDestroy(hypredrv_Interface kind, HYPRE_Matrix matrix)
{
   if (!matrix) return;
   if (kind == HYPREDRV_INTERFACE_IJ) HYPRE_IJMatrixDestroy((HYPRE_IJMatrix)matrix);
   else if (kind == HYPREDRV_INTERFACE_STRUCT)
      HYPRE_StructMatrixDestroy((HYPRE_StructMatrix)matrix);
   else HYPRE_SStructMatrixDestroy((HYPRE_SStructMatrix)matrix);
}

HYPRE_Int
hypredrv_AlgebraVectorCreateLike(hypredrv_Interface kind, HYPRE_Vector like,
                                 HYPRE_Vector *created)
{
   *created = NULL;
   if (kind == HYPREDRV_INTERFACE_STRUCT)
   {
      HYPRE_StructVector clone = NULL;
      HYPRE_Int          code = HYPRE_StructVectorClone((HYPRE_StructVector)like, &clone);
      *created                = (HYPRE_Vector)clone;
      return clone ? code | HYPRE_StructVectorSetConstantValues(clone, 0.0)
                   : (code ? code : HYPRE_ERROR_GENERIC);
   }
   if (kind != HYPREDRV_INTERFACE_SSTRUCT) return HYPRE_ERROR_GENERIC;
   /* No public SStruct clone exists; the Krylov helper keeps the object type and
    * ghost layout, and returns an assembled vector. */
   *created = (HYPRE_Vector)hypre_SStructKrylovCreateVector((void *)like);
   return *created
             ? HYPRE_SStructVectorSetConstantValues((HYPRE_SStructVector)*created, 0.0)
             : HYPRE_ERROR_GENERIC;
}

HYPRE_Int
hypredrv_AlgebraVectorFill(hypredrv_Interface kind, HYPRE_Vector vector,
                           HYPRE_Complex value)
{
   if (kind == HYPREDRV_INTERFACE_STRUCT)
      return HYPRE_StructVectorSetConstantValues((HYPRE_StructVector)vector, value);
   if (kind == HYPREDRV_INTERFACE_SSTRUCT)
      return HYPRE_SStructVectorSetConstantValues((HYPRE_SStructVector)vector, value);
   return HYPRE_ERROR_GENERIC;
}

HYPRE_Int
hypredrv_AlgebraVectorCopy(hypredrv_Interface kind, HYPRE_Vector x, HYPRE_Vector y)
{
   if (x == y) return 0;
   if (kind == HYPREDRV_INTERFACE_STRUCT)
      return HYPRE_StructVectorCopy((HYPRE_StructVector)x, (HYPRE_StructVector)y);
   if (kind == HYPREDRV_INTERFACE_SSTRUCT)
      return HYPRE_SStructVectorCopy((HYPRE_SStructVector)x, (HYPRE_SStructVector)y);
   return HYPRE_ERROR_GENERIC;
}

HYPRE_MemoryLocation
hypredrv_AlgebraVectorMemoryLocation(hypredrv_Interface kind, HYPRE_Vector vector)
{
   if (!vector || kind == HYPREDRV_INTERFACE_IJ) return HYPRE_MEMORY_UNDEFINED;
   if (kind == HYPREDRV_INTERFACE_STRUCT)
      return ActualLocation(
         hypre_StructVectorMemoryLocation((hypre_StructVector *)vector));
   hypre_SStructVector *v = (hypre_SStructVector *)vector;
   if (hypre_SStructVectorObjectType(v) != HYPRE_SSTRUCT) return HYPRE_MEMORY_UNDEFINED;
   for (HYPRE_Int part = 0; part < hypre_SStructVectorNParts(v); part++)
   {
      hypre_SStructPVector *pv = hypre_SStructVectorPVector(v, part);
      if (pv && hypre_SStructPVectorNVars(pv) > 0 && hypre_SStructPVectorSVector(pv, 0))
         return ActualLocation(
            hypre_StructVectorMemoryLocation(hypre_SStructPVectorSVector(pv, 0)));
   }
   return HYPRE_MEMORY_UNDEFINED;
}

HYPRE_MemoryLocation
hypredrv_AlgebraMatrixMemoryLocation(hypredrv_Interface kind, HYPRE_Matrix matrix)
{
   if (!matrix || kind == HYPREDRV_INTERFACE_IJ) return HYPRE_MEMORY_UNDEFINED;
   if (kind == HYPREDRV_INTERFACE_STRUCT)
      return ActualLocation(
         hypre_StructMatrixMemoryLocation((hypre_StructMatrix *)matrix));
   hypre_SStructMatrix *A = (hypre_SStructMatrix *)matrix;
   if (hypre_SStructMatrixObjectType(A) != HYPRE_SSTRUCT) return HYPRE_MEMORY_UNDEFINED;
   /* Any populated block decides; a system coupling only different variables has no
    * diagonal block, and graph entries alone live in the unstructured part. */
   for (HYPRE_Int part = 0; part < hypre_SStructMatrixNParts(A); part++)
   {
      hypre_SStructPMatrix *pA = hypre_SStructMatrixPMatrix(A, part);
      HYPRE_Int             n  = pA ? hypre_SStructPMatrixNVars(pA) : 0;
      for (HYPRE_Int k = 0; k < n * n; k++)
      {
         hypre_StructMatrix *block = hypre_SStructPMatrixSMatrix(pA, k / n, k % n);
         if (block) return ActualLocation(hypre_StructMatrixMemoryLocation(block));
      }
   }
   hypre_ParCSRMatrix *unstructured = hypre_SStructMatrixParCSRMatrix(A);
   return unstructured ? ActualLocation(hypre_ParCSRMatrixMemoryLocation(unstructured))
                       : HYPRE_MEMORY_UNDEFINED;
}

const char *
hypredrv_AlgebraMatrixProblem(hypredrv_Interface kind, MPI_Comm comm, HYPRE_Matrix matrix)
{
   if (!matrix || kind == HYPREDRV_INTERFACE_IJ) return NULL;
   if (kind == HYPREDRV_INTERFACE_STRUCT)
   {
      hypre_StructMatrix *A       = (hypre_StructMatrix *)matrix;
      const char         *problem = CommProblem(comm, hypre_StructMatrixComm(A));
      if (problem) return problem;
      if (!hypre_StructMatrixGrid(A)) return "Struct matrix has no grid";
      if (hypre_StructMatrixRangeIsCoarse(A) || hypre_StructMatrixDomainIsCoarse(A) ||
          !hypre_IndexesEqual(hypre_StructMatrixRanStride(A),
                              hypre_StructMatrixDomStride(A), hypre_StructMatrixNDim(A)))
         return "Struct matrix must be square (equal range and domain grids)";
      return NULL;
   }
   hypre_SStructMatrix *A       = (hypre_SStructMatrix *)matrix;
   const char          *problem = CommProblem(comm, hypre_SStructMatrixComm(A));
   if (problem) return problem;
   if (hypre_SStructMatrixObjectType(A) != HYPRE_SSTRUCT)
      return "SStruct matrix must use HYPRE_SSTRUCT object storage (HYPRE_PARCSR and "
             "HYPRE_STRUCT storage are not supported)";
   hypre_SStructGraph *graph = hypre_SStructMatrixGraph(A);
   if (!graph || !hypre_SStructGraphGrid(graph)) return "SStruct matrix has no grid";
   if (!SStructGridsEqual(hypre_SStructGraphGrid(graph),
                          hypre_SStructGraphDomGrid(graph)))
      return "SStruct matrix must be square (equal range and domain grids)";
   return NULL;
}

const char *
hypredrv_AlgebraVectorProblem(hypredrv_Interface kind, MPI_Comm comm, HYPRE_Vector vector)
{
   if (!vector || kind == HYPREDRV_INTERFACE_IJ) return NULL;
   if (kind == HYPREDRV_INTERFACE_STRUCT)
   {
      hypre_StructVector *v       = (hypre_StructVector *)vector;
      const char         *problem = CommProblem(comm, hypre_StructVectorComm(v));
      if (problem) return problem;
      if (!hypre_StructVectorGrid(v)) return "Struct vector has no grid";
      if (hypre_StructVectorDataSize(v) > 0 && !hypre_StructVectorData(v))
         return "Struct vector must be initialized";
      return NULL;
   }
   hypre_SStructVector *v       = (hypre_SStructVector *)vector;
   const char          *problem = CommProblem(comm, hypre_SStructVectorComm(v));
   if (problem) return problem;
   if (hypre_SStructVectorObjectType(v) != HYPRE_SSTRUCT)
      return "SStruct vector must use HYPRE_SSTRUCT object storage (HYPRE_PARCSR and "
             "HYPRE_STRUCT storage are not supported)";
   if (!hypre_SStructVectorGrid(v)) return "SStruct vector has no grid";
   return NULL;
}

const char *
hypredrv_AlgebraVectorsMismatch(hypredrv_Interface kind, HYPRE_Vector a, HYPRE_Vector b)
{
   if (!a || !b || a == b || kind == HYPREDRV_INTERFACE_IJ) return NULL;
   if (kind == HYPREDRV_INTERFACE_SSTRUCT &&
       (hypre_SStructVectorObjectType((hypre_SStructVector *)a) != HYPRE_SSTRUCT ||
        hypre_SStructVectorObjectType((hypre_SStructVector *)b) != HYPRE_SSTRUCT))
      return "vectors must use HYPRE_SSTRUCT object storage";
   if (!GridsEqual(kind, VectorGrid(kind, a), VectorGrid(kind, b)))
      return "vectors are defined on different grids";
   bool ghosts =
      kind == HYPREDRV_INTERFACE_STRUCT
         ? StructGhostsEqual((hypre_StructVector *)a, (hypre_StructVector *)b)
         : SStructGhostsEqual((hypre_SStructVector *)a, (hypre_SStructVector *)b);
   if (!ghosts) return "vectors have different ghost layouts";
   if (hypredrv_AlgebraVectorMemoryLocation(kind, a) !=
       hypredrv_AlgebraVectorMemoryLocation(kind, b))
      return "vectors reside in different memory locations";
   return NULL;
}

const char *
hypredrv_AlgebraMatrixVectorMismatch(hypredrv_Interface kind, HYPRE_Matrix A,
                                     HYPRE_Vector v)
{
   if (!A || !v || kind == HYPREDRV_INTERFACE_IJ) return NULL;
   if (!GridsEqual(kind, MatrixGrid(kind, A), VectorGrid(kind, v)))
      return "matrix and vector are defined on different grids";
   if (hypredrv_AlgebraMatrixMemoryLocation(kind, A) !=
       hypredrv_AlgebraVectorMemoryLocation(kind, v))
      return "matrix and vector reside in different memory locations";
   return NULL;
}

const char *
hypredrv_AlgebraMatricesMismatch(hypredrv_Interface kind, HYPRE_Matrix A, HYPRE_Matrix M)
{
   if (!A || !M || A == M || kind == HYPREDRV_INTERFACE_IJ) return NULL;
   if (!GridsEqual(kind, MatrixGrid(kind, A), MatrixGrid(kind, M)))
      return "system and preconditioning matrices are defined on different grids";
   if (hypredrv_AlgebraMatrixMemoryLocation(kind, A) !=
       hypredrv_AlgebraMatrixMemoryLocation(kind, M))
      return "system and preconditioning matrices reside in different memory locations";
   return NULL;
}

const char *
hypredrv_AlgebraSysPFMGProblem(HYPRE_Matrix matrix)
{
   hypre_SStructGrid *grid = SStructMatrixGrid((hypre_SStructMatrix *)matrix);
   if (!grid || hypre_SStructGridNParts(grid) != 1)
      return "SysPFMG supports a single part only (it reads part 0 and ignores the "
             "rest); use ssamg or split for multi-part systems";
   hypre_SStructPGrid *pgrid = hypre_SStructGridPGrid(grid, 0);
   for (HYPRE_Int var = 0; var < hypre_SStructPGridNVars(pgrid); var++)
      if (hypre_SStructPGridVarType(pgrid, var) != HYPRE_SSTRUCT_VARIABLE_CELL)
         return "SysPFMG supports cell-centered variables only";
   return NULL;
}

const char *
hypredrv_AlgebraSSAMGProblem(HYPRE_Matrix matrix)
{
   hypre_SStructGrid *grid = SStructMatrixGrid((hypre_SStructMatrix *)matrix);
   for (HYPRE_Int part = 0; grid && part < hypre_SStructGridNParts(grid); part++)
      if (hypre_SStructPGridNVars(hypre_SStructGridPGrid(grid, part)) != 1)
         return "SSAMG is supported for one variable per part only";
   return grid ? NULL : "SSAMG is supported for one variable per part only";
}

static HYPRE_Int
StructuredInnerProd(hypredrv_Interface kind, HYPRE_Vector x, HYPRE_Real *result)
{
   return kind == HYPREDRV_INTERFACE_STRUCT
             ? HYPRE_StructVectorInnerProd((HYPRE_StructVector)x, (HYPRE_StructVector)x,
                                           result)
             : HYPRE_SStructVectorInnerProd((HYPRE_SStructVector)x,
                                            (HYPRE_SStructVector)x, result);
}

/* y = b - A x */
static HYPRE_Int
StructuredResidual(hypredrv_Interface kind, HYPRE_Matrix A, HYPRE_Vector b,
                   HYPRE_Vector x, HYPRE_Vector y)
{
   HYPRE_Int code = hypredrv_AlgebraVectorCopy(kind, b, y);
   return code | (kind == HYPREDRV_INTERFACE_STRUCT
                     ? HYPRE_StructMatrixMatvec(-1.0, (HYPRE_StructMatrix)A,
                                                (HYPRE_StructVector)x, 1.0,
                                                (HYPRE_StructVector)y)
                     : HYPRE_SStructMatrixMatvec(-1.0, (HYPRE_SStructMatrix)A,
                                                 (HYPRE_SStructVector)x, 1.0,
                                                 (HYPRE_SStructVector)y));
}

/* y = x - reference */
static HYPRE_Int
StructuredDifference(hypredrv_Interface kind, HYPRE_Vector reference, HYPRE_Vector x,
                     HYPRE_Vector y)
{
   HYPRE_Int code = hypredrv_AlgebraVectorCopy(kind, x, y);
   /* Struct axpy computes y = alpha*x + beta*y; SStruct has no beta. */
   return code | (kind == HYPREDRV_INTERFACE_STRUCT
                     ? HYPRE_StructVectorAxpy(-1.0, (HYPRE_StructVector)reference, 1.0,
                                              (HYPRE_StructVector)y)
                     : HYPRE_SStructVectorAxpy(-1.0, (HYPRE_SStructVector)reference,
                                               (HYPRE_SStructVector)y));
}

#else /* Struct/SStruct interfaces need hypre >= 3.0.0; only IJ handles exist here. */

void
hypredrv_AlgebraVectorDestroy(hypredrv_Interface kind, HYPRE_Vector vector)
{
   (void)kind;
   if (vector) HYPRE_IJVectorDestroy((HYPRE_IJVector)vector);
}

void
hypredrv_AlgebraMatrixDestroy(hypredrv_Interface kind, HYPRE_Matrix matrix)
{
   (void)kind;
   if (matrix) HYPRE_IJMatrixDestroy((HYPRE_IJMatrix)matrix);
}

/* Struct/SStruct handles never reach these: the interface map offers only ij. */
HYPRE_Int
hypredrv_AlgebraVectorCreateLike(hypredrv_Interface kind, HYPRE_Vector like,
                                 HYPRE_Vector *created)
{
   (void)kind;
   (void)like;
   *created = NULL;
   return HYPRE_ERROR_GENERIC;
}

HYPRE_Int
hypredrv_AlgebraVectorFill(hypredrv_Interface kind, HYPRE_Vector v, HYPRE_Complex value)
{
   (void)kind;
   (void)v;
   (void)value;
   return HYPRE_ERROR_GENERIC;
}

HYPRE_Int
hypredrv_AlgebraVectorCopy(hypredrv_Interface kind, HYPRE_Vector x, HYPRE_Vector y)
{
   (void)kind;
   (void)x;
   (void)y;
   return HYPRE_ERROR_GENERIC;
}

HYPRE_MemoryLocation
hypredrv_AlgebraVectorMemoryLocation(hypredrv_Interface kind, HYPRE_Vector v)
{
   (void)kind;
   (void)v;
   return HYPRE_MEMORY_UNDEFINED;
}

HYPRE_MemoryLocation
hypredrv_AlgebraMatrixMemoryLocation(hypredrv_Interface kind, HYPRE_Matrix A)
{
   (void)kind;
   (void)A;
   return HYPRE_MEMORY_UNDEFINED;
}

const char *
hypredrv_AlgebraMatrixProblem(hypredrv_Interface kind, MPI_Comm c, HYPRE_Matrix A)
{
   (void)kind;
   (void)c;
   (void)A;
   return NULL;
}

const char *
hypredrv_AlgebraVectorProblem(hypredrv_Interface kind, MPI_Comm c, HYPRE_Vector v)
{
   (void)kind;
   (void)c;
   (void)v;
   return NULL;
}

const char *
hypredrv_AlgebraVectorsMismatch(hypredrv_Interface kind, HYPRE_Vector a, HYPRE_Vector b)
{
   (void)kind;
   (void)a;
   (void)b;
   return NULL;
}

const char *
hypredrv_AlgebraMatrixVectorMismatch(hypredrv_Interface kind, HYPRE_Matrix A,
                                     HYPRE_Vector v)
{
   (void)kind;
   (void)A;
   (void)v;
   return NULL;
}

const char *
hypredrv_AlgebraMatricesMismatch(hypredrv_Interface kind, HYPRE_Matrix A, HYPRE_Matrix M)
{
   (void)kind;
   (void)A;
   (void)M;
   return NULL;
}

const char *
hypredrv_AlgebraSysPFMGProblem(HYPRE_Matrix matrix)
{
   (void)matrix;
   return NULL;
}

const char *
hypredrv_AlgebraSSAMGProblem(HYPRE_Matrix matrix)
{
   (void)matrix;
   return NULL;
}

static HYPRE_Int
StructuredInnerProd(hypredrv_Interface kind, HYPRE_Vector x, HYPRE_Real *result)
{
   (void)kind;
   (void)x;
   *result = 0.0;
   return HYPRE_ERROR_GENERIC;
}

static HYPRE_Int
StructuredResidual(hypredrv_Interface kind, HYPRE_Matrix A, HYPRE_Vector b,
                   HYPRE_Vector x, HYPRE_Vector y)
{
   (void)kind;
   (void)A;
   (void)b;
   (void)x;
   (void)y;
   return HYPRE_ERROR_GENERIC;
}

static HYPRE_Int
StructuredDifference(hypredrv_Interface kind, HYPRE_Vector reference, HYPRE_Vector x,
                     HYPRE_Vector y)
{
   (void)kind;
   (void)reference;
   (void)x;
   (void)y;
   return HYPRE_ERROR_GENERIC;
}

#endif /* HYPREDRV_HAVE_STRUCTURED */

void
hypredrv_AlgebraVectorNormL2(hypredrv_Interface kind, HYPRE_Vector vector, double *norm)
{
   if (kind == HYPREDRV_INTERFACE_IJ)
   {
      hypredrv_LinearSystemComputeVectorNorm((HYPRE_IJVector)vector, "L2", norm);
      return;
   }
   HYPRE_Real dot = 0.0;
   HYPRE_Int  code =
      vector ? StructuredInnerProd(kind, vector, &dot) : (HYPRE_Int)HYPRE_ERROR_GENERIC;
   *norm = sqrt((double)dot);
   AlgebraNormFailure(code, "Vector norm", norm);
}

void
hypredrv_AlgebraResidualNormL2(hypredrv_Interface kind, HYPRE_Matrix A, HYPRE_Vector b,
                               HYPRE_Vector x, HYPRE_Vector *work, double *norm)
{
   if (kind == HYPREDRV_INTERFACE_IJ)
   {
      HYPRE_IJVector ij_work = (HYPRE_IJVector)*work;
      hypredrv_LinearSystemComputeResidualNormWork(
         (HYPRE_IJMatrix)A, (HYPRE_IJVector)b, (HYPRE_IJVector)x, "L2", &ij_work, norm);
      *work = (HYPRE_Vector)ij_work;
      return;
   }
   HYPRE_Int code = *work ? 0 : hypredrv_AlgebraVectorCreateLike(kind, b, work);
   if (*work) code |= StructuredResidual(kind, A, b, x, *work);
   *norm = -1.0;
   if (!code) hypredrv_AlgebraVectorNormL2(kind, *work, norm);
   AlgebraNormFailure(code | !*work, "Residual norm", norm);
}

void
hypredrv_AlgebraErrorNormL2(hypredrv_Interface kind, HYPRE_Vector reference,
                            HYPRE_Vector x, double *norm)
{
   if (kind == HYPREDRV_INTERFACE_IJ)
   {
      hypredrv_LinearSystemComputeErrorNorm((HYPRE_IJVector)reference, (HYPRE_IJVector)x,
                                            "L2", norm);
      return;
   }
   HYPRE_Vector error = NULL;
   HYPRE_Int    code  = hypredrv_AlgebraVectorCreateLike(kind, x, &error);
   if (error) code |= StructuredDifference(kind, reference, x, error);
   *norm = -1.0;
   if (!code) hypredrv_AlgebraVectorNormL2(kind, error, norm);
   AlgebraNormFailure(code | !error, "Error norm", norm);
   hypredrv_AlgebraVectorDestroy(kind, error);
}
