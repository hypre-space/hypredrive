/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "internal/algebra.h"
#include <math.h>
#include "_hypre_IJ_mv.h"
#include "_hypre_parcsr_mv.h"
#include "internal/error.h"
#include "internal/linsys.h"
#include "internal/utils.h"
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
/* hypre's internal Struct/SStruct headers are confined to this adapter. */
#include "HYPRE_sstruct_mv.h"
#include "HYPRE_struct_mv.h"
#include "_hypre_sstruct_ls.h"
#include "_hypre_sstruct_mv.h"
#include "_hypre_struct_mv.h"
#endif

const char *
hypredrv_InterfaceName(hypredrv_Interface kind)
{
   switch (kind)
   {
      case HYPREDRV_INTERFACE_STRUCT:
         return "struct";
      case HYPREDRV_INTERFACE_SSTRUCT:
         return "sstruct";
      case HYPREDRV_INTERFACE_IJ:
      default:
         return "ij";
   }
}

int
hypredrv_InterfaceIsAvailable(hypredrv_Interface kind)
{
   return kind == HYPREDRV_INTERFACE_IJ || HYPREDRV_HAVE_STRUCTURED_STRUCT;
}

/*-----------------------------------------------------------------------------
 * IJ/ParCSR implementation
 *-----------------------------------------------------------------------------*/

static hypre_ParVector *
IJParVector(HYPRE_Vector vector)
{
   void *object = NULL;
   HYPRE_IJVectorGetObject((HYPRE_IJVector)vector, &object);
   return (hypre_ParVector *)object;
}

static hypre_ParCSRMatrix *
IJParCSRMatrix(HYPRE_Matrix matrix)
{
   void *object = NULL;
   HYPRE_IJMatrixGetObject((HYPRE_IJMatrix)matrix, &object);
   return (hypre_ParCSRMatrix *)object;
}

static HYPRE_Int
IJVectorCreateLike(HYPRE_Vector like, HYPRE_Vector *created)
{
   HYPRE_IJVector       source = (HYPRE_IJVector)like, vector = NULL;
   HYPRE_BigInt         first = 0, last = -1;
   hypre_ParVector     *par = IJParVector(like);
   HYPRE_MemoryLocation location =
      par ? hypre_ParVectorMemoryLocation(par) : HYPRE_MEMORY_HOST;
   HYPRE_Int code = HYPRE_IJVectorGetLocalRange(source, &first, &last);
   code |= HYPRE_IJVectorCreate(hypre_IJVectorComm((hypre_IJVector *)source), first, last,
                                &vector);
   if (!vector) return code ? code : HYPRE_ERROR_GENERIC;
   code |= HYPRE_IJVectorSetObjectType(vector, HYPRE_PARCSR);
   code |= HYPRE_IJVectorInitialize_v2(vector, location);
   code |= HYPRE_IJVectorAssemble(vector);
   *created = (HYPRE_Vector)vector;
   return code;
}

/*-----------------------------------------------------------------------------
 * Struct/SStruct helpers
 *-----------------------------------------------------------------------------*/

#if HYPREDRV_HAVE_STRUCTURED_STRUCT
/* Where the data actually lives. Without GPU support every location label is
 * host memory: hypre's default label is "device" even on CPU-only builds. */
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

static int
StructGridsEqual(hypre_StructGrid *a, hypre_StructGrid *b)
{
   if (a == b) return 1;
   if (!a || !b || hypre_StructGridNDim(a) != hypre_StructGridNDim(b)) return 0;
   HYPRE_Int       ndim    = hypre_StructGridNDim(a);
   hypre_BoxArray *boxes_a = hypre_StructGridBoxes(a);
   hypre_BoxArray *boxes_b = hypre_StructGridBoxes(b);
   if (!boxes_a || !boxes_b) return boxes_a == boxes_b;
   if (hypre_BoxArraySize(boxes_a) != hypre_BoxArraySize(boxes_b)) return 0;
   if (hypre_StructGridGlobalSize(a) != hypre_StructGridGlobalSize(b)) return 0;
   for (HYPRE_Int d = 0; d < ndim; d++)
   {
      if (hypre_IndexD(hypre_StructGridPeriodic(a), d) !=
          hypre_IndexD(hypre_StructGridPeriodic(b), d))
         return 0;
   }
   for (HYPRE_Int i = 0; i < hypre_BoxArraySize(boxes_a); i++)
   {
      hypre_Box *box_a = hypre_BoxArrayBox(boxes_a, i);
      hypre_Box *box_b = hypre_BoxArrayBox(boxes_b, i);
      for (HYPRE_Int d = 0; d < ndim; d++)
      {
         if (hypre_BoxIMinD(box_a, d) != hypre_BoxIMinD(box_b, d) ||
             hypre_BoxIMaxD(box_a, d) != hypre_BoxIMaxD(box_b, d))
            return 0;
      }
   }
   return 1;
}

static int
SStructGridsEqual(hypre_SStructGrid *a, hypre_SStructGrid *b)
{
   if (a == b) return 1;
   if (!a || !b || hypre_SStructGridNDim(a) != hypre_SStructGridNDim(b) ||
       hypre_SStructGridNParts(a) != hypre_SStructGridNParts(b) ||
       hypre_SStructGridGlobalSize(a) != hypre_SStructGridGlobalSize(b))
      return 0;
   for (HYPRE_Int part = 0; part < hypre_SStructGridNParts(a); part++)
   {
      hypre_SStructPGrid *pa = hypre_SStructGridPGrid(a, part);
      hypre_SStructPGrid *pb = hypre_SStructGridPGrid(b, part);
      if (hypre_SStructPGridNVars(pa) != hypre_SStructPGridNVars(pb)) return 0;
      for (HYPRE_Int var = 0; var < hypre_SStructPGridNVars(pa); var++)
      {
         if (hypre_SStructPGridVarType(pa, var) != hypre_SStructPGridVarType(pb, var) ||
             !StructGridsEqual(hypre_SStructPGridSGrid(pa, var),
                               hypre_SStructPGridSGrid(pb, var)))
            return 0;
      }
   }
   return 1;
}

static int
StructGhostsEqual(hypre_StructVector *a, hypre_StructVector *b)
{
   HYPRE_Int ndim = hypre_StructVectorNDim(a);
   for (HYPRE_Int i = 0; i < 2 * ndim; i++)
   {
      if (hypre_StructVectorNumGhost(a)[i] != hypre_StructVectorNumGhost(b)[i]) return 0;
   }
   return 1;
}

/* Same owned boxes can carry different ghost layouts, part by part and variable by
 * variable, exactly as for Struct vectors. */
static int
SStructGhostsEqual(hypre_SStructVector *a, hypre_SStructVector *b)
{
   for (HYPRE_Int part = 0; part < hypre_SStructVectorNParts(a); part++)
   {
      hypre_SStructPVector *pa = hypre_SStructVectorPVector(a, part);
      hypre_SStructPVector *pb = hypre_SStructVectorPVector(b, part);
      if (!pa || !pb)
      {
         if (pa != pb) return 0;
         continue;
      }
      if (hypre_SStructPVectorNVars(pa) != hypre_SStructPVectorNVars(pb)) return 0;
      for (HYPRE_Int var = 0; var < hypre_SStructPVectorNVars(pa); var++)
      {
         hypre_StructVector *sa = hypre_SStructPVectorSVector(pa, var);
         hypre_StructVector *sb = hypre_SStructPVectorSVector(pb, var);
         if (!sa || !sb)
         {
            if (sa != sb) return 0;
            continue;
         }
         if (!StructGhostsEqual(sa, sb)) return 0;
      }
   }
   return 1;
}

static hypre_SStructGrid *
SStructMatrixGrid(hypre_SStructMatrix *matrix)
{
   hypre_SStructGraph *graph = hypre_SStructMatrixGraph(matrix);
   return graph ? hypre_SStructGraphGrid(graph) : NULL;
}

static HYPRE_MemoryLocation
SStructVectorLocation(hypre_SStructVector *vector)
{
   if (hypre_SStructVectorObjectType(vector) != HYPRE_SSTRUCT)
      return HYPRE_MEMORY_UNDEFINED;
   for (HYPRE_Int part = 0; part < hypre_SStructVectorNParts(vector); part++)
   {
      hypre_SStructPVector *pvector = hypre_SStructVectorPVector(vector, part);
      if (pvector && hypre_SStructPVectorNVars(pvector) > 0 &&
          hypre_SStructPVectorSVector(pvector, 0))
         return ActualLocation(
            hypre_StructVectorMemoryLocation(hypre_SStructPVectorSVector(pvector, 0)));
   }
   return HYPRE_MEMORY_UNDEFINED;
}

static HYPRE_MemoryLocation
SStructMatrixLocation(hypre_SStructMatrix *matrix)
{
   if (hypre_SStructMatrixObjectType(matrix) != HYPRE_SSTRUCT)
      return HYPRE_MEMORY_UNDEFINED;
   for (HYPRE_Int part = 0; part < hypre_SStructMatrixNParts(matrix); part++)
   {
      hypre_SStructPMatrix *pmatrix = hypre_SStructMatrixPMatrix(matrix, part);
      if (!pmatrix) continue;
      /* Diagonal blocks first; a system coupling only different variables has
       * none, so any populated block of the part decides. */
      for (HYPRE_Int var = 0; var < hypre_SStructPMatrixNVars(pmatrix); var++)
      {
         hypre_StructMatrix *smatrix = hypre_SStructPMatrixSMatrix(pmatrix, var, var);
         if (smatrix) return ActualLocation(hypre_StructMatrixMemoryLocation(smatrix));
      }
      for (HYPRE_Int row = 0; row < hypre_SStructPMatrixNVars(pmatrix); row++)
      {
         for (HYPRE_Int col = 0; col < hypre_SStructPMatrixNVars(pmatrix); col++)
         {
            hypre_StructMatrix *smatrix = hypre_SStructPMatrixSMatrix(pmatrix, row, col);
            if (smatrix) return ActualLocation(hypre_StructMatrixMemoryLocation(smatrix));
         }
      }
   }
   /* Only unstructured couplings (graph entries) remain. */
   hypre_ParCSRMatrix *unstructured = hypre_SStructMatrixParCSRMatrix(matrix);
   if (unstructured)
      return ActualLocation(hypre_ParCSRMatrixMemoryLocation(unstructured));
   return HYPRE_MEMORY_UNDEFINED;
}
#endif /* HYPREDRV_HAVE_STRUCTURED_STRUCT */

/*-----------------------------------------------------------------------------
 * Vector and matrix operations
 *-----------------------------------------------------------------------------*/

HYPRE_Int
hypredrv_AlgebraVectorCreateLike(hypredrv_Interface kind, HYPRE_Vector like,
                                 HYPRE_Vector *created)
{
   *created = NULL;
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         return IJVectorCreateLike(like, created);
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
      {
         HYPRE_StructVector clone = NULL;
         HYPRE_Int code = HYPRE_StructVectorClone((HYPRE_StructVector)like, &clone);
         if (!clone) return code ? code : HYPRE_ERROR_GENERIC;
         code |= HYPRE_StructVectorSetConstantValues(clone, 0.0);
         *created = (HYPRE_Vector)clone;
         return code;
      }
      case HYPREDRV_INTERFACE_SSTRUCT:
      {
         /* No public clone exists; the Krylov helper preserves the object type
          * and ghost layout, and returns an assembled zero vector. */
         void *clone = hypre_SStructKrylovCreateVector((void *)like);
         if (!clone) return HYPRE_ERROR_GENERIC;
         *created = (HYPRE_Vector)clone;
         return HYPRE_SStructVectorSetConstantValues((HYPRE_SStructVector)clone, 0.0);
      }
#endif
      default:
         return HYPRE_ERROR_GENERIC;
   }
}

HYPRE_Int
hypredrv_AlgebraVectorFill(hypredrv_Interface kind, HYPRE_Vector vector,
                           HYPRE_Complex value)
{
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         return HYPRE_ParVectorSetConstantValues((HYPRE_ParVector)IJParVector(vector),
                                                 value);
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         return HYPRE_StructVectorSetConstantValues((HYPRE_StructVector)vector, value);
      case HYPREDRV_INTERFACE_SSTRUCT:
         return HYPRE_SStructVectorSetConstantValues((HYPRE_SStructVector)vector, value);
#endif
      default:
         return HYPRE_ERROR_GENERIC;
   }
}

HYPRE_Int
hypredrv_AlgebraVectorCopy(hypredrv_Interface kind, HYPRE_Vector x, HYPRE_Vector y)
{
   if (x == y) return 0;
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         return HYPRE_ParVectorCopy((HYPRE_ParVector)IJParVector(x),
                                    (HYPRE_ParVector)IJParVector(y));
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         return HYPRE_StructVectorCopy((HYPRE_StructVector)x, (HYPRE_StructVector)y);
      case HYPREDRV_INTERFACE_SSTRUCT:
         return HYPRE_SStructVectorCopy((HYPRE_SStructVector)x, (HYPRE_SStructVector)y);
#endif
      default:
         return HYPRE_ERROR_GENERIC;
   }
}

HYPRE_Int
hypredrv_AlgebraVectorAxpy(hypredrv_Interface kind, HYPRE_Complex alpha, HYPRE_Vector x,
                           HYPRE_Vector y)
{
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         return HYPRE_ParVectorAxpy(alpha, (HYPRE_ParVector)IJParVector(x),
                                    (HYPRE_ParVector)IJParVector(y));
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         /* Struct axpy computes y = alpha*x + beta*y; SStruct has no beta. */
         return HYPRE_StructVectorAxpy(alpha, (HYPRE_StructVector)x, 1.0,
                                       (HYPRE_StructVector)y);
      case HYPREDRV_INTERFACE_SSTRUCT:
         return HYPRE_SStructVectorAxpy(alpha, (HYPRE_SStructVector)x,
                                        (HYPRE_SStructVector)y);
#endif
      default:
         return HYPRE_ERROR_GENERIC;
   }
}

HYPRE_Int
hypredrv_AlgebraVectorInnerProd(hypredrv_Interface kind, HYPRE_Vector x, HYPRE_Vector y,
                                HYPRE_Real *result)
{
   *result = 0.0;
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         return HYPRE_ParVectorInnerProd((HYPRE_ParVector)IJParVector(x),
                                         (HYPRE_ParVector)IJParVector(y), result);
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         return HYPRE_StructVectorInnerProd((HYPRE_StructVector)x, (HYPRE_StructVector)y,
                                            result);
      case HYPREDRV_INTERFACE_SSTRUCT:
         return HYPRE_SStructVectorInnerProd((HYPRE_SStructVector)x,
                                             (HYPRE_SStructVector)y, result);
#endif
      default:
         return HYPRE_ERROR_GENERIC;
   }
}

HYPRE_Int
hypredrv_AlgebraMatvec(hypredrv_Interface kind, HYPRE_Complex alpha, HYPRE_Matrix A,
                       HYPRE_Vector x, HYPRE_Complex beta, HYPRE_Vector y)
{
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         return HYPRE_ParCSRMatrixMatvec(alpha, (HYPRE_ParCSRMatrix)IJParCSRMatrix(A),
                                         (HYPRE_ParVector)IJParVector(x), beta,
                                         (HYPRE_ParVector)IJParVector(y));
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         return HYPRE_StructMatrixMatvec(alpha, (HYPRE_StructMatrix)A,
                                         (HYPRE_StructVector)x, beta,
                                         (HYPRE_StructVector)y);
      case HYPREDRV_INTERFACE_SSTRUCT:
         return HYPRE_SStructMatrixMatvec(alpha, (HYPRE_SStructMatrix)A,
                                          (HYPRE_SStructVector)x, beta,
                                          (HYPRE_SStructVector)y);
#endif
      default:
         return HYPRE_ERROR_GENERIC;
   }
}

void
hypredrv_AlgebraVectorDestroy(hypredrv_Interface kind, HYPRE_Vector vector)
{
   if (!vector) return;
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         HYPRE_IJVectorDestroy((HYPRE_IJVector)vector);
         break;
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         HYPRE_StructVectorDestroy((HYPRE_StructVector)vector);
         break;
      case HYPREDRV_INTERFACE_SSTRUCT:
         HYPRE_SStructVectorDestroy((HYPRE_SStructVector)vector);
         break;
#endif
      default:
         break;
   }
}

void
hypredrv_AlgebraMatrixDestroy(hypredrv_Interface kind, HYPRE_Matrix matrix)
{
   if (!matrix) return;
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         HYPRE_IJMatrixDestroy((HYPRE_IJMatrix)matrix);
         break;
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         HYPRE_StructMatrixDestroy((HYPRE_StructMatrix)matrix);
         break;
      case HYPREDRV_INTERFACE_SSTRUCT:
         HYPRE_SStructMatrixDestroy((HYPRE_SStructMatrix)matrix);
         break;
#endif
      default:
         break;
   }
}

/*-----------------------------------------------------------------------------
 * Metadata
 *-----------------------------------------------------------------------------*/

MPI_Comm
hypredrv_AlgebraVectorComm(hypredrv_Interface kind, HYPRE_Vector vector)
{
   if (!vector) return MPI_COMM_NULL;
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         return hypredrv_IJVectorComm((HYPRE_IJVector)vector);
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         return hypre_StructVectorComm((hypre_StructVector *)vector);
      case HYPREDRV_INTERFACE_SSTRUCT:
         return hypre_SStructVectorComm((hypre_SStructVector *)vector);
#endif
      default:
         return MPI_COMM_NULL;
   }
}

MPI_Comm
hypredrv_AlgebraMatrixComm(hypredrv_Interface kind, HYPRE_Matrix matrix)
{
   if (!matrix) return MPI_COMM_NULL;
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         return hypredrv_IJMatrixComm((HYPRE_IJMatrix)matrix);
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         return hypre_StructMatrixComm((hypre_StructMatrix *)matrix);
      case HYPREDRV_INTERFACE_SSTRUCT:
         return hypre_SStructMatrixComm((hypre_SStructMatrix *)matrix);
#endif
      default:
         return MPI_COMM_NULL;
   }
}

HYPRE_MemoryLocation
hypredrv_AlgebraVectorMemoryLocation(hypredrv_Interface kind, HYPRE_Vector vector)
{
   if (!vector) return HYPRE_MEMORY_UNDEFINED;
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
      {
         hypre_ParVector *par = IJParVector(vector);
         return par ? hypre_ParVectorMemoryLocation(par) : HYPRE_MEMORY_UNDEFINED;
      }
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         return ActualLocation(
            hypre_StructVectorMemoryLocation((hypre_StructVector *)vector));
      case HYPREDRV_INTERFACE_SSTRUCT:
         return SStructVectorLocation((hypre_SStructVector *)vector);
#endif
      default:
         return HYPRE_MEMORY_UNDEFINED;
   }
}

HYPRE_MemoryLocation
hypredrv_AlgebraMatrixMemoryLocation(hypredrv_Interface kind, HYPRE_Matrix matrix)
{
   if (!matrix) return HYPRE_MEMORY_UNDEFINED;
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
      {
         hypre_ParCSRMatrix *par = IJParCSRMatrix(matrix);
         return par ? hypre_ParCSRMatrixMemoryLocation(par) : HYPRE_MEMORY_UNDEFINED;
      }
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
         return ActualLocation(
            hypre_StructMatrixMemoryLocation((hypre_StructMatrix *)matrix));
      case HYPREDRV_INTERFACE_SSTRUCT:
         return SStructMatrixLocation((hypre_SStructMatrix *)matrix);
#endif
      default:
         return HYPRE_MEMORY_UNDEFINED;
   }
}

/*-----------------------------------------------------------------------------
 * Admission and layout compatibility (rank-local)
 *-----------------------------------------------------------------------------*/

const char *
hypredrv_AlgebraMatrixProblem(hypredrv_Interface kind, MPI_Comm comm, HYPRE_Matrix matrix)
{
   if (!matrix || kind == HYPREDRV_INTERFACE_IJ) return NULL;
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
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
#else
   (void)comm;
   return "this build of hypre does not support Struct/SStruct interfaces";
#endif
}

const char *
hypredrv_AlgebraVectorProblem(hypredrv_Interface kind, MPI_Comm comm, HYPRE_Vector vector)
{
   if (!vector || kind == HYPREDRV_INTERFACE_IJ) return NULL;
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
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
#else
   (void)comm;
   return "this build of hypre does not support Struct/SStruct interfaces";
#endif
}

const char *
hypredrv_AlgebraVectorsMismatch(hypredrv_Interface kind, HYPRE_Vector a, HYPRE_Vector b)
{
   if (!a || !b || a == b || kind == HYPREDRV_INTERFACE_IJ) return NULL;
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
   if (kind == HYPREDRV_INTERFACE_STRUCT)
   {
      hypre_StructVector *va = (hypre_StructVector *)a, *vb = (hypre_StructVector *)b;
      if (!StructGridsEqual(hypre_StructVectorGrid(va), hypre_StructVectorGrid(vb)))
         return "vectors are defined on different grids";
      if (!StructGhostsEqual(va, vb)) return "vectors have different ghost layouts";
   }
   else
   {
      hypre_SStructVector *va = (hypre_SStructVector *)a, *vb = (hypre_SStructVector *)b;
      if (hypre_SStructVectorObjectType(va) != HYPRE_SSTRUCT ||
          hypre_SStructVectorObjectType(vb) != HYPRE_SSTRUCT)
         return "vectors must use HYPRE_SSTRUCT object storage";
      if (!SStructGridsEqual(hypre_SStructVectorGrid(va), hypre_SStructVectorGrid(vb)))
         return "vectors are defined on different grids";
      if (!SStructGhostsEqual(va, vb)) return "vectors have different ghost layouts";
   }
   if (hypredrv_AlgebraVectorMemoryLocation(kind, a) !=
       hypredrv_AlgebraVectorMemoryLocation(kind, b))
      return "vectors reside in different memory locations";
   return NULL;
#else
   return "this build of hypre does not support Struct/SStruct interfaces";
#endif
}

const char *
hypredrv_AlgebraMatrixVectorMismatch(hypredrv_Interface kind, HYPRE_Matrix A,
                                     HYPRE_Vector v)
{
   if (!A || !v || kind == HYPREDRV_INTERFACE_IJ) return NULL;
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
   if (kind == HYPREDRV_INTERFACE_STRUCT)
   {
      if (!StructGridsEqual(hypre_StructMatrixGrid((hypre_StructMatrix *)A),
                            hypre_StructVectorGrid((hypre_StructVector *)v)))
         return "matrix and vector are defined on different grids";
   }
   else if (!SStructGridsEqual(SStructMatrixGrid((hypre_SStructMatrix *)A),
                               hypre_SStructVectorGrid((hypre_SStructVector *)v)))
   {
      return "matrix and vector are defined on different grids";
   }
   if (hypredrv_AlgebraMatrixMemoryLocation(kind, A) !=
       hypredrv_AlgebraVectorMemoryLocation(kind, v))
      return "matrix and vector reside in different memory locations";
   return NULL;
#else
   return "this build of hypre does not support Struct/SStruct interfaces";
#endif
}

const char *
hypredrv_AlgebraMatricesMismatch(hypredrv_Interface kind, HYPRE_Matrix A, HYPRE_Matrix M)
{
   if (!A || !M || A == M || kind == HYPREDRV_INTERFACE_IJ) return NULL;
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
   if (kind == HYPREDRV_INTERFACE_STRUCT)
   {
      if (!StructGridsEqual(hypre_StructMatrixGrid((hypre_StructMatrix *)A),
                            hypre_StructMatrixGrid((hypre_StructMatrix *)M)))
         return "system and preconditioning matrices are defined on different grids";
   }
   else if (!SStructGridsEqual(SStructMatrixGrid((hypre_SStructMatrix *)A),
                               SStructMatrixGrid((hypre_SStructMatrix *)M)))
   {
      return "system and preconditioning matrices are defined on different grids";
   }
   if (hypredrv_AlgebraMatrixMemoryLocation(kind, A) !=
       hypredrv_AlgebraMatrixMemoryLocation(kind, M))
      return "system and preconditioning matrices reside in different memory locations";
   return NULL;
#else
   return "this build of hypre does not support Struct/SStruct interfaces";
#endif
}

int
hypredrv_AlgebraSStructNumParts(hypredrv_Interface kind, HYPRE_Matrix matrix)
{
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
   if (kind == HYPREDRV_INTERFACE_SSTRUCT && matrix)
      return (int)hypre_SStructMatrixNParts((hypre_SStructMatrix *)matrix);
#else
   (void)kind;
   (void)matrix;
#endif
   return 0;
}

int
hypredrv_AlgebraSStructCellCentered(hypredrv_Interface kind, HYPRE_Matrix matrix)
{
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
   if (kind != HYPREDRV_INTERFACE_SSTRUCT || !matrix) return 0;
   hypre_SStructGrid *grid = SStructMatrixGrid((hypre_SStructMatrix *)matrix);
   if (!grid) return 0;
   for (HYPRE_Int part = 0; part < hypre_SStructGridNParts(grid); part++)
   {
      hypre_SStructPGrid *pgrid = hypre_SStructGridPGrid(grid, part);
      for (HYPRE_Int var = 0; var < hypre_SStructPGridNVars(pgrid); var++)
      {
         if (hypre_SStructPGridVarType(pgrid, var) != HYPRE_SSTRUCT_VARIABLE_CELL)
            return 0;
      }
   }
   return 1;
#else
   (void)kind;
   (void)matrix;
   return 0;
#endif
}

int
hypredrv_AlgebraSStructMaxVars(hypredrv_Interface kind, HYPRE_Matrix matrix)
{
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
   if (kind != HYPREDRV_INTERFACE_SSTRUCT || !matrix) return 0;
   hypre_SStructGrid *grid  = SStructMatrixGrid((hypre_SStructMatrix *)matrix);
   int                nvars = 0;
   if (!grid) return 0;
   for (HYPRE_Int part = 0; part < hypre_SStructGridNParts(grid); part++)
   {
      int count = (int)hypre_SStructPGridNVars(hypre_SStructGridPGrid(grid, part));
      if (count > nvars) nvars = count;
   }
   return nvars;
#else
   (void)kind;
   (void)matrix;
   return 0;
#endif
}

long long
hypredrv_AlgebraMatrixGlobalSize(hypredrv_Interface kind, HYPRE_Matrix matrix)
{
   if (!matrix) return -1;
   switch (kind)
   {
      case HYPREDRV_INTERFACE_IJ:
         return hypredrv_LinearSystemMatrixGetNumRows((HYPRE_IJMatrix)matrix);
#if HYPREDRV_HAVE_STRUCTURED_STRUCT
      case HYPREDRV_INTERFACE_STRUCT:
      {
         hypre_StructGrid *grid = hypre_StructMatrixGrid((hypre_StructMatrix *)matrix);
         return grid ? (long long)hypre_StructGridGlobalSize(grid) : -1;
      }
      case HYPREDRV_INTERFACE_SSTRUCT:
      {
         hypre_SStructGrid *grid = SStructMatrixGrid((hypre_SStructMatrix *)matrix);
         return grid ? (long long)hypre_SStructGridGlobalSize(grid) : -1;
      }
#endif
      default:
         return -1;
   }
}

/*-----------------------------------------------------------------------------
 * L2 norms
 *-----------------------------------------------------------------------------*/

static void
AlgebraRecordFailure(HYPRE_Int code, const char *operation, double *norm)
{
   if (!code) return;
   hypredrv_ErrorCodeSet(ERROR_HYPRE_INTERNAL);
   hypredrv_ErrorMsgAdd("%s: hypre vector operation failed", operation);
   *norm = -1.0;
}

void
hypredrv_AlgebraVectorNormL2(hypredrv_Interface kind, HYPRE_Vector vector, double *norm)
{
   if (kind == HYPREDRV_INTERFACE_IJ)
   {
      hypredrv_LinearSystemComputeVectorNorm((HYPRE_IJVector)vector, "L2", norm);
      return;
   }
   if (!vector || !norm)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      if (norm) *norm = -1.0;
      return;
   }
   HYPRE_Real dot  = 0.0;
   HYPRE_Int  code = hypredrv_AlgebraVectorInnerProd(kind, vector, vector, &dot);
   *norm           = sqrt((double)dot);
   AlgebraRecordFailure(code, "Vector norm", norm);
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
   HYPRE_Int code = 0;
   if (!*work) code = hypredrv_AlgebraVectorCreateLike(kind, b, work);
   if (!*work)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      hypredrv_ErrorMsgAdd("Residual norm: failed to create a work vector");
      *norm = -1.0;
      return;
   }
   /* r = b - A*x */
   code |= hypredrv_AlgebraVectorCopy(kind, b, *work);
   code |= hypredrv_AlgebraMatvec(kind, -1.0, A, x, 1.0, *work);
   hypredrv_AlgebraVectorNormL2(kind, *work, norm);
   AlgebraRecordFailure(code, "Residual norm", norm);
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
   if (!error)
   {
      hypredrv_ErrorCodeSet(ERROR_UNKNOWN);
      hypredrv_ErrorMsgAdd("Error norm: failed to create a work vector");
      *norm = -1.0;
      return;
   }
   code |= hypredrv_AlgebraVectorCopy(kind, x, error);
   code |= hypredrv_AlgebraVectorAxpy(kind, -1.0, reference, error);
   hypredrv_AlgebraVectorNormL2(kind, error, norm);
   AlgebraRecordFailure(code, "Error norm", norm);
   hypredrv_AlgebraVectorDestroy(kind, error);
}
