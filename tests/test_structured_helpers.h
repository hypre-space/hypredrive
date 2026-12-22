/******************************************************************************
 * Copyright (c) 2026 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef TEST_STRUCTURED_HELPERS_HEADER
#define TEST_STRUCTURED_HELPERS_HEADER

/* Struct/SStruct test systems, built solely with hypre's construction
 * APIs (hypre >= 3.0.0). Every builder works on MPI_COMM_WORLD with any number
 * of ranks: 2D grids are cut into strips along y, and the two-part SStruct
 * system places its parts on different ranks when more than one is available.
 *
 * - Struct Poisson: 5-point Laplacian on an n x n grid.
 * - SStruct system: one part, two cell-centered variables, each a 5-point
 *   Laplacian coupled to the other variable at the same cell.
 * - SStruct two-part: one scalar variable per part; the parts sit side by side
 *   in one index space and are coupled through SetNeighborPart, so the stencil
 *   crosses the part boundary. */

#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include "HYPRE.h"
#include "HYPRE_sstruct_ls.h"
#include "HYPRE_sstruct_mv.h"
#include "HYPRE_struct_ls.h"
#include "HYPRE_struct_mv.h"
#include "test_helpers.h"
#ifdef HYPRE_USING_GPU
#include "_hypre_utilities.h"
#endif

/* hypre reads the values of a SetBoxValues call in the object's memory location,
 * so host-built values are staged where new objects are created. The staged
 * copy replaces (and frees) the host buffer; release it with
 * test_structured_values_free. */
static inline HYPRE_Complex *
test_structured_values_stage(HYPRE_Complex *host, size_t count)
{
#ifdef HYPRE_USING_GPU
   HYPRE_MemoryLocation location = HYPRE_MEMORY_HOST;
   HYPRE_GetMemoryLocation(&location);
   if (location == HYPRE_MEMORY_DEVICE)
   {
      HYPRE_Complex *staged = hypre_TAlloc(HYPRE_Complex, count, HYPRE_MEMORY_DEVICE);
      hypre_TMemcpy(staged, host, HYPRE_Complex, count, HYPRE_MEMORY_DEVICE,
                    HYPRE_MEMORY_HOST);
      free(host);
      return staged;
   }
#else
   (void)count;
#endif
   return host;
}

static inline void
test_structured_values_free(HYPRE_Complex *values)
{
#ifdef HYPRE_USING_GPU
   HYPRE_MemoryLocation location = HYPRE_MEMORY_HOST;
   HYPRE_GetMemoryLocation(&location);
   if (location == HYPRE_MEMORY_DEVICE)
   {
      hypre_TFree(values, HYPRE_MEMORY_DEVICE);
      return;
   }
#endif
   free(values);
}

/* This rank's strip [*lo, *hi] of the rows 1..n (empty when lo > hi). */
static inline void
test_structured_strip(int n, int *lo, int *hi)
{
   int rank = 0, size = 1;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   *lo = 1 + (int)(((long long)n * rank) / size);
   *hi = (int)(((long long)n * (rank + 1)) / size);
}

/* Values of the 5-point stencil {C, W, E, S, N} over the box [ilo, ihi], with
 * entries leaving the domain x in [xmin, xmax], y in [1, n] set to zero. */
static inline HYPRE_Complex *
test_structured_stencil_values(const HYPRE_Int *ilo, const HYPRE_Int *ihi, int xmin,
                               int xmax, int n, double center, double offdiag)
{
   int            nx = ihi[0] - ilo[0] + 1, ny = ihi[1] - ilo[1] + 1;
   HYPRE_Complex *values =
      (HYPRE_Complex *)malloc(sizeof(HYPRE_Complex) * 5 * (size_t)nx * (size_t)ny);
   size_t k = 0;
   ASSERT_NOT_NULL(values);
   for (int j = ilo[1]; j <= ihi[1]; j++)
   {
      for (int i = ilo[0]; i <= ihi[0]; i++)
      {
         values[k++] = center;
         values[k++] = i > xmin ? offdiag : 0.0;
         values[k++] = i < xmax ? offdiag : 0.0;
         values[k++] = j > 1 ? offdiag : 0.0;
         values[k++] = j < n ? offdiag : 0.0;
      }
   }
   return test_structured_values_stage(values, k);
}

/*-----------------------------------------------------------------------------
 * Struct
 *-----------------------------------------------------------------------------*/

typedef struct
{
   HYPRE_StructGrid    grid;
   HYPRE_StructStencil stencil;
   HYPRE_StructMatrix  A;
   HYPRE_StructVector  b;    /* A * xref */
   HYPRE_StructVector  x;    /* zero */
   HYPRE_StructVector  xref; /* ones */
   int                 n;
} TestStructSystem;

static inline HYPRE_StructVector
test_struct_vector_create(HYPRE_StructGrid grid, double value)
{
   HYPRE_StructVector vector = NULL;
   ASSERT_EQ(HYPRE_StructVectorCreate(MPI_COMM_WORLD, grid, &vector), 0);
   ASSERT_EQ(HYPRE_StructVectorInitialize(vector), 0);
   ASSERT_EQ(HYPRE_StructVectorSetConstantValues(vector, value), 0);
   ASSERT_EQ(HYPRE_StructVectorAssemble(vector), 0);
   return vector;
}

static inline HYPRE_StructGrid
test_struct_grid_create(int n)
{
   HYPRE_StructGrid grid = NULL;
   int              lo, hi;
   test_structured_strip(n, &lo, &hi);
   ASSERT_EQ(HYPRE_StructGridCreate(MPI_COMM_WORLD, 2, &grid), 0);
   if (lo <= hi)
   {
      HYPRE_Int ilo[2] = {1, lo}, ihi[2] = {n, hi};
      ASSERT_EQ(HYPRE_StructGridSetExtents(grid, ilo, ihi), 0);
   }
   ASSERT_EQ(HYPRE_StructGridAssemble(grid), 0);
   return grid;
}

/* A 5-point operator on `grid` with the given center and off-diagonal values. */
static inline HYPRE_StructMatrix
test_struct_matrix_create(HYPRE_StructGrid grid, HYPRE_StructStencil stencil, int n,
                          double center, double offdiag)
{
   HYPRE_StructMatrix A = NULL;
   int                lo, hi;
   test_structured_strip(n, &lo, &hi);
   ASSERT_EQ(HYPRE_StructMatrixCreate(MPI_COMM_WORLD, grid, stencil, &A), 0);
   ASSERT_EQ(HYPRE_StructMatrixInitialize(A), 0);
   if (lo <= hi)
   {
      HYPRE_Int      ilo[2] = {1, lo}, ihi[2] = {n, hi}, entries[5] = {0, 1, 2, 3, 4};
      HYPRE_Complex *values =
         test_structured_stencil_values(ilo, ihi, 1, n, n, center, offdiag);
      ASSERT_EQ(HYPRE_StructMatrixSetBoxValues(A, ilo, ihi, 5, entries, values), 0);
      test_structured_values_free(values);
   }
   ASSERT_EQ(HYPRE_StructMatrixAssemble(A), 0);
   return A;
}

static inline void
test_struct_system_create(int n, TestStructSystem *sys)
{
   HYPRE_Int offsets[5][2] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};
   sys->n                  = n;
   sys->grid               = test_struct_grid_create(n);
   ASSERT_EQ(HYPRE_StructStencilCreate(2, 5, &sys->stencil), 0);
   for (int e = 0; e < 5; e++)
      ASSERT_EQ(HYPRE_StructStencilSetElement(sys->stencil, e, offsets[e]), 0);
   sys->A    = test_struct_matrix_create(sys->grid, sys->stencil, n, 4.0, -1.0);
   sys->xref = test_struct_vector_create(sys->grid, 1.0);
   sys->x    = test_struct_vector_create(sys->grid, 0.0);
   sys->b    = test_struct_vector_create(sys->grid, 0.0);
   ASSERT_EQ(HYPRE_StructMatrixMatvec(1.0, sys->A, sys->xref, 0.0, sys->b), 0);
}

static inline void
test_struct_system_destroy(TestStructSystem *sys)
{
   HYPRE_StructVectorDestroy(sys->xref);
   HYPRE_StructVectorDestroy(sys->x);
   HYPRE_StructVectorDestroy(sys->b);
   HYPRE_StructMatrixDestroy(sys->A);
   HYPRE_StructStencilDestroy(sys->stencil);
   HYPRE_StructGridDestroy(sys->grid);
}

/* ||b - A x|| / ||b|| computed with hypre directly. */
static inline double
test_struct_relative_residual(HYPRE_StructMatrix A, HYPRE_StructVector b,
                              HYPRE_StructVector x)
{
   HYPRE_StructVector r     = NULL;
   HYPRE_Real         r_dot = 0.0, b_dot = 0.0;
   ASSERT_EQ(HYPRE_StructVectorClone(b, &r), 0);
   ASSERT_EQ(HYPRE_StructMatrixMatvec(-1.0, A, x, 1.0, r), 0);
   ASSERT_EQ(HYPRE_StructVectorInnerProd(r, r, &r_dot), 0);
   ASSERT_EQ(HYPRE_StructVectorInnerProd(b, b, &b_dot), 0);
   HYPRE_StructVectorDestroy(r);
   return sqrt((double)r_dot) / (b_dot > 0.0 ? sqrt((double)b_dot) : 1.0);
}

/* ||x - y|| computed with hypre directly. */
static inline double
test_struct_distance(HYPRE_StructVector x, HYPRE_StructVector y)
{
   HYPRE_StructVector d   = NULL;
   HYPRE_Real         dot = 0.0;
   ASSERT_EQ(HYPRE_StructVectorClone(x, &d), 0);
   ASSERT_EQ(HYPRE_StructVectorAxpy(-1.0, y, 1.0, d), 0);
   ASSERT_EQ(HYPRE_StructVectorInnerProd(d, d, &dot), 0);
   HYPRE_StructVectorDestroy(d);
   return sqrt((double)dot);
}

/*-----------------------------------------------------------------------------
 * SStruct
 *-----------------------------------------------------------------------------*/

typedef struct
{
   HYPRE_SStructGrid    grid;
   HYPRE_SStructStencil stencils[2];
   HYPRE_SStructGraph   graph;
   HYPRE_SStructMatrix  A;
   HYPRE_SStructVector  b;    /* A * xref */
   HYPRE_SStructVector  x;    /* zero */
   HYPRE_SStructVector  xref; /* ones */
   int                  n;
   int                  nparts;
   int                  nvars;
   int                  object_type;
} TestSStructSystem;

static inline HYPRE_SStructVector
test_sstruct_vector_create(const TestSStructSystem *sys, double value)
{
   HYPRE_SStructVector vector = NULL;
   ASSERT_EQ(HYPRE_SStructVectorCreate(MPI_COMM_WORLD, sys->grid, &vector), 0);
   ASSERT_EQ(HYPRE_SStructVectorSetObjectType(vector, sys->object_type), 0);
   ASSERT_EQ(HYPRE_SStructVectorInitialize(vector), 0);
   ASSERT_EQ(HYPRE_SStructVectorSetConstantValues(vector, value), 0);
   ASSERT_EQ(HYPRE_SStructVectorAssemble(vector), 0);
   return vector;
}

/* The box this rank owns on `part` of the two-part layout: part p covers
 * x in [1 + p*n, n + p*n], y in [1, n]. One rank owns both parts; with more
 * ranks, part p is cut into y strips over the ranks of its half. Returns 0 when
 * this rank owns nothing on the part. */
static inline int
test_sstruct_two_part_box(int n, int part, HYPRE_Int *ilo, HYPRE_Int *ihi)
{
   int rank = 0, size = 1;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   int first = size == 1 ? 0 : (part == 0 ? 0 : size / 2);
   int count = size == 1 ? 1 : (part == 0 ? size / 2 : size - size / 2);
   if (rank < first || rank >= first + count) return 0;
   int local = rank - first;
   ilo[0]    = 1 + part * n;
   ihi[0]    = n + part * n;
   ilo[1]    = 1 + (int)(((long long)n * local) / count);
   ihi[1]    = (int)(((long long)n * (local + 1)) / count);
   return ilo[1] <= ihi[1];
}

static inline void
test_sstruct_finish(TestSStructSystem *sys)
{
   ASSERT_EQ(HYPRE_SStructMatrixAssemble(sys->A), 0);
   sys->xref = test_sstruct_vector_create(sys, 1.0);
   sys->x    = test_sstruct_vector_create(sys, 0.0);
   sys->b    = test_sstruct_vector_create(sys, 0.0);
   ASSERT_EQ(HYPRE_SStructMatrixMatvec(1.0, sys->A, sys->xref, 0.0, sys->b), 0);
}

/* Two scalar parts coupled across their shared boundary. */
static inline void
test_sstruct_two_part_create(int n, int object_type, TestSStructSystem *sys)
{
   HYPRE_Int             offsets[5][2] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};
   HYPRE_SStructVariable vartypes[1]   = {HYPRE_SSTRUCT_VARIABLE_CELL};
   /* hypre reads three entries in 2D too. */
   HYPRE_Int             index_map[3] = {0, 1, 2}, index_dir[3] = {1, 1, 1};
   HYPRE_Int             ilo[2], ihi[2];
   *sys             = (TestSStructSystem){0};
   sys->n           = n;
   sys->nparts      = 2;
   sys->nvars       = 1;
   sys->object_type = object_type;

   ASSERT_EQ(HYPRE_SStructGridCreate(MPI_COMM_WORLD, 2, 2, &sys->grid), 0);
   for (int part = 0; part < 2; part++)
   {
      if (test_sstruct_two_part_box(n, part, ilo, ihi))
         ASSERT_EQ(HYPRE_SStructGridSetExtents(sys->grid, part, ilo, ihi), 0);
      ASSERT_EQ(HYPRE_SStructGridSetVariables(sys->grid, part, 1, vartypes), 0);
   }
   /* The parts share one index space: the cells just right of part 0 are the
    * first column of part 1, and the cells just left of part 1 are the last
    * column of part 0. */
   for (int part = 0; part < 2; part++)
   {
      if (!test_sstruct_two_part_box(n, part, ilo, ihi)) continue;
      HYPRE_Int column  = part == 0 ? n + 1 : n;
      HYPRE_Int b_lo[2] = {column, ilo[1]}, b_hi[2] = {column, ihi[1]};
      ASSERT_EQ(HYPRE_SStructGridSetNeighborPart(sys->grid, part, b_lo, b_hi, 1 - part,
                                                 b_lo, b_hi, index_map, index_dir),
                0);
   }
   ASSERT_EQ(HYPRE_SStructGridAssemble(sys->grid), 0);

   ASSERT_EQ(HYPRE_SStructStencilCreate(2, 5, &sys->stencils[0]), 0);
   for (int e = 0; e < 5; e++)
      ASSERT_EQ(HYPRE_SStructStencilSetEntry(sys->stencils[0], e, offsets[e], 0), 0);

   ASSERT_EQ(HYPRE_SStructGraphCreate(MPI_COMM_WORLD, sys->grid, &sys->graph), 0);
   ASSERT_EQ(HYPRE_SStructGraphSetObjectType(sys->graph, object_type), 0);
   for (int part = 0; part < 2; part++)
      ASSERT_EQ(HYPRE_SStructGraphSetStencil(sys->graph, part, 0, sys->stencils[0]), 0);
   ASSERT_EQ(HYPRE_SStructGraphAssemble(sys->graph), 0);

   ASSERT_EQ(HYPRE_SStructMatrixCreate(MPI_COMM_WORLD, sys->graph, &sys->A), 0);
   ASSERT_EQ(HYPRE_SStructMatrixSetObjectType(sys->A, object_type), 0);
   ASSERT_EQ(HYPRE_SStructMatrixInitialize(sys->A), 0);
   for (int part = 0; part < 2; part++)
   {
      if (!test_sstruct_two_part_box(n, part, ilo, ihi)) continue;
      HYPRE_Int entries[5] = {0, 1, 2, 3, 4};
      /* The domain spans both parts, so the stencil keeps its entry across the
       * shared boundary. */
      HYPRE_Complex *values =
         test_structured_stencil_values(ilo, ihi, 1, 2 * n, n, 4.0, -1.0);
      ASSERT_EQ(
         HYPRE_SStructMatrixSetBoxValues(sys->A, part, ilo, ihi, 0, 5, entries, values),
         0);
      test_structured_values_free(values);
   }
   test_sstruct_finish(sys);
}

/* One part with two coupled cell-centered variables:
 *    (0.2 - Laplace) u + 0.1 v = f,   (0.2 - Laplace) v + 0.1 u = g.
 * The shift keeps the coupled system positive definite. */
static inline void
test_sstruct_coupled_create(int n, TestSStructSystem *sys)
{
   HYPRE_Int             offsets[5][2] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};
   HYPRE_SStructVariable vartypes[2]   = {HYPRE_SSTRUCT_VARIABLE_CELL,
                                          HYPRE_SSTRUCT_VARIABLE_CELL};
   int                   lo, hi;
   *sys             = (TestSStructSystem){0};
   sys->n           = n;
   sys->nparts      = 1;
   sys->nvars       = 2;
   sys->object_type = HYPRE_SSTRUCT;
   test_structured_strip(n, &lo, &hi);
   HYPRE_Int ilo[2] = {1, lo}, ihi[2] = {n, hi};

   ASSERT_EQ(HYPRE_SStructGridCreate(MPI_COMM_WORLD, 2, 1, &sys->grid), 0);
   if (lo <= hi) ASSERT_EQ(HYPRE_SStructGridSetExtents(sys->grid, 0, ilo, ihi), 0);
   ASSERT_EQ(HYPRE_SStructGridSetVariables(sys->grid, 0, 2, vartypes), 0);
   ASSERT_EQ(HYPRE_SStructGridAssemble(sys->grid), 0);

   /* Entries 0-4 couple a variable to itself; entry 5 to the other variable. */
   for (int var = 0; var < 2; var++)
   {
      ASSERT_EQ(HYPRE_SStructStencilCreate(2, 6, &sys->stencils[var]), 0);
      for (int e = 0; e < 5; e++)
         ASSERT_EQ(HYPRE_SStructStencilSetEntry(sys->stencils[var], e, offsets[e], var),
                   0);
      ASSERT_EQ(HYPRE_SStructStencilSetEntry(sys->stencils[var], 5, offsets[0], 1 - var),
                0);
   }
   ASSERT_EQ(HYPRE_SStructGraphCreate(MPI_COMM_WORLD, sys->grid, &sys->graph), 0);
   ASSERT_EQ(HYPRE_SStructGraphSetObjectType(sys->graph, HYPRE_SSTRUCT), 0);
   for (int var = 0; var < 2; var++)
      ASSERT_EQ(HYPRE_SStructGraphSetStencil(sys->graph, 0, var, sys->stencils[var]), 0);
   ASSERT_EQ(HYPRE_SStructGraphAssemble(sys->graph), 0);

   ASSERT_EQ(HYPRE_SStructMatrixCreate(MPI_COMM_WORLD, sys->graph, &sys->A), 0);
   ASSERT_EQ(HYPRE_SStructMatrixSetObjectType(sys->A, HYPRE_SSTRUCT), 0);
   ASSERT_EQ(HYPRE_SStructMatrixInitialize(sys->A), 0);
   if (lo <= hi)
   {
      HYPRE_Int      entries[5] = {0, 1, 2, 3, 4}, coupling_entry[1] = {5};
      size_t         count = (size_t)n * (size_t)(hi - lo + 1);
      HYPRE_Complex *values =
         test_structured_stencil_values(ilo, ihi, 1, n, n, 4.2, -1.0);
      HYPRE_Complex *coupling = (HYPRE_Complex *)malloc(sizeof(HYPRE_Complex) * count);
      ASSERT_NOT_NULL(coupling);
      for (size_t k = 0; k < count; k++) coupling[k] = 0.1;
      coupling = test_structured_values_stage(coupling, count);
      for (int var = 0; var < 2; var++)
      {
         ASSERT_EQ(
            HYPRE_SStructMatrixSetBoxValues(sys->A, 0, ilo, ihi, var, 5, entries, values),
            0);
         ASSERT_EQ(HYPRE_SStructMatrixSetBoxValues(sys->A, 0, ilo, ihi, var, 1,
                                                   coupling_entry, coupling),
                   0);
      }
      test_structured_values_free(coupling);
      test_structured_values_free(values);
   }
   test_sstruct_finish(sys);
}

static inline void
test_sstruct_system_destroy(TestSStructSystem *sys)
{
   HYPRE_SStructVectorDestroy(sys->xref);
   HYPRE_SStructVectorDestroy(sys->x);
   HYPRE_SStructVectorDestroy(sys->b);
   HYPRE_SStructMatrixDestroy(sys->A);
   HYPRE_SStructGraphDestroy(sys->graph);
   for (int i = 0; i < 2; i++)
      if (sys->stencils[i]) HYPRE_SStructStencilDestroy(sys->stencils[i]);
   HYPRE_SStructGridDestroy(sys->grid);
}

static inline double
test_sstruct_relative_residual(const TestSStructSystem *sys, HYPRE_SStructVector b,
                               HYPRE_SStructVector x)
{
   HYPRE_SStructVector r     = test_sstruct_vector_create(sys, 0.0);
   HYPRE_Real          r_dot = 0.0, b_dot = 0.0;
   ASSERT_EQ(HYPRE_SStructVectorCopy(b, r), 0);
   ASSERT_EQ(HYPRE_SStructMatrixMatvec(-1.0, sys->A, x, 1.0, r), 0);
   ASSERT_EQ(HYPRE_SStructVectorInnerProd(r, r, &r_dot), 0);
   ASSERT_EQ(HYPRE_SStructVectorInnerProd(b, b, &b_dot), 0);
   HYPRE_SStructVectorDestroy(r);
   return sqrt((double)r_dot) / (b_dot > 0.0 ? sqrt((double)b_dot) : 1.0);
}

static inline double
test_sstruct_distance(const TestSStructSystem *sys, HYPRE_SStructVector x,
                      HYPRE_SStructVector y)
{
   HYPRE_SStructVector d   = test_sstruct_vector_create(sys, 0.0);
   HYPRE_Real          dot = 0.0;
   ASSERT_EQ(HYPRE_SStructVectorCopy(x, d), 0);
   ASSERT_EQ(HYPRE_SStructVectorAxpy(-1.0, y, d), 0);
   ASSERT_EQ(HYPRE_SStructVectorInnerProd(d, d, &dot), 0);
   HYPRE_SStructVectorDestroy(d);
   return sqrt((double)dot);
}

#endif /* TEST_STRUCTURED_HELPERS_HEADER */
