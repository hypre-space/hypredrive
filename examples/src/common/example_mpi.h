/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_EXAMPLE_MPI_H
#define HYPREDRV_EXAMPLE_MPI_H

#include <stdio.h>
#include "HYPREDRV.h"
#ifdef _OPENMP
#include <omp.h>
#endif

/* Some host IJ insertion routines query the MPI communicator, even for owned
 * rows. Use one assembly thread when MPI cannot service concurrent calls. */
static inline void
InitAssemblyMPI(int *argc, char ***argv)
{
#ifdef _OPENMP
   int provided;
   MPI_Init_thread(argc, argv, MPI_THREAD_MULTIPLE, &provided);
   if (provided < MPI_THREAD_MULTIPLE) omp_set_num_threads(1);
#else
   MPI_Init(argc, argv);
#endif
}

static inline int
GridMatchesCommSize(const HYPRE_Int *dims, int ndim, int size)
{
   for (int d = 0; d < ndim; d++)
   {
      if (dims[d] < 1 || size % dims[d] != 0) return 0;
      size /= dims[d];
   }
   return size == 1;
}

/* Report and return nonzero when option argv[i] is missing its n values. */
static inline int
MissingValues(int argc, char *argv[], int i, int n, int myid)
{
   if (i + n < argc) return 0;
   if (!myid) printf("Error: %s requires %d value(s)\n", argv[i], n);
   return 1;
}

/* Map 3D global grid coordinates in Cartesian block bcoords to a rank-contiguous
 * global index (blocks ordered row-major, z fastest, to match MPI_Cart). */
static inline HYPRE_BigInt
Grid2Idx3D(const HYPRE_BigInt gcoords[3], const HYPRE_Int bcoords[3],
           const HYPRE_Int gdims[3], HYPRE_BigInt *const *pstarts)
{
   HYPRE_BigInt nx = pstarts[0][bcoords[0] + 1] - pstarts[0][bcoords[0]];
   HYPRE_BigInt ny = pstarts[1][bcoords[1] + 1] - pstarts[1][bcoords[1]];
   return pstarts[0][bcoords[0]] * (HYPRE_BigInt)gdims[1] * (HYPRE_BigInt)gdims[2] +
          pstarts[1][bcoords[1]] * (HYPRE_BigInt)gdims[2] * nx +
          pstarts[2][bcoords[2]] * nx * ny +
          ((gcoords[2] - pstarts[2][bcoords[2]]) * ny +
           (gcoords[1] - pstarts[1][bcoords[1]])) *
             nx +
          (gcoords[0] - pstarts[0][bcoords[0]]);
}

/* Write a 1D uniform coordinate DataArray for VTK RectilinearGrid XML files. */
static inline void
WriteCoordArray(FILE *fp, const char *name, double start, double delta, int count)
{
   fprintf(fp, "        <DataArray type=\"Float64\" Name=\"%s\" format=\"ascii\">\n",
           name);
   fprintf(fp, "          ");
   for (int i = 0; i < count; i++)
   {
      fprintf(fp, "%.15g ", start + i * delta);
      if ((i + 1) % 6 == 0) fprintf(fp, "\n          ");
   }
   fprintf(fp, "\n        </DataArray>\n");
}

#endif
