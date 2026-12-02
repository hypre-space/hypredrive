/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_EXAMPLE_MPI_H
#define HYPREDRV_EXAMPLE_MPI_H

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

#endif
