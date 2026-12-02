/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_EXAMPLE_CELL_CENTERED_H
#define HYPREDRV_EXAMPLE_CELL_CENTERED_H

#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include "HYPREDRV.h"

/* Interpolate one x-fastest block of staggered DOFs to this rank's cell centers.
 * A face component is staggered in its normal direction, an edge component in
 * its two transverse directions. The last rank owns the final boundary plane.
 * Averaging one axis at a time also accounts for diagonally owned edges. */
static HYPRE_Real *
CellCenterValues(MPI_Comm comm, const int lower[3], const int upper[3],
                 const HYPRE_Int cells[3], const int staggered[3],
                 const HYPRE_Complex *local)
{
   size_t n[3];
   for (int d = 0; d < 3; d++)
      n[d] = (size_t)cells[d] + (staggered[d] && upper[d] == MPI_PROC_NULL);

   size_t      count  = n[0] * n[1] * n[2];
   HYPRE_Real *values = malloc((count ? count : 1) * sizeof(*values));
   if (!values) MPI_Abort(comm, 1);
   for (size_t i = 0; i < count; i++) values[i] = (HYPRE_Real)local[i];

   for (int d = 0; d < 3; d++)
   {
      if (!staggered[d]) continue;
      size_t stride = 1, lines = 1;
      for (int i = 0; i < d; i++) stride *= n[i];
      for (int i = d + 1; i < 3; i++) lines *= n[i];
      size_t plane = stride * lines;
      if (plane == 0) continue; /* No transverse DOFs anywhere on this rank line. */
      HYPRE_Real *halo = NULL;
      if (lower[d] != MPI_PROC_NULL || upper[d] != MPI_PROC_NULL)
      {
         if (plane > INT_MAX) MPI_Abort(comm, 1);
         HYPRE_Real *send = malloc(plane * sizeof(*send));
         halo             = malloc(plane * sizeof(*halo));
         if (!send || !halo) MPI_Abort(comm, 1);
         for (size_t l = 0; l < lines; l++)
            memcpy(send + l * stride, values + l * n[d] * stride, stride * sizeof(*send));
         MPI_Sendrecv(send, (int)plane, HYPRE_MPI_REAL, lower[d], d, halo, (int)plane,
                      HYPRE_MPI_REAL, upper[d], d, comm, MPI_STATUS_IGNORE);
         free(send);
      }

      /* Compact in place: the destination is always at or below the source. */
      for (size_t l = 0; l < lines; l++)
         for (size_t j = 0; j < (size_t)cells[d]; j++)
         {
            const HYPRE_Real *a   = values + (l * n[d] + j) * stride;
            const HYPRE_Real *b   = j + 1 < n[d] ? a + stride : halo + l * stride;
            HYPRE_Real       *dst = values + (l * cells[d] + j) * stride;
            for (size_t k = 0; k < stride; k++) dst[k] = 0.5 * (a[k] + b[k]);
         }
      free(halo);
      n[d] = (size_t)cells[d];
   }
   return values;
}

#endif
