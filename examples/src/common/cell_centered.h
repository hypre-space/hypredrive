/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef HYPREDRV_EXAMPLE_CELL_CENTERED_H
#define HYPREDRV_EXAMPLE_CELL_CENTERED_H

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "HYPREDRV.h"

/* Interpolate one x-fastest block of staggered DOFs to this rank's cell centers.
 * A face component is staggered in its normal direction, an edge component in
 * its two transverse directions. The last rank owns the final boundary plane.
 * Averaging one axis at a time also accounts for diagonally owned edges. */
static inline HYPRE_Real *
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

/* Point extent [x0 x1 y0 y1 z0 z1] of the cell block owned by Cartesian rank
 * (px,py,pz): a rank owns the cells whose lower corner node it owns. */
static inline void
CellCenteredBlockExtent(const HYPRE_Int gdims[3], HYPRE_BigInt *const pstarts[3],
                        HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz, HYPRE_Int ext[6])
{
   HYPRE_BigInt x1 = pstarts[0][px + 1], y1 = pstarts[1][py + 1], z1 = pstarts[2][pz + 1];
   ext[0] = (HYPRE_Int)pstarts[0][px];
   ext[1] = (HYPRE_Int)(x1 < gdims[0] ? x1 : gdims[0] - 1);
   ext[2] = (HYPRE_Int)pstarts[1][py];
   ext[3] = (HYPRE_Int)(y1 < gdims[1] ? y1 : gdims[1] - 1);
   ext[4] = (HYPRE_Int)pstarts[2][pz];
   ext[5] = (HYPRE_Int)(z1 < gdims[2] ? z1 : gdims[2] - 1);
}

static inline int
CellCenteredWriteVtiPiece(const char *fname, const HYPRE_Int ext[6],
                          const HYPRE_Real sp[3], const double *vec, const double *mag,
                          size_t ncells)
{
   FILE *fp = fopen(fname, "wb");
   if (!fp) return 1;
   uint64_t vb = (uint64_t)ncells * 3 * sizeof(double);
   uint64_t mb = (uint64_t)ncells * sizeof(double);
   uint64_t vo = 0, mo = vo + sizeof(uint64_t) + vb;
   fprintf(fp, "<?xml version=\"1.0\"?>\n");
   fprintf(fp, "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" "
               "header_type=\"UInt64\">\n");
   fprintf(fp,
           "  <ImageData WholeExtent=\"%lld %lld %lld %lld %lld %lld\" Origin=\"0 0 0\" "
           "Spacing=\"%.17g %.17g %.17g\">\n",
           (long long)ext[0], (long long)ext[1], (long long)ext[2], (long long)ext[3],
           (long long)ext[4], (long long)ext[5], (double)sp[0], (double)sp[1],
           (double)sp[2]);
   fprintf(fp, "    <Piece Extent=\"%lld %lld %lld %lld %lld %lld\">\n",
           (long long)ext[0], (long long)ext[1], (long long)ext[2], (long long)ext[3],
           (long long)ext[4], (long long)ext[5]);
   fprintf(fp, "      <CellData Vectors=\"solution\" Scalars=\"magnitude\">\n");
   fprintf(fp,
           "        <DataArray type=\"Float64\" Name=\"solution\" "
           "NumberOfComponents=\"3\" format=\"appended\" offset=\"%llu\"/>\n",
           (unsigned long long)vo);
   fprintf(fp,
           "        <DataArray type=\"Float64\" Name=\"magnitude\" format=\"appended\" "
           "offset=\"%llu\"/>\n",
           (unsigned long long)mo);
   fprintf(fp, "      </CellData>\n      <PointData></PointData>\n    </Piece>\n"
               "  </ImageData>\n  <AppendedData encoding=\"raw\">\n   _");
   fwrite(&vb, sizeof(uint64_t), 1, fp);
   fwrite(vec, 1, (size_t)vb, fp);
   fwrite(&mb, sizeof(uint64_t), 1, fp);
   fwrite(mag, 1, (size_t)mb, fp);
   fprintf(fp, "\n  </AppendedData>\n</VTKFile>\n");
   int failed = ferror(fp);
   return fclose(fp) != 0 || failed;
}

static inline int
CellCenteredWritePvtiMaster(const char *fname, const char *piece_base, int nprocs,
                            const HYPRE_Int gdims[3], HYPRE_BigInt *const pstarts[3],
                            HYPRE_Int (*rank_coords)[3], const HYPRE_Real sp[3])
{
   FILE *fp = fopen(fname, "w");
   if (!fp) return 1;
   HYPRE_Int whole[6] = {0, gdims[0] - 1, 0, gdims[1] - 1, 0, gdims[2] - 1};
   fprintf(fp, "<?xml version=\"1.0\"?>\n<VTKFile type=\"PImageData\" version=\"1.0\" "
               "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n");
   fprintf(fp,
           "  <PImageData WholeExtent=\"%lld %lld %lld %lld %lld %lld\" Origin=\"0 0 0\" "
           "Spacing=\"%.17g %.17g %.17g\" GhostLevel=\"0\">\n",
           (long long)whole[0], (long long)whole[1], (long long)whole[2],
           (long long)whole[3], (long long)whole[4], (long long)whole[5], (double)sp[0],
           (double)sp[1], (double)sp[2]);
   fprintf(
      fp,
      "    <PCellData Vectors=\"solution\" Scalars=\"magnitude\">\n"
      "      <PDataArray type=\"Float64\" Name=\"solution\" NumberOfComponents=\"3\"/>\n"
      "      <PDataArray type=\"Float64\" Name=\"magnitude\"/>\n    </PCellData>\n");
   for (int r = 0; r < nprocs; r++)
   {
      HYPRE_Int ext[6];
      CellCenteredBlockExtent(gdims, pstarts, rank_coords[r][0], rank_coords[r][1],
                              rank_coords[r][2], ext);
      fprintf(
         fp,
         "    <Piece Extent=\"%lld %lld %lld %lld %lld %lld\" Source=\"%s_p%d.vti\"/>\n",
         (long long)ext[0], (long long)ext[1], (long long)ext[2], (long long)ext[3],
         (long long)ext[4], (long long)ext[5], piece_base, r);
   }
   fprintf(fp, "  </PImageData>\n</VTKFile>\n");
   int failed = ferror(fp);
   return fclose(fp) != 0 || failed;
}

/* Reconstruct a 3D staggered vector field (edge or face DOFs) to cell centers
 * and write VTK ImageData (.vti in serial, .pvti + per-rank .vti in parallel).
 * Returns nonzero on every rank if any rank failed to write its file. */
static inline int
WriteStaggeredVectorVTK(MPI_Comm cart_comm, int mypid, int nprocs,
                        const HYPRE_Int gdims[3], const HYPRE_Int        coords[3],
                        HYPRE_Int (*rank_coords)[3], HYPRE_BigInt *const pstarts[3],
                        const HYPRE_Real h[3], const char *base,
                        const HYPRE_Complex *sol_local, const HYPRE_Int comp_counts[3],
                        const HYPRE_Real comp_scale[3], int is_face_staggered)
{
   HYPRE_Int ext[6];
   CellCenteredBlockExtent(gdims, pstarts, coords[0], coords[1], coords[2], ext);
   HYPRE_Int cells[3] = {ext[1] - ext[0], ext[3] - ext[2], ext[5] - ext[4]};
   size_t    ncells   = (size_t)cells[0] * (size_t)cells[1] * (size_t)cells[2];
   double   *vec      = malloc((ncells ? ncells : 1) * 3 * sizeof(*vec));
   double   *mag      = malloc((ncells ? ncells : 1) * sizeof(*mag));
   if (!vec || !mag) MPI_Abort(cart_comm, 1);

   int lower[3], upper[3];
   for (int d = 0; d < 3; d++) MPI_Cart_shift(cart_comm, d, 1, &lower[d], &upper[d]);
   for (int dir = 0; dir < 3; dir++)
   {
      const int staggered[3] = {
         is_face_staggered ? (dir == 0) : (dir != 0),
         is_face_staggered ? (dir == 1) : (dir != 1),
         is_face_staggered ? (dir == 2) : (dir != 2),
      };
      HYPRE_Real *center =
         CellCenterValues(cart_comm, lower, upper, cells, staggered, sol_local);
      for (size_t i = 0; i < ncells; i++) vec[3 * i + dir] = center[i] / comp_scale[dir];
      free(center);
      sol_local += comp_counts[dir];
   }
   for (size_t i = 0; i < ncells; i++)
   {
      const double *v = &vec[3 * i];
      mag[i]          = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
   }

   char fname[512];
   int  len    = nprocs == 1 ? snprintf(fname, sizeof(fname), "%s.vti", base)
                             : snprintf(fname, sizeof(fname), "%s_p%d.vti", base, mypid);
   int  failed = len < 0 || (size_t)len >= sizeof(fname) ||
                CellCenteredWriteVtiPiece(fname, ext, h, vec, mag, ncells);
   free(vec);
   free(mag);
   MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, cart_comm);
   if (!failed && nprocs > 1)
   {
      if (!mypid)
      {
         const char *slash = strrchr(base, '/');
         len               = snprintf(fname, sizeof(fname), "%s.pvti", base);
         failed            = len < 0 || (size_t)len >= sizeof(fname) ||
                  CellCenteredWritePvtiMaster(fname, slash ? slash + 1 : base, nprocs,
                                              gdims, pstarts, rank_coords, h);
      }
      MPI_Bcast(&failed, 1, MPI_INT, 0, cart_comm);
   }
   if (failed && !mypid)
      fprintf(stderr, "Error: could not write VTK output for '%s'\n", base);
   return failed;
}

#endif
