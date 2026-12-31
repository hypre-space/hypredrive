/*--------------------------------------------------------------------------
 * rt0_hdiv.h - PARALLEL RT0/H(div) velocity + P0 pressure lid-cavity assembly.
 *
 * Self-contained (header-only, static) port of the validated PARALLEL RT0+ADS+AL
 * solver from examples/src/C_graddiv/graddiv.c, dropped into lidcavity.c as a
 * third discretization (disc==2, dim==3) for a direct high-CFL / high-Re
 * comparison against the nodal Q1-Q1 / Q2-Q1 paths. The RT0 discretization owns
 * its own MPI-Cartesian-decomposed mesh, so lidcavity's serial nodal 3D paths
 * are unaffected.
 *
 * Numbering: rank-monotonic node/edge/face/cell ids; the monolithic saddle DOF
 * is the per-rank interleaved [faces | cells] block (so the IJ partition is
 * contiguous per rank). The discrete gradient G (edges->nodes), curl C
 * (faces->edges) and coordinate vectors feed hypre's native ADS as the MGR
 * velocity F-relaxation; C*G = 0 holds exactly. Assembly uses per-entity
 * ownership guards + IJ off-process AddToValues; the Picard convection reads a
 * full global face array gathered each nonlinear iteration.
 *--------------------------------------------------------------------------*/
#ifndef RT0_HDIV_H
#define RT0_HDIV_H

#include <math.h>
#include <mpi.h>
#include <stdlib.h>
#include "HYPRE.h"
#include "HYPRE_IJ_mv.h"
#include "HYPRE_parcsr_mv.h"

enum
{
   RT0_X = 0,
   RT0_Y = 1,
   RT0_Z = 2
};

typedef struct
{
   MPI_Comm      cart_comm;
   HYPRE_Int     mypid;
   HYPRE_Int     nprocs;
   HYPRE_Int     gdims[3];
   HYPRE_Int     pdims[3];
   HYPRE_Int     coords[3];
   HYPRE_Int     nlocal[3];
   HYPRE_BigInt *pstarts[3];
   HYPRE_Real    h[3];

   HYPRE_Int    num_nodes_local;
   HYPRE_Int    num_edges_local;
   HYPRE_Int    num_faces_local;
   HYPRE_BigInt node_ilower, node_iupper;
   HYPRE_BigInt edge_ilower, edge_iupper;
   HYPRE_BigInt face_ilower, face_iupper;
   HYPRE_BigInt num_faces_global;

   HYPRE_Int    num_cells_local;
   HYPRE_BigInt num_cells_global;
   HYPRE_BigInt cell_ilower, cell_iupper;
   HYPRE_BigInt dof_ilower, dof_iupper;
   HYPRE_BigInt num_dofs_global;

   HYPRE_BigInt *rank_node_lower;
   HYPRE_BigInt *rank_edge_lower;
   HYPRE_BigInt *rank_face_lower;
   HYPRE_BigInt *rank_cell_lower;
   HYPRE_BigInt *rank_dof_lower;
   HYPRE_Int (*rank_coords)[3];
} RT0Mesh;

/* ---- block decomposition helpers ---- */
static inline HYPRE_Int
rt0_block_of(HYPRE_BigInt g, const HYPRE_BigInt *ps, HYPRE_Int P)
{
   HYPRE_Int b = 0;
   while ((b + 1) < P && g >= ps[b + 1]) b++;
   return b;
}

static int
rt0_owner_rank(const RT0Mesh *m, HYPRE_BigInt gi, HYPRE_BigInt gj, HYPRE_BigInt gk)
{
   int owner;
   MPI_Cart_rank(m->cart_comm,
                 (int[]){(int)rt0_block_of(gi, m->pstarts[0], m->pdims[0]),
                         (int)rt0_block_of(gj, m->pstarts[1], m->pdims[1]),
                         (int)rt0_block_of(gk, m->pstarts[2], m->pdims[2])},
                 &owner);
   return owner;
}

static void
rt0_block_dims(const RT0Mesh *m, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz, HYPRE_Int *nx,
               HYPRE_Int *ny, HYPRE_Int *nz, HYPRE_Int *bx, HYPRE_Int *by, HYPRE_Int *bz)
{
   *nx = (HYPRE_Int)(m->pstarts[0][px + 1] - m->pstarts[0][px]);
   *ny = (HYPRE_Int)(m->pstarts[1][py + 1] - m->pstarts[1][py]);
   *nz = (HYPRE_Int)(m->pstarts[2][pz + 1] - m->pstarts[2][pz]);
   *bx = (m->pstarts[0][px + 1] == m->gdims[0]) ? (*nx - 1) : *nx;
   *by = (m->pstarts[1][py + 1] == m->gdims[1]) ? (*ny - 1) : *ny;
   *bz = (m->pstarts[2][pz + 1] == m->gdims[2]) ? (*nz - 1) : *nz;
}

static HYPRE_Int
rt0_node_count(const RT0Mesh *m, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz)
{
   HYPRE_Int nx, ny, nz, bx, by, bz;
   rt0_block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   return nx * ny * nz;
}
static HYPRE_Int
rt0_edge_count(const RT0Mesh *m, int dir, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz)
{
   HYPRE_Int nx, ny, nz, bx, by, bz;
   rt0_block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   if (dir == RT0_X) return bx * ny * nz;
   if (dir == RT0_Y) return nx * by * nz;
   return nx * ny * bz;
}
static HYPRE_Int
rt0_face_count(const RT0Mesh *m, int dir, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz)
{
   HYPRE_Int nx, ny, nz, bx, by, bz;
   rt0_block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   if (dir == RT0_X) return nx * by * bz;
   if (dir == RT0_Y) return bx * ny * bz;
   return bx * by * nz;
}
static HYPRE_Int
rt0_cell_count(const RT0Mesh *m, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz)
{
   HYPRE_Int nx, ny, nz, bx, by, bz;
   rt0_block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   return bx * by * bz;
}

/* ---- rank-monotonic global ids ---- */
static HYPRE_BigInt
rt0_node_gid(const RT0Mesh *m, HYPRE_BigInt gi, HYPRE_BigInt gj, HYPRE_BigInt gk)
{
   int       o  = rt0_owner_rank(m, gi, gj, gk);
   HYPRE_Int px = rt0_block_of(gi, m->pstarts[0], m->pdims[0]);
   HYPRE_Int py = rt0_block_of(gj, m->pstarts[1], m->pdims[1]);
   HYPRE_Int pz = rt0_block_of(gk, m->pstarts[2], m->pdims[2]);
   HYPRE_Int nx, ny, nz, bx, by, bz;
   rt0_block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   HYPRE_Int li = (HYPRE_Int)(gi - m->pstarts[0][px]);
   HYPRE_Int lj = (HYPRE_Int)(gj - m->pstarts[1][py]);
   HYPRE_Int lk = (HYPRE_Int)(gk - m->pstarts[2][pz]);
   return m->rank_node_lower[o] + (HYPRE_BigInt)((lk * ny + lj) * nx + li);
}

static HYPRE_BigInt
rt0_edge_gid(const RT0Mesh *m, int dir, HYPRE_BigInt gi, HYPRE_BigInt gj, HYPRE_BigInt gk)
{
   int       o  = rt0_owner_rank(m, gi, gj, gk);
   HYPRE_Int px = rt0_block_of(gi, m->pstarts[0], m->pdims[0]);
   HYPRE_Int py = rt0_block_of(gj, m->pstarts[1], m->pdims[1]);
   HYPRE_Int pz = rt0_block_of(gk, m->pstarts[2], m->pdims[2]);
   HYPRE_Int nx, ny, nz, bx, by, bz;
   rt0_block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   HYPRE_Int    li   = (HYPRE_Int)(gi - m->pstarts[0][px]);
   HYPRE_Int    lj   = (HYPRE_Int)(gj - m->pstarts[1][py]);
   HYPRE_Int    lk   = (HYPRE_Int)(gk - m->pstarts[2][pz]);
   HYPRE_Int    cntX = bx * ny * nz, cntY = nx * by * nz;
   HYPRE_BigInt local;
   if (dir == RT0_X) local = (HYPRE_BigInt)((lk * ny + lj) * bx + li);
   else if (dir == RT0_Y)
      local = (HYPRE_BigInt)cntX + (HYPRE_BigInt)((lk * by + lj) * nx + li);
   else local = (HYPRE_BigInt)(cntX + cntY) + (HYPRE_BigInt)((lk * ny + lj) * nx + li);
   return m->rank_edge_lower[o] + local;
}

static HYPRE_BigInt
rt0_face_gid(const RT0Mesh *m, int dir, HYPRE_BigInt gi, HYPRE_BigInt gj, HYPRE_BigInt gk)
{
   int       o  = rt0_owner_rank(m, gi, gj, gk);
   HYPRE_Int px = rt0_block_of(gi, m->pstarts[0], m->pdims[0]);
   HYPRE_Int py = rt0_block_of(gj, m->pstarts[1], m->pdims[1]);
   HYPRE_Int pz = rt0_block_of(gk, m->pstarts[2], m->pdims[2]);
   HYPRE_Int nx, ny, nz, bx, by, bz;
   rt0_block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   HYPRE_Int    li   = (HYPRE_Int)(gi - m->pstarts[0][px]);
   HYPRE_Int    lj   = (HYPRE_Int)(gj - m->pstarts[1][py]);
   HYPRE_Int    lk   = (HYPRE_Int)(gk - m->pstarts[2][pz]);
   HYPRE_Int    cntX = nx * by * bz, cntY = bx * ny * bz;
   HYPRE_BigInt local;
   if (dir == RT0_X) local = (HYPRE_BigInt)((lk * by + lj) * nx + li);
   else if (dir == RT0_Y)
      local = (HYPRE_BigInt)cntX + (HYPRE_BigInt)((lk * ny + lj) * bx + li);
   else local = (HYPRE_BigInt)(cntX + cntY) + (HYPRE_BigInt)((lk * by + lj) * bx + li);
   return m->rank_face_lower[o] + local;
}

static HYPRE_BigInt
rt0_cell_gid(const RT0Mesh *m, HYPRE_BigInt ci, HYPRE_BigInt cj, HYPRE_BigInt ck)
{
   int       o  = rt0_owner_rank(m, ci, cj, ck);
   HYPRE_Int px = rt0_block_of(ci, m->pstarts[0], m->pdims[0]);
   HYPRE_Int py = rt0_block_of(cj, m->pstarts[1], m->pdims[1]);
   HYPRE_Int pz = rt0_block_of(ck, m->pstarts[2], m->pdims[2]);
   HYPRE_Int nx, ny, nz, bx, by, bz;
   rt0_block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   HYPRE_Int li = (HYPRE_Int)(ci - m->pstarts[0][px]);
   HYPRE_Int lj = (HYPRE_Int)(cj - m->pstarts[1][py]);
   HYPRE_Int lk = (HYPRE_Int)(ck - m->pstarts[2][pz]);
   return m->rank_cell_lower[o] + (HYPRE_BigInt)((lk * by + lj) * bx + li);
}

/* monolithic [faces | cells] saddle DOF ids (interleaved per rank) */
static HYPRE_BigInt
rt0_dof_face(const RT0Mesh *m, int dir, HYPRE_BigInt gi, HYPRE_BigInt gj, HYPRE_BigInt gk)
{
   int o = rt0_owner_rank(m, gi, gj, gk);
   return m->rank_dof_lower[o] +
          (rt0_face_gid(m, dir, gi, gj, gk) - m->rank_face_lower[o]);
}
static HYPRE_BigInt
rt0_dof_cell(const RT0Mesh *m, HYPRE_BigInt ci, HYPRE_BigInt cj, HYPRE_BigInt ck)
{
   int          o        = rt0_owner_rank(m, ci, cj, ck);
   HYPRE_BigInt nfaces_o = m->rank_face_lower[o + 1] - m->rank_face_lower[o];
   return m->rank_dof_lower[o] + nfaces_o +
          (rt0_cell_gid(m, ci, cj, ck) - m->rank_cell_lower[o]);
}

static int
rt0_face_is_boundary(const RT0Mesh *m, int dir, HYPRE_BigInt gi, HYPRE_BigInt gj,
                     HYPRE_BigInt gk)
{
   if (dir == RT0_X) return (gi == 0 || gi == m->gdims[0] - 1);
   if (dir == RT0_Y) return (gj == 0 || gj == m->gdims[1] - 1);
   return (gk == 0 || gk == m->gdims[2] - 1);
}

/* local face ordering within a cell: lo/hi per direction */
static const int rt0_face_dir6[6]    = {RT0_X, RT0_X, RT0_Y, RT0_Y, RT0_Z, RT0_Z};
static const int rt0_face_off6[6][3] = {{0, 0, 0}, {1, 0, 0}, {0, 0, 0},
                                        {0, 1, 0}, {0, 0, 0}, {0, 0, 1}};

/* ---- mesh creation / destruction (Cartesian decomposition) ---- */
static int
rt0_mesh_create(MPI_Comm comm, const HYPRE_Int gdims[3], const HYPRE_Int pdims[3],
                const HYPRE_Real h[3], RT0Mesh **mesh_ptr)
{
   RT0Mesh *m = (RT0Mesh *)calloc(1, sizeof(RT0Mesh));
   int      myid, nprocs;
   for (int d = 0; d < 3; d++)
   {
      m->gdims[d] = gdims[d];
      m->pdims[d] = pdims[d];
      m->h[d]     = h[d];
   }
   int mpi_dims[3]   = {(int)m->pdims[0], (int)m->pdims[1], (int)m->pdims[2]};
   int mpi_coords[3] = {0, 0, 0};
   MPI_Cart_create(comm, 3, mpi_dims, (int[]){0, 0, 0}, 0, &m->cart_comm);
   MPI_Comm_rank(m->cart_comm, &myid);
   MPI_Comm_size(m->cart_comm, &nprocs);
   MPI_Cart_coords(m->cart_comm, myid, 3, mpi_coords);
   m->mypid     = myid;
   m->nprocs    = nprocs;
   m->coords[0] = mpi_coords[0];
   m->coords[1] = mpi_coords[1];
   m->coords[2] = mpi_coords[2];
   for (int d = 0; d < 3; d++)
   {
      HYPRE_Int size = m->gdims[d] / m->pdims[d];
      HYPRE_Int rest = m->gdims[d] - size * m->pdims[d];
      m->pstarts[d] =
         (HYPRE_BigInt *)calloc((size_t)(m->pdims[d] + 1), sizeof(HYPRE_BigInt));
      for (int j = 0; j < m->pdims[d] + 1; j++)
         m->pstarts[d][j] = (HYPRE_BigInt)(size * j + ((j < rest) ? j : rest));
      m->nlocal[d] =
         (HYPRE_Int)(m->pstarts[d][m->coords[d] + 1] - m->pstarts[d][m->coords[d]]);
   }
   m->rank_coords     = malloc((size_t)m->nprocs * sizeof(*m->rank_coords));
   m->rank_node_lower = malloc((size_t)(m->nprocs + 1) * sizeof(HYPRE_BigInt));
   m->rank_edge_lower = malloc((size_t)(m->nprocs + 1) * sizeof(HYPRE_BigInt));
   m->rank_face_lower = malloc((size_t)(m->nprocs + 1) * sizeof(HYPRE_BigInt));
   m->rank_cell_lower = malloc((size_t)(m->nprocs + 1) * sizeof(HYPRE_BigInt));
   m->rank_dof_lower  = malloc((size_t)(m->nprocs + 1) * sizeof(HYPRE_BigInt));
   for (int r = 0; r < m->nprocs; r++)
   {
      int rc[3];
      MPI_Cart_coords(m->cart_comm, r, 3, rc);
      m->rank_coords[r][0] = rc[0];
      m->rank_coords[r][1] = rc[1];
      m->rank_coords[r][2] = rc[2];
   }
   m->rank_node_lower[0] = m->rank_edge_lower[0] = m->rank_face_lower[0] = 0;
   m->rank_cell_lower[0] = m->rank_dof_lower[0] = 0;
   for (int r = 0; r < m->nprocs; r++)
   {
      HYPRE_Int px = m->rank_coords[r][0], py = m->rank_coords[r][1],
                pz              = m->rank_coords[r][2];
      m->rank_node_lower[r + 1] = m->rank_node_lower[r] + rt0_node_count(m, px, py, pz);
      m->rank_edge_lower[r + 1] =
         m->rank_edge_lower[r] + rt0_edge_count(m, RT0_X, px, py, pz) +
         rt0_edge_count(m, RT0_Y, px, py, pz) + rt0_edge_count(m, RT0_Z, px, py, pz);
      HYPRE_Int nfaces_r = rt0_face_count(m, RT0_X, px, py, pz) +
                           rt0_face_count(m, RT0_Y, px, py, pz) +
                           rt0_face_count(m, RT0_Z, px, py, pz);
      HYPRE_Int ncells_r        = rt0_cell_count(m, px, py, pz);
      m->rank_face_lower[r + 1] = m->rank_face_lower[r] + nfaces_r;
      m->rank_cell_lower[r + 1] = m->rank_cell_lower[r] + ncells_r;
      m->rank_dof_lower[r + 1]  = m->rank_dof_lower[r] + nfaces_r + ncells_r;
   }
   m->num_nodes_local = m->nlocal[0] * m->nlocal[1] * m->nlocal[2];
   m->num_edges_local =
      (HYPRE_Int)(m->rank_edge_lower[myid + 1] - m->rank_edge_lower[myid]);
   m->num_faces_local =
      (HYPRE_Int)(m->rank_face_lower[myid + 1] - m->rank_face_lower[myid]);
   m->node_ilower      = m->rank_node_lower[myid];
   m->node_iupper      = m->node_ilower + m->num_nodes_local - 1;
   m->edge_ilower      = m->rank_edge_lower[myid];
   m->edge_iupper      = m->edge_ilower + m->num_edges_local - 1;
   m->face_ilower      = m->rank_face_lower[myid];
   m->face_iupper      = m->face_ilower + m->num_faces_local - 1;
   m->num_faces_global = m->rank_face_lower[m->nprocs];
   m->num_cells_local =
      (HYPRE_Int)(m->rank_cell_lower[myid + 1] - m->rank_cell_lower[myid]);
   m->cell_ilower      = m->rank_cell_lower[myid];
   m->cell_iupper      = m->cell_ilower + m->num_cells_local - 1;
   m->num_cells_global = m->rank_cell_lower[m->nprocs];
   m->dof_ilower       = m->rank_dof_lower[myid];
   m->dof_iupper       = m->rank_dof_lower[myid + 1] - 1;
   m->num_dofs_global  = m->rank_dof_lower[m->nprocs];
   *mesh_ptr           = m;
   return 0;
}

static void
rt0_mesh_destroy(RT0Mesh **mesh_ptr)
{
   RT0Mesh *m = *mesh_ptr;
   if (!m) return;
   for (int d = 0; d < 3; d++) free(m->pstarts[d]);
   free(m->rank_coords);
   free(m->rank_node_lower);
   free(m->rank_edge_lower);
   free(m->rank_face_lower);
   free(m->rank_cell_lower);
   free(m->rank_dof_lower);
   MPI_Comm_free(&m->cart_comm);
   free(m);
   *mesh_ptr = NULL;
}

/* gather the full global face solution from per-rank local face DOFs (first
 * num_faces_local entries of the monolithic local solution). */
static void
rt0_gather_faces(const RT0Mesh *m, const HYPRE_Real *u_local, HYPRE_Real *wface_global)
{
   for (HYPRE_Int i = 0; i < m->num_faces_local; i++)
      wface_global[m->rank_face_lower[m->mypid] + i] = (u_local) ? u_local[i] : 0.0;
   if (m->nprocs > 1)
   {
      int *rc = (int *)malloc((size_t)m->nprocs * sizeof(int));
      int *dp = (int *)malloc((size_t)m->nprocs * sizeof(int));
      for (int r = 0; r < m->nprocs; r++)
      {
         rc[r] = (int)(m->rank_face_lower[r + 1] - m->rank_face_lower[r]);
         dp[r] = (int)m->rank_face_lower[r];
      }
      MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, wface_global, rc, dp,
                     HYPRE_MPI_REAL, m->cart_comm);
      free(rc);
      free(dp);
   }
}

/* ---- RT0 basis, element matrix, DG penalty / upwind helpers ---- */
static void
rt0_basis(int a, HYPRE_Real lx, HYPRE_Real ly, HYPRE_Real lz, const HYPRE_Real h[3],
          HYPRE_Real v[3], HYPRE_Real *div)
{
   HYPRE_Real V = h[0] * h[1] * h[2];
   v[0] = v[1] = v[2] = 0.0;
   *div               = 0.0;
   switch (a)
   {
      case 0:
         v[0] = (1.0 - lx / h[0]) / (h[1] * h[2]);
         *div = -1.0 / V;
         break;
      case 1:
         v[0] = (lx / h[0]) / (h[1] * h[2]);
         *div = 1.0 / V;
         break;
      case 2:
         v[1] = (1.0 - ly / h[1]) / (h[0] * h[2]);
         *div = -1.0 / V;
         break;
      case 3:
         v[1] = (ly / h[1]) / (h[0] * h[2]);
         *div = 1.0 / V;
         break;
      case 4:
         v[2] = (1.0 - lz / h[2]) / (h[0] * h[1]);
         *div = -1.0 / V;
         break;
      case 5:
         v[2] = (lz / h[2]) / (h[0] * h[1]);
         *div = 1.0 / V;
         break;
   }
}

static const HYPRE_Real rt0_g3_x[3] = {0.1127016653792583, 0.5, 0.8872983346207417};
static const HYPRE_Real rt0_g3_w[3] = {0.2777777777777778, 0.4444444444444444,
                                       0.2777777777777778};

static void
rt0_element_matrix(const HYPRE_Real h[3], HYPRE_Real alpha, HYPRE_Real beta,
                   HYPRE_Real S[6][6], HYPRE_Real Mel[6][6])
{
   HYPRE_Real detJ = h[0] * h[1] * h[2];
   for (int a = 0; a < 6; a++)
      for (int b = 0; b < 6; b++)
      {
         S[a][b] = 0.0;
         if (Mel) Mel[a][b] = 0.0;
      }
   for (int qz = 0; qz < 3; qz++)
      for (int qy = 0; qy < 3; qy++)
         for (int qx = 0; qx < 3; qx++)
         {
            HYPRE_Real lx = rt0_g3_x[qx] * h[0], ly = rt0_g3_x[qy] * h[1],
                       lz = rt0_g3_x[qz] * h[2];
            HYPRE_Real w  = rt0_g3_w[qx] * rt0_g3_w[qy] * rt0_g3_w[qz] * detJ;
            HYPRE_Real v[6][3], dv[6];
            for (int a = 0; a < 6; a++) rt0_basis(a, lx, ly, lz, h, v[a], &dv[a]);
            for (int a = 0; a < 6; a++)
               for (int b = 0; b < 6; b++)
               {
                  HYPRE_Real mass =
                     v[a][0] * v[b][0] + v[a][1] * v[b][1] + v[a][2] * v[b][2];
                  S[a][b] += w * (alpha * dv[a] * dv[b] + beta * mass);
                  if (Mel) Mel[a][b] += w * mass;
               }
         }
}

static void
rt0_add_penalty4(HYPRE_IJMatrix A, HYPRE_Real coef, const HYPRE_BigInt f[4],
                 const int isb[4])
{
   static const HYPRE_Real M[2][2] = {{1.0 / 3, 1.0 / 6}, {1.0 / 6, 1.0 / 3}};
   static const HYPRE_Real sgn[4]  = {-1.0, -1.0, 1.0, 1.0};
   for (int i = 0; i < 4; i++)
   {
      if (isb[i]) continue;
      for (int j = 0; j < 4; j++)
      {
         if (isb[j]) continue;
         HYPRE_Real v  = coef * sgn[i] * sgn[j] * M[i % 2][j % 2];
         HYPRE_Int  nc = 1;
         HYPRE_IJMatrixAddToValues(A, 1, &nc, (HYPRE_BigInt *)&f[i],
                                   (HYPRE_BigInt *)&f[j], &v);
      }
   }
}

static void
rt0_add_upwind4(HYPRE_IJMatrix A, HYPRE_Real coef, const HYPRE_BigInt tf_m[2],
                const HYPRE_BigInt tf_p[2], const int isb_m[2], const int isb_p[2],
                int upminus)
{
   static const HYPRE_Real M[2][2] = {{1.0 / 3, 1.0 / 6}, {1.0 / 6, 1.0 / 3}};
   const HYPRE_BigInt     *upf     = (upminus) ? tf_m : tf_p;
   const int              *upb     = (upminus) ? isb_m : isb_p;
   for (int side = 0; side < 2; side++)
   {
      const HYPRE_BigInt *tf  = (side) ? tf_p : tf_m;
      const int          *tb  = (side) ? isb_p : isb_m;
      HYPRE_Real          sgn = (side) ? -1.0 : 1.0;
      for (int i = 0; i < 2; i++)
      {
         if (tb[i]) continue;
         for (int j = 0; j < 2; j++)
         {
            if (upb[j]) continue;
            HYPRE_Real v  = sgn * coef * M[i][j];
            HYPRE_Int  nc = 1;
            HYPRE_IJMatrixAddToValues(A, 1, &nc, (HYPRE_BigInt *)&tf[i],
                                      (HYPRE_BigInt *)&upf[j], &v);
         }
      }
   }
}

static void
rt0_add_bpenalty2(HYPRE_IJMatrix A, HYPRE_IJVector b, HYPRE_Real coef,
                  const HYPRE_BigInt f[2], const int isb[2], const HYPRE_Real gflux[2])
{
   static const HYPRE_Real M[2][2] = {{1.0 / 3, 1.0 / 6}, {1.0 / 6, 1.0 / 3}};
   for (int i = 0; i < 2; i++)
   {
      if (isb[i]) continue;
      HYPRE_Real rhs = 0.0;
      for (int j = 0; j < 2; j++)
      {
         HYPRE_Real v  = coef * M[i][j];
         HYPRE_Int  nc = 1;
         rhs += v * gflux[j]; /* prescribed data: also where dof j is constrained */
         if (isb[j]) continue;
         HYPRE_IJMatrixAddToValues(A, 1, &nc, (HYPRE_BigInt *)&f[i],
                                   (HYPRE_BigInt *)&f[j], &v);
      }
      if (rhs != 0.0) HYPRE_IJVectorAddToValues(b, 1, (HYPRE_BigInt *)&f[i], &rhs);
   }
}

/* Volume part of the frozen convection, -int_K u.(w.grad)v. The gradient of an RT0
 * basis function is the constant -1/V (low face) or 1/V (high face) in its own
 * direction, so only the two faces of that direction couple. Mel is the element
 * mass matrix and w the face fluxes of the advecting velocity. */
static HYPRE_Real
rt0_convection_volume(HYPRE_Real Mel[6][6], const HYPRE_Real w[6], HYPRE_Real V, int a,
                      int b)
{
   if (a / 2 != b / 2) return 0.0;

   int        lo = 2 * (a / 2);
   HYPRE_Real da = (a % 2 == 0) ? -1.0 / V : 1.0 / V;

   return -da * (w[lo] * Mel[lo][b] + w[lo + 1] * Mel[lo + 1][b]);
}

/*--------------------------------------------------------------------------
 * Parallel RT0-P0 lid-cavity saddle assembly. nu=1/Re viscous (IP-DG), gamma AL
 * grad-div, dtinv=1/dt mass, weak lid BC, upwind convection (re>0, frozen at
 * u_now), backward-Euler time term dtinv*M*u_old. Returns the Picard CORRECTION
 * residual b = b_full - A*u_now and res_norm = ||b_full - A u_now|| (the driver
 * applies the correction). u_now/u_old are LOCAL solution arrays.
 *--------------------------------------------------------------------------*/
static int
BuildRT0System(const RT0Mesh *m, HYPRE_Real nu, HYPRE_Real eta, HYPRE_Real gamma,
               HYPRE_Real dtinv, HYPRE_Real re, const HYPRE_Real *u_now,
               const HYPRE_Real *u_old, HYPRE_IJMatrix *A_ptr, HYPRE_IJVector *b_ptr,
               HYPRE_Real *res_norm)
{
   MPI_Comm         comm = m->cart_comm;
   const HYPRE_Int  Nx = m->gdims[0], Ny = m->gdims[1], Nz = m->gdims[2];
   const HYPRE_Real V  = m->h[0] * m->h[1] * m->h[2];
   const HYPRE_Real hx = m->h[0], hy = m->h[1], hz = m->h[2];

   /* gather the full global face array for the frozen convection (and time term
    * neighbour reads): local face k -> global rank_face_lower[mypid]+k. */
   HYPRE_Real *wface = NULL;
   if (re > 0.0)
   {
      wface = (HYPRE_Real *)calloc((size_t)m->num_faces_global, sizeof(HYPRE_Real));
      rt0_gather_faces(m, u_now, wface);
   }

   HYPRE_IJMatrix A;
   HYPRE_IJVector b;
   HYPRE_IJMatrixCreate(comm, m->dof_ilower, m->dof_iupper, m->dof_ilower, m->dof_iupper,
                        &A);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   HYPRE_IJVectorCreate(comm, m->dof_ilower, m->dof_iupper, &b);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

   HYPRE_Real S[6][6], Mel[6][6];
   rt0_element_matrix(m->h, gamma, dtinv, S, Mel);
   if (nu > 0.0)
      for (int a = 0; a < 6; a++)
         for (int bb = 0; bb < 6; bb++)
            if (a / 2 == bb / 2)
            {
               HYPRE_Real sa = (a % 2 == 0) ? -1.0 / V : 1.0 / V;
               HYPRE_Real sb = (bb % 2 == 0) ? -1.0 / V : 1.0 / V;
               S[a][bb] += nu * sa * sb * V;
            }

   /* time-term RHS: needs u_old at the cell's faces, which may be off-rank; gather
    * a full global previous-velocity face array too. */
   HYPRE_Real *wold = NULL;
   if (dtinv > 0.0) /* collective: must not depend on a rank-local pointer */
   {
      wold = (HYPRE_Real *)calloc((size_t)m->num_faces_global, sizeof(HYPRE_Real));
      rt0_gather_faces(m, u_old, wold);
   }

   for (HYPRE_Int ck = 0; ck < Nz - 1; ck++)
      for (HYPRE_Int cj = 0; cj < Ny - 1; cj++)
         for (HYPRE_Int ci = 0; ci < Nx - 1; ci++)
         {
            if (rt0_owner_rank(m, ci, cj, ck) != m->mypid) continue;
            HYPRE_BigInt fg[6], fgface[6];
            int          fb[6];
            HYPRE_Real   coup[6];
            for (int a = 0; a < 6; a++)
            {
               int          dir = rt0_face_dir6[a];
               HYPRE_BigInt gi = ci + rt0_face_off6[a][0], gj = cj + rt0_face_off6[a][1],
                            gk = ck + rt0_face_off6[a][2];
               fg[a]           = rt0_dof_face(m, dir, gi, gj, gk);
               fgface[a] =
                  rt0_face_gid(m, dir, gi, gj, gk); /* index into wold (face space) */
               fb[a]   = rt0_face_is_boundary(m, dir, gi, gj, gk);
               coup[a] = (a % 2 == 0) ? 1.0 : -1.0;
            }
            HYPRE_BigInt cg    = rt0_dof_cell(m, ci, cj, ck);
            HYPRE_Real   wf[6] = {0.0};
            for (int a = 0; wface && a < 6; a++) wf[a] = wface[fgface[a]];
            for (int a = 0; a < 6; a++)
            {
               if (fb[a]) continue;
               HYPRE_BigInt cc[6];
               HYPRE_Real   vv[6];
               HYPRE_Int    nc   = 0;
               HYPRE_Real   tval = 0.0;
               for (int bcol = 0; bcol < 6; bcol++)
               {
                  if (fb[bcol]) continue;
                  cc[nc]   = fg[bcol];
                  vv[nc++] = S[a][bcol] + rt0_convection_volume(Mel, wf, V, a, bcol);
                  if (wold) tval += dtinv * Mel[a][bcol] * wold[fgface[bcol]];
               }
               HYPRE_IJMatrixAddToValues(A, 1, &nc, &fg[a], cc, vv);
               HYPRE_IJMatrixAddToValues(A, 1, (HYPRE_Int[]){1}, &fg[a], &cg, &coup[a]);
               if (tval != 0.0) HYPRE_IJVectorAddToValues(b, 1, &fg[a], &tval);
            }
            if (!(ci == 0 && cj == 0 && ck == 0))
            {
               for (int a = 0; a < 6; a++)
               {
                  if (fb[a]) continue;
                  HYPRE_IJMatrixAddToValues(A, 1, (HYPRE_Int[]){1}, &cg, &fg[a],
                                            &coup[a]);
               }
            }
         }

   /* Tangential viscosity from velocity jumps across faces. The tangential RT0
    * velocity is constant in the face-normal direction, so the consistency terms of
    * interior penalty vanish and this is the whole operator, not a stabilization:
    * nu [u]/h between cell centers, i.e. eta = 1. Larger values add viscosity. */
   if (nu > 0.0)
   {
      for (HYPRE_Int gi = 1; gi < Nx - 1; gi++)
         for (HYPRE_Int gj = 0; gj < Ny - 1; gj++)
            for (HYPRE_Int gk = 0; gk < Nz - 1; gk++)
            {
               if (rt0_owner_rank(m, gi, gj, gk) != m->mypid) continue;
               HYPRE_BigInt yf[4] = {rt0_dof_face(m, RT0_Y, gi - 1, gj, gk),
                                     rt0_dof_face(m, RT0_Y, gi - 1, gj + 1, gk),
                                     rt0_dof_face(m, RT0_Y, gi, gj, gk),
                                     rt0_dof_face(m, RT0_Y, gi, gj + 1, gk)};
               int          yb[4] = {rt0_face_is_boundary(m, RT0_Y, gi - 1, gj, gk),
                                     rt0_face_is_boundary(m, RT0_Y, gi - 1, gj + 1, gk),
                                     rt0_face_is_boundary(m, RT0_Y, gi, gj, gk),
                                     rt0_face_is_boundary(m, RT0_Y, gi, gj + 1, gk)};
               rt0_add_penalty4(A, nu * eta / hx * (hy / (hx * hx * hz)), yf, yb);
               HYPRE_BigInt zf[4] = {rt0_dof_face(m, RT0_Z, gi - 1, gj, gk),
                                     rt0_dof_face(m, RT0_Z, gi - 1, gj, gk + 1),
                                     rt0_dof_face(m, RT0_Z, gi, gj, gk),
                                     rt0_dof_face(m, RT0_Z, gi, gj, gk + 1)};
               int          zb[4] = {rt0_face_is_boundary(m, RT0_Z, gi - 1, gj, gk),
                                     rt0_face_is_boundary(m, RT0_Z, gi - 1, gj, gk + 1),
                                     rt0_face_is_boundary(m, RT0_Z, gi, gj, gk),
                                     rt0_face_is_boundary(m, RT0_Z, gi, gj, gk + 1)};
               rt0_add_penalty4(A, nu * eta / hx * (hz / (hx * hx * hy)), zf, zb);
            }
      for (HYPRE_Int gj = 1; gj < Ny - 1; gj++)
         for (HYPRE_Int gi = 0; gi < Nx - 1; gi++)
            for (HYPRE_Int gk = 0; gk < Nz - 1; gk++)
            {
               if (rt0_owner_rank(m, gi, gj, gk) != m->mypid) continue;
               HYPRE_BigInt xf[4] = {rt0_dof_face(m, RT0_X, gi, gj - 1, gk),
                                     rt0_dof_face(m, RT0_X, gi + 1, gj - 1, gk),
                                     rt0_dof_face(m, RT0_X, gi, gj, gk),
                                     rt0_dof_face(m, RT0_X, gi + 1, gj, gk)};
               int          xb[4] = {rt0_face_is_boundary(m, RT0_X, gi, gj - 1, gk),
                                     rt0_face_is_boundary(m, RT0_X, gi + 1, gj - 1, gk),
                                     rt0_face_is_boundary(m, RT0_X, gi, gj, gk),
                                     rt0_face_is_boundary(m, RT0_X, gi + 1, gj, gk)};
               rt0_add_penalty4(A, nu * eta / hy * (hx / (hy * hy * hz)), xf, xb);
               HYPRE_BigInt zf[4]  = {rt0_dof_face(m, RT0_Z, gi, gj - 1, gk),
                                      rt0_dof_face(m, RT0_Z, gi, gj - 1, gk + 1),
                                      rt0_dof_face(m, RT0_Z, gi, gj, gk),
                                      rt0_dof_face(m, RT0_Z, gi, gj, gk + 1)};
               int          zb2[4] = {rt0_face_is_boundary(m, RT0_Z, gi, gj - 1, gk),
                                      rt0_face_is_boundary(m, RT0_Z, gi, gj - 1, gk + 1),
                                      rt0_face_is_boundary(m, RT0_Z, gi, gj, gk),
                                      rt0_face_is_boundary(m, RT0_Z, gi, gj, gk + 1)};
               rt0_add_penalty4(A, nu * eta / hy * (hz / (hy * hy * hx)), zf, zb2);
            }
      for (HYPRE_Int gk = 1; gk < Nz - 1; gk++)
         for (HYPRE_Int gi = 0; gi < Nx - 1; gi++)
            for (HYPRE_Int gj = 0; gj < Ny - 1; gj++)
            {
               if (rt0_owner_rank(m, gi, gj, gk) != m->mypid) continue;
               HYPRE_BigInt xf[4]  = {rt0_dof_face(m, RT0_X, gi, gj, gk - 1),
                                      rt0_dof_face(m, RT0_X, gi + 1, gj, gk - 1),
                                      rt0_dof_face(m, RT0_X, gi, gj, gk),
                                      rt0_dof_face(m, RT0_X, gi + 1, gj, gk)};
               int          xb2[4] = {rt0_face_is_boundary(m, RT0_X, gi, gj, gk - 1),
                                      rt0_face_is_boundary(m, RT0_X, gi + 1, gj, gk - 1),
                                      rt0_face_is_boundary(m, RT0_X, gi, gj, gk),
                                      rt0_face_is_boundary(m, RT0_X, gi + 1, gj, gk)};
               rt0_add_penalty4(A, nu * eta / hz * (hx / (hz * hz * hy)), xf, xb2);
               HYPRE_BigInt yf[4]  = {rt0_dof_face(m, RT0_Y, gi, gj, gk - 1),
                                      rt0_dof_face(m, RT0_Y, gi, gj + 1, gk - 1),
                                      rt0_dof_face(m, RT0_Y, gi, gj, gk),
                                      rt0_dof_face(m, RT0_Y, gi, gj + 1, gk)};
               int          yb2[4] = {rt0_face_is_boundary(m, RT0_Y, gi, gj, gk - 1),
                                      rt0_face_is_boundary(m, RT0_Y, gi, gj + 1, gk - 1),
                                      rt0_face_is_boundary(m, RT0_Y, gi, gj, gk),
                                      rt0_face_is_boundary(m, RT0_Y, gi, gj + 1, gk)};
               rt0_add_penalty4(A, nu * eta / hz * (hy / (hz * hz * hx)), yf, yb2);
            }
   }

   /* upwind convection (Oseen, frozen wface) */
   if (re > 0.0 && wface)
   {
      for (HYPRE_Int gi = 1; gi < Nx - 1; gi++)
         for (HYPRE_Int gj = 0; gj < Ny - 1; gj++)
            for (HYPRE_Int gk = 0; gk < Nz - 1; gk++)
            {
               if (rt0_owner_rank(m, gi, gj, gk) != m->mypid) continue;
               HYPRE_Real   psi   = wface[rt0_face_gid(m, RT0_X, gi, gj, gk)] / (hy * hz);
               int          upm   = (psi >= 0.0);
               HYPRE_BigInt ym[2] = {rt0_dof_face(m, RT0_Y, gi - 1, gj, gk),
                                     rt0_dof_face(m, RT0_Y, gi - 1, gj + 1, gk)};
               HYPRE_BigInt yp[2] = {rt0_dof_face(m, RT0_Y, gi, gj, gk),
                                     rt0_dof_face(m, RT0_Y, gi, gj + 1, gk)};
               int          ybm[2] = {rt0_face_is_boundary(m, RT0_Y, gi - 1, gj, gk),
                                      rt0_face_is_boundary(m, RT0_Y, gi - 1, gj + 1, gk)};
               int          ybp[2] = {rt0_face_is_boundary(m, RT0_Y, gi, gj, gk),
                                      rt0_face_is_boundary(m, RT0_Y, gi, gj + 1, gk)};
               rt0_add_upwind4(A, psi * (hy / (hx * hx * hz)), ym, yp, ybm, ybp, upm);
               HYPRE_BigInt zm[2]  = {rt0_dof_face(m, RT0_Z, gi - 1, gj, gk),
                                      rt0_dof_face(m, RT0_Z, gi - 1, gj, gk + 1)};
               HYPRE_BigInt zp[2]  = {rt0_dof_face(m, RT0_Z, gi, gj, gk),
                                      rt0_dof_face(m, RT0_Z, gi, gj, gk + 1)};
               int          zbm[2] = {rt0_face_is_boundary(m, RT0_Z, gi - 1, gj, gk),
                                      rt0_face_is_boundary(m, RT0_Z, gi - 1, gj, gk + 1)};
               int          zbp[2] = {rt0_face_is_boundary(m, RT0_Z, gi, gj, gk),
                                      rt0_face_is_boundary(m, RT0_Z, gi, gj, gk + 1)};
               rt0_add_upwind4(A, psi * (hz / (hx * hx * hy)), zm, zp, zbm, zbp, upm);
            }
      for (HYPRE_Int gj = 1; gj < Ny - 1; gj++)
         for (HYPRE_Int gi = 0; gi < Nx - 1; gi++)
            for (HYPRE_Int gk = 0; gk < Nz - 1; gk++)
            {
               if (rt0_owner_rank(m, gi, gj, gk) != m->mypid) continue;
               HYPRE_Real   psi   = wface[rt0_face_gid(m, RT0_Y, gi, gj, gk)] / (hx * hz);
               int          upm   = (psi >= 0.0);
               HYPRE_BigInt xm[2] = {rt0_dof_face(m, RT0_X, gi, gj - 1, gk),
                                     rt0_dof_face(m, RT0_X, gi + 1, gj - 1, gk)};
               HYPRE_BigInt xp[2] = {rt0_dof_face(m, RT0_X, gi, gj, gk),
                                     rt0_dof_face(m, RT0_X, gi + 1, gj, gk)};
               int          xbm[2] = {rt0_face_is_boundary(m, RT0_X, gi, gj - 1, gk),
                                      rt0_face_is_boundary(m, RT0_X, gi + 1, gj - 1, gk)};
               int          xbp[2] = {rt0_face_is_boundary(m, RT0_X, gi, gj, gk),
                                      rt0_face_is_boundary(m, RT0_X, gi + 1, gj, gk)};
               rt0_add_upwind4(A, psi * (hx / (hy * hy * hz)), xm, xp, xbm, xbp, upm);
               HYPRE_BigInt zm[2]  = {rt0_dof_face(m, RT0_Z, gi, gj - 1, gk),
                                      rt0_dof_face(m, RT0_Z, gi, gj - 1, gk + 1)};
               HYPRE_BigInt zp[2]  = {rt0_dof_face(m, RT0_Z, gi, gj, gk),
                                      rt0_dof_face(m, RT0_Z, gi, gj, gk + 1)};
               int          zbm[2] = {rt0_face_is_boundary(m, RT0_Z, gi, gj - 1, gk),
                                      rt0_face_is_boundary(m, RT0_Z, gi, gj - 1, gk + 1)};
               int          zbp[2] = {rt0_face_is_boundary(m, RT0_Z, gi, gj, gk),
                                      rt0_face_is_boundary(m, RT0_Z, gi, gj, gk + 1)};
               rt0_add_upwind4(A, psi * (hz / (hy * hy * hx)), zm, zp, zbm, zbp, upm);
            }
      for (HYPRE_Int gk = 1; gk < Nz - 1; gk++)
         for (HYPRE_Int gi = 0; gi < Nx - 1; gi++)
            for (HYPRE_Int gj = 0; gj < Ny - 1; gj++)
            {
               if (rt0_owner_rank(m, gi, gj, gk) != m->mypid) continue;
               HYPRE_Real   psi   = wface[rt0_face_gid(m, RT0_Z, gi, gj, gk)] / (hx * hy);
               int          upm   = (psi >= 0.0);
               HYPRE_BigInt xm[2] = {rt0_dof_face(m, RT0_X, gi, gj, gk - 1),
                                     rt0_dof_face(m, RT0_X, gi + 1, gj, gk - 1)};
               HYPRE_BigInt xp[2] = {rt0_dof_face(m, RT0_X, gi, gj, gk),
                                     rt0_dof_face(m, RT0_X, gi + 1, gj, gk)};
               int          xbm[2] = {rt0_face_is_boundary(m, RT0_X, gi, gj, gk - 1),
                                      rt0_face_is_boundary(m, RT0_X, gi + 1, gj, gk - 1)};
               int          xbp[2] = {rt0_face_is_boundary(m, RT0_X, gi, gj, gk),
                                      rt0_face_is_boundary(m, RT0_X, gi + 1, gj, gk)};
               rt0_add_upwind4(A, psi * (hx / (hz * hz * hy)), xm, xp, xbm, xbp, upm);
               HYPRE_BigInt ym[2]  = {rt0_dof_face(m, RT0_Y, gi, gj, gk - 1),
                                      rt0_dof_face(m, RT0_Y, gi, gj + 1, gk - 1)};
               HYPRE_BigInt yp[2]  = {rt0_dof_face(m, RT0_Y, gi, gj, gk),
                                      rt0_dof_face(m, RT0_Y, gi, gj + 1, gk)};
               int          ybm[2] = {rt0_face_is_boundary(m, RT0_Y, gi, gj, gk - 1),
                                      rt0_face_is_boundary(m, RT0_Y, gi, gj + 1, gk - 1)};
               int          ybp[2] = {rt0_face_is_boundary(m, RT0_Y, gi, gj, gk),
                                      rt0_face_is_boundary(m, RT0_Y, gi, gj + 1, gk)};
               rt0_add_upwind4(A, psi * (hy / (hz * hz * hx)), ym, yp, ybm, ybp, upm);
            }
   }

   /* Wall shear (weak lid and no-slip BC): the wall is h/2 from the cell center */
   if (nu > 0.0)
   {
      const HYPRE_Real cyx   = 2.0 * nu * eta / hx * (hy / (hx * hx * hz));
      const HYPRE_Real czx   = 2.0 * nu * eta / hx * (hz / (hx * hx * hy));
      const HYPRE_Real cxy   = 2.0 * nu * eta / hy * (hx / (hy * hy * hz));
      const HYPRE_Real czy   = 2.0 * nu * eta / hy * (hz / (hy * hy * hx));
      const HYPRE_Real cxz   = 2.0 * nu * eta / hz * (hx / (hz * hz * hy));
      const HYPRE_Real cyz   = 2.0 * nu * eta / hz * (hy / (hz * hz * hx));
      const HYPRE_Real g0[2] = {0.0, 0.0};
      for (int side = 0; side < 2; side++)
      {
         HYPRE_Int ci = (side) ? Nx - 2 : 0;
         for (HYPRE_Int cj = 0; cj < Ny - 1; cj++)
            for (HYPRE_Int ck = 0; ck < Nz - 1; ck++)
            {
               if (rt0_owner_rank(m, ci, cj, ck) != m->mypid) continue;
               HYPRE_BigInt yf[2] = {rt0_dof_face(m, RT0_Y, ci, cj, ck),
                                     rt0_dof_face(m, RT0_Y, ci, cj + 1, ck)};
               int          yb[2] = {rt0_face_is_boundary(m, RT0_Y, ci, cj, ck),
                                     rt0_face_is_boundary(m, RT0_Y, ci, cj + 1, ck)};
               rt0_add_bpenalty2(A, b, cyx, yf, yb, g0);
               HYPRE_BigInt zf[2] = {rt0_dof_face(m, RT0_Z, ci, cj, ck),
                                     rt0_dof_face(m, RT0_Z, ci, cj, ck + 1)};
               int          zb[2] = {rt0_face_is_boundary(m, RT0_Z, ci, cj, ck),
                                     rt0_face_is_boundary(m, RT0_Z, ci, cj, ck + 1)};
               rt0_add_bpenalty2(A, b, czx, zf, zb, g0);
            }
      }
      for (int side = 0; side < 2; side++)
      {
         HYPRE_Int cj = (side) ? Ny - 2 : 0;
         for (HYPRE_Int ci = 0; ci < Nx - 1; ci++)
            for (HYPRE_Int ck = 0; ck < Nz - 1; ck++)
            {
               if (rt0_owner_rank(m, ci, cj, ck) != m->mypid) continue;
               HYPRE_BigInt xf[2] = {rt0_dof_face(m, RT0_X, ci, cj, ck),
                                     rt0_dof_face(m, RT0_X, ci + 1, cj, ck)};
               int          xb[2] = {rt0_face_is_boundary(m, RT0_X, ci, cj, ck),
                                     rt0_face_is_boundary(m, RT0_X, ci + 1, cj, ck)};
               rt0_add_bpenalty2(A, b, cxy, xf, xb, g0);
               HYPRE_BigInt zf[2] = {rt0_dof_face(m, RT0_Z, ci, cj, ck),
                                     rt0_dof_face(m, RT0_Z, ci, cj, ck + 1)};
               int          zb[2] = {rt0_face_is_boundary(m, RT0_Z, ci, cj, ck),
                                     rt0_face_is_boundary(m, RT0_Z, ci, cj, ck + 1)};
               rt0_add_bpenalty2(A, b, czy, zf, zb, g0);
            }
      }
      for (int side = 0; side < 2; side++)
      {
         HYPRE_Int  ck     = (side) ? Nz - 2 : 0;
         int        is_lid = side;
         HYPRE_Real gx[2]  = {(is_lid) ? (1.0 * hy * hz) : 0.0,
                             (is_lid) ? (1.0 * hy * hz) : 0.0};
         for (HYPRE_Int ci = 0; ci < Nx - 1; ci++)
            for (HYPRE_Int cj = 0; cj < Ny - 1; cj++)
            {
               if (rt0_owner_rank(m, ci, cj, ck) != m->mypid) continue;
               HYPRE_BigInt xf[2] = {rt0_dof_face(m, RT0_X, ci, cj, ck),
                                     rt0_dof_face(m, RT0_X, ci + 1, cj, ck)};
               int          xb[2] = {rt0_face_is_boundary(m, RT0_X, ci, cj, ck),
                                     rt0_face_is_boundary(m, RT0_X, ci + 1, cj, ck)};
               rt0_add_bpenalty2(A, b, cxz, xf, xb, gx);
               HYPRE_BigInt yf[2] = {rt0_dof_face(m, RT0_Y, ci, cj, ck),
                                     rt0_dof_face(m, RT0_Y, ci, cj + 1, ck)};
               int          yb[2] = {rt0_face_is_boundary(m, RT0_Y, ci, cj, ck),
                                     rt0_face_is_boundary(m, RT0_Y, ci, cj + 1, ck)};
               rt0_add_bpenalty2(A, b, cyz, yf, yb, g0);
            }
      }
   }

   /* boundary face identity rows (u.n = 0); owner sets its own rows */
   for (HYPRE_Int gk = 0; gk < Nz; gk++)
      for (HYPRE_Int gj = 0; gj < Ny; gj++)
         for (HYPRE_Int gi = 0; gi < Nx; gi++)
            for (int dir = 0; dir < 3; dir++)
            {
               if (dir == RT0_X && (gj >= Ny - 1 || gk >= Nz - 1)) continue;
               if (dir == RT0_Y && (gi >= Nx - 1 || gk >= Nz - 1)) continue;
               if (dir == RT0_Z && (gi >= Nx - 1 || gj >= Ny - 1)) continue;
               if (!rt0_face_is_boundary(m, dir, gi, gj, gk)) continue;
               if (rt0_owner_rank(m, gi, gj, gk) != m->mypid) continue;
               HYPRE_BigInt row = rt0_dof_face(m, dir, gi, gj, gk);
               HYPRE_Real   one = 1.0, zero = 0.0;
               HYPRE_IJMatrixSetValues(A, 1, (HYPRE_Int[]){1}, &row, &row, &one);
               HYPRE_IJVectorSetValues(b, 1, &row, &zero);
            }

   if (rt0_owner_rank(m, 0, 0, 0) == m->mypid) /* pin pressure at cell 0 */
   {
      HYPRE_BigInt row = rt0_dof_cell(m, 0, 0, 0);
      HYPRE_Real   one = 1.0, zero = 0.0;
      HYPRE_IJMatrixSetValues(A, 1, (HYPRE_Int[]){1}, &row, &row, &one);
      HYPRE_IJVectorSetValues(b, 1, &row, &zero);
   }

   HYPRE_IJMatrixAssemble(A);
   HYPRE_IJVectorAssemble(b);

   /* correction residual: b <- b_full - A*u_now, res_norm = ||.|| */
   {
      HYPRE_ParCSRMatrix Apar;
      HYPRE_ParVector    bpar, upar;
      HYPRE_IJVector     u_ij;
      HYPRE_IJVectorCreate(comm, m->dof_ilower, m->dof_iupper, &u_ij);
      HYPRE_IJVectorSetObjectType(u_ij, HYPRE_PARCSR);
      HYPREDRV_IJ_VECTOR_INIT_HOST(u_ij);
      for (HYPRE_BigInt i = 0; i <= m->dof_iupper - m->dof_ilower; i++)
      {
         HYPRE_BigInt  gidx = m->dof_ilower + i;
         HYPRE_Complex val  = (u_now) ? (HYPRE_Complex)u_now[i] : 0.0;
         HYPRE_IJVectorSetValues(u_ij, 1, &gidx, &val);
      }
      HYPRE_IJVectorAssemble(u_ij);
      HYPRE_IJMatrixGetObject(A, (void **)&Apar);
      HYPRE_IJVectorGetObject(b, (void **)&bpar);
      HYPRE_IJVectorGetObject(u_ij, (void **)&upar);
      HYPRE_ParCSRMatrixMatvec(-1.0, Apar, upar, 1.0, bpar);
      HYPRE_Real rnrm = 0.0;
      HYPRE_ParVectorInnerProd(bpar, bpar, &rnrm);
      if (res_norm) *res_norm = sqrt(rnrm);
      HYPRE_IJVectorDestroy(u_ij);
   }

   free(wface);
   free(wold);
   *A_ptr = A;
   *b_ptr = b;
   return 0;
}

/* Parallel discrete gradient G (edges->nodes), curl C (faces->edges) and node
 * coordinate vectors for ADS. Each rank sets only its owned rows. */
static int
BuildRT0AuxOps(const RT0Mesh *m, HYPRE_IJMatrix *G_ptr, HYPRE_IJMatrix *C_ptr,
               HYPRE_IJVector coord_ptr[3])
{
   MPI_Comm        comm = m->cart_comm;
   const HYPRE_Int Nx = m->gdims[0], Ny = m->gdims[1], Nz = m->gdims[2];
   HYPRE_IJMatrix  G, C;
   HYPRE_IJVector  cx, cy, cz;
   HYPRE_IJMatrixCreate(comm, m->edge_ilower, m->edge_iupper, m->node_ilower,
                        m->node_iupper, &G);
   HYPRE_IJMatrixSetObjectType(G, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(G);
   HYPRE_IJMatrixCreate(comm, m->face_ilower, m->face_iupper, m->edge_ilower,
                        m->edge_iupper, &C);
   HYPRE_IJMatrixSetObjectType(C, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(C);
   HYPRE_IJVectorCreate(comm, m->node_ilower, m->node_iupper, &cx);
   HYPRE_IJVectorCreate(comm, m->node_ilower, m->node_iupper, &cy);
   HYPRE_IJVectorCreate(comm, m->node_ilower, m->node_iupper, &cz);
   HYPRE_IJVectorSetObjectType(cx, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(cy, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(cz, HYPRE_PARCSR);
   HYPREDRV_IJ_VECTOR_INIT_HOST(cx);
   HYPREDRV_IJ_VECTOR_INIT_HOST(cy);
   HYPREDRV_IJ_VECTOR_INIT_HOST(cz);

   for (HYPRE_Int gk = 0; gk < Nz; gk++)
      for (HYPRE_Int gj = 0; gj < Ny; gj++)
         for (HYPRE_Int gi = 0; gi < Nx; gi++)
         {
            if (rt0_owner_rank(m, gi, gj, gk) != m->mypid) continue;
            for (int dir = 0; dir < 3; dir++)
            {
               if (dir == RT0_X && (gj >= Ny - 1 || gk >= Nz - 1)) continue;
               if (dir == RT0_Y && (gi >= Nx - 1 || gk >= Nz - 1)) continue;
               if (dir == RT0_Z && (gi >= Nx - 1 || gj >= Ny - 1)) continue;
               HYPRE_BigInt row = rt0_face_gid(m, dir, gi, gj, gk);
               HYPRE_BigInt ec[4];
               HYPRE_Real   es[4];
               if (dir == RT0_X)
               {
                  ec[0] = rt0_edge_gid(m, RT0_Y, gi, gj, gk);
                  es[0] = 1.0;
                  ec[1] = rt0_edge_gid(m, RT0_Z, gi, gj + 1, gk);
                  es[1] = 1.0;
                  ec[2] = rt0_edge_gid(m, RT0_Y, gi, gj, gk + 1);
                  es[2] = -1.0;
                  ec[3] = rt0_edge_gid(m, RT0_Z, gi, gj, gk);
                  es[3] = -1.0;
               }
               else if (dir == RT0_Y)
               {
                  ec[0] = rt0_edge_gid(m, RT0_Z, gi, gj, gk);
                  es[0] = 1.0;
                  ec[1] = rt0_edge_gid(m, RT0_X, gi, gj, gk + 1);
                  es[1] = 1.0;
                  ec[2] = rt0_edge_gid(m, RT0_Z, gi + 1, gj, gk);
                  es[2] = -1.0;
                  ec[3] = rt0_edge_gid(m, RT0_X, gi, gj, gk);
                  es[3] = -1.0;
               }
               else
               {
                  ec[0] = rt0_edge_gid(m, RT0_X, gi, gj, gk);
                  es[0] = 1.0;
                  ec[1] = rt0_edge_gid(m, RT0_Y, gi + 1, gj, gk);
                  es[1] = 1.0;
                  ec[2] = rt0_edge_gid(m, RT0_X, gi, gj + 1, gk);
                  es[2] = -1.0;
                  ec[3] = rt0_edge_gid(m, RT0_Y, gi, gj, gk);
                  es[3] = -1.0;
               }
               HYPRE_IJMatrixSetValues(C, 1, (HYPRE_Int[]){4}, &row, ec, es);
            }
            for (int dir = 0; dir < 3; dir++)
            {
               if (dir == RT0_X && gi >= Nx - 1) continue;
               if (dir == RT0_Y && gj >= Ny - 1) continue;
               if (dir == RT0_Z && gk >= Nz - 1) continue;
               HYPRE_BigInt row   = rt0_edge_gid(m, dir, gi, gj, gk);
               HYPRE_BigInt up[3] = {gi, gj, gk};
               up[dir] += 1;
               HYPRE_BigInt gc[2] = {rt0_node_gid(m, gi, gj, gk),
                                     rt0_node_gid(m, up[0], up[1], up[2])};
               HYPRE_Real   gv[2] = {-1.0, 1.0};
               HYPRE_IJMatrixSetValues(G, 1, (HYPRE_Int[]){2}, &row, gc, gv);
            }
            HYPRE_BigInt nid = rt0_node_gid(m, gi, gj, gk);
            HYPRE_Real   vx = gi * m->h[0], vy = gj * m->h[1], vz = gk * m->h[2];
            HYPRE_IJVectorSetValues(cx, 1, &nid, &vx);
            HYPRE_IJVectorSetValues(cy, 1, &nid, &vy);
            HYPRE_IJVectorSetValues(cz, 1, &nid, &vz);
         }
   HYPRE_IJMatrixAssemble(G);
   HYPRE_IJMatrixAssemble(C);
   HYPRE_IJVectorAssemble(cx);
   HYPRE_IJVectorAssemble(cy);
   HYPRE_IJVectorAssemble(cz);
   *G_ptr       = G;
   *C_ptr       = C;
   coord_ptr[0] = cx;
   coord_ptr[1] = cy;
   coord_ptr[2] = cz;
   return 0;
}

/* AL scaled-mass PCD Schur on the P0 pressure over the per-rank cell partition. */
static int
BuildRT0PCD(const RT0Mesh *m, HYPRE_Real nu, HYPRE_Real gamma, HYPRE_IJMatrix *Mp_ptr,
            HYPRE_IJMatrix *Fp_ptr)
{
   MPI_Comm       comm  = m->cart_comm;
   HYPRE_Real     Vc    = m->h[0] * m->h[1] * m->h[2];
   HYPRE_Real     scale = nu + gamma;
   HYPRE_BigInt   clo = m->cell_ilower, chi = m->cell_iupper;
   HYPRE_IJMatrix Mp, Fp;
   HYPRE_IJMatrixCreate(comm, clo, chi, clo, chi, &Mp);
   HYPRE_IJMatrixSetObjectType(Mp, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(Mp);
   HYPRE_IJMatrixCreate(comm, clo, chi, clo, chi, &Fp);
   HYPRE_IJMatrixSetObjectType(Fp, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(Fp);
   for (HYPRE_BigInt i = clo; i <= chi; i++)
   {
      HYPRE_Int  one = 1;
      HYPRE_Real mv = Vc, fv = scale * Vc;
      HYPRE_IJMatrixSetValues(Mp, 1, &one, &i, &i, &mv);
      HYPRE_IJMatrixSetValues(Fp, 1, &one, &i, &i, &fv);
   }
   HYPRE_IJMatrixAssemble(Mp);
   HYPRE_IJMatrixAssemble(Fp);
   *Mp_ptr = Mp;
   *Fp_ptr = Fp;
   return 0;
}

/* Cell-centre kinetic energy from face DOFs (parallel: gather faces, sum owned
 * cells, reduce). u is the LOCAL monolithic solution. */
static double
rt0_kinetic_energy(const RT0Mesh *m, const HYPRE_Real *u)
{
   const HYPRE_Int  Nx = m->gdims[0], Ny = m->gdims[1], Nz = m->gdims[2];
   const HYPRE_Real V     = m->h[0] * m->h[1] * m->h[2];
   const HYPRE_Real cc[3] = {0.5 * m->h[0], 0.5 * m->h[1], 0.5 * m->h[2]};
   HYPRE_Real *wf = (HYPRE_Real *)calloc((size_t)m->num_faces_global, sizeof(HYPRE_Real));
   rt0_gather_faces(m, u, wf);
   double local = 0.0;
   for (HYPRE_Int ck = 0; ck < Nz - 1; ck++)
      for (HYPRE_Int cj = 0; cj < Ny - 1; cj++)
         for (HYPRE_Int ci = 0; ci < Nx - 1; ci++)
         {
            if (rt0_owner_rank(m, ci, cj, ck) != m->mypid) continue;
            HYPRE_Real U[3] = {0, 0, 0};
            for (int a = 0; a < 6; a++)
            {
               HYPRE_BigInt fg =
                  rt0_face_gid(m, rt0_face_dir6[a], ci + rt0_face_off6[a][0],
                               cj + rt0_face_off6[a][1], ck + rt0_face_off6[a][2]);
               HYPRE_Real v[3], dv;
               rt0_basis(a, cc[0], cc[1], cc[2], m->h, v, &dv);
               U[0] += wf[fg] * v[0];
               U[1] += wf[fg] * v[1];
               U[2] += wf[fg] * v[2];
            }
            local += 0.5 * (U[0] * U[0] + U[1] * U[1] + U[2] * U[2]) * V;
         }
   free(wf);
   double global = 0.0;
   MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, m->cart_comm);
   return global;
}

#endif /* RT0_HDIV_H */
