/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../common/cell_centered.h"
#include "../common/example_mpi.h"
#include "HYPREDRV.h"
#include "HYPREDRV_utils.h"

#if defined(HYPRE_RELEASE_NUMBER) && HYPRE_RELEASE_NUMBER >= 21900
#define HYPREDRV_IJ_MATRIX_INIT_HOST(mat) \
   HYPRE_IJMatrixInitialize_v2((mat), HYPRE_MEMORY_HOST)
#define HYPREDRV_IJ_VECTOR_INIT_HOST(vec) \
   HYPRE_IJVectorInitialize_v2((vec), HYPRE_MEMORY_HOST)
#else
#define HYPREDRV_IJ_MATRIX_INIT_HOST(mat) HYPRE_IJMatrixInitialize((mat))
#define HYPREDRV_IJ_VECTOR_INIT_HOST(vec) HYPRE_IJVectorInitialize((vec))
#endif

/*==========================================================================
 *   Definite grad-div (grad-div + mass) Example Driver -- ADS preconditioner
 *==========================================================================
 *
 *   PDE (definite H(div) problem):
 *   ------------------------------
 *      -alpha grad(div u) + beta u = f   in  Omega = [0,Lx]x[0,Ly]x[0,Lz]
 *      u . n = prescribed                on  the boundary
 *
 *   alpha and beta default to 1 (-alpha, -beta), giving grad-div + mass. The
 *   mass term (beta > 0) makes the problem definite, which is the ideal target
 *   for the Auxiliary-space Divergence Solver (ADS).
 *
 *   Discretization:
 *   ---------------
 *      Lowest order Raviart-Thomas ("face") elements (RT0) in H(div). Each face
 *      degree of freedom is the integral of the normal component of u through
 *      the (axis-aligned, +axis oriented) face.
 *
 *   Manufactured solution (benchmark):
 *   ----------------------------------
 *      u = (sin(k x), sin(k y), sin(k z)),  k = freq * pi.
 *      Then div u = k (cos kx + cos ky + cos kz) and grad(div u) = -k^2 u, so
 *      f = -alpha grad(div u) + beta u = (alpha k^2 + beta) u. This gives an exact
 *      reference field
 *      to measure the discretization error and verify the solver converges to
 *      the right answer. The reference face DOFs have the closed form
 *         x-face: hy*hz * sin(k * x_node),
 *         y-face: hx*hz * sin(k * y_node),
 *         z-face: hx*hy * sin(k * z_node).
 *
 *   ADS operator inputs (set through HYPREDRV):
 *   -------------------------------------------
 *      - the discrete gradient G (edge x node incidence),
 *      - the discrete curl     C (face x edge incidence),
 *      - the vertex coordinate vectors (xcoord, ycoord, zcoord).
 *==========================================================================*/

/* Built-in configuration for -stokes (same as fgmres-mgr-ads-stokes.yml) */
static const char *default_config_stokes = "linear_system:\n"
                                           "  dof_labels:\n"
                                           "    u: 0\n"
                                           "    p: 1\n"
                                           "solver:\n"
                                           "  fgmres:\n"
                                           "    max_iter: 200\n"
                                           "    krylov_dim: 200\n"
                                           "    print_level: 1\n"
#ifdef HYPRE_SINGLE
                                           "    relative_tol: 1.0e-5\n"
#else
                                           "    relative_tol: 1.0e-8\n"
#endif
                                           "preconditioner:\n"
                                           "  mgr:\n"
                                           "    tolerance: 0.0\n"
                                           "    max_iter: 1\n"
                                           "    print_level: 0\n"
                                           "    level:\n"
                                           "      0:\n"
                                           "        f_dofs: [u]\n"
                                           "        f_relaxation: ads\n"
                                           "        g_relaxation: none\n"
                                           "        restriction_type: injection\n"
                                           "        prolongation_type: blk-absrowsum\n"
                                           "        coarse_level_type: rap\n"
                                           "    coarsest_level:\n"
                                           "      amg:\n"
                                           "        max_iter: 1\n"
                                           "        print_level: 0\n"
                                           "        coarsening:\n"
                                           "          strong_th: 0.25\n";

/*--------------------------------------------------------------------------
 * Problem parameters
 *--------------------------------------------------------------------------*/
typedef struct
{
   HYPRE_Int  N[3];
   HYPRE_Int  P[3];
   HYPRE_Real L[3];
   HYPRE_Real freq;
   HYPRE_Real alpha; /* grad-div coefficient */
   HYPRE_Real beta;  /* mass coefficient (beta >= 0 for ADS) */
   HYPRE_Int  nsolve;
   HYPRE_Int  stokes; /* 1: RT0-P0 mixed saddle (validate MGR 'ads'); 0: grad-div */
   HYPRE_Real nu;     /* viscosity: >0 adds the IP-DG viscous term in -stokes mode */
   HYPRE_Real eta;    /* scale of the tangential viscosity (1 is consistent) */
   HYPRE_Int  lid;    /* 1: lid-driven cavity BC (weak tangential), no body force */
   HYPRE_Real re; /* Reynolds number: >0 enables upwind convection (nu=1/re), Picard */
   HYPRE_Int  npicard; /* number of Picard (frozen-convection) iterations */
   HYPRE_Real relax; /* Picard under-relaxation theta (w<-theta*u+(1-theta)*w); 1=none */
   HYPRE_Real
             ptc; /* pseudo-transient: per-iter factor for beta ramp (beta*=ptc); 0=off */
   HYPRE_Int verbose;
   char     *yaml_file;
   char     *solver_preset;
   char     *name;          /* optional object name (labels the statistics table) */
   char     *vtk_file;      /* optional VTK output base name (parallel: .pvti + .vti) */
   HYPRE_Int hypredrv_argc; /* Number of hypredrive override args (incl. -a) */
   char    **hypredrv_argv; /* Hypredrive override args, starting at -a */
} GradDivParams;

/*--------------------------------------------------------------------------
 * Distributed structured mesh with rank-monotonic node/edge/face numbering.
 *--------------------------------------------------------------------------*/
typedef struct
{
   MPI_Comm      cart_comm;
   HYPRE_Int     mypid;
   int           nprocs; /* MPI ranks */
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

   /* Cell (P0 pressure) partition and interleaved monolithic [faces|cells] DOF
    * partition for the saddle system. */
   HYPRE_Int    num_cells_local;
   HYPRE_BigInt num_cells_global;
   HYPRE_BigInt cell_ilower, cell_iupper;
   HYPRE_BigInt dof_ilower, dof_iupper; /* monolithic saddle dofs owned by this rank */
   HYPRE_BigInt num_dofs_global;

   HYPRE_BigInt *rank_node_lower; /* size nprocs+1 */
   HYPRE_BigInt *rank_edge_lower;
   HYPRE_BigInt *rank_face_lower;
   HYPRE_BigInt *rank_cell_lower; /* pure cell numbering */
   HYPRE_BigInt *rank_dof_lower;  /* interleaved monolithic [faces_r|cells_r] */
   HYPRE_Int (*rank_coords)[3];
} GradDivMesh;

enum
{
   DIR_X = 0,
   DIR_Y = 1,
   DIR_Z = 2
};

/* Find the processor-grid block index that owns global index g in dimension d. */
static inline HYPRE_Int
block_of(HYPRE_BigInt g, const HYPRE_BigInt *ps, HYPRE_Int b)
{
   /* Search from block b: element vertices are at most one node outside it. */
   while (g < ps[b]) b--;
   while (g >= ps[b + 1]) b++;
   return b;
}

/* Owner MPI rank of node/entity anchored at node (gi,gj,gk). The Cartesian
 * communicator is created without reordering, so ranks follow the row-major
 * (z fastest) block order that MPI_Cart_rank would return; computing it avoids
 * a call per index. */
static int
cart_rank(const GradDivMesh *m, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz)
{
   return (int)((px * m->pdims[1] + py) * m->pdims[2] + pz);
}

static int
owner_rank(const GradDivMesh *m, HYPRE_BigInt gi, HYPRE_BigInt gj, HYPRE_BigInt gk)
{
   return cart_rank(m, block_of(gi, m->pstarts[0], m->coords[0]),
                    block_of(gj, m->pstarts[1], m->coords[1]),
                    block_of(gk, m->pstarts[2], m->coords[2]));
}

/* Owner block dimensions (node counts nx,ny,nz) and per-dimension "caps"
 * bx,by,bz = node count minus one when the block touches the far boundary
 * (used for entities that have one fewer DOF per boundary-touching dimension). */
static void
block_dims(const GradDivMesh *m, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz, HYPRE_Int *nx,
           HYPRE_Int *ny, HYPRE_Int *nz, HYPRE_Int *bx, HYPRE_Int *by, HYPRE_Int *bz)
{
   *nx = (HYPRE_Int)(m->pstarts[0][px + 1] - m->pstarts[0][px]);
   *ny = (HYPRE_Int)(m->pstarts[1][py + 1] - m->pstarts[1][py]);
   *nz = (HYPRE_Int)(m->pstarts[2][pz + 1] - m->pstarts[2][pz]);
   *bx = (m->pstarts[0][px + 1] == m->gdims[0]) ? (*nx - 1) : *nx;
   *by = (m->pstarts[1][py + 1] == m->gdims[1]) ? (*ny - 1) : *ny;
   *bz = (m->pstarts[2][pz + 1] == m->gdims[2]) ? (*nz - 1) : *nz;
}

/* ---- Per-block entity counts ---- */
static HYPRE_Int
node_count(const GradDivMesh *m, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz)
{
   HYPRE_Int nx, ny, nz, bx, by, bz;
   block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   return nx * ny * nz;
}

/* Edges are 1D along their direction (capped in that direction). */
static HYPRE_Int
edge_count(const GradDivMesh *m, int dir, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz)
{
   HYPRE_Int nx, ny, nz, bx, by, bz;
   block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   if (dir == DIR_X) return bx * ny * nz;
   if (dir == DIR_Y) return nx * by * nz;
   return nx * ny * bz;
}

/* Faces are 2D in their tangential plane (capped in the two tangential dims). */
static HYPRE_Int
face_count(const GradDivMesh *m, int dir, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz)
{
   HYPRE_Int nx, ny, nz, bx, by, bz;
   block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   if (dir == DIR_X) return nx * by * bz;
   if (dir == DIR_Y) return bx * ny * bz;
   return bx * by * nz;
}

/* Cells are 3D, capped in all three dims (the far-boundary node has no cell). So the
 * owned cell count per block is exactly bx*by*bz from block_dims. */
static HYPRE_Int
cell_count(const GradDivMesh *m, HYPRE_Int px, HYPRE_Int py, HYPRE_Int pz)
{
   HYPRE_Int nx, ny, nz, bx, by, bz;
   block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   return bx * by * bz;
}

/* ---- Global ids (rank-monotonic; deterministic from pstarts on every rank) ---- */
static HYPRE_BigInt
node_gid(const GradDivMesh *m, HYPRE_BigInt gi, HYPRE_BigInt gj, HYPRE_BigInt gk)
{
   HYPRE_Int px = block_of(gi, m->pstarts[0], m->coords[0]);
   HYPRE_Int py = block_of(gj, m->pstarts[1], m->coords[1]);
   HYPRE_Int pz = block_of(gk, m->pstarts[2], m->coords[2]);
   int       o  = cart_rank(m, px, py, pz);
   HYPRE_Int nx, ny, nz, bx, by, bz;
   block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   HYPRE_Int li = (HYPRE_Int)(gi - m->pstarts[0][px]);
   HYPRE_Int lj = (HYPRE_Int)(gj - m->pstarts[1][py]);
   HYPRE_Int lk = (HYPRE_Int)(gk - m->pstarts[2][pz]);
   return m->rank_node_lower[o] + (HYPRE_BigInt)((lk * ny + lj) * nx + li);
}

/* Global edge id (lower node (gi,gj,gk), direction = edge tangent). */
static HYPRE_BigInt
edge_gid(const GradDivMesh *m, int dir, HYPRE_BigInt gi, HYPRE_BigInt gj, HYPRE_BigInt gk)
{
   HYPRE_Int px = block_of(gi, m->pstarts[0], m->coords[0]);
   HYPRE_Int py = block_of(gj, m->pstarts[1], m->coords[1]);
   HYPRE_Int pz = block_of(gk, m->pstarts[2], m->coords[2]);
   int       o  = cart_rank(m, px, py, pz);
   HYPRE_Int nx, ny, nz, bx, by, bz;
   block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   HYPRE_Int    li   = (HYPRE_Int)(gi - m->pstarts[0][px]);
   HYPRE_Int    lj   = (HYPRE_Int)(gj - m->pstarts[1][py]);
   HYPRE_Int    lk   = (HYPRE_Int)(gk - m->pstarts[2][pz]);
   HYPRE_Int    cntX = bx * ny * nz, cntY = nx * by * nz;
   HYPRE_BigInt local;
   if (dir == DIR_X) local = (HYPRE_BigInt)((lk * ny + lj) * bx + li);
   else if (dir == DIR_Y)
      local = (HYPRE_BigInt)cntX + (HYPRE_BigInt)((lk * by + lj) * nx + li);
   else local = (HYPRE_BigInt)(cntX + cntY) + (HYPRE_BigInt)((lk * ny + lj) * nx + li);
   return m->rank_edge_lower[o] + local;
}

/* Global face id (lower node (gi,gj,gk), direction = face normal). */
static HYPRE_BigInt
face_gid(const GradDivMesh *m, int dir, HYPRE_BigInt gi, HYPRE_BigInt gj, HYPRE_BigInt gk)
{
   HYPRE_Int px = block_of(gi, m->pstarts[0], m->coords[0]);
   HYPRE_Int py = block_of(gj, m->pstarts[1], m->coords[1]);
   HYPRE_Int pz = block_of(gk, m->pstarts[2], m->coords[2]);
   int       o  = cart_rank(m, px, py, pz);
   HYPRE_Int nx, ny, nz, bx, by, bz;
   block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   HYPRE_Int    li   = (HYPRE_Int)(gi - m->pstarts[0][px]);
   HYPRE_Int    lj   = (HYPRE_Int)(gj - m->pstarts[1][py]);
   HYPRE_Int    lk   = (HYPRE_Int)(gk - m->pstarts[2][pz]);
   HYPRE_Int    cntX = nx * by * bz, cntY = bx * ny * bz;
   HYPRE_BigInt local;
   if (dir == DIR_X) local = (HYPRE_BigInt)((lk * by + lj) * nx + li);
   else if (dir == DIR_Y)
      local = (HYPRE_BigInt)cntX + (HYPRE_BigInt)((lk * ny + lj) * bx + li);
   else local = (HYPRE_BigInt)(cntX + cntY) + (HYPRE_BigInt)((lk * by + lj) * bx + li);
   return m->rank_face_lower[o] + local;
}

/* Pure rank-contiguous global id of cell with lower corner node (ci,cj,ck). The cell is
 * owned by the rank owning its lower node corner. */
static HYPRE_BigInt
cell_gid(const GradDivMesh *m, HYPRE_BigInt ci, HYPRE_BigInt cj, HYPRE_BigInt ck)
{
   HYPRE_Int px = block_of(ci, m->pstarts[0], m->coords[0]);
   HYPRE_Int py = block_of(cj, m->pstarts[1], m->coords[1]);
   HYPRE_Int pz = block_of(ck, m->pstarts[2], m->coords[2]);
   int       o  = cart_rank(m, px, py, pz);
   HYPRE_Int nx, ny, nz, bx, by, bz;
   block_dims(m, px, py, pz, &nx, &ny, &nz, &bx, &by, &bz);
   HYPRE_Int li = (HYPRE_Int)(ci - m->pstarts[0][px]);
   HYPRE_Int lj = (HYPRE_Int)(cj - m->pstarts[1][py]);
   HYPRE_Int lk = (HYPRE_Int)(ck - m->pstarts[2][pz]);
   return m->rank_cell_lower[o] + (HYPRE_BigInt)((lk * by + lj) * bx + li);
}

/* Monolithic saddle DOF id of a face (velocity) in the interleaved [faces|cells]
 * per-rank numbering: rank_dof_lower[owner] + (local face index within owner). On a
 * single rank this reduces to face_gid (faces come first). */
static HYPRE_BigInt
dof_face_gid(const GradDivMesh *m, int dir, HYPRE_BigInt gi, HYPRE_BigInt gj,
             HYPRE_BigInt gk)
{
   int o = owner_rank(m, gi, gj, gk);
   return m->rank_dof_lower[o] + (face_gid(m, dir, gi, gj, gk) - m->rank_face_lower[o]);
}

/* Monolithic saddle DOF id of a cell (pressure): rank_dof_lower[owner] + (faces owned by
 * owner) + (local cell index). On a single rank this reduces to Nf + cellindex. */
static HYPRE_BigInt
dof_cell_gid(const GradDivMesh *m, HYPRE_BigInt ci, HYPRE_BigInt cj, HYPRE_BigInt ck)
{
   int          o        = owner_rank(m, ci, cj, ck);
   HYPRE_BigInt nfaces_o = m->rank_face_lower[o + 1] - m->rank_face_lower[o];
   return m->rank_dof_lower[o] + nfaces_o +
          (cell_gid(m, ci, cj, ck) - m->rank_cell_lower[o]);
}

/* Is the face (normal direction `dir`, lower node (gi,gj,gk)) on the boundary? */
static int
face_is_boundary(const GradDivMesh *m, int dir, HYPRE_BigInt gi, HYPRE_BigInt gj,
                 HYPRE_BigInt gk)
{
   if (dir == DIR_X) return (gi == 0 || gi == m->gdims[0] - 1);
   if (dir == DIR_Y) return (gj == 0 || gj == m->gdims[1] - 1);
   return (gk == 0 || gk == m->gdims[2] - 1);
}

/* Exact (manufactured) reference value of a face DOF: integral of the normal
 * component of u through the face. */
static HYPRE_Real
face_exact(const GradDivMesh *m, HYPRE_Real kappa, int dir, HYPRE_BigInt gi,
           HYPRE_BigInt gj, HYPRE_BigInt gk)
{
   HYPRE_Real x = gi * m->h[0], y = gj * m->h[1], z = gk * m->h[2];
   if (dir == DIR_X) return m->h[1] * m->h[2] * sin(kappa * x); /* u_x = sin(k x) */
   if (dir == DIR_Y) return m->h[0] * m->h[2] * sin(kappa * y); /* u_y = sin(k y) */
   return m->h[0] * m->h[1] * sin(kappa * z);                   /* u_z = sin(k z) */
}

/*--------------------------------------------------------------------------
 * Usage / argument parsing
 *--------------------------------------------------------------------------*/
static int
PrintUsage(void)
{
   printf("\nUsage: mpiexec -n <np> ./graddiv [options]\n\n");
   printf("Options:\n");
   printf("  -i <file>         : YAML configuration file (Opt.)\n");
   printf("  -a|--args ...     : Hypredrive YAML overrides, e.g. -a "
          "--solver:pcg:max_iter 100\n");
   printf("                      (requires -i; must come last)\n");
   printf("  --name <str>      : Object name (labels the statistics table) (Opt.)\n");
   printf("  -n <nx> <ny> <nz> : Global grid dimensions in nodes (17 17 17)\n");
   printf("  -P <Px> <Py> <Pz> : Processor grid dimensions (1 1 1)\n");
   printf("  -L <Lx> <Ly> <Lz> : Physical dimensions (1 1 1)\n");
   printf("  -stokes           : Solve the mixed RT0-P0 saddle system with ADS\n");
   printf("  -nu <val>         : Add viscous diffusion in Stokes mode\n");
   printf("  -eta <val>        : Scale of the tangential viscosity (1 = consistent)\n");
   printf("  -lid              : Drive the flow with a moving lid\n");
   printf("  -re <val>         : Reynolds number for the convection solve\n");
   printf("  -picard <n>       : Number of Picard iterations\n");
   printf("  -relax <val>      : Picard relaxation factor\n");
   printf("  -ptc <val>        : Pseudo-time continuation parameter\n");
   printf("  -freq <f>         : Manufactured frequency, kappa = f*pi (1.0)\n");
   printf("  -alpha <val>      : grad-div coefficient (1.0)\n");
   printf("  -beta <val>       : mass coefficient, >= 0 (1.0)\n");
   printf("  -ns|--nsolve <n>  : Number of solves (1)\n");
   printf("  -v|--verbose <n>  : Verbosity bitset (1)\n");
   printf(
      "  -vtk <base>       : Write the solution as VTK ImageData (cell-centered u +\n");
   printf("                      magnitude); serial -> <base>.vti, parallel -> "
          "<base>.pvti\n");
   printf("  -h|--help         : Print this message\n\n");
   return 0;
}

static int
ParseArguments(int argc, char *argv[], GradDivParams *params, int myid, int num_procs)
{
   for (int i = 0; i < 3; i++)
   {
      params->N[i] = 17;
      params->P[i] = 1;
      params->L[i] = 1.0;
   }
   params->freq          = 1.0;
   params->alpha         = 1.0;
   params->beta          = 1.0;
   params->nsolve        = 1;
   params->stokes        = 0;
   params->nu            = 0.0;
   params->eta           = 1.0;
   params->lid           = 0;
   params->re            = 0.0;
   params->npicard       = 1;
   params->relax         = 1.0;
   params->ptc           = 0.0;
   params->verbose       = 1;
   params->yaml_file     = NULL;
   params->solver_preset = "pcg";
   params->name          = NULL;
   params->vtk_file      = NULL;
   params->hypredrv_argc = 0;
   params->hypredrv_argv = NULL;

   for (int i = 1; i < argc; i++)
   {
      if (!strcmp(argv[i], "-i") || !strcmp(argv[i], "--input"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->yaml_file = argv[++i];
      }
      else if (!strcmp(argv[i], "-a") || !strcmp(argv[i], "--args"))
      {
         params->hypredrv_argc = argc - i;
         params->hypredrv_argv = argv + i;
         break;
      }
      else if (!strcmp(argv[i], "--name"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->name = argv[++i];
      }
      else if (!strcmp(argv[i], "-n"))
      {
         if (i + 3 >= argc)
         {
            if (!myid) printf("Error: -n requires three values\n");
            return 1;
         }
         for (int j = 0; j < 3; j++) params->N[j] = atoi(argv[++i]);
      }
      else if (!strcmp(argv[i], "-P"))
      {
         if (i + 3 >= argc)
         {
            if (!myid) printf("Error: -P requires three values\n");
            return 1;
         }
         for (int j = 0; j < 3; j++) params->P[j] = atoi(argv[++i]);
      }
      else if (!strcmp(argv[i], "-L"))
      {
         if (i + 3 >= argc)
         {
            if (!myid) printf("Error: -L requires three values\n");
            return 1;
         }
         for (int j = 0; j < 3; j++) params->L[j] = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-freq"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->freq = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-alpha"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->alpha = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-beta"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->beta = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-ns") || !strcmp(argv[i], "--nsolve"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->nsolve = atoi(argv[++i]);
      }
      else if (!strcmp(argv[i], "-stokes") || !strcmp(argv[i], "--stokes"))
      {
         params->stokes = 1;
      }
      else if (!strcmp(argv[i], "-nu"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->nu = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-eta"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->eta = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-lid"))
      {
         params->lid = 1;
      }
      else if (!strcmp(argv[i], "-re") || !strcmp(argv[i], "--reynolds"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->re = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-picard"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->npicard = atoi(argv[++i]);
      }
      else if (!strcmp(argv[i], "-relax"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->relax = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-ptc"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->ptc = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-v") || !strcmp(argv[i], "--verbose"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->verbose = atoi(argv[++i]);
      }
      else if (!strcmp(argv[i], "-vtk") || !strcmp(argv[i], "--vtk"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->vtk_file = argv[++i];
      }
      else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help"))
      {
         if (!myid) PrintUsage();
         return 2;
      }
      else
      {
         /* A mistyped option would otherwise run silently with defaults. */
         if (!myid) printf("Error: unknown option '%s' (see -h)\n", argv[i]);
         return 1;
      }
   }

   if (!GridMatchesCommSize(params->P, 3, num_procs))
   {
      if (!myid)
         printf("Error: processor grid must match the number of MPI ranks (%d)\n",
                num_procs);
      return 1;
   }
   for (int d = 0; d < 3; d++)
   {
      if (params->N[d] < 2)
      {
         if (!myid) printf("Error: each grid dimension must be >= 2 nodes\n");
         return 1;
      }
      if (!(params->L[d] > 0.0))
      {
         if (!myid) printf("Error: -L entries must be > 0\n");
         return 1;
      }
      if (params->P[d] < 1 || params->P[d] > params->N[d] - 1)
      {
         if (!myid) printf("Error: -P entry %d must be in [1, N - 1]\n", d);
         return 1;
      }
   }
   if (params->nsolve < 1)
   {
      if (!myid) printf("Error: -ns must be positive\n");
      return 1;
   }

   /* The Stokes unknowns live on cells and faces. The last block of a direction has a
    * single node, hence no cells, when N / P == 1; two such directions leave a rank
    * without any unknown, which the solver setup does not support. */
   if (params->stokes)
   {
      int num_thin = 0;
      for (int d = 0; d < 3; d++)
      {
         num_thin += (params->P[d] > 1 && params->N[d] / params->P[d] == 1);
      }
      if (num_thin > 1)
      {
         if (!myid)
            printf(
               "Error: -stokes needs N >= 2 P in all but one partitioned direction\n");
         return 1;
      }
   }
   if (params->stokes && params->lid && params->nu <= 0.0 && params->re <= 0.0)
   {
      if (!myid)
         printf("Error: -lid drives the flow through viscosity and needs -nu or -re\n");
      return 1;
   }
   if (params->hypredrv_argc && !params->yaml_file && !params->stokes)
   {
      if (!myid)
         printf("Error: -a/--args requires a YAML configuration file (-i) or -stokes\n");
      return 1;
   }
   if (params->alpha <= 0.0)
   {
      if (!myid) printf("Error: alpha must be positive\n");
      return 1;
   }
   if (params->beta < 0.0)
   {
      if (!myid) printf("Error: beta must be >= 0 (required for ADS)\n");
      return 1;
   }
   return 0;
}

/*--------------------------------------------------------------------------
 * Mesh creation: rank-monotonic node, edge, and face numbering.
 *--------------------------------------------------------------------------*/
static int
CreateMesh(MPI_Comm comm, GradDivParams *params, GradDivMesh **mesh_ptr)
{
   GradDivMesh *m = (GradDivMesh *)calloc(1, sizeof(GradDivMesh));
   int          myid;

   for (int d = 0; d < 3; d++)
   {
      m->gdims[d] = params->N[d];
      m->pdims[d] = params->P[d];
      m->h[d]     = params->L[d] / (params->N[d] - 1);
   }

   int mpi_dims[3]   = {(int)m->pdims[0], (int)m->pdims[1], (int)m->pdims[2]};
   int mpi_coords[3] = {0, 0, 0};
   MPI_Cart_create(comm, 3, mpi_dims, (int[]){0, 0, 0}, 0, &m->cart_comm);
   MPI_Comm_rank(m->cart_comm, &myid);
   MPI_Comm_size(m->cart_comm, &m->nprocs);
   MPI_Cart_coords(m->cart_comm, myid, 3, mpi_coords);
   m->mypid     = myid;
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
      m->rank_node_lower[r + 1] = m->rank_node_lower[r] + node_count(m, px, py, pz);
      m->rank_edge_lower[r + 1] =
         m->rank_edge_lower[r] + edge_count(m, DIR_X, px, py, pz) +
         edge_count(m, DIR_Y, px, py, pz) + edge_count(m, DIR_Z, px, py, pz);
      HYPRE_Int nfaces_r = face_count(m, DIR_X, px, py, pz) +
                           face_count(m, DIR_Y, px, py, pz) +
                           face_count(m, DIR_Z, px, py, pz);
      HYPRE_Int ncells_r        = cell_count(m, px, py, pz);
      m->rank_face_lower[r + 1] = m->rank_face_lower[r] + nfaces_r;
      m->rank_cell_lower[r + 1] = m->rank_cell_lower[r] + ncells_r;
      /* interleaved monolithic partition: each rank owns [its faces | its cells] */
      m->rank_dof_lower[r + 1] = m->rank_dof_lower[r] + nfaces_r + ncells_r;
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

   *mesh_ptr = m;
   return 0;
}

static void
DestroyMesh(GradDivMesh **mesh_ptr)
{
   GradDivMesh *m = *mesh_ptr;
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

/*--------------------------------------------------------------------------
 * Lowest-order Raviart-Thomas (RT0) face basis on a brick [0,hx]x[0,hy]x[0,hz].
 *
 * Local face ordering (all DOFs oriented along +axis normal):
 *   0: lo-x face (normal x)   1: hi-x face
 *   2: lo-y face (normal y)   3: hi-y face
 *   4: lo-z face (normal z)   5: hi-z face
 *--------------------------------------------------------------------------*/
static const int face_dir6[6] = {DIR_X, DIR_X, DIR_Y, DIR_Y, DIR_Z, DIR_Z};
/* lower-node offset of each local face within a cell */
static const int face_off6[6][3] = {{0, 0, 0}, {1, 0, 0}, {0, 0, 0},
                                    {0, 1, 0}, {0, 0, 0}, {0, 0, 1}};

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

/* Add an interior-face tangential-jump penalty over 4 DOFs (minus-lo, minus-hi,
 * plus-lo, plus-hi) of one tangential component: coef * sgn_i sgn_j * M[i%2][j%2],
 * sgn = {-,-,+,+} (jump = plus - minus), M = 1-D mass [[1/3,1/6],[1/6,1/3]]. */
static void
add_penalty4(HYPRE_IJMatrix A, HYPRE_Real coef, const HYPRE_BigInt f[4], const int isb[4])
{
   static const HYPRE_Real M[2][2] = {{1.0 / 3, 1.0 / 6}, {1.0 / 6, 1.0 / 3}};
   static const HYPRE_Real sgn[4]  = {-1.0, -1.0, 1.0, 1.0};
   for (int i = 0; i < 4; i++)
   {
      if (isb[i]) continue; /* boundary face = pinned Dirichlet (u.n=0): no row */
      for (int j = 0; j < 4; j++)
      {
         if (isb[j])
            continue; /* eliminate Dirichlet columns (value 0) -> keep symmetry */
         HYPRE_Real v  = coef * sgn[i] * sgn[j] * M[i % 2][j % 2];
         HYPRE_Int  nc = 1;
         HYPRE_IJMatrixAddToValues(A, 1, &nc, (HYPRE_BigInt *)&f[i],
                                   (HYPRE_BigInt *)&f[j], &v);
      }
   }
}

/* Upwind convection of a tangential component across a face: mass flux ψ_F advects
 * the UPWIND cell's tangential velocity; tested on both cells with jump signs (−/+).
 * coef = ψ_F * (tangential mass-integral factor); upminus=1 if ψ_F≥0 (upwind="−").
 * Asymmetric (Oseen). */
static void
add_upwind4(HYPRE_IJMatrix A, HYPRE_Real coef, const HYPRE_BigInt tf_m[2],
            const HYPRE_BigInt tf_p[2], const int isb_m[2], const int isb_p[2],
            int upminus)
{
   static const HYPRE_Real M[2][2] = {{1.0 / 3, 1.0 / 6}, {1.0 / 6, 1.0 / 3}};
   const HYPRE_BigInt     *upf     = (upminus) ? tf_m : tf_p;
   const int              *upb     = (upminus) ? isb_m : isb_p;
   /* Outflow (upwind) cell's diagonal must be POSITIVE (+psi) for a stable implicit
    * upwind operator; the downwind off-diagonal is negative. So the upwind/"−"-side test
    * carries sgn +1 and the downwind +1-side carries −1 (a sign flip from the naive jump
    * convention — a wrong sign here is anti-diffusive and blows up at high Re). */
   for (int side = 0; side < 2; side++) /* test cell: 0=minus, 1=plus */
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

/* One-sided boundary tangential penalty over the 2 t-faces (lo,hi) of the cell
 * adjacent to a domain-boundary face: A += coef*M (skip Dirichlet t-faces), and
 * b += coef*M*gflux where gflux = g_t * (t-face area) is the DOF rep of the
 * prescribed tangential velocity (lid on top, 0 on no-slip walls). */
static void
add_bpenalty2(HYPRE_IJMatrix A, HYPRE_IJVector b, HYPRE_Real coef,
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
ConvectionVolume(HYPRE_Real Mel[6][6], const HYPRE_Real w[6], HYPRE_Real V, int a, int b)
{
   if (a / 2 != b / 2) return 0.0;

   int        lo = 2 * (a / 2);
   HYPRE_Real da = (a % 2 == 0) ? -1.0 / V : 1.0 / V;

   return -da * (w[lo] * Mel[lo][b] + w[lo + 1] * Mel[lo + 1][b]);
}

/* 3-point Gauss rule on [0,1]. */
static const HYPRE_Real g3_x[3] = {0.1127016653792583, 0.5, 0.8872983346207417};
static const HYPRE_Real g3_w[3] = {0.2777777777777778, 0.4444444444444444,
                                   0.2777777777777778};

/* Precompute the (constant) 6x6 RT0 element matrix S = alpha*(grad-div) + beta*(mass). */
static void
ComputeElementMatrix(const HYPRE_Real h[3], HYPRE_Real alpha, HYPRE_Real beta,
                     HYPRE_Real S[6][6])
{
   HYPRE_Real detJ = h[0] * h[1] * h[2];
   for (int a = 0; a < 6; a++)
      for (int b = 0; b < 6; b++) S[a][b] = 0.0;

   for (int qz = 0; qz < 3; qz++)
      for (int qy = 0; qy < 3; qy++)
         for (int qx = 0; qx < 3; qx++)
         {
            HYPRE_Real lx = g3_x[qx] * h[0], ly = g3_x[qy] * h[1], lz = g3_x[qz] * h[2];
            HYPRE_Real w = g3_w[qx] * g3_w[qy] * g3_w[qz] * detJ;
            HYPRE_Real v[6][3], dv[6];
            for (int a = 0; a < 6; a++) rt0_basis(a, lx, ly, lz, h, v[a], &dv[a]);
            for (int a = 0; a < 6; a++)
               for (int b = 0; b < 6; b++)
               {
                  HYPRE_Real mass =
                     v[a][0] * v[b][0] + v[a][1] * v[b][1] + v[a][2] * v[b][2];
                  S[a][b] += w * (alpha * dv[a] * dv[b] + beta * mass);
               }
         }
}

/*--------------------------------------------------------------------------
 * Build the grad-div system: A (face), b, discrete gradient G (edge x node),
 * discrete curl C (face x edge), vertex coordinates, and reference face DOFs.
 *--------------------------------------------------------------------------*/
static int
BuildGradDivSystem(GradDivMesh *m, GradDivParams *params, MPI_Comm comm,
                   HYPRE_IJMatrix *A_ptr, HYPRE_IJVector *b_ptr, HYPRE_IJMatrix *G_ptr,
                   HYPRE_IJMatrix *C_ptr, HYPRE_IJVector coord_ptr[3],
                   HYPRE_Real **xref_ptr)
{
   const HYPRE_Real kappa = params->freq * M_PI;
   /* grad(div u) = -kappa^2 u, so f = alpha*kappa^2*u + beta*u = (alpha*kappa^2 + beta) u
    */
   const HYPRE_Real fcoef = params->alpha * kappa * kappa + params->beta;
   const HYPRE_Int  Nx = m->gdims[0], Ny = m->gdims[1], Nz = m->gdims[2];

   HYPRE_IJMatrix A, G, C;
   HYPRE_IJVector b, coord[3];

   HYPRE_IJMatrixCreate(comm, m->face_ilower, m->face_iupper, m->face_ilower,
                        m->face_iupper, &A);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   HYPRE_IJMatrixCreate(comm, m->edge_ilower, m->edge_iupper, m->node_ilower,
                        m->node_iupper, &G);
   HYPRE_IJMatrixSetObjectType(G, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(G);
   HYPRE_IJMatrixCreate(comm, m->face_ilower, m->face_iupper, m->edge_ilower,
                        m->edge_iupper, &C);
   HYPRE_IJMatrixSetObjectType(C, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(C);
   HYPRE_IJVectorCreate(comm, m->face_ilower, m->face_iupper, &b);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);
   for (int d = 0; d < 3; d++)
   {
      HYPRE_IJVectorCreate(comm, m->node_ilower, m->node_iupper, &coord[d]);
      HYPRE_IJVectorSetObjectType(coord[d], HYPRE_PARCSR);
      HYPREDRV_IJ_VECTOR_INIT_HOST(coord[d]);
   }

   HYPRE_Real *xref = (HYPRE_Real *)calloc(
      (size_t)(m->num_faces_local > 0 ? m->num_faces_local : 1), sizeof(HYPRE_Real));
   HYPRE_Real S[6][6];
   ComputeElementMatrix(m->h, params->alpha, params->beta, S);

   /* ---- Assemble owned interior face rows of A and load b (ghost-cell loop) ---- */
   HYPRE_Int cx_lo =
      (m->pstarts[0][m->coords[0]] > 0) ? (HYPRE_Int)m->pstarts[0][m->coords[0]] - 1 : 0;
   HYPRE_Int cy_lo =
      (m->pstarts[1][m->coords[1]] > 0) ? (HYPRE_Int)m->pstarts[1][m->coords[1]] - 1 : 0;
   HYPRE_Int cz_lo =
      (m->pstarts[2][m->coords[2]] > 0) ? (HYPRE_Int)m->pstarts[2][m->coords[2]] - 1 : 0;
   HYPRE_Int cx_hi =
      (HYPRE_Int)((m->pstarts[0][m->coords[0] + 1] < Nx) ? m->pstarts[0][m->coords[0] + 1]
                                                         : Nx - 1);
   HYPRE_Int cy_hi =
      (HYPRE_Int)((m->pstarts[1][m->coords[1] + 1] < Ny) ? m->pstarts[1][m->coords[1] + 1]
                                                         : Ny - 1);
   HYPRE_Int cz_hi =
      (HYPRE_Int)((m->pstarts[2][m->coords[2] + 1] < Nz) ? m->pstarts[2][m->coords[2] + 1]
                                                         : Nz - 1);

   /* The basis values at the 27 quadrature points are the same on every cell,
    * and each load component depends on one coordinate only (f_x on x, f_y on
    * y, f_z on z), so tabulate both once instead of per cell. */
   HYPRE_Real vq[27][6][3];
   for (int q = 0; q < 27; q++)
   {
      HYPRE_Real lx = g3_x[q % 3] * m->h[0], ly = g3_x[(q / 3) % 3] * m->h[1],
                 lz = g3_x[q / 9] * m->h[2];
      for (int a = 0; a < 6; a++)
      {
         HYPRE_Real dv;
         rt0_basis(a, lx, ly, lz, m->h, vq[q][a], &dv);
      }
   }
   HYPRE_Real *fx_tab =
      (HYPRE_Real *)malloc((size_t)(3 * (cx_hi - cx_lo) + 1) * sizeof(HYPRE_Real));
   HYPRE_Real *fy_tab =
      (HYPRE_Real *)malloc((size_t)(3 * (cy_hi - cy_lo) + 1) * sizeof(HYPRE_Real));
   HYPRE_Real *fz_tab =
      (HYPRE_Real *)malloc((size_t)(3 * (cz_hi - cz_lo) + 1) * sizeof(HYPRE_Real));
   for (int q = 0; q < 3; q++)
   {
      for (HYPRE_Int c = cx_lo; c < cx_hi; c++)
         fx_tab[3 * (c - cx_lo) + q] =
            fcoef * sin(kappa * (c * m->h[0] + g3_x[q] * m->h[0]));
      for (HYPRE_Int c = cy_lo; c < cy_hi; c++)
         fy_tab[3 * (c - cy_lo) + q] =
            fcoef * sin(kappa * (c * m->h[1] + g3_x[q] * m->h[1]));
      for (HYPRE_Int c = cz_lo; c < cz_hi; c++)
         fz_tab[3 * (c - cz_lo) + q] =
            fcoef * sin(kappa * (c * m->h[2] + g3_x[q] * m->h[2]));
   }
   const HYPRE_Real cell_vol = m->h[0] * m->h[1] * m->h[2];

   for (HYPRE_Int cz = cz_lo; cz < cz_hi; cz++)
      for (HYPRE_Int cy = cy_lo; cy < cy_hi; cy++)
         for (HYPRE_Int cx = cx_lo; cx < cx_hi; cx++)
         {
            HYPRE_BigInt fgid[6];
            int          fbnd[6];
            HYPRE_Real   fval[6], F[6];
            for (int a = 0; a < 6; a++)
            {
               HYPRE_BigInt gi = cx + face_off6[a][0], gj = cy + face_off6[a][1],
                            gk = cz + face_off6[a][2];
               fgid[a]         = face_gid(m, face_dir6[a], gi, gj, gk);
               fbnd[a]         = face_is_boundary(m, face_dir6[a], gi, gj, gk);
               /* The exact value is only needed to lift boundary columns */
               fval[a] = fbnd[a] ? face_exact(m, kappa, face_dir6[a], gi, gj, gk) : 0.0;
               F[a]    = 0.0;
            }

            for (int qz = 0; qz < 3; qz++)
               for (int qy = 0; qy < 3; qy++)
                  for (int qx = 0; qx < 3; qx++)
                  {
                     const HYPRE_Real(*v)[3] = vq[(qz * 3 + qy) * 3 + qx];
                     HYPRE_Real wq           = g3_w[qx] * g3_w[qy] * g3_w[qz] * cell_vol;
                     HYPRE_Real fx           = fx_tab[3 * (cx - cx_lo) + qx];
                     HYPRE_Real fy           = fy_tab[3 * (cy - cy_lo) + qy];
                     HYPRE_Real fz           = fz_tab[3 * (cz - cz_lo) + qz];
                     for (int a = 0; a < 6; a++)
                     {
                        F[a] += wq * (fx * v[a][0] + fy * v[a][1] + fz * v[a][2]);
                     }
                  }

            /* Owned interior rows, with boundary columns lifted to the RHS; all
             * of this cell's rows go to hypre in one call. */
            HYPRE_Int    nrows = 0, ncols[6], off = 0;
            HYPRE_BigInt rows[6], cols[6 * 6];
            HYPRE_Real   vals[6 * 6], rhs[6];
            for (int a = 0; a < 6; a++)
            {
               if (fbnd[a]) continue;
               if (fgid[a] < m->face_ilower || fgid[a] > m->face_iupper)
                  continue; /* owned rows only */

               rows[nrows]  = fgid[a];
               rhs[nrows]   = F[a];
               ncols[nrows] = 0;
               for (int bcol = 0; bcol < 6; bcol++)
               {
                  if (fbnd[bcol])
                  {
                     rhs[nrows] -= S[a][bcol] * fval[bcol];
                  }
                  else
                  {
                     cols[off] = fgid[bcol];
                     vals[off] = S[a][bcol];
                     off++;
                     ncols[nrows]++;
                  }
               }
               nrows++;
            }
            if (nrows > 0)
            {
               HYPRE_IJMatrixAddToValues(A, nrows, ncols, rows, cols, vals);
               HYPRE_IJVectorAddToValues(b, nrows, rows, rhs);
            }
         }
   free(fx_tab);
   free(fy_tab);
   free(fz_tab);

   /* ---- Owned-face pass: boundary identity rows, discrete-curl rows, xref ----
    * C[face][edge] is the signed incidence of the 4 boundary edges of the face,
    * oriented by the right-hand rule about the +axis face normal so that the
    * fundamental relation curl-of-grad (C G = 0) holds exactly. */
   for (HYPRE_Int lk = 0; lk < m->nlocal[2]; lk++)
      for (HYPRE_Int lj = 0; lj < m->nlocal[1]; lj++)
         for (HYPRE_Int li = 0; li < m->nlocal[0]; li++)
         {
            HYPRE_BigInt gi = m->pstarts[0][m->coords[0]] + li;
            HYPRE_BigInt gj = m->pstarts[1][m->coords[1]] + lj;
            HYPRE_BigInt gk = m->pstarts[2][m->coords[2]] + lk;

            for (int dir = 0; dir < 3; dir++)
            {
               /* A face's lower node may sit on the far boundary plane of its normal
                * direction; it is invalid only when a tangential index hits N-1. */
               if (dir == DIR_X && (gj >= Ny - 1 || gk >= Nz - 1)) continue;
               if (dir == DIR_Y && (gi >= Nx - 1 || gk >= Nz - 1)) continue;
               if (dir == DIR_Z && (gi >= Nx - 1 || gj >= Ny - 1)) continue;

               HYPRE_BigInt row = face_gid(m, dir, gi, gj, gk);
               if (row < m->face_ilower || row > m->face_iupper) continue;

               xref[row - m->face_ilower] = face_exact(m, kappa, dir, gi, gj, gk);

               /* Four boundary edges of the face with right-hand-rule signs. */
               HYPRE_BigInt ec[4];
               HYPRE_Real   es[4];
               if (dir == DIR_X)
               {
                  ec[0] = edge_gid(m, DIR_Y, gi, gj, gk);
                  es[0] = 1.0;
                  ec[1] = edge_gid(m, DIR_Z, gi, gj + 1, gk);
                  es[1] = 1.0;
                  ec[2] = edge_gid(m, DIR_Y, gi, gj, gk + 1);
                  es[2] = -1.0;
                  ec[3] = edge_gid(m, DIR_Z, gi, gj, gk);
                  es[3] = -1.0;
               }
               else if (dir == DIR_Y)
               {
                  ec[0] = edge_gid(m, DIR_Z, gi, gj, gk);
                  es[0] = 1.0;
                  ec[1] = edge_gid(m, DIR_X, gi, gj, gk + 1);
                  es[1] = 1.0;
                  ec[2] = edge_gid(m, DIR_Z, gi + 1, gj, gk);
                  es[2] = -1.0;
                  ec[3] = edge_gid(m, DIR_X, gi, gj, gk);
                  es[3] = -1.0;
               }
               else
               {
                  ec[0] = edge_gid(m, DIR_X, gi, gj, gk);
                  es[0] = 1.0;
                  ec[1] = edge_gid(m, DIR_Y, gi + 1, gj, gk);
                  es[1] = 1.0;
                  ec[2] = edge_gid(m, DIR_X, gi, gj + 1, gk);
                  es[2] = -1.0;
                  ec[3] = edge_gid(m, DIR_Y, gi, gj, gk);
                  es[3] = -1.0;
               }
               HYPRE_Int cnc = 4;
               HYPRE_IJMatrixSetValues(C, 1, &cnc, &row, ec, es);

               if (face_is_boundary(m, dir, gi, gj, gk))
               {
                  HYPRE_Int  one  = 1;
                  HYPRE_Real diag = 1.0, val = xref[row - m->face_ilower];
                  HYPRE_IJMatrixSetValues(A, 1, &one, &row, &row, &diag);
                  HYPRE_IJVectorSetValues(b, 1, &row, &val);
               }
            }
         }

   /* ---- Owned-edge pass: discrete gradient G (-1 lower node, +1 upper node) ---- */
   for (HYPRE_Int lk = 0; lk < m->nlocal[2]; lk++)
      for (HYPRE_Int lj = 0; lj < m->nlocal[1]; lj++)
         for (HYPRE_Int li = 0; li < m->nlocal[0]; li++)
         {
            HYPRE_BigInt gi = m->pstarts[0][m->coords[0]] + li;
            HYPRE_BigInt gj = m->pstarts[1][m->coords[1]] + lj;
            HYPRE_BigInt gk = m->pstarts[2][m->coords[2]] + lk;
            for (int dir = 0; dir < 3; dir++)
            {
               if (dir == DIR_X && gi >= Nx - 1) continue;
               if (dir == DIR_Y && gj >= Ny - 1) continue;
               if (dir == DIR_Z && gk >= Nz - 1) continue;
               HYPRE_BigInt row = edge_gid(m, dir, gi, gj, gk);
               if (row < m->edge_ilower || row > m->edge_iupper) continue;
               HYPRE_BigInt up[3] = {gi, gj, gk};
               up[dir] += 1;
               HYPRE_BigInt gcols[2] = {node_gid(m, gi, gj, gk),
                                        node_gid(m, up[0], up[1], up[2])};
               HYPRE_Real   gvals[2] = {-1.0, 1.0};
               HYPRE_Int    gnc      = 2;
               HYPRE_IJMatrixSetValues(G, 1, &gnc, &row, gcols, gvals);
            }
         }

   /* ---- Nodal coordinate vectors ---- */
   for (HYPRE_Int lk = 0; lk < m->nlocal[2]; lk++)
      for (HYPRE_Int lj = 0; lj < m->nlocal[1]; lj++)
         for (HYPRE_Int li = 0; li < m->nlocal[0]; li++)
         {
            HYPRE_BigInt gi   = m->pstarts[0][m->coords[0]] + li;
            HYPRE_BigInt gj   = m->pstarts[1][m->coords[1]] + lj;
            HYPRE_BigInt gk   = m->pstarts[2][m->coords[2]] + lk;
            HYPRE_BigInt nid  = node_gid(m, gi, gj, gk);
            HYPRE_Real   v[3] = {gi * m->h[0], gj * m->h[1], gk * m->h[2]};
            for (int d = 0; d < 3; d++)
            {
               HYPRE_IJVectorSetValues(coord[d], 1, &nid, &v[d]);
            }
         }

   HYPRE_IJMatrixAssemble(A);
   HYPRE_IJMatrixAssemble(G);
   HYPRE_IJMatrixAssemble(C);
   HYPRE_IJVectorAssemble(b);
   for (int d = 0; d < 3; d++)
   {
      HYPRE_IJVectorAssemble(coord[d]);
      coord_ptr[d] = coord[d];
   }

   *A_ptr    = A;
   *b_ptr    = b;
   *G_ptr    = G;
   *C_ptr    = C;
   *xref_ptr = xref;
   return 0;
}

/*--------------------------------------------------------------------------
 * Serial RT0-P0 mixed (Darcy + grad-div) saddle system, to VALIDATE the new
 * MGR 'ads' F-relaxation end-to-end on a velocity(face)/pressure(cell) split.
 *
 *   [ beta*M + alpha*grad-div    B^T ] [u]   [f]
 *   [ B                          0   ] [p] = [0]
 *
 * RT0 velocity (faces) + P0 pressure (cells), inf-sup stable. Combined DOF
 * numbering: faces [0, Nf) then cells [Nf, Nf+Nc). The (1,1) block is exactly
 * C_graddiv's grad-div+mass operator (ADS-solvable), so MGR with F = faces
 * (f_relaxation: ads) + C = cells (AMG on the Galerkin pressure Schur) exercises
 * the MGRADSWrapper. No-flux (u.n=0) Dirichlet on boundary faces; pressure
 * pinned at cell 0. Body force f = (1,1,1). G/C/coords are the face-block
 * objects for ADS (same as BuildGradDivSystem). Serial only (np == 1).
 *--------------------------------------------------------------------------*/
static int
BuildStokesSystem(GradDivMesh *m, GradDivParams *params, MPI_Comm comm,
                  HYPRE_IJMatrix *A_ptr, HYPRE_IJVector *b_ptr, HYPRE_IJMatrix *G_ptr,
                  HYPRE_IJMatrix *C_ptr, HYPRE_IJVector coord_ptr[3], int **dofmap_ptr,
                  HYPRE_BigInt *ndof_ptr, const HYPRE_Real *wface)
{
   const HYPRE_Int  Nx = m->gdims[0], Ny = m->gdims[1], Nz = m->gdims[2];
   const HYPRE_Real V = m->h[0] * m->h[1] * m->h[2];

   HYPRE_IJMatrix A;
   HYPRE_IJVector b;
   HYPRE_IJMatrixCreate(comm, m->dof_ilower, m->dof_iupper, m->dof_ilower, m->dof_iupper,
                        &A);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   HYPRE_IJVectorCreate(comm, m->dof_ilower, m->dof_iupper, &b);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

   HYPRE_Real S[6][6];
   ComputeElementMatrix(m->h, params->alpha, params->beta, S);
   /* IP-DG viscous VOLUME term (reduced form):
    * nu * div_a * div_b * V for same-direction faces (rank-1 diagonal gradient). */
   if (params->nu > 0.0)
      for (int a = 0; a < 6; a++)
         for (int b = 0; b < 6; b++)
            if (a / 2 == b / 2)
            {
               HYPRE_Real sa = (a % 2 == 0) ? -1.0 / V : 1.0 / V;
               HYPRE_Real sb = (b % 2 == 0) ? -1.0 / V : 1.0 / V;
               S[a][b] += params->nu * sa * sb * V;
            }

   /* Unit mass matrix for the volume part of the convection */
   HYPRE_Real Mel[6][6];
   ComputeElementMatrix(m->h, 0.0, 1.0, Mel);

#define CELL_GID(ci, cj, ck) dof_cell_gid(m, (ci), (cj), (ck))

   for (HYPRE_Int ck = 0; ck < Nz - 1; ck++)
      for (HYPRE_Int cj = 0; cj < Ny - 1; cj++)
         for (HYPRE_Int ci = 0; ci < Nx - 1; ci++)
         {
            /* parallel: each cell's element contribution is assembled by its owner;
             * shared face rows accumulate both halves via IJ off-process AddToValues. */
            if (owner_rank(m, ci, cj, ck) != m->mypid) continue;
            HYPRE_BigInt fg[6];
            int          fb[6];
            HYPRE_Real   coup[6]; /* -div(phi_a)*V : lo faces +1, hi faces -1 */
            HYPRE_Real   wf[6];   /* advecting face fluxes */
            for (int a = 0; a < 6; a++)
            {
               int          dir = face_dir6[a];
               HYPRE_BigInt gi = ci + face_off6[a][0], gj = cj + face_off6[a][1],
                            gk = ck + face_off6[a][2];
               fg[a]           = dof_face_gid(m, dir, gi, gj, gk);
               fb[a]           = face_is_boundary(m, dir, gi, gj, gk);
               coup[a]         = (a % 2 == 0) ? 1.0 : -1.0;
               wf[a] =
                  (params->re > 0.0 && wface) ? wface[face_gid(m, dir, gi, gj, gk)] : 0.0;
            }
            HYPRE_BigInt cg = CELL_GID(ci, cj, ck);

            /* body force f=(1,1,1): F[a] = sum_q w f.v[a] */
            HYPRE_Real F[6] = {0};
            for (int qz = 0; qz < 3; qz++)
               for (int qy = 0; qy < 3; qy++)
                  for (int qx = 0; qx < 3; qx++)
                  {
                     HYPRE_Real lx = g3_x[qx] * m->h[0], ly = g3_x[qy] * m->h[1],
                                lz = g3_x[qz] * m->h[2];
                     HYPRE_Real w  = g3_w[qx] * g3_w[qy] * g3_w[qz] * V;
                     for (int a = 0; a < 6; a++)
                     {
                        HYPRE_Real v[3], dv;
                        rt0_basis(a, lx, ly, lz, m->h, v, &dv);
                        F[a] += w * (v[0] + v[1] + v[2]);
                     }
                  }

            for (int a = 0; a < 6; a++)
            {
               if (fb[a]) continue; /* boundary face row -> identity set below */
               /* velocity-velocity block; ELIMINATE Dirichlet (boundary) columns - their
                * dof is 0 so the RHS contribution is 0 - to keep A_FF a clean H(div)
                * operator consistent with the discrete curl C (else ADS diverges). */
               {
                  HYPRE_BigInt cc[6];
                  HYPRE_Real   vv[6];
                  HYPRE_Int    nc = 0;
                  for (int bcol = 0; bcol < 6; bcol++)
                  {
                     if (fb[bcol]) continue;
                     cc[nc]   = fg[bcol];
                     vv[nc++] = S[a][bcol] + ConvectionVolume(Mel, wf, V, a, bcol);
                  }
                  HYPRE_IJMatrixAddToValues(A, 1, &nc, &fg[a], cc, vv);
               }
               /* velocity-pressure coupling B^T (face row, cell col) */
               HYPRE_IJMatrixAddToValues(A, 1, (HYPRE_Int[]){1}, &fg[a], &cg, &coup[a]);
               /* body-force RHS (lid-driven cavity is driven by the lid, not a body
                * force) */
               if (!params->lid) HYPRE_IJVectorAddToValues(b, 1, &fg[a], &F[a]);
            }
            /* continuity B (cell row, face cols) over non-boundary faces (skip pinned
             * cell 0) */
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

   /* IP-DG viscous INTERIOR PENALTY (tangential-jump coupling across faces).
    * For each interior face (normal d), couple the two tangential components via the
    * adjacent cells' t-faces. coef_t = (nu*eta/h_d) * (h_t / (h_d^2 * h_s)) where
    * (t,s) are the two tangential dirs. The tangential RT0 velocity is constant in
    * the normal direction, so the consistency terms vanish and this is the whole
    * tangential viscous operator: eta = 1 is consistent, larger adds viscosity. */
   if (params->nu > 0.0)
   {
      const HYPRE_Real nu = params->nu, eta = params->eta;
      const HYPRE_Real hx = m->h[0], hy = m->h[1], hz = m->h[2];
      /* x-faces (normal x): tangential y (y-faces) and z (z-faces) */
      for (HYPRE_Int gi = 1; gi < Nx - 1; gi++)
         for (HYPRE_Int gj = 0; gj < Ny - 1; gj++)
            for (HYPRE_Int gk = 0; gk < Nz - 1; gk++)
            {
               if (owner_rank(m, gi, gj, gk) != m->mypid)
                  continue; /* face-anchor owner */
               HYPRE_BigInt yf[4] = {dof_face_gid(m, DIR_Y, gi - 1, gj, gk),
                                     dof_face_gid(m, DIR_Y, gi - 1, gj + 1, gk),
                                     dof_face_gid(m, DIR_Y, gi, gj, gk),
                                     dof_face_gid(m, DIR_Y, gi, gj + 1, gk)};
               int          yb[4] = {face_is_boundary(m, DIR_Y, gi - 1, gj, gk),
                                     face_is_boundary(m, DIR_Y, gi - 1, gj + 1, gk),
                                     face_is_boundary(m, DIR_Y, gi, gj, gk),
                                     face_is_boundary(m, DIR_Y, gi, gj + 1, gk)};
               add_penalty4(A, nu * eta / hx * (hy / (hx * hx * hz)), yf, yb);
               HYPRE_BigInt zf[4] = {dof_face_gid(m, DIR_Z, gi - 1, gj, gk),
                                     dof_face_gid(m, DIR_Z, gi - 1, gj, gk + 1),
                                     dof_face_gid(m, DIR_Z, gi, gj, gk),
                                     dof_face_gid(m, DIR_Z, gi, gj, gk + 1)};
               int          zb[4] = {face_is_boundary(m, DIR_Z, gi - 1, gj, gk),
                                     face_is_boundary(m, DIR_Z, gi - 1, gj, gk + 1),
                                     face_is_boundary(m, DIR_Z, gi, gj, gk),
                                     face_is_boundary(m, DIR_Z, gi, gj, gk + 1)};
               add_penalty4(A, nu * eta / hx * (hz / (hx * hx * hy)), zf, zb);
            }
      /* y-faces (normal y): tangential x (x-faces) and z (z-faces) */
      for (HYPRE_Int gj = 1; gj < Ny - 1; gj++)
         for (HYPRE_Int gi = 0; gi < Nx - 1; gi++)
            for (HYPRE_Int gk = 0; gk < Nz - 1; gk++)
            {
               if (owner_rank(m, gi, gj, gk) != m->mypid)
                  continue; /* face-anchor owner */
               HYPRE_BigInt xf[4] = {dof_face_gid(m, DIR_X, gi, gj - 1, gk),
                                     dof_face_gid(m, DIR_X, gi + 1, gj - 1, gk),
                                     dof_face_gid(m, DIR_X, gi, gj, gk),
                                     dof_face_gid(m, DIR_X, gi + 1, gj, gk)};
               int          xb[4] = {face_is_boundary(m, DIR_X, gi, gj - 1, gk),
                                     face_is_boundary(m, DIR_X, gi + 1, gj - 1, gk),
                                     face_is_boundary(m, DIR_X, gi, gj, gk),
                                     face_is_boundary(m, DIR_X, gi + 1, gj, gk)};
               add_penalty4(A, nu * eta / hy * (hx / (hy * hy * hz)), xf, xb);
               HYPRE_BigInt zf[4]  = {dof_face_gid(m, DIR_Z, gi, gj - 1, gk),
                                      dof_face_gid(m, DIR_Z, gi, gj - 1, gk + 1),
                                      dof_face_gid(m, DIR_Z, gi, gj, gk),
                                      dof_face_gid(m, DIR_Z, gi, gj, gk + 1)};
               int          zb2[4] = {face_is_boundary(m, DIR_Z, gi, gj - 1, gk),
                                      face_is_boundary(m, DIR_Z, gi, gj - 1, gk + 1),
                                      face_is_boundary(m, DIR_Z, gi, gj, gk),
                                      face_is_boundary(m, DIR_Z, gi, gj, gk + 1)};
               add_penalty4(A, nu * eta / hy * (hz / (hy * hy * hx)), zf, zb2);
            }
      /* z-faces (normal z): tangential x (x-faces) and y (y-faces) */
      for (HYPRE_Int gk = 1; gk < Nz - 1; gk++)
         for (HYPRE_Int gi = 0; gi < Nx - 1; gi++)
            for (HYPRE_Int gj = 0; gj < Ny - 1; gj++)
            {
               if (owner_rank(m, gi, gj, gk) != m->mypid)
                  continue; /* face-anchor owner */
               HYPRE_BigInt xf[4]  = {dof_face_gid(m, DIR_X, gi, gj, gk - 1),
                                      dof_face_gid(m, DIR_X, gi + 1, gj, gk - 1),
                                      dof_face_gid(m, DIR_X, gi, gj, gk),
                                      dof_face_gid(m, DIR_X, gi + 1, gj, gk)};
               int          xb2[4] = {face_is_boundary(m, DIR_X, gi, gj, gk - 1),
                                      face_is_boundary(m, DIR_X, gi + 1, gj, gk - 1),
                                      face_is_boundary(m, DIR_X, gi, gj, gk),
                                      face_is_boundary(m, DIR_X, gi + 1, gj, gk)};
               add_penalty4(A, nu * eta / hz * (hx / (hz * hz * hy)), xf, xb2);
               HYPRE_BigInt yf[4]  = {dof_face_gid(m, DIR_Y, gi, gj, gk - 1),
                                      dof_face_gid(m, DIR_Y, gi, gj + 1, gk - 1),
                                      dof_face_gid(m, DIR_Y, gi, gj, gk),
                                      dof_face_gid(m, DIR_Y, gi, gj + 1, gk)};
               int          yb2[4] = {face_is_boundary(m, DIR_Y, gi, gj, gk - 1),
                                      face_is_boundary(m, DIR_Y, gi, gj + 1, gk - 1),
                                      face_is_boundary(m, DIR_Y, gi, gj, gk),
                                      face_is_boundary(m, DIR_Y, gi, gj + 1, gk)};
               add_penalty4(A, nu * eta / hz * (hy / (hz * hz * hx)), yf, yb2);
            }
   }

   /* UPWIND CONVECTION (Oseen, frozen w = wface). For each interior face F (normal d),
    * the mass flux psi_F = w.n_F = wface[F]/area_F advects the upwind cell's tangential
    * velocity. Mirrors the viscous interior penalty (same t-faces), with weight psi_F
    * and upwind one-sidedness. */
   if (params->re > 0.0 && wface)
   {
      const HYPRE_Real hx = m->h[0], hy = m->h[1], hz = m->h[2];
      /* x-faces (normal x): psi from x-flux; tangential y,z */
      for (HYPRE_Int gi = 1; gi < Nx - 1; gi++)
         for (HYPRE_Int gj = 0; gj < Ny - 1; gj++)
            for (HYPRE_Int gk = 0; gk < Nz - 1; gk++)
            {
               if (owner_rank(m, gi, gj, gk) != m->mypid)
                  continue; /* face-anchor owner */
               HYPRE_Real   psi    = wface[face_gid(m, DIR_X, gi, gj, gk)] / (hy * hz);
               int          upm    = (psi >= 0.0);
               HYPRE_BigInt ym[2]  = {dof_face_gid(m, DIR_Y, gi - 1, gj, gk),
                                      dof_face_gid(m, DIR_Y, gi - 1, gj + 1, gk)};
               HYPRE_BigInt yp[2]  = {dof_face_gid(m, DIR_Y, gi, gj, gk),
                                      dof_face_gid(m, DIR_Y, gi, gj + 1, gk)};
               int          ybm[2] = {face_is_boundary(m, DIR_Y, gi - 1, gj, gk),
                                      face_is_boundary(m, DIR_Y, gi - 1, gj + 1, gk)};
               int          ybp[2] = {face_is_boundary(m, DIR_Y, gi, gj, gk),
                                      face_is_boundary(m, DIR_Y, gi, gj + 1, gk)};
               add_upwind4(A, psi * (hy / (hx * hx * hz)), ym, yp, ybm, ybp, upm);
               HYPRE_BigInt zm[2]  = {dof_face_gid(m, DIR_Z, gi - 1, gj, gk),
                                      dof_face_gid(m, DIR_Z, gi - 1, gj, gk + 1)};
               HYPRE_BigInt zp[2]  = {dof_face_gid(m, DIR_Z, gi, gj, gk),
                                      dof_face_gid(m, DIR_Z, gi, gj, gk + 1)};
               int          zbm[2] = {face_is_boundary(m, DIR_Z, gi - 1, gj, gk),
                                      face_is_boundary(m, DIR_Z, gi - 1, gj, gk + 1)};
               int          zbp[2] = {face_is_boundary(m, DIR_Z, gi, gj, gk),
                                      face_is_boundary(m, DIR_Z, gi, gj, gk + 1)};
               add_upwind4(A, psi * (hz / (hx * hx * hy)), zm, zp, zbm, zbp, upm);
            }
      /* y-faces (normal y): tangential x,z */
      for (HYPRE_Int gj = 1; gj < Ny - 1; gj++)
         for (HYPRE_Int gi = 0; gi < Nx - 1; gi++)
            for (HYPRE_Int gk = 0; gk < Nz - 1; gk++)
            {
               if (owner_rank(m, gi, gj, gk) != m->mypid)
                  continue; /* face-anchor owner */
               HYPRE_Real   psi    = wface[face_gid(m, DIR_Y, gi, gj, gk)] / (hx * hz);
               int          upm    = (psi >= 0.0);
               HYPRE_BigInt xm[2]  = {dof_face_gid(m, DIR_X, gi, gj - 1, gk),
                                      dof_face_gid(m, DIR_X, gi + 1, gj - 1, gk)};
               HYPRE_BigInt xp[2]  = {dof_face_gid(m, DIR_X, gi, gj, gk),
                                      dof_face_gid(m, DIR_X, gi + 1, gj, gk)};
               int          xbm[2] = {face_is_boundary(m, DIR_X, gi, gj - 1, gk),
                                      face_is_boundary(m, DIR_X, gi + 1, gj - 1, gk)};
               int          xbp[2] = {face_is_boundary(m, DIR_X, gi, gj, gk),
                                      face_is_boundary(m, DIR_X, gi + 1, gj, gk)};
               add_upwind4(A, psi * (hx / (hy * hy * hz)), xm, xp, xbm, xbp, upm);
               HYPRE_BigInt zm[2]  = {dof_face_gid(m, DIR_Z, gi, gj - 1, gk),
                                      dof_face_gid(m, DIR_Z, gi, gj - 1, gk + 1)};
               HYPRE_BigInt zp[2]  = {dof_face_gid(m, DIR_Z, gi, gj, gk),
                                      dof_face_gid(m, DIR_Z, gi, gj, gk + 1)};
               int          zbm[2] = {face_is_boundary(m, DIR_Z, gi, gj - 1, gk),
                                      face_is_boundary(m, DIR_Z, gi, gj - 1, gk + 1)};
               int          zbp[2] = {face_is_boundary(m, DIR_Z, gi, gj, gk),
                                      face_is_boundary(m, DIR_Z, gi, gj, gk + 1)};
               add_upwind4(A, psi * (hz / (hy * hy * hx)), zm, zp, zbm, zbp, upm);
            }
      /* z-faces (normal z): tangential x,y */
      for (HYPRE_Int gk = 1; gk < Nz - 1; gk++)
         for (HYPRE_Int gi = 0; gi < Nx - 1; gi++)
            for (HYPRE_Int gj = 0; gj < Ny - 1; gj++)
            {
               if (owner_rank(m, gi, gj, gk) != m->mypid)
                  continue; /* face-anchor owner */
               HYPRE_Real   psi    = wface[face_gid(m, DIR_Z, gi, gj, gk)] / (hx * hy);
               int          upm    = (psi >= 0.0);
               HYPRE_BigInt xm[2]  = {dof_face_gid(m, DIR_X, gi, gj, gk - 1),
                                      dof_face_gid(m, DIR_X, gi + 1, gj, gk - 1)};
               HYPRE_BigInt xp[2]  = {dof_face_gid(m, DIR_X, gi, gj, gk),
                                      dof_face_gid(m, DIR_X, gi + 1, gj, gk)};
               int          xbm[2] = {face_is_boundary(m, DIR_X, gi, gj, gk - 1),
                                      face_is_boundary(m, DIR_X, gi + 1, gj, gk - 1)};
               int          xbp[2] = {face_is_boundary(m, DIR_X, gi, gj, gk),
                                      face_is_boundary(m, DIR_X, gi + 1, gj, gk)};
               add_upwind4(A, psi * (hx / (hz * hz * hy)), xm, xp, xbm, xbp, upm);
               HYPRE_BigInt ym[2]  = {dof_face_gid(m, DIR_Y, gi, gj, gk - 1),
                                      dof_face_gid(m, DIR_Y, gi, gj + 1, gk - 1)};
               HYPRE_BigInt yp[2]  = {dof_face_gid(m, DIR_Y, gi, gj, gk),
                                      dof_face_gid(m, DIR_Y, gi, gj + 1, gk)};
               int          ybm[2] = {face_is_boundary(m, DIR_Y, gi, gj, gk - 1),
                                      face_is_boundary(m, DIR_Y, gi, gj + 1, gk - 1)};
               int          ybp[2] = {face_is_boundary(m, DIR_Y, gi, gj, gk),
                                      face_is_boundary(m, DIR_Y, gi, gj + 1, gk)};
               add_upwind4(A, psi * (hy / (hz * hz * hx)), ym, yp, ybm, ybp, upm);
            }
   }

   /* IP-DG viscous BOUNDARY tangential penalty (weak Dirichlet): no-slip (g_t=0)
    * on the 5 walls, lid (g_x=1) on the top z-face. One-sided per adjacent cell;
    * boundary t-faces (pinned u.n=0) are masked. Drives the lid cavity. The wall is
    * h/2 from the cell center, hence the factor 2. */
   if (params->nu > 0.0 && params->lid)
   {
      const HYPRE_Real nu = params->nu, eta = params->eta;
      const HYPRE_Real hx = m->h[0], hy = m->h[1], hz = m->h[2];
      const HYPRE_Real cyx =
         2.0 * nu * eta / hx * (hy / (hx * hx * hz)); /* x-wall, tang y */
      const HYPRE_Real czx =
         2.0 * nu * eta / hx * (hz / (hx * hx * hy)); /* x-wall, tang z */
      const HYPRE_Real cxy =
         2.0 * nu * eta / hy * (hx / (hy * hy * hz)); /* y-wall, tang x */
      const HYPRE_Real czy =
         2.0 * nu * eta / hy * (hz / (hy * hy * hx)); /* y-wall, tang z */
      const HYPRE_Real cxz =
         2.0 * nu * eta / hz * (hx / (hz * hz * hy)); /* z-wall, tang x */
      const HYPRE_Real cyz =
         2.0 * nu * eta / hz * (hy / (hz * hz * hx)); /* z-wall, tang y */
      const HYPRE_Real g0[2] = {0.0, 0.0};
      /* x-walls (gi=0, gi=Nx-1): adjacent cell ci; tangential y,z; no-slip */
      for (int side = 0; side < 2; side++)
      {
         HYPRE_Int ci = (side) ? Nx - 2 : 0;
         for (HYPRE_Int cj = 0; cj < Ny - 1; cj++)
            for (HYPRE_Int ck = 0; ck < Nz - 1; ck++)
            {
               if (owner_rank(m, ci, cj, ck) != m->mypid) continue; /* cell owner */
               HYPRE_BigInt yf[2] = {dof_face_gid(m, DIR_Y, ci, cj, ck),
                                     dof_face_gid(m, DIR_Y, ci, cj + 1, ck)};
               int          yb[2] = {face_is_boundary(m, DIR_Y, ci, cj, ck),
                                     face_is_boundary(m, DIR_Y, ci, cj + 1, ck)};
               add_bpenalty2(A, b, cyx, yf, yb, g0);
               HYPRE_BigInt zf[2] = {dof_face_gid(m, DIR_Z, ci, cj, ck),
                                     dof_face_gid(m, DIR_Z, ci, cj, ck + 1)};
               int          zb[2] = {face_is_boundary(m, DIR_Z, ci, cj, ck),
                                     face_is_boundary(m, DIR_Z, ci, cj, ck + 1)};
               add_bpenalty2(A, b, czx, zf, zb, g0);
            }
      }
      /* y-walls (gj=0, gj=Ny-1): tangential x,z; no-slip */
      for (int side = 0; side < 2; side++)
      {
         HYPRE_Int cj = (side) ? Ny - 2 : 0;
         for (HYPRE_Int ci = 0; ci < Nx - 1; ci++)
            for (HYPRE_Int ck = 0; ck < Nz - 1; ck++)
            {
               if (owner_rank(m, ci, cj, ck) != m->mypid) continue; /* cell owner */
               HYPRE_BigInt xf[2] = {dof_face_gid(m, DIR_X, ci, cj, ck),
                                     dof_face_gid(m, DIR_X, ci + 1, cj, ck)};
               int          xb[2] = {face_is_boundary(m, DIR_X, ci, cj, ck),
                                     face_is_boundary(m, DIR_X, ci + 1, cj, ck)};
               add_bpenalty2(A, b, cxy, xf, xb, g0);
               HYPRE_BigInt zf[2] = {dof_face_gid(m, DIR_Z, ci, cj, ck),
                                     dof_face_gid(m, DIR_Z, ci, cj, ck + 1)};
               int          zb[2] = {face_is_boundary(m, DIR_Z, ci, cj, ck),
                                     face_is_boundary(m, DIR_Z, ci, cj, ck + 1)};
               add_bpenalty2(A, b, czy, zf, zb, g0);
            }
      }
      /* z=0 wall (no-slip) and z=Nz-1 (LID g_x=1): tangential x,y */
      for (int side = 0; side < 2; side++)
      {
         HYPRE_Int  ck     = (side) ? Nz - 2 : 0;
         int        is_lid = side; /* top face is the lid */
         HYPRE_Real gx[2]  = {(is_lid) ? (1.0 * hy * hz) : 0.0,
                             (is_lid) ? (1.0 * hy * hz)
                                       : 0.0}; /* g_x=1 flux on x-faces */
         for (HYPRE_Int ci = 0; ci < Nx - 1; ci++)
            for (HYPRE_Int cj = 0; cj < Ny - 1; cj++)
            {
               if (owner_rank(m, ci, cj, ck) != m->mypid) continue; /* cell owner */
               HYPRE_BigInt xf[2] = {dof_face_gid(m, DIR_X, ci, cj, ck),
                                     dof_face_gid(m, DIR_X, ci + 1, cj, ck)};
               int          xb[2] = {face_is_boundary(m, DIR_X, ci, cj, ck),
                                     face_is_boundary(m, DIR_X, ci + 1, cj, ck)};
               add_bpenalty2(A, b, cxz, xf, xb, gx);
               HYPRE_BigInt yf[2] = {dof_face_gid(m, DIR_Y, ci, cj, ck),
                                     dof_face_gid(m, DIR_Y, ci, cj + 1, ck)};
               int          yb[2] = {face_is_boundary(m, DIR_Y, ci, cj, ck),
                                     face_is_boundary(m, DIR_Y, ci, cj + 1, ck)};
               add_bpenalty2(A, b, cyz, yf, yb, g0);
            }
      }
   }

   /* Boundary face identity rows (u.n = 0) */
   for (HYPRE_Int gk = 0; gk < Nz; gk++)
      for (HYPRE_Int gj = 0; gj < Ny; gj++)
         for (HYPRE_Int gi = 0; gi < Nx; gi++)
            for (int dir = 0; dir < 3; dir++)
            {
               if (dir == DIR_X && (gj >= Ny - 1 || gk >= Nz - 1)) continue;
               if (dir == DIR_Y && (gi >= Nx - 1 || gk >= Nz - 1)) continue;
               if (dir == DIR_Z && (gi >= Nx - 1 || gj >= Ny - 1)) continue;
               if (!face_is_boundary(m, dir, gi, gj, gk)) continue;
               if (owner_rank(m, gi, gj, gk) != m->mypid)
                  continue; /* row owner sets identity */
               HYPRE_BigInt row = dof_face_gid(m, dir, gi, gj, gk);
               HYPRE_Real   one = 1.0, zero = 0.0;
               HYPRE_IJMatrixSetValues(A, 1, (HYPRE_Int[]){1}, &row, &row, &one);
               HYPRE_IJVectorSetValues(b, 1, &row, &zero);
            }

   /* Pin pressure at cell 0 (constant null space); set by the owner of cell 0 */
   if (owner_rank(m, 0, 0, 0) == m->mypid)
   {
      HYPRE_BigInt row = dof_cell_gid(m, 0, 0, 0);
      HYPRE_Real   one = 1.0, zero = 0.0;
      HYPRE_IJMatrixSetValues(A, 1, (HYPRE_Int[]){1}, &row, &row, &one);
      HYPRE_IJVectorSetValues(b, 1, &row, &zero);
   }

   HYPRE_IJMatrixAssemble(A);
   HYPRE_IJVectorAssemble(b);

   /* G/C/coords for the ADS F-relaxation: reuse the face-block builder's logic
    * by building them here (face/edge/node objects, unchanged by the pressure
    * block). We piggyback on BuildGradDivSystem's G,C,coords by a second call
    * would rebuild A too; instead build them inline. */
   HYPRE_IJMatrix G, C;
   HYPRE_IJVector coord[3];
   HYPRE_IJMatrixCreate(comm, m->edge_ilower, m->edge_iupper, m->node_ilower,
                        m->node_iupper, &G);
   HYPRE_IJMatrixSetObjectType(G, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(G);
   HYPRE_IJMatrixCreate(comm, m->face_ilower, m->face_iupper, m->edge_ilower,
                        m->edge_iupper, &C);
   HYPRE_IJMatrixSetObjectType(C, HYPRE_PARCSR);
   HYPREDRV_IJ_MATRIX_INIT_HOST(C);
   for (int d = 0; d < 3; d++)
   {
      HYPRE_IJVectorCreate(comm, m->node_ilower, m->node_iupper, &coord[d]);
      HYPRE_IJVectorSetObjectType(coord[d], HYPRE_PARCSR);
      HYPREDRV_IJ_VECTOR_INIT_HOST(coord[d]);
   }

   for (HYPRE_Int gk = 0; gk < Nz; gk++)
      for (HYPRE_Int gj = 0; gj < Ny; gj++)
         for (HYPRE_Int gi = 0; gi < Nx; gi++)
         {
            /* parallel: faces/edges/nodes anchored at (gi,gj,gk) are all owned by this
             * rank iff it owns the anchor node; set only owned C/G/coord rows. */
            if (owner_rank(m, gi, gj, gk) != m->mypid) continue;
            for (int dir = 0; dir < 3; dir++) /* discrete curl C rows */
            {
               if (dir == DIR_X && (gj >= Ny - 1 || gk >= Nz - 1)) continue;
               if (dir == DIR_Y && (gi >= Nx - 1 || gk >= Nz - 1)) continue;
               if (dir == DIR_Z && (gi >= Nx - 1 || gj >= Ny - 1)) continue;
               HYPRE_BigInt row = face_gid(m, dir, gi, gj, gk);
               HYPRE_BigInt ec[4];
               HYPRE_Real   es[4];
               if (dir == DIR_X)
               {
                  ec[0] = edge_gid(m, DIR_Y, gi, gj, gk);
                  es[0] = 1.0;
                  ec[1] = edge_gid(m, DIR_Z, gi, gj + 1, gk);
                  es[1] = 1.0;
                  ec[2] = edge_gid(m, DIR_Y, gi, gj, gk + 1);
                  es[2] = -1.0;
                  ec[3] = edge_gid(m, DIR_Z, gi, gj, gk);
                  es[3] = -1.0;
               }
               else if (dir == DIR_Y)
               {
                  ec[0] = edge_gid(m, DIR_Z, gi, gj, gk);
                  es[0] = 1.0;
                  ec[1] = edge_gid(m, DIR_X, gi, gj, gk + 1);
                  es[1] = 1.0;
                  ec[2] = edge_gid(m, DIR_Z, gi + 1, gj, gk);
                  es[2] = -1.0;
                  ec[3] = edge_gid(m, DIR_X, gi, gj, gk);
                  es[3] = -1.0;
               }
               else
               {
                  ec[0] = edge_gid(m, DIR_X, gi, gj, gk);
                  es[0] = 1.0;
                  ec[1] = edge_gid(m, DIR_Y, gi + 1, gj, gk);
                  es[1] = 1.0;
                  ec[2] = edge_gid(m, DIR_X, gi, gj + 1, gk);
                  es[2] = -1.0;
                  ec[3] = edge_gid(m, DIR_Y, gi, gj, gk);
                  es[3] = -1.0;
               }
               HYPRE_IJMatrixSetValues(C, 1, (HYPRE_Int[]){4}, &row, ec, es);
            }
            for (int dir = 0; dir < 3; dir++) /* discrete gradient G rows */
            {
               if (dir == DIR_X && gi >= Nx - 1) continue;
               if (dir == DIR_Y && gj >= Ny - 1) continue;
               if (dir == DIR_Z && gk >= Nz - 1) continue;
               HYPRE_BigInt row   = edge_gid(m, dir, gi, gj, gk);
               HYPRE_BigInt up[3] = {gi, gj, gk};
               up[dir] += 1;
               HYPRE_BigInt gc[2] = {node_gid(m, gi, gj, gk),
                                     node_gid(m, up[0], up[1], up[2])};
               HYPRE_Real   gv[2] = {-1.0, 1.0};
               HYPRE_IJMatrixSetValues(G, 1, (HYPRE_Int[]){2}, &row, gc, gv);
            }
            HYPRE_BigInt nid  = node_gid(m, gi, gj, gk);
            HYPRE_Real   v[3] = {gi * m->h[0], gj * m->h[1], gk * m->h[2]};
            for (int d = 0; d < 3; d++)
            {
               HYPRE_IJVectorSetValues(coord[d], 1, &nid, &v[d]);
            }
         }
   HYPRE_IJMatrixAssemble(G);
   HYPRE_IJMatrixAssemble(C);
   for (int d = 0; d < 3; d++)
   {
      HYPRE_IJVectorAssemble(coord[d]);
      coord_ptr[d] = coord[d];
   }

   /* dofmap (LOCAL, per the interleaved [faces|cells] ownership): SetDofmap takes the
    * local row count. The rank's owned dofs are its faces (first) then its cells. */
   HYPRE_Int nloc   = m->num_faces_local + m->num_cells_local;
   int      *dofmap = (int *)malloc((size_t)nloc * sizeof(int));
   for (HYPRE_Int i = 0; i < m->num_faces_local; i++) dofmap[i] = 0;    /* velocity */
   for (HYPRE_Int i = m->num_faces_local; i < nloc; i++) dofmap[i] = 1; /* pressure */

   *A_ptr      = A;
   *b_ptr      = b;
   *G_ptr      = G;
   *C_ptr      = C;
   *dofmap_ptr = dofmap;
   *ndof_ptr   = nloc; /* local row count for SetDofmap */
#undef CELL_GID
   return 0;
}

/*--------------------------------------------------------------------------
 * VTK output: reconstruct the cell-centered vector field and magnitude.
 * Each rank writes its cell block after exchanging the required interface data.
 *--------------------------------------------------------------------------*/
static int
WriteGradDivVTK(const GradDivMesh *m, const char *base, const HYPRE_Complex *sol_local)
{
   const HYPRE_Int comp_counts[3] = {
      face_count(m, 0, m->coords[0], m->coords[1], m->coords[2]),
      face_count(m, 1, m->coords[0], m->coords[1], m->coords[2]),
      face_count(m, 2, m->coords[0], m->coords[1], m->coords[2]),
   };
   const HYPRE_Real comp_scale[3] = {
      m->h[1] * m->h[2],
      m->h[2] * m->h[0],
      m->h[0] * m->h[1],
   };
   return WriteStaggeredVectorVTK(m->cart_comm, (int)m->mypid, m->nprocs, m->gdims,
                                  m->coords, m->rank_coords, m->pstarts, m->h, base,
                                  sol_local, comp_counts, comp_scale, 1);
}

/*--------------------------------------------------------------------------
 * main
 *--------------------------------------------------------------------------*/
int
main(int argc, char *argv[])
{
   MPI_Comm       comm = MPI_COMM_WORLD;
   int            myid, num_procs;
   GradDivParams  params;
   GradDivMesh   *mesh = NULL;
   HYPREDRV_t     hypredrv;
   HYPRE_IJMatrix A, G, C;
   HYPRE_IJVector b, coord[3];
   HYPRE_Real    *xref = NULL;

   int output_failed = 0;
   MPI_Init(&argc, &argv);
   MPI_Comm_rank(comm, &myid);
   MPI_Comm_size(comm, &num_procs);

   int parse = ParseArguments(argc, argv, &params, myid, num_procs);
   if (parse)
   {
      MPI_Finalize();
      return (parse == 2) ? 0 : 1;
   }

   HYPREDRV_SAFE_CALL(HYPREDRV_Initialize());
#if defined(HYPRE_RELEASE_NUMBER) && HYPRE_RELEASE_NUMBER >= 22900
   /* This driver calls hypre directly: initialize the hypre it links, which
    * is a separate instance from hypredrive's when hypre is a static library. */
   HYPRE_Initialize();
#endif

   /* Register an "ads" preconditioner preset for the default (no-YAML) path. */
   HYPREDRV_SAFE_CALL(
      HYPREDRV_PreconPresetRegister("ads", "ads", "ADS preconditioner defaults"));

   if (!myid && (params.verbose & 0x1))
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_PrintLibInfo(comm, 1));
   }

   HYPREDRV_SAFE_CALL(HYPREDRV_Create(comm, &hypredrv));
   HYPREDRV_SAFE_CALL(HYPREDRV_SetLibraryMode(hypredrv));

   /* The ADS preset cannot precondition the Stokes saddle system */
   const char *config = params.yaml_file ? params.yaml_file
                                         : (params.stokes ? default_config_stokes : NULL);
   if (config)
   {
      HYPRE_Int n_print       = (params.verbose >= 1) ? 2 : 0;
      HYPRE_Int hypredrv_argc = 1 + params.hypredrv_argc + n_print;
      char     *hypredrv_argv[hypredrv_argc];
      hypredrv_argv[0] = (char *)config;
      for (HYPRE_Int k = 0; k < params.hypredrv_argc; k++)
      {
         hypredrv_argv[k + 1] = params.hypredrv_argv[k];
      }
      if (n_print)
      {
         /* Print the parsed YAML (with any -a/--args overrides applied). */
         hypredrv_argv[1 + params.hypredrv_argc] = "--general:print_config_params";
         hypredrv_argv[2 + params.hypredrv_argc] = "1";
      }
      HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsParse(hypredrv_argc, hypredrv_argv, hypredrv));
   }
   else
   {
      HYPREDRV_SAFE_CALL(
         HYPREDRV_InputArgsSetSolverPreset(hypredrv, params.solver_preset));
      HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsSetPreconPreset(hypredrv, "ads"));
   }
   /* Name the object after parsing (input parsing re-initializes the stats). */
   if (params.name)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_ObjectSetName(hypredrv, params.name));
   }

   CreateMesh(comm, &params, &mesh);

   if (!myid && (params.verbose & 0x1))
   {
      printf("\nDefinite grad-div (grad-div + mass), RT0 face elements + ADS\n");
      printf("  grid (nodes) : %d x %d x %d\n", (int)params.N[0], (int)params.N[1],
             (int)params.N[2]);
      printf("  procs        : %d x %d x %d\n", (int)params.P[0], (int)params.P[1],
             (int)params.P[2]);
      printf("  global faces : %lld\n", (long long)mesh->num_faces_global);
      printf("  frequency    : kappa = %g * pi\n", (double)params.freq);
      printf("  coefficients : alpha = %g, beta = %g\n\n", (double)params.alpha,
             (double)params.beta);
   }

   int         *dofmap = NULL;
   HYPRE_BigInt ndof   = 0;
   /* Picard (frozen-convection) state: w = previous-iterate velocity face DOFs. */
   HYPRE_Real *wface = NULL;
   if (params.stokes && params.re > 0.0)
   {
      params.nu = 1.0 / params.re; /* viscosity from Reynolds */
      wface = (HYPRE_Real *)calloc((size_t)mesh->num_faces_global, sizeof(HYPRE_Real));
   }
   /* Constant AL scaled-mass PCD Schur operators (stokes): S^-1 ~ (nu+gamma) Mp^-1, P0
    * mass diagonal (Mp = V per cell); apply_order 0, Ap=Mp -> (nu+gamma) Mp^-1 exactly.
    * Interpolation-independent (unlike AMG/spdirect on the Galerkin RAP). Built once. */
   HYPRE_IJMatrix Mp_ij = NULL, Fpal_ij = NULL;
   if (params.stokes)
   {
      /* The PCD operators live on the PRESSURE (cell) C-points, which MGR extracts in the
       * per-rank cell partition (cell_gid: [cell_ilower, cell_iupper]). Build them over
       * that partition so they align with the coarse grid in parallel. */
      HYPRE_BigInt clo = mesh->cell_ilower, chi = mesh->cell_iupper;
      HYPRE_Real   Vc = (params.L[0] / (params.N[0] - 1)) *
                      (params.L[1] / (params.N[1] - 1)) *
                      (params.L[2] / (params.N[2] - 1));
      HYPRE_Real scale = params.nu + params.alpha; /* (nu + gamma) */
      HYPRE_IJMatrixCreate(comm, clo, chi, clo, chi, &Mp_ij);
      HYPRE_IJMatrixSetObjectType(Mp_ij, HYPRE_PARCSR);
      HYPREDRV_IJ_MATRIX_INIT_HOST(Mp_ij);
      HYPRE_IJMatrixCreate(comm, clo, chi, clo, chi, &Fpal_ij);
      HYPRE_IJMatrixSetObjectType(Fpal_ij, HYPRE_PARCSR);
      HYPREDRV_IJ_MATRIX_INIT_HOST(Fpal_ij);
      for (HYPRE_BigInt i = clo; i <= chi; i++)
      {
         HYPRE_Int  one = 1;
         HYPRE_Real mv = Vc, fv = scale * Vc;
         HYPRE_IJMatrixSetValues(Mp_ij, 1, &one, &i, &i, &mv);
         HYPRE_IJMatrixSetValues(Fpal_ij, 1, &one, &i, &i, &fv);
      }
      HYPRE_IJMatrixAssemble(Mp_ij);
      HYPRE_IJMatrixAssemble(Fpal_ij);
   }

   /* Picard (frozen-convection) iterations: pit=0 is Stokes (w=NULL), later iters use the
    * previous velocity in wface. Non-stokes / no-convection runs once (repeating the
    * solve params.nsolve times when -ns is specified). A/b/G/C/coord are rebuilt each
    * Picard iter (convection depends on w); PCD operators are constant. */
   int npic =
      (params.stokes && params.re > 0.0) ? (params.npicard > 1 ? params.npicard : 2) : 1;
   int        nsolve_per_pic = (params.stokes && params.re > 0.0) ? 1 : params.nsolve;
   HYPRE_Real beta0 = params.beta; /* initial pseudo-transient mass coefficient */
   double     t_asm = 0.0, t_solve = 0.0, t_setup = 0.0; /* coarse timing */
   for (int pit = 0; pit < npic; pit++)
   {
      if (params.stokes)
      {
         /* Pseudo-transient continuation: ramp the artificial-time mass term beta down
          * (beta_k = beta0 * ptc^k) — strong stabilization early, → steady as ptc^k → 0.
          */
         if (params.ptc > 0.0)
         {
            params.beta = beta0 * pow(params.ptc, (double)pit);
            if (params.beta < 1.0e-8) params.beta = 0.0;
         }
         if (pit > 0)
         {
            HYPRE_IJMatrixDestroy(A);
            HYPRE_IJMatrixDestroy(G);
            HYPRE_IJMatrixDestroy(C);
            HYPRE_IJVectorDestroy(b);
            HYPRE_IJVectorDestroy(coord[0]);
            HYPRE_IJVectorDestroy(coord[1]);
            HYPRE_IJVectorDestroy(coord[2]);
            free(dofmap);
            dofmap = NULL;
         }
         double ta0 = MPI_Wtime();
         if (BuildStokesSystem(mesh, &params, comm, &A, &b, &G, &C, coord, &dofmap, &ndof,
                               (pit == 0) ? NULL : wface))
         {
            MPI_Finalize();
            return 1;
         }
         t_asm += MPI_Wtime() - ta0;
      }
      else
      {
         BuildGradDivSystem(mesh, &params, comm, &A, &b, &G, &C, coord, &xref);
      }

      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetMatrix(hypredrv, (HYPRE_Matrix)A));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetRHS(hypredrv, (HYPRE_Vector)b));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetInitialGuess(hypredrv, NULL));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetPrecMatrix(hypredrv, NULL));
      if (params.stokes)
      {
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetDofmap(hypredrv, (int)ndof, dofmap));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
            hypredrv, HYPREDRV_AUX_MAT_PCD_FP, (HYPRE_Matrix)Fpal_ij));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
            hypredrv, HYPREDRV_AUX_MAT_PCD_AP, (HYPRE_Matrix)Mp_ij));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
            hypredrv, HYPREDRV_AUX_MAT_PCD_MP, (HYPRE_Matrix)Mp_ij));
      }
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT, (HYPRE_Matrix)G));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_DISCRETE_CURL, (HYPRE_Matrix)C));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxVector(
         hypredrv, HYPREDRV_AUX_VEC_COORD_X, (HYPRE_Vector)coord[0]));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxVector(
         hypredrv, HYPREDRV_AUX_VEC_COORD_Y, (HYPRE_Vector)coord[1]));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxVector(
         hypredrv, HYPREDRV_AUX_VEC_COORD_Z, (HYPRE_Vector)coord[2]));

      for (int isolve = 0; isolve < nsolve_per_pic; isolve++)
      {
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemResetInitialGuess(hypredrv));
         double ts0 = MPI_Wtime();
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverCreate(hypredrv));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverSetup(hypredrv));
         double ts1 = MPI_Wtime();
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverApply(hypredrv));
         t_solve += MPI_Wtime() - ts0;
         t_setup += ts1 - ts0;

         /* Report a solve that stopped short of its tolerance; the statistics
            table alone does not distinguish it from a converged one. */
         int converged = 0;
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverGetConverged(hypredrv, &converged));
         if (!converged && !myid)
         {
            printf("Warning: linear solve %d did not converge\n",
                   pit * nsolve_per_pic + isolve + 1);
         }
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverDestroy(hypredrv));
      }

      /* Update the frozen velocity from this solve (faces are dofs [0, Nf)) and report
       * the Picard (nonlinear) change ||w_new - w_old|| to confirm convergence. */
      if (wface)
      {
         HYPRE_BigInt   sol_length = (HYPRE_BigInt)ndof;
         HYPRE_Complex *sol        = malloc((size_t)(ndof > 0 ? ndof : 1) * sizeof(*sol));
         if (!sol) MPI_Abort(comm, 1);
         HYPREDRV_SAFE_CALL(
            HYPREDRV_LinearSystemCopySolutionValues(hypredrv, sol_length, sol));
         HYPRE_Real dw = 0.0, wn = 0.0;
         HYPRE_Real th = (params.relax > 0.0 && params.relax <= 1.0) ? params.relax : 1.0;
         /* sol holds this rank's owned dofs in [faces_local | cells_local] order; local
          * face i maps to the global face array slot rank_face_lower[myid]+i. */
         HYPRE_BigInt foff = mesh->rank_face_lower[myid];
         for (HYPRE_Int i = 0; i < mesh->num_faces_local; i++)
         {
            HYPRE_Real   s  = (HYPRE_Real)sol[i];
            HYPRE_BigInt g  = foff + i;
            HYPRE_Real   nw = th * s + (1.0 - th) * wface[g]; /* under-relaxation */
            dw += (nw - wface[g]) * (nw - wface[g]);
            wn += nw * nw;
            wface[g] = nw;
         }
         free(sol);
         /* Gather the full face solution onto every rank: the upwind/penalty face loops
          * read neighbor face DOFs across rank boundaries (frozen-coefficient Picard). */
         if (num_procs > 1)
         {
            int *rc = (int *)malloc((size_t)num_procs * sizeof(int));
            int *dp = (int *)malloc((size_t)num_procs * sizeof(int));
            for (int r = 0; r < num_procs; r++)
            {
               rc[r] = (int)(mesh->rank_face_lower[r + 1] - mesh->rank_face_lower[r]);
               dp[r] = (int)mesh->rank_face_lower[r];
            }
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, wface, rc, dp,
                           HYPRE_MPI_REAL, comm);
            MPI_Allreduce(MPI_IN_PLACE, &dw, 1, HYPRE_MPI_REAL, MPI_SUM, comm);
            MPI_Allreduce(MPI_IN_PLACE, &wn, 1, HYPRE_MPI_REAL, MPI_SUM, comm);
            free(rc);
            free(dp);
         }
         if (!myid && (params.verbose & 0x1))
            printf("[picard %d] ||dw||/||w|| = %.3e\n", pit,
                   (double)((wn > 0) ? sqrt(dw / wn) : sqrt(dw)));
      }
   }

   if (!myid && getenv("GRADDIV_TIMING"))
      printf("[timing] assembly = %.2f s, solve = %.2f s (setup = %.2f, apply = %.2f) "
             "summed over Picard iters\n",
             t_asm, t_solve, t_setup, t_solve - t_setup);
   if (!myid && (params.verbose & 0x1)) HYPREDRV_SAFE_CALL(HYPREDRV_StatsPrint(hypredrv));

   /* RT0-NS solution diagnostics: reconstruct cell-center velocities from the converged
    * face DOFs (wface) and report kinetic energy + max speed (sanity: lid-driven flow has
    * KE = O(1) and max|U| ~ lid speed 1, no spurious blow-up). */
   if (params.stokes && wface)
   {
      const HYPRE_Int  Nx = mesh->gdims[0], Ny = mesh->gdims[1], Nz = mesh->gdims[2];
      const HYPRE_Real Vc    = mesh->h[0] * mesh->h[1] * mesh->h[2];
      const HYPRE_Real cc[3] = {0.5 * mesh->h[0], 0.5 * mesh->h[1], 0.5 * mesh->h[2]};
      HYPRE_Real       ke = 0.0, umax = 0.0;
      for (HYPRE_Int ck = 0; ck < Nz - 1; ck++)
         for (HYPRE_Int cj = 0; cj < Ny - 1; cj++)
            for (HYPRE_Int ci = 0; ci < Nx - 1; ci++)
            {
               HYPRE_Real U[3] = {0, 0, 0};
               for (int a = 0; a < 6; a++)
               {
                  HYPRE_BigInt fg = face_gid(mesh, face_dir6[a], ci + face_off6[a][0],
                                             cj + face_off6[a][1], ck + face_off6[a][2]);
                  HYPRE_Real   v[3], dv;
                  rt0_basis(a, cc[0], cc[1], cc[2], mesh->h, v, &dv);
                  U[0] += wface[fg] * v[0];
                  U[1] += wface[fg] * v[1];
                  U[2] += wface[fg] * v[2];
               }
               HYPRE_Real u2 = U[0] * U[0] + U[1] * U[1] + U[2] * U[2];
               ke += 0.5 * u2 * Vc;
               if (sqrt(u2) > umax) umax = sqrt(u2);
            }
      if (!myid)
         printf("\nRT0-NS solution: kinetic energy = %.6e, max|U| = %.4f (lid speed 1)\n",
                (double)ke, (double)umax);
   }

   if (!params.stokes)
   {
      /* Copy into host storage for error reporting and visualization. */
      HYPRE_BigInt sol_length = 0;
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemGetSolutionLength(hypredrv, &sol_length));
      HYPRE_Complex *sol =
         malloc((size_t)(sol_length > 0 ? sol_length : 1) * sizeof(*sol));
      if (!sol) MPI_Abort(comm, 1);
      HYPREDRV_SAFE_CALL(
         HYPREDRV_LinearSystemCopySolutionValues(hypredrv, sol_length, sol));

      HYPRE_Real loc[2] = {0.0, 0.0}, glob[2] = {0.0, 0.0};
      for (HYPRE_Int i = 0; i < mesh->num_faces_local; i++)
      {
         HYPRE_Real d = (HYPRE_Real)sol[i] - xref[i];
         loc[0] += d * d;
         loc[1] += xref[i] * xref[i];
      }
      MPI_Allreduce(loc, glob, 2, HYPRE_MPI_REAL, MPI_SUM, comm);
      HYPRE_Real rel = (glob[1] > 0.0) ? sqrt(glob[0] / glob[1]) : sqrt(glob[0]);
      if (!myid)
         printf("\nDiscretization error (relative l2 over face DOFs): %.6e\n",
                (double)rel);

      if (params.vtk_file)
      {
         output_failed = WriteGradDivVTK(mesh, params.vtk_file, sol);
         if (!output_failed && !myid)
            printf("Wrote VTK solution to %s%s\n", params.vtk_file,
                   num_procs > 1 ? ".pvti" : ".vti");
      }
      free(sol);
   }

   HYPRE_IJMatrixDestroy(A);
   HYPRE_IJMatrixDestroy(G);
   HYPRE_IJMatrixDestroy(C);
   HYPRE_IJVectorDestroy(b);
   HYPRE_IJVectorDestroy(coord[0]);
   HYPRE_IJVectorDestroy(coord[1]);
   HYPRE_IJVectorDestroy(coord[2]);
   free(xref);
   free(dofmap);
   free(wface);
   if (Mp_ij) HYPRE_IJMatrixDestroy(Mp_ij);
   if (Fpal_ij) HYPRE_IJMatrixDestroy(Fpal_ij);
   DestroyMesh(&mesh);

   HYPREDRV_SAFE_CALL(HYPREDRV_Destroy(&hypredrv));
   HYPREDRV_SAFE_CALL(HYPREDRV_Finalize());
#if defined(HYPRE_RELEASE_NUMBER) && HYPRE_RELEASE_NUMBER >= 22900
   HYPRE_Finalize(); /* no-op when hypredrive shares this hypre */
#endif
   MPI_Finalize();
   return output_failed;
}
