/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../common/example_mpi.h"
#include "HYPREDRV.h"
#include "HYPREDRV_utils.h"
#if defined(HYPRE_USING_GPU) &&                                          \
   !(defined(HYPRE_RELEASE_NUMBER) &&                                    \
     (HYPRE_RELEASE_NUMBER > 23200 ||                                    \
      (HYPRE_RELEASE_NUMBER == 23200 && defined(HYPRE_DEVELOP_NUMBER) && \
       HYPRE_DEVELOP_NUMBER >= 24)))
#include "_hypre_parcsr_mv.h"
#endif

/* HYPREDRV_HYPRE_RELEASE_NUMBER is provided by the internal hypredrive headers
   only; examples see hypre's own HYPRE_RELEASE_NUMBER through HYPREDRV.h */
#ifndef HYPREDRV_HYPRE_RELEASE_NUMBER
#ifdef HYPRE_RELEASE_NUMBER
#define HYPREDRV_HYPRE_RELEASE_NUMBER HYPRE_RELEASE_NUMBER
#else
#define HYPREDRV_HYPRE_RELEASE_NUMBER 0
#endif
#endif

#if defined(HYPRE_RELEASE_NUMBER) && HYPRE_RELEASE_NUMBER >= 21900
#define HYPREDRV_IJ_MATRIX_INIT_HOST(mat) \
   HYPRE_IJMatrixInitialize_v2((mat), HYPRE_MEMORY_HOST)
#define HYPREDRV_IJ_VECTOR_INIT_HOST(vec) \
   HYPRE_IJVectorInitialize_v2((vec), HYPRE_MEMORY_HOST)
#else
#define HYPREDRV_IJ_MATRIX_INIT_HOST(mat) HYPRE_IJMatrixInitialize((mat))
#define HYPREDRV_IJ_VECTOR_INIT_HOST(vec) HYPRE_IJVectorInitialize((vec))
#endif

#include "rt0_hdiv.h" /* RT0/H(div)+P0 third discretization (disc==2, dim==3) */

/*==========================================================================
 *   2D Lid Driven Cavity (Q1-Q1 Stabilized) Example Driver
 *==========================================================================
 *
 *   Geometry and Axes:
 *   ------------------
 *
 *        y=L  +-------lid (u=1)-------+
 *             |                       |
 *             |                       |
 *             |                       |
 *        wall |         Domain        | wall
 *       (u=0) |       [0,L]x[0,L]     | (u=0)
 *             |                       |          P[1]
 *             |                       |          ^
 *             |                       |          |
 *             |                       |          |
 *        y=0  +---------wall----------+          +-----> P[0]
 *            x=0                     x=L    Grid Partitioning
 *
 *   Physics (Unsteady Incompressible Navier-Stokes):
 *   ------------------------------------------------
 *
 *     du/dt + (U . grad) U - ν * lap(U) + grad(p) = 0   (momentum)
 *     div(U) = 0                                        (continuity)
 *
 *   where:
 *     U = (u, v)  velocity vector
 *     p           pressure (normalized by density)
 *     Re          Reynolds number
 *     ν = 1/Re    kinematic viscosity
 *
 *   Boundary Conditions:
 *   --------------------
 *   - Lid (y = L, excluding corners): u = 1, v = 0
 *       Classic:     u = 1 (discontinuous at corners)
 *       Regularized: u = [1 - (2x/L - 1)^16]^2 (smooth, zero at corners)
 *   - Walls (x = 0, x = L, y = 0, and corners): u = 0, v = 0 (no-slip)
 *   - Pressure: Fixed at one node (e.g., bottom-left corner, p = 0)
 *
 *   Discretization:
 *   ---------------
 *   - Spatial:  Q1-Q1 finite elements (bilinear velocity and pressure)
 *   - Temporal: Backward Euler (implicit, first-order)
 *   - Stabilization: SUPG (momentum) + PSPG (pressure)
 *   - Nonlinear: Newton iteration with analytical Jacobian
 *==========================================================================*/

/*--------------------------------------------------------------------------
 * Default linear solver configuration (FGMRES+AMG+ILU)
 *--------------------------------------------------------------------------*/
static const char *default_config = "solver:\n"
                                    "  fgmres:\n"
                                    "    krylov_dim: 100\n"
                                    "    max_iter: 300\n"
                                    "    print_level: 0\n"
                                    "    relative_tol: 1.0e-6\n"
                                    " preconditioner:\n"
                                    "  amg:\n"
                                    "    print_level: 0\n"
                                    "    coarsening:\n"
                                    "      strong_th: 0.6\n"
                                    "      num_functions: 3\n"
                                    "    smoother:\n"
                                    "      type: ilu\n"
                                    "      num_levels: 5\n"
                                    "      num_sweeps: 1\n"
                                    "      ilu:\n"
                                    "        type: bj-ilut\n"
                                    "        fill_level: 0\n"
                                    "        droptol: 1e-2\n";

static const char *default_config_3d = "solver:\n"
                                       "  fgmres:\n"
                                       "    krylov_dim: 100\n"
                                       "    max_iter: 300\n"
                                       "    print_level: 0\n"
                                       "    relative_tol: 1.0e-6\n"
                                       "preconditioner:\n"
                                       "  amg:\n"
                                       "    print_level: 0\n"
                                       "    coarsening:\n"
                                       "      strong_th: 0.6\n"
                                       "      num_functions: 4\n"
                                       "    smoother:\n"
                                       "      type: ilu\n"
                                       "      num_levels: 5\n"
                                       "      num_sweeps: 1\n"
                                       "      ilu:\n"
                                       "        type: bj-ilut\n"
                                       "        fill_level: 0\n"
                                       "        droptol: 1e-2\n";

/*--------------------------------------------------------------------------
 * Default linear solver configuration for the Q2-Q1 discretization:
 * two-level MGR with the velocities as F points and the pressure as C point
 *--------------------------------------------------------------------------*/
static const char *default_config_q2q1 = "solver:\n"
                                         "  fgmres:\n"
                                         "    krylov_dim: 100\n"
                                         "    max_iter: 300\n"
                                         "    print_level: 0\n"
                                         "    relative_tol: 1.0e-6\n"
                                         "preconditioner:\n"
                                         "  mgr:\n"
                                         "    max_iter: 1\n"
                                         "    tolerance: 0.0\n"
                                         "    print_level: 0\n"
                                         "    level:\n"
                                         "      0:\n"
                                         "        f_dofs: [0, 1]\n"
                                         "        f_relaxation:\n"
                                         "          amg:\n"
                                         "            max_iter: 1\n"
                                         "            tolerance: 0.0\n"
#ifdef HYPRE_USING_GPU
                                         "          reuse: always\n"
#endif
                                         "        g_relaxation: none\n"
                                         "        restriction_type: injection\n"
                                         "        prolongation_type: blk-absrowsum\n"
                                         "        coarse_level_type: rap\n"
                                         "    coarsest_level:\n"
                                         "      amg:\n"
                                         "        max_iter: 1\n"
                                         "        tolerance: 0.0\n"
#ifdef HYPRE_USING_GPU
                                         "      reuse: always\n"
#endif
   ;

static const char *default_config_q2q1_3d = "solver:\n"
                                            "  fgmres:\n"
                                            "    krylov_dim: 100\n"
                                            "    max_iter: 300\n"
                                            "    print_level: 0\n"
                                            "    relative_tol: 1.0e-6\n"
                                            "preconditioner:\n"
                                            "  mgr:\n"
                                            "    max_iter: 1\n"
                                            "    tolerance: 0.0\n"
                                            "    print_level: 0\n"
                                            "    level:\n"
                                            "      0:\n"
                                            "        f_dofs: [0, 1, 2]\n"
                                            "        f_relaxation:\n"
                                            "          amg:\n"
                                            "            max_iter: 1\n"
                                            "            tolerance: 0.0\n"
#ifdef HYPRE_USING_GPU
                                            "          reuse: always\n"
#endif
                                            "        g_relaxation: none\n"
                                            "        restriction_type: injection\n"
                                            "        prolongation_type: blk-absrowsum\n"
                                            "        coarse_level_type: rap\n"
                                            "    coarsest_level:\n"
                                            "      amg:\n"
                                            "        max_iter: 1\n"
                                            "        tolerance: 0.0\n"
#ifdef HYPRE_USING_GPU
                                            "      reuse: always\n"
#endif
   ;

/*--------------------------------------------------------------------------
 * Default config for RT0/H(div)+P0: two-level MGR with the velocity faces as
 * F points (native ADS relaxation) and the P0 pressure as C point (AL scaled-
 * mass PCD Schur). dof labels: 0 = velocity (faces), 1 = pressure (cells).
 *--------------------------------------------------------------------------*/
static const char *default_config_rt0 = "linear_system:\n"
                                        "  dof_labels:\n"
                                        "    u: 0\n"
                                        "    p: 1\n"
                                        "solver:\n"
                                        "  fgmres:\n"
                                        "    max_iter: 300\n"
                                        "    krylov_dim: 300\n"
                                        "    print_level: 0\n"
#ifdef HYPRE_SINGLE
                                        "    relative_tol: 1.0e-5\n"
#else
                                        "    relative_tol: 1.0e-8\n"
#endif
                                        "preconditioner:\n"
                                        "  mgr:\n"
                                        "    tolerance: 0.0\n"
                                        "    max_iter: 1\n"
                                        "    level:\n"
                                        "      0:\n"
                                        "        f_dofs: [u]\n"
                                        "        f_relaxation: ads\n"
                                        "        g_relaxation: none\n"
                                        "        restriction_type: injection\n"
                                        "        prolongation_type: blk-absrowsum\n"
                                        "        coarse_level_type: rap\n"
                                        "    coarsest_level:\n"
                                        "      pcd:\n"
                                        "        apply_order: 0\n"
                                        "        mass_inv_type: lumped\n"
                                        "        amg:\n"
                                        "          max_iter: 1\n";

/*--------------------------------------------------------------------------
 * Problem parameters struct
 *--------------------------------------------------------------------------*/
typedef struct
{
   HYPRE_Int  visualize;         /* Visualize displacement in VTK format */
   HYPRE_Int  verbose;           /* Verbosity level bitset */
   HYPRE_Real final_time;        /* Final simulation time */
   HYPRE_Int  nsteps;            /* Exact number of time steps (0 = use final_time) */
   HYPRE_Int  dim;               /* Spatial dimension: 2 (default) or 3 */
   HYPRE_Int  N[3];              /* Grid dimensions (nodes) */
   HYPRE_Int  P[3];              /* Processor grid dims */
   HYPRE_Real L[3];              /* Physical dimensions (Lx, Ly, Lz) */
   HYPRE_Int  max_rows_per_call; /* Max rows per IJ add/set call */
   HYPRE_Real Re;                /* Reynolds number */
   HYPRE_Real dt;                /* Time step */
   HYPRE_Real newton_tol;        /* Non-linear solver tolerance */
   HYPRE_Int  linesearch;        /* Backtracking line search (Newton globalization) */
   HYPRE_Int  adaptive_dt;       /* Adaptive time stepping flag */
   HYPRE_Real
      max_cfl; /* Cap subsequent steps at CFL times the minimum grid spacing (0=off) */
   HYPRE_Int regularize_bc;  /* Use regularized lid BC (smooth corners) */
   HYPRE_Int disc;           /* Discretization: 0=Q1-Q1 stabilized, 1=Q2-Q1 (Taylor-Hood),
                              * 2=RT0/H(div)+P0 (3D only, ADS+AL) */
   HYPRE_Int  use_pcd;       /* Build PCD pressure operators (Mp, Ap, Fp) */
   HYPRE_Int  pcd_supg;      /* Add SUPG to Fp (-1: unless 2D Q2-Q1) */
   HYPRE_Real al_gamma;      /* Augmented-Lagrangian grad-div coefficient (0=off) */
   char      *yaml_file;     /* YAML configuration file */
   HYPRE_Int  hypredrv_argc; /* Number of hypredrive override args (incl. -a) */
   char     **hypredrv_argv; /* Hypredrive override args, starting at -a */
} LidCavityParams;

/*--------------------------------------------------------------------------
 * Distributed Mesh struct (reused)
 *--------------------------------------------------------------------------*/
typedef struct
{
   MPI_Comm   cart_comm;
   HYPRE_Int  mypid;
   HYPRE_Int  dim; /* spatial dimension (2 or 3) */
   HYPRE_Int  gdims[3];
   HYPRE_Int  pdims[3];
   HYPRE_Int  coords[3];
   HYPRE_Int  nlocal[3];
   HYPRE_Int  nbrs[8];
   HYPRE_Real h[3];          /* h[0],h[1]=hx,hy; h[2]=min spacing (2D CFL).
                              * 3D stores hz in hz3 and the CFL min in h[2]. */
   HYPRE_Real    hz3;        /* z element size (3D only) */
   HYPRE_Int     local_size; /* local number of nodes */
   HYPRE_BigInt  ilower;     /* first local node gid (scalar) */
   HYPRE_BigInt  iupper;     /* last  local node gid (scalar) */
   HYPRE_BigInt  dof_ilower; /* first local row (in global numbering) */
   HYPRE_BigInt  dof_iupper; /* last  local row (in global numbering) */
   HYPRE_BigInt *pstarts[3];
   HYPRE_Real    gsizes[3];
} DistMesh2D;

/*--------------------------------------------------------------------------
 * Ghost Data struct
 *--------------------------------------------------------------------------*/
typedef struct
{
   HYPRE_Real *recv_bufs[8]; /* 0:L, 1:R, 2:B, 3:T, 4:BL, 5:TR, 6:TL, 7:BR */
   HYPRE_Real *send_bufs[8];
   int         counts[8];
   MPI_Request reqs[16];
} GhostData;

/*--------------------------------------------------------------------------
 * Prototypes
 *--------------------------------------------------------------------------*/
static inline HYPRE_BigInt grid2idx(const HYPRE_BigInt gcoords[2],
                                    const HYPRE_Int bcoords[2], const HYPRE_Int gdims[2],
                                    HYPRE_BigInt **pstarts);

int PrintUsage(void);
int CreateDistMesh2D(MPI_Comm, HYPRE_Real, HYPRE_Real, HYPRE_Int, HYPRE_Int, HYPRE_Int,
                     HYPRE_Int, DistMesh2D **);
int CreateDistMesh3D(MPI_Comm, HYPRE_Real, HYPRE_Real, HYPRE_Real, HYPRE_Int, HYPRE_Int,
                     HYPRE_Int, HYPRE_Int, HYPRE_Int, HYPRE_Int, DistMesh2D **);
int BuildNewtonSystem3D(HYPREDRV_t, DistMesh2D *, LidCavityParams *, HYPRE_Real *,
                        HYPRE_Real *, HYPRE_IJMatrix *, HYPRE_IJVector *, HYPRE_Real *);
int BuildNewtonSystemQ2Q13D(HYPREDRV_t, DistMesh2D *, LidCavityParams *, HYPRE_Real *,
                            HYPRE_Real *, HYPRE_IJMatrix *, HYPRE_IJVector *,
                            HYPRE_Real *);
int DestroyDistMesh2D(DistMesh2D **);
int CreateGhostData(DistMesh2D *, GhostData **);
int DestroyGhostData(GhostData **);
int ExchangeVectorGhosts(DistMesh2D *, const HYPRE_Real *, GhostData *);
int ParseArguments(int, char **, LidCavityParams *, int, int);
int BuildNewtonSystem(HYPREDRV_t, DistMesh2D *, LidCavityParams *, HYPRE_Real *,
                      HYPRE_Real *, HYPRE_IJMatrix *, HYPRE_IJVector *, HYPRE_Real *,
                      GhostData *, GhostData *);
double *ComputeDivergence(DistMesh2D *, LidCavityParams *, HYPRE_Real *, GhostData *);
int     WriteVTKsolutionVector(DistMesh2D *, LidCavityParams *, HYPRE_Real *, GhostData *,
                               int);
void    GetVTKBaseName(LidCavityParams *, char *, size_t);
void    GetVTKDataDir(LidCavityParams *, char *, size_t);
void    WritePVDCollection(LidCavityParams *, int, const double *, int);
void    UpdateTimeStep(LidCavityParams *, int, HYPRE_Real);

/*--------------------------------------------------------------------------
 * Print usage info
 *--------------------------------------------------------------------------*/
int
PrintUsage(void)
{
   printf("\n");
   printf("Usage: mpiexec -n <np> ./lidcavity [options]\n");
   printf("\n");
   printf("Options:\n");
   printf("  -i <file>         : YAML configuration file for solver settings (Opt.)\n");
   printf("  -a|--args ...     : Hypredrive YAML overrides, e.g. -a "
          "--solver:gmres:max_iter 100\n");
   printf(
      "                      (applies to -i file or built-in config; must come last)\n");
   printf(
      "  --dim <2|3>       : Default 2. In 3D supply three values for -n, -P and -L.\n");
   printf("                      Nodal 3D runs require one rank. Use -disc rt0 for "
          "parallel 3D.\n");
   printf("  -n <nx> <ny>      : Global grid dimensions in nodes (32 32)\n");
   printf("  -P <Px> <Py>      : Processor grid dimensions (1 1)\n");
   printf("  -L <Lx> <Ly>      : Physical dimensions (1 1)\n");
   printf("  -Re <val>         : Reynolds number (100.0)\n");
   printf("  -dt <val>         : Initial time step size (1)\n");
   printf("  -tf <val>         : Final simulation time (50)\n");
   printf("  -ntol <val>       : Non-linear solver tolerance (1.0e-6)\n");
   printf("  -adt              : Adapt subsequent time steps to the Newton iteration "
          "count\n");
   printf("  -cfl <val>        : Cap subsequent steps at CFL times the minimum grid "
          "spacing (0=off)\n");
   printf("  -reg              : Use regularized lid BC (smooth corners)\n");
   printf("  -disc <type>      : Discretization: q1q1 (stabilized, default), q2q1\n");
   printf("                      (Taylor-Hood) or rt0 (H(div) velocity, piecewise\n");
   printf("                      constant pressure; needs --dim 3, does not support\n");
   printf("                      -reg). With q2q1, -n gives the pressure\n");
   printf("                      grid; the velocity grid is (2*nx - 1) x (2*ny - 1),\n");
   printf("                      the pressure is not pinned, and its constant null\n");
   printf("                      space mode is projected out by hypredrive\n");
   printf(
      "  -al <gamma>       : Add grad-div stabilization and use scaled pressure mass\n");
   printf("                      (gamma >= 0; 0 turns it off)\n");
   printf("  -pcd              : Build PCD pressure operators (Mp, Ap, Fp) for\n");
   printf("                         MGR's 'pcd' coarsest-level solver. Fp uses\n");
   printf("                         SUPG (streamline diffusion) stabilization,\n");
   printf("                         except with 2D q2q1\n");
   printf("  -pcd-supg         : Like -pcd, with SUPG in Fp\n");
   printf("  -pcd-galerkin     : Like -pcd, with plain Galerkin Fp (no SUPG)\n");
   printf("  -ls               : Enable the Newton line search\n");
   printf("  -br <n>           : Batch rows for matrix assembly (128)\n");
   printf("  -vis <m>          : Q1-Q1 visualization mode bitset (0)\n");
   printf("                         Any nonzero value enables visualization\n");
   printf("                         Bit 0x2: ASCII format (default: binary)\n");
   printf("                         Bit 0x4: All timesteps (default: last only)\n");
   printf("                         Examples: 1=binary last, 4=binary all\n");
   printf("  -v|--verbose <n>  : Verbosity bitset (3)\n");
   printf("                         0x1: Library info and linear solver statistics\n");
   printf("                         0x2: System info\n");
   printf("                         0x4: Print linear system matrices\n");
   printf("  -h|--help         : Print this message\n");
   printf("\n");

   return 0;
}

/*--------------------------------------------------------------------------
 * Parse command line arguments
 *--------------------------------------------------------------------------*/
int
ParseArguments(int argc, char *argv[], LidCavityParams *params, int myid, int num_procs)
{
   /* Defaults */
   params->visualize  = 0;
   params->verbose    = 3;
   params->final_time = 50;
   params->nsteps     = 0;
   /* Pre-scan for --dim so -n/-P/-L know how many values to read. */
   params->dim = 2;
   for (int i = 1; i < argc; i++)
   {
      if (!strcmp(argv[i], "--dim") && i + 1 < argc)
      {
         params->dim = atoi(argv[i + 1]);
      }
   }
   if (params->dim != 2 && params->dim != 3)
   {
      if (!myid) printf("Error: --dim must be 2 or 3\n");
      return 1;
   }
   for (int i = 0; i < 3; i++)
   {
      params->N[i] = 32;
      params->P[i] = 1;
      params->L[i] = 1.0;
   }
   params->max_rows_per_call = 128;
   params->Re                = 100.0;
   params->dt                = 1.0;
   params->newton_tol        = 1.0e-6;
   params->linesearch        = 0;
   params->adaptive_dt       = 0;
   params->max_cfl           = 0.0; /* 0 means no limit */
   params->regularize_bc     = 0;
   params->disc              = 0;
   params->use_pcd           = 0;
   params->pcd_supg          = 0;
   params->al_gamma          = 0.0;
   params->yaml_file         = NULL;
   params->hypredrv_argc     = 0;
   params->hypredrv_argv     = NULL;

   for (int i = 1; i < argc; i++)
   {
      if (!strcmp(argv[i], "-i") || !strcmp(argv[i], "--input"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->yaml_file = argv[++i];
      }
      else if (!strcmp(argv[i], "--dim"))
      {
         /* already parsed in the pre-scan; consume the value */
         if (++i >= argc)
         {
            if (!myid) printf("Error: --dim requires a value\n");
            return 1;
         }
      }
      else if (!strcmp(argv[i], "-a") || !strcmp(argv[i], "--args"))
      {
         params->hypredrv_argc = argc - i;
         params->hypredrv_argv = argv + i;
         break;
      }
      else if (!strcmp(argv[i], "-n"))
      {
         if (i + params->dim >= argc)
         {
            if (!myid) printf("Error: -n requires %d values\n", (int)params->dim);
            return 1;
         }
         for (int j = 0; j < params->dim; j++)
         {
            params->N[j] = atoi(argv[++i]);
         }
      }
      else if (!strcmp(argv[i], "-P"))
      {
         if (i + params->dim >= argc)
         {
            if (!myid) printf("Error: -P requires %d values\n", (int)params->dim);
            return 1;
         }
         for (int j = 0; j < params->dim; j++)
         {
            params->P[j] = atoi(argv[++i]);
         }
      }
      else if (!strcmp(argv[i], "-L"))
      {
         if (i + params->dim >= argc)
         {
            if (!myid) printf("Error: -L requires %d values\n", (int)params->dim);
            return 1;
         }
         for (int j = 0; j < params->dim; j++)
         {
            params->L[j] = atof(argv[++i]);
         }
      }
      else if (!strcmp(argv[i], "-Re"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->Re = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-dt"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->dt = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-adt"))
      {
         params->adaptive_dt = 1;
      }
      else if (!strcmp(argv[i], "-cfl") || !strcmp(argv[i], "--max-cfl"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->max_cfl = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-reg") || !strcmp(argv[i], "--regularize"))
      {
         params->regularize_bc = 1;
      }
      else if (!strcmp(argv[i], "-disc") || !strcmp(argv[i], "--discretization"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         if (!strcmp(argv[++i], "q1q1"))
         {
            params->disc = 0;
         }
         else if (!strcmp(argv[i], "q2q1"))
         {
            params->disc = 1;
         }
         else if (!strcmp(argv[i], "rt0") || !strcmp(argv[i], "hdiv"))
         {
            params->disc = 2; /* RT0/H(div)+P0, 3D only (ADS+AL) */
         }
         else
         {
            if (!myid) printf("Error: unknown discretization '%s'\n", argv[i]);
            return 1;
         }
      }
      else if (!strcmp(argv[i], "-pcd") || !strcmp(argv[i], "--pcd"))
      {
         params->use_pcd  = 1;
         params->pcd_supg = -1; /* resolved below: -disc may still follow */
      }
      else if (!strcmp(argv[i], "-pcd-supg") || !strcmp(argv[i], "--pcd-supg"))
      {
         params->use_pcd  = 1;
         params->pcd_supg = 1;
      }
      else if (!strcmp(argv[i], "-pcd-galerkin") || !strcmp(argv[i], "--pcd-galerkin"))
      {
         params->use_pcd  = 1;
         params->pcd_supg = 0;
      }
      else if (!strcmp(argv[i], "-al") || !strcmp(argv[i], "--augmented-lagrangian"))
      {
         /* Augmented Lagrangian: add grad-div momentum stabilization with
          * coefficient gamma and use the scaled pressure-mass Schur solver. */
         char *end = NULL;
         if (++i < argc) params->al_gamma = strtod(argv[i], &end);
         if (!end || end == argv[i] || *end != '\0' || !(params->al_gamma >= 0.0))
         {
            if (!myid) printf("Error: -al requires a value gamma >= 0\n");
            return 1;
         }
         if (params->al_gamma > 0.0)
         {
            params->use_pcd  = 1;
            params->pcd_supg = 0;
         }
      }
      else if (!strcmp(argv[i], "-br") || !strcmp(argv[i], "--batch-rows"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->max_rows_per_call = atoi(argv[++i]);
      }
      else if (!strcmp(argv[i], "-tf") || !strcmp(argv[i], "--final-time"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->final_time = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-nsteps") || !strcmp(argv[i], "--num-steps"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->nsteps = atoi(argv[++i]);
         if (params->nsteps < 1)
         {
            if (!myid) printf("Error: -nsteps requires a value >= 1\n");
            return 1;
         }
      }
      else if (!strcmp(argv[i], "-ntol") || !strcmp(argv[i], "--newton-tol"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->newton_tol = atof(argv[++i]);
      }
      else if (!strcmp(argv[i], "-ls") || !strcmp(argv[i], "--line-search"))
      {
         params->linesearch = 1;
      }
      else if (!strcmp(argv[i], "-vis") || !strcmp(argv[i], "--visualize"))
      {
         if (i + 1 < argc && argv[i + 1][0] != '-')
         {
            params->visualize = atoi(argv[++i]);
         }
         else
         {
            /* No argument: default is 0 (disabled) */
            params->visualize = 0;
         }
      }
      else if (!strcmp(argv[i], "-v") || !strcmp(argv[i], "--verbose"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->verbose = atoi(argv[++i]);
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

   /* The Q2-Q1 momentum equations have no SUPG term. In 2D, Fp takes fewer linear
    * iterations without it too; coarse 3D grids still do better with it. */
   if (params->pcd_supg < 0) params->pcd_supg = (params->disc != 1 || params->dim == 3);

   /* Checks */
   if (params->max_rows_per_call < 1 || !(params->dt > 0.0) || !(params->Re > 0.0))
   {
      if (!myid) printf("Error: require -br >= 1, -dt > 0 and -Re > 0\n");
      return 1;
   }
   for (int d = 0; d < params->dim; d++)
   {
      if (params->P[d] < 1 || params->N[d] < 2 || !(params->L[d] > 0.0))
      {
         if (!myid)
            printf(
               "Error: -P entries must be >= 1, -n entries >= 2 and -L entries > 0\n");
         return 1;
      }
   }

   if (!GridMatchesCommSize(params->P, (int)params->dim, num_procs))
   {
      if (!myid)
         printf("Error: processor grid must match the number of MPI ranks (%d)\n",
                num_procs);
      return 1;
   }

   for (int d = 0; d < params->dim; d++)
   {
      char *name[] = {"First", "Second", "Third"};
      if (params->P[d] > params->N[d])
      {
         if (!myid)
         {
            printf("Error: %s grid dimension (N = %lld) must be larger than the "
                   "number of ranks (P = %lld)\n",
                   name[d], (long long)params->N[d], (long long)params->P[d]);
         }
         return 1;
      }
   }

   /* 3D nodal (Q1-Q1 / Q2-Q1): serial only (parallel ghost exchange not implemented).
    * RT0 (disc==2) has its own MPI-decomposed mesh and runs in parallel. */
   if (params->dim == 3 && params->disc != 2 && num_procs != 1)
   {
      if (!myid)
         printf("Error: --dim 3 nodal paths support serial runs only (np == 1); "
                "use -disc rt0 for parallel 3D\n");
      return 1;
   }

   /* RT0/H(div) discretization is 3D-only (native ADS is 3D). */
   if (params->disc == 2 && params->dim != 3)
   {
      if (!myid) printf("Error: -disc rt0 requires --dim 3\n");
      return 1;
   }
   if (params->disc == 2 && params->regularize_bc)
   {
      if (!myid) printf("Error: -reg is not supported with -disc rt0\n");
      return 1;
   }

   /* RT0 unknowns live on cells and faces. The last block of a direction has a
    * single node, hence no cells, when N / P == 1; two such directions leave a
    * rank without any unknown, which the solver setup does not support. */
   if (params->disc == 2)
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
               "Error: -disc rt0 needs N >= 2 P in all but one partitioned direction\n");
         return 1;
      }
   }

   return 0;
}

/*--------------------------------------------------------------------------
 * Compute global index from global grid coordinates
 *--------------------------------------------------------------------------*/
static inline HYPRE_BigInt
grid2idx(const HYPRE_BigInt gcoords[2], const HYPRE_Int bcoords[2],
         const HYPRE_Int gdims[2], HYPRE_BigInt **pstarts)
{
   /* Blocks are numbered in MPI Cartesian rank order (row-major, y fastest) so
    * that each rank's row range is ascending with rank, as required by hypre */
   return pstarts[0][bcoords[0]] * (HYPRE_BigInt)gdims[1] +
          pstarts[1][bcoords[1]] * (pstarts[0][bcoords[0] + 1] - pstarts[0][bcoords[0]]) +
          (gcoords[1] - pstarts[1][bcoords[1]]) *
             (pstarts[0][bcoords[0] + 1] - pstarts[0][bcoords[0]]) +
          (gcoords[0] - pstarts[0][bcoords[0]]);
}

/*--------------------------------------------------------------------------
 * Create mesh partition information (reused from Laplacian example)
 *--------------------------------------------------------------------------*/
int
CreateDistMesh2D(MPI_Comm comm, HYPRE_Real Lx, HYPRE_Real Ly, HYPRE_Int Nx, HYPRE_Int Ny,
                 HYPRE_Int Px, HYPRE_Int Py, DistMesh2D **mesh_ptr)
{
   DistMesh2D *mesh = (DistMesh2D *)malloc(sizeof(DistMesh2D));
   int         myid;

   mesh->gdims[0] = Nx;
   mesh->gdims[1] = Ny;
   mesh->pdims[0] = Px;
   mesh->pdims[1] = Py;
   mesh->h[0]     = Lx / (Nx - 1);
   mesh->h[1]     = Ly / (Ny - 1);
   mesh->h[2]     = (mesh->h[0] < mesh->h[1]) ? mesh->h[0] : mesh->h[1];

   /* Use int arrays for MPI calls to avoid type mismatch if HYPRE_Int != int */
   int mpi_dims[2]   = {(int)Px, (int)Py};
   int mpi_coords[2] = {0, 0};
   int mpi_nbrs[8]   = {0};

   /* IMPORTANT: keep cart ranks consistent with MPI_COMM_WORLD ranks.
    * Hypre/HYPREDRV objects in this example are built on MPI_COMM_WORLD, so if MPI
    * reorders ranks here (reorder=1), the global row partition can become inconsistent
    * with the communicator rank ordering and can trigger failures in ParCSR comm pkg. */
   MPI_Cart_create(comm, 2, mpi_dims, (int[]){0, 0}, 0, &(mesh->cart_comm));
   MPI_Comm_rank(mesh->cart_comm, &myid);
   MPI_Cart_coords(mesh->cart_comm, myid, 2, mpi_coords);

   /* Copy to HYPRE_Int members */
   mesh->coords[0] = mpi_coords[0];
   mesh->coords[1] = mpi_coords[1];
   mesh->mypid     = (HYPRE_Int)myid;

   for (int i = 0; i < 2; i++)
   {
      HYPRE_Int size = mesh->gdims[i] / mesh->pdims[i];
      HYPRE_Int rest = mesh->gdims[i] - size * mesh->pdims[i];

      mesh->pstarts[i] = calloc((size_t)(mesh->pdims[i] + 1), sizeof(HYPRE_BigInt));
      for (int j = 0; j < mesh->pdims[i] + 1; j++)
      {
         mesh->pstarts[i][j] = (HYPRE_BigInt)(size * j + ((j < rest) ? j : rest));
      }
      mesh->nlocal[i] = (HYPRE_Int)(mesh->pstarts[i][mesh->coords[i] + 1] -
                                    mesh->pstarts[i][mesh->coords[i]]);
      mesh->gsizes[i] = 1.0 / (mesh->gdims[i] - 1);
   }

   HYPRE_BigInt gcoords[2] = {mesh->pstarts[0][mesh->coords[0]],
                              mesh->pstarts[1][mesh->coords[1]]};
   mesh->ilower            = grid2idx(gcoords, mesh->coords, mesh->gdims, mesh->pstarts);
   mesh->local_size        = mesh->nlocal[0] * mesh->nlocal[1];
   mesh->iupper            = mesh->ilower + mesh->local_size - 1;
   mesh->dof_ilower        = mesh->ilower * 3;
   mesh->dof_iupper        = mesh->iupper * 3 + 2;

   /* Get face neighbors using int temporaries */
   MPI_Cart_shift(mesh->cart_comm, 0, 1, &mpi_nbrs[0], &mpi_nbrs[1]);
   MPI_Cart_shift(mesh->cart_comm, 1, 1, &mpi_nbrs[2], &mpi_nbrs[3]);

   /* Get diagonal neighbors */
   if (mpi_coords[0] > 0 && mpi_coords[1] > 0)
      MPI_Cart_rank(mesh->cart_comm, (int[]){mpi_coords[0] - 1, mpi_coords[1] - 1},
                    &mpi_nbrs[4]);
   else mpi_nbrs[4] = MPI_PROC_NULL;

   if (mpi_coords[0] < mpi_dims[0] - 1 && mpi_coords[1] < mpi_dims[1] - 1)
      MPI_Cart_rank(mesh->cart_comm, (int[]){mpi_coords[0] + 1, mpi_coords[1] + 1},
                    &mpi_nbrs[5]);
   else mpi_nbrs[5] = MPI_PROC_NULL;

   if (mpi_coords[0] > 0 && mpi_coords[1] < mpi_dims[1] - 1)
      MPI_Cart_rank(mesh->cart_comm, (int[]){mpi_coords[0] - 1, mpi_coords[1] + 1},
                    &mpi_nbrs[6]);
   else mpi_nbrs[6] = MPI_PROC_NULL;

   if (mpi_coords[0] < mpi_dims[0] - 1 && mpi_coords[1] > 0)
      MPI_Cart_rank(mesh->cart_comm, (int[]){mpi_coords[0] + 1, mpi_coords[1] - 1},
                    &mpi_nbrs[7]);
   else mpi_nbrs[7] = MPI_PROC_NULL;

   /* Copy neighbors to HYPRE_Int array */
   for (int i = 0; i < 8; i++)
   {
      mesh->nbrs[i] = mpi_nbrs[i];
   }

   *mesh_ptr = mesh;
   return 0;
}

/*--------------------------------------------------------------------------
 * Serial 3D structured mesh (single block, np == 1).
 *
 * The nodal 3D Navier-Stokes path is serial-only, which lets us skip 3D
 * parallel ghost exchange (26 neighbors). Node (i,j,k) has global linear index
 * (k*Ny + j)*Nx + i; DOFs per node are 4 (vx,vy,vz,p) for Q1-Q1.
 *--------------------------------------------------------------------------*/
static inline HYPRE_BigInt
grid2idx3d(HYPRE_BigInt i, HYPRE_BigInt j, HYPRE_BigInt k, HYPRE_Int Nx, HYPRE_Int Ny)
{
   return (k * (HYPRE_BigInt)Ny + j) * (HYPRE_BigInt)Nx + i;
}

int
CreateDistMesh3D(MPI_Comm comm, HYPRE_Real Lx, HYPRE_Real Ly, HYPRE_Real Lz, HYPRE_Int Nx,
                 HYPRE_Int Ny, HYPRE_Int Nz, HYPRE_Int Px, HYPRE_Int Py, HYPRE_Int Pz,
                 DistMesh2D **mesh_ptr)
{
   DistMesh2D *mesh = (DistMesh2D *)malloc(sizeof(DistMesh2D));
   int         nprocs, myid;

   MPI_Comm_size(comm, &nprocs);
   MPI_Comm_rank(comm, &myid);
   (void)Px;
   (void)Py;
   (void)Pz;
   (void)nprocs;
   (void)myid;
   /* Nodal 3D is serial-only (gated in ParseArguments). The RT0 path may run with
    * np>1: this DistMesh3D then only carries gdims/h/comm — the RT0 discretization
    * builds its own MPI-decomposed mesh and overrides dof_ilower/iupper. So we build
    * a global-view single-block carrier on every rank regardless of nprocs. */
   mesh->dim       = 3;
   mesh->gdims[0]  = Nx;
   mesh->gdims[1]  = Ny;
   mesh->gdims[2]  = Nz;
   mesh->pdims[0]  = 1;
   mesh->pdims[1]  = 1;
   mesh->pdims[2]  = 1;
   mesh->coords[0] = 0;
   mesh->coords[1] = 0;
   mesh->coords[2] = 0;
   mesh->mypid     = 0;

   mesh->h[0] = Lx / (Nx - 1);
   mesh->h[1] = Ly / (Ny - 1);
   mesh->hz3  = Lz / (Nz - 1);
   /* h[2] = min spacing over all 3 dirs, used for the CFL-based dt */
   mesh->h[2] = mesh->h[0];
   if (mesh->h[1] < mesh->h[2]) mesh->h[2] = mesh->h[1];
   if (mesh->hz3 < mesh->h[2]) mesh->h[2] = mesh->hz3;

   for (int i = 0; i < 3; i++)
   {
      mesh->pstarts[i]    = calloc(2, sizeof(HYPRE_BigInt));
      mesh->pstarts[i][0] = 0;
      mesh->pstarts[i][1] = mesh->gdims[i];
      mesh->nlocal[i]     = mesh->gdims[i];
      mesh->gsizes[i]     = 1.0 / (mesh->gdims[i] - 1);
   }

   MPI_Comm_dup(comm, &mesh->cart_comm); /* duplicate so it can be freed on destroy */
   mesh->ilower     = 0;
   mesh->local_size = (HYPRE_Int)((HYPRE_BigInt)Nx * Ny * Nz);
   mesh->iupper     = mesh->ilower + mesh->local_size - 1;
   /* Q1-Q1: 4 DOFs/node in 3D (vx, vy, vz, p) */
   mesh->dof_ilower = mesh->ilower * 4;
   mesh->dof_iupper = mesh->iupper * 4 + 3;

   for (int i = 0; i < 8; i++) mesh->nbrs[i] = MPI_PROC_NULL;

   *mesh_ptr = mesh;
   return 0;
}

/*--------------------------------------------------------------------------
 * Ghost Data struct and functions
 *--------------------------------------------------------------------------*/

int
CreateGhostData(DistMesh2D *mesh, GhostData **ghost_ptr)
{
   GhostData *g = calloc(1, sizeof(*g));
   if (!g) MPI_Abort(mesh->cart_comm, 1);
   HYPRE_Int       nx = mesh->nlocal[0], ny = mesh->nlocal[1];
   const HYPRE_Int nodes[8] = {ny, ny, nx, nx, 1, 1, 1, 1};
   for (int q = 0; q < 8; q++)
   {
      if (mesh->nbrs[q] == MPI_PROC_NULL) continue;
      if (nodes[q] > INT_MAX / 3) MPI_Abort(mesh->cart_comm, 1);
      g->counts[q]    = 3 * (int)nodes[q];
      g->recv_bufs[q] = calloc((size_t)g->counts[q], sizeof(HYPRE_Real));
      g->send_bufs[q] = calloc((size_t)g->counts[q], sizeof(HYPRE_Real));
      if (!g->recv_bufs[q] || !g->send_bufs[q]) MPI_Abort(mesh->cart_comm, 1);
   }

   *ghost_ptr = g;
   return 0;
}

int
DestroyGhostData(GhostData **ghost_ptr)
{
   GhostData *g = *ghost_ptr;
   if (!g) return 0;
   for (int i = 0; i < 8; i++)
   {
      free(g->recv_bufs[i]);
      free(g->send_bufs[i]);
   }
   free(g);
   *ghost_ptr = NULL;
   return 0;
}

int
ExchangeVectorGhosts(DistMesh2D *mesh, const HYPRE_Real *vec, GhostData *g)
{
   size_t nx    = (size_t)mesh->nlocal[0];
   size_t right = nx - 1, top = ((size_t)mesh->nlocal[1] - 1) * nx;
   /* Left, right, bottom, top, then the four corners BL, TR, TL, BR.
    * Opposite neighbors form adjacent pairs, so q ^ 1 is the receiver's tag. */
   const size_t first[8] = {0, right, 0, top, 0, top + right, top, right};
   int          reqc     = 0;
   for (int q = 0; q < 8; q++)
   {
      if (mesh->nbrs[q] == MPI_PROC_NULL) continue;
      MPI_Irecv(g->recv_bufs[q], g->counts[q], HYPRE_MPI_REAL, mesh->nbrs[q], q,
                mesh->cart_comm, &g->reqs[reqc++]);
      size_t stride = q < 2 ? nx : 1;
      size_t node   = first[q];
      for (int j = 0; j < g->counts[q]; j += 3, node += stride)
         memcpy(g->send_bufs[q] + j, vec + 3 * node, 3 * sizeof(*vec));
      MPI_Isend(g->send_bufs[q], g->counts[q], HYPRE_MPI_REAL, mesh->nbrs[q], q ^ 1,
                mesh->cart_comm, &g->reqs[reqc++]);
   }

   if (reqc > 0)
   {
      MPI_Status statuses[16];
      MPI_Waitall(reqc, g->reqs, statuses);
   }
   return 0;
}

/*--------------------------------------------------------------------------
 * Destroy distributed mesh structure
 *--------------------------------------------------------------------------*/
int
DestroyDistMesh2D(DistMesh2D **mesh_ptr)
{
   DistMesh2D *mesh = *mesh_ptr;
   if (!mesh) return 0;

   MPI_Comm_free(&(mesh->cart_comm));
   int ndim = (mesh->dim == 3) ? 3 : 2;
   for (int i = 0; i < ndim; i++) free(mesh->pstarts[i]);
   free(mesh);
   *mesh_ptr = NULL;
   return 0;
}

/*--------------------------------------------------------------------------
 * 2D Q1 shape functions
 *--------------------------------------------------------------------------*/
static const int        quad_sgn[4][2] = {{-1, -1}, {+1, -1}, {+1, +1}, {-1, +1}};
static const HYPRE_Real gauss_x[2]     = {-0.5773502691896257, 0.5773502691896257};
static const HYPRE_Real gauss_w[2]     = {1.0, 1.0};

static void
q1_shape_ref_2d(const HYPRE_Real xi, const HYPRE_Real eta, HYPRE_Real N[4],
                HYPRE_Real dN_dxi[4], HYPRE_Real dN_deta[4])
{
   for (int a = 0; a < 4; a++)
   {
      HYPRE_Real sx = quad_sgn[a][0];
      HYPRE_Real sy = quad_sgn[a][1];
      HYPRE_Real f1 = (1.0 + sx * xi);
      HYPRE_Real f2 = (1.0 + sy * eta);
      N[a]          = 0.25 * f1 * f2;
      dN_dxi[a]     = 0.25 * sx * f2;
      dN_deta[a]    = 0.25 * sy * f1;
   }
}

/*--------------------------------------------------------------------------
 * 3D Q1 shape functions (8-node trilinear hexahedron)
 *
 * Local node ordering follows VTK/exodus hex convention: bottom face z=-1
 * (CCW) then top face z=+1 (CCW). N_a = 1/8 (1+sx*xi)(1+sy*eta)(1+sz*zeta).
 *--------------------------------------------------------------------------*/
static const int hex_sgn[8][3] = {{-1, -1, -1}, {+1, -1, -1}, {+1, +1, -1}, {-1, +1, -1},
                                  {-1, -1, +1}, {+1, -1, +1}, {+1, +1, +1}, {-1, +1, +1}};

static void
q1_shape_ref_3d(const HYPRE_Real xi, const HYPRE_Real eta, const HYPRE_Real zeta,
                HYPRE_Real N[8], HYPRE_Real dN_dxi[8], HYPRE_Real dN_deta[8],
                HYPRE_Real dN_dzeta[8])
{
   for (int a = 0; a < 8; a++)
   {
      HYPRE_Real sx = hex_sgn[a][0];
      HYPRE_Real sy = hex_sgn[a][1];
      HYPRE_Real sz = hex_sgn[a][2];
      HYPRE_Real f1 = (1.0 + sx * xi);
      HYPRE_Real f2 = (1.0 + sy * eta);
      HYPRE_Real f3 = (1.0 + sz * zeta);
      N[a]          = 0.125 * f1 * f2 * f3;
      dN_dxi[a]     = 0.125 * sx * f2 * f3;
      dN_deta[a]    = 0.125 * sy * f1 * f3;
      dN_dzeta[a]   = 0.125 * sz * f1 * f2;
   }
}

/*--------------------------------------------------------------------------
 * Q2-Q1 (Taylor-Hood) context: staggered velocity/pressure grids
 *
 * The pressure grid is the N[0] x N[1] grid partitioned by the mesh pstarts;
 * the velocity grid has (2*N[0]-1) x (2*N[1]-1) nodes with pstarts equal to
 * twice the pressure pstarts, so every rank owns contiguous node ranges on
 * both grids. The global dof numbering assigns each rank a contiguous block
 * holding its (u, v) pairs (interleaved over owned velocity nodes) followed
 * by its pressure values. Elements are assembled by the owner of their
 * lower-left pressure node, and hypre routes off-rank matrix/vector
 * contributions during assembly, so only solution values at one halo line of
 * velocity/pressure nodes from the right, top, and top-right neighbors need
 * to be exchanged explicitly.
 *--------------------------------------------------------------------------*/
typedef struct
{
   HYPRE_Int     nvx, nvy; /* global velocity grid dims */
   HYPRE_BigInt *vps[2];   /* velocity partition starts */
   HYPRE_Int     wvx, wvy; /* owned velocity node widths */
   HYPRE_Int     wpx, wpy; /* owned pressure node widths */
   HYPRE_BigInt  Wv, Wp;   /* owned node counts */
   HYPRE_BigInt  dof_ilower, dof_iupper;
   /* halo values (right column, top row, top-right corner) for the current
      Newton iterate (k) and the previous time step (n) */
   HYPRE_Real *halo_col_k, *halo_row_k;
   HYPRE_Real *halo_col_n, *halo_row_n;
   HYPRE_Real  halo_cor_k[3], halo_cor_n[3];
   HYPRE_Real *send_col, *send_row;
   HYPRE_Real  send_cor[3];
} Q2Q1Ctx;

/* Skip complete x strips, then the blocks below (bx, by) in its strip.
 * Each block holds two velocity components and one pressure component. */
static HYPRE_BigInt
q2q1_block_offset(const DistMesh2D *mesh, const Q2Q1Ctx *ctx, HYPRE_Int bx, HYPRE_Int by)
{
   HYPRE_BigInt vx = ctx->vps[0][bx], px = mesh->pstarts[0][bx];
   HYPRE_BigInt vel_before = vx * ctx->nvy + (ctx->vps[0][bx + 1] - vx) * ctx->vps[1][by];
   HYPRE_BigInt pre_before =
      px * mesh->gdims[1] + (mesh->pstarts[0][bx + 1] - px) * mesh->pstarts[1][by];
   return 2 * vel_before + pre_before;
}

/* Locate the owner block of a grid index along dimension d */
static HYPRE_Int
q2q1_find_block(const HYPRE_BigInt *starts, HYPRE_Int nblocks, HYPRE_BigInt g)
{
   HYPRE_Int b = 0;
   while ((b + 1) < nblocks && g >= starts[b + 1]) b++;
   return b;
}

/* Global dof of velocity component c at velocity node (gvx, gvy) */
static HYPRE_BigInt
Q2Q1VelDof(const DistMesh2D *mesh, const Q2Q1Ctx *ctx, HYPRE_Int gvx, HYPRE_Int gvy,
           int c)
{
   HYPRE_Int    bx  = q2q1_find_block(ctx->vps[0], mesh->pdims[0], gvx);
   HYPRE_Int    by  = q2q1_find_block(ctx->vps[1], mesh->pdims[1], gvy);
   HYPRE_BigInt wx  = ctx->vps[0][bx + 1] - ctx->vps[0][bx];
   HYPRE_BigInt lvi = (gvy - ctx->vps[1][by]) * wx + (gvx - ctx->vps[0][bx]);
   return q2q1_block_offset(mesh, ctx, bx, by) + 2 * lvi + c;
}

/* Global dof of the pressure at pressure node (gpx, gpy) */
static HYPRE_BigInt
Q2Q1PreDof(const DistMesh2D *mesh, const Q2Q1Ctx *ctx, HYPRE_Int gpx, HYPRE_Int gpy)
{
   HYPRE_Int    bx  = q2q1_find_block(mesh->pstarts[0], mesh->pdims[0], gpx);
   HYPRE_Int    by  = q2q1_find_block(mesh->pstarts[1], mesh->pdims[1], gpy);
   HYPRE_BigInt wvx = ctx->vps[0][bx + 1] - ctx->vps[0][bx];
   HYPRE_BigInt wvy = ctx->vps[1][by + 1] - ctx->vps[1][by];
   HYPRE_BigInt wpx = mesh->pstarts[0][bx + 1] - mesh->pstarts[0][bx];
   HYPRE_BigInt lpi = (gpy - mesh->pstarts[1][by]) * wpx + (gpx - mesh->pstarts[0][bx]);
   return q2q1_block_offset(mesh, ctx, bx, by) + 2 * wvx * wvy + lpi;
}

static int
CreateQ2Q1Ctx(DistMesh2D *mesh, LidCavityParams *params, Q2Q1Ctx **ctx_ptr)
{
   HYPRE_Int npx = params->N[0], npy = params->N[1];

   Q2Q1Ctx *ctx = calloc(1, sizeof(*ctx));
   if (!ctx) MPI_Abort(mesh->cart_comm, 1);
   ctx->nvx = 2 * npx - 1;
   ctx->nvy = 2 * npy - 1;

   /* Velocity grid pstarts: twice the pressure pstarts (last entry capped) */
   for (int d = 0; d < 2; d++)
   {
      ctx->vps[d] = malloc(((size_t)mesh->pdims[d] + 1) * sizeof(*ctx->vps[d]));
      if (!ctx->vps[d]) MPI_Abort(mesh->cart_comm, 1);
      for (HYPRE_Int b = 0; b < mesh->pdims[d]; b++)
      {
         ctx->vps[d][b] = 2 * mesh->pstarts[d][b];
      }
      ctx->vps[d][mesh->pdims[d]] = (d == 0) ? ctx->nvx : ctx->nvy;
   }

   const HYPRE_Int bx = mesh->coords[0], by = mesh->coords[1];
   ctx->wvx = (HYPRE_Int)(ctx->vps[0][bx + 1] - ctx->vps[0][bx]);
   ctx->wvy = (HYPRE_Int)(ctx->vps[1][by + 1] - ctx->vps[1][by]);
   ctx->wpx = (HYPRE_Int)(mesh->pstarts[0][bx + 1] - mesh->pstarts[0][bx]);
   ctx->wpy = (HYPRE_Int)(mesh->pstarts[1][by + 1] - mesh->pstarts[1][by]);
   ctx->Wv  = (HYPRE_BigInt)ctx->wvx * ctx->wvy;
   ctx->Wp  = (HYPRE_BigInt)ctx->wpx * ctx->wpy;

   ctx->dof_ilower = q2q1_block_offset(mesh, ctx, bx, by);
   ctx->dof_iupper = ctx->dof_ilower + 2 * ctx->Wv + ctx->Wp - 1;

   /* Halo buffers: one velocity (u, v) + one pressure line from right/top */
   size_t col_len  = 2 * (size_t)ctx->wvy + (size_t)ctx->wpy;
   size_t row_len  = 2 * (size_t)ctx->wvx + (size_t)ctx->wpx;
   ctx->halo_col_k = (HYPRE_Real *)calloc(col_len, sizeof(HYPRE_Real));
   ctx->halo_col_n = (HYPRE_Real *)calloc(col_len, sizeof(HYPRE_Real));
   ctx->halo_row_k = (HYPRE_Real *)calloc(row_len, sizeof(HYPRE_Real));
   ctx->halo_row_n = (HYPRE_Real *)calloc(row_len, sizeof(HYPRE_Real));
   ctx->send_col   = (HYPRE_Real *)calloc(col_len, sizeof(HYPRE_Real));
   ctx->send_row   = (HYPRE_Real *)calloc(row_len, sizeof(HYPRE_Real));

   *ctx_ptr = ctx;
   return 0;
}

static int
DestroyQ2Q1Ctx(Q2Q1Ctx **ctx_ptr)
{
   Q2Q1Ctx *ctx = *ctx_ptr;
   if (!ctx) return 0;
   free(ctx->vps[0]);
   free(ctx->vps[1]);
   free(ctx->halo_col_k);
   free(ctx->halo_col_n);
   free(ctx->halo_row_k);
   free(ctx->halo_row_n);
   free(ctx->send_col);
   free(ctx->send_row);
   free(ctx);
   *ctx_ptr = NULL;
   return 0;
}

/* Exchange the halo lines needed by the Q2-Q1 element loop: every rank sends
   its first owned velocity/pressure column, row, and corner values to its
   left, bottom, and bottom-left neighbors. MPI_PROC_NULL neighbors no-op. */
static int
Q2Q1ExchangeHalo(DistMesh2D *mesh, Q2Q1Ctx *ctx, HYPRE_Real *u, HYPRE_Real *halo_col,
                 HYPRE_Real *halo_row, HYPRE_Real halo_cor[3])
{
   const HYPRE_Int bx = mesh->coords[0], by = mesh->coords[1];
   const size_t    col_len = 2 * (size_t)ctx->wvy + (size_t)ctx->wpy;
   const size_t    row_len = 2 * (size_t)ctx->wvx + (size_t)ctx->wpx;
   MPI_Request     reqs[6];
   MPI_Status      statuses[6];

   (void)bx;
   (void)by;

   /* Pack: first velocity column (u, v) then first pressure column */
   for (HYPRE_Int j = 0; j < ctx->wvy; j++)
   {
      HYPRE_BigInt lvi         = (HYPRE_BigInt)j * ctx->wvx;
      ctx->send_col[2 * j + 0] = u[2 * lvi + 0];
      ctx->send_col[2 * j + 1] = u[2 * lvi + 1];
   }
   for (HYPRE_Int j = 0; j < ctx->wpy; j++)
   {
      HYPRE_BigInt lpi                = (HYPRE_BigInt)j * ctx->wpx;
      ctx->send_col[2 * ctx->wvy + j] = u[2 * ctx->Wv + lpi];
   }
   /* Pack: first velocity row (u, v) then first pressure row */
   for (HYPRE_Int i = 0; i < ctx->wvx; i++)
   {
      ctx->send_row[2 * i + 0] = u[2 * i + 0];
      ctx->send_row[2 * i + 1] = u[2 * i + 1];
   }
   for (HYPRE_Int i = 0; i < ctx->wpx; i++)
   {
      ctx->send_row[2 * ctx->wvx + i] = u[2 * ctx->Wv + i];
   }
   /* Pack: corner (u, v, p) at the first owned nodes */
   ctx->send_cor[0] = u[0];
   ctx->send_cor[1] = u[1];
   ctx->send_cor[2] = u[2 * ctx->Wv];

   /* nbrs: 0:L, 1:R, 2:B, 3:T, 4:BL, 5:TR (MPI_PROC_NULL when absent) */
   MPI_Irecv(halo_col, (int)col_len, HYPRE_MPI_REAL, mesh->nbrs[1], 101, mesh->cart_comm,
             &reqs[0]);
   MPI_Irecv(halo_row, (int)row_len, HYPRE_MPI_REAL, mesh->nbrs[3], 102, mesh->cart_comm,
             &reqs[1]);
   MPI_Irecv(halo_cor, 3, HYPRE_MPI_REAL, mesh->nbrs[5], 103, mesh->cart_comm, &reqs[2]);
   MPI_Isend(ctx->send_col, (int)col_len, HYPRE_MPI_REAL, mesh->nbrs[0], 101,
             mesh->cart_comm, &reqs[3]);
   MPI_Isend(ctx->send_row, (int)row_len, HYPRE_MPI_REAL, mesh->nbrs[2], 102,
             mesh->cart_comm, &reqs[4]);
   MPI_Isend(ctx->send_cor, 3, HYPRE_MPI_REAL, mesh->nbrs[4], 103, mesh->cart_comm,
             &reqs[5]);
   MPI_Waitall(6, reqs, statuses);

   return 0;
}

/* Velocity component c at velocity node (gvx, gvy): owned value or halo */
static HYPRE_Real
q2q1_vel_val(const DistMesh2D *mesh, const Q2Q1Ctx *ctx, const HYPRE_Real *u,
             const HYPRE_Real *halo_col, const HYPRE_Real *halo_row,
             const HYPRE_Real halo_cor[3], HYPRE_Int gvx, HYPRE_Int gvy, int c)
{
   const HYPRE_Int bx = mesh->coords[0], by = mesh->coords[1];
   const HYPRE_Int lx = (HYPRE_Int)(gvx - ctx->vps[0][bx]);
   const HYPRE_Int ly = (HYPRE_Int)(gvy - ctx->vps[1][by]);

   if (lx >= 0 && lx < ctx->wvx && ly >= 0 && ly < ctx->wvy)
   {
      return u[2 * ((HYPRE_BigInt)ly * ctx->wvx + lx) + c];
   }
   if (lx == ctx->wvx && ly >= 0 && ly < ctx->wvy) /* right halo column */
   {
      return halo_col[2 * ly + c];
   }
   if (ly == ctx->wvy && lx >= 0 && lx < ctx->wvx) /* top halo row */
   {
      return halo_row[2 * lx + c];
   }
   return halo_cor[c]; /* top-right halo corner */
}

/* Pressure at pressure node (gpx, gpy): owned value or halo */
static HYPRE_Real
q2q1_pre_val(const DistMesh2D *mesh, const Q2Q1Ctx *ctx, const HYPRE_Real *u,
             const HYPRE_Real *halo_col, const HYPRE_Real *halo_row,
             const HYPRE_Real halo_cor[3], HYPRE_Int gpx, HYPRE_Int gpy)
{
   const HYPRE_Int bx = mesh->coords[0], by = mesh->coords[1];
   const HYPRE_Int lx = (HYPRE_Int)(gpx - mesh->pstarts[0][bx]);
   const HYPRE_Int ly = (HYPRE_Int)(gpy - mesh->pstarts[1][by]);

   if (lx >= 0 && lx < ctx->wpx && ly >= 0 && ly < ctx->wpy)
   {
      return u[2 * ctx->Wv + (HYPRE_BigInt)ly * ctx->wpx + lx];
   }
   if (lx == ctx->wpx && ly >= 0 && ly < ctx->wpy) /* right halo column */
   {
      return halo_col[2 * ctx->wvy + ly];
   }
   if (ly == ctx->wpy && lx >= 0 && lx < ctx->wpx) /* top halo row */
   {
      return halo_row[2 * ctx->wvx + lx];
   }
   return halo_cor[2]; /* top-right halo corner */
}

/*--------------------------------------------------------------------------
 * 1D quadratic shape functions on [-1, 1] with nodes at {-1, 0, 1}
 *--------------------------------------------------------------------------*/
static void
q2_shape_1d(const HYPRE_Real xi, HYPRE_Real L[3], HYPRE_Real dL[3])
{
   L[0]  = 0.5 * xi * (xi - 1.0);
   L[1]  = 1.0 - xi * xi;
   L[2]  = 0.5 * xi * (xi + 1.0);
   dL[0] = xi - 0.5;
   dL[1] = -2.0 * xi;
   dL[2] = xi + 0.5;
}

/*--------------------------------------------------------------------------
 * 3D Q2 shape functions (27-node triquadratic hex), tensor product of the 1D
 * quadratics. Local node a = k*9 + j*3 + i with (i,j,k) in {0,1,2} mapping to
 * reference positions {-1,0,1}; an element at pressure cell (gx,gy,gz) thus
 * uses velocity nodes (2gx+i, 2gy+j, 2gz+k) on the (2N-1)^3 velocity grid.
 *--------------------------------------------------------------------------*/
static void
q2_shape_ref_3d(HYPRE_Real xi, HYPRE_Real eta, HYPRE_Real zeta, HYPRE_Real N[27],
                HYPRE_Real dNx[27], HYPRE_Real dNy[27], HYPRE_Real dNz[27])
{
   HYPRE_Real Lx[3], dLx[3], Ly[3], dLy[3], Lz[3], dLz[3];
   q2_shape_1d(xi, Lx, dLx);
   q2_shape_1d(eta, Ly, dLy);
   q2_shape_1d(zeta, Lz, dLz);
   for (int k = 0; k < 3; k++)
      for (int j = 0; j < 3; j++)
         for (int i = 0; i < 3; i++)
         {
            int a  = k * 9 + j * 3 + i;
            N[a]   = Lx[i] * Ly[j] * Lz[k];
            dNx[a] = dLx[i] * Ly[j] * Lz[k];
            dNy[a] = Lx[i] * dLy[j] * Lz[k];
            dNz[a] = Lx[i] * Ly[j] * dLz[k];
         }
}

/*--------------------------------------------------------------------------
 * Lid velocity at x in [0, 1]: 1, or with -reg the profile [1 - (2x-1)^16]^2,
 * which is 1 mid-lid and vanishes smoothly at the corners.
 *--------------------------------------------------------------------------*/
static HYPRE_Real
LidVelocity(const LidCavityParams *params, HYPRE_Real x)
{
   if (!params->regularize_bc)
   {
      return 1.0;
   }
   HYPRE_Real xi   = 2.0 * x - 1.0;
   HYPRE_Real xi16 = xi * xi; /* xi^2 */
   xi16 *= xi16;              /* xi^4 */
   xi16 *= xi16;              /* xi^8 */
   xi16 *= xi16;              /* xi^16 */
   return (1.0 - xi16) * (1.0 - xi16);
}

/*--------------------------------------------------------------------------
 * Assembles the Newton system, stores ||R||_2 in *res_norm and hands J and R
 * to the caller.
 *--------------------------------------------------------------------------*/
static int
NewtonSystemFinish(HYPREDRV_t hypredrv, HYPRE_IJMatrix A, HYPRE_IJVector b,
                   HYPRE_IJMatrix *J_ptr, HYPRE_IJVector *R_ptr, HYPRE_Real *res_norm)
{
   HYPRE_IJMatrixAssemble(A);
   HYPRE_IJVectorAssemble(b);

#if HYPREDRV_HYPRE_RELEASE_NUMBER >= 22600
   HYPRE_IJVectorInnerProd(b, b, res_norm);
#else
   void           *b_obj = NULL;
   HYPRE_ParVector b_par = NULL;
   HYPRE_IJVectorGetObject(b, &b_obj);
   b_par = (HYPRE_ParVector)b_obj;
   HYPRE_ParVectorInnerProd(b_par, b_par, res_norm);
#endif
   *res_norm = sqrt(*res_norm);

   *J_ptr = A;
   *R_ptr = b;

   HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateEnd(hypredrv, "system", -1));

   return 0;
}

/*--------------------------------------------------------------------------
 * Q2-Q1 (Taylor-Hood) Newton system.
 *
 * The pressure grid has N[0] x N[1] nodes (the -n option) and the velocity
 * grid has (2*N[0]-1) x (2*N[1]-1) nodes. DOF ordering: (u, v) interleaved
 * over the velocity nodes, followed by the pressure block. The discrete
 * inf-sup stability of the Q2-Q1 pair makes stabilization unnecessary, and
 * the pressure is NOT pinned: its constant null space mode is projected out
 * by hypredrive via HYPREDRV_LinearSystemSetAuxVectorFromArray("nullspace", ...).
 *--------------------------------------------------------------------------*/
static const HYPRE_Real gauss3_x[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
static const HYPRE_Real gauss3_w[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};

static int
BuildNewtonSystemQ2Q1(HYPREDRV_t hypredrv, DistMesh2D *mesh, Q2Q1Ctx *ctx,
                      LidCavityParams *params, HYPRE_Real *u_prev_time,
                      HYPRE_Real *u_current_iter, HYPRE_IJMatrix *J_ptr,
                      HYPRE_IJVector *R_ptr, HYPRE_Real *res_norm)
{
   HYPRE_IJMatrix A;
   HYPRE_IJVector b;

   const HYPRE_Int npx = params->N[0];
   const HYPRE_Int npy = params->N[1];
   const HYPRE_Int nvx = ctx->nvx;
   const HYPRE_Int nvy = ctx->nvy;
   const HYPRE_Int bx  = mesh->coords[0];
   const HYPRE_Int by  = mesh->coords[1];

   const HYPRE_Real hxe = params->L[0] / (npx - 1); /* element (pressure cell) sizes */
   const HYPRE_Real hye = params->L[1] / (npy - 1);
   const HYPRE_Real Jinv[2] = {2.0 / hxe, 2.0 / hye};
   const HYPRE_Real detJ    = (hxe * hye) / 4.0;
   const HYPRE_Real nu      = 1.0 / params->Re;

   HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateBegin(hypredrv, "system", -1));

   HYPRE_IJMatrixCreate(MPI_COMM_WORLD, ctx->dof_ilower, ctx->dof_iupper, ctx->dof_ilower,
                        ctx->dof_iupper, &A);
   HYPRE_IJVectorCreate(MPI_COMM_WORLD, ctx->dof_ilower, ctx->dof_iupper, &b);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);

   /* Conservative row size upper bound: a vertex velocity node couples with the
      velocity (5 x 5 nodes x 2) and pressure (3 x 3 nodes) dofs of its four elements */
   HYPRE_BigInt local_dofs = 2 * ctx->Wv + ctx->Wp;
   HYPRE_Int   *nnzrow     = (HYPRE_Int *)malloc((size_t)local_dofs * sizeof(HYPRE_Int));
   for (HYPRE_BigInt r = 0; r < local_dofs; r++) nnzrow[r] = 64;
   HYPRE_IJMatrixSetRowSizes(A, nnzrow);
   free(nnzrow);

   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

   /* Elements are owned by the rank owning their lower-left pressure node */
   const HYPRE_Int ex_lo = (HYPRE_Int)mesh->pstarts[0][bx];
   const HYPRE_Int ex_hi =
      (bx == mesh->pdims[0] - 1) ? (npx - 1) : (HYPRE_Int)mesh->pstarts[0][bx + 1];
   const HYPRE_Int ey_lo = (HYPRE_Int)mesh->pstarts[1][by];
   const HYPRE_Int ey_hi =
      (by == mesh->pdims[1] - 1) ? (npy - 1) : (HYPRE_Int)mesh->pstarts[1][by + 1];

   for (HYPRE_Int ey = ey_lo; ey < ey_hi; ey++)
   {
      for (HYPRE_Int ex = ex_lo; ex < ex_hi; ex++)
      {
         HYPRE_Real   K_elem[22][22] = {{0}};
         HYPRE_Real   R_elem[22]     = {0};
         HYPRE_Real   u_k_e[18], u_n_e[18], p_k_e[4];
         HYPRE_BigInt dof_gid[22];
         HYPRE_Int    is_dirichlet[22] = {0};

         /* Gather element velocity (9 nodes) and pressure (4 nodes) data */
         for (int a = 0; a < 9; a++)
         {
            const HYPRE_Int ax = a % 3;
            const HYPRE_Int ay = a / 3;
            const HYPRE_Int gx = 2 * ex + ax;
            const HYPRE_Int gy = 2 * ey + ay;

            dof_gid[2 * a + 0] = Q2Q1VelDof(mesh, ctx, gx, gy, 0);
            dof_gid[2 * a + 1] = dof_gid[2 * a + 0] + 1;
            u_k_e[2 * a + 0]   = q2q1_vel_val(mesh, ctx, u_current_iter, ctx->halo_col_k,
                                              ctx->halo_row_k, ctx->halo_cor_k, gx, gy, 0);
            u_k_e[2 * a + 1]   = q2q1_vel_val(mesh, ctx, u_current_iter, ctx->halo_col_k,
                                              ctx->halo_row_k, ctx->halo_cor_k, gx, gy, 1);
            u_n_e[2 * a + 0]   = q2q1_vel_val(mesh, ctx, u_prev_time, ctx->halo_col_n,
                                              ctx->halo_row_n, ctx->halo_cor_n, gx, gy, 0);
            u_n_e[2 * a + 1]   = q2q1_vel_val(mesh, ctx, u_prev_time, ctx->halo_col_n,
                                              ctx->halo_row_n, ctx->halo_cor_n, gx, gy, 1);

            /* Velocity Dirichlet nodes: walls (left/right/bottom and lid corners), lid */
            if (gx == 0 || gx == nvx - 1 || gy == 0 || gy == nvy - 1)
            {
               is_dirichlet[2 * a + 0] = 1;
               is_dirichlet[2 * a + 1] = 1;
            }
         }
         for (int pa = 0; pa < 4; pa++)
         {
            const HYPRE_Int px = pa % 2;
            const HYPRE_Int py = pa / 2;

            dof_gid[18 + pa] = Q2Q1PreDof(mesh, ctx, ex + px, ey + py);
            p_k_e[pa]        = q2q1_pre_val(mesh, ctx, u_current_iter, ctx->halo_col_k,
                                            ctx->halo_row_k, ctx->halo_cor_k, ex + px, ey + py);
         }

         /* Quadrature loop (3 x 3 Gauss, exact for the Q2-Q1 Galerkin terms) */
         for (int iy = 0; iy < 3; iy++)
         {
            for (int ix = 0; ix < 3; ix++)
            {
               const HYPRE_Real xi  = gauss3_x[ix];
               const HYPRE_Real eta = gauss3_x[iy];
               const HYPRE_Real w   = gauss3_w[ix] * gauss3_w[iy] * detJ;

               HYPRE_Real Lx[3], dLx[3], Ly[3], dLy[3];
               q2_shape_1d(xi, Lx, dLx);
               q2_shape_1d(eta, Ly, dLy);

               HYPRE_Real N2[9], dN2_dx[9], dN2_dy[9];
               for (int a = 0; a < 9; a++)
               {
                  const HYPRE_Int ax = a % 3;
                  const HYPRE_Int ay = a / 3;
                  N2[a]              = Lx[ax] * Ly[ay];
                  dN2_dx[a]          = dLx[ax] * Ly[ay] * Jinv[0];
                  dN2_dy[a]          = Lx[ax] * dLy[ay] * Jinv[1];
               }
               HYPRE_Real M4[4];
               for (int pa = 0; pa < 4; pa++)
               {
                  const HYPRE_Real sx = 2.0 * (pa % 2) - 1.0;
                  const HYPRE_Real sy = 2.0 * (pa / 2) - 1.0;
                  M4[pa]              = 0.25 * (1.0 + sx * xi) * (1.0 + sy * eta);
               }

               /* Interpolate solution values at the quadrature point */
               HYPRE_Real u_k = 0.0, v_k = 0.0, u_n = 0.0, v_n = 0.0, p_k = 0.0;
               HYPRE_Real du_dx_k = 0.0, du_dy_k = 0.0, dv_dx_k = 0.0, dv_dy_k = 0.0;
               for (int a = 0; a < 9; a++)
               {
                  u_k += N2[a] * u_k_e[2 * a + 0];
                  v_k += N2[a] * u_k_e[2 * a + 1];
                  u_n += N2[a] * u_n_e[2 * a + 0];
                  v_n += N2[a] * u_n_e[2 * a + 1];
                  du_dx_k += dN2_dx[a] * u_k_e[2 * a + 0];
                  du_dy_k += dN2_dy[a] * u_k_e[2 * a + 0];
                  dv_dx_k += dN2_dx[a] * u_k_e[2 * a + 1];
                  dv_dy_k += dN2_dy[a] * u_k_e[2 * a + 1];
               }
               for (int pa = 0; pa < 4; pa++)
               {
                  p_k += M4[pa] * p_k_e[pa];
               }

               for (int a = 0; a < 9; a++)
               {
                  for (int b_idx = 0; b_idx < 9; b_idx++)
                  {
                     /* Time derivative + viscous + convection (Picard part) */
                     const HYPRE_Real diag =
                        w *
                        (N2[a] * N2[b_idx] / params->dt +
                         nu * (dN2_dx[a] * dN2_dx[b_idx] + dN2_dy[a] * dN2_dy[b_idx]) +
                         (u_k * dN2_dx[b_idx] + v_k * dN2_dy[b_idx]) * N2[a]);
                     K_elem[2 * a + 0][2 * b_idx + 0] += diag;
                     K_elem[2 * a + 1][2 * b_idx + 1] += diag;

                     /* Convection (Newton part) */
                     K_elem[2 * a + 0][2 * b_idx + 0] +=
                        w * (N2[b_idx] * du_dx_k) * N2[a];
                     K_elem[2 * a + 0][2 * b_idx + 1] +=
                        w * (N2[b_idx] * du_dy_k) * N2[a];
                     K_elem[2 * a + 1][2 * b_idx + 0] +=
                        w * (N2[b_idx] * dv_dx_k) * N2[a];
                     K_elem[2 * a + 1][2 * b_idx + 1] +=
                        w * (N2[b_idx] * dv_dy_k) * N2[a];

                     /* Augmented-Lagrangian grad-div term gamma (div u, div v).
                      * On the inf-sup-stable Q2-Q1 pair (no pressure
                      * stabilization) this gives the clean augmented saddle
                      * point whose Schur complement is ~ (nu+gamma)^-1 Mp. */
                     if (params->al_gamma > 0.0)
                     {
                        const HYPRE_Real g = params->al_gamma;
                        K_elem[2 * a + 0][2 * b_idx + 0] +=
                           w * g * dN2_dx[a] * dN2_dx[b_idx];
                        K_elem[2 * a + 0][2 * b_idx + 1] +=
                           w * g * dN2_dx[a] * dN2_dy[b_idx];
                        K_elem[2 * a + 1][2 * b_idx + 0] +=
                           w * g * dN2_dy[a] * dN2_dx[b_idx];
                        K_elem[2 * a + 1][2 * b_idx + 1] +=
                           w * g * dN2_dy[a] * dN2_dy[b_idx];
                     }
                  }

                  /* Pressure-velocity coupling (from -p div v and q div u) */
                  for (int pb = 0; pb < 4; pb++)
                  {
                     K_elem[2 * a + 0][18 + pb] -= w * dN2_dx[a] * M4[pb];
                     K_elem[2 * a + 1][18 + pb] -= w * dN2_dy[a] * M4[pb];
                     K_elem[18 + pb][2 * a + 0] += w * M4[pb] * dN2_dx[a];
                     K_elem[18 + pb][2 * a + 1] += w * M4[pb] * dN2_dy[a];
                  }

                  /* Galerkin residual: momentum */
                  R_elem[2 * a + 0] +=
                     w *
                     (N2[a] * (u_k - u_n) / params->dt +
                      N2[a] * (u_k * du_dx_k + v_k * du_dy_k) +
                      nu * (dN2_dx[a] * du_dx_k + dN2_dy[a] * du_dy_k) - dN2_dx[a] * p_k);
                  R_elem[2 * a + 1] +=
                     w *
                     (N2[a] * (v_k - v_n) / params->dt +
                      N2[a] * (u_k * dv_dx_k + v_k * dv_dy_k) +
                      nu * (dN2_dx[a] * dv_dx_k + dN2_dy[a] * dv_dy_k) - dN2_dy[a] * p_k);

                  /* Augmented-Lagrangian grad-div residual gamma (div u, div v) */
                  if (params->al_gamma > 0.0)
                  {
                     const HYPRE_Real divu = du_dx_k + dv_dy_k;
                     R_elem[2 * a + 0] += w * params->al_gamma * divu * dN2_dx[a];
                     R_elem[2 * a + 1] += w * params->al_gamma * divu * dN2_dy[a];
                  }
               }
               /* Galerkin residual: continuity */
               for (int pa = 0; pa < 4; pa++)
               {
                  R_elem[18 + pa] += w * M4[pa] * (du_dx_k + dv_dy_k);
               }
            }
         }
         /* Accumulate element contributions (skipping Dirichlet rows); hypre
            routes contributions to rows owned by other ranks during assembly */
         for (int i = 0; i < 22; i++)
         {
            if (is_dirichlet[i]) continue;

            HYPRE_BigInt cols[22];
            HYPRE_Real   vals[22];
            HYPRE_Int    ncols = 0;

            for (int j = 0; j < 22; j++)
            {
               if (K_elem[i][j] != 0.0)
               {
                  cols[ncols] = dof_gid[j];
                  vals[ncols] = K_elem[i][j];
                  ncols++;
               }
            }
            if (ncols > 0)
            {
               HYPRE_IJMatrixAddToValues(A, 1, &ncols, &dof_gid[i], cols, vals);
            }
            if (R_elem[i] != 0.0)
            {
               HYPRE_Real rhs_val = -R_elem[i]; /* Newton RHS is -Residual */
               HYPRE_IJVectorAddToValues(b, 1, &dof_gid[i], &rhs_val);
            }
         }
      }
   }

   /* Apply velocity boundary conditions on locally owned nodes: identity rows
      with residual-form RHS. The pressure is NOT pinned (hypredrive projects
      out its constant mode). */
   for (HYPRE_Int ly = 0; ly < ctx->wvy; ly++)
   {
      for (HYPRE_Int lx = 0; lx < ctx->wvx; lx++)
      {
         const HYPRE_Int gx            = (HYPRE_Int)ctx->vps[0][bx] + lx;
         const HYPRE_Int gy            = (HYPRE_Int)ctx->vps[1][by] + ly;
         HYPRE_Int       boundary_type = 0; /* 0: interior, 1: wall, 2: lid */

         if (gy == nvy - 1 && gx != 0 && gx != nvx - 1)
         {
            boundary_type = 2;
         }
         else if (gx == 0 || gx == nvx - 1 || gy == 0 || gy == nvy - 1)
         {
            boundary_type = 1;
         }
         if (!boundary_type) continue;

         const HYPRE_BigInt lvi = (HYPRE_BigInt)ly * ctx->wvx + lx;
         for (int c = 0; c < 2; c++)
         {
            HYPRE_BigInt row        = ctx->dof_ilower + 2 * lvi + c;
            HYPRE_Real   val_matrix = 1.0;
            HYPRE_Real   u_bc       = 0.0;

            if (boundary_type == 2 && c == 0)
            {
               u_bc = LidVelocity(params, (HYPRE_Real)gx / (nvx - 1));
            }

            HYPRE_Real val_vector = u_bc - u_current_iter[2 * lvi + c];
            HYPRE_Int  ncols      = 1;
            HYPRE_IJMatrixSetValues(A, 1, &ncols, &row, &row, &val_matrix);
            HYPRE_IJVectorSetValues(b, 1, &row, &val_vector);
         }
      }
   }

   return NewtonSystemFinish(hypredrv, A, b, J_ptr, R_ptr, res_norm);
}

/*--------------------------------------------------------------------------
 * Component norms for the Q2-Q1 block dof layout
 *--------------------------------------------------------------------------*/
static void
ComputeComponentNormsQ2Q1(HYPRE_IJVector b, Q2Q1Ctx *ctx, double *norm_u, double *norm_v,
                          double *norm_p)
{
   HYPRE_BigInt   local_dofs   = 2 * ctx->Wv + ctx->Wp;
   double         local_sum[3] = {0.0, 0.0, 0.0};
   double         global_sum[3];
   HYPRE_Complex *val =
      (HYPRE_Complex *)malloc((size_t)local_dofs * sizeof(HYPRE_Complex));

   HYPRE_IJVectorGetValues(b, (HYPRE_Int)local_dofs, NULL, val);
   for (HYPRE_BigInt i = 0; i < ctx->Wv; i++)
   {
      local_sum[0] += val[2 * i + 0] * val[2 * i + 0];
      local_sum[1] += val[2 * i + 1] * val[2 * i + 1];
   }
   for (HYPRE_BigInt i = 2 * ctx->Wv; i < local_dofs; i++)
   {
      local_sum[2] += val[i] * val[i];
   }
   free(val);

   MPI_Allreduce(local_sum, global_sum, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

   *norm_u = sqrt(global_sum[0]);
   *norm_v = sqrt(global_sum[1]);
   *norm_p = sqrt(global_sum[2]);
}

static void
get_global_coords(HYPRE_BigInt global_node_idx, DistMesh2D *mesh, HYPRE_BigInt gcoords[2])
{
   // Calculate local index on this processor
   HYPRE_BigInt local_node_idx_on_proc = global_node_idx - mesh->ilower;
   // Calculate local x and y coordinates on this processor
   HYPRE_BigInt local_x = local_node_idx_on_proc % mesh->nlocal[0];
   HYPRE_BigInt local_y = local_node_idx_on_proc / mesh->nlocal[0];
   // Convert local processor coordinates to global coordinates
   gcoords[0] = local_x + mesh->pstarts[0][mesh->coords[0]];
   gcoords[1] = local_y + mesh->pstarts[1][mesh->coords[1]];
}

static void
ComputeComponentNorms(HYPRE_IJVector b, HYPRE_Int local_size, double *norm_u,
                      double *norm_v, double *norm_p)
{
   double         local_sum[3] = {0.0, 0.0, 0.0};
   double         global_sum[3];
   HYPRE_Complex *val =
      (HYPRE_Complex *)malloc((size_t)(3 * local_size) * sizeof(HYPRE_Complex));

   /* Gather local values */
   HYPRE_IJVectorGetValues(b, 3 * local_size, NULL, val);

   /* Compute local dot products */
   for (int i = 0; i < local_size; i++)
   {
      local_sum[0] += val[3 * i + 0] * val[3 * i + 0];
      local_sum[1] += val[3 * i + 1] * val[3 * i + 1];
      local_sum[2] += val[3 * i + 2] * val[3 * i + 2];
   }
   free(val);

   /* Compute global dot products */
   MPI_Allreduce(local_sum, global_sum, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

   /* Compute L2-norms */
   *norm_u = sqrt(global_sum[0]);
   *norm_v = sqrt(global_sum[1]);
   *norm_p = sqrt(global_sum[2]);
}

/*--------------------------------------------------------------------------
 * Discretization dispatch: routes the generic driver calls in main() to the
 * Q1-Q1 (stabilized, interleaved dofs, ghost-node exchange) or Q2-Q1
 * (Taylor-Hood, block dofs, halo-line exchange, pressure null space)
 * specific implementations selected with params->disc
 *--------------------------------------------------------------------------*/
enum
{
   SOLUTION_CURRENT = 0, /* current Newton iterate (U^k)     */
   SOLUTION_OLD     = 1  /* previous time step value (U^n-1) */
};

typedef struct
{
   LidCavityParams *params;
   DistMesh2D      *mesh;
   GhostData       *g_u_k;        /* Q1-Q1: ghost data for the current iterate */
   GhostData       *g_u_n;        /* Q1-Q1: ghost data for the previous time step */
   Q2Q1Ctx         *q2q1;         /* Q2-Q1: staggered grid context */
   int             *dofmap;       /* Q2-Q1 / RT0: dof type labels */
   HYPRE_Complex   *nullspace;    /* Q2-Q1: constant pressure null space mode */
   RT0Mesh         *rt0;          /* RT0/H(div): MPI-decomposed mesh (disc==2) */
   HYPRE_IJMatrix   rt0_G;        /* RT0: discrete gradient (ADS) */
   HYPRE_IJMatrix   rt0_C;        /* RT0: discrete curl (ADS) */
   HYPRE_IJVector   rt0_coord[3]; /* RT0: node coordinates (ADS) */
   HYPRE_IJMatrix   rt0_Mp;       /* RT0: P0 pressure mass (PCD Schur) */
   HYPRE_IJMatrix   rt0_Fp;       /* RT0: (nu+gamma) Mp (PCD Schur) */
} Discretization;

static const char *
DiscretizationDefaultConfig(const LidCavityParams *params)
{
   if (params->disc == 2) return default_config_rt0;
   if (params->dim == 3) return params->disc ? default_config_q2q1_3d : default_config_3d;
   return params->disc ? default_config_q2q1 : default_config;
}

static int
DiscretizationCreate(LidCavityParams *params, DistMesh2D *mesh, Discretization **disc_ptr)
{
   Discretization *disc = (Discretization *)calloc(1, sizeof(Discretization));

   disc->params = params;
   disc->mesh   = mesh;
   if (params->dim == 3)
   {
      if (params->disc == 2)
      {
         /* 3D RT0/H(div)+P0 (parallel): build the MPI-decomposed face/cell mesh,
          * span the dofs over the per-rank [faces | cells] block, and build the ADS
          * aux operators + PCD Schur once. */
         HYPRE_Real hh[3] = {mesh->h[0], mesh->h[1], mesh->hz3};
         rt0_mesh_create(MPI_COMM_WORLD, mesh->gdims, params->P, hh, &disc->rt0);
         mesh->dof_ilower = disc->rt0->dof_ilower;
         mesh->dof_iupper = disc->rt0->dof_iupper;
         BuildRT0AuxOps(disc->rt0, &disc->rt0_G, &disc->rt0_C, disc->rt0_coord);
         BuildRT0PCD(disc->rt0, 1.0 / params->Re, params->al_gamma, &disc->rt0_Mp,
                     &disc->rt0_Fp);
         HYPRE_Int nloc = disc->rt0->num_faces_local + disc->rt0->num_cells_local;
         disc->dofmap   = (int *)malloc((size_t)nloc * sizeof(int));
         for (HYPRE_Int i = 0; i < disc->rt0->num_faces_local; i++)
            disc->dofmap[i] = 0; /* velocity faces */
         for (HYPRE_Int i = disc->rt0->num_faces_local; i < nloc; i++)
            disc->dofmap[i] = 1; /* pressure cells */
         *disc_ptr = disc;
         return 0;
      }
      if (params->disc)
      {
         /* Serial 3D Q2-Q1: override dof bounds to 3*Nvel + Npre and build the
          * dofmap (vx,vy,vz over velocity nodes; p over pressure nodes) and the
          * constant-pressure null space (pressure is not pinned). */
         HYPRE_Int    Nx = mesh->gdims[0], Ny = mesh->gdims[1], Nz = mesh->gdims[2];
         HYPRE_BigInt Nvel  = (HYPRE_BigInt)(2 * Nx - 1) * (2 * Ny - 1) * (2 * Nz - 1);
         HYPRE_BigInt Npre  = (HYPRE_BigInt)Nx * Ny * Nz;
         HYPRE_BigInt ndofs = 3 * Nvel + Npre;
         mesh->dof_ilower   = 0;
         mesh->dof_iupper   = ndofs - 1;
         disc->dofmap       = (int *)malloc((size_t)ndofs * sizeof(int));
         disc->nullspace = (HYPRE_Complex *)calloc((size_t)ndofs, sizeof(HYPRE_Complex));
         for (HYPRE_BigInt vi = 0; vi < Nvel; vi++)
         {
            disc->dofmap[3 * vi + 0] = 0;
            disc->dofmap[3 * vi + 1] = 1;
            disc->dofmap[3 * vi + 2] = 2;
         }
         for (HYPRE_BigInt pi = 0; pi < Npre; pi++)
         {
            disc->dofmap[3 * Nvel + pi]    = 3;
            disc->nullspace[3 * Nvel + pi] = 1.0;
         }
      }
      /* else serial 3D Q1-Q1: dof bounds already set by CreateDistMesh3D. */
      *disc_ptr = disc;
      return 0;
   }
   if (params->disc)
   {
      if (CreateQ2Q1Ctx(mesh, params, &disc->q2q1))
      {
         free(disc);
         return 1;
      }
      mesh->dof_ilower = disc->q2q1->dof_ilower;
      mesh->dof_iupper = disc->q2q1->dof_iupper;

      HYPRE_BigInt nloc = 2 * disc->q2q1->Wv + disc->q2q1->Wp;
      disc->dofmap      = (int *)malloc((size_t)nloc * sizeof(int));
      disc->nullspace   = (HYPRE_Complex *)calloc((size_t)nloc, sizeof(HYPRE_Complex));
      for (HYPRE_BigInt i = 0; i < disc->q2q1->Wv; i++)
      {
         disc->dofmap[2 * i + 0] = 0;
         disc->dofmap[2 * i + 1] = 1;
      }
      for (HYPRE_BigInt i = 2 * disc->q2q1->Wv; i < nloc; i++)
      {
         disc->dofmap[i]    = 2;
         disc->nullspace[i] = 1.0;
      }
   }
   else
   {
      CreateGhostData(mesh, &disc->g_u_k);
      CreateGhostData(mesh, &disc->g_u_n);
   }

   *disc_ptr = disc;
   return 0;
}

static int
DiscretizationDestroy(Discretization **disc_ptr)
{
   Discretization *disc = *disc_ptr;
   if (!disc) return 0;
   DestroyGhostData(&disc->g_u_k);
   DestroyGhostData(&disc->g_u_n);
   DestroyQ2Q1Ctx(&disc->q2q1);
   if (disc->rt0_G) HYPRE_IJMatrixDestroy(disc->rt0_G);
   if (disc->rt0_C) HYPRE_IJMatrixDestroy(disc->rt0_C);
   if (disc->rt0_coord[0]) HYPRE_IJVectorDestroy(disc->rt0_coord[0]);
   if (disc->rt0_coord[1]) HYPRE_IJVectorDestroy(disc->rt0_coord[1]);
   if (disc->rt0_coord[2]) HYPRE_IJVectorDestroy(disc->rt0_coord[2]);
   if (disc->rt0_Mp) HYPRE_IJMatrixDestroy(disc->rt0_Mp);
   if (disc->rt0_Fp) HYPRE_IJMatrixDestroy(disc->rt0_Fp);
   if (disc->rt0) rt0_mesh_destroy(&disc->rt0);
   free(disc->dofmap);
   free(disc->nullspace);
   free(disc);
   *disc_ptr = NULL;
   return 0;
}

/* Make the off-rank solution values needed by the element loops available */
static int
DiscretizationExchangeGhosts(Discretization *disc, HYPRE_Real *u, int which)
{
   if (disc->params->dim == 3)
   {
      (void)u;
      (void)which; /* serial 3D: no ghost exchange */
      return 0;
   }
   if (disc->params->disc)
   {
      Q2Q1Ctx *ctx = disc->q2q1;

      if (which == SOLUTION_OLD)
      {
         return Q2Q1ExchangeHalo(disc->mesh, ctx, u, ctx->halo_col_n, ctx->halo_row_n,
                                 ctx->halo_cor_n);
      }
      return Q2Q1ExchangeHalo(disc->mesh, ctx, u, ctx->halo_col_k, ctx->halo_row_k,
                              ctx->halo_cor_k);
   }
   return ExchangeVectorGhosts(disc->mesh, u,
                               (which == SOLUTION_OLD) ? disc->g_u_n : disc->g_u_k);
}

/* Assemble the Newton system J ΔU = -R for the selected discretization */
static int
DiscretizationBuildNewtonSystem(Discretization *disc, HYPREDRV_t hypredrv,
                                HYPRE_Real *u_old, HYPRE_Real *u_now, HYPRE_IJMatrix *A,
                                HYPRE_IJVector *b, HYPRE_Real *res_norm)
{
   if (disc->params->dim == 3)
   {
      if (disc->params->disc == 2)
      {
         /* RT0 Oseen/Picard: nu=1/Re viscous, gamma=AL grad-div, dtinv=1/dt mass,
          * convection frozen at u_now; returns the correction residual + ||R||. */
         HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateBegin(hypredrv, "system", -1));
         int ierr = BuildRT0System(disc->rt0, 1.0 / disc->params->Re, 1.0,
                                   disc->params->al_gamma, 1.0 / disc->params->dt,
                                   disc->params->Re, u_now, u_old, A, b, res_norm);
         HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateEnd(hypredrv, "system", -1));
         return ierr;
      }
      if (disc->params->disc)
      {
         return BuildNewtonSystemQ2Q13D(hypredrv, disc->mesh, disc->params, u_old, u_now,
                                        A, b, res_norm);
      }
      return BuildNewtonSystem3D(hypredrv, disc->mesh, disc->params, u_old, u_now, A, b,
                                 res_norm);
   }
   if (disc->params->disc)
   {
      return BuildNewtonSystemQ2Q1(hypredrv, disc->mesh, disc->q2q1, disc->params, u_old,
                                   u_now, A, b, res_norm);
   }
   return BuildNewtonSystem(hypredrv, disc->mesh, disc->params, u_old, u_now, A, b,
                            res_norm, disc->g_u_n, disc->g_u_k);
}

/* Tell hypredrive about the dof types of the selected discretization */
static int
DiscretizationSetDofData(Discretization *disc, HYPREDRV_t hypredrv)
{
   if (disc->params->dim == 3 && disc->params->disc == 2)
   {
      /* 3D RT0: LOCAL block dofmap [faces=0 | cells=1] of size local ndof */
      HYPRE_Int nloc = disc->rt0->num_faces_local + disc->rt0->num_cells_local;
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetDofmap(hypredrv, nloc, disc->dofmap));
      return 0;
   }
   if (disc->params->dim == 3 && disc->params->disc)
   {
      /* Serial 3D Q2-Q1: explicit dofmap (vx,vy,vz over velocity nodes, p over
       * pressure nodes) built in DiscretizationCreate */
      HYPRE_Int Nx = disc->mesh->gdims[0], Ny = disc->mesh->gdims[1],
                Nz       = disc->mesh->gdims[2];
      HYPRE_BigInt Nvel  = (HYPRE_BigInt)(2 * Nx - 1) * (2 * Ny - 1) * (2 * Nz - 1);
      HYPRE_BigInt ndofs = 3 * Nvel + (HYPRE_BigInt)Nx * Ny * Nz;
      HYPREDRV_SAFE_CALL(
         HYPREDRV_LinearSystemSetDofmap(hypredrv, (int)ndofs, disc->dofmap));
   }
   else if (disc->params->dim == 3)
   {
      /* Serial 3D Q1-Q1: 4 interleaved dofs/node (vx, vy, vz, p) */
      HYPREDRV_SAFE_CALL(
         HYPREDRV_LinearSystemSetInterleavedDofmap(hypredrv, disc->mesh->local_size, 4));
   }
   else if (disc->params->disc)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetDofmap(
         hypredrv, (int)(2 * disc->q2q1->Wv + disc->q2q1->Wp), disc->dofmap));
   }
   else
   {
      HYPREDRV_SAFE_CALL(
         HYPREDRV_LinearSystemSetInterleavedDofmap(hypredrv, disc->mesh->local_size, 3));
   }
   return 0;
}

/* Register null space modes, if any; must be called after the matrix is set.
   The Q2-Q1 pressure is not pinned, so hypredrive projects out its constant
   mode, fixing the pressure gauge. Q1-Q1 pins the pressure instead. */
static int
DiscretizationSetNullSpace(Discretization *disc, HYPREDRV_t hypredrv)
{
   if (disc->params->dim == 3 && disc->params->disc == 1)
   {
      HYPRE_Int Nx = disc->mesh->gdims[0], Ny = disc->mesh->gdims[1],
                Nz       = disc->mesh->gdims[2];
      HYPRE_BigInt Nvel  = (HYPRE_BigInt)(2 * Nx - 1) * (2 * Ny - 1) * (2 * Nz - 1);
      HYPRE_BigInt ndofs = 3 * Nvel + (HYPRE_BigInt)Nx * Ny * Nz;
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxVectorFromArray(
         hypredrv, HYPREDRV_AUX_VEC_NULLSPACE, (int)ndofs, 1, disc->nullspace));
   }
   else if (disc->params->disc == 1)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxVectorFromArray(
         hypredrv, HYPREDRV_AUX_VEC_NULLSPACE, (int)(2 * disc->q2q1->Wv + disc->q2q1->Wp),
         1, disc->nullspace));
   }
   return 0;
}

/* L2 norms of the (u, v, p) components of a vector */
static void
DiscretizationComputeNorms(Discretization *disc, HYPRE_IJVector b, double *norm_u,
                           double *norm_v, double *norm_p)
{
#if defined(HYPRE_USING_GPU)
   /* IJVectorGetValues expects its output in the vector's memory space.
    * The host norm calculation is the last use of this right-hand side. */
#if defined(HYPRE_RELEASE_NUMBER) &&                                   \
   (HYPRE_RELEASE_NUMBER > 23200 ||                                    \
    (HYPRE_RELEASE_NUMBER == 23200 && defined(HYPRE_DEVELOP_NUMBER) && \
     HYPRE_DEVELOP_NUMBER >= 24))
   HYPRE_IJVectorMigrate(b, HYPRE_MEMORY_HOST);
#else
   void *b_obj = NULL;
   HYPRE_IJVectorGetObject(b, &b_obj);
   if (b_obj) hypre_ParVectorMigrate((hypre_ParVector *)b_obj, HYPRE_MEMORY_HOST);
#endif
#endif
   if (disc->params->dim == 3 && disc->params->disc == 2)
   {
      /* RT0: split the residual into face (velocity) and cell (pressure) norms,
       * using the LOCAL values classified by the local dofmap, then reduce. */
      HYPRE_Int      nloc = disc->rt0->num_faces_local + disc->rt0->num_cells_local;
      HYPRE_Complex *val  = (HYPRE_Complex *)malloc((size_t)nloc * sizeof(HYPRE_Complex));
      HYPRE_IJVectorGetValues(b, nloc, NULL, val);
      double sf = 0, sp = 0, gf = 0, gp = 0;
      for (HYPRE_Int i = 0; i < nloc; i++)
      {
         if (disc->dofmap[i] == 0) sf += val[i] * val[i];
         else sp += val[i] * val[i];
      }
      free(val);
      MPI_Allreduce(&sf, &gf, 1, MPI_DOUBLE, MPI_SUM, disc->rt0->cart_comm);
      MPI_Allreduce(&sp, &gp, 1, MPI_DOUBLE, MPI_SUM, disc->rt0->cart_comm);
      *norm_u = sqrt(gf);
      *norm_v = 0.0;
      *norm_p = sqrt(gp);
      return;
   }
   if (disc->params->dim == 3 && disc->params->disc)
   {
      /* Serial 3D Q2-Q1: vel (vx,vy,vz) interleaved over Nvel nodes, then Npre p */
      HYPRE_Int Nx = disc->mesh->gdims[0], Ny = disc->mesh->gdims[1],
                Nz         = disc->mesh->gdims[2];
      HYPRE_BigInt   Nvel  = (HYPRE_BigInt)(2 * Nx - 1) * (2 * Ny - 1) * (2 * Nz - 1);
      HYPRE_BigInt   Npre  = (HYPRE_BigInt)Nx * Ny * Nz;
      HYPRE_BigInt   ndofs = 3 * Nvel + Npre;
      HYPRE_Complex *val = (HYPRE_Complex *)malloc((size_t)ndofs * sizeof(HYPRE_Complex));
      HYPRE_IJVectorGetValues(b, (HYPRE_Int)ndofs, NULL, val);
      double su = 0, sv = 0, sp = 0;
      for (HYPRE_BigInt i = 0; i < Nvel; i++)
      {
         su += val[3 * i + 0] * val[3 * i + 0];
         sv += val[3 * i + 1] * val[3 * i + 1];
      }
      for (HYPRE_BigInt i = 0; i < Npre; i++) sp += val[3 * Nvel + i] * val[3 * Nvel + i];
      free(val);
      *norm_u = sqrt(su);
      *norm_v = sqrt(sv);
      *norm_p = sqrt(sp);
      return;
   }
   if (disc->params->dim == 3)
   {
      /* Serial 3D Q1-Q1: 4 dofs/node (vx,vy,vz,p); report L2(vx), L2(vy), L2(p) */
      HYPRE_Int      n = disc->mesh->local_size;
      HYPRE_Complex *val =
         (HYPRE_Complex *)malloc((size_t)(4 * n) * sizeof(HYPRE_Complex));
      HYPRE_IJVectorGetValues(b, 4 * n, NULL, val);
      double su = 0, sv = 0, sp = 0;
      for (HYPRE_Int i = 0; i < n; i++)
      {
         su += val[4 * i + 0] * val[4 * i + 0];
         sv += val[4 * i + 1] * val[4 * i + 1];
         sp += val[4 * i + 3] * val[4 * i + 3];
      }
      free(val);
      *norm_u = sqrt(su);
      *norm_v = sqrt(sv);
      *norm_p = sqrt(sp);
      return;
   }
   if (disc->params->disc)
   {
      ComputeComponentNormsQ2Q1(b, disc->q2q1, norm_u, norm_v, norm_p);
   }
   else
   {
      ComputeComponentNorms(b, disc->mesh->local_size, norm_u, norm_v, norm_p);
   }
}

/* Discrete kinetic energy (0.5 * sum |u_i|^2 * dV over the velocity nodes), a
   solution observable comparable between discretizations at matched velocity
   grids: Q2-Q1 with an N x N pressure grid and Q1-Q1 with (2N-1) x (2N-1)
   nodes share the same velocity grid */
static double
DiscretizationKineticEnergy(Discretization *disc, const HYPRE_Real *u)
{
   DistMesh2D *mesh      = disc->mesh;
   double      local_sum = 0.0, global_sum = 0.0;
   double      dV;

   if (disc->params->dim == 3 && disc->params->disc == 2)
   {
      /* RT0: reconstruct cell-centre velocity from face DOFs (parallel reduce) */
      return rt0_kinetic_energy(disc->rt0, u);
   }
   if (disc->params->dim == 3 && disc->params->disc)
   {
      /* Q2-Q1: velocity (vx,vy,vz) over Nvel nodes; spacing is h/2 */
      HYPRE_Int    Nx = mesh->gdims[0], Ny = mesh->gdims[1], Nz = mesh->gdims[2];
      HYPRE_BigInt Nvel = (HYPRE_BigInt)(2 * Nx - 1) * (2 * Ny - 1) * (2 * Nz - 1);
      for (HYPRE_BigInt i = 0; i < Nvel; i++)
         local_sum += u[3 * i + 0] * u[3 * i + 0] + u[3 * i + 1] * u[3 * i + 1] +
                      u[3 * i + 2] * u[3 * i + 2];
      dV = 0.125 * mesh->h[0] * mesh->h[1] * mesh->hz3;
      MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      return 0.5 * global_sum * dV;
   }
   if (disc->params->dim == 3)
   {
      for (HYPRE_Int i = 0; i < mesh->local_size; i++)
      {
         local_sum += u[4 * i + 0] * u[4 * i + 0] + u[4 * i + 1] * u[4 * i + 1] +
                      u[4 * i + 2] * u[4 * i + 2];
      }
      dV = mesh->h[0] * mesh->h[1] * mesh->hz3;
      MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      return 0.5 * global_sum * dV;
   }

   if (disc->params->disc)
   {
      Q2Q1Ctx *ctx = disc->q2q1;

      for (HYPRE_BigInt i = 0; i < ctx->Wv; i++)
      {
         local_sum += u[2 * i + 0] * u[2 * i + 0] + u[2 * i + 1] * u[2 * i + 1];
      }
      dV = 0.25 * mesh->h[0] * mesh->h[1]; /* the velocity node spacing is h / 2 */
   }
   else
   {
      for (HYPRE_Int i = 0; i < mesh->local_size; i++)
      {
         local_sum += u[3 * i + 0] * u[3 * i + 0] + u[3 * i + 1] * u[3 * i + 1];
      }
      dV = mesh->h[0] * mesh->h[1];
   }
   MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

   return 0.5 * global_sum * dV;
}

/*--------------------------------------------------------------------------
 * Compute divergence of velocity field: div(u) = du/dx + dv/dy
 * Uses central differences; ghost must hold the exchanged halo of u_vec.
 * Returns divergence at local nodes (caller must free the returned array).
 *--------------------------------------------------------------------------*/
double *
ComputeDivergence(DistMesh2D *mesh, LidCavityParams *params, HYPRE_Real *u_vec,
                  GhostData *ghost)
{
   int            nx      = mesh->nlocal[0];
   int            ny      = mesh->nlocal[1];
   HYPRE_Int     *gdims   = mesh->gdims;
   HYPRE_Int     *p       = mesh->coords;
   HYPRE_BigInt **pstarts = mesh->pstarts;

   double hx = params->L[0] / (gdims[0] - 1);
   double hy = params->L[1] / (gdims[1] - 1);

   /* Allocate divergence array for local nodes */
   double *div_u = (double *)calloc((size_t)(nx * ny), sizeof(double));

   for (int ly = 0; ly < ny; ly++)
   {
      for (int lx = 0; lx < nx; lx++)
      {
         /* Global coordinates */
         int gx = (int)pstarts[0][p[0]] + lx;
         int gy = (int)pstarts[1][p[1]] + ly;

         /* Skip global boundary nodes - div(u) not enforced there */
         if (gx == 0 || gx == gdims[0] - 1 || gy == 0 || gy == gdims[1] - 1)
         {
            div_u[ly * nx + lx] = 0.0;
            continue;
         }

         double u_l, u_r, v_b, v_t;
         int    idx_c = (ly * nx + lx) * 3;

         /* Get u values for du/dx (left and right neighbors) */
         if (lx > 0)
         {
            u_l = u_vec[(ly * nx + (lx - 1)) * 3 + 0];
         }
         else if (ghost->recv_bufs[0]) /* Left neighbor */
         {
            u_l = ghost->recv_bufs[0][ly * 3 + 0];
         }
         else
         {
            u_l = u_vec[idx_c + 0]; /* Fallback (shouldn't happen for interior) */
         }

         if (lx < nx - 1)
         {
            u_r = u_vec[(ly * nx + (lx + 1)) * 3 + 0];
         }
         else if (ghost->recv_bufs[1]) /* Right neighbor */
         {
            u_r = ghost->recv_bufs[1][ly * 3 + 0];
         }
         else
         {
            u_r = u_vec[idx_c + 0]; /* Fallback */
         }

         /* Get v values for dv/dy (bottom and top neighbors) */
         if (ly > 0)
         {
            v_b = u_vec[((ly - 1) * nx + lx) * 3 + 1];
         }
         else if (ghost->recv_bufs[2]) /* Bottom neighbor */
         {
            v_b = ghost->recv_bufs[2][lx * 3 + 1];
         }
         else
         {
            v_b = u_vec[idx_c + 1]; /* Fallback */
         }

         if (ly < ny - 1)
         {
            v_t = u_vec[((ly + 1) * nx + lx) * 3 + 1];
         }
         else if (ghost->recv_bufs[3]) /* Top neighbor */
         {
            v_t = ghost->recv_bufs[3][lx * 3 + 1];
         }
         else
         {
            v_t = u_vec[idx_c + 1]; /* Fallback */
         }

         /* Central differences */
         double du_dx = (u_r - u_l) / (2.0 * hx);
         double dv_dy = (v_t - v_b) / (2.0 * hy);

         div_u[ly * nx + lx] = du_dx + dv_dy;
      }
   }

   return div_u;
}

int
BuildNewtonSystem(HYPREDRV_t hypredrv, DistMesh2D *mesh, LidCavityParams *params,
                  HYPRE_Real     *u_prev_time,    /* u at n */
                  HYPRE_Real     *u_current_iter, /* u at k */
                  HYPRE_IJMatrix *J_ptr, HYPRE_IJVector *R_ptr, HYPRE_Real *res_norm,
                  GhostData *g_u_n, GhostData *g_u_k)
{
   HYPRE_IJMatrix A;
   HYPRE_IJVector b;

   const HYPRE_Int *p       = &mesh->coords[0];
   const HYPRE_Int *gdims   = &mesh->gdims[0];
   HYPRE_BigInt   **pstarts = &mesh->pstarts[0];

   HYPRE_BigInt       node_ilower      = mesh->ilower;
   HYPRE_BigInt       node_iupper      = mesh->iupper;
   HYPRE_BigInt       dof_ilower       = mesh->dof_ilower;
   HYPRE_BigInt       dof_iupper       = mesh->dof_iupper;
   const HYPRE_BigInt global_num_nodes = (HYPRE_BigInt)gdims[0] * (HYPRE_BigInt)gdims[1];
   const HYPRE_BigInt global_num_dofs  = 3 * global_num_nodes;

   HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateBegin(hypredrv, "system", -1));

   /* Create IJ objects */
   HYPRE_IJMatrixCreate(MPI_COMM_WORLD, dof_ilower, dof_iupper, dof_ilower, dof_iupper,
                        &A);
   HYPRE_IJVectorCreate(MPI_COMM_WORLD, dof_ilower, dof_iupper, &b);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);

   /* Set row sizes: conservative upper bound 27 per row (9 nodes x 3 dof) */
   HYPRE_Int  local_dofs = 3 * mesh->local_size;
   HYPRE_Int *nnzrow     = (HYPRE_Int *)calloc((size_t)local_dofs, sizeof(HYPRE_Int));
   for (int r = 0; r < local_dofs; r++) nnzrow[r] = 27;
   HYPRE_IJMatrixSetRowSizes(A, nnzrow);
   free(nnzrow);

   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

   /* Element sizes (physical domain) */
   HYPRE_Real       hx      = params->L[0] / (gdims[0] - 1);
   HYPRE_Real       hy      = params->L[1] / (gdims[1] - 1);
   const HYPRE_Real Jinv[2] = {2.0 / hx, 2.0 / hy};
   const HYPRE_Real detJ    = (hx * hy) / 4.0;

   HYPRE_BigInt gx_lo = (pstarts[0][p[0]] > 0) ? (pstarts[0][p[0]] - 1) : 0;
   HYPRE_BigInt gx_hi =
      (pstarts[0][p[0] + 1] < gdims[0]) ? pstarts[0][p[0] + 1] : (gdims[0] - 1);
   HYPRE_BigInt gy_lo = (pstarts[1][p[1]] > 0) ? (pstarts[1][p[1]] - 1) : 0;
   HYPRE_BigInt gy_hi =
      (pstarts[1][p[1] + 1] < gdims[1]) ? pstarts[1][p[1] + 1] : (gdims[1] - 1);

   /* Batch assembly buffers - accumulate across elements, flush when full */
   const int     max_rows = params->max_rows_per_call;
   const int     max_nnz  = max_rows * 27; /* Conservative: 27 nnz per row max */
   HYPRE_BigInt *batch_rows =
      (HYPRE_BigInt *)malloc((size_t)max_rows * sizeof(HYPRE_BigInt));
   HYPRE_Int    *batch_ncols = (HYPRE_Int *)malloc((size_t)max_rows * sizeof(HYPRE_Int));
   HYPRE_BigInt *batch_cols =
      (HYPRE_BigInt *)malloc((size_t)max_nnz * sizeof(HYPRE_BigInt));
   HYPRE_Real   *batch_vals = (HYPRE_Real *)malloc((size_t)max_nnz * sizeof(HYPRE_Real));
   HYPRE_BigInt *rhs_rows =
      (HYPRE_BigInt *)malloc((size_t)max_rows * sizeof(HYPRE_BigInt));
   HYPRE_Real *rhs_vals    = (HYPRE_Real *)malloc((size_t)max_rows * sizeof(HYPRE_Real));
   int         batch_nrows = 0;
   int         batch_nnz   = 0;
   int         rhs_count   = 0;

   for (HYPRE_BigInt gy = gy_lo; gy < gy_hi; gy++)
   {
      for (HYPRE_BigInt gx = gx_lo; gx < gx_hi; gx++)
      {
         // Element loop
         HYPRE_Real K_elem[12][12] = {{0}}; /* Full element Jacobian */
         HYPRE_Real R_elem[12]     = {0};   /* Full element residual */

         HYPRE_Real u_k_e[12]; /* u and p at current Newton iter (element) */
         HYPRE_Real u_n_e[12]; /* u and p at previous time step (element) */
         HYPRE_Real u_quad[2]; /* interpolated velocity at quadrature point */
         (void)u_quad;         /* Reserved for future use */
         HYPRE_BigInt node_gid[4];
         HYPRE_BigInt dof_gid[12];

         HYPRE_BigInt ng[4][2] = {{gx, gy}, {gx + 1, gy}, {gx + 1, gy + 1}, {gx, gy + 1}};
         for (int a = 0; a < 4; a++)
         {
            HYPRE_Int owner_bc[2];
            for (int d = 0; d < 2; d++)
            {
               HYPRE_Int     pd = mesh->pdims[d];
               HYPRE_BigInt *ps = mesh->pstarts[d];
               HYPRE_BigInt  cg = ng[a][d];
               HYPRE_Int     bd = 0;
               while ((bd + 1) < pd && cg >= ps[bd + 1]) bd++;
               owner_bc[d] = bd;
            }
            node_gid[a] = grid2idx(ng[a], owner_bc, gdims, pstarts);
            /* Sanity check: global IDs must be within [0, global_num_nodes) */
            if (node_gid[a] < 0 || node_gid[a] >= global_num_nodes)
            {
               printf(
                  "[rank %d coords %d,%d] ERROR: node_gid out of range: node_gid=%lld "
                  "global_num_nodes=%lld (gx=%lld gy=%lld owner_bc=%d,%d)\n",
                  (int)mesh->mypid, (int)mesh->coords[0], (int)mesh->coords[1],
                  (long long)node_gid[a], (long long)global_num_nodes,
                  (long long)ng[a][0], (long long)ng[a][1], (int)owner_bc[0],
                  (int)owner_bc[1]);
               MPI_Abort(mesh->cart_comm, -1);
            }
            dof_gid[3 * a + 0] = 3 * node_gid[a] + 0;
            dof_gid[3 * a + 1] = 3 * node_gid[a] + 1;
            dof_gid[3 * a + 2] = 3 * node_gid[a] + 2;
            /* Sanity check: global DOF IDs must be within [0, global_num_dofs) */
            for (int d = 0; d < 3; d++)
            {
               HYPRE_BigInt gid = dof_gid[3 * a + d];
               if (gid < 0 || gid >= global_num_dofs)
               {
                  printf(
                     "[rank %d coords %d,%d] ERROR: dof_gid out of range: dof_gid=%lld "
                     "global_num_dofs=%lld (node_gid=%lld)\n",
                     (int)mesh->mypid, (int)mesh->coords[0], (int)mesh->coords[1],
                     (long long)gid, (long long)global_num_dofs, (long long)node_gid[a]);
                  MPI_Abort(mesh->cart_comm, -1);
               }
            }

            /* Gather the element's current and previous solution values: owned nodes
               from the local arrays, the others from the exchanged ghost buffers */
            HYPRE_BigInt local_node_idx = node_gid[a] - node_ilower;
            if (local_node_idx >= 0 && local_node_idx < (HYPRE_BigInt)mesh->local_size)
            {
               u_k_e[3 * a + 0] = u_current_iter[3 * local_node_idx + 0];
               u_k_e[3 * a + 1] = u_current_iter[3 * local_node_idx + 1];
               u_k_e[3 * a + 2] = u_current_iter[3 * local_node_idx + 2];

               u_n_e[3 * a + 0] = u_prev_time[3 * local_node_idx + 0];
               u_n_e[3 * a + 1] = u_prev_time[3 * local_node_idx + 1];
               u_n_e[3 * a + 2] = u_prev_time[3 * local_node_idx + 2];
            }
            else
            {
               int         lx    = (int)(ng[a][0] - pstarts[0][p[0]]);
               int         ly    = (int)(ng[a][1] - pstarts[1][p[1]]);
               int         nx    = (int)mesh->nlocal[0];
               int         ny    = (int)mesh->nlocal[1];
               HYPRE_Real *src_k = NULL;
               HYPRE_Real *src_n = NULL;
               int         off   = 0;

               if (lx == -1 && ly >= 0 && ly < ny)
               { // Left
                  src_k = g_u_k->recv_bufs[0];
                  src_n = g_u_n->recv_bufs[0];
                  off   = ly * 3;
               }
               else if (lx == nx && ly >= 0 && ly < ny)
               { // Right
                  src_k = g_u_k->recv_bufs[1];
                  src_n = g_u_n->recv_bufs[1];
                  off   = ly * 3;
               }
               else if (ly == -1 && lx >= 0 && lx < nx)
               { // Bottom
                  src_k = g_u_k->recv_bufs[2];
                  src_n = g_u_n->recv_bufs[2];
                  off   = lx * 3;
               }
               else if (ly == ny && lx >= 0 && lx < nx)
               { // Top
                  src_k = g_u_k->recv_bufs[3];
                  src_n = g_u_n->recv_bufs[3];
                  off   = lx * 3;
               }
               else if (lx == -1 && ly == -1)
               { // DL
                  src_k = g_u_k->recv_bufs[4];
                  src_n = g_u_n->recv_bufs[4];
                  off   = 0;
               }
               else if (lx == nx && ly == ny)
               { // TR
                  src_k = g_u_k->recv_bufs[5];
                  src_n = g_u_n->recv_bufs[5];
                  off   = 0;
               }
               else if (lx == -1 && ly == ny)
               { // TL
                  src_k = g_u_k->recv_bufs[6];
                  src_n = g_u_n->recv_bufs[6];
                  off   = 0;
               }
               else if (lx == nx && ly == -1)
               { // BR
                  src_k = g_u_k->recv_bufs[7];
                  src_n = g_u_n->recv_bufs[7];
                  off   = 0;
               }

               if (src_k)
               {
                  u_k_e[3 * a + 0] = src_k[off + 0];
                  u_k_e[3 * a + 1] = src_k[off + 1];
                  u_k_e[3 * a + 2] = src_k[off + 2];
                  u_n_e[3 * a + 0] = src_n[off + 0];
                  u_n_e[3 * a + 1] = src_n[off + 1];
                  u_n_e[3 * a + 2] = src_n[off + 2];
               }
               else
               {
                  u_k_e[3 * a + 0] = 0.0;
                  u_k_e[3 * a + 1] = 0.0;
                  u_k_e[3 * a + 2] = 0.0;
                  u_n_e[3 * a + 0] = 0.0;
                  u_n_e[3 * a + 1] = 0.0;
                  u_n_e[3 * a + 2] = 0.0;
               }
            }
         }

         /* Calculate element mean velocity magnitude and stabilization parameter tau_e */
         HYPRE_Real u_mean_e = 0.0, v_mean_e = 0.0;
         for (int a = 0; a < 4; a++)
         {
            u_mean_e += u_k_e[3 * a + 0];
            v_mean_e += u_k_e[3 * a + 1];
         }
         HYPRE_Real u_mag_e = sqrt(u_mean_e * u_mean_e + v_mean_e * v_mean_e) / 4.0;
         HYPRE_Real he      = sqrt(hx * hx + hy * hy); // Element characteristic length
         HYPRE_Real nu      = 1.0 / params->Re;
         HYPRE_Real tau_e_term1 = (2.0 / params->dt) * (2.0 / params->dt);
         HYPRE_Real tau_e_term2 = (2.0 * u_mag_e / he) * (2.0 * u_mag_e / he);
         HYPRE_Real tau_e_term3 = (4.0 * nu / (he * he)) * (4.0 * nu / (he * he));
         HYPRE_Real tau_e       = 1.0 / sqrt(tau_e_term1 + tau_e_term2 + tau_e_term3);

         for (int iy = 0; iy < 2; iy++)
         {
            for (int ix = 0; ix < 2; ix++)
            {
               // Quadrature loop
               HYPRE_Real xi  = gauss_x[ix];
               HYPRE_Real eta = gauss_x[iy];
               HYPRE_Real w   = gauss_w[ix] * gauss_w[iy] * detJ;

               HYPRE_Real N[4], dN_dxi[4], dN_deta[4];
               q1_shape_ref_2d(xi, eta, N, dN_dxi, dN_deta);

               HYPRE_Real dN_dx[4], dN_dy[4];
               for (int a = 0; a < 4; a++)
               {
                  dN_dx[a] = dN_dxi[a] * Jinv[0];
                  dN_dy[a] = dN_deta[a] * Jinv[1];
               }
               /* Interpolate solution values at quadrature point */
               HYPRE_Real u_k = 0.0, v_k = 0.0, p_k = 0.0;
               HYPRE_Real u_n = 0.0, v_n = 0.0;
               HYPRE_Real du_dx_k = 0.0, du_dy_k = 0.0, dv_dx_k = 0.0, dv_dy_k = 0.0;
               HYPRE_Real dp_dx_k = 0.0, dp_dy_k = 0.0;

               for (int a = 0; a < 4; a++)
               {
                  u_k += N[a] * u_k_e[3 * a + 0];
                  v_k += N[a] * u_k_e[3 * a + 1];
                  p_k += N[a] * u_k_e[3 * a + 2];

                  u_n += N[a] * u_n_e[3 * a + 0];
                  v_n += N[a] * u_n_e[3 * a + 1];

                  du_dx_k += dN_dx[a] * u_k_e[3 * a + 0];
                  du_dy_k += dN_dy[a] * u_k_e[3 * a + 0];
                  dv_dx_k += dN_dx[a] * u_k_e[3 * a + 1];
                  dv_dy_k += dN_dy[a] * u_k_e[3 * a + 1];
                  dp_dx_k += dN_dx[a] * u_k_e[3 * a + 2];
                  dp_dy_k += dN_dy[a] * u_k_e[3 * a + 2];
               }

               // Store current velocity at quadrature point for convenience
               u_quad[0] = u_k;
               u_quad[1] = v_k;

               /* Strong form residual components (for stabilization) */
               HYPRE_Real Res_x =
                  (u_k - u_n) / params->dt + (u_k * du_dx_k + v_k * du_dy_k) + dp_dx_k;
               HYPRE_Real Res_y =
                  (v_k - v_n) / params->dt + (u_k * dv_dx_k + v_k * dv_dy_k) + dp_dy_k;

               for (int a = 0; a < 4; a++)
               {
                  for (int b_idx = 0; b_idx < 4; b_idx++)
                  {
                     // Galerkin Jacobian contributions
                     // Time derivative: (1/dt) * M
                     K_elem[3 * a + 0][3 * b_idx + 0] += w * N[a] * N[b_idx] / params->dt;
                     K_elem[3 * a + 1][3 * b_idx + 1] += w * N[a] * N[b_idx] / params->dt;

                     // Viscous term: nu * grad(u) : grad(v)
                     K_elem[3 * a + 0][3 * b_idx + 0] +=
                        w * nu * (dN_dx[a] * dN_dx[b_idx] + dN_dy[a] * dN_dy[b_idx]);
                     K_elem[3 * a + 1][3 * b_idx + 1] +=
                        w * nu * (dN_dx[a] * dN_dx[b_idx] + dN_dy[a] * dN_dy[b_idx]);

                     // Augmented-Lagrangian grad-div term: gamma * (div u, div v).
                     // Consistent stabilization (vanishes for div-free u), so the
                     // converged solution is unchanged; it conditions the (1,1)
                     // block so the Schur complement ~ -(nu+gamma) Mp.
                     if (params->al_gamma > 0.0)
                     {
                        HYPRE_Real g = params->al_gamma;
                        K_elem[3 * a + 0][3 * b_idx + 0] +=
                           w * g * dN_dx[a] * dN_dx[b_idx];
                        K_elem[3 * a + 0][3 * b_idx + 1] +=
                           w * g * dN_dx[a] * dN_dy[b_idx];
                        K_elem[3 * a + 1][3 * b_idx + 0] +=
                           w * g * dN_dy[a] * dN_dx[b_idx];
                        K_elem[3 * a + 1][3 * b_idx + 1] +=
                           w * g * dN_dy[a] * dN_dy[b_idx];
                     }

                     // Convection term linearization (Newton)
                     // Part 1: (u_k * grad(delta u)) * test_func  [Picard part]
                     K_elem[3 * a + 0][3 * b_idx + 0] +=
                        w * (u_k * dN_dx[b_idx] + v_k * dN_dy[b_idx]) * N[a];
                     K_elem[3 * a + 1][3 * b_idx + 1] +=
                        w * (u_k * dN_dx[b_idx] + v_k * dN_dy[b_idx]) * N[a];

                     // Part 2: (delta u * grad(u_k)) * test_func  [Newton part]
                     // X-Momentum: (delta_u * du/dx + delta_v * du/dy) * test_func
                     K_elem[3 * a + 0][3 * b_idx + 0] +=
                        w * (N[b_idx] * du_dx_k) * N[a]; // d(conv)/du
                     K_elem[3 * a + 0][3 * b_idx + 1] +=
                        w * (N[b_idx] * du_dy_k) * N[a]; // d(conv)/dv

                     // Y-Momentum: (delta_u * dv/dx + delta_v * dv/dy) * test_func
                     K_elem[3 * a + 1][3 * b_idx + 0] +=
                        w * (N[b_idx] * dv_dx_k) * N[a]; // d(conv)/du
                     K_elem[3 * a + 1][3 * b_idx + 1] +=
                        w * (N[b_idx] * dv_dy_k) * N[a]; // d(conv)/dv

                     // Pressure-Velocity coupling (from -p div v and q div u)
                     K_elem[3 * a + 0][3 * b_idx + 2] -= w * dN_dx[a] * N[b_idx]; // du/dp
                     K_elem[3 * a + 1][3 * b_idx + 2] -= w * dN_dy[a] * N[b_idx]; // dv/dp
                     K_elem[3 * a + 2][3 * b_idx + 0] += w * N[a] * dN_dx[b_idx]; // dp/du
                     K_elem[3 * a + 2][3 * b_idx + 1] += w * N[a] * dN_dy[b_idx]; // dp/dv

                     // Stabilization Jacobian contributions (frozen tau_e and conv_vel in
                     // test func pert) d(R_mom_x)/d(u_b) * SUPG_test_func_x
                     K_elem[3 * a + 0][3 * b_idx + 0] +=
                        w * tau_e *
                        (N[b_idx] / params->dt + u_k * dN_dx[b_idx] +
                         v_k * dN_dy[b_idx]) *
                        (u_k * dN_dx[a] + v_k * dN_dy[a]);
                     // d(R_mom_x)/d(p_b) * SUPG_test_func_x
                     K_elem[3 * a + 0][3 * b_idx + 2] +=
                        w * tau_e * dN_dx[b_idx] * (u_k * dN_dx[a] + v_k * dN_dy[a]);

                     // d(R_mom_y)/d(v_b) * SUPG_test_func_y
                     K_elem[3 * a + 1][3 * b_idx + 1] +=
                        w * tau_e *
                        (N[b_idx] / params->dt + u_k * dN_dx[b_idx] +
                         v_k * dN_dy[b_idx]) *
                        (u_k * dN_dx[a] + v_k * dN_dy[a]);
                     // d(R_mom_y)/d(p_b) * SUPG_test_func_y
                     K_elem[3 * a + 1][3 * b_idx + 2] +=
                        w * tau_e * dN_dy[b_idx] * (u_k * dN_dx[a] + v_k * dN_dy[a]);

                     // d(R_mom_x)/d(u_b) * PSPG_test_func_x
                     K_elem[3 * a + 2][3 * b_idx + 0] +=
                        w * tau_e *
                        (N[b_idx] / params->dt + u_k * dN_dx[b_idx] +
                         v_k * dN_dy[b_idx]) *
                        dN_dx[a];
                     // d(R_mom_y)/d(v_b) * PSPG_test_func_y
                     K_elem[3 * a + 2][3 * b_idx + 1] +=
                        w * tau_e *
                        (N[b_idx] / params->dt + u_k * dN_dx[b_idx] +
                         v_k * dN_dy[b_idx]) *
                        dN_dy[a];
                     // d(R_mom_x)/d(p_b) * PSPG_test_func_x + d(R_mom_y)/d(p_b) *
                     // PSPG_test_func_y
                     K_elem[3 * a + 2][3 * b_idx + 2] +=
                        w * tau_e * (dN_dx[b_idx] * dN_dx[a] + dN_dy[b_idx] * dN_dy[a]);
                  }

                  // Galerkin Residual contributions
                  // Momentum x
                  R_elem[3 * a + 0] +=
                     w *
                     (N[a] * (u_k - u_n) / params->dt +
                      N[a] * (u_k * du_dx_k + v_k * du_dy_k) +
                      nu * (dN_dx[a] * du_dx_k + dN_dy[a] * du_dy_k) - dN_dx[a] * p_k);
                  // Momentum y
                  R_elem[3 * a + 1] +=
                     w *
                     (N[a] * (v_k - v_n) / params->dt +
                      N[a] * (u_k * dv_dx_k + v_k * dv_dy_k) +
                      nu * (dN_dx[a] * dv_dx_k + dN_dy[a] * dv_dy_k) - dN_dy[a] * p_k);
                  // Continuity
                  R_elem[3 * a + 2] += w * (N[a] * (du_dx_k + dv_dy_k));

                  // Augmented-Lagrangian grad-div residual: gamma (div u, div v)
                  if (params->al_gamma > 0.0)
                  {
                     HYPRE_Real divu = du_dx_k + dv_dy_k;
                     R_elem[3 * a + 0] += w * params->al_gamma * divu * dN_dx[a];
                     R_elem[3 * a + 1] += w * params->al_gamma * divu * dN_dy[a];
                  }

                  // Stabilization Residual contributions (SUPG + PSPG)
                  // SUPG for x-momentum
                  R_elem[3 * a + 0] +=
                     w * tau_e * (Res_x * (u_k * dN_dx[a] + v_k * dN_dy[a]));
                  // SUPG for y-momentum
                  R_elem[3 * a + 1] +=
                     w * tau_e * (Res_y * (u_k * dN_dx[a] + v_k * dN_dy[a]));
                  // PSPG for pressure
                  R_elem[3 * a + 2] += w * tau_e * (Res_x * dN_dx[a] + Res_y * dN_dy[a]);
               }
            }
         }

         /* Identify Dirichlet DOFs for this element */
         HYPRE_Int is_dirichlet[12] = {0};
         for (int a = 0; a < 4; a++)
         {
            HYPRE_BigInt gx_local = ng[a][0];
            HYPRE_BigInt gy_local = ng[a][1];
            /* Lid (u = 1, v = 0) and walls (u = v = 0) both fix the velocity */
            HYPRE_Int on_boundary = gx_local == 0 || gx_local == gdims[0] - 1 ||
                                    gy_local == 0 || gy_local == gdims[1] - 1;

            if (gx_local == 0 && gy_local == 0)
            {
               // Pressure reference node: p is Dirichlet-like (constrained)
               is_dirichlet[3 * a + 2] = 1;
            }

            if (on_boundary)
            {
               is_dirichlet[3 * a + 0] = 1; // u is Dirichlet
               is_dirichlet[3 * a + 1] = 1; // v is Dirichlet
            }
         }

         /* Accumulate element contributions into batch buffers */
         for (int i = 0; i < 12; i++)
         {
            if (is_dirichlet[i]) continue; /* Skip Dirichlet rows */
            if (dof_gid[i] < dof_ilower || dof_gid[i] > dof_iupper)
               continue; /* Only own rows */

            /* Check if batch is full - flush before adding */
            int row_nnz = 0;
            for (int j = 0; j < 12; j++)
               if (K_elem[i][j] != 0.0) row_nnz++;

            if (batch_nrows >= max_rows || batch_nnz + row_nnz > max_nnz)
            {
               /* Flush matrix batch */
               if (batch_nrows > 0)
               {
                  HYPRE_IJMatrixAddToValues(A, batch_nrows, batch_ncols, batch_rows,
                                            batch_cols, batch_vals);
               }
               /* Flush RHS batch */
               if (rhs_count > 0)
               {
                  HYPRE_IJVectorAddToValues(b, rhs_count, rhs_rows, rhs_vals);
               }
               batch_nrows = 0;
               batch_nnz   = 0;
               rhs_count   = 0;
            }

            /* Add row to batch */
            batch_rows[batch_nrows] = dof_gid[i];
            int row_ncols           = 0;
            for (int j = 0; j < 12; j++)
            {
               if (K_elem[i][j] != 0.0)
               {
                  batch_cols[batch_nnz] = dof_gid[j];
                  batch_vals[batch_nnz] = K_elem[i][j];
                  batch_nnz++;
                  row_ncols++;
               }
            }
            batch_ncols[batch_nrows] = row_ncols;
            batch_nrows++;

            if (R_elem[i] != 0.0)
            {
               rhs_rows[rhs_count] = dof_gid[i];
               rhs_vals[rhs_count] = -R_elem[i]; /* Newton RHS is -Residual */
               rhs_count++;
            }
         }
      }
   }

   /* Flush remaining batch */
   if (batch_nrows > 0)
   {
      HYPRE_IJMatrixAddToValues(A, batch_nrows, batch_ncols, batch_rows, batch_cols,
                                batch_vals);
   }
   if (rhs_count > 0)
   {
      HYPRE_IJVectorAddToValues(b, rhs_count, rhs_rows, rhs_vals);
   }

   free(batch_rows);
   free(batch_ncols);
   free(batch_cols);
   free(batch_vals);
   free(rhs_rows);
   free(rhs_vals);

   // Apply boundary conditions: Set Dirichlet rows to identity with prescribed RHS
   for (HYPRE_BigInt i = node_ilower; i <= node_iupper; i++)
   {
      HYPRE_BigInt gcoords[2];
      get_global_coords(i, mesh, gcoords);

      HYPRE_Int boundary_type = 0; // 0: interior, 1: wall, 2: lid

      if (gcoords[1] == gdims[1] - 1 && gcoords[0] != 0 && gcoords[0] != gdims[0] - 1)
      {
         boundary_type = 2; // Lid (top, excluding corners): u = profile, v = 0
      }
      else if (gcoords[0] == 0 || gcoords[0] == gdims[0] - 1 || gcoords[1] == 0)
      {
         boundary_type = 1; // Wall (left, right, bottom, top corners): u = 0, v = 0
      }

      // Fix pressure at a reference node (e.g., global (0,0))
      if (gcoords[0] == 0 && gcoords[1] == 0)
      {
         HYPRE_BigInt row        = 3 * i + 2; // Pressure DOF
         HYPRE_Real   val_matrix = 1.0;
         HYPRE_Real   val_vector = 0.0; // p = 0
         HYPRE_Int    ncols      = 1;
         HYPRE_IJMatrixSetValues(A, 1, &ncols, &row, &row, &val_matrix);
         HYPRE_IJVectorSetValues(b, 1, &row, &val_vector);
      }

      if (boundary_type > 0)
      {
         for (int j = 0; j < 2; j++) // Apply to u and v components
         {
            HYPRE_BigInt row        = 3 * i + j; // u or v DOF (global DOF ID)
            HYPRE_Real   val_matrix = 1.0;
            HYPRE_Real   u_bc       = 0.0; // Default to 0 for walls

            if (boundary_type == 2 && j == 0) // Lid, u-component
            {
               u_bc = LidVelocity(params, (HYPRE_Real)gcoords[0] / (gdims[0] - 1));
            }

            // Convert global node ID to local index for accessing u_current_iter
            HYPRE_BigInt local_node_idx = i - node_ilower;
            HYPRE_BigInt local_dof_idx  = 3 * local_node_idx + j;

            // Compute residual: R = u_BC - u_current
            HYPRE_Real u_current  = u_current_iter[local_dof_idx];
            HYPRE_Real val_vector = u_bc - u_current;

            // Set diagonal of Jacobian to 1 and RHS to u_BC - u_current
            HYPRE_Int ncols = 1;
            HYPRE_IJMatrixSetValues(A, 1, &ncols, &row, &row, &val_matrix);
            HYPRE_IJVectorSetValues(b, 1, &row, &val_vector);
         }
      }
   }

   /* Finalize assembly after all values (including Dirichlet rows) are set */
   return NewtonSystemFinish(hypredrv, A, b, J_ptr, R_ptr, res_norm);
}

/*--------------------------------------------------------------------------
 * Serial 3D Q1-Q1 Newton system (8-node trilinear hex, PSPG/SUPG stabilized).
 *
 * Mirrors the 2D BuildNewtonSystem but for a single-block serial 3D mesh
 * (np == 1, no ghost exchange). DOFs per node: 4 (vx, vy, vz, p); node global
 * id = grid2idx3d(i,j,k); dof id = 4*node + comp. Solution arrays
 * (u_current_iter at iterate k, u_prev_time at step n) are laid out as
 * 4*node + comp. Lid is the interior of the top face (k = Nz-1), driving u_x=1;
 * the other five faces (and the lid's bounding edges) are no-slip; pressure is
 * pinned at node (0,0,0).
 *--------------------------------------------------------------------------*/
int
BuildNewtonSystem3D(HYPREDRV_t hypredrv, DistMesh2D *mesh, LidCavityParams *params,
                    HYPRE_Real     *u_prev_time,    /* u at n */
                    HYPRE_Real     *u_current_iter, /* u at k */
                    HYPRE_IJMatrix *J_ptr, HYPRE_IJVector *R_ptr, HYPRE_Real *res_norm)
{
   HYPRE_IJMatrix A;
   HYPRE_IJVector b;

   const HYPRE_Int   *gdims = &mesh->gdims[0];
   const HYPRE_Int    Nx = gdims[0], Ny = gdims[1], Nz = gdims[2];
   const HYPRE_BigInt dof_ilower = mesh->dof_ilower;
   const HYPRE_BigInt dof_iupper = mesh->dof_iupper;
   const HYPRE_BigInt global_num_nodes =
      (HYPRE_BigInt)Nx * (HYPRE_BigInt)Ny * (HYPRE_BigInt)Nz;
   const HYPRE_BigInt global_num_dofs = 4 * global_num_nodes;
   (void)global_num_dofs;

   HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateBegin(hypredrv, "system", -1));

   HYPRE_IJMatrixCreate(MPI_COMM_WORLD, dof_ilower, dof_iupper, dof_ilower, dof_iupper,
                        &A);
   HYPRE_IJVectorCreate(MPI_COMM_WORLD, dof_ilower, dof_iupper, &b);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);

   /* Row bound: a node couples to 27 nodes (3x3x3 stencil) x 4 dof = 108 */
   HYPRE_Int  local_dofs = 4 * mesh->local_size;
   HYPRE_Int *nnzrow     = (HYPRE_Int *)calloc((size_t)local_dofs, sizeof(HYPRE_Int));
   for (int r = 0; r < local_dofs; r++) nnzrow[r] = 108;
   HYPRE_IJMatrixSetRowSizes(A, nnzrow);
   free(nnzrow);

   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

   const HYPRE_Real hx      = params->L[0] / (Nx - 1);
   const HYPRE_Real hy      = params->L[1] / (Ny - 1);
   const HYPRE_Real hz      = params->L[2] / (Nz - 1);
   const HYPRE_Real Jinv[3] = {2.0 / hx, 2.0 / hy, 2.0 / hz};
   const HYPRE_Real detJ    = (hx * hy * hz) / 8.0;
   const HYPRE_Real nu      = 1.0 / params->Re;
   const HYPRE_Real he      = sqrt(hx * hx + hy * hy + hz * hz);

   /* Local hex node offsets (i,j,k) matching hex_sgn ordering */
   const int hoff[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                           {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};

   for (HYPRE_BigInt gz = 0; gz < Nz - 1; gz++)
   {
      for (HYPRE_BigInt gy = 0; gy < Ny - 1; gy++)
      {
         for (HYPRE_BigInt gx = 0; gx < Nx - 1; gx++)
         {
            HYPRE_Real   K_elem[32][32] = {{0}};
            HYPRE_Real   R_elem[32]     = {0};
            HYPRE_Real   u_k_e[32], u_n_e[32];
            HYPRE_BigInt node_gid[8];
            HYPRE_BigInt dof_gid[32];
            HYPRE_BigInt ng[8][3];

            for (int a = 0; a < 8; a++)
            {
               ng[a][0]    = gx + hoff[a][0];
               ng[a][1]    = gy + hoff[a][1];
               ng[a][2]    = gz + hoff[a][2];
               node_gid[a] = grid2idx3d(ng[a][0], ng[a][1], ng[a][2], Nx, Ny);
               for (int d = 0; d < 4; d++) dof_gid[4 * a + d] = 4 * node_gid[a] + d;

               HYPRE_BigInt off = 4 * node_gid[a]; /* serial: local == global */
               for (int d = 0; d < 4; d++)
               {
                  u_k_e[4 * a + d] = u_current_iter[off + d];
                  u_n_e[4 * a + d] = u_prev_time[off + d];
               }
            }

            /* Element-mean velocity magnitude and SUPG/PSPG tau_e */
            HYPRE_Real um = 0.0, vm = 0.0, wm = 0.0;
            for (int a = 0; a < 8; a++)
            {
               um += u_k_e[4 * a + 0];
               vm += u_k_e[4 * a + 1];
               wm += u_k_e[4 * a + 2];
            }
            HYPRE_Real u_mag_e = sqrt(um * um + vm * vm + wm * wm) / 8.0;
            HYPRE_Real t1      = (2.0 / params->dt) * (2.0 / params->dt);
            HYPRE_Real t2      = (2.0 * u_mag_e / he) * (2.0 * u_mag_e / he);
            HYPRE_Real t3      = (4.0 * nu / (he * he)) * (4.0 * nu / (he * he));
            HYPRE_Real tau_e   = 1.0 / sqrt(t1 + t2 + t3);

            for (int iz = 0; iz < 2; iz++)
               for (int iy = 0; iy < 2; iy++)
                  for (int ix = 0; ix < 2; ix++)
                  {
                     HYPRE_Real xi = gauss_x[ix], eta = gauss_x[iy], zeta = gauss_x[iz];
                     HYPRE_Real w = gauss_w[ix] * gauss_w[iy] * gauss_w[iz] * detJ;

                     HYPRE_Real N[8], dNr[8], dNs[8], dNt[8];
                     q1_shape_ref_3d(xi, eta, zeta, N, dNr, dNs, dNt);

                     HYPRE_Real dN_dx[8], dN_dy[8], dN_dz[8];
                     for (int a = 0; a < 8; a++)
                     {
                        dN_dx[a] = dNr[a] * Jinv[0];
                        dN_dy[a] = dNs[a] * Jinv[1];
                        dN_dz[a] = dNt[a] * Jinv[2];
                     }

                     HYPRE_Real uq = 0, vq = 0, wq = 0, pq = 0;
                     HYPRE_Real un = 0, vn = 0, wn = 0;
                     HYPRE_Real dudx = 0, dudy = 0, dudz = 0;
                     HYPRE_Real dvdx = 0, dvdy = 0, dvdz = 0;
                     HYPRE_Real dwdx = 0, dwdy = 0, dwdz = 0;
                     HYPRE_Real dpdx = 0, dpdy = 0, dpdz = 0;
                     for (int a = 0; a < 8; a++)
                     {
                        HYPRE_Real ua = u_k_e[4 * a + 0], va = u_k_e[4 * a + 1];
                        HYPRE_Real wa = u_k_e[4 * a + 2], pa = u_k_e[4 * a + 3];
                        uq += N[a] * ua;
                        vq += N[a] * va;
                        wq += N[a] * wa;
                        pq += N[a] * pa;
                        un += N[a] * u_n_e[4 * a + 0];
                        vn += N[a] * u_n_e[4 * a + 1];
                        wn += N[a] * u_n_e[4 * a + 2];
                        dudx += dN_dx[a] * ua;
                        dudy += dN_dy[a] * ua;
                        dudz += dN_dz[a] * ua;
                        dvdx += dN_dx[a] * va;
                        dvdy += dN_dy[a] * va;
                        dvdz += dN_dz[a] * va;
                        dwdx += dN_dx[a] * wa;
                        dwdy += dN_dy[a] * wa;
                        dwdz += dN_dz[a] * wa;
                        dpdx += dN_dx[a] * pa;
                        dpdy += dN_dy[a] * pa;
                        dpdz += dN_dz[a] * pa;
                     }

                     HYPRE_Real divu = dudx + dvdy + dwdz;
                     /* Strong-form momentum residual (for stabilization) */
                     HYPRE_Real Rx = (uq - un) / params->dt +
                                     (uq * dudx + vq * dudy + wq * dudz) + dpdx;
                     HYPRE_Real Ry = (vq - vn) / params->dt +
                                     (uq * dvdx + vq * dvdy + wq * dvdz) + dpdy;
                     HYPRE_Real Rz = (wq - wn) / params->dt +
                                     (uq * dwdx + vq * dwdy + wq * dwdz) + dpdz;
                     HYPRE_Real g = params->al_gamma;

                     for (int a = 0; a < 8; a++)
                     {
                        HYPRE_Real conv_test =
                           uq * dN_dx[a] + vq * dN_dy[a] + wq * dN_dz[a];

                        for (int bb = 0; bb < 8; bb++)
                        {
                           HYPRE_Real Nb = N[bb];
                           HYPRE_Real lap =
                              nu * (dN_dx[a] * dN_dx[bb] + dN_dy[a] * dN_dy[bb] +
                                    dN_dz[a] * dN_dz[bb]);
                           HYPRE_Real conv_trial =
                              uq * dN_dx[bb] + vq * dN_dy[bb] + wq * dN_dz[bb];
                           HYPRE_Real mass = N[a] * Nb;

                           /* Time + viscous + Picard convection on the 3 velocity
                            * diagonals */
                           for (int c = 0; c < 3; c++)
                           {
                              K_elem[4 * a + c][4 * bb + c] +=
                                 w * (mass / params->dt + lap + conv_trial * N[a]);
                           }

                           /* Newton convection: (delta u . grad) u_k . test */
                           HYPRE_Real du_d[3][3] = {
                              {dudx, dudy, dudz}, {dvdx, dvdy, dvdz}, {dwdx, dwdy, dwdz}};
                           for (int ci = 0; ci < 3; ci++)
                              for (int cj = 0; cj < 3; cj++)
                                 K_elem[4 * a + ci][4 * bb + cj] +=
                                    w * (Nb * du_d[ci][cj]) * N[a];

                           /* AL grad-div: gamma (div u, div v) over the 3x3 velocity
                            * block */
                           if (g > 0.0)
                           {
                              HYPRE_Real dv_a[3] = {dN_dx[a], dN_dy[a], dN_dz[a]};
                              HYPRE_Real dv_b[3] = {dN_dx[bb], dN_dy[bb], dN_dz[bb]};
                              for (int ci = 0; ci < 3; ci++)
                                 for (int cj = 0; cj < 3; cj++)
                                    K_elem[4 * a + ci][4 * bb + cj] +=
                                       w * g * dv_a[ci] * dv_b[cj];
                           }

                           /* Pressure-velocity coupling: -p div v, q div u */
                           HYPRE_Real dv_a[3] = {dN_dx[a], dN_dy[a], dN_dz[a]};
                           HYPRE_Real dv_b[3] = {dN_dx[bb], dN_dy[bb], dN_dz[bb]};
                           for (int c = 0; c < 3; c++)
                           {
                              K_elem[4 * a + c][4 * bb + 3] -=
                                 w * dv_a[c] * Nb; /* dmom/dp */
                              K_elem[4 * a + 3][4 * bb + c] +=
                                 w * N[a] * dv_b[c]; /* dcont/du */
                           }

                           /* SUPG: tau * (d Res/d trial) * (conv . grad test) */
                           HYPRE_Real dres_dvel = Nb / params->dt + conv_trial;
                           for (int c = 0; c < 3; c++)
                              K_elem[4 * a + c][4 * bb + c] +=
                                 w * tau_e * dres_dvel * conv_test;
                           /* SUPG pressure-gradient part: tau * dRes/dp * conv_test */
                           for (int c = 0; c < 3; c++)
                              K_elem[4 * a + c][4 * bb + 3] +=
                                 w * tau_e * dv_b[c] * conv_test;

                           /* PSPG: tau * (d Res/d trial) . grad q */
                           for (int c = 0; c < 3; c++)
                              K_elem[4 * a + 3][4 * bb + c] +=
                                 w * tau_e * dres_dvel * dv_a[c];
                           K_elem[4 * a + 3][4 * bb + 3] +=
                              w * tau_e *
                              (dv_b[0] * dN_dx[a] + dv_b[1] * dN_dy[a] +
                               dv_b[2] * dN_dz[a]);
                        }

                        /* Galerkin residual: momentum (x,y,z) */
                        R_elem[4 * a + 0] +=
                           w *
                           (N[a] * (uq - un) / params->dt +
                            N[a] * (uq * dudx + vq * dudy + wq * dudz) +
                            nu * (dN_dx[a] * dudx + dN_dy[a] * dudy + dN_dz[a] * dudz) -
                            dN_dx[a] * pq);
                        R_elem[4 * a + 1] +=
                           w *
                           (N[a] * (vq - vn) / params->dt +
                            N[a] * (uq * dvdx + vq * dvdy + wq * dvdz) +
                            nu * (dN_dx[a] * dvdx + dN_dy[a] * dvdy + dN_dz[a] * dvdz) -
                            dN_dy[a] * pq);
                        R_elem[4 * a + 2] +=
                           w *
                           (N[a] * (wq - wn) / params->dt +
                            N[a] * (uq * dwdx + vq * dwdy + wq * dwdz) +
                            nu * (dN_dx[a] * dwdx + dN_dy[a] * dwdy + dN_dz[a] * dwdz) -
                            dN_dz[a] * pq);
                        /* Continuity */
                        R_elem[4 * a + 3] += w * (N[a] * divu);

                        /* AL grad-div residual */
                        if (g > 0.0)
                        {
                           R_elem[4 * a + 0] += w * g * divu * dN_dx[a];
                           R_elem[4 * a + 1] += w * g * divu * dN_dy[a];
                           R_elem[4 * a + 2] += w * g * divu * dN_dz[a];
                        }

                        /* SUPG + PSPG residual */
                        R_elem[4 * a + 0] += w * tau_e * Rx * conv_test;
                        R_elem[4 * a + 1] += w * tau_e * Ry * conv_test;
                        R_elem[4 * a + 2] += w * tau_e * Rz * conv_test;
                        R_elem[4 * a + 3] +=
                           w * tau_e * (Rx * dN_dx[a] + Ry * dN_dy[a] + Rz * dN_dz[a]);
                     }
                  }

            /* Dirichlet mask: lid (top-face interior), walls, pressure pin */
            HYPRE_Int is_dir[32] = {0};
            for (int a = 0; a < 8; a++)
            {
               HYPRE_BigInt ix = ng[a][0], iy = ng[a][1], iz = ng[a][2];
               int          on_wall =
                  (ix == 0 || ix == Nx - 1 || iy == 0 || iy == Ny - 1 || iz == 0);
               int on_lid =
                  (iz == Nz - 1 && ix != 0 && ix != Nx - 1 && iy != 0 && iy != Ny - 1);
               if (on_wall || on_lid)
               {
                  is_dir[4 * a + 0] = is_dir[4 * a + 1] = is_dir[4 * a + 2] = 1;
               }
               if (ix == 0 && iy == 0 && iz == 0) is_dir[4 * a + 3] = 1;
            }

            for (int i = 0; i < 32; i++)
            {
               if (is_dir[i]) continue;
               HYPRE_Int    ncols = 0;
               HYPRE_BigInt cols[32];
               HYPRE_Real   vals[32];
               for (int j = 0; j < 32; j++)
               {
                  if (K_elem[i][j] != 0.0)
                  {
                     cols[ncols] = dof_gid[j];
                     vals[ncols] = K_elem[i][j];
                     ncols++;
                  }
               }
               HYPRE_BigInt row = dof_gid[i];
               if (ncols > 0) HYPRE_IJMatrixAddToValues(A, 1, &ncols, &row, cols, vals);
               if (R_elem[i] != 0.0)
               {
                  HYPRE_Real rv = -R_elem[i];
                  HYPRE_IJVectorAddToValues(b, 1, &row, &rv);
               }
            }
         }
      }
   }

   /* Dirichlet rows: identity with Newton RHS (bc - current) */
   for (HYPRE_BigInt k = 0; k < Nz; k++)
      for (HYPRE_BigInt j = 0; j < Ny; j++)
         for (HYPRE_BigInt i = 0; i < Nx; i++)
         {
            HYPRE_BigInt node = grid2idx3d(i, j, k, Nx, Ny);
            int on_wall = (i == 0 || i == Nx - 1 || j == 0 || j == Ny - 1 || k == 0);
            int on_lid  = (k == Nz - 1 && i != 0 && i != Nx - 1 && j != 0 && j != Ny - 1);

            if (i == 0 && j == 0 && k == 0)
            {
               HYPRE_BigInt row = 4 * node + 3;
               HYPRE_Real   one = 1.0, zero = 0.0;
               HYPRE_Int    nc = 1;
               HYPRE_IJMatrixSetValues(A, 1, &nc, &row, &row, &one);
               HYPRE_IJVectorSetValues(b, 1, &row, &zero);
            }

            if (on_wall || on_lid)
            {
               for (int c = 0; c < 3; c++)
               {
                  HYPRE_BigInt row = 4 * node + c;
                  HYPRE_Real   one = 1.0;
                  HYPRE_Real   bc  = 0.0;
                  if (on_lid && c == 0)
                  {
                     bc = LidVelocity(params, (HYPRE_Real)i / (Nx - 1)) *
                          LidVelocity(params, (HYPRE_Real)j / (Ny - 1));
                  }
                  HYPRE_Real cur = u_current_iter[4 * node + c];
                  HYPRE_Real rv  = bc - cur;
                  HYPRE_Int  nc  = 1;
                  HYPRE_IJMatrixSetValues(A, 1, &nc, &row, &row, &one);
                  HYPRE_IJVectorSetValues(b, 1, &row, &rv);
               }
            }
         }

   return NewtonSystemFinish(hypredrv, A, b, J_ptr, R_ptr, res_norm);
}

/*--------------------------------------------------------------------------
 * Serial 3D Q2-Q1 Taylor-Hood Newton system.
 *
 * Velocity grid (2Nx-1)x(2Ny-1)x(2Nz-1) triquadratic (27-node hex, 3 comps),
 * pressure grid Nx x Ny x Nz trilinear (8-node hex). DOF layout (serial single
 * block): velocity (vx,vy,vz) interleaved over velocity nodes [0, 3*Nvel), then
 * pressure [3*Nvel, 3*Nvel+Npre). Inf-sup stable so NO PSPG/SUPG; AL grad-div
 * optional. Pressure is not pinned (its constant null space is projected by
 * hypredrive). Lid drives u_x on the interior of the top velocity face; the
 * other five faces are no-slip. 3x3x3 Gauss.
 *--------------------------------------------------------------------------*/
static inline HYPRE_BigInt
vnode3(HYPRE_BigInt i, HYPRE_BigInt j, HYPRE_BigInt k, HYPRE_Int nvx, HYPRE_Int nvy)
{
   return (k * (HYPRE_BigInt)nvy + j) * (HYPRE_BigInt)nvx + i;
}

int
BuildNewtonSystemQ2Q13D(HYPREDRV_t hypredrv, DistMesh2D *mesh, LidCavityParams *params,
                        HYPRE_Real *u_prev_time, HYPRE_Real *u_current_iter,
                        HYPRE_IJMatrix *J_ptr, HYPRE_IJVector *R_ptr,
                        HYPRE_Real *res_norm)
{
   HYPRE_IJMatrix     A;
   HYPRE_IJVector     b;
   const HYPRE_Int    Nx = mesh->gdims[0], Ny = mesh->gdims[1], Nz = mesh->gdims[2];
   const HYPRE_Int    nvx = 2 * Nx - 1, nvy = 2 * Ny - 1, nvz = 2 * Nz - 1;
   const HYPRE_BigInt Nvel       = (HYPRE_BigInt)nvx * nvy * nvz;
   const HYPRE_BigInt pbase      = 3 * Nvel;
   const HYPRE_BigInt dof_ilower = mesh->dof_ilower, dof_iupper = mesh->dof_iupper;

   HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateBegin(hypredrv, "system", -1));
   HYPRE_IJMatrixCreate(MPI_COMM_WORLD, dof_ilower, dof_iupper, dof_ilower, dof_iupper,
                        &A);
   HYPRE_IJVectorCreate(MPI_COMM_WORLD, dof_ilower, dof_iupper, &b);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);
   HYPRE_Int  ndof_loc = (HYPRE_Int)(dof_iupper - dof_ilower + 1);
   HYPRE_Int *nnzrow   = (HYPRE_Int *)malloc((size_t)ndof_loc * sizeof(HYPRE_Int));
   /* velocity rows couple to ~125 vel nodes x3 + 27 p; bound generously */
   for (HYPRE_Int r = 0; r < ndof_loc; r++) nnzrow[r] = 220;
   HYPRE_IJMatrixSetRowSizes(A, nnzrow);
   free(nnzrow);
   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

   const HYPRE_Real hx          = params->L[0] / (Nx - 1);
   const HYPRE_Real hy          = params->L[1] / (Ny - 1);
   const HYPRE_Real hz          = params->L[2] / (Nz - 1);
   const HYPRE_Real Jinv[3]     = {2.0 / hx, 2.0 / hy, 2.0 / hz};
   const HYPRE_Real detJ        = (hx * hy * hz) / 8.0;
   const HYPRE_Real nu          = 1.0 / params->Re;
   const HYPRE_Real g           = params->al_gamma;
   const int        phoff[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                                   {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};

   for (HYPRE_BigInt ez = 0; ez < Nz - 1; ez++)
      for (HYPRE_BigInt ey = 0; ey < Ny - 1; ey++)
         for (HYPRE_BigInt ex = 0; ex < Nx - 1; ex++)
         {
            HYPRE_BigInt vd[27][3]; /* velocity dof ids */
            HYPRE_BigInt pgid[8];   /* pressure dof ids */
            HYPRE_Real   uvk[27][3], uvn[27][3];
            for (int n = 0; n < 27; n++)
            {
               int          li = n % 3, lj = (n / 3) % 3, lk = n / 9;
               HYPRE_BigInt vi = vnode3(2 * ex + li, 2 * ey + lj, 2 * ez + lk, nvx, nvy);
               for (int c = 0; c < 3; c++)
               {
                  vd[n][c]  = 3 * vi + c;
                  uvk[n][c] = u_current_iter[3 * vi + c];
                  uvn[n][c] = u_prev_time[3 * vi + c];
               }
            }
            for (int m = 0; m < 8; m++)
            {
               HYPRE_BigInt pi = grid2idx3d(ex + phoff[m][0], ey + phoff[m][1],
                                            ez + phoff[m][2], Nx, Ny);
               pgid[m]         = pbase + pi;
            }

            HYPRE_Real K[89][89];
            HYPRE_Real R[89];
            memset(K, 0, sizeof(K));
            memset(R, 0, sizeof(R));

            for (int gz = 0; gz < 3; gz++)
               for (int gy = 0; gy < 3; gy++)
                  for (int gx = 0; gx < 3; gx++)
                  {
                     HYPRE_Real w = gauss3_w[gx] * gauss3_w[gy] * gauss3_w[gz] * detJ;
                     HYPRE_Real Nv[27], dvr[27], dvs[27], dvt[27];
                     q2_shape_ref_3d(gauss3_x[gx], gauss3_x[gy], gauss3_x[gz], Nv, dvr,
                                     dvs, dvt);
                     HYPRE_Real Np[8], dpr[8], dps[8], dpt[8];
                     q1_shape_ref_3d(gauss3_x[gx], gauss3_x[gy], gauss3_x[gz], Np, dpr,
                                     dps, dpt);

                     HYPRE_Real dNv[27][3];
                     for (int n = 0; n < 27; n++)
                     {
                        dNv[n][0] = dvr[n] * Jinv[0];
                        dNv[n][1] = dvs[n] * Jinv[1];
                        dNv[n][2] = dvt[n] * Jinv[2];
                     }

                     HYPRE_Real uq[3] = {0, 0, 0}, un[3] = {0, 0, 0}, gradu[3][3] = {{0}};
                     for (int n = 0; n < 27; n++)
                        for (int c = 0; c < 3; c++)
                        {
                           uq[c] += Nv[n] * uvk[n][c];
                           un[c] += Nv[n] * uvn[n][c];
                           for (int d = 0; d < 3; d++)
                              gradu[c][d] += dNv[n][d] * uvk[n][c];
                        }
                     HYPRE_Real divu = gradu[0][0] + gradu[1][1] + gradu[2][2];

                     /* ---- velocity-velocity block (27x27 nodes, 3x3 comps) ---- */
                     for (int a = 0; a < 27; a++)
                     {
                        HYPRE_Real conv_test =
                           uq[0] * dNv[a][0] + uq[1] * dNv[a][1] + uq[2] * dNv[a][2];
                        (void)conv_test;
                        for (int bb = 0; bb < 27; bb++)
                        {
                           HYPRE_Real lap =
                              nu * (dNv[a][0] * dNv[bb][0] + dNv[a][1] * dNv[bb][1] +
                                    dNv[a][2] * dNv[bb][2]);
                           HYPRE_Real conv_trial = uq[0] * dNv[bb][0] +
                                                   uq[1] * dNv[bb][1] +
                                                   uq[2] * dNv[bb][2];
                           HYPRE_Real mass = Nv[a] * Nv[bb];
                           for (int c = 0; c < 3; c++)
                              K[3 * a + c][3 * bb + c] +=
                                 w * (mass / params->dt + lap + conv_trial * Nv[a]);
                           for (int ci = 0; ci < 3; ci++)
                              for (int cj = 0; cj < 3; cj++)
                                 K[3 * a + ci][3 * bb + cj] +=
                                    w * (Nv[bb] * gradu[ci][cj]) * Nv[a];
                           if (g > 0.0)
                              for (int ci = 0; ci < 3; ci++)
                                 for (int cj = 0; cj < 3; cj++)
                                    K[3 * a + ci][3 * bb + cj] +=
                                       w * g * dNv[a][ci] * dNv[bb][cj];
                        }
                        /* ---- velocity-pressure coupling (27 vel x 8 pre) ---- */
                        for (int m = 0; m < 8; m++)
                        {
                           for (int c = 0; c < 3; c++)
                           {
                              K[3 * a + c][81 + m] -=
                                 w * dNv[a][c] * Np[m]; /* -p div v */
                              K[81 + m][3 * a + c] +=
                                 w * Np[m] * dNv[a][c]; /*  q div u */
                           }
                        }
                        /* ---- velocity residual ---- */
                        for (int c = 0; c < 3; c++)
                        {
                           HYPRE_Real visc =
                              nu * (dNv[a][0] * gradu[c][0] + dNv[a][1] * gradu[c][1] +
                                    dNv[a][2] * gradu[c][2]);
                           HYPRE_Real conv = uq[0] * gradu[c][0] + uq[1] * gradu[c][1] +
                                             uq[2] * gradu[c][2];
                           R[3 * a + c] += w * (Nv[a] * (uq[c] - un[c]) / params->dt +
                                                Nv[a] * conv + visc);
                           if (g > 0.0) R[3 * a + c] += w * g * divu * dNv[a][c];
                        }
                     }
                     /* pressure residual (continuity) and the -p div v residual part */
                     HYPRE_Real pk = 0.0;
                     for (int m = 0; m < 8; m++) pk += Np[m] * u_current_iter[pgid[m]];
                     for (int a = 0; a < 27; a++)
                        for (int c = 0; c < 3; c++) R[3 * a + c] -= w * dNv[a][c] * pk;
                     for (int m = 0; m < 8; m++) R[81 + m] += w * Np[m] * divu;
                  }

            /* Dirichlet mask for velocity dofs (lid/walls); pressure free */
            int is_dir[89] = {0};
            for (int n = 0; n < 27; n++)
            {
               int          li = n % 3, lj = (n / 3) % 3, lk = n / 9;
               HYPRE_BigInt vi = 2 * ex + li, vj = 2 * ey + lj, vk = 2 * ez + lk;
               int          wall =
                  (vi == 0 || vi == nvx - 1 || vj == 0 || vj == nvy - 1 || vk == 0);
               int lid =
                  (vk == nvz - 1 && vi != 0 && vi != nvx - 1 && vj != 0 && vj != nvy - 1);
               if (wall || lid)
                  is_dir[3 * n + 0] = is_dir[3 * n + 1] = is_dir[3 * n + 2] = 1;
            }

            HYPRE_BigInt edof[89];
            for (int n = 0; n < 27; n++)
               for (int c = 0; c < 3; c++) edof[3 * n + c] = vd[n][c];
            for (int m = 0; m < 8; m++) edof[81 + m] = pgid[m];

            for (int i = 0; i < 89; i++)
            {
               if (is_dir[i]) continue;
               HYPRE_Int    ncols = 0;
               HYPRE_BigInt cols[89];
               HYPRE_Real   vals[89];
               for (int j = 0; j < 89; j++)
                  if (K[i][j] != 0.0)
                  {
                     cols[ncols] = edof[j];
                     vals[ncols] = K[i][j];
                     ncols++;
                  }
               HYPRE_BigInt row = edof[i];
               if (ncols > 0) HYPRE_IJMatrixAddToValues(A, 1, &ncols, &row, cols, vals);
               if (R[i] != 0.0)
               {
                  HYPRE_Real rv = -R[i];
                  HYPRE_IJVectorAddToValues(b, 1, &row, &rv);
               }
            }
         }

   /* Dirichlet velocity rows: identity with Newton RHS (bc - current) */
   for (HYPRE_BigInt vk = 0; vk < nvz; vk++)
      for (HYPRE_BigInt vj = 0; vj < nvy; vj++)
         for (HYPRE_BigInt vi = 0; vi < nvx; vi++)
         {
            int wall = (vi == 0 || vi == nvx - 1 || vj == 0 || vj == nvy - 1 || vk == 0);
            int lid =
               (vk == nvz - 1 && vi != 0 && vi != nvx - 1 && vj != 0 && vj != nvy - 1);
            if (!wall && !lid) continue;
            HYPRE_BigInt vid = vnode3(vi, vj, vk, nvx, nvy);
            for (int c = 0; c < 3; c++)
            {
               HYPRE_BigInt row = 3 * vid + c;
               HYPRE_Real   one = 1.0, bc = 0.0;
               if (lid && c == 0)
               {
                  bc = LidVelocity(params, (HYPRE_Real)vi / (nvx - 1)) *
                       LidVelocity(params, (HYPRE_Real)vj / (nvy - 1));
               }
               HYPRE_Real rv = bc - u_current_iter[3 * vid + c];
               HYPRE_Int  nc = 1;
               HYPRE_IJMatrixSetValues(A, 1, &nc, &row, &row, &one);
               HYPRE_IJVectorSetValues(b, 1, &row, &rv);
            }
         }

   return NewtonSystemFinish(hypredrv, A, b, J_ptr, R_ptr, res_norm);
}

/*--------------------------------------------------------------------------
 * PCD (pressure convection-diffusion) auxiliary operators
 *
 * Assembles the pressure mass matrix Mp, pressure Laplacian Ap (Neumann BCs
 * with the same pinned reference node as the flow solver), and the pressure
 * convection-diffusion matrix Fp = Mp/dt + Np(u_k) + nu*Ap on the pressure
 * space. The operators are consumed by MGR's PCD coarsest-level solver,
 * which applies -Mp^{-1} Fp Ap^{-1} by default. The Q1-Q1 and Q2-Q1
 * inputs use Ap^{-1} Fp Mp^{-1} with a positive sign because the momentum
 * and continuity equations couple through -B^T and B, respectively.
 *
 * IMPORTANT: hypre's MGR numbers coarse (pressure) DOFs by a rank-major scan
 * of the per-rank coarse DOF counts, preserving local DOF order. This differs
 * from this driver's cartesian-strip node numbering, so the operators are
 * assembled directly in MGR's coarse numbering:
 *    pcd_gid(rank, local_node) = sum_{q < rank} nodes(q) + local_node
 *--------------------------------------------------------------------------*/

typedef struct
{
   HYPRE_BigInt  *coarse_starts; /* per-rank pressure (coarse) row offsets */
   HYPRE_BigInt   p_ilower;      /* first local pressure row */
   HYPRE_BigInt   p_iupper;      /* last local pressure row */
   HYPRE_IJMatrix Mp;            /* pressure mass */
   HYPRE_IJMatrix Ap;            /* pressure Laplacian */
   HYPRE_IJMatrix Fp;            /* pressure convection-diffusion */
   HYPRE_IJMatrix Fp_al;         /* augmented-Lagrangian scaled mass ((nu+gamma) Mp) */

   /* Q2-Q1 only: velocity sampled at the pressure (Q1) nodes, plus its ghost
    * exchange, so the convection term of Fp can reuse the Q1-Q1 assembly. */
   HYPRE_Real *u_pres; /* interleaved (u, v, 0) per local pressure node */
   GhostData  *g_vel;  /* pressure-mesh ghosts of u_pres */
} PCDOperators;

enum
{
   PCD_MATRIX_MASS    = 0,
   PCD_MATRIX_LAPLACE = 1,
   PCD_MATRIX_CONVDIF = 2,
   PCD_MATRIX_AL_FP   = 3 /* augmented-Lagrangian Schur: (nu+gamma) * mass */
};

/*--------------------------------------------------------------------------
 * Whether a PCD matrix pins the pressure reference node (identity row).
 *
 * The Q2-Q1 flow system does not pin the pressure, so its mass and
 * convection-diffusion matrices must not either: an identity row is badly scaled
 * against them and costs linear iterations. The Laplacian is singular without
 * the pin.
 *--------------------------------------------------------------------------*/
static int
PCDPinsPressureNode(const LidCavityParams *params, int mode)
{
   return params->disc != 1 || mode == PCD_MATRIX_LAPLACE;
}

/*--------------------------------------------------------------------------
 * Map a node (global grid coordinates) to its MGR coarse-grid row index
 *--------------------------------------------------------------------------*/
static HYPRE_BigInt
NodeToPCDIndex(DistMesh2D *mesh, const HYPRE_BigInt g[2],
               const HYPRE_BigInt *coarse_starts)
{
   HYPRE_Int bc[2];
   int       owner_rank;

   for (int d = 0; d < 2; d++)
   {
      HYPRE_Int     pd = mesh->pdims[d];
      HYPRE_BigInt *ps = mesh->pstarts[d];
      HYPRE_Int     bd = 0;
      while ((bd + 1) < pd && g[d] >= ps[bd + 1]) bd++;
      bc[d] = bd;
   }
   MPI_Cart_rank(mesh->cart_comm, (int[]){(int)bc[0], (int)bc[1]}, &owner_rank);

   HYPRE_BigInt bnx = mesh->pstarts[0][bc[0] + 1] - mesh->pstarts[0][bc[0]];
   return coarse_starts[owner_rank] + (g[1] - mesh->pstarts[1][bc[1]]) * bnx +
          (g[0] - mesh->pstarts[0][bc[0]]);
}

/*--------------------------------------------------------------------------
 * Gather element velocity values (u, v) including ghost nodes
 *--------------------------------------------------------------------------*/
static void
GatherElementVelocity(DistMesh2D *mesh, const HYPRE_BigInt ng[4][2], HYPRE_Real *u_vec,
                      GhostData *g_u, HYPRE_Real ue[4][2])
{
   const HYPRE_Int *p  = &mesh->coords[0];
   HYPRE_BigInt   **ps = &mesh->pstarts[0];
   int              nx = (int)mesh->nlocal[0];
   int              ny = (int)mesh->nlocal[1];

   for (int a = 0; a < 4; a++)
   {
      int lx = (int)(ng[a][0] - ps[0][p[0]]);
      int ly = (int)(ng[a][1] - ps[1][p[1]]);

      if (lx >= 0 && lx < nx && ly >= 0 && ly < ny)
      {
         int idx  = (ly * nx + lx) * 3;
         ue[a][0] = u_vec[idx + 0];
         ue[a][1] = u_vec[idx + 1];
         continue;
      }

      const HYPRE_Real *src = NULL;
      int               off = 0;
      if (lx == -1 && ly >= 0 && ly < ny)
      {
         src = g_u->recv_bufs[0];
         off = ly * 3;
      }
      else if (lx == nx && ly >= 0 && ly < ny)
      {
         src = g_u->recv_bufs[1];
         off = ly * 3;
      }
      else if (ly == -1 && lx >= 0 && lx < nx)
      {
         src = g_u->recv_bufs[2];
         off = lx * 3;
      }
      else if (ly == ny && lx >= 0 && lx < nx)
      {
         src = g_u->recv_bufs[3];
         off = lx * 3;
      }
      else if (lx == -1 && ly == -1)
      {
         src = g_u->recv_bufs[4];
      }
      else if (lx == nx && ly == ny)
      {
         src = g_u->recv_bufs[5];
      }
      else if (lx == -1 && ly == ny)
      {
         src = g_u->recv_bufs[6];
      }
      else if (lx == nx && ly == -1)
      {
         src = g_u->recv_bufs[7];
      }

      if (src)
      {
         ue[a][0] = src[off + 0];
         ue[a][1] = src[off + 1];
      }
      else
      {
         ue[a][0] = 0.0;
         ue[a][1] = 0.0;
      }
   }
}

/*--------------------------------------------------------------------------
 * Assemble one pressure-space matrix (mass, Laplacian, or convection-diffusion)
 *--------------------------------------------------------------------------*/
static int
BuildPCDMatrix(DistMesh2D *mesh, LidCavityParams *params, PCDOperators *pcd, int mode,
               HYPRE_Real *u_now, GhostData *g_u_k, HYPRE_IJMatrix *mat_ptr)
{
   const HYPRE_Int *p       = &mesh->coords[0];
   const HYPRE_Int *gdims   = &mesh->gdims[0];
   HYPRE_BigInt   **pstarts = &mesh->pstarts[0];
   const int        pinned  = PCDPinsPressureNode(params, mode);
   HYPRE_IJMatrix   M;

   HYPRE_IJMatrixCreate(MPI_COMM_WORLD, pcd->p_ilower, pcd->p_iupper, pcd->p_ilower,
                        pcd->p_iupper, &M);
   HYPRE_IJMatrixSetObjectType(M, HYPRE_PARCSR);

   HYPRE_Int  local_rows = (HYPRE_Int)(pcd->p_iupper - pcd->p_ilower + 1);
   HYPRE_Int *nnzrow     = (HYPRE_Int *)malloc((size_t)local_rows * sizeof(HYPRE_Int));
   for (HYPRE_Int r = 0; r < local_rows; r++) nnzrow[r] = 9;
   HYPRE_IJMatrixSetRowSizes(M, nnzrow);
   free(nnzrow);

   HYPREDRV_IJ_MATRIX_INIT_HOST(M);

   HYPRE_Real       hx      = params->L[0] / (gdims[0] - 1);
   HYPRE_Real       hy      = params->L[1] / (gdims[1] - 1);
   const HYPRE_Real Jinv[2] = {2.0 / hx, 2.0 / hy};
   const HYPRE_Real detJ    = (hx * hy) / 4.0;
   const HYPRE_Real nu      = 1.0 / params->Re;

   HYPRE_BigInt gx_lo = (pstarts[0][p[0]] > 0) ? (pstarts[0][p[0]] - 1) : 0;
   HYPRE_BigInt gx_hi =
      (pstarts[0][p[0] + 1] < gdims[0]) ? pstarts[0][p[0] + 1] : (gdims[0] - 1);
   HYPRE_BigInt gy_lo = (pstarts[1][p[1]] > 0) ? (pstarts[1][p[1]] - 1) : 0;
   HYPRE_BigInt gy_hi =
      (pstarts[1][p[1] + 1] < gdims[1]) ? pstarts[1][p[1] + 1] : (gdims[1] - 1);

   for (HYPRE_BigInt gy = gy_lo; gy < gy_hi; gy++)
   {
      for (HYPRE_BigInt gx = gx_lo; gx < gx_hi; gx++)
      {
         HYPRE_Real   K_elem[4][4] = {{0}};
         HYPRE_Real   ue[4][2]     = {{0}};
         HYPRE_BigInt ng[4][2] = {{gx, gy}, {gx + 1, gy}, {gx + 1, gy + 1}, {gx, gy + 1}};
         HYPRE_BigInt pid[4];

         for (int a = 0; a < 4; a++)
         {
            pid[a] = NodeToPCDIndex(mesh, ng[a], pcd->coarse_starts);
         }

         HYPRE_Real tau_e = 0.0;
         if (mode == PCD_MATRIX_CONVDIF)
         {
            GatherElementVelocity(mesh, ng, u_now, g_u_k, ue);

            if (params->pcd_supg)
            {
               /* Same stabilization parameter as the momentum SUPG terms */
               HYPRE_Real u_mean_e = 0.0, v_mean_e = 0.0;
               for (int a = 0; a < 4; a++)
               {
                  u_mean_e += ue[a][0];
                  v_mean_e += ue[a][1];
               }
               HYPRE_Real u_mag_e = sqrt(u_mean_e * u_mean_e + v_mean_e * v_mean_e) / 4.0;
               HYPRE_Real he      = sqrt(hx * hx + hy * hy);
               HYPRE_Real t1      = (2.0 / params->dt) * (2.0 / params->dt);
               HYPRE_Real t2      = (2.0 * u_mag_e / he) * (2.0 * u_mag_e / he);
               HYPRE_Real t3      = (4.0 * nu / (he * he)) * (4.0 * nu / (he * he));
               tau_e              = 1.0 / sqrt(t1 + t2 + t3);
            }
         }

         for (int iy = 0; iy < 2; iy++)
         {
            for (int ix = 0; ix < 2; ix++)
            {
               HYPRE_Real xi  = gauss_x[ix];
               HYPRE_Real eta = gauss_x[iy];
               HYPRE_Real w   = gauss_w[ix] * gauss_w[iy] * detJ;

               HYPRE_Real N[4], dN_dxi[4], dN_deta[4];
               q1_shape_ref_2d(xi, eta, N, dN_dxi, dN_deta);

               HYPRE_Real dN_dx[4], dN_dy[4];
               for (int a = 0; a < 4; a++)
               {
                  dN_dx[a] = dN_dxi[a] * Jinv[0];
                  dN_dy[a] = dN_deta[a] * Jinv[1];
               }

               HYPRE_Real u_q = 0.0, v_q = 0.0;
               if (mode == PCD_MATRIX_CONVDIF)
               {
                  for (int a = 0; a < 4; a++)
                  {
                     u_q += N[a] * ue[a][0];
                     v_q += N[a] * ue[a][1];
                  }
               }

               for (int a = 0; a < 4; a++)
               {
                  for (int b = 0; b < 4; b++)
                  {
                     switch (mode)
                     {
                        case PCD_MATRIX_MASS:
                           K_elem[a][b] += w * N[a] * N[b];
                           break;
                        case PCD_MATRIX_AL_FP:
                           /* Scaled pressure mass so that with apply_order 0 and
                            * Ap = Mp the PCD action Mp^-1 Fp Mp^-1 collapses to
                            * the augmented-Lagrangian Schur inverse
                            * S^-1 ~ (nu+gamma) Mp^-1 (Benzi-Olshanskii: the
                            * augmented Schur S ~ (nu+gamma)^-1 Mp, so its inverse
                            * carries the +(nu+gamma) factor, not 1/(nu+gamma)). */
                           K_elem[a][b] += w * N[a] * N[b] * (nu + params->al_gamma);
                           break;
                        case PCD_MATRIX_LAPLACE:
                           K_elem[a][b] +=
                              w * (dN_dx[a] * dN_dx[b] + dN_dy[a] * dN_dy[b]);
                           break;
                        case PCD_MATRIX_CONVDIF:
                           K_elem[a][b] +=
                              w * (N[a] * N[b] / params->dt +
                                   N[a] * (u_q * dN_dx[b] + v_q * dN_dy[b]) +
                                   nu * (dN_dx[a] * dN_dx[b] + dN_dy[a] * dN_dy[b]));
                           if (params->pcd_supg)
                           {
                              /* Streamline diffusion: tau (u.grad Nb)(u.grad Na) */
                              K_elem[a][b] += w * tau_e *
                                              (u_q * dN_dx[b] + v_q * dN_dy[b]) *
                                              (u_q * dN_dx[a] + v_q * dN_dy[a]);
                           }
                           break;
                     }
                  }
               }
            }
         }

         /* Accumulate owned rows; a pinned reference node (0,0) is set to
          * identity after the element loop. */
         for (int a = 0; a < 4; a++)
         {
            if (pid[a] < pcd->p_ilower || pid[a] > pcd->p_iupper) continue;
            if (pinned && ng[a][0] == 0 && ng[a][1] == 0) continue;

            /* Ap is solved with PCG in the Taylor-Hood recipe. Eliminate
             * the reference column as well as its row to preserve symmetry. */
            if (mode == PCD_MATRIX_LAPLACE)
            {
               for (int b = 0; b < 4; b++)
               {
                  if (ng[b][0] == 0 && ng[b][1] == 0) K_elem[a][b] = 0.0;
               }
            }
            HYPRE_Int ncols = 4;
            HYPRE_IJMatrixAddToValues(M, 1, &ncols, &pid[a], pid, K_elem[a]);
         }
      }
   }

   /* Pinned pressure reference node: identity row */
   if (pinned && pstarts[0][p[0]] == 0 && pstarts[1][p[1]] == 0)
   {
      HYPRE_BigInt row = NodeToPCDIndex(mesh, (HYPRE_BigInt[]){0, 0}, pcd->coarse_starts);
      HYPRE_Real   one = 1.0;
      HYPRE_Int    ncols = 1;
      HYPRE_IJMatrixSetValues(M, 1, &ncols, &row, &row, &one);
   }

   HYPRE_IJMatrixAssemble(M);
   *mat_ptr = M;

   return 0;
}

/*--------------------------------------------------------------------------
 * Create PCD operators: coarse numbering + constant matrices (Mp, Ap)
 *--------------------------------------------------------------------------*/
int
CreatePCDOperators(DistMesh2D *mesh, LidCavityParams *params, PCDOperators **pcd_ptr)
{
   PCDOperators *pcd = (PCDOperators *)calloc(1, sizeof(PCDOperators));
   int           num_procs;
   long long     my_size, *sizes;

   MPI_Comm_size(mesh->cart_comm, &num_procs);
   sizes   = (long long *)malloc((size_t)num_procs * sizeof(long long));
   my_size = (long long)mesh->local_size;
   MPI_Allgather(&my_size, 1, MPI_LONG_LONG, sizes, 1, MPI_LONG_LONG, mesh->cart_comm);

   pcd->coarse_starts =
      (HYPRE_BigInt *)malloc((size_t)(num_procs + 1) * sizeof(HYPRE_BigInt));
   pcd->coarse_starts[0] = 0;
   for (int q = 0; q < num_procs; q++)
   {
      pcd->coarse_starts[q + 1] = pcd->coarse_starts[q] + (HYPRE_BigInt)sizes[q];
   }
   free(sizes);

   pcd->p_ilower = pcd->coarse_starts[mesh->mypid];
   pcd->p_iupper = pcd->coarse_starts[mesh->mypid + 1] - 1;

   BuildPCDMatrix(mesh, params, pcd, PCD_MATRIX_MASS, NULL, NULL, &pcd->Mp);
   BuildPCDMatrix(mesh, params, pcd, PCD_MATRIX_LAPLACE, NULL, NULL, &pcd->Ap);
   pcd->Fp    = NULL;
   pcd->Fp_al = NULL;

   /* Augmented-Lagrangian Schur approximation is constant (scaled mass), so
    * build it once here instead of per Newton step. */
   if (params->al_gamma > 0.0)
   {
      BuildPCDMatrix(mesh, params, pcd, PCD_MATRIX_AL_FP, NULL, NULL, &pcd->Fp_al);
   }

   *pcd_ptr = pcd;
   return 0;
}

/*--------------------------------------------------------------------------
 * Serial 3D PCD pressure-space matrix (8-node hex). Q1-Q1 shares the velocity
 * and pressure grids, so the convection velocity is read straight from u_now
 * (4 dofs/node). Coarse (MGR pressure) numbering equals the node order for the
 * serial single block, so the PCD row id is just the node global id.
 *--------------------------------------------------------------------------*/
static int
BuildPCDMatrix3D(DistMesh2D *mesh, LidCavityParams *params, PCDOperators *pcd, int mode,
                 HYPRE_Real *u_now, HYPRE_IJMatrix *mat_ptr)
{
   const HYPRE_Int Nx = mesh->gdims[0], Ny = mesh->gdims[1], Nz = mesh->gdims[2];
   const int       pinned = PCDPinsPressureNode(params, mode);
   HYPRE_IJMatrix  M;

   HYPRE_IJMatrixCreate(MPI_COMM_WORLD, pcd->p_ilower, pcd->p_iupper, pcd->p_ilower,
                        pcd->p_iupper, &M);
   HYPRE_IJMatrixSetObjectType(M, HYPRE_PARCSR);
   HYPRE_Int  local_rows = (HYPRE_Int)(pcd->p_iupper - pcd->p_ilower + 1);
   HYPRE_Int *nnzrow     = (HYPRE_Int *)malloc((size_t)local_rows * sizeof(HYPRE_Int));
   for (HYPRE_Int r = 0; r < local_rows; r++) nnzrow[r] = 27;
   HYPRE_IJMatrixSetRowSizes(M, nnzrow);
   free(nnzrow);
   HYPREDRV_IJ_MATRIX_INIT_HOST(M);

   const HYPRE_Real hx         = params->L[0] / (Nx - 1);
   const HYPRE_Real hy         = params->L[1] / (Ny - 1);
   const HYPRE_Real hz         = params->L[2] / (Nz - 1);
   const HYPRE_Real Jinv[3]    = {2.0 / hx, 2.0 / hy, 2.0 / hz};
   const HYPRE_Real detJ       = (hx * hy * hz) / 8.0;
   const HYPRE_Real nu         = 1.0 / params->Re;
   const int        hoff[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                                  {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};

   for (HYPRE_BigInt gz = 0; gz < Nz - 1; gz++)
      for (HYPRE_BigInt gy = 0; gy < Ny - 1; gy++)
         for (HYPRE_BigInt gx = 0; gx < Nx - 1; gx++)
         {
            HYPRE_Real   K_elem[8][8] = {{0}};
            HYPRE_Real   ue[8][3]     = {{0}};
            HYPRE_BigInt ng[8][3], pid[8];
            for (int a = 0; a < 8; a++)
            {
               ng[a][0] = gx + hoff[a][0];
               ng[a][1] = gy + hoff[a][1];
               ng[a][2] = gz + hoff[a][2];
               pid[a]   = grid2idx3d(ng[a][0], ng[a][1], ng[a][2], Nx, Ny);
               if (mode == PCD_MATRIX_CONVDIF && u_now)
               {
                  HYPRE_BigInt off = (params->disc == 1)
                                        ? 3 * vnode3(2 * ng[a][0], 2 * ng[a][1],
                                                     2 * ng[a][2], 2 * Nx - 1, 2 * Ny - 1)
                                        : 4 * pid[a];
                  ue[a][0]         = u_now[off + 0];
                  ue[a][1]         = u_now[off + 1];
                  ue[a][2]         = u_now[off + 2];
               }
            }

            /* SUPG streamline-diffusion parameter (matches the momentum SUPG) */
            HYPRE_Real tau_e = 0.0;
            if (mode == PCD_MATRIX_CONVDIF && params->pcd_supg)
            {
               HYPRE_Real um = 0, vm = 0, wm = 0;
               for (int a = 0; a < 8; a++)
               {
                  um += ue[a][0];
                  vm += ue[a][1];
                  wm += ue[a][2];
               }
               HYPRE_Real umag = sqrt(um * um + vm * vm + wm * wm) / 8.0;
               HYPRE_Real he   = sqrt(hx * hx + hy * hy + hz * hz);
               HYPRE_Real t1   = (2.0 / params->dt) * (2.0 / params->dt);
               HYPRE_Real t2   = (2.0 * umag / he) * (2.0 * umag / he);
               HYPRE_Real t3   = (4.0 * nu / (he * he)) * (4.0 * nu / (he * he));
               tau_e           = 1.0 / sqrt(t1 + t2 + t3);
            }

            for (int iz = 0; iz < 2; iz++)
               for (int iy = 0; iy < 2; iy++)
                  for (int ix = 0; ix < 2; ix++)
                  {
                     HYPRE_Real w = gauss_w[ix] * gauss_w[iy] * gauss_w[iz] * detJ;
                     HYPRE_Real N[8], dNr[8], dNs[8], dNt[8];
                     q1_shape_ref_3d(gauss_x[ix], gauss_x[iy], gauss_x[iz], N, dNr, dNs,
                                     dNt);
                     HYPRE_Real dN_dx[8], dN_dy[8], dN_dz[8];
                     for (int a = 0; a < 8; a++)
                     {
                        dN_dx[a] = dNr[a] * Jinv[0];
                        dN_dy[a] = dNs[a] * Jinv[1];
                        dN_dz[a] = dNt[a] * Jinv[2];
                     }
                     HYPRE_Real uq = 0, vq = 0, wq = 0;
                     if (mode == PCD_MATRIX_CONVDIF)
                        for (int a = 0; a < 8; a++)
                        {
                           uq += N[a] * ue[a][0];
                           vq += N[a] * ue[a][1];
                           wq += N[a] * ue[a][2];
                        }
                     for (int a = 0; a < 8; a++)
                        for (int b = 0; b < 8; b++)
                        {
                           switch (mode)
                           {
                              case PCD_MATRIX_MASS:
                                 K_elem[a][b] += w * N[a] * N[b];
                                 break;
                              case PCD_MATRIX_AL_FP:
                                 K_elem[a][b] +=
                                    w * N[a] * N[b] * (nu + params->al_gamma);
                                 break;
                              case PCD_MATRIX_LAPLACE:
                                 K_elem[a][b] +=
                                    w * (dN_dx[a] * dN_dx[b] + dN_dy[a] * dN_dy[b] +
                                         dN_dz[a] * dN_dz[b]);
                                 break;
                              case PCD_MATRIX_CONVDIF:
                                 K_elem[a][b] +=
                                    w * (N[a] * N[b] / params->dt +
                                         N[a] * (uq * dN_dx[b] + vq * dN_dy[b] +
                                                 wq * dN_dz[b]) +
                                         nu * (dN_dx[a] * dN_dx[b] + dN_dy[a] * dN_dy[b] +
                                               dN_dz[a] * dN_dz[b]));
                                 if (params->pcd_supg)
                                 {
                                    HYPRE_Real cb =
                                       uq * dN_dx[b] + vq * dN_dy[b] + wq * dN_dz[b];
                                    HYPRE_Real ca =
                                       uq * dN_dx[a] + vq * dN_dy[a] + wq * dN_dz[a];
                                    K_elem[a][b] += w * tau_e * cb * ca;
                                 }
                                 break;
                           }
                        }
                  }

            for (int a = 0; a < 8; a++)
            {
               if (pinned && ng[a][0] == 0 && ng[a][1] == 0 && ng[a][2] == 0) continue;
               if (mode == PCD_MATRIX_LAPLACE)
               {
                  for (int b = 0; b < 8; b++)
                  {
                     if (ng[b][0] == 0 && ng[b][1] == 0 && ng[b][2] == 0)
                        K_elem[a][b] = 0.0;
                  }
               }
               HYPRE_Int ncols = 8;
               HYPRE_IJMatrixAddToValues(M, 1, &ncols, &pid[a], pid, K_elem[a]);
            }
         }

   /* Pinned pressure reference node (0,0,0): identity row */
   if (pinned)
   {
      HYPRE_BigInt row   = 0;
      HYPRE_Real   one   = 1.0;
      HYPRE_Int    ncols = 1;
      HYPRE_IJMatrixSetValues(M, 1, &ncols, &row, &row, &one);
   }

   HYPRE_IJMatrixAssemble(M);
   *mat_ptr = M;
   return 0;
}

int
CreatePCDOperators3D(DistMesh2D *mesh, LidCavityParams *params, PCDOperators **pcd_ptr)
{
   PCDOperators *pcd = (PCDOperators *)calloc(1, sizeof(PCDOperators));
   /* Serial single block: coarse numbering == node order */
   pcd->coarse_starts    = (HYPRE_BigInt *)malloc(2 * sizeof(HYPRE_BigInt));
   pcd->coarse_starts[0] = 0;
   pcd->coarse_starts[1] = (HYPRE_BigInt)mesh->local_size;
   pcd->p_ilower         = 0;
   pcd->p_iupper         = (HYPRE_BigInt)mesh->local_size - 1;

   BuildPCDMatrix3D(mesh, params, pcd, PCD_MATRIX_MASS, NULL, &pcd->Mp);
   BuildPCDMatrix3D(mesh, params, pcd, PCD_MATRIX_LAPLACE, NULL, &pcd->Ap);
   pcd->Fp    = NULL;
   pcd->Fp_al = NULL;
   if (params->al_gamma > 0.0)
   {
      BuildPCDMatrix3D(mesh, params, pcd, PCD_MATRIX_AL_FP, NULL, &pcd->Fp_al);
   }
   *pcd_ptr = pcd;
   return 0;
}

int
BuildPCDFp3D(DistMesh2D *mesh, LidCavityParams *params, HYPRE_Real *u_now,
             PCDOperators *pcd)
{
   if (pcd->Fp)
   {
      HYPRE_IJMatrixDestroy(pcd->Fp);
      pcd->Fp = NULL;
   }
   return BuildPCDMatrix3D(mesh, params, pcd, PCD_MATRIX_CONVDIF, u_now, &pcd->Fp);
}

/*--------------------------------------------------------------------------
 * (Re)build Fp = Mp/dt + Np(u_k) + nu*Ap for the current Newton state
 *--------------------------------------------------------------------------*/
int
BuildPCDFp(DistMesh2D *mesh, LidCavityParams *params, HYPRE_Real *u_now, GhostData *g_u_k,
           PCDOperators *pcd)
{
   if (pcd->Fp)
   {
      HYPRE_IJMatrixDestroy(pcd->Fp);
      pcd->Fp = NULL;
   }

   return BuildPCDMatrix(mesh, params, pcd, PCD_MATRIX_CONVDIF, u_now, g_u_k, &pcd->Fp);
}

/*--------------------------------------------------------------------------
 * (Re)build Fp for the Q2-Q1 (Taylor-Hood) discretization.
 *
 * The convection term needs the velocity at the Q1 pressure nodes. In the
 * Taylor-Hood layout the pressure node (gpx, gpy) coincides with the Q2
 * velocity corner node (2*gpx, 2*gpy), which - because the velocity grid
 * partition is exactly twice the pressure partition (ctx->vps = 2*pstarts) -
 * is owned by the same rank. We therefore sample the velocity at the local
 * pressure nodes into an interleaved (u, v, 0) field on the pressure mesh and
 * reuse the Q1-Q1 convection-diffusion assembly (with the standard
 * pressure-mesh ghost exchange for partition-boundary elements).
 *--------------------------------------------------------------------------*/
int
BuildPCDFpQ2Q1(DistMesh2D *mesh, LidCavityParams *params, Q2Q1Ctx *ctx, HYPRE_Real *u_now,
               PCDOperators *pcd)
{
   int nx  = (int)mesh->nlocal[0];
   int ny  = (int)mesh->nlocal[1];
   int wvx = (int)ctx->wvx; /* local velocity-grid width */

   if (!pcd->u_pres)
   {
      pcd->u_pres =
         (HYPRE_Real *)calloc((size_t)(3 * mesh->local_size), sizeof(HYPRE_Real));
      CreateGhostData(mesh, &pcd->g_vel);
   }

   /* Sample the Q2 velocity at each locally-owned pressure (Q1) node. The
    * velocity dof block occupies the first 2*Wv local entries of u_now, with
    * node-interleaved components: local dof = 2*lvi + c (see Q2Q1VelDof). */
   for (int ly = 0; ly < ny; ly++)
   {
      for (int lx = 0; lx < nx; lx++)
      {
         int          pi         = ly * nx + lx;
         HYPRE_BigInt lvi        = (HYPRE_BigInt)(2 * ly) * wvx + (2 * lx);
         pcd->u_pres[3 * pi + 0] = u_now[2 * lvi + 0];
         pcd->u_pres[3 * pi + 1] = u_now[2 * lvi + 1];
         pcd->u_pres[3 * pi + 2] = 0.0;
      }
   }

   ExchangeVectorGhosts(mesh, pcd->u_pres, pcd->g_vel);

   if (pcd->Fp)
   {
      HYPRE_IJMatrixDestroy(pcd->Fp);
      pcd->Fp = NULL;
   }
   return BuildPCDMatrix(mesh, params, pcd, PCD_MATRIX_CONVDIF, pcd->u_pres, pcd->g_vel,
                         &pcd->Fp);
}

/*--------------------------------------------------------------------------
 * Destroy PCD operators
 *--------------------------------------------------------------------------*/
int
DestroyPCDOperators(PCDOperators **pcd_ptr)
{
   PCDOperators *pcd = *pcd_ptr;
   if (!pcd) return 0;

   if (pcd->Mp) HYPRE_IJMatrixDestroy(pcd->Mp);
   if (pcd->Ap) HYPRE_IJMatrixDestroy(pcd->Ap);
   if (pcd->Fp) HYPRE_IJMatrixDestroy(pcd->Fp);
   if (pcd->Fp_al) HYPRE_IJMatrixDestroy(pcd->Fp_al);
   if (pcd->g_vel) DestroyGhostData(&pcd->g_vel);
   free(pcd->u_pres);
   free(pcd->coarse_starts);
   free(pcd);
   *pcd_ptr = NULL;

   return 0;
}

/*--------------------------------------------------------------------------
 * Write vector VTK (RectilinearGrid, point vectors named "velocity")
 *--------------------------------------------------------------------------*/
int
WriteVTKsolutionVector(DistMesh2D *mesh, LidCavityParams *params, HYPRE_Real *sol_data,
                       GhostData *ghost, int time_step_idx)
{
   int myid, num_procs;
   MPI_Comm_rank(mesh->cart_comm, &myid);
   MPI_Comm_size(mesh->cart_comm, &num_procs);

   /* Local sizes and offsets */
   HYPRE_Int     *p       = &mesh->coords[0];
   HYPRE_Int     *nlocal  = &mesh->nlocal[0];
   HYPRE_BigInt **pstarts = &mesh->pstarts[0];
   HYPRE_Real    *gsizes  = &mesh->gsizes[0];

   int nx       = (int)nlocal[0];
   int ny       = (int)nlocal[1];
   int ix_start = (int)pstarts[0][p[0]];
   int iy_start = (int)pstarts[1][p[1]];

   /* Overlap on negative faces */
   int ofi = (p[0] > 0) ? 1 : 0; /* left  ghost layer */
   int ofj = (p[1] > 0) ? 1 : 0; /* down  ghost layer */
   int nxg = nx + ofi;
   int nyg = ny + ofj;

   /* Owned nodes plus the left, bottom and lower-left ghost values, so that
      neighboring pieces share their seam nodes (3 values per node) */
   ExchangeVectorGhosts(mesh, sol_data, ghost);
   double *ext = (double *)calloc((size_t)(nxg * nyg * 3), sizeof(double));
   for (int j = 0; j < ny; j++)
   {
      for (int i = 0; i < 3 * nx; i++)
         ext[((j + ofj) * nxg + ofi) * 3 + i] = (double)sol_data[j * nx * 3 + i];
      if (ofi)
         for (int c = 0; c < 3; c++)
            ext[(j + ofj) * nxg * 3 + c] = (double)ghost->recv_bufs[0][j * 3 + c];
   }
   if (ofj)
      for (int i = 0; i < 3 * nx; i++) ext[ofi * 3 + i] = (double)ghost->recv_bufs[2][i];
   if (mesh->nbrs[4] != MPI_PROC_NULL)
      for (int c = 0; c < 3; c++) ext[c] = (double)ghost->recv_bufs[4][c];

   /* Create data directory if it doesn't exist (all ranks) */
   char data_dir[256];
   GetVTKDataDir(params, data_dir, sizeof(data_dir));
   struct stat st = {0};
   if (stat(data_dir, &st) == -1)
   {
      mkdir(data_dir, 0755);
   }
   MPI_Barrier(mesh->cart_comm); /* Ensure directory exists before writing */

   /* Filenames: step_XXX_rank.vtr in data directory (0-indexed steps) */
   char filename[512];
   snprintf(filename, sizeof(filename), "%s/step_%05d_%d.vtr", data_dir,
            time_step_idx - 1, myid);
   FILE *fp = fopen(filename, "wb");
   if (!fp)
   {
      printf("Error: Cannot open file %s\n", filename);
      MPI_Abort(mesh->cart_comm, -1);
   }

   /* Coordinates (scale by physical dimensions) and extents with overlap */
   double x_step  = params->L[0] * gsizes[0];
   double y_step  = params->L[1] * gsizes[1];
   double x_start = (ix_start - ofi) * x_step;
   double y_start = (iy_start - ofj) * y_step;

   fprintf(fp, "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
   fprintf(fp, "<VTKFile type=\"RectilinearGrid\" version=\"1.0\" "
               "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n");
   fprintf(fp, "  <RectilinearGrid WholeExtent=\"%d %d %d %d 0 0\">\n", ix_start - ofi,
           ix_start + nx - 1, iy_start - ofj, iy_start + ny - 1);
   fprintf(fp, "    <Piece Extent=\"%d %d %d %d 0 0\">\n", ix_start - ofi,
           ix_start + nx - 1, iy_start - ofj, iy_start + ny - 1);

   fprintf(fp, "      <Coordinates>\n");
   WriteCoordArray(fp, "x", x_start, x_step, nxg);
   WriteCoordArray(fp, "y", y_start, y_step, nyg);
   WriteCoordArray(fp, "z", 0.0, 0.0, 1);
   fprintf(fp, "      </Coordinates>\n");

   /* Divergence on local nodes (ghost holds the sol_data halo exchanged above) */
   double *div_local = ComputeDivergence(mesh, params, sol_data, ghost);

   /* Expand divergence to extended grid (including VTK overlap ghosts) */
   double *div_u = (double *)calloc((size_t)(nxg * nyg), sizeof(double));
   for (int j = 0; j < ny; j++)
   {
      for (int i = 0; i < nx; i++)
      {
         int ig = i + ofi, jg = j + ofj;
         div_u[jg * nxg + ig] = div_local[j * nx + i];
      }
   }
   free(div_local);

   /* Send the rightmost column, then the top row including its received
    * corner. Neighboring VTK pieces must agree on their shared nodes. */
   MPI_Datatype column;
   MPI_Type_vector(ny, 1, nxg, MPI_DOUBLE, &column);
   MPI_Type_commit(&column);
   MPI_Sendrecv(div_u + ofj * nxg + nxg - 1, 1, column, mesh->nbrs[1], 0,
                div_u + ofj * nxg, 1, column, mesh->nbrs[0], 0, mesh->cart_comm,
                MPI_STATUS_IGNORE);
   MPI_Type_free(&column);
   MPI_Sendrecv(div_u + (nyg - 1) * nxg, nxg, MPI_DOUBLE, mesh->nbrs[3], 1, div_u, nxg,
                MPI_DOUBLE, mesh->nbrs[2], 1, mesh->cart_comm, MPI_STATUS_IGNORE);

   /* Point data: vectors and scalars */
   fprintf(fp, "      <PointData Vectors=\"velocity\" Scalars=\"pressure\">\n");
   if (params->visualize & 0x2)
   {
      /* ASCII */
      /* Velocity */
      fprintf(fp, "        <DataArray type=\"Float64\" Name=\"velocity\" "
                  "NumberOfComponents=\"3\" format=\"ascii\">\n");
      fprintf(fp, "          ");
      for (int j = 0; j < nyg; j++)
      {
         for (int i = 0; i < nxg; i++)
         {
            int idx = (j * nxg + i) * 3;
            fprintf(fp, "%.15g %.15g 0.0 ", ext[idx + 0], ext[idx + 1]);
            if ((j * nxg + i + 1) % 2 == 0) fprintf(fp, "\n          ");
         }
      }
      fprintf(fp, "\n        </DataArray>\n");

      /* Pressure */
      fprintf(fp, "        <DataArray type=\"Float64\" Name=\"pressure\" "
                  "NumberOfComponents=\"1\" format=\"ascii\">\n");
      fprintf(fp, "          ");
      for (int j = 0; j < nyg; j++)
      {
         for (int i = 0; i < nxg; i++)
         {
            int idx = (j * nxg + i) * 3;
            fprintf(fp, "%.15g ", ext[idx + 2]);
            if ((j * nxg + i + 1) % 6 == 0) fprintf(fp, "\n          ");
         }
      }
      fprintf(fp, "\n        </DataArray>\n");

      /* Divergence of velocity */
      fprintf(fp, "        <DataArray type=\"Float64\" Name=\"div_velocity\" "
                  "NumberOfComponents=\"1\" format=\"ascii\">\n");
      fprintf(fp, "          ");
      for (int j = 0; j < nyg; j++)
      {
         for (int i = 0; i < nxg; i++)
         {
            fprintf(fp, "%.15g ", div_u[j * nxg + i]);
            if ((j * nxg + i + 1) % 6 == 0) fprintf(fp, "\n          ");
         }
      }
      fprintf(fp, "\n        </DataArray>\n");

      fprintf(fp, "      </PointData>\n");
      fprintf(fp, "    </Piece>\n");
      fprintf(fp, "  </RectilinearGrid>\n");
   }
   else
   {
      /* Binary (bit 1 = 0 means binary) */
      size_t   npts        = (size_t)nxg * (size_t)nyg;
      uint64_t vel_size    = npts * 3 * sizeof(double);
      uint64_t scalar_size = npts * sizeof(double);
      double  *pres_buf    = malloc(npts * sizeof(*pres_buf));
      if (!pres_buf) MPI_Abort(mesh->cart_comm, 1);
      for (size_t k = 0; k < npts; k++)
      {
         pres_buf[k]    = ext[3 * k + 2];
         ext[3 * k + 2] = 0.0;
      }

      fprintf(fp, "        <DataArray type=\"Float64\" Name=\"velocity\" "
                  "NumberOfComponents=\"3\" format=\"appended\" offset=\"0\">\n");
      fprintf(fp, "        </DataArray>\n");

      fprintf(fp,
              "        <DataArray type=\"Float64\" Name=\"pressure\" "
              "NumberOfComponents=\"1\" format=\"appended\" offset=\"%llu\">\n",
              (unsigned long long)(sizeof(vel_size) + vel_size));
      fprintf(fp, "        </DataArray>\n");

      fprintf(fp,
              "        <DataArray type=\"Float64\" Name=\"div_velocity\" "
              "NumberOfComponents=\"1\" format=\"appended\" offset=\"%llu\">\n",
              (unsigned long long)(2 * sizeof(vel_size) + vel_size + scalar_size));
      fprintf(fp, "        </DataArray>\n");

      fprintf(fp, "      </PointData>\n");
      fprintf(fp, "    </Piece>\n");
      fprintf(fp, "  </RectilinearGrid>\n");
      fprintf(fp, "  <AppendedData encoding=\"raw\">\n   _");

      fwrite(&vel_size, sizeof(vel_size), 1, fp);
      fwrite(ext, sizeof(double), npts * 3, fp);

      fwrite(&scalar_size, sizeof(scalar_size), 1, fp);
      fwrite(pres_buf, sizeof(double), (size_t)npts, fp);

      fwrite(&scalar_size, sizeof(scalar_size), 1, fp);
      fwrite(div_u, sizeof(double), (size_t)npts, fp);

      fprintf(fp, "\n  </AppendedData>\n");

      free(pres_buf);
   }
   free(div_u);
   fprintf(fp, "</VTKFile>\n");
   fclose(fp);

   /* PVD file (rank 0) - handled by WritePVDCollection at the end */

   free(ext);

   return 0;
}

/*--------------------------------------------------------------------------
 * Get VTK base name (for .pvd file)
 *--------------------------------------------------------------------------*/
void
GetVTKBaseName(LidCavityParams *params, char *buf, size_t bufsize)
{
   snprintf(buf, bufsize, "lidcavity_Re%d_%dx%d_%dx%d", (int)params->Re,
            (int)params->N[0], (int)params->N[1], (int)params->P[0], (int)params->P[1]);
}

/*--------------------------------------------------------------------------
 * Get VTK data directory name
 *--------------------------------------------------------------------------*/
void
GetVTKDataDir(LidCavityParams *params, char *buf, size_t bufsize)
{
   char base[256];
   GetVTKBaseName(params, base, sizeof(base));
   /* Limit base length to leave room for "-data" (5 bytes) */
   size_t base_len     = strlen(base);
   size_t max_base_len = (bufsize > 5) ? bufsize - 5 : 0;
   if (base_len > max_base_len) base_len = max_base_len;
   snprintf(buf, bufsize, "%.*s-data", (int)base_len, base);
}

/*--------------------------------------------------------------------------
 * Write PVD collection file
 *--------------------------------------------------------------------------*/
void
WritePVDCollection(LidCavityParams *params, int num_procs, const double *step_times,
                   int num_steps)
{
   if (num_steps == 0) return;

   char filename[256];
   GetVTKBaseName(params, filename, sizeof(filename));
   strcat(filename, ".pvd");

   FILE *fp = fopen(filename, "w");
   if (!fp) return;

   char data_dir[256];
   GetVTKDataDir(params, data_dir, sizeof(data_dir));

   fprintf(fp, "<?xml version=\"1.0\"?>\n");
   fprintf(fp,
           "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
   fprintf(fp, "  <Collection>\n");

   /* Check if all timesteps should be included (bit 3: 0x4) */
   int write_all = (params->visualize & 0x4) != 0;

   /* Determine which timesteps to include in PVD */
   int start_idx = write_all ? 0 : (num_steps - 1); /* All timesteps or only last */

   for (int file_idx = start_idx; file_idx < num_steps; file_idx++)
   {
      double sim_time = step_times[write_all ? file_idx : 0];

      for (int r = 0; r < num_procs; r++)
      {
         char vtr_file[512];
         snprintf(vtr_file, sizeof(vtr_file), "%s/step_%05d_%d.vtr", data_dir, file_idx,
                  r);

         fprintf(fp,
                 "    <DataSet timestep=\"%g\" group=\"\" part=\"%d\" file=\"%s\"/>\n",
                 sim_time, r, vtr_file);
      }
   }

   fprintf(fp, "  </Collection>\n");
   fprintf(fp, "</VTKFile>\n");
   fclose(fp);
}

/*--------------------------------------------------------------------------
 * Update time step based on Newton iteration convergence
 *
 * Args:
 *   params: Problem parameters (dt, adaptive_dt, max_cfl flags are used/modified)
 *   newton_iter_count: Number of Newton iterations performed (0-indexed)
 *                      After the loop, this is the last iteration index
 *   h_min: Minimum mesh spacing (for CFL limiting)
 *--------------------------------------------------------------------------*/
void
UpdateTimeStep(LidCavityParams *params, int newton_iter_count, HYPRE_Real h_min)
{
   /* Grow or shrink the step only when adaptive stepping was requested. */
   if (params->adaptive_dt)
   {
      if (newton_iter_count == 1) params->dt *= 2.0;
      if (newton_iter_count <= 3)
      {
         params->dt *= 1.2;
      }
      else if (newton_iter_count >= 6)
      {
         params->dt *= 0.8;
      }
   }

   /* Enforce maximum CFL constraint if specified */
   if (params->max_cfl > 0.0)
   {
      HYPRE_Real dt_max = params->max_cfl * h_min;
      if (params->dt > dt_max)
      {
         params->dt = dt_max;
      }
   }
}

/*--------------------------------------------------------------------------
 * Main driver
 *--------------------------------------------------------------------------*/
int
main(int argc, char *argv[])
{
   MPI_Comm        comm = MPI_COMM_WORLD;
   char           *config_arg;
   HYPREDRV_t      hypredrv;
   int             myid, num_procs;
   HYPRE_Real      res_norm;
   LidCavityParams params;
   DistMesh2D     *mesh;
   Discretization *disc = NULL;
   PCDOperators   *pcd  = NULL;
   HYPRE_IJMatrix  A;
   HYPRE_IJVector  b;
   HYPRE_IJVector  vec_s[2];
   HYPRE_Real     *u_old;
   HYPRE_Real     *u_now;
   HYPRE_Complex  *ls_u_saved = NULL;
   HYPRE_Complex  *ls_du      = NULL;
   HYPRE_Int       ls_cap     = 0;

   MPI_Init(&argc, &argv);
   MPI_Comm_rank(comm, &myid);
   MPI_Comm_size(comm, &num_procs);

   int parse = ParseArguments(argc, argv, &params, myid, num_procs);
   if (parse)
   {
      MPI_Finalize();
      return (parse == 2) ? 0 : 1; /* 2: help was printed */
   }

#if HYPREDRV_HYPRE_RELEASE_NUMBER < 30100
   /* The blk-absrowsum MGR prolongation of the built-in Q2-Q1 configuration is
      not functional in older hypre versions (crashes inside the MGR setup) */
   if (params.disc && !params.yaml_file)
   {
      if (!myid)
      {
         printf("Error: the built-in Q2-Q1 solver configuration requires "
                "hypre >= 3.1.0; provide a configuration file with -i instead\n");
      }
      MPI_Finalize();
      return 1;
   }
#endif

   config_arg =
      params.yaml_file ? params.yaml_file : (char *)DiscretizationDefaultConfig(&params);

   if (params.use_pcd && !params.yaml_file && !strstr(config_arg, "pcd"))
   {
      int selected = 0;
      for (int i = 0; i < params.hypredrv_argc; i++)
      {
         if (strstr(params.hypredrv_argv[i], "pcd")) selected = 1;
      }
      if (!selected && !myid)
      {
         printf("Warning: the built-in solver does not use the PCD operators; select a "
                "'pcd' coarsest level with -i, e.g. -i fgmres-mgr-pcd.yml\n");
      }
   }

   if ((params.disc || params.dim == 3) && params.visualize)
   {
      if (!myid)
      {
         printf("Warning: visualization supports 2D Q1-Q1 runs only; disabling\n");
      }
      params.visualize = 0;
   }

   if (!myid)
   {
      printf("\n");
      printf("=====================================================\n");
      printf("          Lid-Driven Cavity Problem Setup\n");
      printf("=====================================================\n");
      const char *disc_names[] = {"Q1-Q1 stabilized", "Q2-Q1 (Taylor-Hood)",
                                  "RT0-P0 (H(div))"};
      printf("Physical dimensions:     %d x %d", (int)params.L[0], (int)params.L[1]);
      if (params.dim == 3) printf(" x %d", (int)params.L[2]);
      printf("\nGrid dimensions (nodes): %d x %d", (int)params.N[0], (int)params.N[1]);
      if (params.dim == 3) printf(" x %d", (int)params.N[2]);
      printf("\nProcessor topology:      %d x %d", (int)params.P[0], (int)params.P[1]);
      if (params.dim == 3) printf(" x %d", (int)params.P[2]);
      printf("\n");
      printf("Reynolds number:         %.1e\n", (double)params.Re);
      printf("Initial time step:       %.1e\n", (double)params.dt);
      printf("Adaptive time stepping:  %s\n", params.adaptive_dt ? "true" : "false");
      if (params.max_cfl > 0.0)
      {
         printf("Maximum CFL:             %.1f\n", (double)params.max_cfl);
      }
      printf("Regularized lid BC:      %s\n", params.regularize_bc ? "true" : "false");
      printf("Discretization:          %s\n", disc_names[params.disc]);
      printf("Final time:              %.1e\n", (double)params.final_time);
      if (params.visualize)
      {
         const char *format    = (params.visualize & 0x2) ? "ASCII" : "binary";
         const char *timesteps = (params.visualize & 0x4) ? "all" : "last only";
         printf("Visualization:           enabled (%s, %s timesteps)\n", format,
                timesteps);
      }
      else
      {
         printf("Visualization:           disabled\n");
      }
      printf("Verbosity level:         0x%llx\n", (long long)params.verbose);
      printf("=====================================================\n\n");
   }

   /* Initialize hypredrive library and create main object */
   HYPREDRV_SAFE_CALL(HYPREDRV_Initialize());
#if defined(HYPRE_RELEASE_NUMBER) && HYPRE_RELEASE_NUMBER >= 22900
   /* This driver calls hypre directly: initialize the hypre it links, which
    * is a separate instance from hypredrive's when hypre is a static library. */
   HYPRE_Initialize();
#endif

   /* Print library info if requested */
   if (params.verbose & 0x1)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_PrintLibInfo(comm, 1));
   }

   /* Print system info if requested */
   if (params.verbose & 0x2)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_PrintSystemInfo(comm));
   }
   HYPREDRV_SAFE_CALL(HYPREDRV_Create(comm, &hypredrv));
   HYPREDRV_SAFE_CALL(HYPREDRV_SetLibraryMode(hypredrv));
   {
      HYPRE_Int n_print       = (params.verbose >= 1) ? 2 : 0;
      HYPRE_Int hypredrv_argc = 1 + params.hypredrv_argc + n_print;
      char     *hypredrv_argv[hypredrv_argc];
      hypredrv_argv[0] = config_arg;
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
   /* Create distributed mesh object */
   if (params.dim == 3)
   {
      if (CreateDistMesh3D(comm, params.L[0], params.L[1], params.L[2], params.N[0],
                           params.N[1], params.N[2], params.P[0], params.P[1],
                           params.P[2], &mesh))
      {
         MPI_Finalize();
         return 1;
      }
   }
   else
   {
      CreateDistMesh2D(comm, params.L[0], params.L[1], params.N[0], params.N[1],
                       params.P[0], params.P[1], &mesh);
      mesh->dim = 2;
   }

   /* Create the discretization dispatch context (ghost data or Q2-Q1 grids) */
   if (DiscretizationCreate(&params, mesh, &disc))
   {
      MPI_Finalize();
      return 1;
   }

   /* Create state vectors */
   for (int i = 0; i < 2; i++)
   {
      HYPRE_IJVectorCreate(MPI_COMM_WORLD, mesh->dof_ilower, mesh->dof_iupper, &vec_s[i]);
      HYPRE_IJVectorSetObjectType(vec_s[i], HYPRE_PARCSR);
      HYPREDRV_IJ_VECTOR_INIT_HOST(vec_s[i]);
   }
   HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorSet(hypredrv, 2, vec_s));

   /* The pressure mesh is fixed. Build Mp and Ap once and update Fp at
    * each Newton step for both Q1-Q1 and Q2-Q1 (RT0 builds its own operators). */
   if (params.use_pcd && params.disc != 2 && params.dim == 3)
   {
      CreatePCDOperators3D(mesh, &params, &pcd);
   }
   else if (params.use_pcd && params.disc != 2)
   {
      CreatePCDOperators(mesh, &params, &pcd);
   }

   if (params.disc == 2)
   {
      /* RT0/H(div): register ADS aux operators (G, C, coords) and the AL scaled-mass
       * PCD Schur operators once; constant in the mesh. */
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_DISCRETE_GRADIENT, (HYPRE_Matrix)disc->rt0_G));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_DISCRETE_CURL, (HYPRE_Matrix)disc->rt0_C));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxVector(
         hypredrv, HYPREDRV_AUX_VEC_COORD_X, (HYPRE_Vector)disc->rt0_coord[0]));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxVector(
         hypredrv, HYPREDRV_AUX_VEC_COORD_Y, (HYPRE_Vector)disc->rt0_coord[1]));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxVector(
         hypredrv, HYPREDRV_AUX_VEC_COORD_Z, (HYPRE_Vector)disc->rt0_coord[2]));
   }

   /* The scaled-mass Schur operators of the augmented Lagrangian are constant:
    * with apply_order 0 the PCD action Mp^-1 Fp Mp^-1 equals (nu+gamma) Mp^-1
    * before the sign. Set them once, since each call forces a new MGR setup. */
   if (params.disc == 2)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_PCD_FP, (HYPRE_Matrix)disc->rt0_Fp));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_PCD_AP, (HYPRE_Matrix)disc->rt0_Mp));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_PCD_MP, (HYPRE_Matrix)disc->rt0_Mp));
   }
   else if (params.use_pcd && params.al_gamma > 0.0)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_PCD_FP, (HYPRE_Matrix)pcd->Fp_al));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_PCD_AP, (HYPRE_Matrix)pcd->Mp));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_PCD_MP, (HYPRE_Matrix)pcd->Mp));
   }
   else if (params.use_pcd)
   {
      /* Ap and Mp are constant on the fixed mesh; only Fp updates per Newton step. */
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_PCD_AP, (HYPRE_Matrix)pcd->Ap));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
         hypredrv, HYPREDRV_AUX_MAT_PCD_MP, (HYPRE_Matrix)pcd->Mp));
   }

   double  current_time = 0.0;
   double *step_times   = NULL;
   int     step_cap     = 0;
   int     newton_iter, t_step = 0;

   /* Time solver loop */
   for (t_step = 0;
        params.nsteps > 0 ? (t_step < params.nsteps)
                          : ((t_step == 0 && current_time < params.final_time) ||
                             (params.final_time - current_time > 1.0e-12 * params.dt));
        ++t_step)
   {
      if (params.nsteps == 0 && current_time + params.dt > params.final_time)
      {
         params.dt = params.final_time - current_time;
      }
      current_time += params.dt;

      /* Record each step's physical time for the PVD collection (dt may vary) */
      if (!myid && (params.visualize & 0x4))
      {
         if (t_step >= step_cap)
         {
            step_cap = step_cap ? 2 * step_cap : 64;
            double *grown =
               (double *)realloc(step_times, (size_t)step_cap * sizeof(double));
            if (!grown)
            {
               fprintf(stderr, "[rank %d] Error: cannot record %d time steps\n", myid,
                       step_cap);
               MPI_Abort(MPI_COMM_WORLD, -1);
            }
            step_times = grown;
         }
         step_times[t_step] = current_time;
      }

      /* Begin timestep annotation (level 0) - stats accumulated automatically */
      HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateLevelBegin(hypredrv, 0, "timestep", t_step));

      /* Initialize u_now with the solution from the previous time step */
      HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorCopy(hypredrv, 1, 0));

      /* Retrieve solution values from the old state (U^{n - 1}) and exchange ghost data
       */
      HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorGetValues(hypredrv, 1, &u_old));
      DiscretizationExchangeGhosts(disc, u_old, SOLUTION_OLD);

      /* Non-linear solver loop */
      for (newton_iter = 0; newton_iter < 20; newton_iter++)
      {
         /* Begin Newton iteration annotation (level 1) */
         HYPREDRV_SAFE_CALL(
            HYPREDRV_AnnotateLevelBegin(hypredrv, 1, "newton", newton_iter));

         /* Retrieve solution values from the current state (U^{n}) and exchange ghost
          * data */
         HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorGetValues(hypredrv, 0, &u_now));
         DiscretizationExchangeGhosts(disc, u_now, SOLUTION_CURRENT);

         /* Assemble linear system: J ΔU = -R */
         DiscretizationBuildNewtonSystem(disc, hypredrv, u_old, u_now, &A, &b, &res_norm);

         /* Check Newton convergence */
         if (newton_iter > 0 && res_norm < params.newton_tol)
         {
            /* Free memory */
            HYPRE_IJMatrixDestroy(A);
            HYPRE_IJVectorDestroy(b);

            HYPREDRV_SAFE_CALL(
               HYPREDRV_AnnotateLevelEnd(hypredrv, 1, "newton", newton_iter));
            break;
         }

         /* Tell hypredrv about the dof types and null space modes */
         DiscretizationSetDofData(disc, hypredrv);
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetMatrix(hypredrv, (HYPRE_Matrix)A));
         DiscretizationSetNullSpace(disc, hypredrv);
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetRHS(hypredrv, (HYPRE_Vector)b));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetInitialGuess(hypredrv, NULL));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetPrecMatrix(hypredrv, NULL));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemResetInitialGuess(hypredrv));

         /* Rebuild Fp at the current Newton state and pass the PCD operators.
          * Q1-Q1 uses disc->g_u_k (already exchanged above); Q2-Q1 samples the
          * Q2 velocity at the Q1 pressure nodes (BuildPCDFpQ2Q1). The constant
          * RT0 and augmented-Lagrangian operators were set before the time loop. */
         if (params.use_pcd && params.disc != 2 && params.al_gamma <= 0.0)
         {
            if (params.dim == 3)
            {
               BuildPCDFp3D(mesh, &params, u_now, pcd);
            }
            else if (params.disc)
            {
               BuildPCDFpQ2Q1(mesh, &params, disc->q2q1, u_now, pcd);
            }
            else
            {
               BuildPCDFp(mesh, &params, u_now, disc->g_u_k, pcd);
            }
            HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetAuxMatrix(
               hypredrv, HYPREDRV_AUX_MAT_PCD_FP, (HYPRE_Matrix)pcd->Fp));
         }

         if (params.verbose & 0x4)
         {
            if (!myid) printf("Printing linear system...");
            HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemPrint(hypredrv));
            if (!myid) printf(" Done!\n");
         }

         /* Build and apply linear solver */
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverCreate(hypredrv));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverSetup(hypredrv));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverApply(hypredrv));
         /* Capture the linear iteration count now: a line search below re-builds
          * the Newton system for residual evaluation, which resets solver stats. */
         int ls_num_iter = 0;
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverGetNumIter(hypredrv, &ls_num_iter));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverDestroy(hypredrv));

         /* U = U + ΔU, optionally with a backtracking (Armijo) line search for
          * Newton globalization. At high Re/CFL the full Newton step from a cold
          * start can overshoot and diverge even with an exact linear solve; the
          * line search damps the step to keep the nonlinear residual decreasing,
          * which is a nonlinear-solver concern independent of the preconditioner. */
         if (!params.linesearch)
         {
            HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorApplyCorrection(hypredrv, 0));
         }
         else
         {
            HYPRE_Int      nloc  = (HYPRE_Int)(mesh->dof_iupper - mesh->dof_ilower + 1);
            HYPRE_Complex *u_cur = NULL;
            if (ls_cap < nloc)
            {
               free(ls_u_saved);
               free(ls_du);
               ls_u_saved = (HYPRE_Complex *)malloc((size_t)nloc * sizeof(HYPRE_Complex));
               ls_du      = (HYPRE_Complex *)malloc((size_t)nloc * sizeof(HYPRE_Complex));
               ls_cap     = nloc;
            }
            HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorGetValues(hypredrv, 0, &u_cur));
            for (HYPRE_Int i = 0; i < nloc; i++) ls_u_saved[i] = u_cur[i];
            HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorApplyCorrection(hypredrv, 0));
            /* Applying the correction can migrate the state to the device. */
            HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorGetValues(hypredrv, 0, &u_cur));
            for (HYPRE_Int i = 0; i < nloc; i++) ls_du[i] = u_cur[i] - ls_u_saved[i];

            /* residual at the full step, then backtrack while it exceeds the
             * pre-step residual (res_norm) by the Armijo measure */
            HYPRE_Real alpha = 1.0, res_try = 0.0;
            for (int bt = 0; bt < 6; bt++)
            {
               HYPRE_IJMatrix Als;
               HYPRE_IJVector bls;
               DiscretizationExchangeGhosts(disc, u_cur, SOLUTION_CURRENT);
               DiscretizationBuildNewtonSystem(disc, hypredrv, u_old, u_cur, &Als, &bls,
                                               &res_try);
               HYPRE_IJMatrixDestroy(Als);
               HYPRE_IJVectorDestroy(bls);
               if (res_try <= (1.0 - 1.0e-4 * alpha) * res_norm || alpha < 0.06) break;
               alpha *= 0.5;
               for (HYPRE_Int i = 0; i < nloc; i++)
                  u_cur[i] = ls_u_saved[i] + alpha * ls_du[i];
            }
            if (params.verbose > 0 && alpha < 1.0 && !myid)
               printf("    [line search] alpha=%.3g (res %.2e -> %.2e)\n", (double)alpha,
                      (double)res_norm, (double)res_try);
         }

         /* Report running log */
         if (params.verbose > 0)
         {
            int    num_iterations = ls_num_iter;
            double cfl            = params.dt / mesh->h[2];
            double norm_u, norm_v, norm_p;

            DiscretizationComputeNorms(disc, b, &norm_u, &norm_v, &norm_p);
            if (!myid)
            {
               printf(
                  "Time step: %3d | Time: %.4e [s] | CFL: %8.2f | NL: %2d | Lin: %3d | ",
                  t_step + 1, current_time, cfl, newton_iter + 1, num_iterations);
               printf("L2(u)=%.2e  L2(v)=%.2e  L2(p)=%.2e\n", norm_u, norm_v, norm_p);
            }
         }

         /* Free memory */
         HYPRE_IJMatrixDestroy(A);
         HYPRE_IJVectorDestroy(b);

         /* End Newton iteration annotation (level 1) */
         HYPREDRV_SAFE_CALL(
            HYPREDRV_AnnotateLevelEnd(hypredrv, 1, "newton", newton_iter));
      }
      if (!myid && params.verbose > 0 && newton_iter > 1) printf("\n");

      /* Update timestep based on Newton convergence */
      UpdateTimeStep(&params, newton_iter, mesh->h[2]);

      /* End timestep annotation (level 0) - stats finalized automatically */
      HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateLevelEnd(hypredrv, 0, "timestep", t_step));

      /* Save output */
      if (params.visualize && params.dim != 3)
      {
         int is_last_timestep =
            params.nsteps > 0 ? (t_step + 1 >= params.nsteps)
                              : (params.final_time - current_time <= 1.0e-12 * params.dt);
         int write_all = (params.visualize & 0x4) != 0;
         if (write_all || is_last_timestep)
         {
            /* Re-fetch: a Newton pass that hit the iteration cap corrected (and,
             * on GPUs, migrated) the state after u_now was taken. */
            HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorGetValues(hypredrv, 0, &u_now));
            WriteVTKsolutionVector(mesh, &params, u_now, disc->g_u_k, t_step + 1);
         }
      }

      /* Update "old" and "new" state vectors (U^{n} = U^{n + 1})*/
      HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorUpdateAll(hypredrv));
   }

   /* StateVectorUpdateAll rotated the completed solution into slot 1. */
   if (params.verbose > 0)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_StateVectorGetValues(hypredrv, 1, &u_now));
      double ke = DiscretizationKineticEnergy(disc, u_now);
      if (!myid) printf("\nFinal kinetic energy: %.6e\n", ke);
   }

   /* Free memory */
   free(ls_u_saved);
   free(ls_du);
   DestroyPCDOperators(&pcd);
   DestroyDistMesh2D(&mesh);
   DiscretizationDestroy(&disc);
   for (int i = 0; i < 2; i++)
   {
      HYPRE_IJVectorDestroy(vec_s[i]);
   }

   /* Print timestep statistics summary (uses internal stats system) */
   if (!myid && (params.verbose & 0x1))
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_StatsLevelPrint(hypredrv, 0));
   }

   if (!myid && params.visualize)
   {
      WritePVDCollection(&params, num_procs, step_times ? step_times : &current_time,
                         t_step);
   }
   free(step_times);

   if (!myid && (params.verbose & 0x1)) HYPREDRV_SAFE_CALL(HYPREDRV_StatsPrint(hypredrv));
   if (params.verbose & 0x2) HYPREDRV_SAFE_CALL(HYPREDRV_PrintExitInfo(comm, argv[0]));

   HYPREDRV_SAFE_CALL(HYPREDRV_Destroy(&hypredrv));
   HYPREDRV_SAFE_CALL(HYPREDRV_Finalize());
#if defined(HYPRE_RELEASE_NUMBER) && HYPRE_RELEASE_NUMBER >= 22900
   HYPRE_Finalize(); /* no-op when hypredrive shares this hypre */
#endif
   MPI_Finalize();

   return 0;
}
