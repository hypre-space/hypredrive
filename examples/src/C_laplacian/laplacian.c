/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <math.h> // fabs
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "HYPREDRV.h"
#include "HYPREDRV_utils.h"
// #define VTK_USE_ASCII 0

#if defined(HYPRE_RELEASE_NUMBER) && HYPRE_RELEASE_NUMBER >= 21900
#define HYPREDRV_IJ_MATRIX_INIT_HOST(mat) \
   HYPRE_IJMatrixInitialize_v2((mat), HYPRE_MEMORY_HOST)
#define HYPREDRV_IJ_VECTOR_INIT_HOST(vec) \
   HYPRE_IJVectorInitialize_v2((vec), HYPRE_MEMORY_HOST)
#else
#define HYPREDRV_IJ_MATRIX_INIT_HOST(mat) HYPRE_IJMatrixInitialize((mat))
#define HYPREDRV_IJ_VECTOR_INIT_HOST(vec) HYPRE_IJVectorInitialize((vec))
#endif

/* Struct/SStruct systems need hypre >= 3.0.0 (as hypredrive does). */
#if defined(HYPRE_RELEASE_NUMBER) && HYPRE_RELEASE_NUMBER >= 30000
#define LAPLACIAN_HAVE_STRUCTURED 1
#include "HYPRE_sstruct_mv.h"
#include "HYPRE_struct_mv.h"
#ifdef HYPRE_USING_GPU
#include "_hypre_utilities.h" /* device staging of box values */
#endif
#else
#define LAPLACIAN_HAVE_STRUCTURED 0
#endif

/* Object type the linear system is built with (-m) */
enum
{
   LAPLACIAN_IJ = 0,
   LAPLACIAN_STRUCT,
   LAPLACIAN_SSTRUCT
};

/*==========================================================================
 *   3D Laplacian PDE Solver with Multiple Stencil Options
 *==========================================================================
 *
 *   Grid Partitioning:
 *   ------------------
 *                   P[2]
 *                    ↑     Processor Grid: P[0] × P[1] × P[2]
 *                    |   /  Each proc owns a local block
 *                    |  /   of size n[0] × n[1] × n[2]
 *                    | /
 *            P[1] ←--C
 *                   /
 *                  /
 *                 /
 *                ↙ P[0]
 *
 *   PDE Problem:
 *   ------------
 *   -∇·(c∇u) = 0    in Ω = [0,1]³
 *        u = 0      on ∂Ω, except
 *        u = 1      on y = 0
 *
 *   Available Stencils:
 *   ------------------
 *     7-point: (C) + 6 face neighbors
 *                    2nd order, M-matrix
 *
 *    19-point: (C) + 6 face + 12 edge neighbors
 *                    2nd order, M-matrix
 *
 *    27-point: (C) + all neighbors in 3×3×3 cube
 *                    2nd order, M-matrix
 *
 *   125-point: (C) + all neighbors in 5×5×5 cube
 *                    2nd order, M-matrix
 *
 *   Matrix/vector objects (-m):
 *   ---------------------------
 *     ij       HYPRE_IJMatrix/IJVector (default; all stencils)
 *     struct   HYPRE_StructMatrix/StructVector, 7-point stencil, for the
 *              Struct/SStruct PFMG/SMG solvers
 *     sstruct  HYPRE_SStructMatrix/SStructVector, 7-point stencil, for SSAMG,
 *              Split and SysPFMG; -amr <L> adds L refinement levels, one
 *              part per level (see the Struct/SStruct section below)
 *==========================================================================*/

/*--------------------------------------------------------------------------
 * Problem parameters struct
 *--------------------------------------------------------------------------*/
typedef struct
{
   HYPRE_Int  visualize;     /* Visualize solution in VTK format */
   HYPRE_Int  print;         /* Print matrices/vectors to file */
   HYPRE_Int  verbose;       /* Verbosity level bitset */
   HYPRE_Int  nsolve;        /* Number of times to solve the system */
   HYPRE_Int  N[3];          /* Grid dimensions */
   HYPRE_Int  P[3];          /* Processor grid dimensions */
   HYPRE_Real c[6];          /* Diffusion coefficients */
   HYPRE_Int  stencil;       /* Stencil type (7, 19, 27 or 125) */
   HYPRE_Int  matrix_type;   /* LAPLACIAN_IJ, LAPLACIAN_STRUCT or LAPLACIAN_SSTRUCT */
   HYPRE_Int  amr_levels;    /* Refinement levels of the SStruct grid (0: none) */
   char      *yaml_file;     /* YAML configuration file */
   HYPRE_Int  hypredrv_argc; /* Number of hypredrive override args (incl. -a) */
   char     **hypredrv_argv; /* Hypredrive override args, starting at -a */
} ProblemParams;

/*--------------------------------------------------------------------------
 * Distributed Mesh struct
 *--------------------------------------------------------------------------*/
typedef struct
{
   MPI_Comm      cart_comm;  /* Cartesian communicator */
   HYPRE_Int     mypid;      /* Local partition ID (rank ID) */
   HYPRE_Int     gdims[3];   /* Global dimensions (nx, ny, nz) */
   HYPRE_Int     pdims[3];   /* Processor grid dimensions (Px, Py, Pz) */
   HYPRE_Int     coords[3];  /* Process coordinates in processor grid */
   HYPRE_Int     nlocal[3];  /* Local dimensions */
   int           nbrs[14];   /* Neighbor rank indices */
   HYPRE_Int     local_size; /* Local problem size */
   HYPRE_BigInt  ilower;     /* Lower bound of local rows */
   HYPRE_BigInt  iupper;     /* Upper bound of local rows */
   HYPRE_BigInt *pstarts[3]; /* Partition prefix sums for each dimension */
   HYPRE_Real    gsizes[3];  /* Global grid sizes */
} DistMesh;

/*--------------------------------------------------------------------------
 * Prototypes
 *--------------------------------------------------------------------------*/

int PrintUsage(void);
int CreateDistMesh(MPI_Comm, HYPRE_Int, HYPRE_Int, HYPRE_Int, HYPRE_Int, HYPRE_Int,
                   HYPRE_Int, DistMesh **);
int DestroyDistMesh(DistMesh **);
int ParseArguments(int, char **, ProblemParams *, int, int);
int BuildLaplacianSystem_7pt(DistMesh *, ProblemParams *, HYPRE_IJMatrix *,
                             HYPRE_IJVector *);
int BuildLaplacianSystem_19pt(DistMesh *, ProblemParams *, HYPRE_IJMatrix *,
                              HYPRE_IJVector *);
int BuildLaplacianSystem_27pt(DistMesh *, ProblemParams *, HYPRE_IJMatrix *,
                              HYPRE_IJVector *);
int BuildLaplacianSystem_125pt(DistMesh *, ProblemParams *, HYPRE_IJMatrix *,
                               HYPRE_IJVector *);
int WriteVTKsolution(DistMesh *, ProblemParams *, HYPRE_Real *);

/*--------------------------------------------------------------------------
 * Print usage info
 *--------------------------------------------------------------------------*/
int
PrintUsage(void)
{
   printf("\n");
   printf("Usage: ${MPIEXEC_COMMAND} <np> ./laplacian [options]\n");
   printf("\n");
   printf("Options:\n");
   printf(
      "  -i <file>         : YAML configuration file for solver settings (Optional)\n");
   printf("  -a|--args ...     : Hypredrive YAML overrides, e.g. -a "
          "--solver:pcg:max_iter 100\n");
   printf("                      (requires -i; must come last)\n");
   printf("  -n <nx> <ny> <nz> : Global grid dimensions (default: 10 10 10)\n");
   printf("  -c <cx> <cy> <cz> : Diffusion coefficients (default: 1.0 1.0 1.0)\n");
   printf("  -P <Px> <Py> <Pz> : Processor grid dimensions (1 1 1)\n");
   printf("  -s <val>          : Stencil type: 7 19 27 125 (7)\n");
   printf("  -m <type>         : Matrix/vector objects: ij struct sstruct (ij)\n");
   printf("                         struct/sstruct use the 7-point stencil and the\n");
   printf("                         Struct/SStruct solvers (pfmg, smg / ssamg, split, "
          "syspfmg);\n");
   printf("                         they require hypre >= 3.0.0\n");
   printf("  -amr <L>          : Refinement levels of the sstruct grid (0)\n");
   printf("                         each level refines the central half of the\n");
   printf("                         previous one and is a separate part\n");
   printf("  -ns|--nsolve <n>  : Number of times to solve the system (5)\n");
   printf("  -vis <m>          : Visualization mode (0)\n");
   printf("                         0: none\n");
   printf("                         1: ASCII VTK\n");
   printf("                         2: binary VTK\n");
   printf("  -v|--verbose <n>  : Verbosity bitset (3)\n");
   printf("                         0x1: Library info and linear solver statistics\n");
   printf("                         0x2: System information\n");
   printf("                         0x4: Linear system printing\n");
   printf("  -h|--help         : Print this message\n");
   printf("\n");

   return 0;
}

/* Report and return nonzero when option argv[i] is missing its n values */
static int
MissingValues(int argc, char *argv[], int i, int n, int myid)
{
   if (i + n < argc) return 0;
   if (!myid) printf("Error: %s requires %d value(s)\n", argv[i], n);
   return 1;
}

/*--------------------------------------------------------------------------
 * Parse command line arguments
 *--------------------------------------------------------------------------*/
int
ParseArguments(int argc, char *argv[], ProblemParams *params, int myid, int num_procs)
{
   /* Set defaults */
   params->visualize = 0;
   params->print     = 0;
   params->verbose   = 3;
   params->nsolve    = 5;
   for (int i = 0; i < 3; i++)
   {
      params->N[i]     = 10;
      params->P[i]     = 1;
      params->c[i]     = 1.0;
      params->c[i + 3] = 1.0;
   }
   params->stencil       = 7;
   params->matrix_type   = LAPLACIAN_IJ;
   params->amr_levels    = 0;
   params->yaml_file     = NULL;
   params->hypredrv_argc = 0;
   params->hypredrv_argv = NULL;

   /* Parse command line */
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
      else if (!strcmp(argv[i], "-n"))
      {
         if (i + 3 >= argc)
         {
            if (!myid) printf("Error: -n requires three values\n");
            return 1;
         }
         for (int j = 0; j < 3; j++)
         {
            params->N[j] = atoi(argv[++i]);
         }
      }
      else if (!strcmp(argv[i], "-c"))
      {
         if (i + 3 >= argc)
         {
            if (!myid) printf("Error: -c requires three values\n");
            return 1;
         }
         for (int j = 0; j < 3; j++)
         {
            params->c[j] = atof(argv[++i]);
         }
      }
      else if (!strcmp(argv[i], "-c2"))
      {
         if (i + 3 >= argc)
         {
            if (!myid) printf("Error: -c2 requires three values\n");
            return 1;
         }
         for (int j = 0; j < 3; j++)
         {
            params->c[j + 3] = atof(argv[++i]);
         }
      }
      else if (!strcmp(argv[i], "-P"))
      {
         if (i + 3 >= argc)
         {
            if (!myid) printf("Error: -P requires three values\n");
            return 1;
         }
         for (int j = 0; j < 3; j++)
         {
            params->P[j] = atoi(argv[++i]);
         }
      }
      else if (!strcmp(argv[i], "-s"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->stencil = atoi(argv[++i]);
      }
      else if (!strcmp(argv[i], "-m") || !strcmp(argv[i], "--matrix-type"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         const char *type = argv[++i];
         if (!strcmp(type, "ij")) params->matrix_type = LAPLACIAN_IJ;
         else if (!strcmp(type, "struct")) params->matrix_type = LAPLACIAN_STRUCT;
         else if (!strcmp(type, "sstruct")) params->matrix_type = LAPLACIAN_SSTRUCT;
         else
         {
            if (!myid) printf("Error: -m must be ij, struct or sstruct (got %s)\n", type);
            return 1;
         }
      }
      else if (!strcmp(argv[i], "-amr"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->amr_levels = atoi(argv[++i]);
      }
      else if (!strcmp(argv[i], "-ns") || !strcmp(argv[i], "--nsolve"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->nsolve = atoi(argv[++i]);
      }
      else if (!strcmp(argv[i], "-vis") || !strcmp(argv[i], "--visualize"))
      {
         params->visualize = 1;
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

   /* Overrides need a YAML configuration to apply to */
   if (params->hypredrv_argc && !params->yaml_file)
   {
      if (!myid) printf("Error: -a/--args requires a YAML configuration file (-i)\n");
      return 1;
   }

   /* Only these stencils have a system builder */
   if (params->stencil != 7 && params->stencil != 19 && params->stencil != 27 &&
       params->stencil != 125)
   {
      if (!myid)
      {
         printf("Error: -s must be 7, 19, 27 or 125 (got %lld)\n",
                (long long)params->stencil);
      }
      return 1;
   }

   /* Struct/SStruct objects: 7-point stencil only, and refinement needs SStruct parts */
   if (params->matrix_type != LAPLACIAN_IJ)
   {
      if (!LAPLACIAN_HAVE_STRUCTURED)
      {
         if (!myid) printf("Error: -m struct/sstruct requires hypre >= 3.0.0\n");
         return 1;
      }
      if (params->stencil != 7)
      {
         if (!myid)
            printf("Error: -m struct/sstruct supports the 7-point stencil only\n");
         return 1;
      }
   }
   if (params->amr_levels < 0 || params->amr_levels > 7 ||
       (params->amr_levels > 0 && params->matrix_type != LAPLACIAN_SSTRUCT))
   {
      if (!myid) printf("Error: -amr takes 0 to 7 levels and requires -m sstruct\n");
      return 1;
   }

   /* Grid spacing is 1/(N-1) and the processor grid feeds MPI_Cart_create */
   for (int d = 0; d < 3; d++)
   {
      if (params->N[d] < 2 || params->P[d] < 1)
      {
         if (!myid)
         {
            printf("Error: -n entries must be >= 2 and -P entries >= 1 (got N = %lld, "
                   "P = %lld)\n",
                   (long long)params->N[d], (long long)params->P[d]);
         }
         return 1;
      }
   }

   /* Verify processor grid matches total number of processes */
   if (params->P[0] * params->P[1] * params->P[2] != num_procs)
   {
      if (!myid)
      {
         printf("Error: Number of processes (%d) must match processor grid dimensions "
                "(%lld x %lld x %lld = %lld)\n",
                num_procs, (long long)params->P[0], (long long)params->P[1],
                (long long)params->P[2],
                (long long)(params->P[0] * params->P[1] * params->P[2]));
      }
      return 1;
   }

   /* Verify the global grid can be partitioned */
   for (int d = 0; d < 3; d++)
   {
      char *name[] = {"First", "Second", "Third"};
      if (params->P[d] > params->N[d])
      {
         if (!myid)
         {
            printf(
               "Error: %s grid dimension (N = %lld) must be larger than the number of "
               "ranks (P = %lld)\n",
               name[d], (long long)params->N[d], (long long)params->P[d]);
         }
         return 1;
      }
   }

   return 0;
}

#if LAPLACIAN_HAVE_STRUCTURED
/*==========================================================================
 *   Struct/SStruct systems (7-point stencil, hypre >= 3.0.0)
 *==========================================================================
 *
 *   -m struct   builds a HYPRE_StructMatrix/HYPRE_StructVector on the same
 *               grid and partition as the IJ system, for the standalone
 *               PFMG/SMG solvers or a Krylov solver preconditioned by them.
 *
 *   -m sstruct  builds a HYPRE_SStructMatrix/HYPRE_SStructVector for SSAMG,
 *               Split or SysPFMG. With -amr <L> the grid is a composite
 *               adaptive mesh with one part per refinement level:
 *
 *                  part 0:   the whole domain, N[0] x N[1] x N[2] cells
 *                  part l+1: the central half of part l in each direction,
 *                            refined by two
 *
 *               +-----------------------+
 *               |        part 0         |   Cells of part l lying under part
 *               |    +-----------+      |   l+1 are covered: they keep an
 *               |    |  part 1   |      |   identity row and carry no
 *               |    |  +-----+  |      |   physics. The levels are coupled
 *               |    |  |  2  |  |      |   across each coarse-fine interface
 *               |    |  +-----+  |      |   by graph (non-stencil) entries.
 *               |    +-----------+      |
 *               +-----------------------+
 *
 *   The operator is a cell-centered finite-volume discretization. A face
 *   between two cells of level l carries the coefficient c_d * h_l (face
 *   area over center distance, with h_l = 2^-l in units of the coarse
 *   spacing). A coarse cell exchanges flux with each of the four fine cells
 *   across a coarse-fine face with coefficient (2/3) * c_d * h_{l+1}: fine
 *   face area h_{l+1}^2 over the center distance (3/2) h_{l+1}. The matrix is
 *   symmetric, and on a single level it is the IJ 7-point system.
 *==========================================================================*/

enum
{
   LAPLACIAN_MAX_PARTS = 8,
   LAPLACIAN_MAX_LINKS = 8 /* 3 coarse neighbors + 4 fine neighbors, rounded up */
};

/* Boxes are inclusive index ranges in the index space of their own part. */
typedef struct
{
   int       nparts;
   HYPRE_Int lo[LAPLACIAN_MAX_PARTS][3], hi[LAPLACIAN_MAX_PARTS][3];   /* part */
   HYPRE_Int rlo[LAPLACIAN_MAX_PARTS][3], rhi[LAPLACIAN_MAX_PARTS][3]; /* covered */
   HYPRE_Int llo[LAPLACIAN_MAX_PARTS][3], lhi[LAPLACIAN_MAX_PARTS][3]; /* this rank */
   int       owns[LAPLACIAN_MAX_PARTS];
} PartLayout;

/* One matrix row: stencil entries {C, -x, +x, -y, +y, -z, +z}, the right-hand
 * side, and the graph entries coupling the cell to other parts. */
typedef struct
{
   HYPRE_Real stencil[7];
   HYPRE_Real rhs;
   int        nlinks;
   HYPRE_Int  to_part[LAPLACIAN_MAX_LINKS];
   HYPRE_Int  to_index[LAPLACIAN_MAX_LINKS][3];
   HYPRE_Real value[LAPLACIAN_MAX_LINKS];
} CellRow;

typedef struct
{
   HYPRE_StructGrid    grid;
   HYPRE_StructStencil stencil;
   HYPRE_StructMatrix  A;
   HYPRE_StructVector  b;
} StructSystem;

typedef struct
{
   HYPRE_SStructGrid    grid;
   HYPRE_SStructStencil stencil;
   HYPRE_SStructGraph   graph;
   HYPRE_SStructMatrix  A;
   HYPRE_SStructVector  b;
} SStructSystem;

static const HYPRE_Int laplacian_offsets[7][3] = {
   {0, 0, 0}, {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};

static int
InBox(const HYPRE_Int idx[3], const HYPRE_Int lo[3], const HYPRE_Int hi[3])
{
   return idx[0] >= lo[0] && idx[0] <= hi[0] && idx[1] >= lo[1] && idx[1] <= hi[1] &&
          idx[2] >= lo[2] && idx[2] <= hi[2];
}

/* Lay out the parts and this rank's box on each. Part 0 uses the partition of
 * the distributed mesh; finer parts are cut by the same processor grid.
 * Returns nonzero when a level is too small to refine. */
static int
CreatePartLayout(const DistMesh *mesh, HYPRE_Int amr_levels, PartLayout *layout)
{
   memset(layout, 0, sizeof(*layout));
   layout->nparts = (int)amr_levels + 1;
   for (int d = 0; d < 3; d++)
   {
      layout->lo[0][d] = 0;
      layout->hi[0][d] = mesh->gdims[d] - 1;
   }
   for (int l = 0; l < layout->nparts; l++)
   {
      layout->owns[l] = 1;
      for (int d = 0; d < 3; d++)
      {
         HYPRE_Int n = layout->hi[l][d] - layout->lo[l][d] + 1;
         if (l == 0)
         {
            layout->llo[l][d] = (HYPRE_Int)mesh->pstarts[d][mesh->coords[d]];
            layout->lhi[l][d] = (HYPRE_Int)mesh->pstarts[d][mesh->coords[d] + 1] - 1;
         }
         else
         {
            long long first   = ((long long)n * mesh->coords[d]) / mesh->pdims[d];
            long long next    = ((long long)n * (mesh->coords[d] + 1)) / mesh->pdims[d];
            layout->llo[l][d] = layout->lo[l][d] + (HYPRE_Int)first;
            layout->lhi[l][d] = layout->lo[l][d] + (HYPRE_Int)next - 1;
         }
         if (layout->llo[l][d] > layout->lhi[l][d]) layout->owns[l] = 0;
         if (l + 1 < layout->nparts)
         {
            /* The refined region stays strictly inside its part. */
            if (n < 4) return 1;
            layout->rlo[l][d]    = layout->lo[l][d] + n / 4;
            layout->rhi[l][d]    = layout->rlo[l][d] + n / 2 - 1;
            layout->lo[l + 1][d] = 2 * layout->rlo[l][d];
            layout->hi[l + 1][d] = 2 * layout->rhi[l][d] + 1;
         }
      }
   }
   return 0;
}

/* Finite-volume row of cell `idx` on `part`. Dirichlet boundaries: u = 1 on
 * y = 0 and u = 0 elsewhere, exactly as in the IJ 7-point system. */
static void
LaplacianCellRow(const PartLayout *layout, const HYPRE_Real *c, int part,
                 const HYPRE_Int idx[3], CellRow *row)
{
   HYPRE_Real h        = ldexp(1.0, -part);
   int        has_fine = part + 1 < layout->nparts;
   memset(row, 0, sizeof(*row));
   if (has_fine && InBox(idx, layout->rlo[part], layout->rhi[part]))
   {
      row->stencil[0] = 1.0; /* covered by the next level */
      return;
   }
   for (int d = 0; d < 3; d++)
   {
      for (int side = -1; side <= 1; side += 2)
      {
         int        entry  = 1 + 2 * d + (side > 0);
         HYPRE_Real coef   = c[d] * h;
         HYPRE_Int  nbr[3] = {idx[0], idx[1], idx[2]};
         nbr[d] += side;
         if (!InBox(nbr, layout->lo[part], layout->hi[part]))
         {
            if (part == 0)
            {
               /* Domain boundary */
               row->stencil[0] += coef;
               if (d == 1 && side < 0) row->rhs += h;
               continue;
            }
            /* The coarse cell across the boundary of this refined part */
            int k           = row->nlinks++;
            row->to_part[k] = part - 1;
            for (int t = 0; t < 3; t++) row->to_index[k][t] = idx[t] / 2;
            row->to_index[k][d] = side < 0 ? idx[d] / 2 - 1 : (idx[d] + 1) / 2;
            row->value[k]       = -(2.0 / 3.0) * coef;
            row->stencil[0] += (2.0 / 3.0) * coef;
         }
         else if (has_fine && InBox(nbr, layout->rlo[part], layout->rhi[part]))
         {
            /* The four fine cells on the facing side of a covered neighbor */
            int        t1 = (d + 1) % 3, t2 = (d + 2) % 3;
            HYPRE_Real w = (2.0 / 3.0) * c[d] * 0.5 * h;
            for (int a = 0; a < 2; a++)
            {
               for (int b = 0; b < 2; b++)
               {
                  int k                = row->nlinks++;
                  row->to_part[k]      = part + 1;
                  row->to_index[k][d]  = side > 0 ? 2 * nbr[d] : 2 * nbr[d] + 1;
                  row->to_index[k][t1] = 2 * idx[t1] + a;
                  row->to_index[k][t2] = 2 * idx[t2] + b;
                  row->value[k]        = -w;
                  row->stencil[0] += w;
               }
            }
         }
         else
         {
            row->stencil[entry] = -coef;
            row->stencil[0] += coef;
         }
      }
   }
}

/* hypre reads the values of a Struct/SStruct SetBoxValues call in the memory
 * location of the object. On GPU builds new objects live where hypre's global
 * memory location points, so host-built values are staged there first. */
static HYPRE_Real *
StructuredValuesStage(HYPRE_Real *host, size_t count)
{
#ifdef HYPRE_USING_GPU
   HYPRE_MemoryLocation location = HYPRE_MEMORY_HOST;
   HYPRE_GetMemoryLocation(&location);
   if (location == HYPRE_MEMORY_DEVICE)
   {
      HYPRE_Real *staged = hypre_TAlloc(HYPRE_Real, count, HYPRE_MEMORY_DEVICE);
      hypre_TMemcpy(staged, host, HYPRE_Real, count, HYPRE_MEMORY_DEVICE,
                    HYPRE_MEMORY_HOST);
      free(host);
      return staged;
   }
#else
   (void)count;
#endif
   return host;
}

static void
StructuredValuesFree(HYPRE_Real *values)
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

/* Stencil coefficients (7 per cell) and right-hand side of this rank's box. */
static void
LaplacianBoxValues(const PartLayout *layout, const HYPRE_Real *c, int part,
                   HYPRE_Real **matrix_values, HYPRE_Real **rhs_values)
{
   const HYPRE_Int *lo = layout->llo[part], *hi = layout->lhi[part];
   size_t           ncells = (size_t)(hi[0] - lo[0] + 1) * (size_t)(hi[1] - lo[1] + 1) *
                   (size_t)(hi[2] - lo[2] + 1);
   HYPRE_Real *values = (HYPRE_Real *)malloc(7 * ncells * sizeof(HYPRE_Real));
   HYPRE_Real *rhs    = (HYPRE_Real *)malloc(ncells * sizeof(HYPRE_Real));
   size_t      cell   = 0;
   CellRow     row;
   if (!values || !rhs) MPI_Abort(MPI_COMM_WORLD, 1);
   for (HYPRE_Int k = lo[2]; k <= hi[2]; k++)
   {
      for (HYPRE_Int j = lo[1]; j <= hi[1]; j++)
      {
         for (HYPRE_Int i = lo[0]; i <= hi[0]; i++)
         {
            HYPRE_Int idx[3] = {i, j, k};
            LaplacianCellRow(layout, c, part, idx, &row);
            memcpy(values + 7 * cell, row.stencil, sizeof(row.stencil));
            rhs[cell++] = row.rhs;
         }
      }
   }
   *matrix_values = StructuredValuesStage(values, 7 * ncells);
   *rhs_values    = StructuredValuesStage(rhs, ncells);
}

static int
BuildStructSystem_7pt(DistMesh *mesh, ProblemParams *params, StructSystem *sys)
{
   PartLayout  layout;
   HYPRE_Int   entries[7] = {0, 1, 2, 3, 4, 5, 6};
   HYPRE_Real *values = NULL, *rhs = NULL;
   CreatePartLayout(mesh, 0, &layout);
   HYPRE_Int *lo = layout.llo[0], *hi = layout.lhi[0];

   HYPRE_StructGridCreate(mesh->cart_comm, 3, &sys->grid);
   HYPRE_StructGridSetExtents(sys->grid, lo, hi);
   HYPRE_StructGridAssemble(sys->grid);

   HYPRE_StructStencilCreate(3, 7, &sys->stencil);
   for (int e = 0; e < 7; e++)
   {
      HYPRE_Int offset[3] = {laplacian_offsets[e][0], laplacian_offsets[e][1],
                             laplacian_offsets[e][2]};
      HYPRE_StructStencilSetElement(sys->stencil, e, offset);
   }

   LaplacianBoxValues(&layout, params->c, 0, &values, &rhs);
   HYPRE_StructMatrixCreate(mesh->cart_comm, sys->grid, sys->stencil, &sys->A);
   HYPRE_StructMatrixInitialize(sys->A);
   HYPRE_StructMatrixSetBoxValues(sys->A, lo, hi, 7, entries, values);
   HYPRE_StructMatrixAssemble(sys->A);

   HYPRE_StructVectorCreate(mesh->cart_comm, sys->grid, &sys->b);
   HYPRE_StructVectorInitialize(sys->b);
   HYPRE_StructVectorSetBoxValues(sys->b, lo, hi, rhs);
   HYPRE_StructVectorAssemble(sys->b);
   StructuredValuesFree(values);
   StructuredValuesFree(rhs);
   return 0;
}

static void
DestroyStructSystem(StructSystem *sys)
{
   HYPRE_StructVectorDestroy(sys->b);
   HYPRE_StructMatrixDestroy(sys->A);
   HYPRE_StructStencilDestroy(sys->stencil);
   HYPRE_StructGridDestroy(sys->grid);
}

static int
BuildSStructSystem_7pt(DistMesh *mesh, ProblemParams *params, SStructSystem *sys)
{
   PartLayout            layout;
   HYPRE_SStructVariable vartypes[1] = {HYPRE_SSTRUCT_VARIABLE_CELL};
   HYPRE_Int             entries[7]  = {0, 1, 2, 3, 4, 5, 6};
   CellRow               row;
   if (CreatePartLayout(mesh, params->amr_levels, &layout)) return 1;
   int nparts = layout.nparts;

   HYPRE_SStructGridCreate(mesh->cart_comm, 3, nparts, &sys->grid);
   for (int part = 0; part < nparts; part++)
   {
      if (layout.owns[part])
         HYPRE_SStructGridSetExtents(sys->grid, part, layout.llo[part], layout.lhi[part]);
      HYPRE_SStructGridSetVariables(sys->grid, part, 1, vartypes);
   }
   HYPRE_SStructGridAssemble(sys->grid);

   HYPRE_SStructStencilCreate(3, 7, &sys->stencil);
   for (int e = 0; e < 7; e++)
   {
      HYPRE_Int offset[3] = {laplacian_offsets[e][0], laplacian_offsets[e][1],
                             laplacian_offsets[e][2]};
      HYPRE_SStructStencilSetEntry(sys->stencil, e, offset, 0);
   }

   /* The graph holds the stencil on every part plus the coarse-fine couplings,
    * which each rank adds for the cells it owns. */
   HYPRE_SStructGraphCreate(mesh->cart_comm, sys->grid, &sys->graph);
   HYPRE_SStructGraphSetObjectType(sys->graph, HYPRE_SSTRUCT);
   for (int part = 0; part < nparts; part++)
      HYPRE_SStructGraphSetStencil(sys->graph, part, 0, sys->stencil);
   for (int part = 0; part < nparts && nparts > 1; part++)
   {
      if (!layout.owns[part]) continue;
      const HYPRE_Int *lo = layout.llo[part], *hi = layout.lhi[part];
      for (HYPRE_Int k = lo[2]; k <= hi[2]; k++)
         for (HYPRE_Int j = lo[1]; j <= hi[1]; j++)
            for (HYPRE_Int i = lo[0]; i <= hi[0]; i++)
            {
               HYPRE_Int idx[3] = {i, j, k};
               LaplacianCellRow(&layout, params->c, part, idx, &row);
               for (int n = 0; n < row.nlinks; n++)
                  HYPRE_SStructGraphAddEntries(sys->graph, part, idx, 0, row.to_part[n],
                                               row.to_index[n], 0);
            }
   }
   HYPRE_SStructGraphAssemble(sys->graph);

   HYPRE_SStructMatrixCreate(mesh->cart_comm, sys->graph, &sys->A);
   HYPRE_SStructMatrixSetObjectType(sys->A, HYPRE_SSTRUCT);
   HYPRE_SStructMatrixInitialize(sys->A);
   HYPRE_SStructVectorCreate(mesh->cart_comm, sys->grid, &sys->b);
   HYPRE_SStructVectorSetObjectType(sys->b, HYPRE_SSTRUCT);
   HYPRE_SStructVectorInitialize(sys->b);
   for (int part = 0; part < nparts; part++)
   {
      if (!layout.owns[part]) continue;
      HYPRE_Int  *lo = layout.llo[part], *hi = layout.lhi[part];
      HYPRE_Real *values = NULL, *rhs = NULL;
      LaplacianBoxValues(&layout, params->c, part, &values, &rhs);
      HYPRE_SStructMatrixSetBoxValues(sys->A, part, lo, hi, 0, 7, entries, values);
      HYPRE_SStructVectorSetBoxValues(sys->b, part, lo, hi, 0, rhs);
      StructuredValuesFree(values);
      StructuredValuesFree(rhs);
      if (nparts == 1) continue;
      /* Graph entries follow the stencil entries, in the order they were added. */
      for (HYPRE_Int k = lo[2]; k <= hi[2]; k++)
         for (HYPRE_Int j = lo[1]; j <= hi[1]; j++)
            for (HYPRE_Int i = lo[0]; i <= hi[0]; i++)
            {
               HYPRE_Int idx[3] = {i, j, k};
               HYPRE_Int link_entries[LAPLACIAN_MAX_LINKS];
               LaplacianCellRow(&layout, params->c, part, idx, &row);
               if (!row.nlinks) continue;
               for (int n = 0; n < row.nlinks; n++) link_entries[n] = 7 + n;
               HYPRE_SStructMatrixSetValues(sys->A, part, idx, 0, row.nlinks,
                                            link_entries, row.value);
            }
   }
   HYPRE_SStructMatrixAssemble(sys->A);
   HYPRE_SStructVectorAssemble(sys->b);
   return 0;
}

static void
DestroySStructSystem(SStructSystem *sys)
{
   HYPRE_SStructVectorDestroy(sys->b);
   HYPRE_SStructMatrixDestroy(sys->A);
   HYPRE_SStructGraphDestroy(sys->graph);
   HYPRE_SStructStencilDestroy(sys->stencil);
   HYPRE_SStructGridDestroy(sys->grid);
}
#endif /* LAPLACIAN_HAVE_STRUCTURED */

/*--------------------------------------------------------------------------
 * Main driver
 *--------------------------------------------------------------------------*/
int
main(int argc, char *argv[])
{
   MPI_Comm       comm = MPI_COMM_WORLD;
   HYPREDRV_t     hypredrv;
   int            myid, num_procs;
   ProblemParams  params;
   DistMesh      *mesh;
   HYPRE_IJMatrix A = NULL;
   HYPRE_IJVector b = NULL;
   HYPRE_Real    *sol_data;
   /* The system handed to hypredrive, whatever objects it is built with */
   HYPRE_Matrix system_matrix = NULL;
   HYPRE_Vector system_rhs    = NULL;
#if LAPLACIAN_HAVE_STRUCTURED
   StructSystem  struct_system;
   SStructSystem sstruct_system;
#endif

   /* Initialize MPI */
   MPI_Init(&argc, &argv);
   MPI_Comm_rank(comm, &myid);
   MPI_Comm_size(comm, &num_procs);

   /* Parse command line arguments */
   int parse = ParseArguments(argc, argv, &params, myid, num_procs);
   if (parse)
   {
      MPI_Finalize();
      return (parse == 2) ? 0 : 1; /* 2: help was printed */
   }

   /* Initialize hypredrive */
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

   /* Create hypredrive object */
   HYPREDRV_SAFE_CALL(HYPREDRV_Create(comm, &hypredrv));
   HYPREDRV_SAFE_CALL(HYPREDRV_SetLibraryMode(hypredrv));

   /* The attachment interface is a contract between this driver and
    * hypredrive: it must match the objects built below, so it is pinned here
    * (as an override of the user's YAML, or in the default configuration)
    * rather than left to an editable file. It is selected before any object
    * is attached. */
   const char *interface_name = params.matrix_type == LAPLACIAN_STRUCT    ? "struct"
                                : params.matrix_type == LAPLACIAN_SSTRUCT ? "sstruct"
                                                                          : "ij";
   char        interface_arg[8]; /* mutable copy for the override argument vector */
   snprintf(interface_arg, sizeof(interface_arg), "%s", interface_name);

   /* Configure solver using YAML input or default presets */
   if (params.yaml_file)
   {
      HYPRE_Int n_print       = (params.verbose >= 1) ? 2 : 0;
      /* Every -m value is pinned, IJ included: an IJ system must not be attached to
       * an interface the file selected for Struct or SStruct objects. */
      HYPRE_Int n_iface       = 2;
      HYPRE_Int hypredrv_argc = 1 + params.hypredrv_argc + n_print + n_iface;
      char     *hypredrv_argv[hypredrv_argc];
      HYPRE_Int next        = 0;
      hypredrv_argv[next++] = params.yaml_file;
      for (HYPRE_Int k = 0; k < params.hypredrv_argc; k++)
      {
         hypredrv_argv[next++] = params.hypredrv_argv[k];
      }
      if (n_print)
      {
         /* Print the parsed YAML (with any -a/--args overrides applied). */
         hypredrv_argv[next++] = "--general:print_config_params";
         hypredrv_argv[next++] = "1";
      }
      if (n_iface)
      {
         hypredrv_argv[next++] = "--linear_system:interface";
         hypredrv_argv[next++] = interface_arg;
      }
      HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsParse(hypredrv_argc, hypredrv_argv, hypredrv));
   }
   else if (params.matrix_type != LAPLACIAN_IJ)
   {
      /* Standalone Struct/SStruct multigrid: no Krylov solver or preconditioner. */
      char  yaml[256];
      char *hypredrv_argv[1] = {yaml};
      snprintf(yaml, sizeof(yaml),
               "linear_system:\n  interface: %s\nsolver:\n  %s:\n"
               "    relative_tol: 1.0e-6\n    max_iter: 100\n",
               interface_name, params.matrix_type == LAPLACIAN_STRUCT ? "pfmg" : "ssamg");
      HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsParse(1, hypredrv_argv, hypredrv));
   }
   else
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsSetSolverPreset(hypredrv, "pcg"));
      HYPREDRV_SAFE_CALL(HYPREDRV_InputArgsSetPreconPreset(hypredrv, "poisson"));
   }
   /* Set HYPREDRV global options */

   /* Print problem parameters */
   if (!myid)
   {
      printf("\n");
      printf("=====================================================\n");
      printf("              Laplacian Problem Setup\n");
      printf("=====================================================\n");
      printf("Grid dimensions:      %d x %d x %d\n", (int)params.N[0], (int)params.N[1],
             (int)params.N[2]);
      printf("Processor topology:   %d x %d x %d\n", (int)params.P[0], (int)params.P[1],
             (int)params.P[2]);
      printf("Diffusion coeffs:     (%.2e, %.2e, %.2e)\n", params.c[0], params.c[1],
             params.c[2]);
      printf("Discretization:       %d-point stencil\n", (int)params.stencil);
      printf("Matrix/vector type:   %s\n", interface_name);
      if (params.matrix_type == LAPLACIAN_SSTRUCT)
         printf("Refinement levels:    %d (%d part%s)\n", (int)params.amr_levels,
                (int)params.amr_levels + 1, params.amr_levels ? "s" : "");
      printf("Visualization:        %s\n", params.visualize ? "true" : "false");
      printf("Verbosity level:      0x%llx\n", (long long)params.verbose);
      printf("Number of solves:     %lld\n", (long long)params.nsolve);
      printf("=====================================================\n\n");
   }

   /* Create distributed mesh object */
   CreateDistMesh(comm, params.N[0], params.N[1], params.N[2], params.P[0], params.P[1],
                  params.P[2], &mesh);

   /* Create the linear system */
   if (!myid && (params.verbose > 0)) printf("Assembling linear system...");
   HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateBegin(hypredrv, "system", -1));
#if LAPLACIAN_HAVE_STRUCTURED
   if (params.matrix_type == LAPLACIAN_STRUCT)
   {
      BuildStructSystem_7pt(mesh, &params, &struct_system);
      system_matrix = (HYPRE_Matrix)struct_system.A;
      system_rhs    = (HYPRE_Vector)struct_system.b;
   }
   else if (params.matrix_type == LAPLACIAN_SSTRUCT)
   {
      if (BuildSStructSystem_7pt(mesh, &params, &sstruct_system))
      {
         if (!myid)
            printf("\nError: every refined level needs at least 4 cells per "
                   "direction; use a larger -n or fewer -amr levels\n");
         MPI_Abort(comm, 1);
      }
      system_matrix = (HYPRE_Matrix)sstruct_system.A;
      system_rhs    = (HYPRE_Vector)sstruct_system.b;
   }
   else
#endif
      if (params.stencil == 7)
   {
      BuildLaplacianSystem_7pt(mesh, &params, &A, &b);
   }
   else if (params.stencil == 19)
   {
      BuildLaplacianSystem_19pt(mesh, &params, &A, &b);
   }
   else if (params.stencil == 27)
   {
      BuildLaplacianSystem_27pt(mesh, &params, &A, &b);
   }
   else if (params.stencil == 125)
   {
      BuildLaplacianSystem_125pt(mesh, &params, &A, &b);
   }
   HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateEnd(hypredrv, "system", -1));
   if (!myid && (params.verbose > 0))
   {
      printf(" Done!\n");
   }

   /* Associate the matrix and vectors with hypredrive */
   if (params.matrix_type == LAPLACIAN_IJ)
   {
      system_matrix = (HYPRE_Matrix)A;
      system_rhs    = (HYPRE_Vector)b;
   }
   HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetMatrix(hypredrv, system_matrix));
   HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetRHS(hypredrv, system_rhs));
   HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetInitialGuess(hypredrv, NULL));
   HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetPrecMatrix(hypredrv, NULL));

   /* Print linear system if requested (IJ objects only) */
   if ((params.verbose & 0x4) && params.matrix_type != LAPLACIAN_IJ)
   {
      if (!myid) printf("Skipping linear system printing for -m %s\n", interface_name);
   }
   else if (params.verbose & 0x4)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemPrint(hypredrv));
   }

   /* Solve multiple times if requested */
   for (int isolve = 0; isolve < params.nsolve; isolve++)
   {
      if (!myid) printf("Solve %d/%lld...\n", isolve + 1, (long long)params.nsolve);

      /* (Optional) Annotate the entire solve iteration */
      HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateBegin(hypredrv, "Run", isolve));

      /* Reset initial guess to zero before each solve */
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemResetInitialGuess(hypredrv));

      /* Build and apply linear solver */
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverCreate(hypredrv));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverSetup(hypredrv));
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverApply(hypredrv));

      /* Struct/SStruct solvers report convergence through the usual queries: the
       * verified relative residual, not hypre's return code. */
      if (params.matrix_type != LAPLACIAN_IJ)
      {
         int    iters = 0, converged = 0;
         double norm = 0.0;
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverGetNumIter(hypredrv, &iters));
         HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverGetConverged(hypredrv, &converged));
         HYPREDRV_SAFE_CALL(
            HYPREDRV_LinearSolverGetFinalRelativeResidualNorm(hypredrv, &norm));
         if (!myid)
            printf("  %d iterations, relative residual %.3e, %s\n", iters, norm,
                   converged ? "converged" : "NOT converged");
      }
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverDestroy(hypredrv));

      /* (Optional) Annotate the entire solve iteration */
      HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateEnd(hypredrv, "Run", isolve));
   }

   /* Print solver statistics if requested */
   if (!myid && (params.verbose & 0x1))
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_StatsPrint(hypredrv));
   }

   /* Visualization phase (flat solution values exist for IJ objects only; a
    * Struct/SStruct solution is read from its handle with hypre's own getters) */
   if (params.visualize && params.matrix_type != LAPLACIAN_IJ)
   {
      if (!myid) printf("Skipping visualization for -m %s\n", interface_name);
   }
   else if (params.visualize)
   {
      HYPRE_BigInt sol_length = 0;
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemGetSolutionLength(hypredrv, &sol_length));
      sol_data = malloc((size_t)(sol_length > 0 ? sol_length : 1) * sizeof(*sol_data));
      if (!sol_data) MPI_Abort(comm, 1);
      HYPREDRV_SAFE_CALL(
         HYPREDRV_LinearSystemCopySolutionValues(hypredrv, sol_length, sol_data));
      WriteVTKsolution(mesh, &params, sol_data);
      free(sol_data);
   }

   /* Release hypredrive's solver, which holds references to the system, then
    * the objects this driver built and still owns (library mode borrows them). */
#if LAPLACIAN_HAVE_STRUCTURED
   if (params.matrix_type == LAPLACIAN_STRUCT) DestroyStructSystem(&struct_system);
   if (params.matrix_type == LAPLACIAN_SSTRUCT) DestroySStructSystem(&sstruct_system);
#endif
   if (A) HYPRE_IJMatrixDestroy(A);
   if (b) HYPRE_IJVectorDestroy(b);
   DestroyDistMesh(&mesh);

   /* Print exit info if requested */
   if (params.verbose & 0x2)
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_PrintExitInfo(comm, argv[0]));
   }

   /* Finalize */
   HYPREDRV_SAFE_CALL(HYPREDRV_Destroy(&hypredrv));
   HYPREDRV_SAFE_CALL(HYPREDRV_Finalize());
#if defined(HYPRE_RELEASE_NUMBER) && HYPRE_RELEASE_NUMBER >= 22900
   HYPRE_Finalize(); /* no-op when hypredrive shares this hypre */
#endif
   MPI_Finalize();

   return 0;
}

/*--------------------------------------------------------------------------
 * Compute global index from global grid coordinates
 *   - gcoords: global grid point coordinates
 *   - bcoords: block partition coordinates
 *   - gdims:   global grid dimensions
 *   - pstarts: block partition prefixed sums for each dimension
 *--------------------------------------------------------------------------*/
static inline HYPRE_BigInt
grid2idx(const HYPRE_BigInt gcoords[3], const HYPRE_Int bcoords[3],
         const HYPRE_Int gdims[3], HYPRE_BigInt **pstarts)
{
   /* Blocks are numbered in MPI Cartesian rank order (row-major, z fastest) so
    * that each rank's row range is ascending with rank, as required by hypre */
   return pstarts[0][bcoords[0]] * gdims[1] * gdims[2] +
          pstarts[1][bcoords[1]] * gdims[2] *
             (pstarts[0][bcoords[0] + 1] - pstarts[0][bcoords[0]]) +
          pstarts[2][bcoords[2]] * (pstarts[0][bcoords[0] + 1] - pstarts[0][bcoords[0]]) *
             (pstarts[1][bcoords[1] + 1] - pstarts[1][bcoords[1]]) +
          ((gcoords[2] - pstarts[2][bcoords[2]]) *
              (pstarts[1][bcoords[1] + 1] - pstarts[1][bcoords[1]]) +
           (gcoords[1] - pstarts[1][bcoords[1]])) *
             (pstarts[0][bcoords[0] + 1] - pstarts[0][bcoords[0]]) +
          (gcoords[0] - pstarts[0][bcoords[0]]);
}

/*--------------------------------------------------------------------------
 * Partition block that owns global grid index g along dimension d. Searching
 * the partition (rather than stepping one block from this rank) also handles
 * stencils that reach past a neighboring block, e.g. the 125-point stencil on
 * one-node-wide blocks.
 *--------------------------------------------------------------------------*/
static inline HYPRE_Int
OwnerBlock(const DistMesh *mesh, int d, HYPRE_BigInt g)
{
   HYPRE_Int b = 0;
   while (b + 1 < mesh->pdims[d] && g >= mesh->pstarts[d][b + 1]) b++;
   return b;
}

/*--------------------------------------------------------------------------
 * Create mesh partition information
 *--------------------------------------------------------------------------*/
int
CreateDistMesh(MPI_Comm comm, HYPRE_Int Nx, HYPRE_Int Ny, HYPRE_Int Nz, HYPRE_Int Px,
               HYPRE_Int Py, HYPRE_Int Pz, DistMesh **mesh_ptr)
{
   DistMesh *mesh = (DistMesh *)malloc(sizeof(DistMesh));
   int       myid, num_procs = 0;
   (void)num_procs; /* Reserved for future use */

   /* Store dimensions */
   mesh->gdims[0] = Nx;
   mesh->gdims[1] = Ny;
   mesh->gdims[2] = Nz;
   mesh->pdims[0] = Px;
   mesh->pdims[1] = Py;
   mesh->pdims[2] = Pz;

   /* Use int arrays for MPI calls to avoid type mismatch if HYPRE_Int != int */
   int mpi_dims[3]   = {(int)Px, (int)Py, (int)Pz};
   int mpi_coords[3] = {0, 0, 0};

   /* Create cartesian communicator */
   /* Keep cart ranks consistent with MPI_COMM_WORLD ranks (avoid reorder=1). */
   MPI_Cart_create(comm, 3, mpi_dims, (int[]){0, 0, 0}, 0, &(mesh->cart_comm));
   MPI_Comm_rank(mesh->cart_comm, &myid);
   MPI_Cart_coords(mesh->cart_comm, myid, 3, mpi_coords);

   /* Copy to HYPRE_Int members */
   mesh->coords[0] = mpi_coords[0];
   mesh->coords[1] = mpi_coords[1];
   mesh->coords[2] = mpi_coords[2];

   /* Store process rank */
   mesh->mypid = (HYPRE_Int)myid;

   /* Compute partition prefix sums for each dimension, local dimensions, and global grid
    * sizes */
   for (int i = 0; i < 3; i++)
   {
      HYPRE_Int size = mesh->gdims[i] / mesh->pdims[i];
      HYPRE_Int rest = mesh->gdims[i] - size * mesh->pdims[i];

      mesh->pstarts[i] = calloc((size_t)(mesh->pdims[i] + 1), sizeof(HYPRE_BigInt));
      for (int j = 0; j < mesh->pdims[i] + 1; j++)
      {
         mesh->pstarts[i][j] = (HYPRE_BigInt)(size * j + (j < rest ? j : rest));
      }
      mesh->nlocal[i] = (HYPRE_Int)(mesh->pstarts[i][mesh->coords[i] + 1] -
                                    mesh->pstarts[i][mesh->coords[i]]);
      mesh->gsizes[i] = 1.0 / (mesh->gdims[i] - 1);
   }

   /* Compute local matrix bounds */
   HYPRE_BigInt gcoords[3] = {mesh->pstarts[0][mesh->coords[0]],
                              mesh->pstarts[1][mesh->coords[1]],
                              mesh->pstarts[2][mesh->coords[2]]};
   mesh->ilower            = grid2idx(gcoords, mesh->coords, mesh->gdims, mesh->pstarts);
   mesh->local_size        = mesh->nlocal[0] * mesh->nlocal[1] * mesh->nlocal[2];
   mesh->iupper            = mesh->ilower + mesh->local_size - 1;

   /* Get first-order neighbors */
   MPI_Cart_shift(mesh->cart_comm, 0, 1, &mesh->nbrs[0], &mesh->nbrs[1]); // x: left/right
   MPI_Cart_shift(mesh->cart_comm, 1, 1, &mesh->nbrs[2], &mesh->nbrs[3]); // y: down/up
   MPI_Cart_shift(mesh->cart_comm, 2, 1, &mesh->nbrs[4], &mesh->nbrs[5]); // z: back/front

   /* Left-down neighbor */
   if (mesh->coords[0] > 0 && mesh->coords[1] > 0)
   {
      MPI_Cart_rank(mesh->cart_comm,
                    (int[]){mesh->coords[0] - 1, mesh->coords[1] - 1, mesh->coords[2]},
                    &mesh->nbrs[6]);
   }
   else
   {
      mesh->nbrs[6] = MPI_PROC_NULL;
   }

   /* Right-up neighbor */
   if (mesh->coords[0] < mesh->pdims[0] - 1 && mesh->coords[1] < mesh->pdims[1] - 1)
   {
      MPI_Cart_rank(mesh->cart_comm,
                    (int[]){mesh->coords[0] + 1, mesh->coords[1] + 1, mesh->coords[2]},
                    &mesh->nbrs[7]);
   }
   else
   {
      mesh->nbrs[7] = MPI_PROC_NULL;
   }

   /* Left-back neighbor*/
   if (mesh->coords[0] > 0 && mesh->coords[2] > 0)
   {
      MPI_Cart_rank(mesh->cart_comm,
                    (int[]){mesh->coords[0] - 1, mesh->coords[1], mesh->coords[2] - 1},
                    &mesh->nbrs[8]);
   }
   else
   {
      mesh->nbrs[8] = MPI_PROC_NULL;
   }

   /* Right-front neighbor */
   if (mesh->coords[0] < mesh->pdims[0] - 1 && mesh->coords[2] < mesh->pdims[2] - 1)
   {
      MPI_Cart_rank(mesh->cart_comm,
                    (int[]){mesh->coords[0] + 1, mesh->coords[1], mesh->coords[2] + 1},
                    &mesh->nbrs[9]);
   }
   else
   {
      mesh->nbrs[9] = MPI_PROC_NULL;
   }

   /* Down-back neighbor */
   if (mesh->coords[1] > 0 && mesh->coords[2] > 0)
   {
      MPI_Cart_rank(mesh->cart_comm,
                    (int[]){mesh->coords[0], mesh->coords[1] - 1, mesh->coords[2] - 1},
                    &mesh->nbrs[10]);
   }
   else
   {
      mesh->nbrs[10] = MPI_PROC_NULL;
   }

   /* Up-front neighbor */
   if (mesh->coords[1] < mesh->pdims[1] - 1 && mesh->coords[2] < mesh->pdims[2] - 1)
   {
      MPI_Cart_rank(mesh->cart_comm,
                    (int[]){mesh->coords[0], mesh->coords[1] + 1, mesh->coords[2] + 1},
                    &mesh->nbrs[11]);
   }
   else
   {
      mesh->nbrs[11] = MPI_PROC_NULL;
   }

   /* Left-down-back neighbor */
   if (mesh->coords[0] > 0 && mesh->coords[1] > 0 && mesh->coords[2] > 0)
   {
      MPI_Cart_rank(
         mesh->cart_comm,
         (int[]){mesh->coords[0] - 1, mesh->coords[1] - 1, mesh->coords[2] - 1},
         &mesh->nbrs[12]);
   }
   else
   {
      mesh->nbrs[12] = MPI_PROC_NULL;
   }

   /* Right-up-front neighbor */
   if (mesh->coords[0] < mesh->pdims[0] - 1 && mesh->coords[1] < mesh->pdims[1] - 1 &&
       mesh->coords[2] < mesh->pdims[2] - 1)
   {
      MPI_Cart_rank(
         mesh->cart_comm,
         (int[]){mesh->coords[0] + 1, mesh->coords[1] + 1, mesh->coords[2] + 1},
         &mesh->nbrs[13]);
   }
   else
   {
      mesh->nbrs[13] = MPI_PROC_NULL;
   }

   /* Set output pointer */
   *mesh_ptr = mesh;

   return 0;
}

/*--------------------------------------------------------------------------
 * Destroy distributed mesh structure
 *--------------------------------------------------------------------------*/
int
DestroyDistMesh(DistMesh **mesh_ptr)
{
   DistMesh *mesh = *mesh_ptr;

   if (!mesh) return 0;

   MPI_Comm_free(&(mesh->cart_comm));
   for (int i = 0; i < 3; i++)
   {
      free(mesh->pstarts[i]);
   }
   free(mesh);
   *mesh_ptr = NULL;

   return 0;
}

/*--------------------------------------------------------------------------
 * Create 7-point Laplacian stencil using finite differences with Dirichlet BCs
 * All boundaries = 0, except for back y-direction, where the boundary is 1
 *--------------------------------------------------------------------------*/
int
BuildLaplacianSystem_7pt(DistMesh *mesh, ProblemParams *params, HYPRE_IJMatrix *A_ptr,
                         HYPRE_IJVector *b_ptr)
{
   HYPRE_IJMatrix A;
   HYPRE_IJVector b;
   HYPRE_Int      local_size = mesh->local_size;
   HYPRE_Int     *n          = &mesh->nlocal[0];
   HYPRE_Int     *p          = &mesh->coords[0];
   HYPRE_Int     *gdims      = &mesh->gdims[0];
   HYPRE_BigInt **pstarts    = &mesh->pstarts[0];
   HYPRE_BigInt   ilower     = mesh->ilower;
   HYPRE_BigInt   iupper     = mesh->iupper;

   /* Create the matrix and vector */
   HYPRE_IJMatrixCreate(mesh->cart_comm, ilower, iupper, ilower, iupper, &A);
   HYPRE_IJVectorCreate(mesh->cart_comm, ilower, iupper, &b);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);

   /* Set sizes for diagonal and off-diagonal entries per row */
   HYPRE_Int *nnzrow = (HYPRE_Int *)calloc((size_t)local_size, sizeof(HYPRE_Int));
   for (int row = 0; row < local_size; row++)
   {
      nnzrow[row] = 7; /* Maximum stencil size */
   }
   HYPRE_IJMatrixSetRowSizes(A, nnzrow);
   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   free(nnzrow);

   /* Initialize the RHS vector */
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

   /* Set matrix coefficients and RHS values */
#ifdef _OPENMP
#pragma omp parallel
#endif
   {
#ifdef _OPENMP
      HYPRE_Int tid         = omp_get_thread_num();
      HYPRE_Int num_threads = omp_get_num_threads();
#else
      HYPRE_Int tid         = 0;
      HYPRE_Int num_threads = 1;
#endif
      /* Partition owned row range among OpenMP threads to avoid data races.
       * Each thread only adds contributions for rows in its partition. */
      HYPRE_BigInt row_range        = iupper - ilower + 1;
      HYPRE_BigInt rows_per_thread  = (row_range + num_threads - 1) / num_threads;
      HYPRE_BigInt thread_row_lower = ilower + tid * rows_per_thread;
      HYPRE_BigInt thread_row_upper =
         (tid == num_threads - 1) ? iupper : (ilower + (tid + 1) * rows_per_thread - 1);

      /* Thread-local variables */
      HYPRE_Int    nentries;
      HYPRE_BigInt row, cols[7];
      HYPRE_Real   values[7], rhs_value;

      /* Process all grid points, but only add contributions for rows in this thread's
       * partition. Each thread processes ALL points to ensure that when a point
       * contributes to rows in multiple partitions, all contributions are added. */
      for (HYPRE_BigInt gz = pstarts[2][p[2]]; gz < pstarts[2][p[2] + 1]; gz++)
      {
         for (HYPRE_BigInt gy = pstarts[1][p[1]]; gy < pstarts[1][p[1] + 1]; gy++)
         {
            for (HYPRE_BigInt gx = pstarts[0][p[0]]; gx < pstarts[0][p[0] + 1]; gx++)
            {
               /* Global index in block-partitioned ordering */
               row = grid2idx((HYPRE_BigInt[]){gx, gy, gz}, p, gdims, pstarts);

               /* Only process rows in this thread's partition */
               if (row < thread_row_lower || row > thread_row_upper) continue;

               nentries = 0;

               /* Center point */
               cols[nentries]     = row;
               values[nentries++] = 2.0 * (params->c[0] + params->c[1] + params->c[2]);

               /* Z-direction negative connections */
               if (gz > pstarts[2][p[2]])
               {
                  cols[nentries]     = row - n[0] * n[1];
                  values[nentries++] = -params->c[2];
               }
               else if (gz == pstarts[2][p[2]] && p[2] > 0)
               {
                  /* Neighboring process coordinates */
                  HYPRE_BigInt ncoords[3] = {gx, gy, gz - 1};
                  HYPRE_Int    np[3]      = {p[0], p[1], p[2] - 1};

                  cols[nentries]     = grid2idx(ncoords, np, gdims, pstarts);
                  values[nentries++] = -params->c[2];
               }

               /* Y-direction negative connections */
               if (gy > pstarts[1][p[1]])
               {
                  cols[nentries]     = row - n[0];
                  values[nentries++] = -params->c[1];
               }
               else if (gy == pstarts[1][p[1]] && p[1] > 0)
               {
                  /* Neighboring process coordinates */
                  HYPRE_BigInt ncoords[3] = {gx, gy - 1, gz};
                  HYPRE_Int    np[3]      = {p[0], p[1] - 1, p[2]};

                  cols[nentries]     = grid2idx(ncoords, np, gdims, pstarts);
                  values[nentries++] = -params->c[1];
               }

               /* X-direction negative connections */
               if (gx > pstarts[0][p[0]])
               {
                  cols[nentries]     = row - 1;
                  values[nentries++] = -params->c[0];
               }
               else if (gx == pstarts[0][p[0]] && p[0] > 0)
               {
                  /* Neighboring process coordinates */
                  HYPRE_BigInt ncoords[3] = {gx - 1, gy, gz};
                  HYPRE_Int    np[3]      = {p[0] - 1, p[1], p[2]};

                  cols[nentries]     = grid2idx(ncoords, np, gdims, pstarts);
                  values[nentries++] = -params->c[0];
               }

               /* X-direction positive connections */
               if (gx < pstarts[0][p[0] + 1] - 1)
               {
                  cols[nentries]     = row + 1;
                  values[nentries++] = -params->c[0];
               }
               else if (gx == pstarts[0][p[0] + 1] - 1 && p[0] < mesh->pdims[0] - 1)
               {
                  /* Neighboring process coordinates */
                  HYPRE_BigInt ncoords[3] = {gx + 1, gy, gz};
                  HYPRE_Int    np[3]      = {p[0] + 1, p[1], p[2]};

                  cols[nentries]     = grid2idx(ncoords, np, gdims, pstarts);
                  values[nentries++] = -params->c[0];
               }

               /* Y-direction positive connections */
               if (gy < pstarts[1][p[1] + 1] - 1)
               {
                  cols[nentries]     = row + n[0];
                  values[nentries++] = -params->c[1];
               }
               else if (gy == pstarts[1][p[1] + 1] - 1 && p[1] < mesh->pdims[1] - 1)
               {
                  /* Neighboring process coordinates */
                  HYPRE_BigInt ncoords[3] = {gx, gy + 1, gz};
                  HYPRE_Int    np[3]      = {p[0], p[1] + 1, p[2]};

                  cols[nentries]     = grid2idx(ncoords, np, gdims, pstarts);
                  values[nentries++] = -params->c[1];
               }

               /* Z-direction positive connections */
               if (gz < pstarts[2][p[2] + 1] - 1)
               {
                  cols[nentries]     = row + n[0] * n[1];
                  values[nentries++] = -params->c[2];
               }
               else if (gz == pstarts[2][p[2] + 1] - 1 && p[2] < mesh->pdims[2] - 1)
               {
                  /* Neighboring process coordinates */
                  HYPRE_BigInt ncoords[3] = {gx, gy, gz + 1};
                  HYPRE_Int    np[3]      = {p[0], p[1], p[2] + 1};

                  cols[nentries]     = grid2idx(ncoords, np, gdims, pstarts);
                  values[nentries++] = -params->c[2];
               }

               /* Set matrix values */
               HYPRE_IJMatrixSetValues(A, 1, &nentries, &row, cols, values);

               /* Set RHS value - zero everywhere except back boundary (y = 0) */
               if (gy == pstarts[1][p[1]] && p[1] == 0)
               {
                  rhs_value = 1.0;
               }
               else
               {
                  rhs_value = 0.0;
               }
               HYPRE_IJVectorSetValues(b, 1, &row, &rhs_value);
            }
         }
      }
   }

   /* Assemble the matrix and vector */
   HYPRE_IJMatrixAssemble(A);
   HYPRE_IJVectorAssemble(b);

   /* Return matrix and vector through pointers */
   *A_ptr = A;
   *b_ptr = b;

   return 0;
}

/*--------------------------------------------------------------------------
 * Build 19-point Laplacian stencil using finite differences with Dirichlet BCs
 * This stencil includes:
 * - 6 face neighbors (±1 in each direction)
 * - 12 edge neighbors (±1 in two directions)
 * - 1 center point
 * All boundaries = 0, except for back y-direction, where the boundary is 1
 *--------------------------------------------------------------------------*/
int
BuildLaplacianSystem_19pt(DistMesh *mesh, ProblemParams *params, HYPRE_IJMatrix *A_ptr,
                          HYPRE_IJVector *b_ptr)
{
   HYPRE_IJMatrix A;
   HYPRE_IJVector b;
   HYPRE_Int      local_size = mesh->local_size;
   HYPRE_Int     *n          = &mesh->nlocal[0];
   (void)n; /* Reserved for future use */
   HYPRE_Int     *p       = &mesh->coords[0];
   HYPRE_Int     *gdims   = &mesh->gdims[0];
   HYPRE_BigInt **pstarts = &mesh->pstarts[0];
   HYPRE_BigInt   ilower  = mesh->ilower;
   HYPRE_BigInt   iupper  = mesh->iupper;

   /* Create matrix and vector */
   HYPRE_IJMatrixCreate(mesh->cart_comm, ilower, iupper, ilower, iupper, &A);
   HYPRE_IJVectorCreate(mesh->cart_comm, ilower, iupper, &b);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);

   /* Set sizes for diagonal and off-diagonal entries per row */
   HYPRE_Int *nnzrow = (HYPRE_Int *)calloc((size_t)local_size, sizeof(HYPRE_Int));
   for (int row = 0; row < local_size; row++)
   {
      nnzrow[row] = 19; /* Maximum stencil size */
   }
   HYPRE_IJMatrixSetRowSizes(A, nnzrow);
   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   free(nnzrow);

   /* Initialize the RHS vector */
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

   /* Set matrix coefficients and RHS values */
#ifdef _OPENMP
#pragma omp parallel
#endif
   {
#ifdef _OPENMP
      HYPRE_Int tid         = omp_get_thread_num();
      HYPRE_Int num_threads = omp_get_num_threads();
#else
      HYPRE_Int tid         = 0;
      HYPRE_Int num_threads = 1;
#endif
      /* Partition owned row range among OpenMP threads to avoid data races. */
      HYPRE_BigInt row_range        = iupper - ilower + 1;
      HYPRE_BigInt rows_per_thread  = (row_range + num_threads - 1) / num_threads;
      HYPRE_BigInt thread_row_lower = ilower + tid * rows_per_thread;
      HYPRE_BigInt thread_row_upper =
         (tid == num_threads - 1) ? iupper : (ilower + (tid + 1) * rows_per_thread - 1);

      for (HYPRE_BigInt gz = pstarts[2][p[2]]; gz < pstarts[2][p[2] + 1]; gz++)
      {
         for (HYPRE_BigInt gy = pstarts[1][p[1]]; gy < pstarts[1][p[1] + 1]; gy++)
         {
            for (HYPRE_BigInt gx = pstarts[0][p[0]]; gx < pstarts[0][p[0] + 1]; gx++)
            {
               HYPRE_BigInt row =
                  grid2idx((HYPRE_BigInt[]){gx, gy, gz}, p, gdims, pstarts);

               /* Only process rows in this thread's partition */
               if (row < thread_row_lower || row > thread_row_upper) continue;

               HYPRE_Int    nentries = 0;
               HYPRE_BigInt cols[19];
               HYPRE_Real   values[19];
               HYPRE_Real   center_val = 0.0;
               HYPRE_Real   rhs_val    = 0.0;

               /* Coefficients for the stencil */
               HYPRE_Real face_coeff = -1.0; /* For direct neighbors */
               HYPRE_Real edge_coeff = -0.5; /* For edge neighbors */

               /* Loop over potential neighbors */
               for (int dz = -1; dz <= 1; dz++)
               {
                  for (int dy = -1; dy <= 1; dy++)
                  {
                     for (int dx = -1; dx <= 1; dx++)
                     {
                        /* Skip center point and corner points */
                        if ((dx == 0 && dy == 0 && dz == 0) ||
                            (abs(dx) + abs(dy) + abs(dz) == 3))
                           continue;

                        HYPRE_BigInt nx = gx + dx;
                        HYPRE_BigInt ny = gy + dy;
                        HYPRE_BigInt nz = gz + dz;

                        /* Determine coefficient based on neighbor type */
                        HYPRE_Real coeff;
                        if (abs(dx) + abs(dy) + abs(dz) == 1)
                        {
                           /* Face neighbor */
                           coeff = face_coeff * ((dx != 0)   ? params->c[0]
                                                 : (dy != 0) ? params->c[1]
                                                             : params->c[2]);
                        }
                        else
                        {
                           /* Edge neighbor */
                           coeff = edge_coeff * ((dx == 0) ? params->c[5] : /* yz */
                                                    (dy == 0) ? params->c[4]
                                                              :    /* xz */
                                                    params->c[3]); /* xy */
                        }

                        /* Check if neighbor is within global domain */
                        if (nx >= 0 && nx < gdims[0] && ny >= 0 && ny < gdims[1] &&
                            nz >= 0 && nz < gdims[2])
                        {
                           /* Determine processor coordinates */
                           HYPRE_Int neighbor_proc[3] = {OwnerBlock(mesh, 0, nx),
                                                         OwnerBlock(mesh, 1, ny),
                                                         OwnerBlock(mesh, 2, nz)};

                           HYPRE_BigInt nrow = grid2idx((HYPRE_BigInt[]){nx, ny, nz},
                                                        neighbor_proc, gdims, pstarts);
                           cols[nentries]    = nrow;
                           values[nentries]  = coeff;
                           nentries++;
                           center_val -= coeff;
                        }
                        else
                        {
                           /* Out-of-domain => Dirichlet boundary = 0, except y=0 => 1
                            * This affects both the diagonal and possibly the RHS */
                           if (ny == -1 ||
                               (ny == 0 && gy == 0)) // Check if this is the y=0 boundary
                           {
                              rhs_val += coeff; // Add to RHS for y=0 boundary condition
                           }
                           center_val -=
                              coeff; // Always add to diagonal for all boundaries
                           continue;
                        }
                     }
                  }
               }

               /* Add center point */
               cols[nentries]   = row;
               values[nentries] = center_val;
               nentries++;

               /* Set RHS value - zero everywhere except back boundary (y = 0) */
               if (gy == pstarts[1][p[1]] && p[1] == 0)
               {
                  rhs_val = 1.0;
               }

               /* Set matrix and vector values */
               HYPRE_IJMatrixSetValues(A, 1, &nentries, &row, cols, values);
               HYPRE_IJVectorSetValues(b, 1, &row, &rhs_val);
            }
         }
      }
   }

   /* Assemble matrix and vector */
   HYPRE_IJMatrixAssemble(A);
   HYPRE_IJVectorAssemble(b);

   *A_ptr = A;
   *b_ptr = b;

   return 0;
}

/*--------------------------------------------------------------------------
 * Create 27-point Laplacian stencil using finite differences with Dirichlet BCs
 * in a more "classic" second-order style. This variant assigns smaller weights
 * to edge and corner neighbors. We assume uniform spacing = 1 in x, y, z, and
 * the PDE is:
 *   cx * d²u/dx² + cy * d²u/dy² + cz * d²u/dz² = 0
 * All boundaries = 0, except for the "back boundary" at y=0, where the boundary is 1.
 *--------------------------------------------------------------------------*/
int
BuildLaplacianSystem_27pt(DistMesh *mesh, ProblemParams *params, HYPRE_IJMatrix *A_ptr,
                          HYPRE_IJVector *b_ptr)
{
   HYPRE_IJMatrix A;
   HYPRE_IJVector b;
   HYPRE_Int      local_size = mesh->local_size;
   HYPRE_Int     *p          = &mesh->coords[0];
   HYPRE_Int     *gdims      = &mesh->gdims[0];
   HYPRE_BigInt **pstarts    = &mesh->pstarts[0];
   HYPRE_BigInt   ilower     = mesh->ilower;
   HYPRE_BigInt   iupper     = mesh->iupper;

   /* Create the matrix and vector objects */
   HYPRE_IJMatrixCreate(mesh->cart_comm, ilower, iupper, ilower, iupper, &A);
   HYPRE_IJVectorCreate(mesh->cart_comm, ilower, iupper, &b);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);

   /* Row nnz sizes: up to 27 entries per row for a 27-point stencil */
   HYPRE_Int *nnzrow = (HYPRE_Int *)calloc((size_t)local_size, sizeof(HYPRE_Int));
   for (int i = 0; i < local_size; i++)
   {
      nnzrow[i] = 27;
   }
   HYPRE_IJMatrixSetRowSizes(A, nnzrow);
   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   free(nnzrow);

   /* Initialize the RHS */
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

   /*
    * Fill matrix and RHS with a "classic" style 27-pt discretization.
    *
    * We treat:
    *   face neighbors (1D offset) with full coefficient c[i],
    *   edge neighbors (2D offset) with half of c[i],
    *   corner neighbors (3D offset) with a third of c[i].
    *
    * This is a common simple approach to shrink cross terms (edges/corners).
    * Then each neighbor's off-diagonal gets (-adj), and the center diagonal
    * picks up the sum of all adjacency as a positive value.
    */
#ifdef _OPENMP
#pragma omp parallel
#endif
   {
#ifdef _OPENMP
      HYPRE_Int tid         = omp_get_thread_num();
      HYPRE_Int num_threads = omp_get_num_threads();
#else
      HYPRE_Int tid         = 0;
      HYPRE_Int num_threads = 1;
#endif
      /* Partition owned row range among OpenMP threads to avoid data races. */
      HYPRE_BigInt row_range        = iupper - ilower + 1;
      HYPRE_BigInt rows_per_thread  = (row_range + num_threads - 1) / num_threads;
      HYPRE_BigInt thread_row_lower = ilower + tid * rows_per_thread;
      HYPRE_BigInt thread_row_upper =
         (tid == num_threads - 1) ? iupper : (ilower + (tid + 1) * rows_per_thread - 1);

      for (HYPRE_BigInt gz = pstarts[2][p[2]]; gz < pstarts[2][p[2] + 1]; gz++)
      {
         for (HYPRE_BigInt gy = pstarts[1][p[1]]; gy < pstarts[1][p[1] + 1]; gy++)
         {
            for (HYPRE_BigInt gx = pstarts[0][p[0]]; gx < pstarts[0][p[0] + 1]; gx++)
            {
               /* Row index in global numbering */
               HYPRE_BigInt row =
                  grid2idx((HYPRE_BigInt[]){gx, gy, gz}, p, gdims, pstarts);

               /* Only process rows in this thread's partition */
               if (row < thread_row_lower || row > thread_row_upper) continue;

               /* We'll store neighbor columns and values here */
               HYPRE_BigInt cols[27];
               HYPRE_Real   vals[27];
               HYPRE_Int    nentries = 0;

               /* We'll build the center diagonal by summing neighbor adjacency. */
               HYPRE_Real center_val = 0.0;
               HYPRE_Real rhs_val    = 0.0; /* accumulate any boundary offsets here */

               /* Loop over neighbor offsets (dx,dy,dz) ∈ [-1..1], excluding (0,0,0) */
               for (int dz = -1; dz <= 1; dz++)
               {
                  for (int dy = -1; dy <= 1; dy++)
                  {
                     for (int dx = -1; dx <= 1; dx++)
                     {
                        if (dx == 0 && dy == 0 && dz == 0)
                           continue; /* skip the center itself in this neighbor pass */

                        /* Count how many dimensions differ to scale the adjacency
                         * properly
                         */
                        int ndiff = (dx != 0) + (dy != 0) + (dz != 0);

                        /* Proposed neighbor in global coords */
                        HYPRE_BigInt nx = gx + dx;
                        HYPRE_BigInt ny = gy + dy;
                        HYPRE_BigInt nz = gz + dz;

                        /* For each dimension in which we differ, we add c[0], c[1], or
                           c[2], scaled by 1/ndiff to reduce cross-terms. */
                        HYPRE_Real adj = 0.0;
                        if (dx != 0) adj += params->c[0] / ndiff;
                        if (dy != 0) adj += params->c[1] / ndiff;
                        if (dz != 0) adj += params->c[2] / ndiff;

                        /* Check if neighbor is within the global domain */
                        if (nx >= 0 && nx < gdims[0] && ny >= 0 && ny < gdims[1] &&
                            nz >= 0 && nz < gdims[2])
                        {
                           /* Figure out which rank this neighbor belongs to */
                           HYPRE_Int neighbor_proc[3] = {OwnerBlock(mesh, 0, nx),
                                                         OwnerBlock(mesh, 1, ny),
                                                         OwnerBlock(mesh, 2, nz)};

                           HYPRE_BigInt nrow = grid2idx((HYPRE_BigInt[]){nx, ny, nz},
                                                        neighbor_proc, gdims, pstarts);
                           /* Off-diagonal entry gets -adj */
                           cols[nentries]   = nrow;
                           vals[nentries++] = -adj;

                           /* The center picks up +adj */
                           center_val += adj;
                        }
                        else
                        {
                           /* Global out-of-domain => Dirichlet boundary = 0 for
                              everything except if ny=0 => boundary=1 => add to center +
                              RHS. */
                           if (ny == 0 && ny >= 0 && ny < params->N[1])
                           {
                              center_val += adj;
                              rhs_val += adj;
                           }
                           else
                           {
                              center_val += adj;
                           }
                        }
                     }
                  }
               }

               /* Put the center entry at the end */
               cols[nentries]   = row;
               vals[nentries++] = center_val;

               /* Insert row into the matrix */
               HYPRE_IJMatrixSetValues(A, 1, &nentries, &row, cols, vals);

               /* Set the RHS:
                * Baseline approach matches the 7pt code: if global y=0 => RHS=1.0
                * BUT we've already added "adj" contributions above if out-of-domain.
                * So here we do the same boundary condition as the 7pt code. */
               if (gy == pstarts[1][p[1]] && p[1] == 0)
               {
                  rhs_val = 1.0;
               }

               HYPRE_IJVectorSetValues(b, 1, &row, &rhs_val);
            }
         }
      }
   }

   /* Assemble and output debug info if desired */
   HYPRE_IJMatrixAssemble(A);
   HYPRE_IJVectorAssemble(b);

   *A_ptr = A;
   *b_ptr = b;

   return 0;
}

/******************************************************************************
 * BuildLaplacianSystem_125pt:
 *
 * Creates a large-stencil (up to 125-pt) negative-offdiagonal Laplacian-like
 * operator in 3D, yielding an M-matrix for −∇²u = 0. We enforce Dirichlet=0
 * except y=0 => 1. This is a low-order approach but uses a wide neighborhood.
 *
 * All interior off-diagonal entries are ≤ 0; row sum is 0 so that diagonal > 0,
 * hence an M-matrix. We have two uniform negative weights:
 *   W1 = -1.0  for "face-adjacent" neighbors (|dx|+|dy|+|dz|=1),
 *   W2 = -0.01 for other neighbors with 1 < |dx|+|dy|+|dz| ≤ 3 (up to ±2 away).
 ******************************************************************************/
int
BuildLaplacianSystem_125pt(DistMesh *mesh, ProblemParams *params, HYPRE_IJMatrix *A_ptr,
                           HYPRE_IJVector *b_ptr)
{
   (void)params; /* Reserved for future use */
   MPI_Comm       comm       = mesh->cart_comm;
   HYPRE_Int      local_size = mesh->local_size;
   HYPRE_Int     *p          = &mesh->coords[0];
   HYPRE_Int     *gdims      = &mesh->gdims[0];
   HYPRE_BigInt **pstarts    = &mesh->pstarts[0];
   HYPRE_BigInt   ilower     = mesh->ilower;
   HYPRE_BigInt   iupper     = mesh->iupper;

   /* Create and initialize the matrix/vector */
   HYPRE_IJMatrix A;
   HYPRE_IJVector b;
   HYPRE_IJMatrixCreate(comm, ilower, iupper, ilower, iupper, &A);
   HYPRE_IJVectorCreate(comm, ilower, iupper, &b);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);

   /* We allow up to 125 neighbors (3^3=27 for radius=1, 5^3=125 for radius=2) */
   HYPRE_Int *nnzrow = (HYPRE_Int *)calloc((size_t)local_size, sizeof(HYPRE_Int));
   for (int i = 0; i < local_size; i++)
   {
      nnzrow[i] = 125; /* maximum possible neighbors including center */
   }
   HYPRE_IJMatrixSetRowSizes(A, nnzrow);
   free(nnzrow);

   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

   /* Some uniform negative weights for the off-diagonals. */
   const HYPRE_Real W_FACE  = -1.0;  /* neighbors with |dx|+|dy|+|dz| = 1 */
   const HYPRE_Real W_OTHER = -0.01; /* further neighbors with sum of offsets ≥ 2 */

   /* Loop over local grid points */
#ifdef _OPENMP
#pragma omp parallel
#endif
   {
#ifdef _OPENMP
      HYPRE_Int tid         = omp_get_thread_num();
      HYPRE_Int num_threads = omp_get_num_threads();
#else
      HYPRE_Int tid         = 0;
      HYPRE_Int num_threads = 1;
#endif
      /* Partition owned row range among OpenMP threads to avoid data races. */
      HYPRE_BigInt row_range        = iupper - ilower + 1;
      HYPRE_BigInt rows_per_thread  = (row_range + num_threads - 1) / num_threads;
      HYPRE_BigInt thread_row_lower = ilower + tid * rows_per_thread;
      HYPRE_BigInt thread_row_upper =
         (tid == num_threads - 1) ? iupper : (ilower + (tid + 1) * rows_per_thread - 1);

      for (HYPRE_BigInt gz = pstarts[2][p[2]]; gz < pstarts[2][p[2] + 1]; gz++)
      {
         for (HYPRE_BigInt gy = pstarts[1][p[1]]; gy < pstarts[1][p[1] + 1]; gy++)
         {
            for (HYPRE_BigInt gx = pstarts[0][p[0]]; gx < pstarts[0][p[0] + 1]; gx++)
            {
               /* Global row index for (gx, gy, gz) */
               HYPRE_BigInt row =
                  grid2idx((HYPRE_BigInt[]){gx, gy, gz}, p, gdims, pstarts);

               /* Only process rows in this thread's partition */
               if (row < thread_row_lower || row > thread_row_upper) continue;

               /* We'll collect column indices & values here */
               HYPRE_BigInt cols[125];
               HYPRE_Real   vals[125];
               HYPRE_Int    nentries = 0;

               /* Baseline RHS = 0, may get overridden if boundary y=0 */
               HYPRE_Real rhs_val = 0.0;

               /* We'll sum the negative off-diagonals. Our diagonal entry will be
                  diag = - ( sum_of_off_diag ), so the row sums to zero. */
               HYPRE_Real sum_offdiag = 0.0;

               /* For each offset (dx,dy,dz) in [-2..2]^3 except (0,0,0) */
               for (int dz = -2; dz <= 2; dz++)
               {
                  for (int dy = -2; dy <= 2; dy++)
                  {
                     for (int dx = -2; dx <= 2; dx++)
                     {
                        if (dx == 0 && dy == 0 && dz == 0) continue; /* skip center */

                        HYPRE_BigInt nx = gx + dx;
                        HYPRE_BigInt ny = gy + dy;
                        HYPRE_BigInt nz = gz + dz;

                        /* Decide the weight. This is always negative or zero. */
                        int        dist1 = abs(dx) + abs(dy) + abs(dz);
                        HYPRE_Real w     = 0.0;

                        if (dist1 == 1)
                        {
                           w = W_FACE; /* face neighbors => e.g. -1.0 */
                        }
                        else
                        {
                           /* radius-2 edge/corner => -0.01 in this example */
                           w = W_OTHER;
                        }

                        if (w == 0.0)
                        {
                           continue; /* skip if zero weight */
                        }

                        /* Check if neighbor is out-of-domain => Dirichlet boundary = 0
                         * except y=0 => 1. This means we do not insert a column for
                         * out-of-domain, but we add w to the diagonal, and if that
                         * boundary is y=0 => add w to the RHS as well. */
                        if (nx < 0 || nx >= gdims[0] || ny < 0 || ny >= gdims[1] ||
                            nz < 0 || nz >= gdims[2])
                        {
                           /* If the boundary is y=0 for this row, add w to RHS: */
                           if ((gy == 0) && (dy == 0))
                           {
                              rhs_val += w; /* boundary=1 => +w on RHS */
                           }
                           sum_offdiag += w; /* we add w to the diagonal. */
                           continue;
                        }

                        /* If neighbor is inside the global domain, figure out which
                         * process subdomain it's on (like the other stencils do). */
                        HYPRE_Int neighbor_proc[3] = {OwnerBlock(mesh, 0, nx),
                                                      OwnerBlock(mesh, 1, ny),
                                                      OwnerBlock(mesh, 2, nz)};

                        /* Off-diagonal entry for the in-domain neighbor */
                        HYPRE_BigInt nrow = grid2idx((HYPRE_BigInt[]){nx, ny, nz},
                                                     neighbor_proc, gdims, pstarts);

                        cols[nentries] = nrow;
                        vals[nentries] = w; /* negative or zero => M-matrix requirement */
                        nentries++;

                        /* Accumulate for the diagonal. Row sum is 0 => diagonal = -
                         * sum(offdiag). */
                        sum_offdiag += w;
                     } /* dx */
                  } /* dy */
               } /* dz */

               /* Diagonal entry to ensure row sum is zero => diag = - sum_offdiag */
               HYPRE_Real diag = -sum_offdiag;

               /* Insert diagonal last */
               cols[nentries] = row;
               vals[nentries] = diag;
               nentries++;

               /* If y=0 => user wants boundary=1 on entire plane. Overwrite RHS=1. */
               if (gy == pstarts[1][p[1]] && p[1] == 0)
               {
                  rhs_val = 1.0;
               }

               /* Fill matrix row and b vector. */
               HYPRE_IJMatrixSetValues(A, 1, &nentries, &row, cols, vals);
               HYPRE_IJVectorSetValues(b, 1, &row, &rhs_val);
            }
         }
      }
   }

   /* Assemble matrix and vector */
   HYPRE_IJMatrixAssemble(A);
   HYPRE_IJVectorAssemble(b);

   /* Return pointers to the matrix and vector */
   *A_ptr = A;
   *b_ptr = b;

   return 0;
}

/*--------------------------------------------------------------------------
 * Helper function to write coordinate arrays
 *--------------------------------------------------------------------------*/
static void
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

/*--------------------------------------------------------------------------
 * Write VTK solution to file
 *--------------------------------------------------------------------------*/

int
WriteVTKsolution(DistMesh *mesh, ProblemParams *params, HYPRE_Real *sol_data)
{
   int    myid, num_procs;
   char   filename[256];
   char   stype[][10] = {"7pt", "19pt", "27pt", "125pt"};
   int    stmap       = 0;
   double t0          = MPI_Wtime();

   /* Mesh info */
   HYPRE_Int *p     = &mesh->coords[0];
   HYPRE_Int *gdims = &mesh->gdims[0];
   (void)gdims; /* Reserved for future use */
   HYPRE_Int     *nlocal  = &mesh->nlocal[0];
   HYPRE_BigInt **pstarts = &mesh->pstarts[0];
   HYPRE_Real    *gsizes  = &mesh->gsizes[0];

   /* Get stencil type */
   if (params->stencil == 7) stmap = 0;
   else if (params->stencil == 19) stmap = 1;
   else if (params->stencil == 27) stmap = 2;
   else if (params->stencil == 125) stmap = 3;

   /* Get process info */
   MPI_Comm_rank(mesh->cart_comm, &myid);
   MPI_Comm_size(mesh->cart_comm, &num_procs);

   /* Set short-hand variables */
   int    nx       = (int)(nlocal[0]);
   int    ny       = (int)(nlocal[1]);
   int    nz       = (int)(nlocal[2]);
   int    ofi      = (int)(p[0] > 0 ? 1 : 0);
   int    ofj      = (int)(p[1] > 0 ? 1 : 0);
   int    ofk      = (int)(p[2] > 0 ? 1 : 0);
   int    nxg      = nx + ofi;
   int    nyg      = ny + ofj;
   int    nzg      = nz + ofk;
   int    ix_start = (int)pstarts[0][p[0]];
   int    iy_start = (int)pstarts[1][p[1]];
   int    iz_start = (int)pstarts[2][p[2]];
   double x_start  = (ix_start - ofi) * gsizes[0];
   double y_start  = (iy_start - ofj) * gsizes[1];
   double z_start  = (iz_start - ofk) * gsizes[2];

   /* Allocate buffers for ghost data */
   double *ghost_data[14];
   for (int i = 0; i < 2; i++)
      ghost_data[i] = calloc((size_t)(ny * nz), sizeof(double)); // x-faces
   for (int i = 2; i < 4; i++)
      ghost_data[i] = calloc((size_t)(nx * nz), sizeof(double)); // y-faces
   for (int i = 4; i < 6; i++)
      ghost_data[i] = calloc((size_t)(nx * ny), sizeof(double)); // z-faces
   for (int i = 6; i < 8; i++)
      ghost_data[i] = calloc((size_t)nz, sizeof(double)); // xy-edges
   for (int i = 8; i < 10; i++)
      ghost_data[i] = calloc((size_t)ny, sizeof(double)); // xz-edges
   for (int i = 10; i < 12; i++)
      ghost_data[i] = calloc((size_t)nx, sizeof(double));                   // yz-edges
   for (int i = 12; i < 14; i++) ghost_data[i] = calloc(1, sizeof(double)); // xyz-corner

   /* Exchange ghost layers using non-blocking communication */
   MPI_Request requests[28];
   int         req_count = 0;

   /* X-direction exchange */
   if (mesh->nbrs[1] != MPI_PROC_NULL)
   { // Send right
      for (int k = 0; k < nz; k++)
         for (int j = 0; j < ny; j++)
            ghost_data[1][k * ny + j] = sol_data[k * ny * nx + j * nx + (nx - 1)];
      MPI_Isend(ghost_data[1], ny * nz, MPI_DOUBLE, mesh->nbrs[1], 0, mesh->cart_comm,
                &requests[req_count++]);
   }
   if (mesh->nbrs[0] != MPI_PROC_NULL) // Receive left
      MPI_Irecv(ghost_data[0], ny * nz, MPI_DOUBLE, mesh->nbrs[0], 0, mesh->cart_comm,
                &requests[req_count++]);

   /* Y-direction exchange */
   if (mesh->nbrs[3] != MPI_PROC_NULL)
   { // Send up
      for (int k = 0; k < nz; k++)
         for (int i = 0; i < nx; i++)
            ghost_data[3][k * nx + i] = sol_data[k * ny * nx + (ny - 1) * nx + i];
      MPI_Isend(ghost_data[3], nx * nz, MPI_DOUBLE, mesh->nbrs[3], 1, mesh->cart_comm,
                &requests[req_count++]);
   }
   if (mesh->nbrs[2] != MPI_PROC_NULL) // Receive down
      MPI_Irecv(ghost_data[2], nx * nz, MPI_DOUBLE, mesh->nbrs[2], 1, mesh->cart_comm,
                &requests[req_count++]);

   /* Z-direction exchange */
   if (mesh->nbrs[5] != MPI_PROC_NULL)
   { // Send front
      for (int j = 0; j < ny; j++)
         for (int i = 0; i < nx; i++)
            ghost_data[5][j * nx + i] = sol_data[(nz - 1) * ny * nx + j * nx + i];
      MPI_Isend(ghost_data[5], nx * ny, MPI_DOUBLE, mesh->nbrs[5], 2, mesh->cart_comm,
                &requests[req_count++]);
   }
   if (mesh->nbrs[4] != MPI_PROC_NULL) // Receive back
      MPI_Irecv(ghost_data[4], nx * ny, MPI_DOUBLE, mesh->nbrs[4], 2, mesh->cart_comm,
                &requests[req_count++]);

   /* XY-direction exchange */
   if (mesh->nbrs[7] != MPI_PROC_NULL)
   { // Send right-up
      for (int k = 0; k < nz; k++)
         ghost_data[7][k] = sol_data[k * ny * nx + (ny - 1) * nx + (nx - 1)];
      MPI_Isend(ghost_data[7], nz, MPI_DOUBLE, mesh->nbrs[7], 3, mesh->cart_comm,
                &requests[req_count++]);
   }
   if (mesh->nbrs[6] != MPI_PROC_NULL) // Receive left-down
      MPI_Irecv(ghost_data[6], nz, MPI_DOUBLE, mesh->nbrs[6], 3, mesh->cart_comm,
                &requests[req_count++]);

   /* XZ-direction exchange */
   if (mesh->nbrs[9] != MPI_PROC_NULL)
   { // Send right-front
      for (int j = 0; j < ny; j++)
         ghost_data[9][j] = sol_data[(nz - 1) * ny * nx + j * nx + (nx - 1)];
      MPI_Isend(ghost_data[9], ny, MPI_DOUBLE, mesh->nbrs[9], 4, mesh->cart_comm,
                &requests[req_count++]);
   }
   if (mesh->nbrs[8] != MPI_PROC_NULL) // Receive left-back
      MPI_Irecv(ghost_data[8], ny, MPI_DOUBLE, mesh->nbrs[8], 4, mesh->cart_comm,
                &requests[req_count++]);

   /* YZ-direction exchange */
   if (mesh->nbrs[11] != MPI_PROC_NULL)
   { // Send up-front
      for (int i = 0; i < nx; i++)
         ghost_data[11][i] = sol_data[(nz - 1) * ny * nx + (ny - 1) * nx + i];
      MPI_Isend(ghost_data[11], nx, MPI_DOUBLE, mesh->nbrs[11], 5, mesh->cart_comm,
                &requests[req_count++]);
   }
   if (mesh->nbrs[10] != MPI_PROC_NULL) // Receive down-back
      MPI_Irecv(ghost_data[10], nx, MPI_DOUBLE, mesh->nbrs[10], 5, mesh->cart_comm,
                &requests[req_count++]);

   /* XYZ-direction exchange */
   if (mesh->nbrs[13] != MPI_PROC_NULL)
   { // Send right-up-front
      ghost_data[13][0] = sol_data[(nz - 1) * ny * nx + (ny - 1) * nx + (nx - 1)];
      MPI_Isend(ghost_data[13], 1, MPI_DOUBLE, mesh->nbrs[13], 6, mesh->cart_comm,
                &requests[req_count++]);
   }
   if (mesh->nbrs[12] != MPI_PROC_NULL) // Receive left-down-back
      MPI_Irecv(ghost_data[12], 1, MPI_DOUBLE, mesh->nbrs[12], 6, mesh->cart_comm,
                &requests[req_count++]);

   /* Create extended solution array including ghost points */
   double *extended_data = calloc((size_t)(nxg * nyg * nzg), sizeof(double));

   /* Copy interior solution data */
   for (int k = 0; k < nz; k++)
      for (int j = 0; j < ny; j++)
         for (int i = 0; i < nx; i++)
         {
            int ig                                    = i + ofi;
            int jg                                    = j + ofj;
            int kg                                    = k + ofk;
            extended_data[(kg * nyg + jg) * nxg + ig] = sol_data[(k * ny + j) * nx + i];
         }

   /* Wait for all communications to complete */
   if (req_count > 0)
   {
      MPI_Status *statuses = (MPI_Status *)malloc((size_t)req_count * sizeof(MPI_Status));
      MPI_Waitall(req_count, requests, statuses);
      free(statuses);
   }

   /* Copy ghost data */
   if (mesh->nbrs[0] != MPI_PROC_NULL) // Left face (x = 0)
      for (int k = 0; k < nz; k++)
         for (int j = 0; j < ny; j++)
         {
            int jg                                   = j + ofj;
            int kg                                   = k + ofk;
            extended_data[(kg * nyg + jg) * nxg + 0] = ghost_data[0][k * ny + j];
         }

   if (mesh->nbrs[2] != MPI_PROC_NULL) // Bottom face (y = 0)
      for (int k = 0; k < nz; k++)
         for (int i = 0; i < nx; i++)
         {
            int ig                                   = i + ofi;
            int kg                                   = k + ofk;
            extended_data[(kg * nyg + 0) * nxg + ig] = ghost_data[2][k * nx + i];
         }

   if (mesh->nbrs[4] != MPI_PROC_NULL) // Back face (z = 0)
      for (int j = 0; j < ny; j++)
         for (int i = 0; i < nx; i++)
         {
            int ig                                   = i + ofi;
            int jg                                   = j + ofj;
            extended_data[(0 * nyg + jg) * nxg + ig] = ghost_data[4][j * nx + i];
         }

   if (mesh->nbrs[6] != MPI_PROC_NULL) // Left-down (x- y-)
      for (int k = 0; k < nz; k++)
      {
         int kg                                  = k + ofk;
         extended_data[(kg * nyg + 0) * nxg + 0] = ghost_data[6][k];
      }

   if (mesh->nbrs[8] != MPI_PROC_NULL) // Left-back (x- z-)
      for (int j = 0; j < ny; j++)
      {
         int jg                                  = j + ofj;
         extended_data[(0 * nyg + jg) * nxg + 0] = ghost_data[8][j];
      }

   if (mesh->nbrs[10] != MPI_PROC_NULL) // Down-back (y- z-)
      for (int i = 0; i < nx; i++)
      {
         int ig                                  = i + ofi;
         extended_data[(0 * nyg + 0) * nxg + ig] = ghost_data[10][i];
      }

   if (mesh->nbrs[12] != MPI_PROC_NULL) // Left-down-back (x- y- z-)
      extended_data[(0 * nyg + 0) * nxg + 0] = ghost_data[12][0];

   /* Write VTK file */
   snprintf(filename, sizeof(filename),
            "laplacian_%s_%lldx%lldx%lld_%lldx%lldx%lld_%d.vtr", stype[stmap],
            (long long)params->N[0], (long long)params->N[1], (long long)params->N[2],
            (long long)params->P[0], (long long)params->P[1], (long long)params->P[2],
            myid);
   FILE *fp = fopen(filename, "w");
   if (!fp)
   {
      printf("Error: Cannot open file %s\n", filename);
      MPI_Abort(mesh->cart_comm, -1);
   }

   fprintf(fp, "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
   fprintf(fp, "<VTKFile type=\"RectilinearGrid\" version=\"0.1\">\n");
   fprintf(fp, "  <RectilinearGrid WholeExtent=\"%d %d %d %d %d %d\">\n", ix_start - ofi,
           ix_start + nx - 1, iy_start - ofj, iy_start + ny - 1, iz_start - ofk,
           iz_start + nz - 1);
   fprintf(fp, "    <Piece Extent=\"%d %d %d %d %d %d\">\n", ix_start - ofi,
           ix_start + nx - 1, iy_start - ofj, iy_start + ny - 1, iz_start - ofk,
           iz_start + nz - 1);

   /* Write coordinates */
   fprintf(fp, "      <Coordinates>\n");
   WriteCoordArray(fp, "x", x_start, gsizes[0], nxg);
   WriteCoordArray(fp, "y", y_start, gsizes[1], nyg);
   WriteCoordArray(fp, "z", z_start, gsizes[2], nzg);
   fprintf(fp, "      </Coordinates>\n");

   /* Write solution data */
   fprintf(fp, "      <PointData Scalars=\"solution\">\n");
#ifdef VTK_USE_ASCII
   fprintf(fp,
           "        <DataArray type=\"Float64\" Name=\"solution\" format=\"ascii\">\n");
   fprintf(fp, "          ");
   for (int k = 0; k < nzg; k++)
      for (int j = 0; j < nyg; j++)
         for (int i = 0; i < nxg; i++)
         {
            fprintf(fp, "%.15g ", extended_data[(k * nyg + j) * nxg + i]);
            if (((k * nyg + j) * nxg + i + 1) % 6 == 0) fprintf(fp, "\n          ");
         }
   fprintf(fp, "\n        </DataArray>\n");
   fprintf(fp, "      </PointData>\n");
   fprintf(fp, "    </Piece>\n");
   fprintf(fp, "  </RectilinearGrid>\n");
#else
   fprintf(fp, "        <DataArray type=\"Float64\" Name=\"solution\" "
               "format=\"appended\" offset=\"0\">\n");
   fprintf(fp, "        </DataArray>\n");
   fprintf(fp, "      </PointData>\n");
   fprintf(fp, "    </Piece>\n");
   fprintf(fp, "  </RectilinearGrid>\n");

   /* Write appended binary data */
   fprintf(fp, "  <AppendedData encoding=\"raw\">\n   _");
   size_t data_size     = (size_t)(nxg * nyg * nzg) * sizeof(double);
   int    data_size_int = (int)data_size;
   fwrite(&data_size_int, sizeof(int), 1, fp);
   fwrite(extended_data, sizeof(double), (size_t)(nxg * nyg * nzg), fp);
   fprintf(fp, "\n  </AppendedData>\n");
#endif
   fprintf(fp, "</VTKFile>\n");
   fclose(fp);

   /* Create PVD file (rank 0 only) */
   if (!myid)
   {
      snprintf(filename, sizeof(filename),
               "laplacian_%s_%lldx%lldx%lld_%lldx%lldx%lld.pvd", stype[stmap],
               (long long)params->N[0], (long long)params->N[1], (long long)params->N[2],
               (long long)params->P[0], (long long)params->P[1], (long long)params->P[2]);
      fp = fopen(filename, "w");
      if (!fp)
      {
         printf("Error: Cannot open %s\n", filename);
         MPI_Abort(mesh->cart_comm, -1);
      }
      printf("Writing PVD file %s ...", filename);

      fprintf(fp, "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
      fprintf(fp, "<VTKFile type=\"Collection\" version=\"0.1\">\n");
      fprintf(fp, "  <Collection>\n");
      for (int i = 0; i < num_procs; i++)
         fprintf(fp,
                 "    <DataSet part=\"%d\" "
                 "file=\"laplacian_%s_%lldx%lldx%lld_%lldx%lldx%lld_%d.vtr\"/>\n",
                 i, stype[stmap], (long long)params->N[0], (long long)params->N[1],
                 (long long)params->N[2], (long long)params->P[0],
                 (long long)params->P[1], (long long)params->P[2], i);
      fprintf(fp, "  </Collection>\n");
      fprintf(fp, "</VTKFile>\n");
      fclose(fp);
      printf(" Time elapsed: %.4f s\n", MPI_Wtime() - t0);
   }

   /* Cleanup */
   for (int i = 0; i < 14; i++) free(ghost_data[i]);
   free(extended_data);

   return 0;
}
