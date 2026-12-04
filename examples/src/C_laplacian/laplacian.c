/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <math.h> // fabs
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
 *     7-point: (C) + 6 face neighbors with spacing-scaled diffusion weights
 *
 *    19-point: (C) + 6 face + 12 edge neighbors
 *
 *    27-point: (C) + all neighbors in 3×3×3 cube
 *
 *   125-point: (C) + all neighbors in 5×5×5 cube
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
static void BuildLaplacianSystem(DistMesh *, const ProblemParams *, HYPRE_IJMatrix *,
                                 HYPRE_IJVector *);
int         WriteVTKsolution(DistMesh *, ProblemParams *, HYPRE_Real *);

/*--------------------------------------------------------------------------
 * Print usage info
 *--------------------------------------------------------------------------*/
int
PrintUsage(void)
{
   printf("\n");
   printf("Usage: mpiexec -n <np> ./laplacian [options]\n");
   printf("\n");
   printf("Options:\n");
   printf(
      "  -i <file>         : YAML configuration file for solver settings (Optional)\n");
   printf("  -a|--args ...     : Hypredrive YAML overrides, e.g. -a "
          "--solver:pcg:max_iter 100\n");
   printf("                      (requires -i; must come last)\n");
   printf("  -n <nx> <ny> <nz> : Global grid dimensions (default: 10 10 10)\n");
   printf("  -c <cx> <cy> <cz> : Diffusion coefficients (default: 1.0 1.0 1.0)\n");
   printf(
      "  -c2 <cxy> <cxz> <cyz> : Edge coefficients for the 19-point stencil (1 1 1)\n");
   printf("  -P <Px> <Py> <Pz> : Processor grid dimensions (1 1 1)\n");
   printf("  -s <val>          : Stencil type: 7 19 27 125 (7)\n");
   printf("  -ns|--nsolve <n>  : Number of times to solve the system (5)\n");
   printf("  -vis [m]          : Visualization mode (default: off, bare -vis: binary)\n");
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
      else if (!strcmp(argv[i], "-ns") || !strcmp(argv[i], "--nsolve"))
      {
         if (MissingValues(argc, argv, i, 1, myid)) return 1;
         params->nsolve = atoi(argv[++i]);
      }
      else if (!strcmp(argv[i], "-vis") || !strcmp(argv[i], "--visualize"))
      {
         params->visualize = 2; /* bare -vis historically writes binary */
         if (i + 1 < argc && argv[i + 1][0] != '-')
         {
            const char *mode = argv[++i];
            if (strcmp(mode, "0") && strcmp(mode, "1") && strcmp(mode, "2"))
            {
               if (!myid) printf("Error: -vis expects 0, 1, or 2\n");
               return 1;
            }
            params->visualize = atoi(mode);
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

   if (params->nsolve < 1)
   {
      if (!myid) printf("Error: -ns must be positive\n");
      return 1;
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
   if (!GridMatchesCommSize(params->P, 3, num_procs))
   {
      if (!myid)
         printf("Error: processor grid must match the number of MPI ranks (%d)\n",
                num_procs);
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
   HYPRE_IJMatrix A;
   HYPRE_IJVector b;
   HYPRE_Real    *sol_data;

   /* Initialize MPI */
   InitAssemblyMPI(&argc, &argv);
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

   /* Configure solver using YAML input or default presets */
   if (params.yaml_file)
   {
      HYPRE_Int n_print       = (params.verbose >= 1) ? 2 : 0;
      HYPRE_Int hypredrv_argc = 1 + params.hypredrv_argc + n_print;
      char     *hypredrv_argv[hypredrv_argc];
      hypredrv_argv[0] = params.yaml_file;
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
      printf("Diffusion coeffs:     (%.2e, %.2e, %.2e)\n", (double)params.c[0],
             (double)params.c[1], (double)params.c[2]);
      printf("Discretization:       %d-point stencil\n", (int)params.stencil);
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
   BuildLaplacianSystem(mesh, &params, &A, &b);
   HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateEnd(hypredrv, "system", -1));
   if (!myid && (params.verbose > 0))
   {
      printf(" Done!\n");
   }

   /* Associate the matrix and vectors with hypredrive */
   HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetMatrix(hypredrv, (HYPRE_Matrix)A));
   HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetRHS(hypredrv, (HYPRE_Vector)b));
   HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetInitialGuess(hypredrv, NULL));
   HYPREDRV_SAFE_CALL(HYPREDRV_LinearSystemSetPrecMatrix(hypredrv, NULL));

   /* Print linear system if requested */
   if (params.verbose & 0x4)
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
      HYPREDRV_SAFE_CALL(HYPREDRV_LinearSolverDestroy(hypredrv));

      /* (Optional) Annotate the entire solve iteration */
      HYPREDRV_SAFE_CALL(HYPREDRV_AnnotateEnd(hypredrv, "Run", isolve));
   }

   /* Print solver statistics if requested */
   if (!myid && (params.verbose & 0x1))
   {
      HYPREDRV_SAFE_CALL(HYPREDRV_StatsPrint(hypredrv));
   }

   /* Visualization phase */
   if (params.visualize)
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

   /* Clean up */
   HYPRE_IJMatrixDestroy(A);
   HYPRE_IJVectorDestroy(b);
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
   HYPRE_Int b = mesh->coords[d];
   while (g < mesh->pstarts[d][b]) b--;
   while (g >= mesh->pstarts[d][b + 1]) b++;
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

/* Translation-invariant interior stencil, including its diagonal. */
typedef struct
{
   int        dx, dy, dz;
   HYPRE_Real value;
} StencilEntry;

static int
BuildStencil(const ProblemParams *params, StencilEntry entries[125])
{
   int count  = 1;
   int radius = params->stencil == 125 ? 2 : 1;
   entries[0] = (StencilEntry){0, 0, 0, 0.0};
   for (int dz = -radius; dz <= radius; dz++)
      for (int dy = -radius; dy <= radius; dy++)
         for (int dx = -radius; dx <= radius; dx++)
         {
            int dist = abs(dx) + abs(dy) + abs(dz);
            if (!dist || (params->stencil == 7 && dist > 1) ||
                (params->stencil == 19 && dist > 2))
               continue;

            HYPRE_Real weight;
            if (params->stencil == 7)
            {
               int        d     = dx ? 0 : (dy ? 1 : 2);
               HYPRE_Real inv_h = params->N[d] - 1;
               weight           = params->c[d] * inv_h * inv_h;
            }
            else if (params->stencil == 125) weight = dist == 1 ? 1.0 : 0.01;
            else if (params->stencil == 19 && dist == 2)
               weight = 0.5 * params->c[dx == 0 ? 5 : (dy == 0 ? 4 : 3)];
            else
               weight = (abs(dx) * params->c[0] + abs(dy) * params->c[1] +
                         abs(dz) * params->c[2]) /
                        dist;
            entries[0].value += weight;
            entries[count++] = (StencilEntry){dx, dy, dz, -weight};
         }
   return count;
}

static int
BoundaryNode(HYPRE_BigInt x, HYPRE_BigInt y, HYPRE_BigInt z, const HYPRE_Int n[3])
{
   return x == 0 || x == n[0] - 1 || y == 0 || y == n[1] - 1 || z == 0 || z == n[2] - 1;
}

static void
BuildLaplacianSystem(DistMesh *mesh, const ProblemParams *params, HYPRE_IJMatrix *A_ptr,
                     HYPRE_IJVector *b_ptr)
{
   HYPRE_IJMatrix A;
   HYPRE_IJVector b;
   StencilEntry   stencil[125];
   const int      size = BuildStencil(params, stencil);
   HYPRE_BigInt   lo[3], hi[3];
   for (int d = 0; d < 3; d++)
   {
      lo[d] = mesh->pstarts[d][mesh->coords[d]];
      hi[d] = mesh->pstarts[d][mesh->coords[d] + 1];
   }

   HYPRE_IJMatrixCreate(mesh->cart_comm, mesh->ilower, mesh->iupper, mesh->ilower,
                        mesh->iupper, &A);
   HYPRE_IJVectorCreate(mesh->cart_comm, mesh->ilower, mesh->iupper, &b);
   HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
   HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);
   HYPRE_Int *sizes = malloc((size_t)mesh->local_size * sizeof(*sizes));
   if (!sizes) MPI_Abort(mesh->cart_comm, 1);
   for (HYPRE_Int i = 0; i < mesh->local_size; i++) sizes[i] = size;
   HYPRE_IJMatrixSetRowSizes(A, sizes);
   free(sizes);
   HYPREDRV_IJ_MATRIX_INIT_HOST(A);
   HYPREDRV_IJ_VECTOR_INIT_HOST(b);

#ifdef _OPENMP
#pragma omp parallel for collapse(2)
#endif
   for (HYPRE_BigInt z = lo[2]; z < hi[2]; z++)
      for (HYPRE_BigInt y = lo[1]; y < hi[1]; y++)
         for (HYPRE_BigInt x = lo[0]; x < hi[0]; x++)
         {
            HYPRE_BigInt cols[125];
            HYPRE_Real   vals[125];
            HYPRE_Int    ncols = 1;
            HYPRE_BigInt row =
               mesh->ilower +
               ((z - lo[2]) * mesh->nlocal[1] + (y - lo[1])) * mesh->nlocal[0] +
               (x - lo[0]);
            int boundary   = BoundaryNode(x, y, z, mesh->gdims);
            cols[0]        = row;
            vals[0]        = boundary ? 1.0 : stencil[0].value;
            HYPRE_Real rhs = y == 0 ? 1.0 : 0.0;
            for (int k = 1; !boundary && k < size; k++)
            {
               HYPRE_BigInt nx = x + stencil[k].dx, ny = y + stencil[k].dy,
                            nz = z + stencil[k].dz;
               /* A radius-two link can overshoot the mesh. Omit that link from
                * both sides of the graph Laplacian. Lift prescribed nodes to
                * the RHS so the free-node operator stays symmetric. */
               if (nx < 0 || nx >= mesh->gdims[0] || ny < 0 || ny >= mesh->gdims[1] ||
                   nz < 0 || nz >= mesh->gdims[2])
               {
                  vals[0] += stencil[k].value;
                  continue;
               }
               if (BoundaryNode(nx, ny, nz, mesh->gdims))
               {
                  if (ny == 0) rhs -= stencil[k].value;
                  continue;
               }
               HYPRE_BigInt col;
               if (nx >= lo[0] && nx < hi[0] && ny >= lo[1] && ny < hi[1] &&
                   nz >= lo[2] && nz < hi[2])
               {
                  col = row +
                        (stencil[k].dz * (HYPRE_BigInt)mesh->nlocal[1] + stencil[k].dy) *
                           mesh->nlocal[0] +
                        stencil[k].dx;
               }
               else
               {
                  HYPRE_Int owner[3] = {OwnerBlock(mesh, 0, nx), OwnerBlock(mesh, 1, ny),
                                        OwnerBlock(mesh, 2, nz)};
                  col = grid2idx((HYPRE_BigInt[]){nx, ny, nz}, owner, mesh->gdims,
                                 mesh->pstarts);
               }
               cols[ncols]   = col;
               vals[ncols++] = stencil[k].value;
            }
            HYPRE_IJMatrixSetValues(A, 1, &ncols, &row, cols, vals);
            HYPRE_IJVectorSetValues(b, 1, &row, &rhs);
         }
   HYPRE_IJMatrixAssemble(A);
   HYPRE_IJVectorAssemble(b);
   *A_ptr = A;
   *b_ptr = b;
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

   /* Only communicating neighbors need a buffer. */
   size_t  sizes[7]       = {(size_t)ny * nz,
                             (size_t)nx * nz,
                             (size_t)nx * ny,
                             (size_t)nz,
                             (size_t)ny,
                             (size_t)nx,
                             1};
   double *ghost_data[14] = {NULL};
   for (int i = 0; i < 14; i++)
   {
      if (mesh->nbrs[i] == MPI_PROC_NULL) continue;
      ghost_data[i] = malloc(sizes[i / 2] * sizeof(double));
      if (!ghost_data[i]) MPI_Abort(mesh->cart_comm, 1);
   }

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
   size_t  point_count   = (size_t)nxg * nyg * nzg;
   double *extended_data = malloc(point_count * sizeof(*extended_data));
   if (!extended_data) MPI_Abort(mesh->cart_comm, 1);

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
   FILE *fp = fopen(filename, "wb");
   if (!fp)
   {
      printf("Error: Cannot open file %s\n", filename);
      MPI_Abort(mesh->cart_comm, -1);
   }

   fprintf(fp, "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
   fprintf(fp, "<VTKFile type=\"RectilinearGrid\" version=\"1.0\" "
               "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n");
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
   if (params->visualize == 1)
   {
      fprintf(
         fp, "        <DataArray type=\"Float64\" Name=\"solution\" format=\"ascii\">\n");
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
   }
   else
   {
      fprintf(fp, "        <DataArray type=\"Float64\" Name=\"solution\" "
                  "format=\"appended\" offset=\"0\">\n");
      fprintf(fp, "        </DataArray>\n");
      fprintf(fp, "      </PointData>\n");
      fprintf(fp, "    </Piece>\n");
      fprintf(fp, "  </RectilinearGrid>\n");

      /* Write appended binary data */
      fprintf(fp, "  <AppendedData encoding=\"raw\">\n   _");
      uint64_t data_size = point_count * sizeof(double);
      fwrite(&data_size, sizeof(data_size), 1, fp);
      fwrite(extended_data, sizeof(double), point_count, fp);
      fprintf(fp, "\n  </AppendedData>\n");
   }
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
