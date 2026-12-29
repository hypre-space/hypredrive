# hypredrive Fortran interface

Fortran bindings for the public `HYPREDRV_` C API. The interface is thin by
intent: lifecycle, options, linear-system setup, solver calls, statistics, and
annotation routines keep the same names and ownership rules as the C library.

## Prerequisites

Build prerequisites are a C compiler, a Fortran 2003 compiler, MPI C and
Fortran wrappers (`mpicc`/`mpifort` or equivalents), CMake, and a HYPRE build
compatible with hypredrive. The current Fortran interface requires a real-valued
HYPRE build where `HYPRE_Real` uses the C `double` ABI; single-precision and
long-double HYPRE builds are rejected at configure time.

## Build

The Fortran interface is optional and disabled by default:

```bash
cmake -S . -B build-fortran \
  -DHYPREDRV_ENABLE_FORTRAN=ON \
  -DHYPREDRV_ENABLE_TESTING=ON \
  -DHYPREDRV_ENABLE_EXAMPLES=ON
cmake --build build-fortran --parallel
```

Run the Fortran tests:

```bash
cmake --build build-fortran --target fortran-test
```

The `laplacian-fortran` driver is available whenever `HYPREDRV_ENABLE_FORTRAN=ON`,
so the core Fortran test coverage does not depend on `HYPREDRV_ENABLE_EXAMPLES`.
The `fortran-test` target runs small namelist-driven Laplacian smoke cases:
serial, 2-rank x/z partitions, a 4-rank x/y partition, anisotropic coefficients,
and external solver YAML.

Build only the examples:

```bash
cmake --build build-fortran --target fortran-examples
```

The `laplacian-fortran` driver is installed whenever `HYPREDRV_ENABLE_FORTRAN=ON`.
It is both a user-facing example and the reproducible smoke driver used by the
Fortran tests.

## Installed use

Save the minimal example below as `minimal.f90` and use this `CMakeLists.txt`
in the same directory to link an installed hypredrive:

```cmake
cmake_minimum_required(VERSION 3.23)
project(minimal LANGUAGES C Fortran)
find_package(MPI COMPONENTS Fortran REQUIRED)
find_package(HYPREDRV CONFIG REQUIRED)
add_executable(minimal minimal.f90)
target_link_libraries(minimal PRIVATE HYPREDRV::Fortran MPI::MPI_Fortran)
```

Configure this application with `-DCMAKE_PREFIX_PATH=/path/to/hypredrive/install`,
then build and run `minimal`.

Fortran module files are compiler-specific. Build downstream code with the same
Fortran compiler family used to install hypredrive, otherwise the compiler may
not be able to read `hypredrive.mod`. The module is installed as
`include/hypredrive.mod` under the installation prefix.

Installed hypredrive executables use relative runtime paths for prefix-local
libraries. External HYPRE or MPI libraries must also be on the runtime search
path (for example, `LD_LIBRARY_PATH` on Linux).

## Design

Use the module:

```fortran
use hypredrive
```

Handles are opaque C pointers:

```fortran
type(c_ptr) :: drv
```

MPI communicators are passed as Fortran MPI handles. The examples use `mpif.h`
instead of `use mpi` so they work with compiler/MPI stacks where `mpi.mod` is
compiler-specific. The binding converts the communicator to C internally:

```fortran
program driver
   use, intrinsic :: iso_c_binding
   use hypredrive
   implicit none
   include 'mpif.h'

   integer :: ierr
   type(c_ptr) :: drv

   call MPI_Init(ierr)
   call HYPREDRV_Check(HYPREDRV_Initialize())
   call HYPREDRV_Check(HYPREDRV_Create(int(MPI_COMM_WORLD, c_int), drv))
   ! Install matrix/RHS and solve here.
   call HYPREDRV_Check(HYPREDRV_Destroy(drv))
   call HYPREDRV_Check(HYPREDRV_Finalize())
   call MPI_Finalize(ierr)
end program driver
```

String helpers are provided for the common YAML path:

```fortran
call HYPREDRV_Check(HYPREDRV_InputArgsParseYaml(drv, yaml_text))
```

For APIs that take C strings directly, pass null-terminated strings:

```fortran
call HYPREDRV_Check(HYPREDRV_LinearSystemGetSolutionNorm(drv, 'l2' // c_null_char, norm))
```

CSR and RHS array helpers use portable Fortran-side types and validate lengths
before calling the C library:

```fortran
integer(c_int64_t), allocatable :: indptr(:), cols(:)
real(c_double), allocatable :: data(:), rhs(:)

call HYPREDRV_Check(HYPREDRV_LinearSystemSetMatrixFromCSR(drv, row_start, row_end, indptr, cols, data))
call HYPREDRV_Check(HYPREDRV_LinearSystemSetRHSFromArray(drv, row_start, row_end, rhs))
```

The CSR helper expects normalized CSR slabs with `indptr(1) == 0` and
`indptr(size(indptr)) == size(cols) == size(data)`. Column indices and row bounds
are zero-based global indices, matching HYPRE IJ conventions. The Fortran 2003
binding accepts ordinary assumed-shape arrays; pass contiguous allocatable arrays
for large systems to avoid compiler-generated packing copies for strided
sections.

## Minimal example

This serial example solves `A x = b` for `A = [[2, -1], [-1, 2]]` and
`b = [1, 1]`, giving `x = [1, 1]`.

```fortran
program minimal
   use, intrinsic :: iso_c_binding
   use hypredrive
   implicit none
   include 'mpif.h'

   integer :: ierr
   type(c_ptr) :: drv
   real(c_double) :: x(2)
   integer(c_int64_t) :: indptr(3) = [0_c_int64_t, 2_c_int64_t, 4_c_int64_t]
   integer(c_int64_t) :: cols(4) = [0_c_int64_t, 1_c_int64_t, 0_c_int64_t, 1_c_int64_t]
   real(c_double) :: values(4) = [2.0_c_double, -1.0_c_double, -1.0_c_double, 2.0_c_double]
   real(c_double) :: rhs(2) = [1.0_c_double, 1.0_c_double]

   call MPI_Init(ierr)
   call HYPREDRV_Check(HYPREDRV_Initialize())
   call HYPREDRV_Check(HYPREDRV_Create(int(MPI_COMM_SELF, c_int), drv))
   call HYPREDRV_Check(HYPREDRV_SetLibraryMode(drv))
   call HYPREDRV_Check(HYPREDRV_InputArgsParseYaml(drv, &
      'general: {statistics: 0}' // new_line('a') // &
      'solver: pcg' // new_line('a') // 'preconditioner: amg' // new_line('a')))
   call HYPREDRV_Check(HYPREDRV_LinearSystemSetMatrixFromCSR(drv, &
      0_c_int64_t, 1_c_int64_t, indptr, cols, values))
   call HYPREDRV_Check(HYPREDRV_LinearSystemSetRHSFromArray(drv, 0_c_int64_t, 1_c_int64_t, rhs))
   call HYPREDRV_Check(HYPREDRV_LinearSystemSetInitialGuess(drv, c_null_ptr))
   call HYPREDRV_Check(HYPREDRV_LinearSolverCreate(drv))
   call HYPREDRV_Check(HYPREDRV_LinearSolverSetup(drv))
   call HYPREDRV_Check(HYPREDRV_LinearSolverApply(drv))
   call HYPREDRV_Check(HYPREDRV_LinearSystemCopySolutionValues(drv, 2_c_int64_t, x))
   print *, x
   call HYPREDRV_Check(HYPREDRV_Destroy(drv))
   call HYPREDRV_Check(HYPREDRV_Finalize())
   call MPI_Finalize(ierr)
end program minimal
```

The solution is copied into the Fortran-owned array `x`. The CSR and RHS
helpers also copy the input arrays.

## Examples

Examples live in `interfaces/fortran/examples`.

- `yaml_solve_mpi.f90` reads the same data files used by the C examples.
- `laplacian/laplacian.f90` assembles a distributed 3D Laplacian from Fortran
  CSR arrays and reads problem settings from namelist files in the same folder.

Run these commands from the repository root. The Laplacian namelist specifies
a 2 × 1 × 1 process grid. The YAML driver selects the dataset partition for the
MPI size. The bundled `data/ps3d10pt7` dataset provides one- and four-rank inputs.

```bash
mpiexec -n 2 ./build-fortran/laplacian-fortran interfaces/fortran/examples/laplacian/x_2proc.nml
mpiexec -n 4 ./build-fortran/hypredrive-fortran-yaml
```

## API coverage

The module exposes Fortran procedures for the public `HYPREDRV_` APIs in
`include/HYPREDRV.h`, including:

- lifecycle and error handling;
- object creation/destruction;
- YAML/input argument parsing;
- preset registration and selection;
- linear-system build, matrix/RHS injection, dofmaps, near-nullspace, and data
  accessors;
- state-vector operations;
- preconditioner and solver lifecycle;
- statistics and timing accessors;
- annotation hooks;
- optional eigenspectrum entry point.

The Fortran procedures intentionally preserve C ownership semantics. Objects
borrowed from HYPRE remain caller-owned unless the corresponding C API says
otherwise. `HYPREDRV_LinearSystemGetSolutionValues(drv, pointer, memory_location)` returns
borrowed native storage and its hypre memory location as `integer(c_int)`
(`HYPRE_MEMORY_HOST` or `HYPRE_MEMORY_DEVICE`). Use `c_f_pointer` only for host
pointers; device pointers require device-aware code. Do not free the borrowed
storage. Use `HYPREDRV_LinearSystemCopySolutionValues` to copy into a
Fortran-owned host array without changing residency.

| C API group | Fortran module procedures |
| --- | --- |
| Lifecycle/info | `HYPREDRV_Initialize`, `HYPREDRV_Finalize`, `HYPREDRV_Create`, `HYPREDRV_Destroy`, `HYPREDRV_PrintLibInfo`, `HYPREDRV_PrintSystemInfo`, `HYPREDRV_PrintExitInfo` |
| Errors/helpers | `HYPREDRV_ErrorCodeDescribe`, `HYPREDRV_ErrorCodeClear`, `HYPREDRV_ErrorInvalidValue`, `HYPREDRV_BigIntSize`, `HYPREDRV_Check`, `HYPREDRV_ToCString` |
| Object/input/options | `HYPREDRV_SetLibraryMode`, `HYPREDRV_ObjectSetName`, `HYPREDRV_InputArgsParse`, `HYPREDRV_InputArgsParseYaml`, `HYPREDRV_InputArgsGet*`, `HYPREDRV_InputArgsSet*` |
| Presets | `HYPREDRV_SolverPresetRegister`, `HYPREDRV_PreconPresetRegister`, `HYPREDRV_InputArgsSetSolverPreset`, `HYPREDRV_InputArgsSetPreconPreset` |
| Linear system | `HYPREDRV_LinearSystemBuild`, `HYPREDRV_LinearSystemReadMatrix`, `HYPREDRV_LinearSystemSetMatrix*`, `HYPREDRV_LinearSystemSetRHS*`, `HYPREDRV_LinearSystemSetInitialGuess`, `HYPREDRV_LinearSystemResetInitialGuess`, `HYPREDRV_LinearSystemSetSolution`, `HYPREDRV_LinearSystemSetReferenceSolution`, `HYPREDRV_LinearSystemSetPrecMatrix`, `HYPREDRV_LinearSystemPrint` |
| Dofmaps/nullspace | `HYPREDRV_LinearSystemSetDofmap`, `HYPREDRV_LinearSystemSetInterleavedDofmap`, `HYPREDRV_LinearSystemSetContiguousDofmap`, `HYPREDRV_LinearSystemReadDofmap`, `HYPREDRV_LinearSystemPrintDofmap`, `HYPREDRV_LinearSystemSetNearNullSpace`, `HYPREDRV_LinearSystemSetNullSpace`, `HYPREDRV_LinearSystemSetCoarseSchur`, `HYPREDRV_LinearSystemSetCoordinates`, `HYPREDRV_LinearSystemSetDiscreteCurl`, `HYPREDRV_LinearSystemSetDiscreteGradient`, `HYPREDRV_LinearSystemSetPCDOperators` |
| Accessors | `HYPREDRV_LinearSystemGetSolution*`, `HYPREDRV_LinearSystemGetRHS*`, `HYPREDRV_LinearSystemGetMatrix`, `HYPREDRV_LinearSystemGetSolutionNorm`, `HYPREDRV_LinearSystemCopySolutionValues` |
| State vectors | `HYPREDRV_StateVectorSet`, `HYPREDRV_StateVectorGetValues`, `HYPREDRV_StateVectorCopy`, `HYPREDRV_StateVectorUpdateAll`, `HYPREDRV_StateVectorApplyCorrection` |
| Solver/preconditioner | `HYPREDRV_PreconCreate`, `HYPREDRV_PreconSetup`, `HYPREDRV_PreconApply`, `HYPREDRV_PreconDestroy`, `HYPREDRV_LinearSolverCreate`, `HYPREDRV_LinearSolverSetup`, `HYPREDRV_LinearSolverApply`, `HYPREDRV_LinearSolverSetRelativeTol`, `HYPREDRV_LinearSolverDestroy` |
| Stats/timing | `HYPREDRV_StatsPrint`, `HYPREDRV_StatsLevelGetCount`, `HYPREDRV_StatsLevelGetEntry`, `HYPREDRV_StatsLevelPrint`, `HYPREDRV_LinearSolverGetNumIter`, `HYPREDRV_LinearSolverGetConverged`, `HYPREDRV_LinearSolverGetFinalRelativeResidualNorm`, `HYPREDRV_LinearSolverGetSetupTime`, `HYPREDRV_LinearSolverGetSolveTime` |
| Annotations/eigenspectrum | `HYPREDRV_Annotate*`, `HYPREDRV_LinearSystemComputeEigenspectrum` |

## Testing

The `fortran-test` target includes lifecycle checks and full `argv` input
parsing from `test_lifecycle.f90`, expected `HYPREDRV_Check` failure behavior
from `test_check_failure.f90`, MPI CSR assembly/solve coverage, and the
namelist-driven Laplacian cases.

## Notes

`HYPREDRV_SUCCESS` is defined separately as a C macro and as a Fortran module
parameter because Fortran `bind(C)` interfaces cannot import C preprocessor
macros.

The current CI job exercises GNU Fortran on Ubuntu. Other compiler families such
as Intel, NVHPC, Cray, and macOS Fortran stacks are intended future CI coverage.

## Limitations

- The first interface targets real-valued, double-precision HYPRE builds.
- Matrix and RHS convenience helpers use `integer(c_int64_t)` for global indices
  and `real(c_double)` for values, with conversion in the C bridge.
- Empty local CSR slabs are rejected by the convenience helper.
- The interface is not an object-oriented Fortran redesign; it is a thin binding
  plus small portability helpers.
