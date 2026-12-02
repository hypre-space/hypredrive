# HYPREDRV Julia interface

This is an in-tree Julia package for using an installed or build-tree HYPREDRV library from Julia. Julia 1.9 or newer is required. The package and module name follow Julia convention, so use `using HypreDrive`.

## Build

Configure HYPREDRV with Julia enabled:

```bash
cmake -S . -B build-julia \
  -DHYPREDRV_ENABLE_JULIA=ON \
  -DHYPREDRV_ENABLE_TESTING=ON
cmake --build build-julia --target julia-test --parallel
```

To explicitly validate install-tree consumption of the Julia bridge CMake target:

```bash
cmake --build build-julia --target julia-install-consumer-test --parallel
```

Because Julia loads the interface with `Libdl`, the CMake build creates
`libHYPREDRV_Julia` as a shared bridge library. If you link against an external
static HYPRE archive, that archive must have been compiled with `-fPIC`; otherwise
the bridge cannot be linked. Auto-fetched HYPRE builds are configured with PIC
when the Julia interface is enabled.

The bridge installs to the same library directory as `libHYPREDRV` so exported
CMake targets and runtime search paths follow the normal HYPREDRV install
layout. Artifact tarballs may still store the bridge under `lib/julia`; the
Julia loader searches both locations.

CMake prints the Julia executable it found. If Julia is not found at configure time,
the `julia-test` target fails with a clear message when run.

## Use from the source tree

```julia
import Pkg
Pkg.develop(path="interfaces/julia")
```

From a checkout outside the repository root, use Julia's subdirectory package
support:

```julia
import Pkg
Pkg.add(Pkg.PackageSpec(url="https://github.com/hypre-space/hypredrive.git",
                        subdir="interfaces/julia"))
```

This installs the Julia package sources only. Until a binary artifact/JLL is
published for the user's platform, users still need a compatible HYPREDRV build
or install prefix.

Point the package at the bridge library built by CMake:

```bash
export HYPREDRV_LIBRARY=$PWD/build-julia/interfaces/julia/lib/libHYPREDRV_Julia.so
```

On macOS the extension is `.dylib` instead of `.so`.

Alternatively, after `cmake --install build-julia`, set `HYPREDRV_PREFIX` to
the install prefix. `HYPREDRV_DIR` is still accepted for compatibility, but
`HYPREDRV_PREFIX` avoids the CMake convention where `<Pkg>_DIR` means the
directory containing `HYPREDRVConfig.cmake`. The package searches `lib/julia`,
`lib`, `lib64/julia`, and `lib64` below that prefix before falling back to
`Libdl.find_library`.

If neither environment variable is set, the package next checks the Julia
artifact named `hypredrive_mpi_trampoline` in `Artifacts.toml`. The artifact
contains the HYPREDRV Julia bridge and its platform MPI linkage. Linux and
macOS builds use `MPItrampoline_jll`; Windows builds use `MicrosoftMPI_jll`.
The committed `Artifacts.toml` is empty until release tarballs are bound, so
source checkouts fall through to the build-tree and `Libdl.find_library`
fallbacks.

## Minimal example

This serial example solves `A x = b` for `A = [[2, -1], [-1, 2]]` and
`b = [1, 1]`, giving `x = [1, 1]`.

```julia
using HypreDrive
using SparseArrays

A = sparse([2.0 -1.0; -1.0 2.0])
b = ones(2)
x, info = hypredrive_solve(A, b)
println(x)  # [1.0, 1.0]
println(info.converged)
```

`hypredrive_solve` accepts Julia sparse or dense matrices and uses quiet PCG+AMG defaults. Custom options can be built in Julia style:

```julia
opts = hypredrive_options(
    solver=:pcg,
    preconditioner=:amg,
    pcg=(max_iter=200, relative_tol=1.0e-10),
    amg=(print_level=0,),
)

x, info = hypredrive_solve(A, b; options=opts)
```

The generic aliases `solve`, `solve_mpi`, `initialize`, and `shutdown` remain available for qualified calls such as `HypreDrive.solve(...)`, but they are intentionally not exported.

## MPI

Run the same package under `mpiexec` and call `hypredrive_solve_mpi`:

```bash
mpiexec -n 2 julia --project=interfaces/julia interfaces/julia/test/mpi.jl
```

`hypredrive_solve_mpi(A, b)` creates the driver on `MPI_COMM_WORLD`, partitions the rows of the global Julia matrix across ranks, and returns each rank's local solution segment. This convenience API is intended for correctness and integration workflows.

The explicit MPI helper names `hypredrive_mpi_world_rank`,
`hypredrive_mpi_world_size`, and `hypredrive_mpi_world_sum` operate on
`MPI_COMM_WORLD`. The older qualified aliases remain available but are not
exported.

`Pkg.test()` runs the serial package tests only. The MPI test is intentionally wired through CMake/CTest because it requires `mpiexec`:

```bash
cmake --build build-julia --target julia-test --parallel
```

## Standalone Laplacian example

The standalone example mirrors the C Laplacian driver's command-line shape and assembles only the local CSR slab on each rank:

```bash
mpiexec -n 2 julia --project=interfaces/julia \
  interfaces/julia/examples/laplacian.jl \
  -n 12 12 12 -P 2 1 1 -s 7 -ns 2
```

Use `-i options.yml` to provide a hypredrive YAML solver configuration. Without
`-i`, the example uses quiet PCG+AMG defaults. The `-P` topology controls the 3D
block partition used to assemble local matrix rows. Select a 7-, 19-, or 27-point
stencil with `-s`. The prescribed value is one on the y = 0 face and zero
on the remaining boundary nodes. Interior rows include the prescribed values
in their right-hand sides so the matrix stays symmetric for PCG.

## Standalone Darcy example

The standalone Darcy example mirrors the C mixed RT0/P0 Darcy driver and uses
the Julia MPI CSR interface with a field dofmap for MGR:

```bash
mpiexec -n 2 julia --project=interfaces/julia \
  interfaces/julia/examples/darcy.jl \
  -n 4 3 1 -P 1 2 1 -g x -v 1
```

For constant permeability, the example reports the relative pressure L2 error
against the analytic pressure-drop solution. It also accepts heterogeneous
SPE10-style permeability files and VTK output:

```bash
mpiexec -n 2 julia --project=interfaces/julia \
  interfaces/julia/examples/darcy.jl \
  -n 8 8 4 -P 1 1 2 \
  --K-file data/spe10_case2a/spe_perm.dat \
  --K-file-grid 60 220 85 \
  --K-file-k-order top-down \
  -g y -v 1 \
  --output darcy_spe10_julia.vti
```

Use `-i options.yml` to provide a solver configuration, or pass hypredrive
command-line overrides after `-a`/`--args`, for example
`-a --solver:gmres:max_iter 100`. The `-P` topology controls the Cartesian MPI
rank grid and must multiply to the number of MPI ranks.

## Extended API

`HypreDriveSession` also wraps the rest of the public `HYPREDRV_` C API. Every
function below takes the session as its first argument unless noted:

| Area | Julia functions |
| --- | --- |
| Library info / errors (no session) | `print_lib_info`, `print_system_info`, `print_exit_info`, `hypredrive_error_clear` |
| Presets (no session) | `register_solver_preset`, `register_precon_preset` |
| Options | `set_object_name!`, `input_warmup`, `input_num_repetitions`, `input_num_linear_systems`, `input_num_precon_variants`, `set_precon_variant!`, `set_precon_preset!`, `set_solver_preset!` |
| Linear system | `linear_system_build!`, `linear_system_read_matrix!`, `print_linear_system`, `compute_eigenspectrum!` |
| Dofmaps | `set_interleaved_dofmap!`, `set_contiguous_dofmap!`, `read_dofmap!`, `print_dofmap` |
| Null spaces | `set_near_null_space!`, `set_null_space!` (`num_entries x num_components` matrices, copied) |
| Data access | `get_solution_values`, `get_solution_length`, `get_rhs_values` (copies as `Vector{Float64}`), `get_matrix_handle`, `get_rhs_handle`, `get_solution_handle` |
| Opaque HYPRE handles | `set_matrix_handle!`, `set_prec_matrix_handle!`, `set_discrete_gradient_handle!`, `set_discrete_curl_handle!`, `set_coordinates_handles!`, `set_coarse_schur_handle!`, `set_rhs_handle!`, `set_solution_handle!`, `set_reference_solution_handle!` |
| State vectors | `set_state_vectors!`, `get_state_vector_values`, `copy_state_vector!`, `update_state_vectors!`, `apply_state_correction!` |
| Preconditioner | `precon_create!`, `precon_setup!`, `precon_apply!`, `precon_destroy!` |
| Statistics | `print_stats`, `print_stats_level`, `stats_level_count`, `stats_level_entry`, `annotate_level_begin`, `annotate_level_end` |

Functions taking `Ptr{Cvoid}` work with opaque `HYPRE_Matrix`, `HYPRE_Vector`, and
`HYPRE_IJVector` handles owned by the caller. Sessions use library mode, so
HYPREDRV only borrows them and they must outlive the session. Indices passed to
the state-vector and statistics functions are zero-based, as in the C API.

## Scope

The package is ready to be registered from this monorepo subdirectory; a separate
repository is not required. Registering it in Julia's General registry should use
`interfaces/julia` as the package subdirectory and normal Julia semver releases
such as `0.2.0`, not development-version strings.

The current fallback distribution model is source/install-prefix based: users
either build HYPREDRV from this checkout or install HYPREDRV separately and set
`HYPREDRV_PREFIX` or `HYPREDRV_LIBRARY`. `HYPREDRV_DIR` is accepted only as a
compatibility alias. Binary releases can be distributed from this monorepo
through Julia artifacts without moving the package out of this repository.
Release artifacts cover x86_64 and aarch64 Linux with glibc, x86_64 and aarch64
macOS, and x86_64 Windows. Linux and macOS artifacts link to MPItrampoline;
the Windows artifact links to Microsoft MPI. Windows ARM64, Linux musl,
OpenMPI, and custom MPI artifacts are not shipped.
`MPItrampoline_jll` and `MicrosoftMPI_jll` are normal package dependencies.
The module selects and loads the applicable runtime lazily: source-tree and
install-prefix workflows do not need to instantiate the artifact runtime,
while artifact-backed installs preload it before opening `libHYPREDRV_Julia`.

Release maintainers must build and bind all five platform artifacts through
the `Julia Artifacts` workflow before creating the release tag:

1. Run the workflow manually on the release branch with the workflow input
   `update_artifacts_toml=true` and `release_tag` set to the future tag name.
2. Let the workflow commit the populated `interfaces/julia/Artifacts.toml`.
   The workflow pushes with a pull/rebase retry loop; protected branches must
   allow the GitHub Actions bot to push this maintainer-generated commit.
3. Create the tag from that commit.

The tag workflow verifies that `Artifacts.toml` already contains URLs for the
exact tag before uploading release assets. If the manual binding step was skipped
or used the wrong tag name, the `release-assets` job fails intentionally instead
of silently shipping an empty or stale artifact table.

For local maintainer debugging, build the tarball with:

```bash
julia -e 'using Pkg; Pkg.add("BinaryBuilder")'
HYPREDRV_BINARY_GIT_SHA=$(git rev-parse HEAD) \
  julia interfaces/julia/binary/build_tarballs.jl --verbose --deploy=local
```

Local BinaryBuilder runs require a working container runner. If Docker cleanup
fails at a `sudo chown` step, use the GitHub `Julia Artifacts` workflow or run on
a machine with passwordless sudo/unprivileged container support.

After uploading the produced tarball to a GitHub Release, bind it with:

```bash
julia interfaces/julia/binary/bind_artifact.jl \
  /path/to/hypredrive-tarball.tar.gz \
  "https://github.com/hypre-space/hypredrive/releases/download/TAG/TARBALL_NAME"
```

OpenMPI or custom-MPI builds should continue to use source/install-prefix mode
until explicit additional artifact flavors are added.

The package uses process-global MPI state; do not mix multiple independent MPI
owners inside one Julia process.
