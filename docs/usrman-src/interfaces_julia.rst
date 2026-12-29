.. Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
   HYPRE Project Developers. See the top-level COPYRIGHT file for details.

   SPDX-License-Identifier: (MIT)

.. _Interfaces_Julia:

Julia Interface
===============

The Julia interface is an in-tree package under ``interfaces/julia``. It supports source
trees and installation prefixes. A separate Julia package repository is not required.
The interface requires Julia 1.9 or newer. The package and module use the Julia name
``HypreDrive``.

Build
-----

Enable the interface with CMake:

.. code-block:: bash

   cmake -S . -B build-julia \
     -DHYPREDRV_ENABLE_JULIA=ON \
     -DHYPREDRV_ENABLE_TESTING=ON
   cmake --build build-julia --target julia-test --parallel

To validate that an installed HYPREDRV tree exports a usable Julia bridge target:

.. code-block:: bash

   cmake --build build-julia --target julia-install-consumer-test --parallel

The CMake build creates a small ``libHYPREDRV_Julia`` bridge library. The bridge hides
HYPRE application binary interface (ABI) details from Julia. These details include the
``HYPRE_BigInt`` width and real precision. Julia loads this bridge with ``Libdl``. Thus,
CMake always builds the bridge as a shared library.

External static HYPRE archives require
``-fPIC``. Automatically retrieved HYPRE builds use position-independent code.

CMake installs the bridge under ``lib/julia``. Thus, language-specific shared libraries
do not add files to the top-level library directory. Its install RPATH includes that
directory and the parent ``lib`` directory so it can find ``libHYPREDRV`` from the
same prefix without ``LD_LIBRARY_PATH``.

CMake prints the Julia executable it found. If Julia is not found, the ``julia-test``
target fails with a clear message when run.

Use from Julia
--------------

Develop the in-tree package:

.. code-block:: julia

   import Pkg
   Pkg.develop(path="interfaces/julia")

From outside the repository root, Julia's subdirectory package support can install
the package sources directly:

.. code-block:: julia

   import Pkg
   Pkg.add(Pkg.PackageSpec(url="https://github.com/hypre-space/hypredrive.git",
                           subdir="interfaces/julia"))

This installs the Julia sources only. Until a binary artifact/JLL is published, users
still need a compatible HYPREDRV build or install prefix.

Point the package at the CMake-built bridge library:

.. code-block:: bash

   export HYPREDRV_LIBRARY=$PWD/build-julia/interfaces/julia/lib/libHYPREDRV_Julia.so

On macOS, use the ``.dylib`` extension instead of ``.so``.

After you install hypredrive, you can set ``HYPREDRV_DIR`` instead:

.. code-block:: bash

   export HYPREDRV_DIR=/path/to/hypredrive/install

For Julia, ``HYPREDRV_DIR`` identifies the HYPREDRV installation prefix. It does not
identify the CMake package directory that contains ``HYPREDRVConfig.cmake``. The package
searches ``lib/julia``, ``lib``, ``lib64/julia``, and ``lib64`` below that prefix.

Without these environment variables, the package first searches ``Artifacts.toml`` for
``hypredrive_mpi_trampoline``. It then searches the source tree and calls
``Libdl.find_library``. The artifact contains the HYPREDRV Julia bridge and its
platform MPI linkage. Linux and macOS use ``MPItrampoline_jll``; Windows uses
``MicrosoftMPI_jll``.

Minimal example
---------------

This serial example solves ``A x = b`` for ``A = [[2, -1], [-1, 2]]`` and
``b = [1, 1]``, giving ``x = [1, 1]``.

.. code-block:: julia

   using HypreDrive
   using SparseArrays

   A = sparse([2.0 -1.0; -1.0 2.0])
   b = ones(2)
   x, info = hypredrive_solve(A, b)
   println(x)  # [1.0, 1.0]
   println(info.converged)

Use Julia keyword arguments to construct options instead of hand-written YAML:

.. code-block:: julia

   opts = hypredrive_options(
       solver=:pcg,
       preconditioner=:amg,
       pcg=(max_iter=200, relative_tol=1.0e-10),
       amg=(print_level=0,),
   )

   x, info = hypredrive_solve(A, b; options=opts)

The generic aliases ``solve``, ``solve_mpi``, ``initialize``, and ``shutdown`` remain
available for qualified calls such as ``HypreDrive.solve(...)``. The package does
not export them.

MPI
---

The package also supports MPI execution through ``hypredrive_solve_mpi``:

.. code-block:: bash

   mpiexec -n 2 julia --project=interfaces/julia interfaces/julia/test/mpi.jl

``hypredrive_solve_mpi(A, b)`` creates the HYPREDRV driver on ``MPI_COMM_WORLD``,
partitions the rows of the global Julia sparse matrix across ranks, and returns each
rank's local solution segment. This convenience API is useful for correctness tests and
integration work.

The explicit MPI helper names ``hypredrive_mpi_world_rank``,
``hypredrive_mpi_world_size``, and ``hypredrive_mpi_world_sum`` operate on
``MPI_COMM_WORLD``. The older qualified aliases remain available but are not exported.

``Pkg.test()`` runs only the serial package tests. CMake and CTest run the MPI
test because it requires ``mpiexec``.

Standalone Laplacian example
----------------------------

The standalone example follows the C Laplacian driver's command-line shape and assembles
only the local CSR slab on each rank:

.. code-block:: bash

   mpiexec -n 2 julia --project=interfaces/julia \
     interfaces/julia/examples/laplacian.jl \
     -n 12 12 12 -P 2 1 1 -s 7 -ns 2

Use ``-i options.yml`` to provide a hypredrive YAML solver configuration. Without
``-i``, the example uses quiet PCG+AMG defaults. The ``-P`` topology controls the 3D
block partition used to assemble local matrix rows. Select a 7-, 19-, or 27-point
stencil with ``-s``. The prescribed value is one on the y = 0 face and zero
on the remaining boundary nodes. Interior rows include the prescribed values
in their right-hand sides so the matrix stays symmetric for PCG.

Standalone Darcy example
------------------------

The standalone Darcy example follows the C mixed RT0/P0 Darcy driver and uses
the Julia MPI CSR interface with a field dofmap for MGR:

.. code-block:: bash

   mpiexec -n 2 julia --project=interfaces/julia \
     interfaces/julia/examples/darcy.jl \
     -n 4 3 1 -P 1 2 1 -g y -v 1

For constant permeability, the example reports the relative pressure L2 error
against the analytic pressure-drop solution. It also accepts heterogeneous
SPE10-style permeability files and VTK output:

.. code-block:: bash

   mpiexec -n 2 julia --project=interfaces/julia \
     interfaces/julia/examples/darcy.jl \
     -n 8 8 4 -P 1 1 2 \
     --K-file data/spe10_case2a/spe_perm.dat \
     --K-file-grid 60 220 85 \
     --K-file-k-order top-down \
     -g y -v 1 \
     --output darcy_spe10_julia.vti

Use ``-i options.yml`` to provide a solver configuration. Alternatively, put
`hypredrive` command-line overrides after ``-a`` or ``--args``. For example, use
``-a --solver:gmres:max_iter 100``. The ``laplacian.jl`` and ``laplacian1d.jl``
examples accept the same overrides. The ``-P`` topology controls the Cartesian MPI
rank grid. Set the product of its entries to the MPI size.

Extended API
------------

``HypreDriveSession`` wraps the remaining public ``HYPREDRV_`` C API. Functions
that take a session are listed below by area; opaque HYPRE handles are passed as
``Ptr{Cvoid}`` and remain owned by the caller (sessions use library mode, so
they must outlive the session). Indices are zero-based.

.. list-table::
   :header-rows: 1

   * - Area
     - Functions
   * - Library info and errors (no session)
     - ``print_lib_info``, ``print_system_info``, ``print_exit_info``,
       ``hypredrive_error_clear``
   * - Presets (no session)
     - ``register_solver_preset``, ``register_precon_preset``
   * - Options
     - ``set_object_name!``, ``input_warmup``, ``input_num_repetitions``,
       ``input_num_linear_systems``, ``input_num_precon_variants``,
       ``set_precon_variant!``, ``set_precon_preset!``, ``set_solver_preset!``
   * - Linear system
     - ``linear_system_build!``, ``linear_system_read_matrix!``,
       ``print_linear_system``, ``compute_eigenspectrum!``
   * - Dofmaps and null spaces
     - ``set_interleaved_dofmap!``, ``set_contiguous_dofmap!``, ``read_dofmap!``,
       ``print_dofmap``, ``set_near_null_space!``, ``set_null_space!``
   * - Data access
     - ``get_solution_values``, ``get_solution_length``, ``get_rhs_values``,
       ``get_matrix_handle``, ``get_rhs_handle``, ``get_solution_handle``
   * - Opaque handles
     - ``set_matrix_handle!``, ``set_prec_matrix_handle!``,
       ``set_discrete_gradient_handle!``, ``set_discrete_curl_handle!``,
       ``set_coordinates_handles!``, ``set_coarse_schur_handle!``,
       ``set_pcd_operators_handles!``,
       ``set_rhs_handle!``, ``set_solution_handle!``,
       ``set_reference_solution_handle!``
   * - State vectors
     - ``set_state_vectors!``, ``get_state_vector_values``, ``copy_state_vector!``,
       ``update_state_vectors!``, ``apply_state_correction!``
   * - Preconditioner
     - ``precon_create!``, ``precon_setup!``, ``precon_apply!``, ``precon_destroy!``
   * - Statistics
     - ``print_stats``, ``print_stats_level``, ``stats_level_count``,
       ``stats_level_entry``, ``annotate_level_begin``, ``annotate_level_end``

Scope
-----

The interface uses ``MPI_COMM_SELF`` for serial solves and ``MPI_COMM_WORLD`` for MPI
solves. It supports real-valued, double-precision HYPRE builds. The interface rejects
complex, single-precision, and long-double builds at run time. One Julia process cannot
safely contain multiple independent owners of the process-wide MPI state.

Release maintainers can register the package in Julia's General registry from
``interfaces/julia``. Use a normal Julia semantic version such as ``0.2.0`` for a
registry release. Do not use a development version string. The fallback distribution
model uses a source tree or installation prefix. Users build HYPREDRV from this
checkout or install HYPREDRV separately and set
``HYPREDRV_DIR`` or ``HYPREDRV_LIBRARY``.

Julia artifacts permit binary releases from this repository. The release artifact
set contains x86_64 and aarch64 Linux glibc, x86_64 and aarch64 macOS, and x86_64
Windows archives. The Linux and macOS builds use MPItrampoline; the Windows build
uses Microsoft MPI.
The ``hypredrive_mpi_trampoline`` entry in ``interfaces/julia/Artifacts.toml``
identifies these platform-specific archives.

Release maintainers run the ``Julia Artifacts`` workflow on the release branch. Enable
``update_artifacts_toml`` and set ``release_tag`` to the new tag. Create the tag from the
resulting commit. Before publication, the tag workflow verifies the applicable URLs in
``Artifacts.toml``. The Julia interface ``binary`` tools contain the release recipe.

Local BinaryBuilder runs require a working container runner. If Docker cleanup fails at
``sudo chown``, use the GitHub workflow. A machine with passwordless ``sudo`` or
unprivileged container support is another option.

The project does not currently ship artifacts for other architectures or MPI
implementations. This includes Windows ARM64, Linux musl, OpenMPI, and custom MPI.
Users on these systems build from source or use an installation prefix.
``MPItrampoline_jll`` and ``MicrosoftMPI_jll`` are normal dependencies; the
loader selects the applicable runtime on each supported platform and preloads it
without extension activation.
