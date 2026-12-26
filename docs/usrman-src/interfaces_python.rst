.. Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
   HYPRE Project Developers. See the top-level COPYRIGHT file for details.

   SPDX-License-Identifier: (MIT)

.. _PythonInterface:

Python Interface
================

The Python interface provides thin bindings to the `hypredrive` C library. It accepts solver
options as Python dictionaries, YAML strings, or YAML files. The interface assembles sparse
matrices from compressed sparse row (CSR) data or SciPy CSR matrices. It runs the solve
lifecycle and returns the local solution as a NumPy array.

libHYPREDRV and HYPRE perform the solver operations. The Python layer handles input
normalization, data type checks, YAML conversion, and result extraction.

Prerequisites
-------------

- Python 3.9 or newer (prebuilt wheels target CPython 3.10 through 3.14).
- NumPy.
- Cython 3.0.10 or newer when building from source (required for NumPy 2.x).
- An MPI implementation with compiler wrappers available at build time.
- ``mpi4py`` for distributed solves from Python.
- SciPy when passing ``scipy.sparse.csr_matrix`` objects directly.

Installation
------------

There are three install modes:

- GitHub Actions wheel artifacts for host-only installation with a compatible MPI run time.
- Source installation with an installed or build-tree ``libHYPREDRV``.
- In-tree CMake builds for developers and continuous integration (CI).

Source builds keep Python packaging independent from ordinary C builds while still
linking against libHYPREDRV.

Source install:

.. code-block:: bash

   python -m pip install ./interfaces/python

When run from a full hypredrive checkout, this automatically builds and bundles
the in-tree HYPREDRV/HYPRE libraries. When run from a standalone source
distribution, CMake falls back to finding an installed MPI-enabled
HYPREDRV/HYPRE stack. Binary MPI wheels are published as GitHub Release assets
and are available as Actions artifacts from PR/manual runs; they are not PyPI
or TestPyPI packages.

Against an installed hypredrive:

.. code-block:: bash

   cmake --install build --prefix $HOME/opt/hypredrive
   pip install ./interfaces/python \
     --config-settings=cmake.define.HYPREDRV_PYTHON_BUNDLE_CORE=OFF \
     --config-settings=cmake.define.CMAKE_PREFIX_PATH=$HOME/opt/hypredrive

Use Python source distributions for downstream packages and developer
environments where CMake can find ``HYPREDRV`` and ``HYPRE``. These distributions
require the C library stack.

Against an in-tree development build:

.. code-block:: bash

   cmake -S . -B build -DBUILD_SHARED_LIBS=ON -DHYPREDRV_ENABLE_TESTING=OFF
   cmake --build build --parallel
   pip install -e ./interfaces/python \
     --config-settings=cmake.define.HYPREDRV_DIR=$PWD/build

The top-level CMake build can also build the Python extension directly:

.. code-block:: bash

   cmake -S . -B build -DHYPREDRV_ENABLE_PYTHON=ON
   cmake --build build --target _core hypredrive_python_sources --parallel

Use this mode for developer and CI builds. It requires Python, NumPy, and Cython
during configuration and build. Thus, CMake disables ``HYPREDRV_ENABLE_PYTHON``
by default.

Save the minimal example below as ``minimal.py`` and run it against the in-tree
build from the repository root:

.. code-block:: bash

   PYTHONPATH="$PWD/build/interfaces/python/python" python minimal.py

Wheel artifacts
~~~~~~~~~~~~~~~

The project CI builds Python wheel artifacts for Linux, macOS, and Windows.
These wheels bundle host-only ``libHYPREDRV`` and ``libHYPRE`` inside the Python
package, but they do not bundle an MPI runtime.

Dispatch the Python Wheels workflow manually to test a wheel build.

For a ``release-<version>`` pull request, ``Prepare Release`` builds and stages
both Python wheels and Julia archives on a draft release, refreshes Julia's
artifact bindings, and validates the final candidate. ``Run CI`` keeps its
existing behavior. Tagging and publishing remain manual.

1. Download a wheel artifact from a GitHub Actions ``Python Wheels`` workflow run.

2. Extract the wheel from the zip file.

3. Install the wheel in a virtual environment that has a compatible MPI run time:

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate

   unzip hypredrive-wheels-*.zip -d wheelhouse
   # Select the flavor matching your MPI runtime:
   #   hypredrive-openmpi, hypredrive-mpich, or hypredrive-msmpi (Windows)
   python -m pip install --no-index --find-links=wheelhouse hypredrive-openmpi

CI builds CPython 3.10 through 3.14 wheels for MPICH and OpenMPI on Linux
x86_64/aarch64, MPICH and OpenMPI on macOS x86_64/arm64, and Microsoft MPI on
Windows x86_64. Binary wheel distributions are named after their MPI flavor on
every platform (``hypredrive-mpich``, ``hypredrive-openmpi``, or
``hypredrive-msmpi``) and always import as ``hypredrive``. Use an ``mpich``
wheel with an MPICH-compatible runtime, an ``openmpi`` wheel with an
OpenMPI-compatible runtime, or the Windows ``msmpi`` wheel with the Microsoft
MPI runtime. Windows ARM64 is not included because the Microsoft MPI build used
by the wheel has no ARM64 runtime. The Windows wheel test uses the binary
``mpi4py`` distribution; it does not compile ``mpi4py`` against a different MPI
implementation.

Manually dispatched ``Python Wheels`` workflow runs produce the wheels as
GitHub Actions artifacts (and can optionally stage them on a draft release when
``release_tag`` is supplied). For a ``release-<version>`` pull request,
``Prepare Release`` builds and stages the wheels on the draft GitHub Release.
Pass ``--find-links=wheelhouse`` (with ``--no-index`` when dependencies such as
NumPy are already installed) so pip selects the local wheel for your Python
version instead of querying PyPI, where binary wheels are not published.

Use a source install instead for custom HYPRE builds, GPU support,
BIGINT/MIXEDINT, vendor MPI stacks, or downstream-packager control over shared
libraries.

At runtime, the package records how it was built:

.. code-block:: python

   import hypredrive as hd
   print(hd.BUILD_INFO)

Install optional dependencies through package extras:

.. code-block:: bash

   pip install ./interfaces/python[mpi]
   pip install ./interfaces/python[scipy]
   pip install -e ./interfaces/python[test]

``mpi4py`` is optional for package import and serial solves, but it is the
supported MPI boundary for distributed Python use. HypreDrive accepts
``mpi4py.MPI.Comm`` objects and forwards the underlying communicator to the C
library instead of exposing its own Python MPI wrapper.

Quick start
-----------

Minimal example
~~~~~~~~~~~~~~~

This serial example solves ``A x = b`` for ``A = [[2, -1], [-1, 2]]`` and
``b = [1, 1]``, giving ``x = [1, 1]``.

Install the ``scipy`` extra for this example. ``hd.solve`` manages initialization
and driver cleanup and returns a copy of the solution.

.. code-block:: python

   import numpy as np
   import scipy.sparse as sp
   import hypredrive as hd

   A = sp.csr_matrix([[2.0, -1.0], [-1.0, 2.0]])
   b = np.ones(2)
   options = hd.configure(solver="pcg", preconditioner="amg")
   result = hd.solve(A, b, options=options)
   print(result.x)  # [1. 1.]
   print(result.converged)

``hd.solve`` does not raise when the solver stops before reaching its tolerance; check
``result.converged``. ``SolveResult`` also carries ``final_res_norm``, ``setup_time`` and
``solve_time``.

Reusable driver
~~~~~~~~~~~~~~~

Use ``HypreDrive`` when one process needs to solve multiple related systems and reuse the
driver lifecycle.

.. code-block:: python

   import hypredrive as hd

   with hd.HypreDrive(options="my_config.yaml") as drv:
       for step in range(num_steps):
           drv.set_matrix_from_csr(build_matrix(step))
           drv.set_rhs(build_rhs(step))
           drv.solve()
           x = drv.get_solution()

Both ``HypreDrive`` and ``hd.solve`` accept an ``input_args`` keyword with CLI override
tokens. These tokens override ``options``. For example, use
``input_args=["--solver:pcg:max_iter", "100"]``. The bundled examples accept these tokens
after ``-a`` or ``--args``.

Distributed solve with MPI
~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``mpi4py``, each rank provides its local CSR slab. Row bounds are global and
inclusive. Column indices are global.

.. code-block:: python

   from mpi4py import MPI
   import hypredrive as hd

   comm = MPI.COMM_WORLD
   rank = comm.Get_rank()
   size = comm.Get_size()

   indptr, col_indices, data, rhs, row_start, row_end = build_local_slab(rank, size)

   with hd.HypreDrive(options=opts, comm=comm) as drv:
       drv.set_matrix_from_csr(
           indptr,
           col_indices,
           data,
           row_start=row_start,
           row_end=row_end,
       )
       drv.set_rhs(rhs)
       drv.solve()
       x_local = drv.get_solution()

CSR input details
-----------------

``set_matrix_from_csr`` accepts a SciPy CSR matrix or raw
``(indptr, col_indices, data)`` arrays. Raw arrays require ``row_start`` and
``row_end``. These values define the inclusive global rows that the rank owns.
``indptr`` has the length ``nrows + 1``. Here,
``nrows = row_end - row_start + 1``.

``col_indices`` contains global column indices.
HYPRE copies the data during IJ assembly. Thus, you can release all input buffers after
the call returns.

A SciPy sparse matrix without an explicit row range selects single-rank, full-local
assembly. The interface uses CSR input directly. It first converts other SciPy sparse
formats to CSR. With ``row_start`` and ``row_end``, the matrix is the local rank slab.
Set its row count to ``row_end - row_start + 1``.

The CSR array API does not support empty local row ranges. Each participating
MPI rank owns at least one row.

Configuration input
-------------------

For the ``options`` argument, pass one of these values:

.. list-table::
   :header-rows: 1

   * - Input
     - Behavior
   * - ``dict``
     - Converted to YAML in memory and parsed by hypredrive.
   * - ``str`` containing a newline
     - Treated as a YAML document.
   * - ``str`` or ``pathlib.Path`` naming an existing file
     - The binding loads and parses the file contents.
   * - ``None``
     - Uses the Python binding's minimal default YAML.

The Python interface and CLI accept the same YAML keys and solver options. See
:ref:`InputFileStructure`.

Additional API coverage
-----------------------

Every public ``HYPREDRV_*`` function is reachable from Python. The
``HypreDrive`` methods mirror the C names in snake case: input queries
(``warmup``, ``num_repetitions``, ``num_linear_systems``,
``num_precon_variants``, ``set_precon_variant``, ``set_solver_preset``,
``set_precon_preset``), dofmaps (``set_interleaved_dofmap``,
``set_contiguous_dofmap``, ``read_dofmap``, ``print_dofmap``),
``set_near_null_space``/``set_null_space``, state vectors
(``set_state_vectors``, ``state_vector_values``, ``state_vector_copy``,
``state_vector_update_all``, ``state_vector_apply_correction``), the standalone
preconditioner (``precon_create/setup/apply/destroy``), and leveled statistics
(``annotate_level_begin/end``, ``stats_level_count/entry``, ``print_stats``,
``print_stats_level``). Module-level functions cover global APIs:
``register_solver_preset``, ``register_precon_preset``, ``print_lib_info``,
``print_system_info``, ``print_exit_info``, ``clear_error`` and
``invalid_value_error``.

Raw ``HYPRE_Matrix``/``HYPRE_Vector`` handles (``set_matrix_handle``,
``set_rhs_handle``, ``set_discrete_gradient_handle``, ``get_matrix_handle``,
...) are passed and returned as integer addresses of the underlying
``HYPRE_IJMatrix``/``HYPRE_IJVector`` (``None`` means ``NULL``). The driver runs
in library mode, so supplied handles are borrowed: keep them alive until the
driver is closed. Handles returned by the getters are borrowed from the driver.

Testing
-------

After installing the package in editable mode with test dependencies:

.. code-block:: bash

   pip install -e ./interfaces/python[test]
   python -m pytest interfaces/python/tests/test_solve_serial.py -v

Run MPI tests under an MPI process manager:

.. code-block:: bash

   mpirun -np 2 python -m pytest \
     interfaces/python/tests/test_solve_mpi.py \
     interfaces/python/tests/laplacian/test_example_mpi.py -v

Tests that require the native extension or ``mpi4py`` skip when those optional runtime
components are unavailable.

Current limitations
-------------------

- The Python interface currently targets real-valued solves.
- The binding copies solution data back to host NumPy arrays.
- GPU/device execution is not exposed as a Python-native data path.
- The one-shot API exposes only the solution array and solution norm.
- Distributed Python solves require ``mpi4py`` and use ``Comm.py2f()`` plus the
  C-side ``MPI_Comm_f2c`` bridge.
- Python examples are in ``interfaces/python/examples``. ``laplacian/laplacian.py`` is the
  MPI-capable 3D example. It reports the global L2 norm of the true residual
  by exchanging the off-rank solution entries that its local rows reference.
  ``laplacian/laplacian2d_seq.py`` is the serial 2D example.
  ``darcy/darcy_mixed.py`` solves the mixed Darcy system. Pass ``--output`` to
  reconstruct cell-centered flux and write a VTI file or a parallel PVTI collection.
