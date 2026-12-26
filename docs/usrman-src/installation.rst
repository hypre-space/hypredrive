.. Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
   HYPRE Project Developers. See the top-level COPYRIGHT file for details.

   SPDX-License-Identifier: (MIT)

.. _Installation:

Installation
============

CMake is the recommended build system for `hypredrive`. It finds dependencies and
configures optional features through one interface. Autotools is also available when an
environment cannot use CMake. See :ref:`AutotoolsInstall`.

Prerequisites
-------------

- `CMake <https://cmake.org/>`_ 3.23 or newer.
- An MPI implementation and an MPI-enabled build of
  `hypre <https://github.com/hypre-space/hypre>`_ 2.20.0 or newer. CMake can also
  fetch and build HYPRE against the selected MPI implementation.

Windows builds support MSVC, clang-cl, and MinGW-w64 with Microsoft MPI. Install
the Microsoft MPI SDK and runtime, CMake, and the chosen compiler toolchain.
MSVC and clang-cl builds use Visual Studio 2022; MinGW-w64 builds use Ninja.
The 64-bit Microsoft MPI import library must be visible to CMake. CI validates
all three toolchains on native Windows runners. The Windows Julia artifact is a
separate packaging path; see :ref:`Interfaces_Julia`.

.. _CMakeInstall:

Installing with CMake (Recommended)
-------------------------------------

**Step 1: Download the source**

.. code-block:: bash

    $ git clone https://github.com/hypre-space/hypredrive.git
    $ cd hypredrive

Or, to download without full git history:

.. code-block:: bash

    $ wget https://github.com/hypre-space/hypredrive/archive/refs/heads/master.zip
    $ unzip master.zip && rm master.zip
    $ mv hypredrive-master hypredrive
    $ cd hypredrive

**Step 2: Configure**

Choose one of the following options depending on how HYPRE is available:

**Option A — Existing HYPRE installation through** ``find_package``

.. code-block:: bash

    $ cmake -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX=${HYPREDRIVE_INSTALL_DIR} \
            -DHYPRE_ROOT=${HYPRE_INSTALL_DIR} \
            -B build -S .

**Option B — Custom HYPRE paths, such as an Autotools build**

.. code-block:: bash

    $ cmake -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX=${HYPREDRIVE_INSTALL_DIR} \
            -DHYPRE_INCLUDE_DIRS=${HYPRE_INSTALL_DIR}/include \
            -DHYPRE_LIBRARIES=${HYPRE_INSTALL_DIR}/lib/libHYPRE.so \
            -B build -S .

Use ``HYPRE_LIBRARY`` instead of ``HYPRE_LIBRARIES`` for one library file.

**Option C — Automatic HYPRE build (no HYPRE required)**

.. code-block:: bash

    $ cmake -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX=${HYPREDRIVE_INSTALL_DIR} \
            -B build -S .

This fetches HYPRE ``master`` by default. ``master`` moves, so two configures of the
same hypredrive commit can build different HYPRE sources; the configure output prints
the commit it fetched (``HYPRE fetched from 'master' at commit ...``), and passing that
commit as ``HYPRE_VERSION`` rebuilds the same sources. To pin a specific HYPRE revision:

.. code-block:: bash

    $ cmake -DCMAKE_BUILD_TYPE=Release \
            -DHYPRE_VERSION=v3.2.0 \
            -DCMAKE_INSTALL_PREFIX=${HYPREDRIVE_INSTALL_DIR} \
            -B build -S .

.. note::

   Pinning a tagged release disables the MGR options that exist only on the
   HYPRE development stream — ``matched_q``, ``matched_f_backsolve``,
   ``interp_sweeps``, and ``injection_upcycle``. Those require the default
   ``HYPRE_VERSION=master``; configuring them against a tagged release is
   rejected with an ``ERROR_INVALID_PRECON`` message naming the missing
   capability.

**Step 3: Build and install**

.. code-block:: bash

    $ cmake --build build --parallel
    $ cmake --install build

**Step 4 (optional): Download example datasets**

.. code-block:: bash

    $ cmake --build build --target data

This fetches datasets from Zenodo needed for the :ref:`DriverExamples`. With
``HYPREDRV_ENABLE_DATA=ON`` (implied by testing) it is also part of the default build,
but no executable depends on it, so building only ``hypredrive-cli`` or the library never
downloads. When a download fails, for example offline, the build warns and goes on, and
the tests that need that dataset report Skipped; build the ``data`` target again once
the network is available, or configure with ``-DHYPREDRV_DATASETS=`` to select no
datasets.

CMake options reference
~~~~~~~~~~~~~~~~~~~~~~~

*Core options*

- ``-DCMAKE_BUILD_TYPE=<type>`` — ``Release`` (default), ``Debug``, ``RelWithDebInfo``, or ``MinSizeRel``.
- ``-DCMAKE_INSTALL_PREFIX=<path>`` — Installation prefix.
- ``-DBUILD_SHARED_LIBS=ON`` — Build shared libraries. Default: ``OFF``.

*HYPRE discovery*

- ``-DHYPRE_ROOT=<path>`` — Root of a CMake-configured HYPRE installation.
- ``-DHYPRE_INCLUDE_DIRS=<path>`` — HYPRE include directory (non-CMake installs).
- ``-DHYPRE_LIBRARIES=<path>`` / ``-DHYPRE_LIBRARY=<path>`` — HYPRE library path.
- ``-DHYPRE_VERSION=<version>`` — HYPRE revision to fetch when building automatically. Default: ``master``.

*Feature options*

- ``-DHYPREDRV_ENABLE_EIGSPEC=ON`` — Eigenspectrum support (requires LAPACK). Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_EXPERIMENTAL=ON`` — Enable experimental features. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_TESTING=ON`` — CTest-based unit and integration tests. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_ALL_TESTS=ON`` — Force tests that are normally disabled for a
  particular configuration. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_COVERAGE=ON`` — Coverage instrumentation. This option also enables testing, examples, and data. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_ANALYSIS=ON`` — Sanitizers and optional ``clang-tidy`` / ``cppcheck`` targets. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_DATA=ON`` — Dataset download targets (implied by testing). Default: ``OFF``.
- ``-DHYPREDRV_DATA_REQUIRED=ON`` — Fail the build when a dataset cannot be downloaded. Default: ``ON`` when the ``CI`` environment variable is set at configure time, ``OFF`` otherwise.
- ``-DHYPREDRV_ENABLE_DOCS=ON`` — Documentation targets (``docs``, ``sphinx-doc``, ``sphinx-latexpdf``). Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_EXAMPLES=ON`` — Standalone example programs under ``examples/src``. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_EXAMPLE_OMP=ON`` — OpenMP parallel assembly in the example drivers.  Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_HWLOC=ON`` — hwloc-based topology reporting. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_CALIPER=ON`` — Caliper instrumentation. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_COMPRESSION=ON`` — Lossless compression backends and the ``hypredrive-lsseq`` utility. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_FUZZING=ON`` — Fuzzing harnesses and replay tests. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_CUDA=ON`` — Enable CUDA in HYPRE and bundled dependencies that support it. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_HIP=ON`` — Enable HIP in HYPRE and bundled dependencies that support it. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_SYCL=ON`` — Enable SYCL in HYPRE and bundled dependencies that support it. Default: ``OFF``.
- ``-DHYPREDRV_SYCL_DEVICE_CODE_SPLIT=<per_source|per_kernel>`` — Select the SYCL
  device-code split mode for an automatic HYPRE build. Default: ``per_source``.
- ``-DHYPREDRV_SYCL_DEVICE_SELECTOR=<selector>`` — Set ``ONEAPI_DEVICE_SELECTOR`` for
  SYCL CTest and smoke tests. Default: empty.
- ``-DHYPREDRV_ENABLE_DSUPERLU=ON`` — Enable the independent adapter with an installed SuperLU_DIST.
- ``-DHYPREDRV_BUILD_DSUPERLU=ON`` — Build SuperLU_DIST and enable the adapter.
- ``-DHYPREDRV_ENABLE_MUMPS=ON`` — Enable the direct solver with an installed MUMPS.
- ``-DHYPREDRV_BUILD_MUMPS=ON`` — Build pinned MUMPS 5.9.2 and enable the adapter.
- ``-DHYPREDRV_ENABLE_CPP=ON`` — Build the C++ interface. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_RUST=ON`` — Build the Rust interface. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_FORTRAN=ON`` — Build the Fortran interface. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_PYTHON=ON`` — Build the Python extension as part of the top-level CMake build. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_MATLAB=ON`` — Build the MATLAB/Octave MEX interface. Default: ``OFF``.
- ``-DHYPREDRV_ENABLE_JULIA=ON`` — Build the Julia interface. Default: ``OFF``.
- ``-DHYPRE_ENABLE_MIXED_PRECISION=ON`` — HYPRE runtime mixed-precision support (automatic HYPRE build). Required, together with HYPRE 3.2.0 or newer, to run a preconditioner at a ``precision`` other than the linear system's. Default: ``OFF``.

*Option interactions*

- ``HYPREDRV_ENABLE_TESTING=ON`` implies ``HYPREDRV_ENABLE_DATA=ON``.
- ``HYPREDRV_ENABLE_COVERAGE=ON`` implies testing, examples, and data.
- Coverage instrumentation and sanitizer analysis are mutually exclusive; when coverage is
  enabled, sanitizer instrumentation is disabled.
- The ``check`` smoke-test target is always available regardless of ``HYPREDRV_ENABLE_TESTING``.

*Accelerator builds*

The HYPREDRV accelerator options select one backend for the complete bundled
dependency stack. They enable the corresponding ``HYPRE_ENABLE_*`` option and
are propagated by HYPRE to nested dependencies such as Umpire. When
SuperLU_DIST is built with ``HYPREDRV_BUILD_DSUPERLU=ON``, CUDA also
enables ``TPL_ENABLE_CUDALIB`` and HIP enables ``TPL_ENABLE_HIPLIB``.
SuperLU_DIST 9.2.1 has no SYCL backend, so a SYCL-enabled HYPRE build uses its
CPU implementation. When MUMPS is built with ``HYPREDRV_BUILD_MUMPS=ON``, CUDA
also enables its cuBLAS GPU layer (``MUMPS_gpu``). MUMPS reaches AMD GPUs only
through XKBlas, which the bundled build does not provide, so HIP and SYCL builds
use its CPU implementation. CUDA, HIP, and SYCL are mutually exclusive.

Examples:

.. code-block:: bash

    # CUDA
    $ cmake -DCMAKE_BUILD_TYPE=Release \
            -DHYPREDRV_ENABLE_CUDA=ON \
            -DCMAKE_CUDA_ARCHITECTURES=80 \
            -B build -S .

.. code-block:: bash

    # HIP / ROCm
    $ cmake -DCMAKE_BUILD_TYPE=Release \
            -DHYPREDRV_ENABLE_HIP=ON \
            -DROCM_PATH=/opt/rocm \
            -DCMAKE_HIP_ARCHITECTURES=gfx90a \
            -B build -S .

.. code-block:: bash

    # SYCL / oneAPI
    $ cmake -DCMAKE_BUILD_TYPE=Release \
            -DHYPREDRV_ENABLE_SYCL=ON \
            -DHYPRE_SYCL_TARGET=spir64_gen \
            -B build -S .

Low-level ``HYPRE_ENABLE_*``, ``*_ROOT``, ``*_DIR``, and standard
``CMAKE_*`` variables are still forwarded to an automatic HYPRE build.

Auto-fetched CUDA and HIP builds also enable ``HYPRE_BUILD_UMPIRE`` by
default unless ``umpire_ROOT`` or ``umpire_DIR`` points to an external Umpire
installation. An explicit ``HYPRE_BUILD_UMPIRE`` setting is always preserved.
An explicit ``-DHYPRE_ENABLE_UMPIRE=OFF`` suppresses the automatic
bundled-Umpire default. When Umpire is built automatically, Umpire and its
bundled CAMP/fmt libraries are forced static by default; an explicit
``-DBUILD_SHARED_LIBS=ON`` requests shared libraries for the complete bundled
dependency stack.

The auto-fetched HYPRE test drivers remain disabled by default. Set
``-DHYPRE_BUILD_TESTS=ON`` to add native drivers such as ``struct`` to the
same HYPREDRV build tree; an explicit setting is preserved.

.. note::

   Release 0.4.0 retains known CUDA and SYCL runtime limitations in selected
   Schwarz, MGR, mixed-elasticity, and distributed cases. The affected tests are
   listed in ``cmake/HYPREDRV_GPUKnownFailures.cmake`` and are disabled only for
   the matching GPU backend; CPU coverage remains enabled. Use
   ``-DHYPREDRV_ENABLE_ALL_TESTS=ON`` to include these cases when diagnosing a
   GPU configuration. A default GPU test pass therefore covers the enabled
   configurations, not every solver/backend combination.

With HYPRE 2.31.0 or newer, HYPREDRV configures HYPRE's GPU-aware MPI mode
during initialization. The mode is enabled when any of ``MV2_USE_CUDA``,
``MV2_USE_HIP``, ``MPIR_CVAR_ENABLE_GPU``, or
``MPICH_GPU_SUPPORT_ENABLED`` is set exactly to ``1``. Otherwise, HYPREDRV
explicitly disables GPU-aware MPI. Set ``HYPREDRV_LOG_LEVEL`` to a nonzero
value to log the selected mode.

*Caliper (optional performance profiling)*

- ``-DCALIPER_VERSION=<version>`` — Caliper revision to fetch. Default: ``master``.
- ``CALIPER_DIR`` / ``CALIPER_ROOT`` — Search hints for an existing Caliper installation.

Caliper automatic retrieval does not support the Ninja generator. Use the
default Makefile generator or an existing Caliper installation.

*Distributed direct solvers*

- ``-DHYPREDRV_ENABLE_DSUPERLU=ON`` locates an installed SuperLU_DIST. The
  adapter needs 8.2.0 or newer, and 9.0.0 or newer for a library with GPU
  support. Use ``DSUPERLU_ROOT``, ``DSUPERLU_DIR``, or ``SUPERLU_DIST_ROOT``
  as search hints, or pass ``TPL_DSUPERLU_INCLUDE_DIRS`` and
  ``TPL_DSUPERLU_LIBRARIES``.
- ``-DHYPREDRV_BUILD_DSUPERLU=ON`` builds the pinned SuperLU_DIST (v9.2.1,
  overridable with ``SUPERLU_DIST_VERSION`` to 9.0.0 or newer) and enables the
  hypredrive adapter. For an automatic hypre build it also turns hypre's own
  integration on, unless ``-DHYPRE_ENABLE_DSUPERLU=OFF`` is supplied.
- ``-DHYPRE_ENABLE_DSUPERLU=ON`` on its own enables only hypre's SuperLU_DIST
  integration, such as the MGR ``spdirect`` solver, without the hypredrive
  adapter. It uses an installed SuperLU_DIST when found and builds the pinned
  release otherwise. This lower-level option is retained for compatibility.
- ``-DHYPREDRV_ENABLE_MUMPS=ON`` locates an installed MUMPS. Search hints are
  ``MUMPS_ROOT`` and ``MUMPS_DIR``. Without package metadata, as after the
  upstream Make build, the search assembles the link line of a parallel MUMPS
  with its bundled PORD ordering. Static libraries then need the Fortran
  compiler that built MUMPS, for the MPI Fortran and runtime libraries: the
  Fortran wrapper of the MPI in use, unless ``CMAKE_Fortran_COMPILER`` is set.
  A ScaLAPACK that the link requires is searched under ``MUMPS_ROOT`` and
  ``SCALAPACK_ROOT``. For other orderings, use ``HYPREDRV_MUMPS_INCLUDE_DIR``
  and ``MUMPS_LIBRARIES`` with the complete ordering, BLAS/LAPACK, MPI, and
  Fortran runtime link dependencies.
- ``-DHYPREDRV_BUILD_MUMPS=ON`` requires CMake 3.26 or later and a compatible
  MPI Fortran compiler. It builds MUMPS 5.9.2 with a pinned CMake wrapper.
  The default profile requires an installed ScaLAPACK.
  ``-DHYPREDRV_MUMPS_SCALAPACK=OFF`` selects the no-ScaLAPACK profile.

Each build option enables its adapter only while it is on. Turning it off in an
existing build tree disables the adapter again, unless the matching
``HYPREDRV_ENABLE_`` option is also set. In that case the next configure
searches for an installed library, using the search hints above.

The installed hypredrive library and executables record the directories of
external shared direct solver libraries in their run path, so the loader finds
those libraries without ``LD_LIBRARY_PATH``.

Both independent adapters are optional and disabled by default. Use the same
MPI implementation for hypre, hypredrive, and the direct solver libraries.
Autotools builds provide the disabled adapters and require no direct solver
dependencies. Use CMake to enable either adapter.

*Compression backends*

``HYPREDRV_ENABLE_COMPRESSION=ON`` probes for zlib, zstd, lz4, and blosc. CMake
enables each available backend during configuration.

*Python interface*

The Python package lives under ``interfaces/python``. The standard package workflow is
``pip install ./interfaces/python`` against either an installed hypredrive or an in-tree
development build. The top-level CMake option ``HYPREDRV_ENABLE_PYTHON=ON`` is also
available for developer and CI builds that want the native Python extension built with
the C library. See :ref:`PythonInterface` for full installation and usage details.

Verifying the Installation
--------------------------

Run the smoke test:

.. code-block:: bash

    $ cmake --build build --target check

For the full CTest-based suite (requires ``-DHYPREDRV_ENABLE_TESTING=ON``):

.. code-block:: bash

    $ ctest --test-dir build --output-on-failure

The ``check`` target runs the ``examples/ex1.yml`` smoke solve when the
``data/ps3d10pt7`` dataset is present. If the dataset is absent or empty, the target
prints a skip message and explains how to fetch it; it does not run a solve.

Troubleshooting
---------------

If you encounter any issues, open a `GitHub issue
<https://github.com/hypre-space/hypredrive/issues>`_ and include the output from ``cmake``
and ``cmake --build``.

.. _AutotoolsInstall:

Autotools (Alternative)
------------------------

.. note::
   Autotools supports environments without CMake. CMake is the standard build path
   for all other environments.

*Prerequisites*

In addition to HYPRE, the following GNU tools are required:

- `m4 <https://www.gnu.org/software/m4/>`_ 1.4.6+
- `Autoconf <https://www.gnu.org/software/autoconf/>`_ 2.69+
- `Automake <https://www.gnu.org/software/automake/>`_ 1.11.3+
- `libtool <https://www.gnu.org/software/libtool/>`_ 2.4.2+

Linux systems usually include these tools. On macOS, Homebrew and MacPorts install GNU
libtool as ``glibtool`` to prevent a conflict with the native ``libtool`` binary.

*Build steps*

1. Download the source (same as CMake step 1).

2. Generate the configure script:

   .. code-block:: bash

       $ cd hypredrive
       $ autoreconf -i

3. Configure:

   .. code-block:: bash

       $ ./configure --prefix=${HYPREDRIVE_INSTALL_DIR} \
                     --with-hypre-dir=${HYPRE_INSTALL_DIR}

   If you do not use ``--with-hypre-dir``, provide both:

   - ``--with-hypre-include=${HYPRE_INCLUDE_DIR}``
   - ``--with-hypre-lib=${HYPRE_LIBRARY_DIR}``

   Common options:

   - ``--with-cuda`` / ``--with-cuda-home=${CUDA_HOME}`` — Enable CUDA.
   - ``--with-hip`` / ``--with-rocm-path=${ROCM_PATH}`` — Enable HIP.
   - ``--enable-doxygen`` — Enable Doxygen generation. Default: ``no``.

   ``--with-cuda`` and ``--with-hip`` are mutually exclusive.

4. Build and install:

   .. code-block:: bash

       $ make -j
       $ make install

5. Verify:

   .. code-block:: bash

       $ make check
