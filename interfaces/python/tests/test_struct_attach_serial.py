"""Attach a hypre Struct system to the Python driver (``linear_system.interface: struct``).

The driver wraps no Struct/SStruct constructors, so the test builds a 2D Laplacian
with ``ctypes`` against the HYPRE shared library that the extension module already
loaded, and attaches the raw handles. It covers the attach (which has no IJ row
range), the solve, and the rejection of the IJ-only array methods.

The test is skipped when the loaded HYPRE library cannot be located (non-Linux
platforms, HYPRE linked statically or bundled with hidden symbols), when ``mpi4py``
is missing, or when ``HYPRE_Int`` may not be 32 bits wide. HYPRE is switched to host
memory and execution for the duration of each test, because the objects are filled
from host arrays.
"""

from __future__ import annotations

import ctypes
import re

import numpy as np
import pytest

pytest.importorskip("hypredrive.driver")
import hypredrive as hd
from hypredrive import _core

MPI = pytest.importorskip("mpi4py.MPI")

N = 16


def _loaded_hypre_library() -> ctypes.CDLL:
    """Open the libHYPRE that this process already mapped (Linux only)."""
    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            paths = re.findall(r"\s(/\S*libHYPRE\S*\.so\S*)", maps.read())
    except OSError:
        pytest.skip("cannot inspect the loaded libraries (no /proc/self/maps)")
    if not paths:
        pytest.skip("no shared libHYPRE is loaded by the extension module")
    lib = ctypes.CDLL(paths[0])
    if not hasattr(lib, "HYPRE_StructGridCreate"):
        pytest.skip("the loaded HYPRE does not export the Struct interface")
    return lib


class _StructSystem:
    """A 5-point Laplacian on an N x N Struct grid with a constant right-hand side."""

    def __init__(self) -> None:
        if _core._hypre_bigint_size() != 4:
            pytest.skip("test assumes a 32-bit HYPRE_Int (non-bigint, non-mixedint build)")
        self.lib = _loaded_hypre_library()
        hd.initialize()
        if not hasattr(MPI, "_handleof") or not hasattr(MPI, "_sizeof"):
            pytest.skip("mpi4py is too old to expose the C communicator handle")
        self.saved_location = ctypes.c_int(-1)
        self.saved_policy = ctypes.c_int(-1)
        self._ok(self.lib.HYPRE_GetMemoryLocation(ctypes.byref(self.saved_location)))
        self._ok(self.lib.HYPRE_GetExecutionPolicy(ctypes.byref(self.saved_policy)))
        self._ok(self.lib.HYPRE_SetMemoryLocation(0))  # HYPRE_MEMORY_HOST
        self._ok(self.lib.HYPRE_SetExecutionPolicy(0))  # HYPRE_EXEC_HOST
        comm_t = ctypes.c_int if MPI._sizeof(MPI.Comm) == 4 else ctypes.c_void_p
        self.comm = comm_t(MPI._handleof(MPI.COMM_SELF))
        self.lo = (ctypes.c_int * 2)(0, 0)
        self.up = (ctypes.c_int * 2)(N - 1, N - 1)

        self.grid = ctypes.c_void_p()
        self._ok(self.lib.HYPRE_StructGridCreate(self.comm, 2, ctypes.byref(self.grid)))
        self._ok(self.lib.HYPRE_StructGridSetExtents(self.grid, self.lo, self.up))
        self._ok(self.lib.HYPRE_StructGridAssemble(self.grid))

        self.stencil = ctypes.c_void_p()
        self._ok(self.lib.HYPRE_StructStencilCreate(2, 5, ctypes.byref(self.stencil)))
        for i, off in enumerate([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]):
            self._ok(self.lib.HYPRE_StructStencilSetElement(
                self.stencil, i, (ctypes.c_int * 2)(*off)))

        self.A = ctypes.c_void_p()
        self._ok(self.lib.HYPRE_StructMatrixCreate(
            self.comm, self.grid, self.stencil, ctypes.byref(self.A)))
        self._ok(self.lib.HYPRE_StructMatrixInitialize(self.A))
        coefs = np.tile(np.array([4.0, -1.0, -1.0, -1.0, -1.0]), N * N)
        entries = (ctypes.c_int * 5)(0, 1, 2, 3, 4)
        self._ok(self.lib.HYPRE_StructMatrixSetBoxValues(
            self.A, self.lo, self.up, 5, entries,
            coefs.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
        self._ok(self.lib.HYPRE_StructMatrixAssemble(self.A))

        self.b = self._vector(1.0)
        self.x = self._vector(0.0)

    def _ok(self, code: int) -> None:
        assert code == 0, f"hypre call failed with code {code}"

    def _vector(self, value: float) -> ctypes.c_void_p:
        vec = ctypes.c_void_p()
        self._ok(self.lib.HYPRE_StructVectorCreate(self.comm, self.grid, ctypes.byref(vec)))
        self._ok(self.lib.HYPRE_StructVectorInitialize(vec))
        values = np.full(N * N, value)
        self._ok(self.lib.HYPRE_StructVectorSetBoxValues(
            vec, self.lo, self.up, values.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
        self._ok(self.lib.HYPRE_StructVectorAssemble(vec))
        return vec

    def destroy(self) -> None:
        for name, handle in (("Matrix", self.A), ("Vector", self.b), ("Vector", self.x)):
            getattr(self.lib, f"HYPRE_Struct{name}Destroy")(handle)
        self.lib.HYPRE_StructStencilDestroy(self.stencil)
        self.lib.HYPRE_StructGridDestroy(self.grid)
        self.lib.HYPRE_SetMemoryLocation(self.saved_location)
        self.lib.HYPRE_SetExecutionPolicy(self.saved_policy)


@pytest.fixture
def struct_system():
    system = _StructSystem()
    yield system
    system.destroy()


STRUCT_OPTIONS = {
    "general": {"statistics": False, "exec_policy": "host"},
    "linear_system": {"interface": "struct"},
    "solver": {"pcg": {"max_iter": 100, "relative_tol": 1.0e-8, "print_level": 0}},
    "preconditioner": {"pfmg": {}},
}


def _attach(drv, system) -> None:
    drv.set_matrix_handle(system.A.value)
    drv.set_rhs_handle(system.b.value)
    drv.set_solution_handle(system.x.value)


def test_struct_attach_and_solve(struct_system):
    with hd.HypreDrive(options=STRUCT_OPTIONS) as drv:
        _attach(drv, struct_system)
        # A Struct matrix is a valid attachment with an empty IJ row range.
        assert (drv._row_start, drv._row_end) == (0, -1)
        assert drv.get_matrix_handle() == struct_system.A.value
        drv.solve()
        assert drv.last_converged
        assert drv.last_iterations > 0
        assert drv.last_final_res_norm < 1.0e-6
        assert drv.solution_norm("l2") > 0.0
        with pytest.raises(hd.HypreDriveError):
            drv.solution_norm("linf")  # only the L2 norm exists for Struct vectors


def test_struct_rejects_ij_array_methods(struct_system):
    with hd.HypreDrive(options=STRUCT_OPTIONS) as drv:
        _attach(drv, struct_system)
        with pytest.raises(hd.HypreDriveError):
            drv.get_solution_values()
        with pytest.raises(hd.HypreDriveError):
            drv.get_rhs_values()
        with pytest.raises(hd.HypreDriveError):
            drv.get_solution()
        with pytest.raises(ValueError):
            drv.set_rhs(np.ones(N * N))
        with pytest.raises(hd.HypreDriveError):
            drv.set_matrix_from_csr(np.array([0, 1]), np.array([0]), np.array([1.0]), 0, 0)
