import os

THREAD_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
for key in THREAD_KEYS:
    os.environ[key] = "1"

import argparse
import csv
import ctypes
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

import dolfinx
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx.fem import (
    Constant,
    assemble_vector,
    dirichletbc,
    form,
    functionspace,
    locate_dofs_topological,
)
from dolfinx.fem.petsc import assemble_matrix
from dolfinx.mesh import CellType, create_box, locate_entities_boundary, meshtags

from benchmark_primal_flexibility import (
    E,
    NU,
    Stiffness,
    elasticity_form,
    proc_status_mib,
    upper_bound_cg,
)

MESHES = (8, 12, 16)
MAX_DOFS = 500_000
CELL_TYPE = CellType.hexahedron
RADIUS = 0.5
DEPTH = 0.05
CENTERED = (0.50, 0.50)
OFF_CENTERED = (0.75, 0.35)

TOL = 1.0e-8
MAX_ITER = 10000
RECOMPUTE = 50
KKT_TOL = 1.0e-6
BATCH = 64

PROJECT = Path(__file__).resolve().parents[1]
if not (PROJECT / "pyproject.toml").is_file() or not (PROJECT / "cofebem").is_dir():
    raise RuntimeError(f"Unexpected project layout around {PROJECT}.")
OUT = PROJECT / "results" / "benchmark_naive"
TIMEOUT = None
LOADINGS = (1, 100)

METHODS = ("primal", "probing", "schur", "matfree")
LABELS = {
    "primal": "Primal",
    "probing": "Probing",
    "schur": "Schur",
    "matfree": "Matrix-free",
}
PHASES = {
    "primal": ("ascg",),
    "probing": ("factorization", "probing", "ascg"),
    "schur": ("schur_construction", "kc_factorization", "ascg"),
    "matfree": ("factorization", "ascg"),
}
REUSABLE = (
    "mesh_assembly",
    "stiffness_wrapper",
    "factorization",
    "probing",
    "schur_construction",
    "kc_factorization",
    "free_response",
)
PER_LOAD = ("gap", "initialization", "ascg", "recovery")
PHASE_LABELS = {
    "factorization": "K factorization",
    "probing": "Probing Sc_n",
    "schur_construction": "MUMPS Schur construction",
    "kc_factorization": "Kc factorization",
    "ascg": "Dual ASCG",
}
ACTIONS = {
    "primal": "sparse K product",
    "probing": "dense Sc_n product",
    "schur": "dense Kc Cholesky solve",
    "matfree": "sparse K factor solve",
}
COLORS = {
    "primal": "#2a78d6",
    "probing": "#eb6834",
    "schur": "#1baf7a",
    "matfree": "#6250d6",
}
MARKERS = {"primal": "o", "probing": "s", "schur": "^", "matfree": "D"}
LINESTYLES = {"primal": "-", "probing": "--", "schur": "-.", "matfree": ":"}
PHASE_COLORS = {
    "factorization": "#eda100",
    "probing": "#e87ba4",
    "schur_construction": "#008300",
    "kc_factorization": "#e34948",
}


class Timer:
    def __init__(self):
        self.times = {}

    def __call__(self, name, fn, *args):
        start = perf_counter()
        out = fn(*args)
        self.times[name] = self.times.get(name, 0.0) + perf_counter() - start
        return out


def expected_dofs(subdivisions):
    nx, ny, nz = subdivisions
    return 3 * (nx + 1) * (ny + 1) * (nz + 1)


def patch_radius():
    return np.sqrt(2 * RADIUS * DEPTH)


def box_problem(subdivisions, center, body=None, timer=None):
    timer = Timer() if timer is None else timer
    problem = timer("mesh_assembly", fixed_body, subdivisions, body)
    timer("gap", indent, problem, center)
    return problem


def indent(problem, center):
    center = np.asarray(center, dtype=float)
    if np.any(np.abs(center - 0.5) > 0.5 - patch_radius()):
        raise ValueError(f"Initial contact patch around {center} leaves the top face.")
    r2 = np.sum((problem["xyz"][:, :2] - center) ** 2, axis=1)
    problem["center"] = center
    problem["g0"] = r2 / (2 * RADIUS) - DEPTH
    return problem


def fixed_body(subdivisions, body=None):
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("This benchmark supports one MPI rank.")
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError("Real double-precision PETSc is required.")
    nx, ny, nz = subdivisions
    ndof = expected_dofs(subdivisions)
    if ndof > MAX_DOFS:
        raise ValueError(f"{subdivisions} gives {ndof} DOFs, above {MAX_DOFS}.")

    mesh = create_box(
        MPI.COMM_WORLD,
        [np.zeros(3), np.ones(3)],
        [nx, ny, nz],
        cell_type=CELL_TYPE,
    )
    V = functionspace(mesh, ("Lagrange", 1, (3,)))
    element = V.ufl_element()
    assert mesh.topology.cell_type == CELL_TYPE
    assert element.cell_type.name == CELL_TYPE.name and element.degree == 1
    assert mesh.topology.index_map(3).size_global == nx * ny * nz
    assert V.dofmap.index_map_bs == 3
    assert V.dofmap.index_map.size_global == (nx + 1) * (ny + 1) * (nz + 1)
    assert V.dofmap.index_map.size_global * V.dofmap.index_map_bs == ndof

    bottom = locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], 0))
    top = np.sort(locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], 1)))
    fixed = locate_dofs_topological(V, 2, bottom)
    nodes = locate_dofs_topological(V, 2, top)
    cdofs = np.asarray(3 * nodes + 2, dtype=np.int64)
    clamped = (3 * fixed[:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(ndof), clamped)
    nc = cdofs.size
    assert nc == (nx + 1) * (ny + 1) and np.unique(cdofs).size == nc
    assert free.size == ndof - 3 * (nx + 1) * (ny + 1)
    assert np.all(np.isin(cdofs, free))

    bc_value = np.zeros(3, dtype=PETSc.ScalarType)
    bc = dirichletbc(bc_value, fixed, V)
    a = elasticity_form(V)
    full = assemble_matrix(a, bcs=[bc])
    full.assemble()
    assert full.getSize() == (ndof, ndof)
    rows = PETSc.IS().createGeneral(free.astype(PETSc.IntType), comm=PETSc.COMM_SELF)
    K = full.createSubMatrix(rows, rows)
    K.setOption(PETSc.Mat.Option.SPD, True)
    rows.destroy()
    full.destroy()
    cpos = np.searchsorted(free, cdofs)
    assert np.array_equal(free[cpos], cdofs)
    assert np.all(np.diff(cpos) > 0)

    facets = meshtags(mesh, 2, top, np.ones(top.size, dtype=np.int32))
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facets)
    v = ufl.TestFunction(V)
    areas = assemble_vector(form(v[2] * ds(1))).array[cdofs].copy()
    assert top.size == nx * ny and np.isclose(areas.sum(), 1.0, rtol=0, atol=1e-12)

    if body is None:
        f = np.zeros(free.size)
    else:
        load = Constant(mesh, np.asarray(body, dtype=PETSc.ScalarType))
        f = assemble_vector(form(ufl.inner(load, v) / E * ufl.dx)).array[free].copy()

    xyz = V.tabulate_dof_coordinates()[nodes]
    grid = np.round(xyz[:, :2] * [nx, ny]).astype(int)
    assert np.allclose(xyz[:, 2], 1.0) and np.allclose(grid / [nx, ny], xyz[:, :2])
    assert np.unique(grid, axis=0).shape[0] == nc

    return {
        "subdivisions": (nx, ny, nz),
        "cell_type": mesh.topology.cell_type.name,
        "num_cells": nx * ny * nz,
        "total_nodes": ndof // 3,
        "ndof": ndof,
        "free": free,
        "cdofs": cdofs,
        "cpos": cpos,
        "xyz": xyz,
        "areas": areas,
        "f": f,
        "K": K,
        "gap_scale": DEPTH,
        "force_scale": DEPTH / (nx * ny),
        "owners": (mesh, V, bc_value, bc, a, facets),
    }


def low_mesh(n):
    return (n, n, 5 * n)


def high_mesh(n):
    return (n, n, 2)


def low_centered(n, timer=None):
    return box_problem(low_mesh(n), CENTERED, timer=timer)


def low_off_centered(n, timer=None):
    return box_problem(low_mesh(n), OFF_CENTERED, timer=timer)


def high_centered(n, timer=None):
    return box_problem(high_mesh(n), CENTERED, timer=timer)


def high_off_centered(n, timer=None):
    return box_problem(high_mesh(n), OFF_CENTERED, timer=timer)


def subdivisions(case, n):
    return low_mesh(n) if case.startswith("low") else high_mesh(n)


def case_center(case):
    return OFF_CENTERED if case.endswith("off_centered") else CENTERED


def configuration(case, n, tol=TOL, max_iter=MAX_ITER):
    return {
        "cell_type": CELL_TYPE.name,
        "element": "Lagrange 1 vector",
        "subdivisions": list(subdivisions(case, n)),
        "center": list(case_center(case)),
        "radius": RADIUS,
        "depth": DEPTH,
        "E": E,
        "nu": NU,
        "tol": tol,
        "max_iter": max_iter,
        "kkt_tol": KKT_TOL,
        "recompute": RECOMPUTE,
    }


CASES = {
    case.__name__: case
    for case in (low_centered, low_off_centered, high_centered, high_off_centered)
}


def geometry(problem):
    penetrated = problem["g0"] < 0
    areas = problem["areas"]
    xy = problem["xyz"][penetrated, :2]
    weights = areas[penetrated]
    nc, ndof = problem["cdofs"].size, problem["ndof"]
    return {
        "subdivisions": list(problem["subdivisions"]),
        "cell_type": problem["cell_type"],
        "num_cells": problem["num_cells"],
        "total_nodes": problem["total_nodes"],
        "ndof": ndof,
        "free_dofs": int(problem["free"].size),
        "nc": nc,
        "nc_over_nodes": nc / problem["total_nodes"],
        "nc_over_ndof": nc / ndof,
        "nc_over_free": nc / problem["free"].size,
        "radius": RADIUS,
        "depth": DEPTH,
        "center": problem["center"].tolist(),
        "E": E,
        "nu": NU,
        "top_area": float(areas.sum()),
        "penetrated_nodes": int(penetrated.sum()),
        "penetrated_area": float(weights.sum()),
        "penetrated_area_fraction": float(weights.sum() / areas.sum()),
        "disk_area_fraction": float(np.pi * patch_radius() ** 2),
        "penetrated_centroid": (weights @ xy / weights.sum()).tolist(),
    }


class Counted:
    def __init__(self, operator):
        self.operator = operator
        self.count = 0

    def __matmul__(self, x):
        self.count += 1
        return self.operator @ x


class Cholesky:
    def __init__(self, K):
        self.ksp = PETSc.KSP().create(K.getComm())
        self.ksp.setOperators(K)
        self.ksp.setType("preonly")
        pc = self.ksp.getPC()
        pc.setType("cholesky")
        pc.setFactorSolverType("mumps")
        self.ksp.setErrorIfNotConverged(True)
        self.ksp.setUp()
        self.factor = pc.getFactorMatrix()
        self.b = K.createVecLeft()
        self.x = K.createVecRight()
        self.solves = 0
        self.rhs = 0

    def solve(self, b):
        self.b.array_w[:] = b
        self.ksp.solve(self.b, self.x)
        self.solves += 1
        self.rhs += 1
        return self.x.array_r.copy()

    def solve_many(self, columns):
        B = PETSc.Mat().createDense(
            columns.shape, array=np.asfortranarray(columns), comm=PETSc.COMM_SELF
        )
        X = PETSc.Mat().createDense(columns.shape, comm=PETSc.COMM_SELF)
        X.setUp()
        self.factor.matSolve(B, X)
        out = X.getDenseArray().copy()
        B.destroy()
        X.destroy()
        self.solves += 1
        self.rhs += columns.shape[1]
        return out

    def options(self):
        return {
            "ksp": self.ksp.getType(),
            "pc": self.ksp.getPC().getType(),
            "factor": self.ksp.getPC().getFactorSolverType(),
            "icntl_7_ordering": self.factor.getMumpsIcntl(7),
            "icntl_35_blr": self.factor.getMumpsIcntl(35),
            "infog_22_memory_mb": self.factor.getMumpsInfog(22),
            "infog_29_factor_entries": self.factor.getMumpsInfog(29),
        }

    def destroy(self):
        self.ksp.destroy()
        self.b.destroy()
        self.x.destroy()


class Factored:
    def counter(self):
        chol = getattr(self, "chol", None)
        return (0, 0, 0) if chol is None else (chol.solves, chol.rhs, 0)

    def free_response(self, f):
        if not np.any(f):
            return np.zeros(self.cpos.size)
        return self.chol.solve(f)[self.cpos]

    def recover(self, f, z):
        rhs = f.copy()
        rhs[self.cpos] -= z
        return self.chol.solve(rhs)

    def factorization(self):
        self.chol = Cholesky(self.K)

    def destroy(self):
        if getattr(self, "chol", None) is not None:
            self.chol.destroy()


class Probing(Factored):
    phases = ("factorization", "probing")

    def __init__(self, problem, batch=BATCH):
        self.K = problem["K"]
        self.cpos = problem["cpos"]
        self.size = problem["f"].size
        self.batch = batch

    def probing(self):
        nc = self.cpos.size
        self.Sc_n = np.empty((nc, nc))
        for lo in range(0, nc, self.batch):
            cols = np.arange(lo, min(lo + self.batch, nc))
            rhs = np.zeros((self.size, cols.size))
            rhs[self.cpos[cols], np.arange(cols.size)] = 1.0
            self.Sc_n[:, cols] = self.chol.solve_many(rhs)[self.cpos]

    def __matmul__(self, v):
        return self.Sc_n @ v

    def options(self):
        return {**self.chol.options(), "probing_batch": self.batch}


class MatrixFree(Factored):
    phases = ("factorization",)

    def __init__(self, problem):
        self.K = problem["K"]
        self.cpos = problem["cpos"]
        self.size = problem["f"].size

    def __matmul__(self, v):
        rhs = np.zeros(self.size)
        rhs[self.cpos] = v
        return self.chol.solve(rhs)[self.cpos]

    def options(self):
        return self.chol.options()


def petsc_api():
    lib = ctypes.CDLL(PETSc.__file__)
    ptr = ctypes.c_void_p
    index = ctypes.c_int64 if np.dtype(PETSc.IntType).itemsize == 8 else ctypes.c_int32
    signatures = {
        "MatFactorSetSchurIS": [ptr, ptr],
        "MatFactorCreateSchurComplement": [
            ptr,
            ctypes.POINTER(ptr),
            ctypes.POINTER(ctypes.c_int),
        ],
        "MatFactorFactorizeSchurComplement": [ptr],
        "MatFactorSolveSchurComplement": [ptr, ptr, ptr],
        "MatDenseGetLDA": [ptr, ctypes.POINTER(index)],
        "MatDenseGetArrayRead": [ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_double))],
        "MatDenseRestoreArrayRead": [
            ptr,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ],
        "MatDestroy": [ctypes.POINTER(ptr)],
    }
    for name, args in signatures.items():
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = ctypes.c_int
    lib.index_type = index
    return lib


def petsc_call(fn, *args):
    code = fn(*args)
    if code:
        raise RuntimeError(f"PETSc {fn.__name__} failed with error code {code}")


def handle(obj):
    return ctypes.c_void_p(int(obj.handle))


class Schur:
    phases = ("schur_construction", "kc_factorization")

    def __init__(self, problem, order=None):
        self.K = problem["K"]
        self.cpos = problem["cpos"]
        self.order = np.arange(self.cpos.size) if order is None else np.asarray(order)
        assert np.array_equal(np.sort(self.order), np.arange(self.cpos.size))
        self.retained = self.cpos[self.order]
        self.api = petsc_api()
        self.ksp = None
        self.solves = 0
        self.kc_solves = 0

    def counter(self):
        return (self.solves, self.solves, self.kc_solves)

    def schur_construction(self):
        K = self.K
        self.ksp = PETSc.KSP().create(K.getComm())
        self.ksp.setOperators(K)
        self.ksp.setType("preonly")
        pc = self.ksp.getPC()
        pc.setType("cholesky")
        pc.setFactorSolverType("mumps")
        pc.setFactorSetUpSolverType()
        self.ksp.setErrorIfNotConverged(True)
        self.factor = pc.getFactorMatrix()
        retained = PETSc.IS().createGeneral(
            self.retained.astype(PETSc.IntType), comm=PETSc.COMM_SELF
        )
        petsc_call(self.api.MatFactorSetSchurIS, handle(self.factor), handle(retained))
        retained.destroy()
        self.ksp.setUp()
        self.b = K.createVecLeft()
        self.x = K.createVecRight()
        self.v = PETSc.Vec().createSeq(self.cpos.size, comm=PETSc.COMM_SELF)
        self.y = self.v.duplicate()

    def Kc(self):
        nc = self.cpos.size
        S, status = ctypes.c_void_p(), ctypes.c_int()
        petsc_call(
            self.api.MatFactorCreateSchurComplement,
            handle(self.factor),
            ctypes.byref(S),
            ctypes.byref(status),
        )
        try:
            lda = self.api.index_type()
            data = ctypes.POINTER(ctypes.c_double)()
            petsc_call(self.api.MatDenseGetLDA, S, ctypes.byref(lda))
            petsc_call(self.api.MatDenseGetArrayRead, S, ctypes.byref(data))
            raw = np.ctypeslib.as_array(data, shape=(nc * lda.value,))
            raw = raw.reshape(nc, lda.value)[:, :nc].T.copy()
            petsc_call(self.api.MatDenseRestoreArrayRead, S, ctypes.byref(data))
        finally:
            petsc_call(self.api.MatDestroy, ctypes.byref(S))
        return np.tril(raw) + np.tril(raw, -1).T, status.value

    def kc_factorization(self):
        petsc_call(self.api.MatFactorFactorizeSchurComplement, handle(self.factor))

    def __matmul__(self, v):
        self.v.array_w[:] = v[self.order]
        petsc_call(
            self.api.MatFactorSolveSchurComplement,
            handle(self.factor),
            handle(self.v),
            handle(self.y),
        )
        self.kc_solves += 1
        out = np.empty_like(v)
        out[self.order] = self.y.array_r
        return out

    def solve(self, b):
        self.b.array_w[:] = b
        self.ksp.solve(self.b, self.x)
        self.solves += 1
        return self.x.array_r.copy()

    def free_response(self, f):
        if not np.any(f):
            return np.zeros(self.cpos.size)
        return self.solve(f)[self.cpos]

    def recover(self, f, z):
        rhs = f.copy()
        rhs[self.cpos] -= z
        return self.solve(rhs)

    def options(self):
        return {
            "ksp": self.ksp.getType(),
            "pc": self.ksp.getPC().getType(),
            "factor": self.ksp.getPC().getFactorSolverType(),
            "icntl_7_ordering": self.factor.getMumpsIcntl(7),
            "icntl_19_schur": self.factor.getMumpsIcntl(19),
            "icntl_35_blr": self.factor.getMumpsIcntl(35),
            "infog_22_memory_mb": self.factor.getMumpsInfog(22),
            "infog_29_factor_entries": self.factor.getMumpsInfog(29),
            "schur_size": int(self.cpos.size),
            "schur_indices": "cpos[order], MUMPS listvar_schur order",
            "schur_order_is_identity": bool(
                np.array_equal(self.order, np.arange(self.order.size))
            ),
            "schur_binding": "ctypes: MatFactorSetSchurIS, MatFactorFactorizeSchurComplement, MatFactorSolveSchurComplement",
            "kc_factor": "PETSc MatFactorFactorizeSchurComplement, LAPACK Cholesky",
        }

    def destroy(self):
        if self.ksp is None:
            return
        self.ksp.destroy()
        for vec in (self.b, self.x, self.v, self.y):
            vec.destroy()


BACKENDS = {"probing": Probing, "schur": Schur, "matfree": MatrixFree}


def dual_ascg(M, q, z0, gap_scale, tol=TOL, max_iter=MAX_ITER):
    z = np.array(z0, dtype=float, copy=True)
    if np.any(z < 0):
        raise ValueError("Initial contact forces must be nonnegative.")
    w = M @ z + q
    products, recomputations = 0, 1
    previous_free, previous_active, d, old_rr = None, None, None, None
    iterations, restarts, active_set_changes = 0, 0, 0
    residual = np.inf

    def report(converged):
        return {
            "converged": converged,
            "iterations": iterations,
            "active_set_changes": active_set_changes,
            "restarts": restarts,
            "residual": residual,
            "direction_products": products,
            "recomputations": recomputations,
        }

    for it in range(max_iter + 1):
        at_bound = z <= 0
        active = at_bound & (w > 0)
        if previous_active is not None and not np.array_equal(active, previous_active):
            active_set_changes += 1
        previous_active = active
        free = ~active
        r = np.where(free, -w, 0.0)
        rr = float(r @ r)
        residual = np.sqrt(rr) / gap_scale
        if residual <= tol:
            return z, w, report(True)
        if it == max_iter:
            break
        if previous_free is None or not np.array_equal(free, previous_free):
            d = r.copy()
            restarts += 1
        else:
            d = r + (rr / old_rr) * d
        if np.any(at_bound & (d < 0)) or float(w @ d) >= 0:
            d = r.copy()
            restarts += 1
        Md = M @ d
        products += 1
        curvature = float(d @ Md)
        if curvature <= 0 or not np.isfinite(curvature):
            raise RuntimeError("Nonpositive CG curvature: M may not be SPD")
        alpha = -float(w @ d) / curvature
        moving = np.flatnonzero(d < 0)
        ratios = z[moving] / -d[moving]
        alpha_bound = float(np.min(ratios)) if moving.size else np.inf
        blocked = alpha_bound <= alpha * (1 + 1e-13)
        alpha = min(alpha, alpha_bound)
        if alpha <= 0:
            raise RuntimeError("CG stalled at a bound; numerical working-set failure")
        z += alpha * d
        iterations += 1
        if blocked:
            z[moving[ratios <= alpha * (1 + 1e-13)]] = 0.0
        if blocked or iterations % RECOMPUTE == 0:
            w = M @ z + q
            recomputations += 1
        else:
            w += alpha * Md
        previous_free = None if blocked else free
        old_rr = rr
    return z, w, report(False)


def solve_primal(problem, tol=TOL, max_iter=MAX_ITER, timer=None):
    timer = Timer() if timer is None else timer
    cpos, g0, f = problem["cpos"], problem["g0"], problem["f"]
    K = timer("stiffness_wrapper", Stiffness, problem["K"])

    def initialization():
        u0 = np.zeros(f.size)
        u0[cpos] = np.minimum(g0, 0.0)
        return u0

    u0 = timer("initialization", initialization)
    action = Counted(K)
    u, info = timer(
        "ascg",
        upper_bound_cg,
        lambda x: action @ x,
        f,
        cpos,
        g0,
        u0,
        problem["force_scale"],
        tol,
        max_iter,
    )
    info["actions"] = action.count
    info["direction_products"] = info["iterations"]
    info["recomputations"] = info["matvecs"] - info["iterations"]

    def recovery():
        r = K @ u - f
        active = (u[cpos] >= g0 - 1e-13) & (r[cpos] < 0)
        return np.where(active, -r[cpos], 0.0), g0 - u[cpos]

    z, g = timer("recovery", recovery)
    counts = {"ascg": {"K_products": action.count}, "recovery": {"K_products": 1}}
    counts["audit"] = {
        "ascg_actions_equal_matvecs": action.count == info["matvecs"],
    }
    return u, z, g, info, counts, K


def solve_dual(problem, method, tol=TOL, max_iter=MAX_ITER, timer=None):
    timer = Timer() if timer is None else timer
    cpos, g0, f = problem["cpos"], problem["g0"], problem["f"]
    backend = BACKENDS[method](problem)
    counts = {}

    def step(name, fn, *args):
        before = backend.counter()
        out = timer(name, fn, *args)
        after = backend.counter()
        counts[name] = {
            key: after[j] - before[j]
            for j, key in enumerate(("factor_calls", "factor_rhs", "kc_solves"))
        }
        return out

    for phase in backend.phases:
        step(phase, getattr(backend, phase))
    response = step("free_response", backend.free_response, f)
    q, z0 = step("initialization", lambda: (g0 - response, np.zeros(cpos.size)))
    M = Counted(backend)
    z, w, info = step("ascg", dual_ascg, M, q, z0, problem["gap_scale"], tol, max_iter)
    info["actions"] = M.count
    counts["ascg"]["M_actions"] = M.count
    u = step("recovery", backend.recover, f, z)
    ascg = counts["ascg"]
    audit = {
        "actions_equal_products_plus_recomputations": M.count
        == info["direction_products"] + info["recomputations"],
        "recovery_one_full_solve": counts["recovery"]["factor_calls"] == 1,
    }
    if method == "probing":
        audit["probing_unit_rhs_equal_nc"] = (
            counts["probing"]["factor_rhs"] == cpos.size
        )
        audit["ascg_no_factor_or_kc_solves"] = (
            ascg["factor_calls"] == 0 and ascg["kc_solves"] == 0
        )
    elif method == "schur":
        audit["ascg_one_kc_solve_per_action"] = ascg["kc_solves"] == M.count
        audit["ascg_no_full_solves"] = ascg["factor_calls"] == 0
    else:
        audit["ascg_one_full_solve_per_action"] = (
            ascg["factor_calls"] == M.count and ascg["factor_rhs"] == M.count
        )
    counts["audit"] = audit
    return u, z, w, info, counts, backend


def kkt(problem, u, z, g):
    cpos, g0, f = problem["cpos"], problem["g0"], problem["f"]
    F, G = problem["force_scale"], problem["gap_scale"]
    K = Stiffness(problem["K"])
    eq = K @ u - f
    K.destroy()
    eq[cpos] += z
    Bu = u[cpos]
    errors = {
        "equilibrium": float(np.max(np.abs(eq)) / F),
        "primal_feasibility": float(np.max(np.maximum(Bu - g0, 0.0)) / G),
        "dual_feasibility": float(np.max(np.maximum(-z, 0.0)) / F),
        "complementarity": float(np.max(np.abs(z * g)) / (F * G)),
        "gap_consistency": float(np.max(np.abs(g - (g0 - Bu))) / G),
    }
    errors["accepted"] = max(errors.values()) <= KKT_TOL
    return errors


def sweep_table(meshes=MESHES, cases=tuple(CASES)):
    header = (
        f"{'case':18s} {'N':>3s} {'subdivisions':>13s} {'cell':>10s} {'cells':>6s} "
        f"{'nodes':>6s} {'ndof':>7s} {'free':>7s} {'Nc':>5s} {'Nc/nodes':>8s} "
        f"{'Nc/ndof':>8s} {'top area':>8s} {'pen. nodes':>10s} {'pen. area':>9s}"
    )
    print(header)
    rows = []
    for case in cases:
        for n in meshes:
            problem = CASES[case](n)
            row = {"case": case, "n": n, **geometry(problem)}
            problem["K"].destroy()
            rows.append(row)
            print(
                f"{case:18s} {n:3d} {str(tuple(row['subdivisions'])):>13s} "
                f"{row['cell_type']:>10s} {row['num_cells']:6d} {row['total_nodes']:6d} "
                f"{row['ndof']:7d} {row['free_dofs']:7d} {row['nc']:5d} "
                f"{row['nc_over_nodes']:8.2%} {row['nc_over_ndof']:8.2%} "
                f"{row['top_area']:8.6f} {row['penetrated_nodes']:10d} "
                f"{row['penetrated_area']:9.4f}"
            )
    print(f"output root: {OUT}")
    return rows


def plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=plain))
    tmp.replace(path)


def run_paths(out, case, n, method):
    base = out / "results" / case / f"n{n:03d}_{method}"
    return base.with_suffix(".json"), base.with_suffix(".npz"), base.with_suffix(".log")


def fingerprint(problem):
    digest = hashlib.sha1()
    for array in (problem["free"], problem["cdofs"], np.round(problem["xyz"], 12)):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def metadata(problem):
    here = Path(__file__).resolve()
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=here.parent, capture_output=True, text=True
    )
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    except Exception:
        blas = None
    return {
        "command": [sys.executable, *sys.argv],
        "git_commit": git.stdout.strip(),
        "benchmark_sha1": hashlib.sha1(here.read_bytes()).hexdigest(),
        "versions": {
            "python": sys.version.split()[0],
            "dolfinx": dolfinx.__version__,
            "petsc": ".".join(map(str, PETSc.Sys.getVersion())),
            "numpy": np.__version__,
        },
        "threads": {key: os.environ.get(key) for key in THREAD_KEYS},
        "numpy_blas": blas,
        "mpi_size": MPI.COMM_WORLD.size,
        "cell_type": problem["cell_type"],
        "subdivisions": list(problem["subdivisions"]),
        "num_cells": problem["num_cells"],
        "output_root": OUT,
        "constants": {
            "E": E,
            "nu": NU,
            "radius": RADIUS,
            "depth": DEPTH,
            "centered": CENTERED,
            "off_centered": OFF_CENTERED,
            "max_dofs": MAX_DOFS,
            "batch": BATCH,
            "recompute": RECOMPUTE,
        },
    }


def run(method, case, n, out=OUT, tol=TOL, max_iter=MAX_ITER):
    warm = box_problem((1, 1, 1), CENTERED)
    warm["K"].destroy()
    del warm
    baseline_rss = proc_status_mib("VmRSS")

    timer = Timer()
    start = perf_counter()
    problem = CASES[case](n, timer)
    if method == "primal":
        u, z, g, info, counts, owner = solve_primal(problem, tol, max_iter, timer)
    else:
        u, z, g, info, counts, owner = solve_dual(problem, method, tol, max_iter, timer)
    end_to_end = perf_counter() - start
    peak_rss = proc_status_mib("VmHWM")

    times = dict(timer.times)
    times["reusable"] = sum(times[k] for k in REUSABLE if k in times)
    times["per_load"] = sum(times[k] for k in PER_LOAD if k in times)
    times["other"] = end_to_end - sum(timer.times.values())
    times["end_to_end"] = end_to_end
    assert set(timer.times) <= set(REUSABLE) | set(PER_LOAD)
    if method == "primal":
        options = {
            "operator": problem["K"].getType(),
            "nnz": int(problem["K"].getInfo()["nz_used"]),
            "ascg": "benchmark_primal_flexibility.upper_bound_cg",
            "recompute": 50,
            "initial_state": "u0 = 0, u0[c] = min(g0, 0)",
        }
        stopping = "||P(K u - f)||_2 / force_scale"
    else:
        options = {
            **owner.options(),
            "ascg": "benchmark_naive.dual_ascg",
            "recompute": RECOMPUTE,
            "initial_state": "z0 = 0",
            "zero_load_shortcut": not np.any(problem["f"]),
        }
        stopping = "||P(w)||_2 / gap_scale"
    owner.destroy()
    errors = kkt(problem, u, z, g)
    if not info["converged"]:
        status = "not_converged"
    elif not errors["accepted"]:
        status = "kkt_rejected"
    elif not all(counts["audit"].values()):
        status = "count_audit_failed"
    else:
        status = "ok"
    areas = problem["areas"]
    json_path, npz_path, _ = run_paths(out, case, n, method)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        npz_path,
        u=u,
        z=z,
        g=g,
        g0=problem["g0"],
        free=problem["free"],
        cdofs=problem["cdofs"],
        cpos=problem["cpos"],
        xyz=problem["xyz"],
        areas=areas,
    )
    row = {
        "key": f"{case}/n{n:03d}_{method}",
        "case": case,
        "n": n,
        "method": method,
        "status": status,
        **geometry(problem),
        "contact_nodes": int(np.sum(z > 0)),
        "contact_area_fraction": float(areas[z > 0].sum() / areas.sum()),
        "fingerprint": fingerprint(problem),
        "ascg": {**info, "action_kind": ACTIONS[method], "action_scope": "full"},
        "counts": counts,
        "phases": {phase: times[phase] for phase in PHASES[method]},
        "times": times,
        "peak_rss_mib": peak_rss,
        "baseline_rss_mib": baseline_rss,
        "tolerances": {
            "tol": tol,
            "max_iter": max_iter,
            "kkt_tol": KKT_TOL,
            "gap_scale": problem["gap_scale"],
            "force_scale": problem["force_scale"],
        },
        "stopping": {"quantity": stopping, "tol": tol, "achieved": info["residual"]},
        "cost_split": {"reusable": REUSABLE, "per_load": PER_LOAD},
        "kkt": errors,
        "options": options,
        "solution": npz_path.relative_to(out),
        "config": {
            **configuration(case, n, tol, max_iter),
            "cell_type": problem["cell_type"],
            "subdivisions": list(problem["subdivisions"]),
            "center": problem["center"].tolist(),
        },
        "metadata": metadata(problem),
    }
    write_json(json_path, row)
    problem["K"].destroy()
    return row


def launch(arguments, log, timeout=TIMEOUT):
    command = [sys.executable, os.path.realpath(__file__), *arguments]
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        try:
            proc = subprocess.run(
                command,
                stdout=fh,
                stderr=subprocess.STDOUT,
                env=os.environ.copy(),
                timeout=timeout,
            )
            return proc.returncode
        except subprocess.TimeoutExpired:
            return None


def benchmark(
    meshes=MESHES,
    cases=tuple(CASES),
    methods=METHODS,
    out=OUT,
    tol=TOL,
    max_iter=MAX_ITER,
    timeout=TIMEOUT,
):
    common = ["--out", str(out), "--tol", repr(tol), "--max-iter", str(max_iter)]
    rows = []
    for case in cases:
        for n in meshes:
            for method in methods:
                json_path, npz_path, log = run_paths(out, case, n, method)
                json_path.unlink(missing_ok=True)
                npz_path.unlink(missing_ok=True)
                print(f"{case}/n{n:03d}_{method}: fresh worker", flush=True)
                code = launch(
                    ["--worker", method, "--case", case, "--n", str(n), *common],
                    log,
                    timeout,
                )
                if code == 0 and json_path.exists():
                    row = json.loads(json_path.read_text())
                else:
                    sub = subdivisions(case, n)
                    row = {
                        "key": f"{case}/n{n:03d}_{method}",
                        "case": case,
                        "n": n,
                        "method": method,
                        "status": "timeout" if code is None else "crashed",
                        "subdivisions": list(sub),
                        "ndof": expected_dofs(sub),
                        "tolerances": {
                            "tol": tol,
                            "max_iter": max_iter,
                            "kkt_tol": KKT_TOL,
                        },
                        "config": configuration(case, n, tol, max_iter),
                    }
                row["returncode"] = code
                row["log"] = str(log.relative_to(out))
                write_json(json_path, row)
                rows.append(row)
                print("  " + summary_line(row), flush=True)
    write_summary(rows, out)
    return rows


def load_rows(out=OUT, tol=TOL, max_iter=MAX_ITER):
    rows, rejected = [], []
    for path in sorted((out / "results").glob("*/n*_*.json")):
        row = json.loads(path.read_text())
        known = row.get("case") in CASES and row.get("method") in METHODS
        expected = (
            json.loads(
                json.dumps(
                    configuration(row["case"], row["n"], tol, max_iter), default=plain
                )
            )
            if known
            else None
        )
        if known and row.get("config") == expected:
            rows.append(row)
        else:
            rejected.append(str(path.relative_to(out)))
    if rejected:
        print(
            f"rejected {len(rejected)} stale or differently configured rows: {rejected}"
        )
    return rows


def summary_line(row):
    if "times" not in row:
        return f"{row['status']:13s} see {row.get('log')}"
    kkt_max = max(v for k, v in row["kkt"].items() if k != "accepted")
    phases = " + ".join(f"{k} {v:.3f}" for k, v in row["phases"].items())
    return (
        f"{row['status']:13s} e2e {row['times']['end_to_end']:8.3f} s [{phases}] "
        f"it {row['ascg']['iterations']} actions {row['ascg']['actions']} "
        f"({row['ascg']['action_kind']}) peak {row['peak_rss_mib']:.0f} MiB "
        f"KKT {kkt_max:.1e} contact {row['contact_area_fraction']:.4f}"
    )


SUMMARY_COLUMNS = (
    "case",
    "n",
    "method",
    "status",
    "ndof",
    "free_dofs",
    "nc",
    "total_nodes",
    "nc_over_nodes",
    "nc_over_ndof",
    "penetrated_area_fraction",
    "contact_area_fraction",
    "iterations",
    "actions",
    "action_kind",
    "stopping_achieved",
    "end_to_end_s",
    "reusable_s",
    "per_load_s",
    "mesh_assembly_s",
    "stiffness_wrapper_s",
    "factorization_s",
    "probing_s",
    "schur_construction_s",
    "kc_factorization_s",
    "free_response_s",
    "gap_s",
    "initialization_s",
    "ascg_s",
    "recovery_s",
    "other_s",
    "peak_rss_mib",
    "kkt_max",
    "log",
)


def write_summary(rows, out=OUT):
    path = out / "results" / "summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = {key: row.get(key) for key in SUMMARY_COLUMNS}
            if "times" in row:
                flat.update({f"{k}_s": v for k, v in row["times"].items()})
                flat["iterations"] = row["ascg"]["iterations"]
                flat["actions"] = row["ascg"]["actions"]
                flat["action_kind"] = row["ascg"]["action_kind"]
                flat["stopping_achieved"] = row["stopping"]["achieved"]
                flat["kkt_max"] = max(
                    v for k, v in row["kkt"].items() if k != "accepted"
                )
            writer.writerow(flat)
    failed = [row["key"] for row in rows if row["status"] != "ok"]
    print(f"{len(rows) - len(failed)}/{len(rows)} runs ok; failed: {failed or 'none'}")
    print(f"summary in {path}")
    return path


def relative(numerator, denominator):
    if denominator == 0.0:
        return (0.0 if numerator == 0.0 else None), True
    return numerator / denominator, False


def accuracy(out=OUT, tol=TOL, max_iter=MAX_ITER):
    rows = {(r["case"], r["n"], r["method"]): r for r in load_rows(out, tol, max_iter)}
    records = []
    for case, n in sorted({(case, n) for case, n, _ in rows}):
        ref = rows.get((case, n, "primal"))
        problem, K = None, None
        for method in METHODS[1:]:
            alt = rows.get((case, n, method))
            record = {
                "case": case,
                "n": n,
                "method": method,
                "ndof": (alt or ref or {}).get("ndof"),
                "nc": (alt or ref or {}).get("nc"),
                "status": None if alt is None else alt["status"],
                "reference_status": None if ref is None else ref["status"],
                "reference_converged": ref is not None and ref["status"] == "ok",
                "valid": False,
                "config": configuration(case, n, tol, max_iter),
            }
            records.append(record)
            if (
                ref is None
                or alt is None
                or "solution" not in ref
                or "solution" not in alt
            ):
                continue
            a, b = np.load(out / ref["solution"]), np.load(out / alt["solution"])
            same = (
                ref["fingerprint"] == alt["fingerprint"]
                and np.array_equal(a["free"], b["free"])
                and np.array_equal(a["cpos"], b["cpos"])
            )
            record["same_mesh"] = bool(same)
            if not same:
                continue
            if problem is None:
                problem = CASES[case](n)
                assert fingerprint(problem) == ref["fingerprint"]
                K = Stiffness(problem["K"])
            du = b["u"] - a["u"]
            energy, energy_zero = relative(
                float(np.sqrt(du @ (K @ du))), float(np.sqrt(a["u"] @ (K @ a["u"])))
            )
            force, force_zero = relative(
                float(np.linalg.norm(b["z"] - a["z"])), float(np.linalg.norm(a["z"]))
            )
            gap = float(np.max(np.abs(b["g"] - a["g"])))
            record.update(
                {
                    "valid": alt["status"] == "ok" and ref["status"] == "ok",
                    "relative_energy_displacement_error": energy,
                    "zero_reference_energy": energy_zero,
                    "relative_contact_force_error": force,
                    "zero_reference_contact_force": force_zero,
                    "max_abs_gap_error_m": gap,
                    "max_abs_gap_error_over_depth": gap / DEPTH,
                    "same_contact_set": bool(np.array_equal(a["z"] > 0, b["z"] > 0)),
                }
            )
        if problem is not None:
            K.destroy()
            problem["K"].destroy()
    write_json(out / "results" / "accuracy.json", records)
    return records


def write_table(path, header, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def cost_model(rows, family):
    cases = (f"{family}_centered", f"{family}_off_centered")
    mine = [r for r in rows if r["case"] in cases]
    model = {"family": family, "cases": cases, "problems": [], "methods": {}}
    if not mine:
        model["problems"].append(f"{family}: no runs on disk")
        return model
    n = max(r["n"] for r in mine)
    model["n"] = n
    accepted = []
    for method in METHODS:
        pair = {}
        for case in cases:
            row = next(
                (
                    r
                    for r in mine
                    if (r["case"], r["n"], r["method"]) == (case, n, method)
                ),
                None,
            )
            if row is None:
                model["problems"].append(f"{case}/n{n:03d}_{method}: missing")
            elif row["status"] != "ok":
                model["problems"].append(f"{row['key']}: {row['status']}")
            else:
                pair[case] = row
                accepted.append(row)
        if len(pair) < 2:
            continue
        rc, ro = (pair[case] for case in cases)
        setup = [rc["times"]["reusable"], ro["times"]["reusable"]]
        per_load = [rc["times"]["per_load"], ro["times"]["per_load"]]
        measured = [rc["times"]["end_to_end"], ro["times"]["end_to_end"]]
        C, V = float(np.mean(setup)), float(np.mean(per_load))
        model["methods"][method] = {
            "keys": [rc["key"], ro["key"]],
            "setup_s": setup,
            "per_load_s": per_load,
            "C_s": C,
            "V_s": V,
            "mean_end_to_end_s": float(np.mean(measured)),
            "T1_minus_mean_end_to_end_s": C + V - float(np.mean(measured)),
            "mean_unassigned_s": float(
                np.mean([rc["times"]["other"], ro["times"]["other"]])
            ),
        }
    if len({r["fingerprint"] for r in accepted}) > 1:
        model["problems"].append(f"{family} n={n}: records come from different meshes")
    if accepted:
        r = accepted[0]
        model.update(
            {
                "subdivisions": r["subdivisions"],
                "ndof": r["ndof"],
                "nc": r["nc"],
                "total_nodes": r["total_nodes"],
                "nc_over_nodes": r["nc_over_nodes"],
            }
        )
    model["complete"] = not model["problems"] and len(model["methods"]) == len(METHODS)
    crossings = []
    names = list(model["methods"])
    for j, a in enumerate(names):
        for b in names[j + 1 :]:
            ma, mb = model["methods"][a], model["methods"][b]
            if ma["V_s"] != mb["V_s"]:
                L = (mb["C_s"] - ma["C_s"]) / (ma["V_s"] - mb["V_s"])
                if L > 0:
                    crossings.append({"methods": [a, b], "L": L})
    model["crossings"] = crossings
    return model


def plot_repeated_loading(rows, out, loadings, plt):
    lo, hi = loadings
    L = np.arange(lo, hi + 1)
    fig, axes = plt.subplots(
        1, 2, figsize=(11.0, 5.2), sharey=True, layout="constrained"
    )
    table, models = [], []
    for ax, family in zip(axes, ("low", "high")):
        model = cost_model(rows, family)
        models.append(model)
        for method, m in model["methods"].items():
            T = m["C_s"] + L * m["V_s"]
            ax.plot(
                L,
                T,
                color=COLORS[method],
                linestyle=LINESTYLES[method],
                linewidth=2,
                label=LABELS[method],
            )
            for l, t in zip(L, T):
                table.append(
                    [
                        family,
                        model["n"],
                        model["ndof"],
                        model["nc"],
                        model["nc_over_nodes"],
                        method,
                        *m["keys"],
                        *m["setup_s"],
                        *m["per_load_s"],
                        m["C_s"],
                        m["V_s"],
                        int(l),
                        t,
                    ]
                )
        if "ndof" in model:
            ax.set_title(
                f"{family} family: N={model['n']}, {tuple(model['subdivisions'])}\n"
                f"{model['ndof']:,} DOFs, Nc={model['nc']}, "
                f"Nc/total nodes={model['nc_over_nodes']:.2%}",
                fontsize="medium",
            )
        else:
            ax.set_title(f"{family} family: no data", fontsize="medium")
        if model["problems"]:
            ax.text(
                0.02,
                0.02,
                "Incomplete:\n" + "\n".join(model["problems"]),
                transform=ax.transAxes,
                fontsize="x-small",
                color="0.3",
                va="bottom",
            )
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_xlabel("Number of loadings L")
        ax.grid(alpha=0.25, which="major")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Estimated total wall time (s)")
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False)
            break
    fig.suptitle(
        "Estimated total wall time vs number of loadings\n"
        r"$T_m(L) = C_m + L\,V_m$, mean of centered and off-centered measurements",
        fontsize="medium",
    )
    target = out / "figures" / "6_repeated_loading"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target.with_suffix(".png"), dpi=200)
    fig.savefig(target.with_suffix(".pdf"))
    plt.close(fig)
    write_table(
        target.with_suffix(".csv"),
        [
            "family",
            "n",
            "ndof",
            "nc",
            "nc_over_nodes",
            "method",
            "key_centered",
            "key_off_centered",
            "setup_centered_s",
            "setup_off_centered_s",
            "per_load_centered_s",
            "per_load_off_centered_s",
            "C_s",
            "V_s",
            "L",
            "T_s",
        ],
        table,
    )
    write_json(target.with_suffix(".json"), {"loadings": [lo, hi], "models": models})
    for model in models:
        print(
            f"{model['family']} family N={model.get('n')}: "
            f"{'complete' if model.get('complete') else 'INCOMPLETE ' + str(model['problems'])}"
        )
        for method, m in model["methods"].items():
            print(
                f"  {method:8s} C={m['C_s']:8.3f} s V={m['V_s']:8.4f} s "
                f"setup={m['setup_s'][0]:.3f}/{m['setup_s'][1]:.3f} "
                f"per-load={m['per_load_s'][0]:.4f}/{m['per_load_s'][1]:.4f} "
                f"T(1)-mean e2e={m['T1_minus_mean_end_to_end_s']:+.1e} s"
            )
    return target.with_suffix(".png")


def plot_results(out=OUT, tol=TOL, max_iter=MAX_ITER, loadings=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D

    rows = load_rows(out, tol, max_iter)
    path = out / "results" / "accuracy.json"
    records = [
        a
        for a in (json.loads(path.read_text()) if path.exists() else [])
        if a.get("config")
        == json.loads(
            json.dumps(configuration(a["case"], a["n"], tol, max_iter), default=plain)
        )
    ]
    saved = []

    def axis(ax, nds, log_x=True):
        if log_x:
            ax.set_xscale("log")
            ax.set_xlim(nds[0] / 1.4, nds[-1] * 1.4)
            ax.set_xticks(nds, [f"{nd:,}" for nd in nds])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Total displacement DOFs")
        ax.grid(alpha=0.25, which="major")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    def finish(fig, case, stem, title, mapping, failed, header, table):
        blank = Line2D([], [], linestyle="none")
        entries = sorted(mapping.items())
        fig.legend(
            [blank] * len(entries),
            [f"{nd:,} → {nc:,}" for nd, nc in entries],
            title="Total DOFs → $N_c$",
            loc="outside lower center",
            ncol=len(entries),
            handlelength=0,
            handletextpad=0,
            columnspacing=1.5,
            frameon=True,
            edgecolor="0.85",
            fontsize="small",
            title_fontsize="small",
        )
        fig.suptitle(f"{case}: {title}")
        if failed:
            fig.text(
                0.01,
                0.01,
                "Failed runs: " + ", ".join(failed),
                fontsize="x-small",
                color="0.3",
            )
        target = out / "figures" / case / stem
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target.with_suffix(".png"), dpi=200)
        fig.savefig(target.with_suffix(".pdf"))
        plt.close(fig)
        write_table(target.with_suffix(".csv"), header, table)
        saved.append(target.with_suffix(".png"))

    def series(ax, ok, methods, getter, label):
        for method in methods:
            pts = sorted((r["ndof"], getter(r)) for r in ok if r["method"] == method)
            pts = [(x, y) for x, y in pts if y is not None]
            ax.plot(
                [x for x, _ in pts],
                [y for _, y in pts],
                label=label(method),
                color=COLORS[method],
                marker=MARKERS[method],
                linestyle=LINESTYLES[method],
                linewidth=2,
                markersize=7,
            )

    for case in CASES:
        crows = [r for r in rows if r["case"] == case]
        if not crows:
            continue
        ok = [r for r in crows if r["status"] == "ok"]
        failed = [r["key"] for r in crows if r["status"] != "ok"]
        mapping = {
            r["ndof"]: (r["subdivisions"][0] + 1) * (r["subdivisions"][1] + 1)
            for r in crows
        }
        nds = sorted(mapping)
        table = [
            [r["n"], r["ndof"], mapping[r["ndof"]], r["method"], r["status"]]
            for r in sorted(
                crows, key=lambda r: (r["ndof"], METHODS.index(r["method"]))
            )
        ]
        by_key = {(r["ndof"], r["method"]): r for r in ok}

        def column(getter):
            return [
                [
                    *row,
                    (
                        getter(by_key[(row[1], row[3])])
                        if (row[1], row[3]) in by_key
                        else ""
                    ),
                ]
                for row in table
            ]

        base = ["n", "ndof", "nc", "method", "status"]

        fig, ax = plt.subplots(figsize=(6.6, 5.0), layout="constrained")
        series(ax, ok, METHODS, lambda r: r["times"]["end_to_end"], lambda m: LABELS[m])
        ax.set_yscale("log")
        ax.set_ylabel("End-to-end wall time (s)")
        axis(ax, nds)
        ax.legend(frameon=False)
        finish(
            fig,
            case,
            "1_end_to_end_time",
            "end-to-end wall time",
            mapping,
            failed,
            base + ["end_to_end_s"],
            column(lambda r: r["times"]["end_to_end"]),
        )

        fig, axes = plt.subplots(
            2, 2, figsize=(11.0, 8.4), sharey=True, layout="constrained"
        )
        pos = np.arange(len(nds))
        for ax, method in zip(axes.flat, METHODS):
            bottom = np.zeros(len(nds))
            for phase in PHASES[method]:
                values = np.array(
                    [
                        (
                            by_key[(nd, method)]["phases"][phase]
                            if (nd, method) in by_key
                            else 0.0
                        )
                        for nd in nds
                    ]
                )
                if phase == "ascg":
                    color = COLORS[method]
                    label = "Primal ASCG" if method == "primal" else "Dual ASCG"
                else:
                    color, label = PHASE_COLORS[phase], PHASE_LABELS[phase]
                ax.bar(
                    pos,
                    values,
                    0.6,
                    bottom=bottom,
                    color=color,
                    edgecolor="white",
                    linewidth=1.5,
                    label=label,
                )
                bottom += values
            totals = [
                (
                    by_key[(nd, method)]["times"]["end_to_end"]
                    if (nd, method) in by_key
                    else np.nan
                )
                for nd in nds
            ]
            ax.plot(
                pos,
                totals,
                linestyle="none",
                marker="_",
                markersize=24,
                markeredgewidth=2,
                color="0.15",
                label="End-to-end",
            )
            for j, nd in enumerate(nds):
                if (nd, method) not in by_key:
                    ax.text(
                        pos[j], 0, "failed", ha="center", va="bottom", fontsize="small"
                    )
            ax.set_xticks(pos, [f"{nd:,}" for nd in nds])
            ax.set_title(LABELS[method])
            ax.set_ylabel("Time (s)")
            axis(ax, nds, log_x=False)
            ax.grid(axis="x", visible=False)
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(
                handles[::-1],
                labels[::-1],
                frameon=False,
                loc="upper left",
                fontsize="small",
            )
        phases = sorted({p for m in METHODS for p in PHASES[m]})
        finish(
            fig,
            case,
            "2_time_breakdown",
            "time breakdown",
            mapping,
            failed,
            base + [f"{p}_s" for p in phases] + ["end_to_end_s"],
            [
                (
                    [
                        *row,
                        *[r["phases"].get(p, "") for p in phases],
                        r["times"]["end_to_end"],
                    ]
                    if (r := by_key.get((row[1], row[3])))
                    else row
                )
                for row in table
            ],
        )

        fig, ax = plt.subplots(figsize=(6.6, 5.0), layout="constrained")
        series(
            ax,
            ok,
            METHODS,
            lambda r: r["ascg"]["actions"],
            lambda m: f"{LABELS[m]} ({ACTIONS[m]})",
        )
        ax.set_yscale("log")
        ax.set_ylabel("ASCG operator applications")
        axis(ax, nds)
        ax.legend(frameon=False, fontsize="small")
        finish(
            fig,
            case,
            "3_ascg_operator_applications",
            "ASCG operator applications",
            mapping,
            failed,
            base
            + [
                "actions",
                "direction_products",
                "recomputations",
                "iterations",
                "action_kind",
            ],
            [
                (
                    [
                        *row,
                        r["ascg"]["actions"],
                        r["ascg"]["direction_products"],
                        r["ascg"]["recomputations"],
                        r["ascg"]["iterations"],
                        r["ascg"]["action_kind"],
                    ]
                    if (r := by_key.get((row[1], row[3])))
                    else row
                )
                for row in table
            ],
        )

        fig, ax = plt.subplots(figsize=(6.6, 5.0), layout="constrained")
        series(ax, ok, METHODS, lambda r: r["peak_rss_mib"], lambda m: LABELS[m])
        if ok:
            baseline = float(np.median([r["baseline_rss_mib"] for r in ok]))
            ax.axhline(
                baseline,
                color="0.55",
                linewidth=1,
                linestyle=(0, (2, 2)),
                label=f"Post-import baseline ({baseline:.0f} MiB)",
            )
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Peak resident memory (MiB)")
        axis(ax, nds)
        ax.legend(frameon=False)
        finish(
            fig,
            case,
            "4_peak_memory",
            "peak resident memory",
            mapping,
            failed,
            base + ["peak_rss_mib", "baseline_rss_mib"],
            [
                (
                    [*row, r["peak_rss_mib"], r["baseline_rss_mib"]]
                    if (r := by_key.get((row[1], row[3])))
                    else row
                )
                for row in table
            ],
        )

        accs = [a for a in records if a["case"] == case]
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), layout="constrained")
        notes = set()
        omitted = {}
        for a in accs:
            if not a["valid"]:
                omitted.setdefault(a["n"], []).append(LABELS[a["method"]])
        if omitted:
            notes.add(
                "not compared, run or Primal not accepted:\n"
                + "\n".join(f"n={n}: {', '.join(m)}" for n, m in sorted(omitted.items()))
            )
        values = []
        for ax, key, zero_key, title in (
            (
                axes[0],
                "relative_energy_displacement_error",
                "zero_reference_energy",
                "Relative displacement error in the energy norm\n"
                r"$\sqrt{(u-u_p)^T K (u-u_p) / u_p^T K u_p}$",
            ),
            (
                axes[1],
                "relative_contact_force_error",
                "zero_reference_contact_force",
                "Relative contact-force error\n" r"$\|z-z_p\|_2 / \|z_p\|_2$",
            ),
        ):
            for method in METHODS[1:]:
                mine = [a for a in accs if a["method"] == method and a["valid"]]
                if any(a.get(zero_key) for a in mine):
                    notes.add("zero Primal norm, see accuracy.json")
                if any(a.get(key) == 0.0 for a in mine):
                    notes.add("exact zero difference not drawn")
                pts = sorted((a["ndof"], a[key]) for a in mine if a.get(key))
                ax.plot(
                    [x for x, _ in pts],
                    [y for _, y in pts],
                    color=COLORS[method],
                    linestyle=LINESTYLES[method],
                    linewidth=2,
                    marker=MARKERS[method],
                    markersize=7,
                    label=LABELS[method],
                )
                values += [y for _, y in pts]
            ax.set_yscale("log")
            ax.set_ylabel("Relative error")
            ax.set_title(title, fontsize="medium")
            axis(ax, nds)
        if values:
            lo = 10.0 ** np.floor(np.log10(min(values)) - 1)
            hi = 10.0 ** np.ceil(np.log10(max(values)) + 1)
            for ax in axes:
                ax.set_ylim(lo, hi)
                ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=20))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[0].legend(frameon=False)
        if notes:
            axes[1].text(
                0.02,
                0.02,
                "\n".join(sorted(notes)),
                transform=axes[1].transAxes,
                fontsize="small",
                color="0.3",
            )
        finish(
            fig,
            case,
            "5_accuracy",
            "difference from Primal on the same mesh",
            mapping,
            failed,
            [
                "n",
                "ndof",
                "nc",
                "method",
                "status",
                "reference_status",
                "relative_energy_displacement_error",
                "relative_contact_force_error",
                "max_abs_gap_error_m",
                "max_abs_gap_error_over_depth",
                "same_contact_set",
            ],
            [
                [
                    a["n"],
                    a["ndof"],
                    a["nc"],
                    a["method"],
                    a["status"],
                    a["reference_status"],
                    a.get("relative_energy_displacement_error"),
                    a.get("relative_contact_force_error"),
                    a.get("max_abs_gap_error_m"),
                    a.get("max_abs_gap_error_over_depth"),
                    a.get("same_contact_set"),
                ]
                for a in sorted(accs, key=lambda a: (a["ndof"] or 0, a["method"]))
            ],
        )
    saved.append(plot_repeated_loading(rows, out, loadings or LOADINGS, plt))
    return saved


def export_vtk(out=OUT, tol=TOL, max_iter=MAX_ITER):
    from dolfinx.fem import Function
    from dolfinx.io import VTKFile

    rows = load_rows(out, tol, max_iter)
    records = []
    for case in CASES:
        crows = [r for r in rows if r["case"] == case]
        if not crows:
            print(f"{case}: no accepted rows, no VTK export")
            continue
        n = max(r["n"] for r in crows)
        problem = fixed_body(subdivisions(case, n))
        mesh, V = problem["owners"][0], problem["owners"][1]
        mesh_print = fingerprint(problem)
        record = {
            "case": case,
            "n": n,
            "subdivisions": list(problem["subdivisions"]),
            "num_cells": problem["num_cells"],
            "total_nodes": problem["total_nodes"],
            "problems": [],
            "fields": [],
            "resultant_N": {},
            "units": {"displacement": "m", "force": "N, f_c = -E * B^T z"},
        }
        functions = []
        for method in METHODS:
            row = next(
                (r for r in crows if r["n"] == n and r["method"] == method), None
            )
            if row is None or row["status"] != "ok":
                status = "missing" if row is None else row["status"]
                record["problems"].append(f"{case}/n{n:03d}_{method}: {status}")
                continue
            data = np.load(out / row["solution"])
            same = (
                row["fingerprint"] == mesh_print
                and np.array_equal(data["free"], problem["free"])
                and np.array_equal(data["cdofs"], problem["cdofs"])
                and np.array_equal(data["cpos"], problem["cpos"])
            )
            if not same:
                record["problems"].append(f"{row['key']}: mesh or DOF map mismatch")
                continue
            u = Function(V, name=f"u_{method}")
            u.x.array[:] = 0.0
            u.x.array[problem["free"]] = data["u"]
            fc = Function(V, name=f"f_c_{method}")
            fc.x.array[:] = 0.0
            fc.x.array[problem["cdofs"]] = -E * data["z"]
            functions += [u, fc]
            record["fields"] += [u.name, fc.name]
            record["resultant_N"][method] = float(-E * data["z"].sum())
        record["complete"] = not record["problems"] and len(functions) == 2 * len(
            METHODS
        )
        path = out / "vtk" / case / f"n{n}.pvd"
        path.parent.mkdir(parents=True, exist_ok=True)
        if functions:
            with VTKFile(mesh.comm, str(path), "w") as vtk:
                vtk.write_function(functions, 0.0)
            record["path"] = path
        write_json(path.with_suffix(".json"), record)
        problem["K"].destroy()
        records.append(record)
    return records


def verify_vtk(record):
    import xml.etree.ElementTree as ET

    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    path = Path(record["path"])
    files = [d.get("file") for d in ET.parse(path).getroot().iter("DataSet")]
    reader = (
        vtk.vtkXMLPUnstructuredGridReader()
        if files[0].endswith(".pvtu")
        else vtk.vtkXMLUnstructuredGridReader()
    )
    reader.SetFileName(str(path.parent / files[0]))
    reader.Update()
    grid = reader.GetOutput()
    points = vtk_to_numpy(grid.GetPoints().GetData())
    types = np.array([grid.GetCellType(j) for j in range(grid.GetNumberOfCells())])
    data = grid.GetPointData()
    names = [data.GetArrayName(j) for j in range(data.GetNumberOfArrays())]
    arrays = {
        name: vtk_to_numpy(data.GetArray(name))
        for name in names
        if not name.startswith("vtk")
    }
    clamp = np.abs(points[:, 2]) < 1e-12
    check = {
        "time_steps": len(files),
        "cells": int(grid.GetNumberOfCells()),
        "cells_expected": record["num_cells"],
        "hex_cells": bool(np.all(np.isin(types, (12, 72)))),
        "points": int(points.shape[0]),
        "points_expected": record["total_nodes"],
        "fields": sorted(arrays),
        "fields_expected": sorted(record["fields"]),
        "bookkeeping_arrays": sorted(name for name in names if name.startswith("vtk")),
        "three_components": all(
            a.ndim == 2 and a.shape[1] == 3 for a in arrays.values()
        ),
        "clamp_points": int(clamp.sum()),
        "max_clamp_displacement": max(
            float(np.abs(a[clamp]).max())
            for k, a in arrays.items()
            if k.startswith("u_")
        ),
        "resultant": {},
    }
    for method, expected in record["resultant_N"].items():
        total = arrays[f"f_c_{method}"].sum(axis=0)
        check["resultant"][method] = {
            "exported_N": total.tolist(),
            "saved_N": expected,
            "relative_difference": float(abs(total[2] - expected) / abs(expected)),
            "tangential_N": float(np.abs(total[:2]).max()),
        }
    check["passed"] = (
        check["time_steps"] == 1
        and check["cells"] == check["cells_expected"]
        and check["hex_cells"]
        and check["points"] == check["points_expected"]
        and check["fields"] == check["fields_expected"]
        and check["three_components"]
        and check["max_clamp_displacement"] == 0.0
        and all(
            r["relative_difference"] < 1e-12 and r["tangential_N"] == 0.0
            for r in check["resultant"].values()
        )
    )
    return check


def vtk_stage(out=OUT, tol=TOL, max_iter=MAX_ITER):
    for record in export_vtk(out, tol, max_iter):
        state = (
            "complete"
            if record["complete"]
            else "INCOMPLETE " + str(record["problems"])
        )
        if "path" in record:
            record["check"] = verify_vtk(record)
            write_json(Path(record["path"]).with_suffix(".json"), record)
            state += (
                f"; read-back {'passed' if record['check']['passed'] else 'FAILED'}"
            )
        print(
            f"{record['case']} n={record['n']} {tuple(record['subdivisions'])}: {state}"
        )
        print(f"  {record.get('path', 'no dataset written')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meshes", type=int, nargs="+", default=list(MESHES))
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--max-iter", type=int, default=MAX_ITER)
    parser.add_argument("--timeout", type=float, default=TIMEOUT)
    parser.add_argument("--worker", choices=METHODS)
    parser.add_argument("--case", choices=list(CASES))
    parser.add_argument("--n", type=int)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--accuracy", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--loadings", type=int, nargs=2, default=list(LOADINGS))
    parser.add_argument("--vtk", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.table:
        sweep_table(tuple(args.meshes), tuple(args.cases))
        return
    if args.vtk:
        vtk_stage(out, args.tol, args.max_iter)
        return
    if args.worker:
        row = run(args.worker, args.case, args.n, out, args.tol, args.max_iter)
        print(summary_line(row), flush=True)
        return
    if not (args.accuracy or args.plot_only):
        benchmark(
            tuple(args.meshes),
            tuple(args.cases),
            tuple(args.methods),
            out,
            args.tol,
            args.max_iter,
            args.timeout,
        )
    if not args.plot_only:
        accuracy(out, args.tol, args.max_iter)
    for path in plot_results(out, args.tol, args.max_iter, tuple(args.loadings)):
        print(f"saved {path}", flush=True)
    if not (args.accuracy or args.plot_only):
        vtk_stage(out, args.tol, args.max_iter)


if __name__ == "__main__":
    main()
