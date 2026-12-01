import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import csv
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from scipy.linalg import cho_factor, cho_solve, cholesky, eigh, solve_triangular
from dolfinx.mesh import create_box, locate_entities_boundary, meshtags, CellType
from dolfinx.fem import (
    Constant,
    Function,
    functionspace,
    dirichletbc,
    form,
    locate_dofs_topological,
)
from dolfinx.fem.petsc import (
    LinearProblem,
    apply_lifting,
    assemble_matrix,
    assemble_vector,
)
from ufl import (
    FacetNormal,
    Identity,
    Measure,
    TestFunction,
    TrialFunction,
    dx,
    grad,
    inner,
    sym,
    tr,
)

BASE_MESHES = [(20, 20, 5), (30, 30, 5), (40, 40, 5), (60, 60, 5), (80, 80, 5)]
PATCH_CASES = [((40, 40, 5), d) for d in (0.002, 0.005, 0.01, 0.02, 0.04, 0.08)] + [
    ((60, 60, 5), d) for d in (0.002, 0.01, 0.04)
]
SENS_SELECT = ((40, 40, 5), 0.002)
SENS_TEST = [((60, 60, 5), 0.002), ((40, 40, 5), 0.02)]
SENS_RANKS = [5, 10, 20, 50, 100]
SENS_ALPHA_REL = [0.01, 0.1, 1.0, 10.0, 100.0]
SENS_TOP = 3
PROBE_COLS = 100
TRAJECTORY_CASES = [((80, 80, 5), 0.002), ((40, 40, 5), 0.02)]
LENGTH = 1.0
E = 1e9
NU = 0.3
RADIUS = 2.0
INDENTATION = 0.002
TRACTION_Z = 0.0
FACTORIZATION = "lu"
MUMPS_ICNTL = {4: 0, 28: 1, 7: 5, 8: 7, 10: 0, 11: 0, 35: 0, 36: 0, 37: 0}
MUMPS_CNTL = {7: 0.0}
LCP_TOL = 1e-9
CG_TOL = 1e-9
MAX_ITER = 10000
FIXED_TOL = 1e-10
FIXED_MAX_ITER = 5000
NYSTROM_RANK = 50
ALPHA_REL = 1.0
SEED = 17
REPEATS = 2
WARMUP = 3
FULL_DENSE_MAX_NC = 1700
REDUCED_DENSE_MAX = 2500
BLOCK_SIZE = 16
OUT = Path(__file__).resolve().parent.parent / "results" / "pcg_investigation"
COLORS = {
    "cg": "#2a78d6",
    "pcg": "#eb6834",
    "jacobi": "#1baf7a",
    "block": "#eda100",
    "local": "#6250d6",
}
LABELS = {
    "cg": "CG",
    "pcg": "Global Nyström PCG",
    "jacobi": "Jacobi (diag of A_F)",
    "block": f"Block Jacobi (~{BLOCK_SIZE} nodes)",
    "local": "Local Nyström of A_F (rank min(50, |F|))",
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def problem_setup(mesh, material, locate_u, locate_t, locate_c, t0, petsc_options):
    fdim = mesh.topology.dim - 1
    gdim = mesh.geometry.dim
    lmbda = (
        material["E"]
        * material["nu"]
        / ((1.0 + material["nu"]) * (1.0 - 2.0 * material["nu"]))
    )
    mu = material["E"] / (2.0 * (1.0 + material["nu"]))
    V = functionspace(mesh, ("Lagrange", 1, (gdim,)))
    u, v = TrialFunction(V), TestFunction(V)

    def epsilon(w):
        return sym(grad(w))

    def sigma(w):
        return lmbda * tr(epsilon(w)) * Identity(gdim) + 2.0 * mu * epsilon(w)

    f = Constant(mesh, np.zeros(gdim, dtype=PETSc.ScalarType))
    t0 = Constant(mesh, np.asarray(t0, dtype=PETSc.ScalarType))
    u0 = Constant(mesh, np.zeros(gdim, dtype=PETSc.ScalarType))
    tc = Function(V)
    facets = [
        locate_entities_boundary(mesh, fdim, loc)
        for loc in (locate_u, locate_t, locate_c)
    ]
    indices = np.hstack(facets).astype(np.int32)
    values = np.hstack(
        [np.full(f_.size, i, dtype=np.int32) for i, f_ in enumerate(facets)]
    )
    if mesh.comm.allreduce(int(np.unique(indices).size != indices.size)):
        raise ValueError("Gamma_u, Gamma_t and Gamma_c must not share facets.")
    order = np.argsort(indices)
    mt = meshtags(mesh, fdim, indices[order], values[order])
    ds = Measure("ds", domain=mesh, subdomain_data=mt)
    bc = dirichletbc(u0, locate_dofs_topological(V, fdim, facets[0]), V)
    a = inner(sigma(u), epsilon(v)) * dx
    L = inner(f, v) * dx + inner(t0, v) * ds(1) + inner(tc, v) * ds(2)
    problem = LinearProblem(
        a, L, bcs=[bc], petsc_options_prefix="sc_", petsc_options=dict(petsc_options)
    )
    return problem, mt


def boundary_normals(problem, mt, tag):
    V = problem.u.function_space
    mesh = V.mesh
    gdim = mesh.geometry.dim
    dofs = locate_dofs_topological(V, mesh.topology.dim - 1, mt.find(tag), remote=True)
    ds = Measure("ds", domain=mesh, subdomain_data=mt)
    b = assemble_vector(form(inner(FacetNormal(mesh), TestFunction(V)) * ds(tag)))
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    b.ghostUpdate(addv=PETSc.InsertMode.INSERT_VALUES, mode=PETSc.ScatterMode.FORWARD)
    with b.localForm() as local:
        normals = local.array_r.reshape(-1, gdim)[dofs]
    b.destroy()
    norms = np.linalg.norm(normals, axis=1)
    if np.any(norms == 0):
        raise ValueError(f"Boundary tag {tag} has an undefined nodal normal.")
    return dofs, normals / norms[:, None]


class Sc_nn:
    def __init__(self, problem, mt, tag=2):
        self.problem = problem
        self.K = problem.A
        self.ksp = problem.solver
        V = problem.u.function_space
        self.comm = V.mesh.comm
        self.gdim = V.mesh.geometry.dim
        dofs, normals = boundary_normals(problem, mt, tag)
        owned = dofs < V.dofmap.index_map.size_local
        self.dofs_c = dofs[owned]
        self.normals = np.ascontiguousarray(normals[owned], dtype=PETSc.ScalarType)
        self.nc = self.dofs_c.size
        self.applications = 0
        self.K.zeroEntries()
        assemble_matrix(self.K, problem.a, bcs=problem.bcs)
        self.K.assemble()
        prefix = self.ksp.getOptionsPrefix() or ""
        opts = PETSc.Options()
        keys = {f"{prefix}mat_mumps_icntl_{i}": v for i, v in MUMPS_ICNTL.items()}
        keys.update({f"{prefix}mat_mumps_cntl_{i}": v for i, v in MUMPS_CNTL.items()})
        for key, value in keys.items():
            opts[key] = value
        start = perf_counter()
        self.ksp.setOperators(self.K)
        self.ksp.setErrorIfNotConverged(True)
        self.ksp.setUp()
        self.factor_s = perf_counter() - start
        for key in keys:
            del opts[key]
        F = self.ksp.getPC().getFactorMatrix()
        self.icntl = {i: int(F.getMumpsIcntl(i)) for i in MUMPS_ICNTL}
        self.cntl = {i: float(F.getMumpsCntl(i)) for i in MUMPS_CNTL}
        if self.icntl != MUMPS_ICNTL or self.cntl != MUMPS_CNTL:
            raise RuntimeError(
                f"MUMPS changed the requested controls: {self.icntl} {self.cntl}"
            )
        self.f = self.K.createVecLeft()
        self.u = self.K.createVecRight()
        self.f.set(0.0)
        self.fc = np.empty_like(self.normals)

    def __matmul__(self, fc_n):
        np.multiply(
            np.asarray(fc_n, dtype=PETSc.ScalarType)[:, None], self.normals, out=self.fc
        )
        self.f.array_w.reshape(-1, self.gdim)[self.dofs_c] = self.fc
        self.ksp.solve(self.f, self.u)
        self.applications += 1
        uc = self.u.array_r.reshape(-1, self.gdim)[self.dofs_c]
        return np.einsum("ij,ij->i", uc, self.normals)

    def destroy(self):
        self.f.destroy()
        self.u.destroy()


class ScaledOperator:
    def __init__(self, M, factor):
        self.M = M
        self.factor = factor
        self.n = M.nc

    def __matmul__(self, z):
        return self.factor * (self.M @ z)


class Restricted:
    def __init__(self, M, fidx):
        self.M = M
        self.fidx = fidx
        self.n = fidx.size
        self.full = np.zeros(M.n)

    def __matmul__(self, x):
        self.full[self.fidx] = x
        return (self.M @ self.full)[self.fidx]


class NystromPC:
    def __init__(self, U, lam, alpha):
        self.U = U
        self.lam = lam
        self.alpha = alpha
        self.rank = U.shape[1]
        self.G = U.T @ U
        self.reset()

    def reset(self):
        self.free = None
        self.updates = 0
        self.update_s = 0.0
        self.applications = 0

    def set_free(self, free):
        if self.free is not None and np.array_equal(free, self.free):
            return False
        start = perf_counter()
        self.free = free.copy()
        self.fidx = np.flatnonzero(free)
        self.UF = np.ascontiguousarray(self.U[self.fidx])
        if 2 * self.fidx.size <= free.size:
            gram = self.UF.T @ self.UF
        else:
            UA = self.U[~free]
            gram = self.G - UA.T @ UA
        self.factor = cho_factor(np.eye(self.rank) + gram / self.alpha, lower=True)
        self.updates += 1
        self.update_s += perf_counter() - start
        return True

    def solve(self, rf):
        self.applications += 1
        y = cho_solve(self.factor, self.UF.T @ rf, check_finite=False)
        return (rf - self.UF @ y / self.alpha) / self.alpha

    def dense(self):
        return self.alpha * np.eye(self.fidx.size) + self.UF @ self.UF.T

    def nbytes(self):
        return self.U.nbytes + self.lam.nbytes + self.G.nbytes


def probes(n):
    return np.random.default_rng(SEED).standard_normal((n, PROBE_COLS))


def build_nystrom(M, rank, alpha_rel, G):
    n = M.n
    rank = min(rank, n)
    eps = np.finfo(np.float64).eps
    start = perf_counter()
    Om, _ = np.linalg.qr(G[:, :rank])
    Y = np.empty_like(Om)
    for j in range(rank):
        Y[:, j] = M @ Om[:, j]
    probe_s = perf_counter() - start
    start = perf_counter()
    nu = np.sqrt(n) * eps * np.linalg.norm(Y)
    Y += nu * Om
    C = Om.T @ Y
    L = cholesky(0.5 * (C + C.T), lower=True)
    B = solve_triangular(L, Y.T, lower=True, check_finite=False).T
    Q, R = np.linalg.qr(B)
    W, s, _ = np.linalg.svd(R)
    lam = np.maximum(s * s - nu, 0.0)
    keep = lam > 10.0 * eps * lam[0]
    lam = lam[keep]
    U = np.ascontiguousarray((Q @ W[:, keep]) * np.sqrt(lam))
    pc = NystromPC(U, lam, alpha_rel * float(lam[-1]))
    factor_s = perf_counter() - start
    return pc, {
        "probe_s": probe_s,
        "factor_s": factor_s,
        "setup_s": probe_s + factor_s,
        "setup_matvecs": rank,
        "rank_requested": rank,
        "rank": int(lam.size),
        "alpha_rel": alpha_rel,
        "alpha": pc.alpha,
        "lambda_max": float(lam[0]),
        "lambda_r": float(lam[-1]),
        "memory_bytes": pc.nbytes(),
    }


def gpcg(M, q, pc=None, tol=LCP_TOL, cg_tol=CG_TOL, max_iter=MAX_ITER, snapshots=False):
    n = q.size
    eps = np.finfo(np.float64).eps
    z = np.zeros(n)
    count = dict(
        matvec_count=0,
        cg_iterations=0,
        cg_phases=0,
        active_set_changes=0,
        active_set_nodes=0,
        releases=0,
        additions=0,
        zero_steps=0,
        snap_restarts=0,
    )
    prof = dict(cg_s=0.0, pc_update_s=0.0)
    events, phases, snaps, ratios = [], [], [], []
    released = np.zeros(n, dtype=np.int64)
    readded = 0
    seen = set()
    repeated = 0
    since = 0
    last_end = "start"

    def inf(v):
        return float(np.max(np.abs(v), initial=0.0))

    def apply(x):
        count["matvec_count"] += 1
        return M @ x

    def precondition(r, out):
        if pc is None:
            out[:] = r
        else:
            out.fill(0.0)
            out[pc.fidx] = pc.solve(r[pc.fidx])

    def event(kind, entering, leaving, zero):
        nonlocal since
        nfree = int(n - np.count_nonzero(active))
        events.append(
            dict(
                kind=kind,
                free=nfree,
                active=n - nfree,
                entering=entering,
                leaving=leaving,
                cg_iterations_since=since,
                previous_phase_end=last_end,
                zero_step=zero,
                residual=inf(np.minimum(z, w)) / (1.0 + inf(z) + inf(w)),
            )
        )
        since = 0

    w = apply(z) + q
    fresh = True
    active = (z == 0.0) & (w >= 0.0)
    r, s, d = np.empty(n), np.empty(n), np.empty(n)
    breakdown = False
    work = 0
    while work < max_iter:
        scale = 1.0 + inf(z) + inf(w)
        if inf(np.minimum(z, w)) <= tol * scale:
            if fresh:
                break
            w = apply(z) + q
            fresh = True
            continue
        np.negative(w, out=r)
        r[active] = 0.0
        if inf(r) <= cg_tol * scale:
            candidates = np.where(active & (w < -tol * scale), w, np.inf)
            j = int(np.argmin(candidates)) if n else 0
            if n == 0 or not np.isfinite(candidates[j]):
                if fresh:
                    break
                w = apply(z) + q
                fresh = True
                continue
            active[j] = False
            released[j] += 1
            count["active_set_changes"] += 1
            count["active_set_nodes"] += 1
            count["releases"] += 1
            work += 1
            event("release", 1, 0, False)
            continue
        free = ~active
        key = free.tobytes()
        repeated += key in seen
        seen.add(key)
        if snapshots:
            fidx = np.flatnonzero(free)
            snaps.append({"fidx": fidx, "rhs": r[fidx].copy(), "z": z[fidx].copy()})
        if pc is not None:
            start = perf_counter()
            pc.set_free(free)
            prof["pc_update_s"] += perf_counter() - start
        cg_start = perf_counter()
        count["cg_phases"] += 1
        phase = dict(
            free=int(np.count_nonzero(free)),
            iterations=0,
            end="max_iter",
            first_step_blocked=False,
            zero_step=False,
        )
        precondition(r, s)
        rho = float(r @ s)
        if not np.isfinite(rho) or rho <= 0.0:
            breakdown = True
        else:
            d[:] = s
        while not breakdown and work < max_iter:
            d[active] = 0.0
            Md = apply(d)
            curvature = float(d @ Md)
            if not np.isfinite(curvature) or curvature <= 0.0:
                breakdown = True
                break
            alpha_cg = rho / curvature
            decreasing = d < 0.0
            alpha_max = float(np.min(-z[decreasing] / d[decreasing], initial=np.inf))
            alpha = min(alpha_cg, alpha_max)
            if alpha < 0.0 or not np.isfinite(alpha):
                breakdown = True
                break
            if alpha == 0.0:
                count["zero_steps"] += 1
                phase["zero_step"] = True
            z += alpha * d
            w += alpha * Md
            fresh = False
            count["cg_iterations"] += 1
            phase["iterations"] += 1
            since += 1
            work += 1
            zero_tol = 1000.0 * eps * max(1.0, inf(z))
            if np.any(z < -zero_tol):
                breakdown = True
                break
            hit_boundary = np.isfinite(alpha_max) and alpha_max <= alpha_cg
            snap = z < 0.0
            if hit_boundary:
                hit = (z <= zero_tol) & decreasing
                active[hit] = True
                snap |= hit
                nhit = int(np.count_nonzero(hit))
                readded += int(np.count_nonzero(hit & (released > 0)))
                count["active_set_changes"] += 1
                count["additions"] += 1
                count["active_set_nodes"] += nhit
                ratios.append(alpha_max / alpha_cg)
                phase["end"] = "blocked"
                phase["first_step_blocked"] = phase["iterations"] == 1
            changed = bool(np.any(z[snap] != 0.0))
            z[snap] = 0.0
            if changed:
                w = apply(z) + q
                fresh = True
            if hit_boundary:
                last_end = "blocked"
                event("block", 0, nhit, alpha == 0.0)
                break
            np.negative(w, out=r)
            r[active] = 0.0
            if inf(r) <= cg_tol * (1.0 + inf(z) + inf(w)):
                phase["end"] = "converged"
                break
            if changed:
                phase["end"] = "snap_restart"
                count["snap_restarts"] += 1
                break
            precondition(r, s)
            rho_new = float(r @ s)
            if not np.isfinite(rho_new) or rho_new <= 0.0:
                breakdown = True
                break
            d *= rho_new / rho
            d += s
            rho = rho_new
        if breakdown:
            phase["end"] = "breakdown"
        if phase["end"] != "blocked":
            last_end = phase["end"]
        phases.append(phase)
        prof["cg_s"] += perf_counter() - cg_start
        if breakdown:
            break
    if not fresh:
        w = apply(z) + q
    rel = inf(np.minimum(z, w)) / (1.0 + inf(z) + inf(w))
    info = dict(
        count,
        **prof,
        converged=bool(not breakdown and rel <= tol),
        numerical_breakdown=breakdown,
        rel_residual=rel,
        pc_applications=0 if pc is None else pc.applications,
        pc_updates=0 if pc is None else pc.updates,
        blocked_first_step_phases=sum(p["first_step_blocked"] for p in phases),
        converged_phases=sum(p["end"] == "converged" for p in phases),
        nodes_released_more_than_once=int(np.count_nonzero(released > 1)),
        max_releases_per_node=int(released.max(initial=0)),
        readded_after_release=readded,
        repeated_free_sets=repeated,
        truncation_ratio_median=float(np.median(ratios)) if ratios else None,
        truncation_ratio_min=float(np.min(ratios)) if ratios else None,
    )
    return z, w, active, info, {"events": events, "phases": phases, "snapshots": snaps}


def mesh_case(shape):
    comm = MPI.COMM_WORLD
    L = LENGTH
    atol = 1e-10 * L
    start = perf_counter()
    mesh = create_box(
        comm, [[0.0, 0.0, 0.0], [L, L, L]], list(shape), CellType.hexahedron
    )
    problem, mt = problem_setup(
        mesh,
        {"E": E, "nu": NU},
        lambda x: np.isclose(x[2], 0.0, rtol=0.0, atol=atol),
        lambda x: np.isclose(x[1], L, rtol=0.0, atol=atol)
        & ((x[0] - L / 2) ** 2 + (x[2] - L / 2) ** 2 <= (0.2 * L) ** 2),
        lambda x: np.isclose(x[2], L, rtol=0.0, atol=atol),
        [0.0, 0.0, TRACTION_Z],
        {
            "ksp_type": "preonly",
            "pc_type": FACTORIZATION,
            "pc_factor_mat_solver_type": "mumps",
        },
    )
    Sc = Sc_nn(problem, mt)
    V = problem.u.function_space
    x_c = V.tabulate_dof_coordinates()[Sc.dofs_c, : Sc.gdim]
    b = assemble_vector(problem.L)
    apply_lifting(b, [problem.a], bcs=[problem.bcs])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    for bc in problem.bcs:
        bc.set(b.array_w)
    u_t = Function(V)
    Sc.ksp.solve(b, u_t.x.petsc_vec)
    b.destroy()
    un_t = np.sum(u_t.x.array.reshape(-1, Sc.gdim)[Sc.dofs_c] * Sc.normals, axis=1)
    M = ScaledOperator(Sc, E * L / Sc.nc)
    probe = 1.0 + 0.2 * np.cos(2 * np.pi * x_c[:, 0] / L)
    for _ in range(WARMUP):
        M @ probe
    return {
        "shape": list(shape),
        "Sc": Sc,
        "M": M,
        "x_c": x_c,
        "un_t": un_t,
        "nc": Sc.nc,
        "ndofs": V.dofmap.index_map.size_global * V.dofmap.index_map_bs,
        "setup_s": perf_counter() - start,
        "factor_s": Sc.factor_s,
        "icntl": Sc.icntl,
        "cntl": Sc.cntl,
        "blr_disabled": Sc.icntl[35] == 0 and Sc.cntl[7] == 0.0,
    }


def loaded(mc, indentation, radius=RADIUS):
    L = LENGTH
    x_c = mc["x_c"]
    g0 = ((x_c[:, 0] - L / 2) ** 2 + (x_c[:, 1] - L / 2) ** 2) / (
        2.0 * radius
    ) - indentation
    g_t = g0 - mc["un_t"]
    return dict(
        mc,
        indentation=indentation,
        radius=radius,
        g_t=g_t,
        gap_scale=indentation,
        force_scale=E * L * indentation / mc["nc"],
        q=g_t / indentation,
    )


def meta(case):
    return {
        k: case[k]
        for k in (
            "shape",
            "ndofs",
            "nc",
            "factor_s",
            "icntl",
            "cntl",
            "blr_disabled",
            "indentation",
            "radius",
        )
    }


def solve(case, pc=None, snapshots=False):
    Sc = case["Sc"]
    before = Sc.applications
    if pc is not None:
        pc.reset()
    start = perf_counter()
    z, w, active, info, log = gpcg(case["M"], case["q"], pc=pc, snapshots=snapshots)
    info["lcp_s"] = perf_counter() - start
    info["other_s"] = info["lcp_s"] - info["cg_s"] - info["pc_update_s"]
    info["counters_verified"] = bool(
        Sc.applications - before == info["matvec_count"]
        and (pc is None or pc.applications == info["pc_applications"])
    )
    return z, info, log


def contact_check(case, z):
    p = case["force_scale"] * z
    g = case["g_t"] + case["Sc"] @ p
    w = g / case["gap_scale"]
    zn, wn = np.max(np.abs(z)), np.max(np.abs(w))
    return (
        p,
        g,
        {
            "residual_true": float(np.max(np.abs(np.minimum(z, w))) / (1.0 + zn + wn)),
            "complementarity_max": float(np.max(np.abs(z * w))),
            "min_force_scaled": float(z.min()),
            "min_gap_scaled": float(w.min()),
            "contact_nodes": int(np.count_nonzero(z > 0.0)),
            "total_force_N": float(p.sum()),
        },
    )


def compare(case, z_ref, z):
    p_ref, g_ref, check_ref = contact_check(case, z_ref)
    p, g, check = contact_check(case, z)
    return (
        check_ref,
        check,
        {
            "e_p": float(np.linalg.norm(p - p_ref) / np.linalg.norm(p_ref)),
            "e_g": float(np.max(np.abs(g - g_ref)) / case["gap_scale"]),
        },
    )


def contact_pair(
    case, rank=NYSTROM_RANK, alpha_rel=ALPHA_REL, repeats=REPEATS, G=None, cg=None
):
    G = probes(case["nc"]) if G is None else G
    runs, builds = [], []
    for _ in range(repeats):
        if cg is None:
            runs.append(("cg",) + solve(case))
        pc, setup = build_nystrom(case["M"], rank, alpha_rel, G)
        builds.append(setup)
        runs.append(("pcg",) + solve(case, pc))
    out = {}
    for method in ("cg", "pcg"):
        sel = [r for r in runs if r[0] == method]
        if not sel:
            out[method] = cg
            continue
        info = dict(sel[-1][2])
        for key in ("lcp_s", "cg_s", "pc_update_s", "other_s"):
            info[key] = float(np.median([r[2][key] for r in sel]))
            info[key + "_all"] = [r[2][key] for r in sel]
        info["deterministic"] = all(
            r[2]["cg_iterations"] == info["cg_iterations"] for r in sel
        )
        info["z"] = sel[-1][1]
        info["log"] = sel[-1][3]
        out[method] = info
    setup = dict(builds[-1])
    setup["setup_s"] = float(np.median([b["setup_s"] for b in builds]))
    setup["setup_s_all"] = [b["setup_s"] for b in builds]
    out["setup"] = setup
    ref, chk, val = compare(case, out["cg"]["z"], out["pcg"]["z"])
    out["validation"] = dict(val, cg=ref, pcg=chk)
    out["speedup_cg_time"] = out["cg"]["cg_s"] / out["pcg"]["cg_s"]
    out["speedup_end_to_end"] = out["cg"]["lcp_s"] / (
        out["pcg"]["lcp_s"] + setup["setup_s"]
    )
    out["valid"] = bool(
        out["cg"]["converged"]
        and out["pcg"]["converged"]
        and out["cg"]["counters_verified"]
        and out["pcg"]["counters_verified"]
        and case["blr_disabled"]
        and ref["residual_true"] <= 10 * LCP_TOL
        and chk["residual_true"] <= 10 * LCP_TOL
    )
    out["pc"] = pc
    return out


def public(info):
    return {k: v for k, v in info.items() if k not in ("z", "log")}


def reduced_matrix(M, fidx):
    R = Restricted(M, fidx)
    m = fidx.size
    A = np.empty((m, m))
    e = np.zeros(m)
    start = perf_counter()
    for j in range(m):
        e[j] = 1.0
        A[:, j] = R @ e
        e[j] = 0.0
    seconds = perf_counter() - start
    asym = float(np.linalg.norm(A - A.T) / np.linalg.norm(A))
    return 0.5 * (A + A.T), {"matvecs": m, "seconds": seconds, "asymmetry": asym}


def stats(prefix, ev):
    med = np.median(ev)
    cond = ev[-1] / ev[0]
    return {
        f"{prefix}_min": float(ev[0]),
        f"{prefix}_max": float(ev[-1]),
        f"{prefix}_cond": float(cond),
        f"{prefix}_log10_std": float(np.std(np.log10(ev))),
        f"{prefix}_within_2x_median": float(np.mean((ev >= med / 2) & (ev <= 2 * med))),
        f"{prefix}_cg_bound": int(
            np.ceil(0.5 * np.sqrt(cond) * np.log(2.0 / FIXED_TOL))
        ),
    }


def spectral(AF, MF=None, UF=None, alpha=None):
    lam = np.linalg.eigvalsh(AF)
    out = {"n": int(AF.shape[0]), **stats("A", lam), "eig_A": lam}
    if MF is not None:
        mu = eigh(AF, MF, eigvals_only=True, driver="gv")
        out.update(stats("PA", mu))
        out["eig_PA"] = mu
        out["cond_ratio"] = out["PA_cond"] / out["A_cond"]
    if UF is not None:
        Err = AF - UF @ UF.T
        e = np.linalg.eigvalsh(Err)
        sv = np.linalg.svd(UF, compute_uv=False)
        out.update(
            {
                "nystrom_rel_err_2": float(np.max(np.abs(e)) / lam[-1]),
                "nystrom_rel_err_F": float(np.linalg.norm(Err) / np.linalg.norm(AF)),
                "nystrom_residual_min_eig_rel": float(e[0] / lam[-1]),
                "eff_rank_above_alpha": int(np.count_nonzero(sv**2 > alpha)),
                "stable_rank": float(np.sum(sv**2) / sv[0] ** 2) if sv[0] > 0 else 0.0,
                "UF_sigma2_max_over_alpha": float(sv[0] ** 2 / alpha),
                "alpha_over_lambda_max_A": float(alpha / lam[-1]),
                "alpha_over_lambda_min_A": float(alpha / lam[0]),
            }
        )
    return out


def rhs_content(AF, b, prec):
    lam, V = np.linalg.eigh(AF)
    c = (V.T @ b) ** 2
    c /= c.sum()
    s = prec(b)
    cs = (V.T @ s) ** 2
    cs /= cs.sum()
    return {
        "top1": float(c[-1]),
        "top3": float(c[-3:].sum()),
        "bottom_half": float(c[: c.size // 2].sum()),
        "modes_b": int(np.count_nonzero(c > 1e-16)),
        "modes_Minv_b": int(np.count_nonzero(cs > 1e-16)),
    }


def fixed_pcg(M, fidx, b, prec=None, tol=FIXED_TOL, max_iter=FIXED_MAX_ITER):
    A = Restricted(M, fidx)
    Sc = M.M
    before = Sc.applications
    napp = 0
    start = perf_counter()
    x = np.zeros(b.size)
    r = b.copy()
    bn = np.linalg.norm(b)
    s = r if prec is None else prec(r)
    napp += prec is not None
    rho = float(r @ s)
    d = s.copy()
    X = [x.copy()]
    converged = False
    for _ in range(max_iter):
        Ad = A @ d
        curvature = float(d @ Ad)
        if curvature <= 0.0:
            break
        a = rho / curvature
        x += a * d
        r -= a * Ad
        X.append(x.copy())
        if np.linalg.norm(r) <= tol * bn:
            converged = True
            break
        s = r if prec is None else prec(r)
        napp += prec is not None
        rho_new = float(r @ s)
        if rho_new <= 0.0:
            break
        d *= rho_new / rho
        d += s
        rho = rho_new
    seconds = perf_counter() - start
    return {
        "iterations": len(X) - 1,
        "matvecs": Sc.applications - before,
        "pc_applications": napp,
        "seconds": seconds,
        "converged": converged,
        "X": np.array(X),
    }


def histories(AF, b, X):
    R = b[None, :] - X @ AF
    res = np.linalg.norm(R, axis=1) / np.linalg.norm(b)
    xs = cho_solve(cho_factor(AF), b)
    Ex = xs[None, :] - X
    energy = np.sqrt(
        np.maximum(np.einsum("ij,jk,ik->i", Ex, AF, Ex), 0.0) / (xs @ AF @ xs)
    )
    return res, energy


def first_hit(res, tol):
    hit = np.flatnonzero(res <= tol)
    return int(hit[0]) if hit.size else None


def fixed_compare(case, fidx, AF, b, precs):
    out = {}
    for name, prec in precs.items():
        run = fixed_pcg(case["M"], fidx, b, prec)
        res, energy = histories(AF, b, run.pop("X"))
        out[name] = dict(
            run,
            true_residual=res,
            energy_error=energy,
            iterations_true_1e6=first_hit(res, 1e-6),
            iterations_true_tol=first_hit(res, FIXED_TOL),
            final_true_residual=float(res[-1]),
        )
    return out


def representative_sets(case, snaps, z):
    k = len(snaps)
    picks = (
        [("first", 0), ("intermediate", k // 2), ("before_convergence", k - 1)]
        if k
        else []
    )
    sets = [
        {
            "label": label,
            "phase": i,
            "fidx": snaps[i]["fidx"],
            "rhs": snaps[i]["rhs"],
            "z": snaps[i]["z"],
        }
        for label, i in picks
    ]
    F = np.flatnonzero(z > 0.0)
    sets.append(
        {
            "label": "final_contact",
            "phase": None,
            "fidx": F,
            "rhs": -case["q"][F],
            "z": None,
        }
    )
    keys = {}
    for s in sets:
        key = s["fidx"].tobytes()
        s["same_as"] = keys.get(key)
        keys.setdefault(key, s["label"])
    return sets


def first_direction_test(case, snaps, pc, final):
    out = {
        "phases": len(snaps),
        "cg_blocked": 0,
        "pcg_blocked": 0,
        "cg_zero": 0,
        "pcg_zero": 0,
        "cg_zero_step_nodes": 0,
        "pcg_zero_step_nodes": 0,
        "cg_zero_step_nodes_in_final": 0,
        "pcg_zero_step_nodes_in_final": 0,
    }
    n = case["nc"]
    for snap in snaps:
        fidx, rf, zf = snap["fidx"], snap["rhs"], snap["z"]
        free = np.zeros(n, dtype=bool)
        free[fidx] = True
        pc.set_free(free)
        A = Restricted(case["M"], fidx)
        for name, d in (("cg", rf), ("pcg", pc.solve(rf))):
            alpha_cg = float(rf @ d) / float(d @ (A @ d))
            neg = d < 0.0
            alpha_max = float(np.min(-zf[neg] / d[neg], initial=np.inf))
            out[f"{name}_blocked"] += int(alpha_max <= alpha_cg)
            out[f"{name}_zero"] += int(alpha_max == 0.0)
            if alpha_max == 0.0:
                stuck = fidx[neg & (zf == 0.0)]
                out[f"{name}_zero_step_nodes"] += int(stuck.size)
                out[f"{name}_zero_step_nodes_in_final"] += int(
                    np.count_nonzero(final[stuck])
                )
    return out


def blocks(xy, size):
    m = xy.shape[0]
    k = max(1, int(round(np.sqrt(m / size))))
    lo, hi = xy.min(0), xy.max(0)
    cell = np.minimum(((xy - lo) / np.maximum(hi - lo, 1e-300) * k).astype(int), k - 1)
    key = cell[:, 0] * k + cell[:, 1]
    return [np.flatnonzero(key == v) for v in np.unique(key)]


def local_preconditioners(case, fidx, AF, af_cost):
    m = fidx.size
    diag = np.diag(AF).copy()
    start = perf_counter()
    parts = blocks(case["x_c"][fidx, :2], BLOCK_SIZE)
    factors = [cho_factor(AF[np.ix_(p, p)], lower=True) for p in parts]
    block_s = perf_counter() - start

    def block_apply(r):
        y = np.empty_like(r)
        for p, f in zip(parts, factors):
            y[p] = cho_solve(f, r[p], check_finite=False)
        return y

    MB = np.zeros((m, m))
    for p in parts:
        MB[np.ix_(p, p)] = AF[np.ix_(p, p)]
    rank = min(NYSTROM_RANK, m)
    local, setup = build_nystrom(
        Restricted(case["M"], fidx), rank, ALPHA_REL, probes(m)
    )
    local.set_free(np.ones(m, dtype=bool))
    precs = {"jacobi": lambda r: r / diag, "block": block_apply, "local": local.solve}
    dense = {"jacobi": np.diag(diag), "block": MB, "local": local.dense()}
    costs = {
        "jacobi": {
            "setup_matvecs": af_cost["matvecs"],
            "setup_s": af_cost["seconds"],
            "note": "explicit A_F columns",
        },
        "block": {
            "setup_matvecs": af_cost["matvecs"],
            "setup_s": af_cost["seconds"] + block_s,
            "blocks": len(parts),
            "note": "explicit A_F columns + block Cholesky",
        },
        "local": {
            "setup_matvecs": setup["setup_matvecs"],
            "setup_s": setup["setup_s"],
            "rank": setup["rank"],
            "note": "matrix-free Nyström of the restricted operator",
        },
    }
    return precs, dense, costs


def local_vs_global(case, label, fidx, AF, af_cost, b, pc, pc_setup):
    free = np.zeros(case["nc"], dtype=bool)
    free[fidx] = True
    pc.set_free(free)
    precs, dense, costs = local_preconditioners(case, fidx, AF, af_cost)
    precs = {"cg": None, "pcg": pc.solve, **precs}
    dense = {"pcg": pc.dense(), **dense}
    costs = {
        "cg": {"setup_matvecs": 0, "setup_s": 0.0},
        "pcg": {
            "setup_matvecs": pc_setup["setup_matvecs"],
            "setup_s": pc_setup["setup_s"],
            "note": "global Nyström restricted to F",
        },
        **costs,
    }
    runs = fixed_compare(case, fidx, AF, b, precs)
    out = {"label": label, "n": int(fidx.size), "methods": {}}
    for name in precs:
        spec = spectral(AF, dense.get(name))
        cond = spec["PA_cond"] if name in dense else spec["A_cond"]
        out["methods"][name] = dict(runs[name], cond=cond, **costs[name])
    return out


def strip(obj):
    if isinstance(obj, dict):
        return {
            k: strip(v)
            for k, v in obj.items()
            if k not in ("fidx", "rhs", "z", "pc", "log", "snapshots")
        }
    if isinstance(obj, (list, tuple)):
        return [strip(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def run_base(shape):
    mc = mesh_case(shape)
    case = loaded(mc, INDENTATION)
    n = case["nc"]
    G = probes(n)
    z_cg, cg, log_cg = solve(case, snapshots=True)
    pc, setup = build_nystrom(case["M"], NYSTROM_RANK, ALPHA_REL, G)
    z_pcg, pcg, log_pcg = solve(case, pc)
    ref, chk, val = compare(case, z_cg, z_pcg)
    record = {
        "case": meta(case),
        "nystrom": setup,
        "cg": cg,
        "pcg": pcg,
        "validation": dict(val, cg=ref, pcg=chk),
        "trajectory": {
            "cg": {k: log_cg[k] for k in ("events", "phases")},
            "pcg": {k: log_pcg[k] for k in ("events", "phases")},
        },
        "sets": [],
        "full": None,
    }
    record["valid"] = bool(
        cg["converged"]
        and pcg["converged"]
        and cg["counters_verified"]
        and pcg["counters_verified"]
        and case["blr_disabled"]
    )
    record["first_direction"] = first_direction_test(
        case, log_cg["snapshots"], pc, z_cg > 0.0
    )
    cache = {}
    for s in representative_sets(case, log_cg["snapshots"], z_cg):
        fidx = s["fidx"]
        key = fidx.tobytes()
        if key not in cache:
            cache[key] = reduced_matrix(case["M"], fidx)
        AF, cost = cache[key]
        free = np.zeros(n, dtype=bool)
        free[fidx] = True
        pc.set_free(free)
        entry = {
            "label": s["label"],
            "phase": s["phase"],
            "same_as": s["same_as"],
            "n": int(fidx.size),
            "dense_cost": cost,
            "spectral": spectral(AF, pc.dense(), pc.UF, pc.alpha),
            "fixed": {},
        }
        rng = np.random.default_rng([SEED, 1, fidx.size])
        entry["rhs_content"] = {}
        for rhs_name, b in (
            ("contact", s["rhs"]),
            ("random", rng.standard_normal(fidx.size)),
        ):
            entry["fixed"][rhs_name] = fixed_compare(
                case, fidx, AF, b, {"cg": None, "pcg": pc.solve}
            )
            entry["rhs_content"][rhs_name] = rhs_content(AF, b, pc.solve)
        if s["label"] == "final_contact":
            entry["local_vs_global"] = local_vs_global(
                case, s["label"], fidx, AF, cost, s["rhs"], pc, setup
            )
        record["sets"].append(entry)
    if n <= FULL_DENSE_MAX_NC:
        A, cost = reduced_matrix(case["M"], np.arange(n))
        pc.set_free(np.ones(n, dtype=bool))
        record["full"] = dict(spectral(A, pc.dense(), pc.UF, pc.alpha), dense_cost=cost)
    case["Sc"].destroy()
    return record


def run_sensitivity():
    shape, delta = SENS_SELECT
    case = loaded(mesh_case(shape), delta)
    n = case["nc"]
    G = probes(n)
    z_cg, cg, log_cg = solve(case, snapshots=True)
    sets = [
        s
        for s in representative_sets(case, log_cg["snapshots"], z_cg)
        if s["same_as"] is None
    ]
    dense = {s["label"]: reduced_matrix(case["M"], s["fidx"]) for s in sets}
    base = {}
    for s in sets:
        base[s["label"]] = fixed_pcg(case["M"], s["fidx"], s["rhs"])["iterations"]
    builds = {r: build_nystrom(case["M"], r, 1.0, G) for r in SENS_RANKS}
    rows = []
    for r, (pc0, setup) in builds.items():
        for c in SENS_ALPHA_REL:
            pc = NystromPC(pc0.U, pc0.lam, c * float(pc0.lam[-1]))
            row = {
                "rank_requested": r,
                "rank": int(pc0.lam.size),
                "alpha_rel": c,
                "alpha": pc.alpha,
                "setup_s": setup["setup_s"],
                "setup_matvecs": setup["setup_matvecs"],
                "memory_bytes": pc.nbytes(),
                "sets": {},
            }
            for s in sets:
                free = np.zeros(n, dtype=bool)
                free[s["fidx"]] = True
                pc.set_free(free)
                AF = dense[s["label"]][0]
                spec = spectral(AF, pc.dense(), pc.UF, pc.alpha)
                entry = {
                    k: spec[k]
                    for k in (
                        "n",
                        "A_cond",
                        "PA_cond",
                        "cond_ratio",
                        "eff_rank_above_alpha",
                        "nystrom_rel_err_2",
                    )
                }
                run = fixed_pcg(case["M"], s["fidx"], s["rhs"], pc.solve)
                entry.update(
                    cg_iterations=base[s["label"]],
                    pcg_iterations=run["iterations"],
                    iteration_ratio=run["iterations"] / base[s["label"]],
                )
                row["sets"][s["label"]] = entry
            row["median_cond_ratio"] = float(
                np.median([e["cond_ratio"] for e in row["sets"].values()])
            )
            row["mean_iteration_ratio"] = float(
                np.mean([e["iteration_ratio"] for e in row["sets"].values()])
            )
            rows.append(row)
    ranked = sorted(
        rows,
        key=lambda r: (
            r["mean_iteration_ratio"],
            r["median_cond_ratio"],
            r["rank_requested"],
        ),
    )
    selected = [(r["rank_requested"], r["alpha_rel"]) for r in ranked[:SENS_TOP]]
    if (NYSTROM_RANK, ALPHA_REL) not in selected:
        selected.append((NYSTROM_RANK, ALPHA_REL))
    select_meta = meta(case)
    case["Sc"].destroy()
    tests = []
    for shape, delta in SENS_TEST:
        case = loaded(mesh_case(shape), delta)
        G = probes(case["nc"])
        cg = None
        for r, c in selected:
            pair = contact_pair(case, r, c, G=G, cg=cg)
            cg = pair["cg"]
            tests.append(
                {
                    "case": meta(case),
                    "rank_requested": r,
                    "alpha_rel": c,
                    "setup": pair["setup"],
                    "cg": public(pair["cg"]),
                    "pcg": public(pair["pcg"]),
                    "validation": pair["validation"],
                    "speedup_cg_time": pair["speedup_cg_time"],
                    "speedup_end_to_end": pair["speedup_end_to_end"],
                    "valid": pair["valid"],
                }
            )
        case["Sc"].destroy()
    return {
        "select_case": select_meta,
        "cg_fixed_iterations": base,
        "grid": rows,
        "selected": selected,
        "selection_rule": "lowest mean fixed-set PCG/CG iteration ratio on the selection case, then lowest "
        "median condition-number ratio; baseline always included",
        "tests": tests,
    }


def run_patch():
    records = []
    cases = {}
    for shape, delta in PATCH_CASES:
        cases.setdefault(tuple(shape), []).append(delta)
    for shape, deltas in cases.items():
        mc = mesh_case(shape)
        for delta in deltas:
            case = loaded(mc, delta)
            pair = contact_pair(case)
            z = pair["cg"]["z"]
            fidx = np.flatnonzero(z > 0.0)
            rec = {
                "case": meta(case),
                "setup": pair["setup"],
                "cg": public(pair["cg"]),
                "pcg": public(pair["pcg"]),
                "validation": pair["validation"],
                "speedup_cg_time": pair["speedup_cg_time"],
                "speedup_end_to_end": pair["speedup_end_to_end"],
                "valid": pair["valid"],
                "contact_nodes": int(fidx.size),
                "patch_fraction": fidx.size / case["nc"],
                "trajectory": {
                    m: {
                        "events": pair[m]["log"]["events"],
                        "phases": pair[m]["log"]["phases"],
                    }
                    for m in ("cg", "pcg")
                },
            }
            if fidx.size <= REDUCED_DENSE_MAX:
                AF, cost = reduced_matrix(case["M"], fidx)
                pc = pair["pc"]
                free = np.zeros(case["nc"], dtype=bool)
                free[fidx] = True
                pc.set_free(free)
                rec["final_set"] = {
                    "dense_cost": cost,
                    "spectral": spectral(AF, pc.dense(), pc.UF, pc.alpha),
                    "local_vs_global": local_vs_global(
                        case,
                        "final_contact",
                        fidx,
                        AF,
                        cost,
                        -case["q"][fidx],
                        pc,
                        pair["setup"],
                    ),
                }
            records.append(rec)
            print(
                f"patch {shape} delta={delta}: contact={fidx.size} CG it={rec['cg']['cg_iterations']} "
                f"PCG it={rec['pcg']['cg_iterations']} valid={rec['valid']}",
                flush=True,
            )
        mc["Sc"].destroy()
    return records


def write_csv(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(OUT / name, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def tables(base, sens, patch):
    spectra, fixed, events, lvg = [], [], [], []
    for rec in base or []:
        c = rec["case"]
        head = {"ndofs": c["ndofs"], "nc": c["nc"], "indentation": c["indentation"]}
        if rec["full"]:
            spectra.append(
                dict(
                    head,
                    set="full_operator",
                    **{
                        k: v
                        for k, v in rec["full"].items()
                        if not k.startswith("eig") and k != "dense_cost"
                    },
                )
            )
        for s in rec["sets"]:
            spectra.append(
                dict(
                    head,
                    set=s["label"],
                    same_as=s["same_as"],
                    dense_matvecs=s["dense_cost"]["matvecs"],
                    **{
                        k: v
                        for k, v in s["spectral"].items()
                        if not k.startswith("eig")
                    },
                )
            )
            for rhs, runs in s["fixed"].items():
                for method, run in runs.items():
                    fixed.append(
                        dict(
                            head,
                            set=s["label"],
                            n=s["n"],
                            rhs=rhs,
                            method=method,
                            **{
                                k: v
                                for k, v in run.items()
                                if k not in ("true_residual", "energy_error")
                            },
                        )
                    )
    for group, recs in (("base", base or []), ("patch", patch or [])):
        for rec in recs:
            c = rec["case"]
            for method in ("cg", "pcg"):
                for i, ev in enumerate(rec["trajectory"][method]["events"]):
                    events.append(
                        dict(
                            group=group,
                            ndofs=c["ndofs"],
                            indentation=c["indentation"],
                            method=method,
                            event=i,
                            **ev,
                        )
                    )
    for rec in patch or []:
        if "final_set" in rec:
            c = rec["case"]
            for method, run in rec["final_set"]["local_vs_global"]["methods"].items():
                lvg.append(
                    dict(
                        ndofs=c["ndofs"],
                        indentation=c["indentation"],
                        n=rec["contact_nodes"],
                        method=method,
                        **{
                            k: v
                            for k, v in run.items()
                            if k not in ("true_residual", "energy_error")
                        },
                    )
                )
    for rec in base or []:
        for s in rec["sets"]:
            if "local_vs_global" in s:
                c = rec["case"]
                for method, run in s["local_vs_global"]["methods"].items():
                    lvg.append(
                        dict(
                            ndofs=c["ndofs"],
                            indentation=c["indentation"],
                            n=s["n"],
                            method=method,
                            **{
                                k: v
                                for k, v in run.items()
                                if k not in ("true_residual", "energy_error")
                            },
                        )
                    )
    write_csv("exp1_spectra.csv", spectra)
    write_csv("exp2_fixed_set.csv", fixed)
    write_csv("exp3_events.csv", events)
    write_csv("exp7_local_vs_global.csv", lvg)
    contact = []
    for group, recs in (
        ("base", base or []),
        ("patch", patch or []),
        ("sensitivity", (sens or {}).get("tests", [])),
    ):
        for rec in recs:
            c = rec["case"]
            for method in ("cg", "pcg"):
                m = rec[method]
                setup = rec.get("setup", rec.get("nystrom"))
                contact.append(
                    {
                        "group": group,
                        "ndofs": c["ndofs"],
                        "nc": c["nc"],
                        "indentation": c["indentation"],
                        "method": method,
                        "rank": rec.get("rank_requested", setup["rank_requested"]),
                        "alpha_rel": rec.get("alpha_rel", setup["alpha_rel"]),
                        "contact_nodes": rec["validation"][method]["contact_nodes"],
                        **{k: v for k, v in m.items() if not k.endswith("_all")},
                        "setup_s": setup["setup_s"] if method == "pcg" else 0.0,
                        "end_to_end_s": m["lcp_s"]
                        + (setup["setup_s"] if method == "pcg" else 0.0),
                        "e_p": rec["validation"]["e_p"],
                        "e_g": rec["validation"]["e_g"],
                        "residual_true": rec["validation"][method]["residual_true"],
                    }
                )
    write_csv("contact_solves.csv", contact)
    if sens:
        rows = []
        for r in sens["grid"]:
            for label, e in r["sets"].items():
                rows.append(
                    dict({k: v for k, v in r.items() if k != "sets"}, set=label, **e)
                )
        write_csv("exp4_sensitivity.csv", rows)


def load(name):
    path = OUT / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(strip(data), indent=1))


def style(ax, xlabel, ylabel, title=None, logx=True, logy=True):
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    if title:
        ax.set_title(title, color=INK, fontsize=10.5)
    ax.grid(True, which="major", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b4ad")


def finish(fig, name, note=None):
    if note:
        fig.text(0.5, -0.01, note, ha="center", va="top", fontsize=7, color=MUTED)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")


def plot(base, sens, patch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    plt.rcParams.update(
        {"font.size": 9, "axes.titleweight": "regular", "legend.frameon": False}
    )
    note = (
        f"MUMPS {FACTORIZATION} without BLR, 1 MPI rank; global Nyström rank {NYSTROM_RANK}, "
        f"alpha = {ALPHA_REL:g} lambda_r, seed {SEED}"
    )
    markers = {
        "first": "o",
        "intermediate": "s",
        "before_convergence": "^",
        "final_contact": "D",
    }

    if base:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
        recs = sorted(base, key=lambda r: r["case"]["ndofs"])
        x = [r["case"]["ndofs"] for r in recs]
        for label, ls in (("before_convergence", "-"), ("final_contact", ":")):
            sel = [
                next(s for s in r["sets"] if s["label"] == label)["spectral"]
                for r in recs
            ]
            a1.plot(
                x,
                [s["A_cond"] for s in sel],
                ls,
                marker="o",
                color=COLORS["cg"],
                lw=2,
                ms=6,
                label=f"A_F, {label.replace('_', ' ')} set",
            )
            a1.plot(
                x,
                [s["PA_cond"] for s in sel],
                ls,
                marker="s",
                color=COLORS["pcg"],
                lw=2,
                ms=6,
                label=f"M_F^-1 A_F, {label.replace('_', ' ')} set",
            )
        full = [(r["case"]["ndofs"], r["full"]) for r in recs if r["full"]]
        if full:
            a1.plot(
                [f[0] for f in full],
                [f[1]["A_cond"] for f in full],
                "--",
                marker="o",
                mfc="none",
                color=COLORS["cg"],
                lw=1.5,
                ms=7,
                label="Full S_c (all candidate nodes)",
            )
            a1.plot(
                [f[0] for f in full],
                [f[1]["PA_cond"] for f in full],
                "--",
                marker="s",
                mfc="none",
                color=COLORS["pcg"],
                lw=1.5,
                ms=7,
                label="Full S_c, Nyström-preconditioned",
            )
        style(
            a1,
            "Total FEM DOFs",
            "Condition number",
            "Reduced vs full operator conditioning",
        )
        a1.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
        for label, mk in markers.items():
            pts = [
                (s["n"], s["spectral"]["cond_ratio"])
                for r in recs
                for s in r["sets"]
                if s["label"] == label and s["same_as"] is None
            ]
            if not pts:
                continue
            a2.scatter(
                [p[0] for p in pts],
                [p[1] for p in pts],
                marker=mk,
                s=40,
                color=COLORS["pcg"],
                edgecolor="white",
                linewidth=0.8,
                label=label.replace("_", " "),
                zorder=3,
            )
        if full:
            a2.scatter(
                [r["case"]["nc"] for r in recs if r["full"]],
                [r["full"]["cond_ratio"] for r in recs if r["full"]],
                marker="*",
                s=90,
                color=INK,
                label="full operator",
                zorder=3,
            )
        a2.axhline(1.0, color=MUTED, lw=1, ls="--")
        style(
            a2,
            "Number of free variables |F|",
            "kappa(M_F^-1 A_F) / kappa(A_F)",
            "Effect of Nyström on conditioning (<1 = improves)",
        )
        a2.legend(fontsize=7.5)
        finish(fig, "exp1_condition_numbers.png", note)
        plt.close(fig)

        small = recs[1] if len(recs) > 1 else recs[0]
        panels = []
        if small["full"]:
            panels.append((f"Full S_c, {small['case']['nc']} nodes", small["full"]))
        for r in (small, recs[-1]):
            s = next(s for s in r["sets"] if s["label"] == "final_contact")["spectral"]
            panels.append(
                (f"Final contact set, |F|={s['n']} ({r['case']['ndofs']} DOFs)", s)
            )
        fig, axes = plt.subplots(
            1, len(panels), figsize=(3.6 * len(panels), 3.6), layout="constrained"
        )
        for ax, (title, s) in zip(np.atleast_1d(axes), panels):
            for key, method, mk in (("eig_A", "cg", "o"), ("eig_PA", "pcg", "s")):
                ev = np.asarray(s[key])
                ax.plot(
                    np.linspace(0, 1, ev.size),
                    ev / ev.max(),
                    marker=mk,
                    ms=3 if ev.size > 100 else 5,
                    lw=1.2,
                    color=COLORS[method],
                    label=f"{'A' if method == 'cg' else 'M^-1 A'} (kappa = {ev.max() / ev.min():.1f})",
                )
            style(
                ax, "Normalized eigenvalue index", "Eigenvalue / max", title, logx=False
            )
            ax.legend(fontsize=7.5)
        finish(fig, "exp1_eigenvalues.png", note)
        plt.close(fig)

        picks = [
            (recs[min(2, len(recs) - 1)], "before_convergence"),
            (recs[-1], "first"),
            (recs[-1], "final_contact"),
        ]
        fig, axes = plt.subplots(
            2, 3, figsize=(11, 6.4), layout="constrained", sharey=True
        )
        for row, rhs in enumerate(("contact", "random")):
            for col, (r, label) in enumerate(picks):
                ax = axes[row, col]
                s = next(s for s in r["sets"] if s["label"] == label)
                for method, mk in (("cg", "o"), ("pcg", "s")):
                    run = s["fixed"][rhs][method]
                    ax.semilogy(
                        run["true_residual"],
                        marker=mk,
                        ms=4,
                        lw=1.6,
                        color=COLORS[method],
                        label=f"{LABELS[method]} ({run['iterations']} it)",
                    )
                style(
                    ax,
                    "Iteration",
                    "True relative residual" if col == 0 else "",
                    f"{label.replace('_', ' ')}, |F|={s['n']}, {r['case']['ndofs']} DOFs\n{rhs} RHS",
                    logx=False,
                )
                ax.axhline(FIXED_TOL, color=MUTED, lw=0.8, ls=":")
                ax.legend(fontsize=7.5)
        finish(
            fig,
            "exp2_fixed_set_convergence.png",
            note + f"; same F, b, x0 = 0, tolerance {FIXED_TOL:g}",
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.2, 4.4), layout="constrained")
        top = 1
        for rhs, mk in (("contact", "o"), ("random", "s")):
            pts = [
                (
                    s["fixed"][rhs]["cg"]["iterations"],
                    s["fixed"][rhs]["pcg"]["iterations"],
                )
                for r in recs
                for s in r["sets"]
                if s["same_as"] is None
            ]
            top = max(top, max(max(p) for p in pts))
            ax.scatter(
                [p[0] for p in pts],
                [p[1] for p in pts],
                marker=mk,
                s=42,
                color=COLORS["cg"] if rhs == "contact" else COLORS["jacobi"],
                edgecolor="white",
                label=f"{rhs} RHS",
                zorder=3,
            )
        ax.plot(
            [0, top + 2],
            [0, top + 2],
            color=MUTED,
            lw=1,
            ls="--",
            label="equal iterations",
        )
        style(
            ax,
            "CG iterations (fixed free set)",
            "Nyström PCG iterations (same system)",
            "Fixed free sets: PCG vs CG",
            logx=False,
            logy=False,
        )
        ax.legend(fontsize=8)
        finish(fig, "exp2_fixed_set_iterations.png", note)
        plt.close(fig)

    traj = []
    for shape, delta in TRAJECTORY_CASES:
        for rec in (base or []) + (patch or []):
            if (
                rec["case"]["shape"] == list(shape)
                and rec["case"]["indentation"] == delta
            ):
                traj.append(rec)
                break
    if traj:
        fig, axes = plt.subplots(
            1,
            len(traj),
            figsize=(5.4 * len(traj), 3.8),
            layout="constrained",
            squeeze=False,
        )
        for ax, rec in zip(axes[0], traj):
            for method in ("cg", "pcg"):
                ev = rec["trajectory"][method]["events"]
                ax.step(
                    range(1, len(ev) + 1),
                    [e["free"] for e in ev],
                    where="post",
                    lw=1.8,
                    color=COLORS[method],
                    label=f"{LABELS[method]} ({len(ev)} events)",
                )
                blk = [
                    (i + 1, e["free"]) for i, e in enumerate(ev) if e["kind"] == "block"
                ]
                ax.scatter(
                    [b[0] for b in blk],
                    [b[1] for b in blk],
                    marker="v",
                    s=22,
                    color=COLORS[method],
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3,
                )
            c = rec["case"]
            style(
                ax,
                "Active-set event index",
                "Free variables |F| after event",
                f"{c['ndofs']} DOFs, indentation {c['indentation']:g}",
                logx=False,
                logy=False,
            )
            ax.legend(
                fontsize=7.5, title="triangles = blocking steps", title_fontsize=7
            )
        finish(fig, "exp3_free_set_evolution.png", note)
        plt.close(fig)

        fig, axes = plt.subplots(
            1,
            len(traj),
            figsize=(5.4 * len(traj), 3.8),
            layout="constrained",
            squeeze=False,
        )
        for ax, rec in zip(axes[0], traj):
            for method, mk in (("cg", "o"), ("pcg", "s")):
                ph = rec["trajectory"][method]["phases"]
                idx = np.arange(1, len(ph) + 1)
                its = np.array([p["iterations"] for p in ph])
                blocked = np.array([p["end"] == "blocked" for p in ph])
                ax.plot(idx, its, lw=1, color=COLORS[method], alpha=0.6)
                ax.scatter(
                    idx[~blocked],
                    its[~blocked],
                    marker=mk,
                    s=26,
                    color=COLORS[method],
                    label=f"{LABELS[method]}: phase converged",
                    zorder=3,
                )
                ax.scatter(
                    idx[blocked],
                    its[blocked],
                    marker=mk,
                    s=26,
                    facecolor="white",
                    edgecolor=COLORS[method],
                    linewidth=1.3,
                    label=f"{LABELS[method]}: phase truncated (blocking)",
                    zorder=3,
                )
            c = rec["case"]
            style(
                ax,
                "CG phase index",
                "CG iterations in phase",
                f"{c['ndofs']} DOFs, indentation {c['indentation']:g}",
                logx=False,
                logy=False,
            )
            ax.legend(fontsize=7)
        finish(fig, "exp3_cg_iterations_per_phase.png", note)
        plt.close(fig)

    if base:
        recs = sorted(base, key=lambda r: r["case"]["ndofs"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
        xs = np.arange(len(recs))
        width = 0.2
        items = [
            ("cg", "releases", "", COLORS["cg"]),
            ("cg", "additions", "//", COLORS["cg"]),
            ("pcg", "releases", "", COLORS["pcg"]),
            ("pcg", "additions", "//", COLORS["pcg"]),
        ]
        for k, (method, key, hatch, color) in enumerate(items):
            vals = [r[method][key] for r in recs]
            a1.bar(
                xs + (k - 1.5) * width,
                vals,
                width * 0.92,
                color=color if not hatch else "white",
                edgecolor=color,
                hatch=hatch,
                linewidth=1.2,
                label=f"{LABELS[method]}: {'releases (node enters F)' if key == 'releases' else 'blocking steps (nodes leave F)'}",
            )
        a1.set_xticks(xs, [f"{r['case']['ndofs'] // 1000}k" for r in recs])
        style(
            a1,
            "Total FEM DOFs",
            "Events per contact solve",
            "Active-set events",
            logx=False,
            logy=False,
        )
        a1.legend(fontsize=7)
        fd = [r["first_direction"] for r in recs]
        for k, (method, color) in enumerate(
            (("cg", COLORS["cg"]), ("pcg", COLORS["pcg"]))
        ):
            frac = [f[f"{method}_blocked"] / max(f["phases"], 1) for f in fd]
            zero = [f[f"{method}_zero"] / max(f["phases"], 1) for f in fd]
            a2.bar(
                xs + (k - 0.5) * 0.36,
                frac,
                0.33,
                color=color,
                label=f"first step blocked, d0 = {'-g_F' if method == 'cg' else '-M_F^-1 g_F'}",
            )
            a2.scatter(
                xs + (k - 0.5) * 0.36,
                zero,
                marker="x",
                color=INK,
                s=30,
                zorder=3,
                label="zero-length first step" if k == 0 else None,
            )
        a2.set_xticks(xs, [f"{r['case']['ndofs'] // 1000}k" for r in recs])
        a2.set_ylim(0, 1.05)
        style(
            a2,
            "Total FEM DOFs",
            "Fraction of CG-trajectory phase starts",
            "Same state, different first direction",
            logx=False,
            logy=False,
        )
        a2.legend(fontsize=7)
        finish(
            fig,
            "exp3_events_and_blocking.png",
            note + "; right: both directions evaluated at the phase starts "
            "of the unpreconditioned trajectory",
        )
        plt.close(fig)

    if sens:
        cmap = LinearSegmentedColormap.from_list(
            "div", [COLORS["cg"], "#ecebe6", COLORS["pcg"]]
        )
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), layout="constrained")
        grid = {(r["rank_requested"], r["alpha_rel"]): r for r in sens["grid"]}
        for ax, key, title in (
            (axes[0], "median_cond_ratio", "Median kappa(M^-1 A_F) / kappa(A_F)"),
            (axes[1], "mean_iteration_ratio", "Mean fixed-set PCG / CG iterations"),
        ):
            Z = np.array(
                [[grid[(r, c)][key] for c in SENS_ALPHA_REL] for r in SENS_RANKS]
            )
            span = max(np.max(np.abs(np.log10(Z))), 0.05)
            im = ax.imshow(
                Z, cmap=cmap, norm=LogNorm(10**-span, 10**span), aspect="auto"
            )
            for i in range(len(SENS_RANKS)):
                for j in range(len(SENS_ALPHA_REL)):
                    ax.text(
                        j,
                        i,
                        f"{Z[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color=INK,
                    )
            ax.set_xticks(
                range(len(SENS_ALPHA_REL)), [f"{c:g}" for c in SENS_ALPHA_REL]
            )
            ax.set_yticks(range(len(SENS_RANKS)), [str(r) for r in SENS_RANKS])
            ax.set_xlabel("alpha / lambda_r", color=INK)
            ax.set_ylabel("Nyström rank r", color=INK)
            ax.set_title(title + "\n(<1 = Nyström helps)", color=INK, fontsize=10)
            ax.tick_params(colors=MUTED, labelsize=8.5)
            fig.colorbar(im, ax=ax, shrink=0.85)
        c = sens["select_case"]
        finish(
            fig,
            "exp4_sensitivity_spectral.png",
            f"Selection case: {c['ndofs']} DOFs, indentation {c['indentation']:g}; saved free sets of the CG trajectory",
        )
        plt.close(fig)

        tests = sens["tests"]
        cases = list(
            dict.fromkeys((t["case"]["ndofs"], t["case"]["indentation"]) for t in tests)
        )
        configs = [tuple(s) for s in sens["selected"]]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
        width = 0.8 / len(cases)
        palette = [COLORS["cg"], COLORS["pcg"], COLORS["jacobi"], COLORS["block"]]
        for k, cs in enumerate(cases):
            sel = {
                (t["rank_requested"], t["alpha_rel"]): t
                for t in tests
                if (t["case"]["ndofs"], t["case"]["indentation"]) == cs
            }
            xs = np.arange(len(configs)) + (k - (len(cases) - 1) / 2) * width
            for ax, value in (
                (
                    axes[0],
                    lambda t: t["pcg"]["cg_iterations"] / t["cg"]["cg_iterations"],
                ),
                (
                    axes[1],
                    lambda t: t["pcg"]["active_set_changes"]
                    / max(t["cg"]["active_set_changes"], 1),
                ),
                (axes[2], lambda t: t["speedup_end_to_end"]),
            ):
                ax.bar(
                    xs,
                    [value(sel[c]) for c in configs],
                    width * 0.9,
                    color=palette[k],
                    label=f"{cs[0]} DOFs, indentation {cs[1]:g}",
                )
        for ax, ylabel in (
            (axes[0], "PCG / CG total iterations"),
            (axes[1], "PCG / CG active-set changes"),
            (axes[2], "End-to-end speedup T_CG / (T_setup + T_PCG)"),
        ):
            ax.axhline(1.0, color=MUTED, lw=1, ls="--")
            ax.set_xticks(range(len(configs)), [f"r={r}\nc={c:g}" for r, c in configs])
            style(ax, "Nyström configuration", ylabel, None, logx=False, logy=False)
        axes[0].legend(fontsize=7.5)
        finish(
            fig,
            "exp4_sensitivity_contact.png",
            "Configurations selected on the selection case, evaluated on "
            "held-out contact problems; ratios > 1 = more work with PCG",
        )
        plt.close(fig)

    if patch:
        shapes = sorted({tuple(r["case"]["shape"]) for r in patch})
        mks = ["o", "s", "^"]
        fig, ax = plt.subplots(figsize=(5.8, 4.2), layout="constrained")
        for shape, mk in zip(shapes, mks):
            recs = sorted(
                [
                    r
                    for r in patch
                    if tuple(r["case"]["shape"]) == shape and "final_set" in r
                ],
                key=lambda r: r["contact_nodes"],
            )
            n = [r["contact_nodes"] for r in recs]
            nd = recs[0]["case"]["ndofs"] if recs else 0
            ax.plot(
                n,
                [r["final_set"]["spectral"]["A_cond"] for r in recs],
                marker=mk,
                lw=2,
                color=COLORS["cg"],
                label=f"kappa(A_F), {nd} DOFs",
            )
            ax.plot(
                n,
                [r["final_set"]["spectral"]["PA_cond"] for r in recs],
                marker=mk,
                lw=2,
                ls="--",
                color=COLORS["pcg"],
                label=f"kappa(M_F^-1 A_F), {nd} DOFs",
            )
        style(
            ax,
            "Positive-pressure contact nodes",
            "Condition number of final reduced system",
            "Reduced conditioning vs contact-patch size",
        )
        ax.legend(fontsize=7.5)
        finish(fig, "exp5_condition_vs_patch.png", note)
        plt.close(fig)

        for name, panels in (
            (
                "exp5_iterations_vs_patch.png",
                [
                    ("Total CG iterations", lambda r, m: r[m]["cg_iterations"]),
                    (
                        "Active-set-change events",
                        lambda r, m: r[m]["active_set_changes"],
                    ),
                ],
            ),
            (
                "exp5_time_vs_patch.png",
                [
                    ("CG time [s]", lambda r, m: r[m]["cg_s"]),
                    (
                        "End-to-end time incl. Nyström setup [s]",
                        lambda r, m: r[m]["lcp_s"]
                        + (r["setup"]["setup_s"] if m == "pcg" else 0.0),
                    ),
                ],
            ),
        ):
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
            for ax, (ylabel, value) in zip(axes, panels):
                for shape, mk in zip(shapes, mks):
                    recs = sorted(
                        [r for r in patch if tuple(r["case"]["shape"]) == shape],
                        key=lambda r: r["contact_nodes"],
                    )
                    for method, ls in (("cg", "-"), ("pcg", "--")):
                        ok = [r for r in recs if r["valid"]]
                        ax.plot(
                            [r["contact_nodes"] for r in ok],
                            [value(r, method) for r in ok],
                            marker=mk,
                            lw=2,
                            ls=ls,
                            color=COLORS[method],
                            label=f"{LABELS[method]}, {recs[0]['case']['ndofs']} DOFs",
                        )
                        bad = [r for r in recs if not r["valid"]]
                        ax.scatter(
                            [r["contact_nodes"] for r in bad],
                            [value(r, method) for r in bad],
                            marker="x",
                            color="#e34948",
                            s=60,
                            label="not valid (excluded)" if bad else None,
                        )
                style(ax, "Positive-pressure contact nodes", ylabel, None)
            axes[0].legend(fontsize=7)
            finish(fig, name, note + f"; median of {REPEATS} runs")
            plt.close(fig)

    lvg = []
    for rec in base or []:
        for s in rec["sets"]:
            if "local_vs_global" in s:
                lvg.append(s["local_vs_global"])
    for rec in patch or []:
        if "final_set" in rec:
            lvg.append(rec["final_set"]["local_vs_global"])
    if lvg:
        lvg = sorted({d["n"]: d for d in lvg}.values(), key=lambda d: d["n"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
        for method, mk in (
            ("cg", "o"),
            ("pcg", "s"),
            ("jacobi", "^"),
            ("block", "D"),
            ("local", "v"),
        ):
            a1.plot(
                [d["n"] for d in lvg],
                [d["methods"][method]["iterations"] for d in lvg],
                marker=mk,
                lw=1.8,
                color=COLORS[method],
                label=LABELS[method],
            )
            last = lvg[-1]["methods"][method]
            a2.semilogy(
                last["true_residual"],
                lw=1.6,
                color=COLORS[method],
                label=f"{LABELS[method]} ({last['iterations']} it, kappa {last['cond']:.1f})",
            )
        style(
            a1,
            "Free variables |F| (final contact set)",
            "Iterations to 1e-10",
            "Fixed final contact sets",
            logy=False,
        )
        a1.legend(fontsize=7.5)
        style(
            a2,
            "Iteration",
            "True relative residual",
            f"Largest set, |F| = {lvg[-1]['n']}",
            logx=False,
        )
        a2.legend(fontsize=7)
        finish(
            fig,
            "exp7_local_vs_global.png",
            "Jacobi and block Jacobi use explicitly sampled A_F columns "
            "(|F| S_c applications); local Nyström uses rank-50 matrix-free probes",
        )
        plt.close(fig)


def summary(base, sens, patch):
    print(
        f"{'case':>22} {'|F|fin':>6} {'kA_F':>7} {'kPA_F':>7} {'fixed CG/PCG':>12} {'CG it':>9} {'AS chg':>9} "
        f"{'CG s':>15} {'setup':>6} {'e2e x':>6} {'valid':>5}"
    )
    for group, recs in (("base", base or []), ("patch", patch or [])):
        for r in recs:
            c = r["case"]
            spec, fixed = None, None
            if group == "base":
                s = next(s for s in r["sets"] if s["label"] == "final_contact")
                spec, fixed = s["spectral"], s["fixed"]["contact"]
                setup = r["nystrom"]["setup_s"]
                e2e = r["cg"]["lcp_s"] / (r["pcg"]["lcp_s"] + setup)
            else:
                if "final_set" in r:
                    spec = r["final_set"]["spectral"]
                    fixed = r["final_set"]["local_vs_global"]["methods"]
                setup = r["setup"]["setup_s"]
                e2e = r["speedup_end_to_end"]
            n = r["validation"]["cg"]["contact_nodes"]
            ka = (
                f"{spec['A_cond']:7.1f} {spec['PA_cond']:7.1f}"
                if spec
                else f"{'-':>7} {'-':>7}"
            )
            fx = (
                f"{fixed['cg']['iterations']:>5}/{fixed['pcg']['iterations']:<6}"
                if fixed
                else f"{'-':>12}"
            )
            print(
                f"{group:>5} {c['ndofs']:>7} d={c['indentation']:<6g} {n:6d} {ka} {fx} "
                f"{r['cg']['cg_iterations']:>4}/{r['pcg']['cg_iterations']:<4} "
                f"{r['cg']['active_set_changes']:>4}/{r['pcg']['active_set_changes']:<4} "
                f"{r['cg']['cg_s']:7.3f}/{r['pcg']['cg_s']:<7.3f} {setup:6.2f} {e2e:6.3f} {str(r['valid']):>5}"
            )
    if sens:
        print("sensitivity selected:", sens["selected"])
        for t in sens["tests"]:
            print(
                f"  {t['case']['ndofs']} d={t['case']['indentation']:g} r={t['rank_requested']} c={t['alpha_rel']:g}: "
                f"it {t['cg']['cg_iterations']}/{t['pcg']['cg_iterations']} AS {t['cg']['active_set_changes']}/"
                f"{t['pcg']['active_set_changes']} e2e {t['speedup_end_to_end']:.3f} valid {t['valid']}"
            )


def main():
    comm = MPI.COMM_WORLD
    if comm.size != 1:
        raise RuntimeError(
            "The investigation builds dense reduced matrices and runs on one MPI rank."
        )
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError("Real double-precision PETSc is required.")
    steps = sys.argv[1:] or ["base", "sensitivity", "patch", "plot"]
    OUT.mkdir(parents=True, exist_ok=True)
    settings = {
        k: v
        for k, v in globals().items()
        if k.isupper() and isinstance(v, (int, float, str, list, dict, tuple))
    }
    settings.update(
        OUT=str(OUT),
        python=platform.python_version(),
        numpy=np.__version__,
        petsc=list(PETSc.Sys.getVersion()),
        threads=os.environ.get("OMP_NUM_THREADS"),
    )
    (OUT / "settings.json").write_text(json.dumps(strip(settings), indent=1))
    if "base" in steps:
        base = []
        for shape in BASE_MESHES:
            base.append(run_base(shape))
            r = base[-1]
            print(
                f"base {shape}: ndofs={r['case']['ndofs']} CG it={r['cg']['cg_iterations']} "
                f"PCG it={r['pcg']['cg_iterations']} valid={r['valid']}",
                flush=True,
            )
            save("base", base)
    if "sensitivity" in steps:
        save("sensitivity", run_sensitivity())
    if "patch" in steps:
        save("patch", run_patch())
    base, sens, patch = load("base"), load("sensitivity"), load("patch")
    tables(base, sens, patch)
    if "plot" in steps:
        plot(base, sens, patch)
    summary(base, sens, patch)


if __name__ == "__main__":
    main()
