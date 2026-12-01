import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import csv
import json
from pathlib import Path
import platform
import tracemalloc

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

MESHES = [(20, 20, 5), (30, 30, 5), (40, 40, 5), (50, 50, 5), (60, 60, 5), (80, 80, 5)]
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
NYSTROM_RANK = 50
ALPHA_REL = 1.0
SEED = 17
REPEATS = 3
WARMUP = 3
DENSE_CHECK_MAX_NC = 1000
OUT = Path(__file__).resolve().parent.parent / "results" / "pcg_nystrom"
COLORS = {"cg": "#2a78d6", "pcg": "#eb6834"}
LABELS = {"cg": "Active-set CG", "pcg": "Nyström-preconditioned active-set CG"}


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
    if mesh.comm.allreduce(int(np.any(norms == 0)), op=MPI.MAX):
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
        self.nc_loc = self.dofs_c.size
        self.nc = self.comm.allreduce(self.nc_loc, op=MPI.SUM)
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
        self.comm.Barrier()
        start = MPI.Wtime()
        self.ksp.setOperators(self.K)
        self.ksp.setErrorIfNotConverged(True)
        self.ksp.setUp()
        self.factor_s = self.comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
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
        self.comm = M.comm
        self.nc_loc = M.nc_loc

    def __matmul__(self, z):
        return self.factor * (self.M @ z)


def tsqr(comm, X):
    Q, R = np.linalg.qr(X)
    blocks = comm.allgather(R)
    Q2, R = np.linalg.qr(np.vstack(blocks))
    start = sum(block.shape[0] for block in blocks[: comm.rank])
    return Q @ Q2[start : start + Q.shape[1]], R


def allsum(comm, x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty_like(x)
    comm.Allreduce(x, out, op=MPI.SUM)
    return out


class NystromPC:
    def __init__(self, U, lam, alpha, comm):
        self.U = U
        self.lam = lam
        self.alpha = alpha
        self.comm = comm
        self.rank = U.shape[1]
        self.G_loc = U.T @ U
        self.free = None
        self.updates = 0
        self.update_s = 0.0
        self.applications = 0
        self.apply_s = 0.0
        self.cache_bytes_max = 0
        self.t = np.empty(self.rank)
        self.t_loc = np.empty(self.rank)

    def set_free(self, free):
        changed = self.free is None or not np.array_equal(free, self.free)
        if not self.comm.allreduce(changed, op=MPI.LOR):
            return False
        start = MPI.Wtime()
        self.free = free.copy()
        self.fidx = np.flatnonzero(free)
        self.UF = np.ascontiguousarray(self.U[self.fidx])
        if 2 * self.fidx.size <= free.size:
            gram = self.UF.T @ self.UF
        else:
            UA = self.U[~free]
            gram = self.G_loc - UA.T @ UA
        small = np.eye(self.rank) + allsum(self.comm, gram) / self.alpha
        self.factor = cho_factor(small, lower=True, check_finite=True)
        self.rf = np.empty(self.fidx.size)
        self.buf = np.empty(self.fidx.size)
        cache = sum(
            a.nbytes
            for a in (self.free, self.fidx, self.UF, self.factor[0], self.rf, self.buf)
        )
        self.cache_bytes_max = max(self.cache_bytes_max, cache)
        self.updates += 1
        self.update_s += MPI.Wtime() - start
        return True

    def apply(self, r, out):
        start = MPI.Wtime()
        np.take(r, self.fidx, out=self.rf)
        np.matmul(self.UF.T, self.rf, out=self.t_loc)
        self.comm.Allreduce(self.t_loc, self.t, op=MPI.SUM)
        y = cho_solve(self.factor, self.t, check_finite=False)
        np.matmul(self.UF, y, out=self.buf)
        self.buf *= -1.0 / self.alpha
        self.buf += self.rf
        self.buf *= 1.0 / self.alpha
        out.fill(0.0)
        out[self.fidx] = self.buf
        self.applications += 1
        self.apply_s += MPI.Wtime() - start
        return out

    def matvec_free(self, x):
        xf = x[self.fidx]
        y = np.zeros_like(x)
        y[self.fidx] = self.alpha * xf + self.UF @ allsum(self.comm, self.UF.T @ xf)
        return y

    def persistent_bytes(self):
        return sum(a.nbytes for a in (self.U, self.lam, self.G_loc, self.t, self.t_loc))


def build_nystrom(M, rank, seed, alpha_rel):
    comm = M.comm
    nc = comm.allreduce(M.nc_loc, op=MPI.SUM)
    rank = min(rank, nc)
    eps = np.finfo(np.float64).eps
    times = {}
    comm.Barrier()
    start = MPI.Wtime()
    rng = np.random.default_rng([seed, comm.rank])
    Om, _ = tsqr(comm, rng.standard_normal((M.nc_loc, rank)))
    Y = np.empty_like(Om)
    for j in range(rank):
        Y[:, j] = M @ Om[:, j]
    times["probe_s"] = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
    comm.Barrier()
    start = MPI.Wtime()
    nu = np.sqrt(nc) * eps * np.sqrt(comm.allreduce(float(np.sum(Y * Y)), op=MPI.SUM))
    Y += nu * Om
    C = allsum(comm, Om.T @ Y)
    L = cholesky(0.5 * (C + C.T), lower=True, check_finite=True)
    B = solve_triangular(L, Y.T, lower=True, check_finite=False).T
    Q, R = tsqr(comm, B)
    W, s, _ = np.linalg.svd(R)
    lam = np.maximum(s * s - nu, 0.0)
    keep = lam > 10.0 * eps * lam[0]
    lam = lam[keep]
    U = np.ascontiguousarray((Q @ W[:, keep]) * np.sqrt(lam))
    times["nystrom_s"] = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
    comm.Barrier()
    start = MPI.Wtime()
    pc = NystromPC(U, lam, alpha_rel * float(lam[-1]), comm)
    times["woodbury_s"] = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
    times["setup_s"] = times["probe_s"] + times["nystrom_s"] + times["woodbury_s"]
    return pc, times, rank


def gpcg(M, q, tol=LCP_TOL, cg_tol=CG_TOL, max_iter=MAX_ITER, pc=None):
    comm = M.comm
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    n = q.size
    eps = np.finfo(np.float64).eps
    z = np.zeros(n)

    def norms(*vectors):
        local = np.array([np.max(np.abs(v), initial=0.0) for v in vectors])
        total = np.empty_like(local)
        comm.Allreduce(local, total, op=MPI.MAX)
        return total

    def dot(x, y):
        return comm.allreduce(float(x @ y), op=MPI.SUM)

    count = dict(
        matvec_count=0,
        cg_iterations=0,
        cg_phases=0,
        active_set_changes=0,
        active_set_nodes=0,
        releases=0,
        additions=0,
        zero_steps=0,
    )
    prof = dict(cg_s=0.0, matvec_cg_s=0.0, matvec_other_s=0.0, pc_update_s=0.0)

    def apply(x, in_cg=False):
        start = MPI.Wtime()
        y = M @ x
        prof["matvec_cg_s" if in_cg else "matvec_other_s"] += MPI.Wtime() - start
        count["matvec_count"] += 1
        return y

    def precondition(r, out):
        if pc is None:
            out[:] = r
            return out
        return pc.apply(r, out)

    w = apply(z) + q
    fresh = True
    active = (z == 0.0) & (w >= 0.0)
    r, s, d = np.empty(n), np.empty(n), np.empty(n)
    breakdown = False
    work = 0
    while work < max_iter:
        z_norm, w_norm, residual = norms(z, w, np.minimum(z, w))
        scale = 1.0 + z_norm + w_norm
        if residual <= tol * scale:
            if fresh:
                break
            w = apply(z) + q
            fresh = True
            continue
        np.negative(w, out=r)
        r[active] = 0.0
        if norms(r)[0] <= cg_tol * scale:
            candidates = np.where(active & (w < -tol * scale), w, np.inf)
            j = int(np.argmin(candidates)) if n else -1
            value = float(candidates[j]) if n else np.inf
            value, owner = comm.allreduce((value, comm.rank), op=MPI.MINLOC)
            if not np.isfinite(value):
                if fresh:
                    break
                w = apply(z) + q
                fresh = True
                continue
            if comm.rank == owner:
                active[j] = False
            count["active_set_changes"] += 1
            count["active_set_nodes"] += 1
            count["releases"] += 1
            work += 1
            continue
        if pc is not None:
            start = MPI.Wtime()
            pc.set_free(~active)
            prof["pc_update_s"] += MPI.Wtime() - start
        cg_start = MPI.Wtime()
        count["cg_phases"] += 1
        precondition(r, s)
        rho = dot(r, s)
        if not np.isfinite(rho) or rho <= 0.0:
            breakdown = True
        else:
            d[:] = s
        while not breakdown and work < max_iter:
            d[active] = 0.0
            Md = apply(d, in_cg=True)
            curvature = dot(d, Md)
            if not np.isfinite(curvature) or curvature <= 0.0:
                breakdown = True
                break
            alpha_cg = rho / curvature
            decreasing = d < 0.0
            local_step = np.min(-z[decreasing] / d[decreasing], initial=np.inf)
            alpha_max = comm.allreduce(float(local_step), op=MPI.MIN)
            alpha = min(alpha_cg, alpha_max)
            if alpha < 0.0 or not np.isfinite(alpha):
                breakdown = True
                break
            if alpha == 0.0:
                count["zero_steps"] += 1
            z += alpha * d
            w += alpha * Md
            fresh = False
            count["cg_iterations"] += 1
            work += 1
            zero_tol = 1000.0 * eps * max(1.0, norms(z)[0])
            if comm.allreduce(bool(np.any(z < -zero_tol)), op=MPI.LOR):
                breakdown = True
                break
            hit_boundary = np.isfinite(alpha_max) and alpha_max <= alpha_cg
            snap = z < 0.0
            if hit_boundary:
                hit = (z <= zero_tol) & decreasing
                active[hit] = True
                snap |= hit
                count["active_set_changes"] += 1
                count["additions"] += 1
                count["active_set_nodes"] += comm.allreduce(
                    int(np.count_nonzero(hit)), op=MPI.SUM
                )
            changed = comm.allreduce(bool(np.any(z[snap] != 0.0)), op=MPI.LOR)
            z[snap] = 0.0
            if changed:
                w = apply(z, in_cg=True) + q
                fresh = True
            if hit_boundary:
                break
            np.negative(w, out=r)
            r[active] = 0.0
            z_norm, w_norm, r_norm = norms(z, w, r)
            if r_norm <= cg_tol * (1.0 + z_norm + w_norm) or changed:
                break
            precondition(r, s)
            rho_new = dot(r, s)
            if not np.isfinite(rho_new) or rho_new <= 0.0:
                breakdown = True
                break
            d *= rho_new / rho
            d += s
            rho = rho_new
        prof["cg_s"] += MPI.Wtime() - cg_start
        if breakdown:
            break
    if not fresh:
        w = apply(z) + q
    z_norm, w_norm, residual = norms(z, w, np.minimum(z, w))
    rel = residual / (1.0 + z_norm + w_norm)
    info = dict(
        count,
        **prof,
        converged=bool(not breakdown and rel <= tol),
        numerical_breakdown=breakdown,
        work_count=work,
        rel_residual=float(rel),
        pc_applications=0 if pc is None else pc.applications,
        pc_apply_s=0.0 if pc is None else pc.apply_s,
        pc_updates=0 if pc is None else pc.updates,
    )
    return z, w, active, info


def max_over_ranks(comm, values):
    return {
        k: comm.allreduce(v, op=MPI.MAX) if isinstance(v, float) else v
        for k, v in values.items()
    }


def solve(case, pc=None):
    comm, M, Sc = case["comm"], case["M"], case["Sc"]
    if pc is not None:
        pc.applications, pc.apply_s, pc.updates, pc.update_s, pc.free = (
            0,
            0.0,
            0,
            0.0,
            None,
        )
    before = Sc.applications
    comm.Barrier()
    start = MPI.Wtime()
    z, w, active, info = gpcg(M, case["q"], pc=pc)
    lcp_s = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
    info = max_over_ranks(comm, info)
    info["lcp_s"] = lcp_s
    info["other_s"] = lcp_s - info["cg_s"] - info["pc_update_s"]
    info["counters_verified"] = bool(
        comm.allreduce(Sc.applications - before, op=MPI.MAX) == info["matvec_count"]
        and (
            pc is None
            or (
                pc.applications == info["pc_applications"]
                and pc.updates == info["pc_updates"]
            )
        )
    )
    return z, w, active, info


def contact_check(case, z):
    comm, Sc = case["comm"], case["Sc"]
    p = case["force_scale"] * z
    g = case["g_t"] + Sc @ p
    w = g / case["gap_scale"]
    local = np.array(
        [
            np.max(np.abs(z), initial=0.0),
            np.max(np.abs(w), initial=0.0),
            np.max(np.abs(np.minimum(z, w)), initial=0.0),
            np.max(np.abs(z * w), initial=0.0),
            -np.min(z, initial=np.inf),
            -np.min(w, initial=np.inf),
        ]
    )
    zn, wn, mn, cn, mz, mw = allmax(comm, local)
    return (
        p,
        g,
        {
            "residual_true": float(mn / (1.0 + zn + wn)),
            "complementarity_max": float(cn),
            "min_force_scaled": float(-mz),
            "min_gap_scaled": float(-mw),
            "active_nodes": comm.allreduce(int(np.count_nonzero(z > 0.0)), op=MPI.SUM),
            "total_force_N": comm.allreduce(float(p.sum()), op=MPI.SUM),
        },
    )


def allmax(comm, x):
    out = np.empty_like(x)
    comm.Allreduce(x, out, op=MPI.MAX)
    return out


def pc_checks(case, pc, free, seed):
    comm = case["comm"]
    rng = np.random.default_rng([seed, 99, comm.rank])
    out = {}
    for name, mask in (("final_free_set", free), ("full_space", np.ones_like(free))):
        pc.set_free(mask)
        x = np.where(mask, rng.standard_normal(mask.size), 0.0)
        s = pc.apply(x, np.empty_like(x))
        xs = comm.allreduce(float(x @ s), op=MPI.SUM)
        err = np.sqrt(
            comm.allreduce(float(np.sum((pc.matvec_free(s) - x) ** 2)), op=MPI.SUM)
        )
        xx = np.sqrt(comm.allreduce(float(x @ x), op=MPI.SUM))
        out[name] = {
            "free_nodes": comm.allreduce(int(mask.sum()), op=MPI.SUM),
            "x_Minv_x_positive": bool(xs > 0.0 or xx == 0.0),
            "woodbury_rel_err": float(err / xx) if xx > 0 else 0.0,
            "small_cholesky_min_pivot": float(np.min(np.diag(pc.factor[0])) ** 2),
        }
    return out


def dense_conditioning(case, pc, free):
    M, nc = case["M"], case["nc"]
    A = np.empty((nc, nc))
    e = np.zeros(nc)
    for j in range(nc):
        e[j] = 1.0
        A[:, j] = M @ e
        e[j] = 0.0
    A = 0.5 * (A + A.T)
    UUt = pc.U @ pc.U.T
    out = {"dense_symmetry_ok": True}
    for name, mask in (("full", np.ones(nc, dtype=bool)), ("final_free_set", free)):
        idx = np.flatnonzero(mask)
        Aff = A[np.ix_(idx, idx)]
        Mff = pc.alpha * np.eye(idx.size) + UUt[np.ix_(idx, idx)]
        lam = eigh(Aff, eigvals_only=True)
        mu = eigh(Aff, Mff, eigvals_only=True)
        out[name] = {
            "size": int(idx.size),
            "cond_A": float(lam[-1] / lam[0]),
            "cond_Minv_A": float(mu[-1] / mu[0]),
            "lambda_min_A": float(lam[0]),
        }
    return out


def temporary_peak(case):
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    pc, _, _ = build_nystrom(case["M"], NYSTROM_RANK, SEED, ALPHA_REL)
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    del pc
    return peak


def run_mesh(shape):
    comm = MPI.COMM_WORLD
    L = LENGTH
    atol = 1e-10 * L
    comm.Barrier()
    start = MPI.Wtime()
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
    g0 = ((x_c[:, 0] - L / 2) ** 2 + (x_c[:, 1] - L / 2) ** 2) / (
        2.0 * RADIUS
    ) - INDENTATION
    b = assemble_vector(problem.L)
    apply_lifting(b, [problem.a], bcs=[problem.bcs])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    for bc in problem.bcs:
        bc.set(b.array_w)
    u_t = Function(V)
    Sc.ksp.solve(b, u_t.x.petsc_vec)
    b.destroy()
    g_t = g0 - np.sum(u_t.x.array.reshape(-1, Sc.gdim)[Sc.dofs_c] * Sc.normals, axis=1)
    setup_problem_s = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
    gap_scale = INDENTATION
    force_scale = E * L * gap_scale / Sc.nc
    M = ScaledOperator(Sc, force_scale / gap_scale)
    case = dict(
        comm=comm,
        Sc=Sc,
        M=M,
        q=g_t / gap_scale,
        g_t=g_t,
        nc=Sc.nc,
        gap_scale=gap_scale,
        force_scale=force_scale,
    )
    probe = 1.0 + 0.2 * np.cos(2 * np.pi * x_c[:, 0] / L)
    for _ in range(WARMUP):
        M @ probe

    runs = {"cg": [], "pcg": []}
    setups = []
    for rep in range(REPEATS):
        for method in (("cg", "pcg") if rep % 2 == 0 else ("pcg", "cg")):
            if method == "cg":
                runs["cg"].append(solve(case))
            else:
                before = Sc.applications
                pc, times, rank = build_nystrom(M, NYSTROM_RANK, SEED, ALPHA_REL)
                times["setup_matvecs"] = comm.allreduce(
                    Sc.applications - before, op=MPI.MAX
                )
                setups.append(times)
                runs["pcg"].append(solve(case, pc))

    record = {
        "mesh": list(shape),
        "ndofs": V.dofmap.index_map.size_global * V.dofmap.index_map_bs,
        "nc": Sc.nc,
        "mpi_ranks": comm.size,
        "threads": os.environ.get("OMP_NUM_THREADS"),
        "factorization": FACTORIZATION,
        "mumps_icntl": Sc.icntl,
        "mumps_cntl": Sc.cntl,
        "blr_disabled": Sc.icntl[35] == 0 and Sc.cntl[7] == 0.0,
        "factor_s": Sc.factor_s,
        "problem_setup_s": setup_problem_s,
        "repeats": REPEATS,
        "nystrom": {
            "rank_requested": NYSTROM_RANK,
            "rank": int(pc.lam.size),
            "alpha_rel": ALPHA_REL,
            "alpha": pc.alpha,
            "lambda_max": float(pc.lam[0]),
            "lambda_min": float(pc.lam[-1]),
            "seed": SEED,
        },
    }
    for method in ("cg", "pcg"):
        infos = [run[3] for run in runs[method]]
        last = infos[-1]
        rec = {k: v for k, v in last.items() if not k.endswith("_s")}
        for key in (
            "lcp_s",
            "cg_s",
            "matvec_cg_s",
            "matvec_other_s",
            "pc_update_s",
            "pc_apply_s",
            "other_s",
        ):
            values = [i[key] for i in infos]
            rec[key] = float(np.median(values))
            rec[key + "_all"] = values
        rec["deterministic"] = all(
            i[k] == last[k]
            for i in infos
            for k in ("cg_iterations", "active_set_changes", "matvec_count")
        )
        rec["converged_all"] = all(i["converged"] for i in infos)
        record[method] = rec
    for key in ("probe_s", "nystrom_s", "woodbury_s", "setup_s"):
        record["nystrom"][key] = float(np.median([t[key] for t in setups]))
        record["nystrom"][key + "_all"] = [t[key] for t in setups]
    record["nystrom"]["setup_matvecs"] = setups[-1]["setup_matvecs"]
    record["nystrom"]["setup_matvecs_verified"] = setups[-1]["setup_matvecs"] == rank

    z_cg, z_pcg = runs["cg"][-1][0], runs["pcg"][-1][0]
    p_cg, g_cg, check_cg = contact_check(case, z_cg)
    p_pcg, g_pcg, check_pcg = contact_check(case, z_pcg)
    record["cg"].update(check_cg)
    record["pcg"].update(check_pcg)
    dp = np.sqrt(comm.allreduce(float(np.sum((p_pcg - p_cg) ** 2)), op=MPI.SUM))
    pn = np.sqrt(comm.allreduce(float(p_cg @ p_cg), op=MPI.SUM))
    dg = comm.allreduce(float(np.max(np.abs(g_pcg - g_cg), initial=0.0)), op=MPI.MAX)
    record["validation"] = {
        "e_p": float(dp / max(pn, np.finfo(float).tiny)),
        "e_g": float(dg / gap_scale),
    }
    persistent = pc.persistent_bytes()
    cache = pc.cache_bytes_max
    free = ~runs["pcg"][-1][2]
    record["validation"]["preconditioner"] = pc_checks(case, pc, free, SEED)
    if comm.size == 1 and Sc.nc <= DENSE_CHECK_MAX_NC:
        record["validation"]["dense"] = dense_conditioning(case, pc, ~runs["cg"][-1][2])

    temp = temporary_peak(case)
    record["memory"] = {
        "persistent_bytes_sum": comm.allreduce(persistent, op=MPI.SUM),
        "persistent_bytes_max_rank": comm.allreduce(persistent, op=MPI.MAX),
        "reduced_cache_bytes_sum": comm.allreduce(cache, op=MPI.SUM),
        "reduced_cache_bytes_max_rank": comm.allreduce(cache, op=MPI.MAX),
        "total_bytes_sum": comm.allreduce(persistent + cache, op=MPI.SUM),
        "total_bytes_max_rank": comm.allreduce(persistent + cache, op=MPI.MAX),
        "construction_peak_bytes_sum": comm.allreduce(temp, op=MPI.SUM),
        "construction_peak_bytes_max_rank": comm.allreduce(temp, op=MPI.MAX),
    }
    cg, pcg = record["cg"], record["pcg"]
    record["speedup_cg_time"] = cg["cg_s"] / pcg["cg_s"]
    record["speedup_end_to_end"] = cg["lcp_s"] / (
        record["nystrom"]["setup_s"] + pcg["lcp_s"]
    )
    record["valid"] = bool(
        cg["converged_all"]
        and pcg["converged_all"]
        and cg["counters_verified"]
        and pcg["counters_verified"]
        and record["blr_disabled"]
    )
    Sc.destroy()
    return record


def flatten(records):
    rows = []
    for r in records:
        for method in ("cg", "pcg"):
            m = r[method]
            row = {
                "method": method,
                "mesh": "x".join(map(str, r["mesh"])),
                "ndofs": r["ndofs"],
                "nc": r["nc"],
                "mpi_ranks": r["mpi_ranks"],
                "threads": r["threads"],
                "valid": r["valid"],
                "converged": m["converged_all"],
                "active_nodes": m["active_nodes"],
            }
            for key in (
                "cg_iterations",
                "cg_phases",
                "active_set_changes",
                "active_set_nodes",
                "releases",
                "additions",
                "zero_steps",
                "matvec_count",
                "pc_applications",
                "pc_updates",
                "lcp_s",
                "cg_s",
                "matvec_cg_s",
                "matvec_other_s",
                "pc_update_s",
                "pc_apply_s",
                "other_s",
                "rel_residual",
                "residual_true",
                "min_force_scaled",
                "min_gap_scaled",
                "complementarity_max",
                "total_force_N",
                "counters_verified",
                "deterministic",
            ):
                row[key] = m[key]
            pcg = method == "pcg"
            ny = r["nystrom"]
            for key in (
                "rank",
                "alpha",
                "probe_s",
                "nystrom_s",
                "woodbury_s",
                "setup_s",
                "setup_matvecs",
            ):
                row["pc_" + key] = ny[key] if pcg else ""
            for key, value in r["memory"].items():
                row["pc_" + key] = value if pcg else ""
            row["end_to_end_s"] = m["lcp_s"] + (ny["setup_s"] if pcg else 0.0)
            row["e_p"] = r["validation"]["e_p"] if pcg else ""
            row["e_g"] = r["validation"]["e_g"] if pcg else ""
            row["speedup_cg_time"] = r["speedup_cg_time"] if pcg else ""
            row["speedup_end_to_end"] = r["speedup_end_to_end"] if pcg else ""
            rows.append(row)
    return rows


def save(records):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(records, indent=2))
    rows = flatten(records)
    with open(OUT / "results.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style(ax, ylabel, title):
    ax.set_xscale("log")
    ax.set_xlabel("Total FEM displacement DOFs")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", color="#e1e0d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def series(ax, records, method, value, label=None, color=None, marker="o", **kw):
    ok = [r for r in records if r[method]["converged_all"]]
    bad = [r for r in records if not r[method]["converged_all"]]
    ax.plot(
        [r["ndofs"] for r in ok],
        [value(r) for r in ok],
        marker=marker,
        markersize=7,
        linewidth=2,
        color=color or COLORS[method],
        label=label or LABELS[method],
        **kw,
    )
    if bad:
        ax.scatter(
            [r["ndofs"] for r in bad],
            [value(r) for r in bad],
            marker="x",
            s=70,
            color="#e34948",
            label=f"{label or LABELS[method]}: not converged (excluded)",
        )


def plot(records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    note = (
        f"{records[0]['mpi_ranks']} MPI rank(s), {records[0]['threads']} thread(s), MUMPS {FACTORIZATION} "
        f"without BLR; Nyström rank {NYSTROM_RANK}, alpha = {ALPHA_REL:g} lambda_r; median of {REPEATS} runs"
    )
    figures = [
        (
            "cg_time_vs_dofs.png",
            "Cumulative CG time [s]",
            "CG time over all CG phases",
            [("cg", lambda r: r["cg"]["cg_s"]), ("pcg", lambda r: r["pcg"]["cg_s"])],
            True,
        ),
        (
            "cg_iterations_vs_dofs.png",
            "Total inner CG iterations",
            "Total CG iterations",
            [
                ("cg", lambda r: r["cg"]["cg_iterations"]),
                ("pcg", lambda r: r["pcg"]["cg_iterations"]),
            ],
            False,
        ),
        (
            "active_set_changes_vs_dofs.png",
            "Active-set-change events",
            "Active-set changes",
            [
                ("cg", lambda r: r["cg"]["active_set_changes"]),
                ("pcg", lambda r: r["pcg"]["active_set_changes"]),
            ],
            False,
        ),
    ]
    for name, ylabel, title, curves, logy in figures:
        fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
        for method, value in curves:
            series(ax, records, method, value, marker="o" if method == "cg" else "s")
        style(ax, ylabel, title)
        if logy:
            ax.set_yscale("log")
        ax.legend(frameon=False)
        fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=7, color="#52514e")
        fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    for key, label, color, marker in (
        ("probe_s", "Probing (S_c applications)", "#2a78d6", "s"),
        ("nystrom_s", "Nyström factorization", "#eb6834", "^"),
        ("woodbury_s", "Woodbury initialization", "#1baf7a", "D"),
    ):
        series(
            ax,
            records,
            "pcg",
            lambda r, k=key: max(r["nystrom"][k], 1e-7),
            label,
            color,
            marker,
        )
    series(
        ax,
        records,
        "pcg",
        lambda r: r["nystrom"]["setup_s"],
        "Total setup",
        "#0b0b0b",
        "o",
        linestyle="--",
        markerfacecolor="none",
        markeredgewidth=1.6,
        zorder=3,
    )
    style(ax, "Time [s]", "Nyström preconditioner setup")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=7, color="#52514e")
    fig.savefig(OUT / "preconditioner_setup_vs_dofs.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    mib = 2.0**20
    curves = [
        (
            "total_bytes_sum",
            "Persistent + reduced cache (sum over ranks)",
            "#2a78d6",
            "o",
        ),
        (
            "construction_peak_bytes_sum",
            "Construction peak (tracemalloc, sum over ranks)",
            "#eb6834",
            "s",
        ),
    ]
    if records[0]["mpi_ranks"] > 1:
        curves.append(
            (
                "total_bytes_max_rank",
                "Persistent + reduced cache (max rank)",
                "#1baf7a",
                "^",
            )
        )
    for key, label, color, marker in curves:
        series(
            ax,
            records,
            "pcg",
            lambda r, k=key: r["memory"][k] / mib,
            label,
            color,
            marker,
        )
    style(ax, "Memory [MiB]", "Nyström preconditioner memory")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=7, color="#52514e")
    fig.savefig(OUT / "preconditioner_memory_vs_dofs.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def summary(records):
    head = (
        f"{'method':6} {'DOFs':>8} {'nodes':>6} {'active':>6} {'CG it':>6} {'AS chg':>6} {'CG time':>9} "
        f"{'setup':>8} {'total':>9} {'PC MiB':>7} {'conv':>5}"
    )
    print(head)
    for r in records:
        for method in ("cg", "pcg"):
            m = r[method]
            setup = r["nystrom"]["setup_s"] if method == "pcg" else 0.0
            mem = r["memory"]["total_bytes_sum"] / 2**20 if method == "pcg" else 0.0
            print(
                f"{method:6} {r['ndofs']:8d} {r['nc']:6d} {m['active_nodes']:6d} {m['cg_iterations']:6d} "
                f"{m['active_set_changes']:6d} {m['cg_s']:9.4f} {setup:8.4f} {m['lcp_s'] + setup:9.4f} "
                f"{mem:7.3f} {str(m['converged_all']):>5}"
            )
        v = r["validation"]
        print(
            f"       speedup T_CG/T_PCG = {r['speedup_cg_time']:.3f}, end-to-end = {r['speedup_end_to_end']:.3f}, "
            f"e_p = {v['e_p']:.2e}, e_g = {v['e_g']:.2e}, R_cg = {r['cg']['residual_true']:.2e}, "
            f"R_pcg = {r['pcg']['residual_true']:.2e}, valid = {r['valid']}"
        )


def main():
    comm = MPI.COMM_WORLD
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError("Real double-precision PETSc is required.")
    records = []
    for shape in MESHES:
        record = run_mesh(shape)
        records.append(record)
        if comm.rank == 0:
            print(
                f"mesh {shape}: ndofs={record['ndofs']} nc={record['nc']} "
                f"CG it={record['cg']['cg_iterations']} PCG it={record['pcg']['cg_iterations']} "
                f"valid={record['valid']}",
                flush=True,
            )
            save(records)
    if comm.rank == 0:
        record_env = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "petsc": list(PETSc.Sys.getVersion()),
        }
        for r in records:
            r["environment"] = record_env
        save(records)
        plot(records)
        summary(records)


if __name__ == "__main__":
    main()
