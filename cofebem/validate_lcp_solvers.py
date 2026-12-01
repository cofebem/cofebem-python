import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sps
from scipy.optimize import nnls
from scipy.sparse.linalg import LinearOperator, eigsh
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx.mesh import create_box, locate_entities_boundary, meshtags, CellType
from dolfinx.fem import Constant, Function, functionspace, dirichletbc, form, locate_dofs_topological
from dolfinx.fem.petsc import LinearProblem, apply_lifting, assemble_matrix, assemble_vector
from ufl import (FacetNormal, Identity, Measure, SpatialCoordinate, TestFunction, TrialFunction, as_vector, dx,
                 grad, inner, sym, tr)

MESHES = [(40, 40, 5), (50, 50, 5)]
LENGTH = 1.0
E = 1e9
NU = 0.3
RADIUS = 2.0
PATCH = (0.5, 0.5, 0.2)
T_REF = 1.0e8
POSITIONS = [(0.5, 0.5), (0.4, 0.5), (0.3, 0.4), (0.2, 0.3)]
DEPTHS_A = [0.002, 0.04]
LOADS = [(0.0, 0.0), (1.0, 0.0), (4.0, 0.0), (4.0, 2.0)]
DEPTH_B = 0.02
COMBINED = [((0.3, 0.4), (4.0, 0.0), 0.04), ((0.3, 0.4), (4.0, 2.0), 0.04), ((0.2, 0.3), (4.0, 2.0), 0.06)]
FEM_QP = [("fem20_centered", (20, 20, 5), (0.5, 0.5), None, 0.02),
          ("fem20_offset_load", (20, 20, 5), (0.3, 0.4), (4.0, 2.0), 0.02),
          ("fem40_combined", (40, 40, 5), (0.2, 0.3), (4.0, 2.0), 0.06)]
GPCG_CASES = [("centered", (0.5, 0.5), None, 0.002), ("centered", (0.5, 0.5), None, 0.04),
              ("offset", (0.2, 0.3), None, 0.04), ("load", (0.5, 0.5), (4.0, 2.0), 0.02),
              ("combined", (0.2, 0.3), (4.0, 2.0), 0.06)]
ALPHA_SWEEP = [0.5, 1.0, 1.5, 1.9, 2.0, 2.2]
FACTORIZATION = "lu"
MUMPS_ICNTL = {4: 0, 28: 1, 7: 5, 8: 7, 10: 0, 11: 0, 35: 0, 36: 0, 37: 0}
MUMPS_CNTL = {7: 0.0}
TOL = 1e-9
MAX_ITER = 20000
REPEATS = 3
WARMUP = 3
GPCG_MU = 0.25
GPCG_ETA1 = 0.25
GPCG_ETA2 = 0.25
LS_MAX = 60
MPRGP_GAMMA = 1.0
MPRGP_ALPHA = 1.9
POWER_RTOL = 1e-3
POWER_MAX = 100
LANCZOS_TOL = 1e-10
TAO_GATOL = 1e-9
TAO_MAX_IT = 1000
TAO_BUDGET_IT = [2, 5, 10, 20, 50, 100, 200]
AGREE_P = 1e-5
AGREE_G = 1e-6
SUPPORT_TOL = 1e-6
SOLVERS = ("ascg", "gpcg", "gpcg_cont", "mprgp", "mprgp_safe")
GPCG_ETA2_REDUCE = 0.1
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "lcp_validation"
PREV = ROOT / "results" / "lcp_solvers" / "results.json"
COLORS = {"ascg": "#2a78d6", "gpcg": "#eb6834", "gpcg_cont": "#eb6834", "mprgp": "#1baf7a", "mprgp_safe": "#1baf7a", "tao": "#52514e",
          "tao_ilu": "#52514e"}
MARKERS = {"ascg": "o", "gpcg": "s", "gpcg_cont": "P", "mprgp": "^", "mprgp_safe": "v", "tao": "D", "tao_ilu": "d"}
STYLES = {"ascg": "-", "gpcg": "-", "gpcg_cont": "--", "mprgp": "-", "mprgp_safe": "--", "tao": "-"}
LABELS = {"ascg": "ASCG (reference)", "gpcg": "GPCG as benchmarked (CG restart)",
          "gpcg_cont": "GPCG with (3.10): η2 ×0.1 and CG continuation", "mprgp": "MPRGP, ᾱ=1.9/λ_power",
          "mprgp_safe": "MPRGP, ᾱ=1.9/λ_up (Lanczos bound)", "tao": "PETSc/TAO GPCG, PC none",
          "tao_ilu": "PETSc/TAO GPCG, default PC (ILU)"}


def problem_setup(mesh, material, locate_u, locate_t, locate_c, t0, petsc_options):
    fdim = mesh.topology.dim - 1
    gdim = mesh.geometry.dim
    lmbda = material["E"] * material["nu"] / ((1.0 + material["nu"]) * (1.0 - 2.0 * material["nu"]))
    mu = material["E"] / (2.0 * (1.0 + material["nu"]))
    V = functionspace(mesh, ("Lagrange", 1, (gdim,)))
    u, v = TrialFunction(V), TestFunction(V)

    def epsilon(x):
        return sym(grad(x))

    def sigma(x):
        return lmbda * tr(epsilon(x)) * Identity(gdim) + 2.0 * mu * epsilon(x)

    f = Constant(mesh, np.zeros(gdim, dtype=PETSc.ScalarType))
    t0 = Constant(mesh, np.asarray(t0, dtype=PETSc.ScalarType))
    u0 = Constant(mesh, np.zeros(gdim, dtype=PETSc.ScalarType))
    tc = Function(V)
    facets = [locate_entities_boundary(mesh, fdim, loc) for loc in (locate_u, locate_t, locate_c)]
    indices = np.hstack(facets).astype(np.int32)
    values = np.hstack([np.full(f_.size, i, dtype=np.int32) for i, f_ in enumerate(facets)])
    if mesh.comm.allreduce(int(np.unique(indices).size != indices.size)):
        raise ValueError("Gamma_u, Gamma_t and Gamma_c must not share facets.")
    order = np.argsort(indices)
    mt = meshtags(mesh, fdim, indices[order], values[order])
    ds = Measure("ds", domain=mesh, subdomain_data=mt)
    bc = dirichletbc(u0, locate_dofs_topological(V, fdim, facets[0]), V)
    a = inner(sigma(u), epsilon(v)) * dx
    L = inner(f, v) * dx + inner(t0, v) * ds(1) + inner(tc, v) * ds(2)
    problem = LinearProblem(a, L, bcs=[bc], petsc_options_prefix="sc_", petsc_options=dict(petsc_options))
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
        self.F = self.ksp.getPC().getFactorMatrix()
        self.factor_handle = self.F.handle
        self.icntl = {i: int(self.F.getMumpsIcntl(i)) for i in MUMPS_ICNTL}
        self.cntl = {i: float(self.F.getMumpsCntl(i)) for i in MUMPS_CNTL}
        if self.icntl != MUMPS_ICNTL or self.cntl != MUMPS_CNTL:
            raise RuntimeError(f"MUMPS changed the requested controls: {self.icntl} {self.cntl}")
        self.f = self.K.createVecLeft()
        self.u = self.K.createVecRight()
        self.f.set(0.0)
        self.fc = np.empty_like(self.normals)

    def __matmul__(self, fc_n):
        np.multiply(np.asarray(fc_n, dtype=PETSc.ScalarType)[:, None], self.normals, out=self.fc)
        self.f.array_w.reshape(-1, self.gdim)[self.dofs_c] = self.fc
        self.ksp.solve(self.f, self.u)
        self.applications += 1
        uc = self.u.array_r.reshape(-1, self.gdim)[self.dofs_c]
        return np.einsum("ij,ij->i", uc, self.normals)

    def same_factorization(self):
        return self.ksp.getPC().getFactorMatrix().handle == self.factor_handle

    def destroy(self):
        self.f.destroy()
        self.u.destroy()


class ScaledOperator:
    def __init__(self, Sc, factor):
        self.Sc = Sc
        self.factor = factor
        self.comm = Sc.comm
        self.nc_loc = Sc.nc_loc

    def __matmul__(self, v):
        return self.factor * (self.Sc @ v)


class DenseOperator:
    def __init__(self, A, comm=MPI.COMM_SELF):
        self.A = A
        self.comm = comm
        self.nc_loc = A.shape[0]

    def __matmul__(self, v):
        return self.A @ v


class Counted:
    def __init__(self, op):
        self.op = op
        self.comm = op.comm
        self.nc_loc = op.nc_loc
        self.count = 0
        self.seconds = 0.0

    def __matmul__(self, v):
        start = MPI.Wtime()
        y = self.op @ v
        self.seconds += MPI.Wtime() - start
        self.count += 1
        return y


def gdot(comm, *pairs):
    local = np.array([float(x @ y) for x, y in pairs])
    total = np.empty_like(local)
    comm.Allreduce(local, total, op=MPI.SUM)
    return total if len(pairs) > 1 else float(total[0])


def ginf(comm, *vectors):
    local = np.array([np.max(np.abs(v), initial=0.0) for v in vectors])
    total = np.empty_like(local)
    comm.Allreduce(local, total, op=MPI.MAX)
    return total


def gmin(comm, value):
    return comm.allreduce(float(value), op=MPI.MIN)


def gany(comm, flag):
    return comm.allreduce(bool(flag), op=MPI.LOR)


def initial(M, q, z0):
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    z = np.zeros(q.size) if z0 is None else np.maximum(np.asarray(z0, dtype=np.float64).reshape(-1), 0.0)
    if gany(M.comm, q.size != M.nc_loc or z.size != q.size or not np.all(np.isfinite(q)) or not np.all(np.isfinite(z))):
        raise ValueError("q and z0 must be finite vectors matching the local operator size.")
    return q, z


class Faces:
    def __init__(self, comm, z):
        self.comm = comm
        self.A = z == 0.0
        self.toggles = np.zeros(z.size, dtype=np.int64)
        self.changes = 0
        self.nodes = 0

    def update(self, z):
        A = z == 0.0
        flip = A != self.A
        diff = self.comm.allreduce(int(np.count_nonzero(flip)), op=MPI.SUM)
        if diff:
            self.changes += 1
            self.nodes += diff
            self.toggles += flip
            self.A = A

    def counters(self):
        return {"active_set_changes": self.changes, "active_set_nodes": self.nodes,
                "max_node_toggles": self.comm.allreduce(int(np.max(self.toggles, initial=0)), op=MPI.MAX)}


def finish(M, q, z, w, fresh, start_count, start_time, breakdown, tol, counters):
    if not fresh:
        w = M @ z + q
    z_norm, w_norm, residual = ginf(M.comm, z, w, np.minimum(z, w))
    rel = residual / (1.0 + z_norm + w_norm)
    info = {"converged": bool(not breakdown and rel <= tol), "numerical_breakdown": bool(breakdown),
            "matvec_count": M.count - start_count, "residual": float(residual), "rel_residual": float(rel),
            "wall_time": MPI.Wtime() - start_time}
    info.update(counters)
    return z, w, info


def ascg(M, q, tol=TOL, max_iter=MAX_ITER, z0=None):
    comm = M.comm
    start_count, start_time = M.count, MPI.Wtime()
    q, z = initial(M, q, z0)
    n = q.size
    eps = np.finfo(np.float64).eps
    c = dict(iterations=0, cg_iterations=0, cg_phases=0, blocking_steps=0, releases=0, native_active_set_changes=0)
    w = M @ z + q
    fresh = True
    faces = Faces(comm, z)
    active = (z == 0.0) & (w >= 0.0)
    breakdown = False
    while c["iterations"] < max_iter and M.count - start_count < max_iter:
        z_norm, w_norm, residual = ginf(comm, z, w, np.minimum(z, w))
        scale = 1.0 + z_norm + w_norm
        if residual <= tol * scale:
            if fresh:
                break
            w = M @ z + q
            fresh = True
            continue
        r = np.where(active, 0.0, -w)
        if ginf(comm, r)[0] <= tol * scale:
            candidates = np.where(active & (w < -tol * scale), w, np.inf)
            j = int(np.argmin(candidates)) if n else -1
            value = float(candidates[j]) if n else np.inf
            value, owner = comm.allreduce((value, comm.rank), op=MPI.MINLOC)
            if not np.isfinite(value):
                if fresh:
                    break
                w = M @ z + q
                fresh = True
                continue
            if comm.rank == owner:
                active[j] = False
            c["releases"] += 1
            c["native_active_set_changes"] += 1
            c["iterations"] += 1
            continue
        d = r.copy()
        rr = gdot(comm, (r, r))
        c["cg_phases"] += 1
        while c["iterations"] < max_iter and M.count - start_count < max_iter:
            d[active] = 0.0
            Md = M @ d
            curvature = gdot(comm, (d, Md))
            if not np.isfinite(curvature) or curvature <= 0.0:
                breakdown = True
                break
            alpha_cg = rr / curvature
            decreasing = d < 0.0
            alpha_max = gmin(comm, np.min(-z[decreasing] / d[decreasing], initial=np.inf))
            alpha = min(alpha_cg, alpha_max)
            if alpha < 0.0 or not np.isfinite(alpha):
                breakdown = True
                break
            z += alpha * d
            w += alpha * Md
            fresh = False
            c["cg_iterations"] += 1
            c["iterations"] += 1
            zero_tol = 1000.0 * eps * max(1.0, ginf(comm, z)[0])
            if gany(comm, np.any(z < -zero_tol)):
                breakdown = True
                break
            hit_boundary = np.isfinite(alpha_max) and alpha_max <= alpha_cg
            snap = z < 0.0
            if hit_boundary:
                hit = (z <= zero_tol) & decreasing
                active[hit] = True
                snap |= hit
                c["blocking_steps"] += 1
                c["native_active_set_changes"] += 1
            changed = gany(comm, np.any(z[snap] != 0.0))
            z[snap] = 0.0
            faces.update(z)
            if changed:
                w = M @ z + q
                fresh = True
            if hit_boundary:
                break
            r_new = np.where(active, 0.0, -w)
            z_norm, w_norm, r_norm = ginf(comm, z, w, r_new)
            if r_norm <= tol * (1.0 + z_norm + w_norm):
                break
            rr_new = gdot(comm, (r_new, r_new))
            if not np.isfinite(rr_new) or rr_new <= 0.0:
                breakdown = True
                break
            if changed:
                break
            d *= rr_new / rr
            d += r_new
            rr = rr_new
        if breakdown:
            break
    c.update(faces.counters())
    return finish(M, q, z, w, fresh, start_count, start_time, breakdown, tol, c)


def gpcg(M, q, tol=TOL, max_iter=MAX_ITER, z0=None, mu=GPCG_MU, eta1=GPCG_ETA1, eta2=GPCG_ETA2, ls_max=LS_MAX,
         eta2_reduce=None, gp_limit=None, strong_free=False, trace=None):
    comm = M.comm
    start_count, start_time = M.count, MPI.Wtime()
    q, z = initial(M, q, z0)
    c = dict(iterations=0, gp_iterations=0, cg_iterations=0, cg_phases=0, projected_searches=0,
             line_search_trials=0, phase_transitions=0)
    w = M @ z + q
    fresh = True
    faces = Faces(comm, z)
    breakdown = False

    def search(d, Md, alpha):
        nonlocal z, w
        for _ in range(ls_max):
            c["line_search_trials"] += 1
            trial = z + alpha * d
            clipped = gany(comm, np.any(trial < 0.0))
            np.maximum(trial, 0.0, out=trial)
            s = trial - z
            Ms = M @ s if clipped else alpha * Md
            ws, sMs = gdot(comm, (w, s), (s, Ms))
            if ws < 0.0 and ws + 0.5 * sMs <= mu * ws:
                z = trial
                w = w + Ms
                return -(ws + 0.5 * sMs), alpha, clipped
            alpha *= min(0.5, max(0.1, -ws / sMs)) if ws < 0.0 and sMs > 0.0 else 0.1
        return None, alpha, True

    phase = "gp"
    gp_steps, gp_max = 0, 0.0
    eta, cont = eta2, False
    while M.count - start_count < max_iter:
        z_norm, w_norm, residual = ginf(comm, z, w, np.minimum(z, w))
        scale = 1.0 + z_norm + w_norm
        if residual <= tol * scale:
            if fresh:
                break
            w = M @ z + q
            fresh = True
            cont = False
            continue
        if phase == "gp":
            A_old = z == 0.0
            wp = np.where(z > 0.0, w, np.minimum(w, 0.0))
            Mwp = M @ wp
            wpwp, wpMwp = gdot(comm, (wp, wp), (wp, Mwp))
            if not wpMwp > 0.0:
                breakdown = True
                break
            alpha0 = wpwp / wpMwp
            decrease, alpha, clipped = search(-wp, -Mwp, alpha0)
            if decrease is None:
                breakdown = True
                break
            fresh = False
            c["gp_iterations"] += 1
            c["iterations"] += 1
            faces.update(z)
            changed = comm.allreduce(int(np.count_nonzero(A_old != (z == 0.0))), op=MPI.SUM)
            same = changed == 0
            stalled = (gp_steps > 0 and decrease <= eta1 * gp_max) or (gp_limit is not None and gp_steps + 1 >= gp_limit)
            if trace is not None:
                trace.append({"phase": "gp", "step": gp_steps, "decrease": decrease,
                              "ratio": decrease / gp_max if gp_steps else None, "changed": changed, "same": same,
                              "stalled": stalled, "alpha_over_cauchy": alpha / alpha0, "clipped": clipped})
            gp_steps += 1
            gp_max = max(gp_max, decrease)
            if same or stalled:
                phase = "cg"
                c["phase_transitions"] += 1
            continue
        if not cont:
            free = (z > 0.0) | (w < 0.0) if strong_free else z > 0.0
            r = np.where(free, -w, 0.0)
            if ginf(comm, r)[0] <= tol * scale:
                phase, gp_steps, gp_max, eta = "gp", 0, 0.0, eta2
                c["phase_transitions"] += 1
                continue
            c["cg_phases"] += 1
            d = r.copy()
            rr = gdot(comm, (r, r))
            cg_steps, cg_max = 0, 0.0
        v = np.zeros_like(z)
        Mv = np.zeros_like(z)
        first = cg_steps
        while M.count - start_count < max_iter:
            Md = M @ d
            curvature = gdot(comm, (d, Md))
            if not np.isfinite(curvature) or curvature <= 0.0:
                breakdown = True
                break
            a = rr / curvature
            v += a * d
            Mv += a * Md
            r[free] -= a * Md[free]
            c["cg_iterations"] += 1
            decrease = 0.5 * a * rr
            stop = ginf(comm, r)[0] <= tol * scale or (cg_steps > 0 and decrease <= eta * cg_max)
            cg_steps += 1
            cg_max = max(cg_max, decrease)
            rr_new = gdot(comm, (r, r))
            d *= rr_new / rr
            d += r
            rr = rr_new
            if stop:
                break
        if breakdown:
            break
        decrease, alpha, clipped = search(v, Mv, 1.0)
        if decrease is None:
            breakdown = True
            break
        fresh = False
        c["projected_searches"] += 1
        c["iterations"] += 1
        faces.update(z)
        binding = not gany(comm, np.any((z == 0.0) & (w < -tol * scale)))
        if trace is not None:
            trace.append({"phase": "cg", "cg_steps": cg_steps - first, "alpha": alpha, "clipped": clipped,
                          "binding_equals_active": binding, "eta2": eta, "continued": cont})
        cont = False
        if not binding:
            phase, gp_steps, gp_max, eta = "gp", 0, 0.0, eta2
            c["phase_transitions"] += 1
        elif eta2_reduce is not None:
            eta *= eta2_reduce
            cont = alpha == 1.0 and not clipped and rr > 0.0
    c.update(faces.counters())
    return finish(M, q, z, w, fresh, start_count, start_time, breakdown, tol, c)


def norm_estimate(M, rtol=POWER_RTOL, max_iter=POWER_MAX):
    comm = M.comm
    x = np.ones(M.nc_loc)
    x /= np.sqrt(gdot(comm, (x, x)))
    lam = 0.0
    for k in range(1, max_iter + 1):
        y = M @ x
        lam_new, yy = gdot(comm, (x, y), (y, y))
        x = y / np.sqrt(yy)
        if abs(lam_new - lam) <= rtol * lam_new:
            return lam_new, k
        lam = lam_new
    return lam, max_iter


def lanczos_bound(M, tol=LANCZOS_TOL):
    if M.comm.size != 1:
        raise RuntimeError("lanczos_bound runs on one MPI rank.")
    n = M.nc_loc
    start = M.count
    theta, x = eigsh(LinearOperator((n, n), matvec=lambda v: M @ np.asarray(v).reshape(-1), dtype=np.float64),
                     k=1, which="LA", tol=tol, v0=np.ones(n))
    x = x[:, 0] / np.linalg.norm(x[:, 0])
    residual = float(np.linalg.norm(M @ x - theta[0] * x))
    return {"lambda_ritz": float(theta[0]), "ritz_residual": residual, "lambda_up": float(theta[0]) + residual,
            "matvecs": M.count - start}


def mprgp(M, q, tol=TOL, max_iter=MAX_ITER, z0=None, gamma=MPRGP_GAMMA, alpha_fraction=MPRGP_ALPHA, norm=None,
          reduced=True, trace=None):
    comm = M.comm
    start_count, start_time = M.count, MPI.Wtime()
    q, z = initial(M, q, z0)
    eps = np.finfo(np.float64).eps
    c = dict(iterations=0, cg_iterations=0, cg_steps=0, expansion_steps=0, proportioning_steps=0)
    lam, c["norm_estimate_matvecs"] = norm if norm is not None else norm_estimate(M)
    c["norm_estimate"] = lam
    abar = alpha_fraction / lam
    c["alpha_bar"] = abar
    w = M @ z + q
    fresh = True
    faces = Faces(comm, z)
    breakdown = False
    p = np.where(z > 0.0, w, 0.0)

    def snap(decreasing):
        zero_tol = 1000.0 * eps * max(1.0, ginf(comm, z)[0])
        z[(z < 0.0) | ((z <= zero_tol) & decreasing)] = 0.0

    while M.count - start_count < max_iter:
        z_norm, w_norm, residual = ginf(comm, z, w, np.minimum(z, w))
        if residual <= tol * (1.0 + z_norm + w_norm):
            if fresh:
                break
            w = M @ z + q
            fresh = True
            p = np.where(z > 0.0, w, 0.0)
            continue
        free = z > 0.0
        phi = np.where(free, w, 0.0)
        beta = np.where(free, 0.0, np.minimum(w, 0.0))
        phit = np.where(free, np.minimum(z / abar, phi), 0.0)
        bb, tp = gdot(comm, (beta, beta), (phit if reduced else phi, phi))
        if bb <= gamma * gamma * tp:
            Mp = M @ p
            pMp, wp = gdot(comm, (p, Mp), (w, p))
            if not np.isfinite(pMp) or pMp <= 0.0:
                breakdown = True
                break
            acg = wp / pMp
            positive = p > 0.0
            af = gmin(comm, np.min(z[positive] / p[positive], initial=np.inf))
            if acg <= af:
                z -= acg * p
                w -= acg * Mp
                snap(positive)
                phi = np.where(z > 0.0, w, 0.0)
                p *= -gdot(comm, (phi, Mp)) / pMp
                p += phi
                c["cg_steps"] += 1
                kind = "cg"
            else:
                z -= af * p
                w -= af * Mp
                snap(positive)
                phi = np.where(z > 0.0, w, 0.0)
                trial = np.maximum(z - abar * phi, 0.0)
                w += M @ (trial - z)
                z = trial
                p = np.where(z > 0.0, w, 0.0)
                c["expansion_steps"] += 1
                kind = "expansion"
        else:
            Mb = M @ beta
            bMb = gdot(comm, (beta, Mb))
            if not np.isfinite(bMb) or bMb <= 0.0:
                breakdown = True
                break
            acg = bb / bMb
            z -= acg * beta
            w -= acg * Mb
            p = np.where(z > 0.0, w, 0.0)
            c["proportioning_steps"] += 1
            kind = "proportioning"
        fresh = False
        c["iterations"] += 1
        faces.update(z)
        if trace is not None:
            trace.append((kind, z.copy()))
    c["cg_iterations"] = c["cg_steps"]
    c.update(faces.counters())
    return finish(M, q, z, w, fresh, start_count, start_time, breakdown, tol, c)


SOLVER_FUNCS = {"ascg": ascg, "gpcg": gpcg, "gpcg_cont": gpcg, "mprgp": mprgp, "mprgp_safe": mprgp}


def mprgp_reference(A, q, abar, gamma=MPRGP_GAMMA, tol=TOL, max_iter=MAX_ITER, reduced=True, vectors=False,
                    iterates=False):
    n = q.size
    x = np.zeros(n)
    g = A @ x + q
    p = np.where(x > 0.0, g, 0.0)
    steps = []
    mults = 1

    def objective(x):
        return float(0.5 * x @ (A @ x) + q @ x)

    def rel(x, g):
        return float(np.max(np.abs(np.minimum(x, g))) / (1.0 + np.max(np.abs(x)) + np.max(np.abs(g))))

    f_old = objective(x)
    for k in range(max_iter):
        if rel(x, g) <= tol:
            break
        free = x > 0.0
        gf = np.where(free, g, 0.0)
        gc = np.where(free, 0.0, np.minimum(g, 0.0))
        gr = np.where(free, np.minimum(x / abar, gf), 0.0)
        lhs, rhs = float(gc @ gc), gamma**2 * float((gr if reduced else gf) @ gf)
        rec = {"k": k, "gf_norm": float(np.linalg.norm(gf)), "gc_norm": float(np.linalg.norm(gc)),
               "gr_dot_gf": float(gr @ gf), "gf_dot_gf": float(gf @ gf), "proportional": lhs <= rhs,
               "active_before": int(np.count_nonzero(~free))}
        if vectors:
            rec.update(z=x.tolist(), w=g.tolist(), free_gradient=gf.tolist(), chopped_gradient=gc.tolist(),
                       reduced_free_gradient=gr.tolist())
        x_old, A_old = x.copy(), ~free
        if lhs <= rhs:
            Ap = A @ p
            mults += 1
            pAp = float(p @ Ap)
            acg = float(g @ p) / pAp
            pos = p > 0.0
            ratio = np.full(n, np.inf)
            ratio[pos] = x[pos] / p[pos]
            af = float(ratio.min())
            rec.update(alpha_cg=acg, alpha_f=af, direction_norm=float(np.linalg.norm(p)))
            if vectors:
                rec["direction"] = p.tolist()
            if acg <= af:
                x = x - acg * p
                g = g - acg * Ap
                gf_new = np.where(x > 0.0, g, 0.0)
                beta = float(Ap @ gf_new) / pAp
                p_new = gf_new - beta * p
                Apn = A @ p_new
                conj = abs(float(p_new @ Ap)) / np.sqrt(max(pAp * float(p_new @ Apn), 1e-300))
                p = p_new
                rec.update(kind="cg", step=acg, conjugacy=conj)
            else:
                x = x - af * p
                x[ratio == af] = 0.0
                np.maximum(x, 0.0, out=x)
                g = g - af * Ap
                gf_half = np.where(x > 0.0, g, 0.0)
                A_half = x == 0.0
                x = np.maximum(x - abar * gf_half, 0.0)
                g = A @ x + q
                mults += 1
                p = np.where(x > 0.0, g, 0.0)
                rec.update(kind="expansion", step=af, alpha_bar=abar, half_step_blocked=int(np.count_nonzero(ratio == af)),
                           expansion_released=int(np.count_nonzero(A_half & (x > 0.0))))
        else:
            Agc = A @ gc
            mults += 1
            acg = float(g @ gc) / float(gc @ Agc)
            x = x - acg * gc
            g = g - acg * Agc
            p = np.where(x > 0.0, g, 0.0)
            released = A_old & (x > 0.0)
            expected = A_old & (np.where(A_old, gc, 0.0) < 0.0)
            rec.update(kind="proportioning", step=acg, direction_norm=float(np.linalg.norm(gc)),
                       released=int(np.count_nonzero(released)),
                       released_as_expected=bool(np.array_equal(released, expected)),
                       free_part_unchanged=bool(np.array_equal(x[~A_old], x_old[~A_old])))
            if vectors:
                rec["direction"] = gc.tolist()
        f_new = objective(x)
        rec.update(objective=f_new, decrease=f_old - f_new, rel_residual=rel(x, A @ x + q), min_z=float(x.min()),
                   active_after=int(np.count_nonzero(x == 0.0)),
                   active_released=int(np.count_nonzero(A_old & (x > 0.0))),
                   active_added=int(np.count_nonzero(~A_old & (x == 0.0))))
        f_old = f_new
        if iterates:
            rec["z_after"] = x.copy()
        steps.append(rec)
    g = A @ x + q
    return x, {"steps": steps, "matvecs": mults, "rel_residual": rel(x, g), "converged": rel(x, g) <= tol,
               "iterations": len(steps)}


def disk_fraction(center, delta, n=20000):
    rho = np.sqrt(2.0 * RADIUS * delta)
    x = (np.arange(n) + 0.5) / n * LENGTH
    h = np.sqrt(np.maximum(rho**2 - (x - center[0] * LENGTH) ** 2, 0.0))
    lo = np.maximum(center[1] * LENGTH - h, 0.0)
    hi = np.minimum(center[1] * LENGTH + h, LENGTH)
    return float(np.sum(np.maximum(hi - lo, 0.0)) * LENGTH / n / LENGTH**2)


def mesh_case(shape):
    comm = MPI.COMM_WORLD
    L = LENGTH
    atol = 1e-10 * L
    mesh = create_box(comm, [[0.0, 0.0, 0.0], [L, L, L]], list(shape), CellType.hexahedron)
    xt, zt, rt = PATCH
    problem, mt = problem_setup(
        mesh, {"E": E, "nu": NU},
        lambda x: np.isclose(x[2], 0.0, rtol=0.0, atol=atol),
        lambda x: np.isclose(x[1], L, rtol=0.0, atol=atol) & ((x[0] - xt * L) ** 2 + (x[2] - zt * L) ** 2 <= (rt * L) ** 2),
        lambda x: np.isclose(x[2], L, rtol=0.0, atol=atol),
        [0.0, 0.0, 0.0],
        {"ksp_type": "preonly", "pc_type": FACTORIZATION, "pc_factor_mat_solver_type": "mumps"},
    )
    Sc = Sc_nn(problem, mt)
    V = problem.u.function_space
    x_c = V.tabulate_dof_coordinates()[Sc.dofs_c, : Sc.gdim]
    M = Counted(ScaledOperator(Sc, E * L / Sc.nc))
    probe = 1.0 + 0.2 * np.cos(2 * np.pi * x_c[:, 0] / L)
    for _ in range(WARMUP):
        Sc @ probe
    return {"shape": list(shape), "comm": comm, "Sc": Sc, "M": M, "x_c": x_c, "nc": Sc.nc, "mt": mt, "V": V,
            "problem": problem, "loads": {}, "ndofs": V.dofmap.index_map.size_global * V.dofmap.index_map_bs}


def load_response(case, load):
    if load in case["loads"]:
        return case["loads"][load]
    a, b = load
    V, mt, Sc, problem = case["V"], case["mt"], case["Sc"], case["problem"]
    mesh = V.mesh
    x = SpatialCoordinate(mesh)
    xt, zt, rt = PATCH
    t = as_vector([0.0, 0.0, T_REF * (1.0 + a * (x[0] - xt * LENGTH) / (rt * LENGTH) + b * (x[2] - zt * LENGTH) / (rt * LENGTH))])
    ds = Measure("ds", domain=mesh, subdomain_data=mt)
    rhs = form(inner(t, TestFunction(V)) * ds(1))
    resultant = mesh.comm.allreduce(float(assemble_scalar_z(t, ds)), op=MPI.SUM)
    vec = assemble_vector(rhs)
    apply_lifting(vec, [problem.a], bcs=[problem.bcs])
    vec.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    for bc in problem.bcs:
        bc.set(vec.array_w)
    u = Function(V)
    Sc.ksp.solve(vec, u.x.petsc_vec)
    vec.destroy()
    u.x.scatter_forward()
    un = np.einsum("ij,ij->i", u.x.array.reshape(-1, Sc.gdim)[Sc.dofs_c], Sc.normals)
    case["loads"][load] = (un, resultant)
    return case["loads"][load]


def assemble_scalar_z(t, ds):
    from dolfinx.fem import assemble_scalar

    return assemble_scalar(form(t[2] * ds(1)))


def contact_lcp(case, delta, center=(0.5, 0.5), load=None):
    x_c = case["x_c"]
    g0 = ((x_c[:, 0] - center[0] * LENGTH) ** 2 + (x_c[:, 1] - center[1] * LENGTH) ** 2) / (2.0 * RADIUS) - delta
    un, resultant = load_response(case, load) if load is not None else (np.zeros_like(g0), 0.0)
    g_t = g0 - un
    return {"g0": g0, "g_t": g_t, "gap_scale": delta, "force_scale": E * LENGTH * delta / case["nc"], "q": g_t / delta,
            "load_resultant_N": resultant, "un_max": float(ginf(case["comm"], un)[0])}


def contact_check(case, lcp, z, center):
    comm, Sc, x_c = case["comm"], case["Sc"], case["x_c"]
    pressure = lcp["force_scale"] * z
    gap = lcp["g_t"] + Sc @ pressure
    w = gap / lcp["gap_scale"]
    zn, wn, mn, cn = ginf(comm, z, w, np.minimum(z, w), z * w)
    force = comm.allreduce(float(pressure.sum()), op=MPI.SUM)
    moment = np.array([comm.allreduce(float(pressure @ x_c[:, i]), op=MPI.SUM) for i in range(2)])
    centroid = moment / force if force > 0.0 else np.full(2, np.nan)
    return pressure, gap, {"residual_true": float(mn / (1.0 + zn + wn)), "complementarity_max": float(cn),
                           "min_z": gmin(comm, np.min(z, initial=np.inf)), "min_w": gmin(comm, np.min(w, initial=np.inf)),
                           "contact_nodes": comm.allreduce(int(np.count_nonzero(z > 0.0)), op=MPI.SUM),
                           "total_force_N": force,
                           "pressure_centroid_offset": float(np.linalg.norm(centroid / LENGTH - np.asarray(center)))}


def timed_solve(case, lcp, name, **kw):
    comm, M, Sc = case["comm"], case["M"], case["Sc"]
    before = Sc.applications
    comm.Barrier()
    start = MPI.Wtime()
    z, w, info = SOLVER_FUNCS[name](M, lcp["q"], **kw)
    info["wall_time_max"] = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
    info["matvecs_verified"] = bool(comm.allreduce(Sc.applications - before, op=MPI.MAX) == info["matvec_count"])
    return z, info


def gp_summary(trace):
    gp = []
    for t in trace:
        if t["phase"] != "gp":
            break
        gp.append(t)
    last = gp[-1] if gp else {}
    return {"initial_gp_steps": len(gp), "gp_exit": "active_set_unchanged" if last.get("same") else
            ("insufficient_decrease" if last.get("stalled") else "none"),
            "gp_decreases": [t["decrease"] for t in gp], "gp_changed": [t["changed"] for t in gp],
            "gp_ratio_last": last.get("ratio"), "gp_phases": sum(1 for i, t in enumerate(trace)
                                                                 if t["phase"] == "gp" and (i == 0 or trace[i - 1]["phase"] != "gp")),
            "cg_searches": sum(1 for t in trace if t["phase"] == "cg"),
            "cg_searches_clipped": sum(1 for t in trace if t["phase"] == "cg" and t["clipped"]),
            "binding_failures": sum(1 for t in trace if t["phase"] == "cg" and not t["binding_equals_active"])}


def run_config(case, experiment, center, load, delta, safe, repeats=REPEATS):
    comm = case["comm"]
    lcp = contact_lcp(case, delta, center, load)
    kw = {"mprgp_safe": {"norm": (safe["lambda_up"], 0)}, "gpcg_cont": {"eta2_reduce": GPCG_ETA2_REDUCE}}
    runs = {name: [] for name in SOLVERS}
    finals = {}
    gp = None
    for rep in range(repeats):
        order = SOLVERS[rep % len(SOLVERS):] + SOLVERS[: rep % len(SOLVERS)]
        for name in order:
            extra = dict(kw.get(name, {}))
            trace = [] if name == "gpcg" else None
            if trace is not None:
                extra["trace"] = trace
            z, info = timed_solve(case, lcp, name, **extra)
            runs[name].append(info)
            finals[name] = z
            if trace is not None:
                gp = gp_summary(trace)
    record = {"experiment": experiment, "mesh": case["shape"], "ndofs": case["ndofs"], "nc": case["nc"],
              "center": list(center), "offset": float(np.hypot(center[0] - 0.5, center[1] - 0.5)),
              "load": list(load) if load is not None else None, "t_ref": T_REF if load is not None else 0.0,
              "load_resultant_N": lcp["load_resultant_N"], "un_max": lcp["un_max"], "indentation": delta,
              "contact_fraction_nominal": disk_fraction(center, delta),
              "contact_fraction_nodes_g0": comm.allreduce(int(np.count_nonzero(lcp["g0"] <= 0.0)), op=MPI.SUM) / case["nc"],
              "contact_fraction_nodes_gt": comm.allreduce(int(np.count_nonzero(lcp["g_t"] <= 0.0)), op=MPI.SUM) / case["nc"],
              "mpi_ranks": comm.size, "threads": os.environ.get("OMP_NUM_THREADS"), "factor_s": case["Sc"].factor_s,
              "blr_disabled": case["Sc"].icntl[35] == 0 and case["Sc"].cntl[7] == 0.0,
              "same_factorization": bool(case["Sc"].same_factorization()), "repeats": repeats,
              "safe_norm": safe, "gpcg_gp": gp, "solvers": {}}
    checks = {name: contact_check(case, lcp, finals[name], center) for name in SOLVERS}
    p_ref, g_ref, c_ref = checks["ascg"]
    pn = np.sqrt(gdot(comm, (p_ref, p_ref)))
    support_ref = finals["ascg"] > 0.0
    pmax = ginf(comm, p_ref)[0]
    strong_ref = p_ref > SUPPORT_TOL * pmax
    for name in SOLVERS:
        infos = runs[name]
        last = dict(infos[-1])
        last["wall_time"] = float(np.median([i["wall_time_max"] for i in infos]))
        last["wall_time_all"] = [i["wall_time_max"] for i in infos]
        last["deterministic"] = all(i["matvec_count"] == last["matvec_count"] for i in infos)
        last["converged_all"] = all(i["converged"] for i in infos)
        last["matvecs_verified_all"] = all(i["matvecs_verified"] for i in infos)
        pressure, gap, check = checks[name]
        last.update(check)
        last["e_p"] = float(np.sqrt(gdot(comm, (pressure - p_ref, pressure - p_ref))) / pn)
        last["e_g"] = float(ginf(comm, gap - g_ref)[0] / lcp["gap_scale"])
        last["force_rel_diff"] = abs(check["total_force_N"] - c_ref["total_force_N"]) / abs(c_ref["total_force_N"])
        last["support_mismatch"] = comm.allreduce(int(np.count_nonzero((finals[name] > 0.0) != support_ref)), op=MPI.SUM)
        strong = pressure > SUPPORT_TOL * pmax
        last["support_mismatch_tol"] = comm.allreduce(int(np.count_nonzero(strong & ~support_ref) + np.count_nonzero(strong_ref & ~(finals[name] > 0.0))), op=MPI.SUM)
        last["penetration_ok"] = bool(check["min_w"] >= -10.0 * TOL * (1.0 + ginf(comm, finals[name])[0]))
        last["agrees_with_ascg"] = bool(last["e_p"] <= AGREE_P and last["e_g"] <= AGREE_G)
        last["valid"] = bool(last["converged_all"] and last["matvecs_verified_all"] and last["agrees_with_ascg"]
                             and last["residual_true"] <= 10.0 * TOL and last["penetration_ok"]
                             and last["support_mismatch_tol"] == 0)
        record["solvers"][name] = last
    record["max_pairwise_e_p"] = max(
        float(np.sqrt(gdot(comm, (checks[a][0] - checks[b][0], checks[a][0] - checks[b][0]))) / pn)
        for i, a in enumerate(SOLVERS) for b in SOLVERS[i + 1:])
    t_ref = record["solvers"]["ascg"]["wall_time"]
    for name in SOLVERS:
        s = record["solvers"][name]
        s["speedup_vs_ascg"] = t_ref / s["wall_time"]
        s["matvec_ratio_vs_ascg"] = record["solvers"]["ascg"]["matvec_count"] / max(s["matvec_count"], 1)
        s["time_per_matvec"] = s["wall_time"] / max(s["matvec_count"], 1)
    return record


def complementary(n, rng, zero_fraction, degenerate_fraction=0.0, scale=(0.5, 2.0)):
    z = rng.uniform(*scale, n)
    zero = rng.random(n) < zero_fraction
    z[zero] = 0.0
    w = np.where(zero, rng.uniform(0.1, 1.0, n), 0.0)
    if degenerate_fraction:
        idx = np.flatnonzero(zero)
        w[idx[: max(1, int(degenerate_fraction * idx.size))]] = 0.0
    return z, w


def dense_spd(n, cond, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = (Q * np.geomspace(1.0, cond, n)) @ Q.T
    return 0.5 * (A + A.T)


def laplacian(m):
    T = sps.diags([-np.ones(m - 1), 2.0 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1])
    I = sps.identity(m)
    return (sps.kron(I, T) + sps.kron(T, I)).tocsr() * (m + 1) ** 2 / 100.0


def synthetic_qps():
    rng = np.random.default_rng(2026)
    out = []
    d = np.geomspace(1.0, 10.0, 500)
    z, w = complementary(500, rng, 0.5)
    out.append(("diag_cond1e1", "diagonal, well conditioned", sps.diags(d).tocsr(), w - d * z, z))
    for name, label, n, cond, frac, deg in (
            ("dense_cond1e2", "dense, strict complementarity", 300, 1e2, 0.4, 0.0),
            ("dense_cond1e6", "dense, poorly conditioned", 300, 1e6, 0.5, 0.0),
            ("dense_small_active", "dense, 5% active", 300, 1e3, 0.05, 0.0),
            ("dense_large_active", "dense, 95% active", 300, 1e3, 0.95, 0.0),
            ("dense_degenerate", "dense, 30% degenerate actives", 300, 1e3, 0.5, 0.3)):
        A = dense_spd(n, cond, rng)
        z, w = complementary(n, rng, frac, deg)
        out.append((name, label, A, w - A @ z, z))
    A = dense_spd(300, 1e3, rng)
    out.append(("dense_random_rhs", "dense, random nonsymmetric q", A, rng.standard_normal(300), None))
    m = 50
    A = laplacian(m)
    xx, yy = np.meshgrid((np.arange(m) + 1) / (m + 1), (np.arange(m) + 1) / (m + 1), indexing="ij")
    u = 0.7 * (xx - 0.3) + 0.7 * (yy - 0.62)
    v = -0.7 * (xx - 0.3) + 0.7 * (yy - 0.62)
    bump = np.maximum(1.0 - (u / 0.35) ** 2 - (v / 0.15) ** 2, 0.0).ravel()
    z = bump * rng.uniform(0.8, 1.2, m * m)
    w = np.where(z > 0.0, 0.0, rng.uniform(0.05, 1.0, m * m))
    out.append(("sparse_laplace", "sparse 2D Laplacian, off-centre support", A, w - A @ z, z))
    return out


def dense_operator_matrix(case):
    n = case["nc"]
    op = case["M"].op
    A = np.empty((n, n))
    e = np.zeros(n)
    for j in range(n):
        e[j] = 1.0
        A[:, j] = op @ e
        e[j] = 0.0
    asym = float(np.max(np.abs(A - A.T)) / np.max(np.abs(A)))
    return 0.5 * (A + A.T), asym


def fem_qps():
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Explicit FEM matrices are assembled on one MPI rank.")
    out, cases = [], {}
    for name, shape, center, load, delta in FEM_QP:
        if tuple(shape) not in cases:
            case = mesh_case(shape)
            A, asym = dense_operator_matrix(case)
            cases[tuple(shape)] = (case, A, asym)
        case, A, asym = cases[tuple(shape)]
        q = contact_lcp(case, delta, center, load)["q"]
        out.append((name, f"FEM S_c {shape[0]}x{shape[1]}x{shape[2]}, centre {center}, load {load}, δ={delta}", A, q,
                    None, {"asymmetry": asym, "mesh": list(shape)}))
    for case, _, _ in cases.values():
        case["Sc"].destroy()
    return out


def reference_solution(A, q):
    Ad = A.toarray() if sps.issparse(A) else A
    L = np.linalg.cholesky(Ad)
    z, _ = nnls(L.T, -np.linalg.solve(L, q), maxiter=50 * q.size)
    return z


def objective(A, q, z):
    return float(0.5 * z @ (A @ z) + q @ z)


def rel_residual(A, q, z):
    w = A @ z + q
    return float(np.max(np.abs(np.minimum(z, w))) / (1.0 + np.max(np.abs(z)) + np.max(np.abs(w))))


def tao_gpcg(A, q, gatol=TAO_GATOL, pc="none", max_it=TAO_MAX_IT):
    n = q.size
    if sps.issparse(A):
        csr = A.tocsr()
        H = PETSc.Mat().createAIJ((n, n), csr=(csr.indptr.astype(PETSc.IntType), csr.indices.astype(PETSc.IntType),
                                               csr.data), comm=PETSc.COMM_SELF)
    else:
        H = PETSc.Mat().createAIJ((n, n), csr=(np.arange(0, n * n + 1, n, dtype=PETSc.IntType),
                                               np.tile(np.arange(n, dtype=PETSc.IntType), n), A.ravel().copy()),
                                  comm=PETSc.COMM_SELF)
    H.assemble()
    qv = PETSc.Vec().createWithArray(np.asarray(q, dtype=np.float64).copy(), comm=PETSc.COMM_SELF)

    def objgrad(tao, x, g):
        H.mult(x, g)
        f = 0.5 * x.dot(g) + qv.dot(x)
        g.axpy(1.0, qv)
        return f

    x = qv.duplicate()
    x.set(0.0)
    lb, ub = x.duplicate(), x.duplicate()
    lb.set(0.0)
    ub.set(PETSc.INFINITY)
    tao = PETSc.TAO().create(PETSc.COMM_SELF)
    tao.setType("gpcg")
    tao.setObjectiveGradient(objgrad, None)
    tao.setHessian(lambda tao, x, Hm, P: None, H, H)
    tao.setVariableBounds(lb, ub)
    tao.setTolerances(gatol=gatol, grtol=0.0, gttol=0.0)
    tao.setMaximumIterations(max_it)
    if pc is not None:
        tao.getKSP().getPC().setType(pc)
    tao.setSolution(x)
    mult, ksp = PETSc.Log.Event("MatMult"), PETSc.Log.Event("KSPSolve")
    m0, k0 = mult.getPerfInfo()["count"], ksp.getPerfInfo()["count"]
    start = MPI.Wtime()
    tao.solve(x)
    elapsed = MPI.Wtime() - start
    status = tao.getSolutionStatus()
    info = {"matvec_count": mult.getPerfInfo()["count"] - m0, "iterations": tao.getIterationNumber(),
            "ksp_solves": ksp.getPerfInfo()["count"] - k0, "reason": int(tao.getConvergedReason()),
            "gnorm": float(status[2]), "wall_time": elapsed, "ksp_type": tao.getKSP().getType(),
            "ksp_rtol": tao.getKSP().getTolerances()[0], "linesearch": tao.getLineSearch().getType(),
            "pc_type": tao.getKSP().getPC().getType()}
    z = x.getArray().copy()
    for obj in (tao, H, qv, x, lb, ub):
        obj.destroy()
    return z, info


def run_qp(name, label, A, q, z_star, meta=None):
    ref = z_star if z_star is not None else reference_solution(A, q)
    rows = []
    zn = max(np.max(np.abs(ref)), 1e-300)
    sols = {}
    for solver in ("gpcg", "tao", "ascg", "mprgp", "tao_ilu"):
        trace = [] if solver == "gpcg" else None
        if solver.startswith("tao"):
            z, info = tao_gpcg(A, q, pc=None if solver == "tao_ilu" else "none")
            info["converged"] = info["reason"] > 0
        else:
            M = Counted(DenseOperator(A))
            kw = {"trace": trace} if trace is not None else {}
            z, _, info = SOLVER_FUNCS[solver](M, q, **kw)
        sols[solver] = z
        row = {"problem": name, "label": label, "n": q.size, "reference": "constructed" if z_star is not None else "NNLS",
               "solver": solver, "converged": bool(info["converged"]), "objective": objective(A, q, z),
               "objective_ref": objective(A, q, ref), "rel_residual": rel_residual(A, q, z),
               "rel_error": float(np.max(np.abs(z - ref)) / zn),
               "support_mismatch": int(np.count_nonzero((z > 1e-8 * zn) != (ref > 1e-8 * zn))),
               "active_fraction_ref": float(np.mean(ref == 0.0)) if z_star is not None else float(np.mean(ref <= 1e-12 * zn)),
               "matvec_count": int(info["matvec_count"]), "iterations": int(info["iterations"]),
               "wall_time": float(info["wall_time"])}
        if solver.startswith("tao"):
            row.update({k: info[k] for k in ("ksp_solves", "reason", "gnorm", "ksp_type", "ksp_rtol", "linesearch", "pc_type")})
        if trace is not None:
            row.update({k: v for k, v in gp_summary(trace).items() if not isinstance(v, list)})
        if meta:
            row.update(meta)
        rows.append(row)
    f_tao = rows[1]["objective"]
    rows[0]["objective_diff_vs_tao"] = abs(rows[0]["objective"] - f_tao) / max(1.0, abs(f_tao))
    rows[0]["solution_diff_vs_tao"] = float(np.max(np.abs(sols["gpcg"] - sols["tao"])) / zn)
    return rows


def lambda_report(name, A, M):
    ev = np.linalg.eigvalsh(A.toarray() if sps.issparse(A) else A)
    lam = float(ev[-1])
    lam_p, k = norm_estimate(M)
    bound = lanczos_bound(M)
    return {"problem": name, "lambda_max": lam, "lambda_min": float(ev[0]), "cond": lam / float(ev[0]), "lambda_power": lam_p, "power_matvecs": k,
            "power_ratio": lam_p / lam, "alpha_bench_times_lambda": MPRGP_ALPHA * lam / lam_p,
            "alpha_bench_admissible": bool(MPRGP_ALPHA / lam_p <= 2.0 / lam), **{f"lanczos_{k_}": v for k_, v in bound.items()},
            "lanczos_up_ratio": bound["lambda_up"] / lam, "lanczos_up_is_bound": bool(bound["lambda_up"] >= lam * (1.0 - 1e-12)),
            "min_entry": float(A.min()) if not sps.issparse(A) else float(A.data.min())}


def compare_trace(ours, ref):
    kinds_ours = [k for k, _ in ours]
    kinds_ref = [s["kind"] for s in ref["steps"]]
    n = min(len(ours), len(kinds_ref))
    same = 0
    while same < n and kinds_ours[same] == kinds_ref[same]:
        same += 1
    diffs = [float(np.max(np.abs(ours[i][1] - ref["steps"][i]["z_after"])) / max(1.0, np.max(np.abs(ref["steps"][i]["z_after"]))))
             for i in range(same)]
    return {"steps_ours": len(ours), "steps_reference": len(kinds_ref), "identical_step_types": kinds_ours == kinds_ref,
            "matching_prefix": same, "max_iterate_diff": max(diffs, default=0.0)}


def monotone(steps):
    return bool(all(s["decrease"] >= -1e-12 * max(1.0, abs(s["objective"])) for s in steps))


def step_mprgp(fem):
    rng = np.random.default_rng(7)
    problems = []
    A = dense_spd(12, 50.0, rng)
    z, w = complementary(12, rng, 0.5, 0.2)
    problems.append(("tiny_n12", A, w - A @ z, z, True))
    A = dense_spd(200, 1e3, rng)
    z, w = complementary(200, rng, 0.5, 0.2)
    problems.append(("dense_cond1e3_degenerate", A, w - A @ z, z, False))
    A = dense_spd(200, 1e5, rng)
    z, w = complementary(200, rng, 0.7)
    problems.append(("dense_cond1e5", A, w - A @ z, z, False))
    A = dense_spd(200, 1e3, rng)
    problems.append(("dense_random_rhs", A, rng.standard_normal(200), None, False))
    problems += [(name, A, q, None, False) for name, _, A, q, _, _ in fem]
    out = {"problems": [], "lambda": [], "alpha_sweep": [], "traces": {}}
    for name, A, q, z_star, vectors in problems:
        ref_sol = z_star if z_star is not None else reference_solution(A, q)
        zn = max(np.max(np.abs(ref_sol)), 1e-300)
        lam = float(np.linalg.eigvalsh(A)[-1])
        out["lambda"].append(lambda_report(name, A, Counted(DenseOperator(A))))
        abar = MPRGP_ALPHA / lam
        x_ref, ref = mprgp_reference(A, q, abar, vectors=vectors, iterates=True)
        trace = []
        z_ours, _, info = mprgp(Counted(DenseOperator(A)), q, norm=(lam, 0), trace=trace)
        cmp = compare_trace(trace, ref)
        steps = ref["steps"]
        for s in steps:
            s.pop("z_after")
        kinds = [s["kind"] for s in steps]
        exp = [s for s in steps if s["kind"] == "expansion"]
        prop = [s for s in steps if s["kind"] == "proportioning"]
        z_bench, _, info_bench = mprgp(Counted(DenseOperator(A)), q)
        x_k, ref_k = mprgp_reference(A, q, abar, reduced=False)
        rec = {"problem": name, "n": q.size, "reference": "constructed" if z_star is not None else "NNLS",
               "lambda_max": lam, "alpha_bar": abar, "steps": len(steps),
               "cg": kinds.count("cg"), "expansion": kinds.count("expansion"), "proportioning": kinds.count("proportioning"),
               "reference_matvecs": ref["matvecs"], "reference_converged": ref["converged"],
               "reference_error": float(np.max(np.abs(x_ref - ref_sol)) / zn),
               "ours_matvecs": info["matvec_count"], "ours_converged": info["converged"],
               "ours_error": float(np.max(np.abs(z_ours - ref_sol)) / zn), **cmp,
               "feasible": bool(min(s["min_z"] for s in steps) >= 0.0) if steps else True,
               "monotone": monotone(steps), "max_increase": float(max([-s["decrease"] for s in steps], default=0.0)),
               "max_cg_conjugacy": float(max([s["conjugacy"] for s in steps if s["kind"] == "cg"], default=0.0)),
               "cg_released": int(sum(s["active_released"] for s in steps if s["kind"] == "cg")),
               "expansion_released": int(sum(s["active_released"] for s in exp)),
               "expansion_added_mean": float(np.mean([s["active_added"] for s in exp])) if exp else 0.0,
               "proportioning_as_expected": bool(all(s["released_as_expected"] and s["free_part_unchanged"] for s in prop)),
               "proportioning_added": int(sum(s["active_added"] for s in prop)),
               "bench_matvecs": info_bench["matvec_count"], "bench_converged": info_bench["converged"],
               "bench_error": float(np.max(np.abs(z_bench - ref_sol)) / zn),
               "bench_alpha_bar_times_lambda": info_bench["alpha_bar"] * lam,
               "kruzik_eq2_steps": len(ref_k["steps"]), "kruzik_eq2_matvecs": ref_k["matvecs"],
               "kruzik_eq2_converged": ref_k["converged"], "kruzik_eq2_error": float(np.max(np.abs(x_k - ref_sol)) / zn)}
        out["problems"].append(rec)
        out["traces"][name] = steps
        print(f"mprgp {name:24} steps {len(steps)} (cg {rec['cg']}, exp {rec['expansion']}, prop {rec['proportioning']}) "
              f"identical={cmp['identical_step_types']} dz={cmp['max_iterate_diff']:.1e} monotone={rec['monotone']} "
              f"conj={rec['max_cg_conjugacy']:.1e} err={rec['reference_error']:.1e}/{rec['ours_error']:.1e} "
              f"bench ᾱλ={rec['bench_alpha_bar_times_lambda']:.3f}", flush=True)
        if name.startswith("fem") or name == "dense_cond1e3_degenerate":
            for au in ALPHA_SWEEP:
                _, r_s = mprgp_reference(A, q, au / lam)
                z_s, _, info_s = mprgp(Counted(DenseOperator(A)), q, norm=(lam, 0), alpha_fraction=au)
                out["alpha_sweep"].append({"problem": name, "alpha_u": au, "admissible": au <= 2.0,
                                           "matvecs": info_s["matvec_count"], "converged": info_s["converged"],
                                           "expansion": info_s["expansion_steps"],
                                           "error": float(np.max(np.abs(z_s - ref_sol)) / zn),
                                           "reference_monotone": monotone(r_s["steps"]),
                                           "reference_max_increase": float(max([-s["decrease"] for s in r_s["steps"]], default=0.0))})
    return out


def step_gpcg():
    case = mesh_case(MESHES[0])
    rows = []
    for label, center, load, delta in GPCG_CASES:
        q = contact_lcp(case, delta, center, load)["q"]
        M = case["M"]
        trace = []
        z0, _, base = gpcg(M, q, trace=trace)
        row = {"mesh": case["shape"], "ndofs": case["ndofs"], "case": label, "center": list(center),
               "load": list(load) if load else None, "indentation": delta, "matvecs": base["matvec_count"],
               "converged": base["converged"], "cg_phases": base["cg_phases"], "gp_iterations": base["gp_iterations"],
               **gp_summary(trace), "gp_alpha_over_cauchy": [t["alpha_over_cauchy"] for t in trace if t["phase"] == "gp"]}
        zn = np.max(np.abs(z0))
        for e1 in (0.1, 0.5):
            tr = []
            z, _, info = gpcg(M, q, eta1=e1, trace=tr)
            row[f"eta1_{e1}_initial_gp_steps"] = gp_summary(tr)["initial_gp_steps"]
            row[f"eta1_{e1}_gp_exit"] = gp_summary(tr)["gp_exit"]
            row[f"eta1_{e1}_matvecs"] = info["matvec_count"]
            row[f"eta1_{e1}_dz"] = float(np.max(np.abs(z - z0)) / zn)
        tr = []
        z, _, info = gpcg(M, q, eta2_reduce=GPCG_ETA2_REDUCE, trace=tr)
        row.update(eta2_reduce_matvecs=info["matvec_count"], eta2_reduce_converged=info["converged"],
                   eta2_reduce_cg_phases=info["cg_phases"], eta2_reduce_continued=sum(1 for t in tr if t["phase"] == "cg" and t["continued"]),
                   eta2_reduce_dz=float(np.max(np.abs(z - z0)) / zn))
        rows.append(row)
        print(f"gpcg {label:9} δ={delta:<6} M={row['matvecs']:4d} initial GP {row['initial_gp_steps']} ({row['gp_exit']}, "
              f"ratio {row['gp_ratio_last']}) changed {row['gp_changed']} | η1=0.1: {row['eta1_0.1_initial_gp_steps']}/"
              f"{row['eta1_0.1_matvecs']} η1=0.5: {row['eta1_0.5_initial_gp_steps']}/{row['eta1_0.5_matvecs']} | "
              f"η2 reduce: {row['eta2_reduce_matvecs']} ({row['eta2_reduce_continued']} continued)", flush=True)
    case["Sc"].destroy()
    return rows


def previous_counts():
    if not PREV.exists():
        return {}
    out = {}
    for r in json.loads(PREV.read_text())["records"]:
        out[(r["ndofs"], r["indentation"])] = {n: r["solvers"][n]["matvec_count"] for n in ("ascg", "gpcg", "mprgp")}
    return out


def step_robust(save_cb, done=()):
    comm = MPI.COMM_WORLD
    prev = previous_counts()
    records = []
    n_configs = len(DEPTHS_A) * len(POSITIONS) + len(LOADS) + len(COMBINED)
    for shape in MESHES:
        kept = [r for r in done if r["mesh"] == list(shape)]
        if len(kept) == n_configs:
            records.extend(kept)
            continue
        case = mesh_case(shape)
        start = MPI.Wtime()
        safe = lanczos_bound(case["M"])
        safe["seconds"] = MPI.Wtime() - start
        lam_p, k = norm_estimate(case["M"])
        safe.update(lambda_power=lam_p, power_matvecs=k, power_ratio=lam_p / safe["lambda_ritz"],
                    alpha_bench_times_lambda_up=MPRGP_ALPHA * safe["lambda_up"] / lam_p)
        configs = [("A", c, None, d) for d in DEPTHS_A for c in POSITIONS]
        configs += [("B", (0.5, 0.5), load, DEPTH_B) for load in LOADS]
        configs += [("C", c, load, d) for c, load, d in COMBINED]
        for experiment, center, load, delta in configs:
            record = run_config(case, experiment, center, load, delta, safe)
            key = (record["ndofs"], delta)
            if load is None and tuple(center) == (0.5, 0.5) and key in prev:
                record["benchmark_counts"] = prev[key]
                record["reproduces_benchmark"] = all(prev[key][n] == record["solvers"][n]["matvec_count"] for n in prev[key])
            records.append(record)
            if comm.rank == 0:
                s = record["solvers"]
                print(f"robust {shape[0]}x{shape[1]} {experiment} c={center} load={load} δ={delta}: " + ", ".join(
                    f"{n} {s[n]['wall_time']:.2f}s {s[n]['matvec_count']}M{'' if s[n]['valid'] else ' INVALID'}" for n in SOLVERS)
                    + f" | nodes {s['ascg']['contact_nodes']} GP {record['gpcg_gp']['initial_gp_steps']}"
                    + (f" | repro {record['reproduces_benchmark']}" if "reproduces_benchmark" in record else ""), flush=True)
                save_cb(records)
        case["Sc"].destroy()
    return records


def write_csv(path, rows):
    rows = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows]
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def flatten(records):
    rows = []
    for r in records:
        for name in SOLVERS:
            s = r["solvers"][name]
            row = {k: r[k] for k in ("experiment", "mesh", "ndofs", "nc", "center", "offset", "load", "t_ref",
                                     "load_resultant_N", "un_max", "indentation", "contact_fraction_nominal",
                                     "contact_fraction_nodes_g0", "contact_fraction_nodes_gt", "mpi_ranks", "threads",
                                     "blr_disabled", "same_factorization", "max_pairwise_e_p")}
            row["gpcg_initial_gp_steps"] = r["gpcg_gp"]["initial_gp_steps"]
            row["gpcg_gp_exit"] = r["gpcg_gp"]["gp_exit"]
            row["solver"] = name
            row.update({k: v for k, v in s.items() if not isinstance(v, list)})
            rows.append(row)
    return rows


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))


def load(name, default):
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else default


def style(ax, xlabel, ylabel, title, logy=True):
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="major", color="#e1e0d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot(tao_rows, robust):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "legend.frameon": False})
    note = (f"1 MPI rank, 1 thread, MUMPS LU without BLR; tol {TOL:g} on ||min(z,w)||inf/(1+||z||inf+||w||inf); "
            f"median of {REPEATS} runs; hollow red X = invalid run")

    if tao_rows:
        problems = list(dict.fromkeys(r["problem"] for r in tao_rows if r["solver"] == "gpcg"))
        get = {(r["problem"], r["solver"]): r for r in tao_rows}
        y = np.arange(len(problems))
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8), sharey=True, layout="constrained")
        floor = 1e-17
        axes[0].scatter([max(get[(p, "gpcg")]["objective_diff_vs_tao"], floor) for p in problems], y, marker="s",
                        s=40, color=COLORS["gpcg"], label="|f_ours − f_TAO| / max(1,|f_TAO|)")
        axes[0].scatter([max(get[(p, "gpcg")]["solution_diff_vs_tao"], floor) for p in problems], y, marker="o",
                        s=40, facecolors="none", edgecolors=COLORS["tao"], label="||z_ours − z_TAO||inf / ||z_ref||inf")
        for ax, key, title in ((axes[1], "rel_residual", "Complementarity residual R"),
                               (axes[2], "rel_error", "||z − z_ref||inf / ||z_ref||inf")):
            for solver, dy in (("gpcg", -0.2), ("tao", 0.0), ("tao_ilu", 0.2)):
                ax.scatter([max(get[(p, solver)][key], floor) for p in problems], y + dy, marker=MARKERS[solver], s=40,
                           facecolors="none" if solver == "tao_ilu" else COLORS[solver], edgecolors=COLORS[solver],
                           label=LABELS[solver])
            ax.set_xscale("log")
            ax.set_title(title)
        axes[1].axvline(TOL, color="#52514e", lw=1, ls=":", label=f"tolerance {TOL:g}")
        axes[0].set_xscale("log")
        axes[0].set_title("Agreement of our GPCG with TAO")
        axes[0].set_yticks(y, [f"{p} (n={get[(p, 'gpcg')]['n']}, {get[(p, 'gpcg')]['reference']})" for p in problems])
        axes[0].invert_yaxis()
        for ax in axes:
            ax.grid(True, axis="x", color="#e1e0d9", linewidth=0.7)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for ax in axes[:2]:
            ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5 if ax is axes[0] else 1.0, 1.07),
                      ncol=1 if ax is axes[0] else 2)
        fig.text(0.5, -0.02, f"Values below {floor:g} are drawn at {floor:g}. Reference: constructed (z*, w*) or "
                 f"scipy NNLS on the Cholesky-factorized QP. TAO GPCG: PETSc {'.'.join(map(str, PETSc.Sys.getVersion()))}, "
                 f"gatol {TAO_GATOL:g}, at most {TAO_MAX_IT} iterations; the default TAO PC (ILU(0)) is an exact LU on dense "
                 f"patterns.", ha="center", va="top", fontsize=7, color="#52514e")
        fig.savefig(OUT / "fig1_tao_validation.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    if not robust:
        return
    meshes = sorted({r["ndofs"] for r in robust})

    def lines(ax, recs, x, y, labels=None):
        for name in SOLVERS:
            ok = [r for r in recs if r["solvers"][name]["valid"]]
            bad = [r for r in recs if not r["solvers"][name]["valid"]]
            hollow = name in ("gpcg_cont", "mprgp_safe")
            ax.plot([x(r) for r in ok], [y(r, name) for r in ok], ls=STYLES[name], marker=MARKERS[name], ms=7, lw=2,
                    color=COLORS[name], mfc="white" if hollow else COLORS[name], label=LABELS[name])
            if bad:
                ax.scatter([x(r) for r in bad], [y(r, name) for r in bad], marker="X", s=80, facecolors="none",
                           edgecolors="#e34948", zorder=3)

    def pos_label(r):
        return f"{r['offset']:.3f}\n({r['center'][0]:g},{r['center'][1]:g})"

    for fname, key, ylabel, title in (("fig2_time_vs_offset.png", "wall_time", "LCP wall time [s]", "LCP solve time"),
                                      ("fig3_applications_vs_offset.png", "matvec_count",
                                       "Applications of M = c S_c (MUMPS solves)", "Compliance-operator applications")):
        fig, axes = plt.subplots(len(DEPTHS_A), len(meshes), figsize=(5.0 * len(meshes), 3.6 * len(DEPTHS_A)),
                                 layout="constrained", squeeze=False)
        for i, delta in enumerate(DEPTHS_A):
            for j, nd in enumerate(meshes):
                recs = sorted([r for r in robust if r["experiment"] == "A" and r["ndofs"] == nd and r["indentation"] == delta],
                              key=lambda r: r["offset"])
                ax = axes[i, j]
                lines(ax, recs, lambda r: r["offset"], lambda r, n: r["solvers"][n][key])
                ax.set_xticks([r["offset"] for r in recs], [pos_label(r) for r in recs], fontsize=7)
                style(ax, "Indenter offset |(x_c, y_c) − (L/2, L/2)| / L  (centre in parentheses)", ylabel,
                      f"{title}, {nd} DOFs, δ = {delta:g}")
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncol=len(SOLVERS), fontsize=7, frameon=False)
        fig.text(0.5, -0.01, note, ha="center", va="top", fontsize=7, color="#52514e")
        fig.savefig(OUT / fname, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def load_label(r):
        a, b = r["load"]
        return f"a={a:g}, b={b:g}\nc.o.={r['solvers']['ascg']['pressure_centroid_offset']:.3f}"

    for exp, fname, title in (("B", "fig4_time_vs_load_asymmetry.png", f"Centred indenter, δ = {DEPTH_B:g}, traction on Γ_t"),
                              ("C", "fig5_combined_asymmetry.png", "Off-centre indenter + nonuniform traction")):
        fig, axes = plt.subplots(2, len(meshes), figsize=(5.4 * len(meshes), 7.0), layout="constrained", squeeze=False)
        for j, nd in enumerate(meshes):
            recs = [r for r in robust if r["experiment"] == exp and r["ndofs"] == nd]
            x = np.arange(len(recs))
            for i, (key, ylabel) in enumerate((("wall_time", "LCP wall time [s]"),
                                               ("matvec_count", "Applications of M = c S_c"))):
                ax = axes[i, j]
                width = 0.8 / len(SOLVERS)
                for k, name in enumerate(SOLVERS):
                    vals = [r["solvers"][name][key] for r in recs]
                    ax.bar(x + (k - (len(SOLVERS) - 1) / 2) * width, vals, width * 0.92, color=COLORS[name],
                           hatch="//" if name in ("gpcg_cont", "mprgp_safe") else None, edgecolor="white", linewidth=0.5,
                           alpha=0.55 if name in ("gpcg_cont", "mprgp_safe") else 1.0, label=LABELS[name])
                    for xi, r in zip(x, recs):
                        if not r["solvers"][name]["valid"]:
                            ax.scatter([xi + (k - (len(SOLVERS) - 1) / 2) * width], [r["solvers"][name][key]],
                                       marker="X", s=60, facecolors="none", edgecolors="#e34948", zorder=3)
                if exp == "B":
                    labels = [load_label(r) for r in recs]
                else:
                    labels = [f"({r['center'][0]:g},{r['center'][1]:g}) a={r['load'][0]:g} b={r['load'][1]:g}\n"
                              f"δ={r['indentation']:g}, {100 * r['solvers']['ascg']['contact_nodes'] / r['nc']:.0f}% nodes"
                              for r in recs]
                ax.set_xticks(x, labels, fontsize=7)
                style(ax, "Traction coefficients (a, b); c.o. = pressure-centroid offset / L"
                      if exp == "B" else "Indenter centre, traction coefficients, depth", ylabel, f"{title}, {nd} DOFs")
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncol=len(SOLVERS), fontsize=7, frameon=False)
        fig.text(0.5, -0.01, note + f"\nt_z = t_ref(1 + a(x−x_t)/r_t + b(z−z_t)/r_t), t_ref = {T_REF:g} Pa on Γ_t (y = L patch)",
                 ha="center", va="top", fontsize=7, color="#52514e")
        fig.savefig(OUT / fname, dpi=200, bbox_inches="tight")
        plt.close(fig)


def summary(tao_rows, mprgp_out, gpcg_rows, robust):
    lines = ["# LCP solver validation: generated tables", ""]
    if tao_rows:
        lines += ["## GPCG vs PETSc/TAO GPCG", "",
                  "| problem | n | ref | solver | conv | R | err | f | M apps | iters | time [s] |", "|" + "---|" * 11]
        for r in tao_rows:
            if r["solver"] in ("gpcg", "tao", "tao_ilu", "ascg", "mprgp"):
                lines.append(f"| {r['problem']} | {r['n']} | {r['reference']} | {r['solver']} | {r['converged']} | "
                             f"{r['rel_residual']:.1e} | {r['rel_error']:.1e} | {r['objective']:.10g} | {r['matvec_count']} | "
                             f"{r['iterations']} | {r['wall_time']:.3f} |")
        lines.append("")
    if mprgp_out:
        lines += ["## MPRGP vs literal transcription of Kružík et al. (2020) Alg. 1–4", "",
                  "| problem | n | steps (cg/exp/prop) | identical steps | max dz | monotone | max conj | err ref | err ours | "
                  "bench ᾱλ | bench err |", "|" + "---|" * 11]
        for r in mprgp_out["problems"]:
            lines.append(f"| {r['problem']} | {r['n']} | {r['steps']} ({r['cg']}/{r['expansion']}/{r['proportioning']}) | "
                         f"{r['identical_step_types']} | {r['max_iterate_diff']:.1e} | {r['monotone']} | "
                         f"{r['max_cg_conjugacy']:.1e} | {r['reference_error']:.1e} | {r['ours_error']:.1e} | "
                         f"{r['bench_alpha_bar_times_lambda']:.3f} | {r['bench_error']:.1e} |")
        lines += ["", "| problem | λ_max | λ_power/λ_max | power apps | ᾱ_bench·λ_max | λ_up/λ_max | Lanczos apps | min entry |",
                  "|" + "---|" * 8]
        for r in mprgp_out["lambda"]:
            lines.append(f"| {r['problem']} | {r['lambda_max']:.6g} | {r['power_ratio']:.5f} | {r['power_matvecs']} | "
                         f"{r['alpha_bench_times_lambda']:.4f} | {r['lanczos_up_ratio']:.8f} | {r['lanczos_matvecs']} | "
                         f"{r['min_entry']:.2e} |")
        lines.append("")
    if gpcg_rows:
        lines += ["## GPCG phase diagnostics (40x40x5)", "",
                  "| case | δ | M apps | initial GP | exit | dec2/dec1 | changed | η1=0.1 GP/M | η1=0.5 GP/M | η2-reduce M |",
                  "|" + "---|" * 10]
        for r in gpcg_rows:
            ratio = f"{r['gp_ratio_last']:.3f}" if r["gp_ratio_last"] is not None else "-"
            lines.append(f"| {r['case']} {r['center']} {r['load']} | {r['indentation']} | {r['matvecs']} | {r['initial_gp_steps']} | "
                         f"{r['gp_exit']} | {ratio} | {r['gp_changed']} | {r['eta1_0.1_initial_gp_steps']}/{r['eta1_0.1_matvecs']} | "
                         f"{r['eta1_0.5_initial_gp_steps']}/{r['eta1_0.5_matvecs']} | {r['eta2_reduce_matvecs']} |")
        lines.append("")
    if robust:
        lines += ["## Robustness benchmark", "",
                  "| exp | DOFs | centre | load | δ | nodes | " + " | ".join(f"{n} s (M)" for n in SOLVERS)
                  + " | GPCG × | MPRGP × | AS chg A/G/M | valid | max e_p |", "|" + "---|" * (11 + len(SOLVERS))]
        for r in robust:
            s = r["solvers"]
            lines.append(f"| {r['experiment']} | {r['ndofs']} | {tuple(r['center'])} | {r['load']} | {r['indentation']} | "
                         f"{s['ascg']['contact_nodes']} | " + " | ".join(f"{s[n]['wall_time']:.2f} ({s[n]['matvec_count']})" for n in SOLVERS)
                         + f" | {s['gpcg']['speedup_vs_ascg']:.2f} | {s['mprgp']['speedup_vs_ascg']:.2f} | "
                         f"{s['ascg']['active_set_changes']}/{s['gpcg']['active_set_changes']}/{s['mprgp']['active_set_changes']} | "
                         f"{all(s[n]['valid'] for n in SOLVERS)} | {r['max_pairwise_e_p']:.1e} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    comm = MPI.COMM_WORLD
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError("Real double-precision PETSc is required.")
    if comm.size != 1:
        raise RuntimeError("Run on one MPI rank so that all solvers and TAO share the same ranks and threads.")
    steps = sys.argv[1:] or ["tao", "mprgp", "gpcg", "robust", "plot"]
    OUT.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, list, dict, tuple))}
    settings.update(OUT=str(OUT), PREV=str(PREV), python=platform.python_version(), numpy=np.__version__,
                    petsc=list(PETSc.Sys.getVersion()), mpi_ranks=comm.size)
    dump("settings.json", settings)
    tao_rows = load("tao_validation.json", [])
    mprgp_out = load("mprgp_validation.json", {})
    gpcg_rows = load("gpcg_diagnostics.json", [])
    robust = load("results.json", {"records": []})["records"]
    if "tao" in steps or "mprgp" in steps:
        fem = fem_qps()
    if "tao" in steps:
        PETSc.Log.begin()
        tao_rows = []
        problems = [(n, l, A, q, z, None) for n, l, A, q, z in synthetic_qps()] + fem
        for name, label, A, q, z_star, meta in problems:
            rows = run_qp(name, label, A, q, z_star, meta)
            tao_rows.extend(rows)
            g, t, i = rows[0], rows[1], rows[4]
            print(f"tao {name:20} n={q.size:5d} | ours R={g['rel_residual']:.1e} err={g['rel_error']:.1e} "
                  f"M={g['matvec_count']:5d} GP0={g['initial_gp_steps']} | TAO R={t['rel_residual']:.1e} "
                  f"err={t['rel_error']:.1e} M={t['matvec_count']:5d} it={t['iterations']} reason={t['reason']} | "
                  f"df={g['objective_diff_vs_tao']:.1e} | ILU M={i['matvec_count']} R={i['rel_residual']:.1e}", flush=True)
        _, _, A, q, zs, _ = next(p for p in problems if p[0] == "dense_cond1e6")
        for it in TAO_BUDGET_IT:
            z, info = tao_gpcg(A, q, max_it=it)
            tao_rows.append({"problem": "dense_cond1e6", "solver": "tao_budget", "max_it": it, "n": q.size,
                             "reference": "constructed", "matvec_count": info["matvec_count"],
                             "iterations": info["iterations"], "converged": info["reason"] > 0,
                             "rel_residual": rel_residual(A, q, z), "rel_error": float(np.max(np.abs(z - zs)) / np.max(zs)),
                             "wall_time": info["wall_time"]})
            print(f"tao budget it={it}: M={info['matvec_count']} R={tao_rows[-1]['rel_residual']:.1e} "
                  f"err={tao_rows[-1]['rel_error']:.1e}", flush=True)
        dump("tao_validation.json", tao_rows)
        write_csv(OUT / "tao_validation.csv", tao_rows)
    if "mprgp" in steps:
        mprgp_out = step_mprgp([p for p in fem if p[0] in ("fem20_offset_load", "fem40_combined")])
        dump("mprgp_validation.json", mprgp_out)
        write_csv(OUT / "mprgp_validation.csv", mprgp_out["problems"])
        write_csv(OUT / "mprgp_lambda.csv", mprgp_out["lambda"])
        write_csv(OUT / "mprgp_alpha_sweep.csv", mprgp_out["alpha_sweep"])
        write_csv(OUT / "mprgp_steps.csv", [{"problem": p, **{k: v for k, v in s.items() if not isinstance(v, list)}}
                                            for p, steps_ in mprgp_out["traces"].items() for s in steps_])
    if "gpcg" in steps:
        gpcg_rows = step_gpcg()
        dump("gpcg_diagnostics.json", gpcg_rows)
        write_csv(OUT / "gpcg_diagnostics.csv", gpcg_rows)
    if "robust" in steps:
        def save_cb(records):
            dump("results.json", {"settings": settings, "records": records})
            write_csv(OUT / "results.csv", flatten(records))

        robust = step_robust(save_cb, robust)
        save_cb(robust)
    if "plot" in steps:
        plot(tao_rows, robust)
    summary(tao_rows, mprgp_out, gpcg_rows, robust)


if __name__ == "__main__":
    main()
