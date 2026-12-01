import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx.mesh import create_box, locate_entities_boundary, meshtags, CellType
from dolfinx.fem import Constant, Function, functionspace, dirichletbc, form, locate_dofs_topological
from dolfinx.fem.petsc import LinearProblem, apply_lifting, assemble_matrix, assemble_vector
from ufl import FacetNormal, Identity, Measure, TestFunction, TrialFunction, dx, grad, inner, sym, tr

MESHES = [(20, 20, 5), (30, 30, 5), (40, 40, 5), (50, 50, 5), (60, 60, 5), (80, 80, 5)]
INDENTATIONS = [0.002, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08]
PILOT_CASES = [((20, 20, 5), 0.002), ((20, 20, 5), 0.02), ((30, 30, 5), 0.002), ((30, 30, 5), 0.02)]
PILOT_GPCG = [(e1, e2) for e1 in (0.1, 0.25, 0.5) for e2 in (0.1, 0.25, 0.5)]
PILOT_MPRGP = [(g, a) for g in (0.1, 1.0, 10.0) for a in (1.0, 1.9)]
LENGTH = 1.0
E = 1e9
NU = 0.3
RADIUS = 2.0
INDENTATION = 0.002
TRACTION_Z = 0.0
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
AGREE_P = 1e-5
AGREE_G = 1e-6
SOLVERS = ("ascg", "gpcg", "mprgp")
OUT = Path(__file__).resolve().parent.parent / "results" / "lcp_solvers"
COLORS = {"ascg": "#2a78d6", "gpcg": "#eb6834", "mprgp": "#1baf7a"}
MARKERS = {"ascg": "o", "gpcg": "s", "mprgp": "^"}
LABELS = {"ascg": "ASCG (reference)", "gpcg": "GPCG (Moré–Toraldo)", "mprgp": "MPRGP (Dostál)"}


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
        self.changes = 0
        self.nodes = 0

    def update(self, z):
        A = z == 0.0
        diff = self.comm.allreduce(int(np.count_nonzero(A != self.A)), op=MPI.SUM)
        if diff:
            self.changes += 1
            self.nodes += diff
            self.A = A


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
    c.update(active_set_changes=faces.changes, active_set_nodes=faces.nodes)
    return finish(M, q, z, w, fresh, start_count, start_time, breakdown, tol, c)


def gpcg(M, q, tol=TOL, max_iter=MAX_ITER, z0=None, mu=GPCG_MU, eta1=GPCG_ETA1, eta2=GPCG_ETA2, ls_max=LS_MAX):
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
                return -(ws + 0.5 * sMs)
            alpha *= min(0.5, max(0.1, -ws / sMs)) if ws < 0.0 and sMs > 0.0 else 0.1
        return None

    phase = "gp"
    gp_steps, gp_max = 0, 0.0
    while M.count - start_count < max_iter:
        z_norm, w_norm, residual = ginf(comm, z, w, np.minimum(z, w))
        scale = 1.0 + z_norm + w_norm
        if residual <= tol * scale:
            if fresh:
                break
            w = M @ z + q
            fresh = True
            continue
        if phase == "gp":
            A_old = z == 0.0
            wp = np.where(z > 0.0, w, np.minimum(w, 0.0))
            Mwp = M @ wp
            wpwp, wpMwp = gdot(comm, (wp, wp), (wp, Mwp))
            if not wpMwp > 0.0:
                breakdown = True
                break
            decrease = search(-wp, -Mwp, wpwp / wpMwp)
            if decrease is None:
                breakdown = True
                break
            fresh = False
            c["gp_iterations"] += 1
            c["iterations"] += 1
            faces.update(z)
            same = not gany(comm, np.any(A_old != (z == 0.0)))
            stalled = gp_steps > 0 and decrease <= eta1 * gp_max
            gp_steps += 1
            gp_max = max(gp_max, decrease)
            if same or stalled:
                phase = "cg"
                c["phase_transitions"] += 1
            continue
        free = z > 0.0
        r = np.where(free, -w, 0.0)
        if ginf(comm, r)[0] <= tol * scale:
            phase, gp_steps, gp_max = "gp", 0, 0.0
            c["phase_transitions"] += 1
            continue
        c["cg_phases"] += 1
        v = np.zeros_like(z)
        Mv = np.zeros_like(z)
        d = r.copy()
        rr = gdot(comm, (r, r))
        cg_steps, cg_max = 0, 0.0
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
            stop = ginf(comm, r)[0] <= tol * scale or (cg_steps > 0 and decrease <= eta2 * cg_max)
            cg_steps += 1
            cg_max = max(cg_max, decrease)
            if stop:
                break
            rr_new = gdot(comm, (r, r))
            d *= rr_new / rr
            d += r
            rr = rr_new
        if breakdown:
            break
        if search(v, Mv, 1.0) is None:
            breakdown = True
            break
        fresh = False
        c["projected_searches"] += 1
        c["iterations"] += 1
        faces.update(z)
        if gany(comm, np.any((z == 0.0) & (w < -tol * scale))):
            phase, gp_steps, gp_max = "gp", 0, 0.0
            c["phase_transitions"] += 1
    c.update(active_set_changes=faces.changes, active_set_nodes=faces.nodes)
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


def mprgp(M, q, tol=TOL, max_iter=MAX_ITER, z0=None, gamma=MPRGP_GAMMA, alpha_fraction=MPRGP_ALPHA, norm=None):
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
        bb, tp = gdot(comm, (beta, beta), (phit, phi))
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
        fresh = False
        c["iterations"] += 1
        faces.update(z)
    c["cg_iterations"] = c["cg_steps"]
    c.update(active_set_changes=faces.changes, active_set_nodes=faces.nodes)
    return finish(M, q, z, w, fresh, start_count, start_time, breakdown, tol, c)


SOLVER_FUNCS = {"ascg": ascg, "gpcg": gpcg, "mprgp": mprgp}


def contact_fraction(indentation, radius=RADIUS, length=LENGTH):
    rho = np.sqrt(2.0 * radius * indentation)
    h = 0.5 * length
    if rho <= h:
        area = np.pi * rho**2
    elif rho >= np.sqrt(2.0) * h:
        area = length**2
    else:
        area = np.pi * rho**2 - 4.0 * (rho**2 * np.arccos(h / rho) - h * np.sqrt(rho**2 - h**2))
    return float(area / length**2)


def mesh_case(shape):
    comm = MPI.COMM_WORLD
    L = LENGTH
    atol = 1e-10 * L
    mesh = create_box(comm, [[0.0, 0.0, 0.0], [L, L, L]], list(shape), CellType.hexahedron)
    problem, mt = problem_setup(
        mesh, {"E": E, "nu": NU},
        lambda x: np.isclose(x[2], 0.0, rtol=0.0, atol=atol),
        lambda x: np.isclose(x[1], L, rtol=0.0, atol=atol) & ((x[0] - L / 2) ** 2 + (x[2] - L / 2) ** 2 <= (0.2 * L) ** 2),
        lambda x: np.isclose(x[2], L, rtol=0.0, atol=atol),
        [0.0, 0.0, TRACTION_Z],
        {"ksp_type": "preonly", "pc_type": FACTORIZATION, "pc_factor_mat_solver_type": "mumps"},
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
    M = Counted(ScaledOperator(Sc, E * L / Sc.nc))
    probe = 1.0 + 0.2 * np.cos(2 * np.pi * x_c[:, 0] / L)
    for _ in range(WARMUP):
        Sc @ probe
    return {"shape": list(shape), "comm": comm, "Sc": Sc, "M": M, "x_c": x_c, "un_t": un_t, "nc": Sc.nc,
            "ndofs": V.dofmap.index_map.size_global * V.dofmap.index_map_bs}


def contact_lcp(case, indentation):
    L = LENGTH
    x_c = case["x_c"]
    g0 = ((x_c[:, 0] - L / 2) ** 2 + (x_c[:, 1] - L / 2) ** 2) / (2.0 * RADIUS) - indentation
    g_t = g0 - case["un_t"]
    return {"g0": g0, "g_t": g_t, "gap_scale": indentation, "force_scale": E * L * indentation / case["nc"],
            "q": g_t / indentation}


def timed_solve(case, lcp, name, **kw):
    comm, M, Sc = case["comm"], case["M"], case["Sc"]
    before = Sc.applications
    comm.Barrier()
    start = MPI.Wtime()
    z, w, info = SOLVER_FUNCS[name](M, lcp["q"], **kw)
    info["wall_time_max"] = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
    info["matvecs_verified"] = bool(comm.allreduce(Sc.applications - before, op=MPI.MAX) == info["matvec_count"])
    return z, info


def contact_check(case, lcp, z):
    comm, Sc = case["comm"], case["Sc"]
    pressure = lcp["force_scale"] * z
    gap = lcp["g_t"] + Sc @ pressure
    w = gap / lcp["gap_scale"]
    zn, wn, mn, cn = ginf(comm, z, w, np.minimum(z, w), z * w)
    return pressure, gap, {"residual_true": float(mn / (1.0 + zn + wn)), "complementarity_max": float(cn),
                           "min_z": gmin(comm, np.min(z, initial=np.inf)), "min_w": gmin(comm, np.min(w, initial=np.inf)),
                           "contact_nodes": comm.allreduce(int(np.count_nonzero(z > 0.0)), op=MPI.SUM),
                           "total_force_N": comm.allreduce(float(pressure.sum()), op=MPI.SUM)}


def run_config(case, indentation, repeats=REPEATS, solver_kw=None):
    comm = case["comm"]
    lcp = contact_lcp(case, indentation)
    solver_kw = solver_kw or {}
    runs = {name: [] for name in SOLVERS}
    finals = {}
    for rep in range(repeats):
        order = SOLVERS[rep % 3:] + SOLVERS[: rep % 3]
        for name in order:
            z, info = timed_solve(case, lcp, name, **solver_kw.get(name, {}))
            runs[name].append(info)
            finals[name] = z
    nodes_frac = comm.allreduce(int(np.count_nonzero(lcp["g0"] <= 0.0)), op=MPI.SUM) / case["nc"]
    record = {"mesh": case["shape"], "ndofs": case["ndofs"], "nc": case["nc"], "indentation": indentation,
              "radius": RADIUS, "contact_fraction": contact_fraction(indentation),
              "contact_fraction_nodes": nodes_frac, "mpi_ranks": comm.size,
              "threads": os.environ.get("OMP_NUM_THREADS"), "factor_s": case["Sc"].factor_s,
              "mumps_icntl": case["Sc"].icntl, "mumps_cntl": case["Sc"].cntl,
              "blr_disabled": case["Sc"].icntl[35] == 0 and case["Sc"].cntl[7] == 0.0,
              "same_factorization": bool(case["Sc"].same_factorization()), "repeats": repeats, "solvers": {}}
    p_ref, g_ref, _ = contact_check(case, lcp, finals["ascg"])
    pn = np.sqrt(gdot(comm, (p_ref, p_ref)))
    support_ref = finals["ascg"] > 0.0
    for name in SOLVERS:
        infos = runs[name]
        last = dict(infos[-1])
        last["wall_time"] = float(np.median([i["wall_time_max"] for i in infos]))
        last["wall_time_all"] = [i["wall_time_max"] for i in infos]
        last["deterministic"] = all(i["matvec_count"] == last["matvec_count"] for i in infos)
        last["converged_all"] = all(i["converged"] for i in infos)
        last["matvecs_verified_all"] = all(i["matvecs_verified"] for i in infos)
        pressure, gap, check = contact_check(case, lcp, finals[name])
        last.update(check)
        last["e_p"] = float(np.sqrt(gdot(comm, (pressure - p_ref, pressure - p_ref))) / pn)
        last["e_g"] = float(ginf(comm, gap - g_ref)[0] / lcp["gap_scale"])
        last["support_mismatch"] = comm.allreduce(int(np.count_nonzero((finals[name] > 0.0) != support_ref)), op=MPI.SUM)
        last["agrees_with_ascg"] = bool(last["e_p"] <= AGREE_P and last["e_g"] <= AGREE_G)
        last["valid"] = bool(last["converged_all"] and last["matvecs_verified_all"] and last["agrees_with_ascg"]
                             and last["residual_true"] <= 10.0 * TOL)
        record["solvers"][name] = last
    t_ref = record["solvers"]["ascg"]["wall_time"]
    for name in SOLVERS:
        s = record["solvers"][name]
        s["speedup_vs_ascg"] = t_ref / s["wall_time"]
        s["matvec_ratio_vs_ascg"] = record["solvers"]["ascg"]["matvec_count"] / max(s["matvec_count"], 1)
    return record


def dense_qp(n, seed, cond, zero_fraction, degenerate):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = (Q * np.geomspace(1.0, cond, n)) @ Q.T
    A = 0.5 * (A + A.T)
    z = rng.uniform(0.5, 2.0, n)
    zero = rng.random(n) < zero_fraction
    z[zero] = 0.0
    w = np.where(zero, rng.uniform(0.1, 1.0, n), 0.0)
    if degenerate:
        w[np.flatnonzero(zero)[: max(1, zero.sum() // 10)]] = 0.0
    return A, z, w - A @ z


def selftest():
    if MPI.COMM_WORLD.rank != 0:
        return []
    rows = []
    for n, seed, cond, frac, degenerate in ((200, 1, 1e2, 0.4, False), (200, 2, 1e3, 0.7, True),
                                            (500, 3, 1e3, 0.9, False)):
        A, z_star, q = dense_qp(n, seed, cond, frac, degenerate)
        for name in SOLVERS:
            M = Counted(DenseOperator(A))
            z, w, info = SOLVER_FUNCS[name](M, q)
            rows.append({"n": n, "cond": cond, "zero_fraction": frac, "degenerate": degenerate, "solver": name,
                         "converged": info["converged"], "rel_residual": info["rel_residual"],
                         "error_inf": float(np.max(np.abs(z - z_star)) / np.max(np.abs(z_star))),
                         "matvec_count": info["matvec_count"], "counted": M.count,
                         "support_mismatch": int(np.count_nonzero((z > 0) != (z_star > 0))),
                         "iterations": info["iterations"], "active_set_changes": info["active_set_changes"]})
            print(f"selftest n={n} cond={cond:g} zeros={frac} degenerate={degenerate} {name:6}: "
                  f"conv={info['converged']} R={info['rel_residual']:.1e} err={rows[-1]['error_inf']:.1e} "
                  f"matvecs={info['matvec_count']}", flush=True)
    return rows


def pilot():
    comm = MPI.COMM_WORLD
    rows = []
    cases = {}
    for shape, delta in PILOT_CASES:
        cases.setdefault(tuple(shape), []).append(delta)
    for shape, deltas in cases.items():
        case = mesh_case(shape)
        for delta in deltas:
            q = contact_lcp(case, delta)["q"]
            for e1, e2 in PILOT_GPCG:
                _, _, info = gpcg(case["M"], q, eta1=e1, eta2=e2)
                rows.append({"mesh": list(shape), "indentation": delta, "solver": "gpcg", "eta1": e1, "eta2": e2,
                             "converged": info["converged"], "matvec_count": info["matvec_count"]})
            for g, a in PILOT_MPRGP:
                _, _, info = mprgp(case["M"], q, gamma=g, alpha_fraction=a)
                rows.append({"mesh": list(shape), "indentation": delta, "solver": "mprgp", "gamma": g,
                             "alpha_fraction": a, "converged": info["converged"], "matvec_count": info["matvec_count"]})
        case["Sc"].destroy()
    if comm.rank == 0:
        for solver, keys, grid in (("gpcg", ("eta1", "eta2"), PILOT_GPCG), ("mprgp", ("gamma", "alpha_fraction"), PILOT_MPRGP)):
            for combo in grid:
                sel = [r for r in rows if r["solver"] == solver and all(r[k] == v for k, v in zip(keys, combo))]
                print(f"pilot {solver} {dict(zip(keys, combo))}: total matvecs {sum(r['matvec_count'] for r in sel)} "
                      f"all converged {all(r['converged'] for r in sel)}", flush=True)
    return rows


def flatten(records):
    rows = []
    for r in records:
        for name in SOLVERS:
            s = r["solvers"][name]
            row = {"benchmark": r["benchmark"], "mesh": "x".join(map(str, r["mesh"])), "ndofs": r["ndofs"], "nc": r["nc"],
                   "indentation": r["indentation"], "contact_fraction": r["contact_fraction"],
                   "contact_fraction_nodes": r["contact_fraction_nodes"], "mpi_ranks": r["mpi_ranks"],
                   "threads": r["threads"], "blr_disabled": r["blr_disabled"],
                   "same_factorization": r["same_factorization"], "solver": name}
            row.update({k: v for k, v in s.items() if not isinstance(v, list)})
            rows.append(row)
    return rows


def save(records, extra):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"settings": extra, "records": records}, indent=1, default=str))
    rows = flatten(records)
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with open(OUT / "results.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def plot(records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "legend.frameon": False})
    note = (f"{records[0]['mpi_ranks']} MPI rank(s), {records[0]['threads']} thread(s), MUMPS {FACTORIZATION} without BLR; "
            f"tol {TOL:g} on ||min(z,w)||inf/(1+||z||inf+||w||inf); median of {REPEATS} runs")

    def draw(ax, recs, x, y):
        for name in SOLVERS:
            ok = [r for r in recs if r["solvers"][name]["valid"]]
            bad = [r for r in recs if not r["solvers"][name]["valid"]]
            ax.plot([x(r) for r in ok], [y(r, name) for r in ok], marker=MARKERS[name], ms=7, lw=2,
                    color=COLORS[name], label=LABELS[name])
            if bad:
                ax.scatter([x(r) for r in bad], [y(r, name) for r in bad], marker="X", s=80, color="#e34948",
                           zorder=3, label=f"{LABELS[name]}: not converged / invalid (excluded)")

    def finish_fig(fig, ax, xlabel, ylabel, title, name, logx=True):
        if logx:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="major", color="#e1e0d9", linewidth=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=8)
        fig.text(0.5, -0.01, note, ha="center", va="top", fontsize=7, color="#52514e")
        fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
        plt.close(fig)

    mesh = sorted([r for r in records if r["benchmark"] == "mesh"], key=lambda r: r["ndofs"])
    frac = sorted([r for r in records if r["benchmark"] == "fraction"], key=lambda r: r["contact_fraction"])
    if mesh:
        fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
        draw(ax, mesh, lambda r: r["ndofs"], lambda r, n: r["solvers"][n]["wall_time"])
        finish_fig(fig, ax, "Total FEM displacement DOFs", "Contact LCP solution wall time [s]",
                   f"LCP solve time, indentation {mesh[0]['indentation']:g}", "solver_time_vs_dofs.png")
        fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
        draw(ax, mesh, lambda r: r["ndofs"], lambda r, n: r["solvers"][n]["matvec_count"])
        finish_fig(fig, ax, "Total FEM displacement DOFs", "Applications of M = c S_c (MUMPS solves)",
                   "Compliance-operator applications per LCP solve", "operator_applications_vs_dofs.png")
    if frac:
        fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
        draw(ax, frac, lambda r: 100.0 * r["contact_fraction"], lambda r, n: r["solvers"][n]["wall_time"])
        finish_fig(fig, ax, "Nominal contact fraction f_c = Area(g0 <= 0) / Area(Gamma_c) [%]",
                   "Contact LCP solution wall time [s]", f"LCP solve time, {frac[0]['ndofs']} DOFs",
                   "solver_time_vs_contact_fraction.png", logx=False)


def summary(records):
    print(f"{'bench':8} {'DOFs':>7} {'f_c %':>6} {'solver':6} {'time [s]':>9} {'M apps':>7} {'CG it':>6} {'AS chg':>6} "
          f"{'R':>8} {'speedup':>7} {'contact':>7} {'e_p':>8} {'valid':>5}")
    for r in records:
        for name in SOLVERS:
            s = r["solvers"][name]
            print(f"{r['benchmark']:8} {r['ndofs']:7d} {100 * r['contact_fraction']:6.1f} {name:6} {s['wall_time']:9.3f} "
                  f"{s['matvec_count']:7d} {s['cg_iterations']:6d} {s['active_set_changes']:6d} {s['rel_residual']:8.1e} "
                  f"{s['speedup_vs_ascg']:7.2f} {s['contact_nodes']:7d} {s['e_p']:8.1e} {str(s['valid']):>5}")


def main():
    comm = MPI.COMM_WORLD
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError("Real double-precision PETSc is required.")
    steps = sys.argv[1:] or ["selftest", "mesh", "fraction", "plot"]
    settings = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, list, dict, tuple))}
    settings.update(OUT=str(OUT), python=platform.python_version(), numpy=np.__version__,
                    petsc=list(PETSc.Sys.getVersion()), mpi_ranks=comm.size)
    path = OUT / "results.json"
    previous = json.loads(path.read_text()) if path.exists() else {"records": []}
    records = [r for r in previous["records"] if r["benchmark"] not in {s for s in steps if s in ("mesh", "fraction")}]
    if "selftest" in steps:
        rows = selftest()
        if comm.rank == 0:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "selftest.json").write_text(json.dumps(rows, indent=1))
    if "pilot" in steps:
        rows = pilot()
        if comm.rank == 0:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "pilot.json").write_text(json.dumps(rows, indent=1))
    largest = max(MESHES, key=lambda s: s[0] * s[1] * s[2])
    case = None
    if "mesh" in steps:
        for shape in sorted(MESHES, key=lambda s: s[0] * s[1] * s[2]):
            if case is not None:
                case["Sc"].destroy()
            case = mesh_case(shape)
            record = run_config(case, INDENTATION)
            record["benchmark"] = "mesh"
            records.append(record)
            if comm.rank == 0:
                print(f"mesh {shape}: " + ", ".join(f"{n} {record['solvers'][n]['wall_time']:.3f}s "
                                                    f"{record['solvers'][n]['matvec_count']} M" for n in SOLVERS), flush=True)
                save(records, settings)
    if "fraction" in steps:
        if case is None or tuple(case["shape"]) != tuple(largest):
            case = mesh_case(largest)
        for delta in INDENTATIONS:
            record = run_config(case, delta)
            record["benchmark"] = "fraction"
            records.append(record)
            if comm.rank == 0:
                print(f"fraction {100 * record['contact_fraction']:.1f}%: " + ", ".join(
                    f"{n} {record['solvers'][n]['wall_time']:.3f}s {record['solvers'][n]['matvec_count']} M"
                    for n in SOLVERS), flush=True)
                save(records, settings)
    if case is not None:
        case["Sc"].destroy()
    if comm.rank == 0 and records:
        save(records, settings)
        if "plot" in steps:
            plot(records)
        summary(records)


if __name__ == "__main__":
    main()
