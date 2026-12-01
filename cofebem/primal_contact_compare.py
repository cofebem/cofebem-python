import os

if __name__ == "__main__":
    print("CONTACT_DEBUG_05", flush=True)
    print("Running file: " + os.path.realpath(__file__), flush=True)

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import json
import faulthandler
from time import perf_counter
import numpy as np

# Edit these parameters before running the file.
MESHES = (4, 8, 12, 24, 32, 48)
TOL = 1e-8
MAX_ITER = 100000
E = 1e9
NU = 0.3
DELTA = 0.1
DEBUG_NATIVE = True


def stage(message):
    print("  " + message, flush=True)


def configure_diagnostics():
    """Expose the Python call site if a native library raises SIGSEGV."""
    stage("importing PETSc")
    from petsc4py import PETSc

    if DEBUG_NATIVE:
        PETSc.Sys.popSignalHandler()
        faulthandler.enable(all_threads=True)
    stage("importing DOLFINx")
    import dolfinx

    print(
        f"DOLFINx {dolfinx.__version__}; PETSc {PETSc.Sys.getVersion()}; "
        f"NumPy {np.__version__}",
        flush=True,
    )


def box_problem(n):
    """Assemble A=K/E, q=g0/DELTA, and retain the FEM owners."""
    from mpi4py import MPI
    from petsc4py import PETSc
    from dolfinx.mesh import create_box, locate_entities_boundary, CellType
    from dolfinx.fem import functionspace, form, dirichletbc, locate_dofs_topological
    from dolfinx.fem.petsc import assemble_matrix
    from ufl import TrialFunction, TestFunction, Identity, sym, grad, tr, inner, dx

    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("This comparison currently supports one MPI rank.")
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError("Real double-precision PETSc is required.")

    stage("creating mesh")
    mesh = create_box(
        MPI.COMM_WORLD,
        [np.zeros(3), np.ones(3)],
        [n, n, n],
        cell_type=CellType.tetrahedron,
    )
    stage("creating function space and locating boundary DOFs")
    V = functionspace(mesh, ("Lagrange", 1, (3,)))
    if V.dofmap.index_map_bs != 3:
        raise RuntimeError("Expected a blocked vector space with block size 3.")
    bottom = locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], 0))
    top = locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], 1))
    fixed = locate_dofs_topological(V, 2, bottom)
    nodes = locate_dofs_topological(V, 2, top)
    nodes = nodes[nodes < V.dofmap.index_map.size_local]
    cdofs = np.asarray(3 * nodes + 2, dtype=int)
    xyz = V.tabulate_dof_coordinates()[nodes]

    u, v = TrialFunction(V), TestFunction(V)
    mu = E / (2 * (1 + NU))
    lam = E * NU / ((1 + NU) * (1 - 2 * NU))
    sigma = lam * tr(sym(grad(u))) * Identity(3) + 2 * mu * sym(grad(u))
    bc_value = np.zeros(3, dtype=PETSc.ScalarType)
    bc = dirichletbc(bc_value, fixed, V)
    # Scale the physical stiffness before applying the unit Dirichlet diagonal.
    stage("compiling elasticity form")
    a = form(inner(sigma, sym(grad(v))) / E * dx)
    stage("assembling stiffness matrix")
    A = assemble_matrix(a, bcs=[bc])
    A.assemble()
    A.setOption(PETSc.Mat.Option.SPD, True)
    nd = A.getSize()[0]
    if cdofs.size != (n + 1) ** 2 or np.unique(cdofs).size != cdofs.size:
        raise RuntimeError("Incorrect or duplicated top-surface contact DOFs.")
    if np.any(cdofs < 0) or np.any(cdofs >= A.getLocalSize()[0]):
        raise RuntimeError("Contact DOF lies outside the local PETSc vector.")
    stage(f"assembled {nd} displacement DOFs; {cdofs.size} contact nodes")

    xy = xyz[:, :2] - 0.5
    q = (np.sum(xy * xy, axis=1) / 4 - DELTA) / DELTA
    # Retain mesh, space, BC storage, and compiled form until PETSc cleanup.
    # This is a lifetime precaution, not a confirmed diagnosis of the crash.
    fem_owners = (mesh, V, bc_value, bc, a)
    return A, cdofs, q, fem_owners


class Stiffness:
    """Expose a serial PETSc stiffness matrix through A @ x."""

    def __init__(self, matrix):
        self.matrix = matrix
        self.x = matrix.createVecRight()
        self.y = matrix.createVecLeft()

    def __matmul__(self, x):
        if np.shape(x) != (self.x.getLocalSize(),):
            raise ValueError("Displacement vector has the wrong local size.")
        self.x.array_w[:] = x
        self.matrix.mult(self.x, self.y)
        return self.y.array_r.copy()

    def destroy(self):
        self.x.destroy()
        self.y.destroy()


class Flexibility:
    """S @ p = F R A^{-1} R.T p, using one PETSc/MUMPS factorization."""

    def __init__(self, matrix, cdofs, force_scale):
        from petsc4py import PETSc

        self.cdofs = cdofs.copy()
        self.force_scale = force_scale
        self.rhs = matrix.createVecLeft()
        self.displacement = matrix.createVecRight()
        self.ksp = PETSc.KSP().create(matrix.getComm())
        self.ksp.setOperators(matrix)
        self.ksp.setType("preonly")
        pc = self.ksp.getPC()
        pc.setType("cholesky")
        pc.setFactorSolverType("mumps")
        self.ksp.setErrorIfNotConverged(True)
        stage("starting MUMPS Cholesky factorization")
        self.ksp.setUp()
        stage("MUMPS factorization complete")

    def __matmul__(self, p):
        if np.shape(p) != self.cdofs.shape:
            raise ValueError("Contact force vector has the wrong size.")
        self.rhs.set(0.0)
        self.rhs.array_w[self.cdofs] = self.force_scale * p
        self.ksp.solve(self.rhs, self.displacement)
        return self.displacement.array_r[self.cdofs].copy()

    def recover(self, p):
        self.rhs.set(0.0)
        self.rhs.array_w[self.cdofs] = -self.force_scale * p
        self.ksp.solve(self.rhs, self.displacement)
        return self.displacement.array_r.copy()

    def destroy(self):
        self.ksp.destroy()
        self.rhs.destroy()
        self.displacement.destroy()


def upper_bound_cg(
    matvec, b, indices, upper, x0, force_scale, tol=1e-8, max_iter=100000
):
    """Minimize 1/2 x'Ax-b'x subject to x[indices] <= upper.

    Feasible truncated CG, restarting after every working-set change or bound
    hit. A contact DOF at its bound is held only if its gradient points out of
    the feasible region. The residual is the norm of the feasible gradient,
    divided by force_scale. A must be SPD on the relevant variables.
    """
    x = np.array(x0, dtype=float, copy=True)
    idx = np.asarray(indices, dtype=int)
    upper = np.asarray(upper, dtype=float)
    if np.any(x[idx] > upper + 1e-12):
        raise ValueError("Initial point must be feasible")
    g = matvec(x) - b
    n_mv = 1
    previous_free = None
    d = None
    old_rr = None
    restarts = 0
    for it in range(max_iter + 1):
        # Exact clamping is enforced on every blocking step.
        at_bound = x[idx] >= upper - 1e-13
        active = at_bound & (g[idx] < 0)
        free = np.ones(x.size, dtype=bool)
        free[idx[active]] = False
        r = np.where(free, -g, 0.0)
        rr = float(r @ r)
        residual = np.sqrt(rr) / force_scale
        if residual <= tol:
            return x, {
                "converged": True,
                "iterations": it,
                "matvecs": n_mv,
                "residual": residual,
                "restarts": restarts,
            }
        if it == max_iter:
            break
        restart = previous_free is None or not np.array_equal(free, previous_free)
        if restart:
            d = r.copy()
            restarts += 1
        else:
            d = r + (rr / old_rr) * d
        # A CG direction can point outside a bound that has just been released.
        # Restart ensures d=-g, which points into the feasible set there.
        if np.any(at_bound & (d[idx] > 1e-14)) or float(g @ d) >= 0:
            d = r.copy()
            restarts += 1
        Ad = matvec(d)
        n_mv += 1
        curvature = float(d @ Ad)
        if curvature <= 0 or not np.isfinite(curvature):
            raise RuntimeError("Nonpositive CG curvature: matrix may not be SPD")
        alpha = -float(g @ d) / curvature
        moving = d[idx] > 0
        alpha_bound = np.inf
        if np.any(moving):
            ratios = np.maximum(upper[moving] - x[idx[moving]], 0) / d[idx[moving]]
            alpha_bound = float(np.min(ratios))
        blocked = alpha_bound <= alpha * (1 + 1e-13)
        alpha = min(alpha, alpha_bound)
        if alpha <= 0:
            raise RuntimeError("CG stalled at a bound; numerical working-set failure")
        x += alpha * d
        if blocked:
            near = (upper - x[idx] <= 1e-12) & (d[idx] > 0)
            x[idx[near]] = upper[near]
        # Recompute gradient periodically and at every truncated step.
        if blocked or (it + 1) % 50 == 0:
            g = matvec(x) - b
            n_mv += 1
        else:
            g += alpha * Ad
        previous_free = None if blocked else free
        old_rr = rr
    return x, {
        "converged": False,
        "iterations": max_iter,
        "matvecs": n_mv,
        "residual": residual,
        "restarts": restarts,
    }


def dual_contact_cg(matvec, q, tol=1e-8, max_iter=100000):
    """Minimize 1/2 p'Sp+q'p subject to p>=0, using the local CG solver.

    Setting z=-p changes the problem to upper bounds z<=0:
    minimize 1/2 z'Sz-q'z. No contact matrix is assembled.
    """
    q = np.asarray(q, dtype=float)
    nc = q.size
    z, info = upper_bound_cg(
        matvec,
        q,
        np.arange(nc),
        np.zeros(nc),
        np.zeros(nc),
        force_scale=1.0,
        tol=tol,
        max_iter=max_iter,
    )
    return -z, info


def solve(n, tol=TOL, max_iter=MAX_ITER):
    """Solve both formulations on the same DOLFINx mesh and compare them."""
    t0 = perf_counter()
    matrix, cdofs, q, fem_owners = box_problem(n)
    assembly_time = perf_counter() - t0
    stage("creating PETSc work vectors")
    A = Stiffness(matrix)
    S = None
    try:
        nd, nc = matrix.getSize()[0], len(cdofs)
        # y=u/DELTA; gap/DELTA=q-y_c; p=fc/(E*DELTA/n**2).
        F = 1 / n**2
        y0 = np.zeros(nd)
        y0[cdofs] = np.minimum(q, 0)

        stage("checking the first stiffness matrix-vector product")
        initial_gradient = A @ y0
        if not np.all(np.isfinite(initial_gradient)):
            raise RuntimeError("Non-finite stiffness matrix-vector product.")
        stage("starting primal constrained CG")
        t0 = perf_counter()
        y, primal = upper_bound_cg(
            lambda x: A @ x,
            np.zeros(nd),
            cdofs,
            q,
            y0,
            force_scale=F,
            tol=tol,
            max_iter=max_iter,
        )
        primal["time_s"] = perf_counter() - t0
        stage(f"primal CG finished after {primal['iterations']} iterations")
        t0 = perf_counter()
        grad = A @ y
        pp = np.maximum(-grad[cdofs] / F, 0)
        primal_recovery_time = perf_counter() - t0

        t0 = perf_counter()
        S = Flexibility(matrix, cdofs, F)
        factor_time = perf_counter() - t0
        stage("starting flexibility constrained CG")
        t0 = perf_counter()
        p, dual = dual_contact_cg(lambda x: S @ x, q, tol, max_iter)
        dual["time_s"] = perf_counter() - t0
        stage(f"flexibility CG finished after {dual['iterations']} iterations")
        stage("recovering flexibility displacement")
        t0 = perf_counter()
        yd = S.recover(p)
        recovery_time = perf_counter() - t0

        def metrics(y, p):
            gap = q - y[cdofs]
            eq = A @ y
            eq[cdofs] += F * p
            return {
                "equilibrium_over_force_scale": float(np.linalg.norm(eq) / F),
                "min_gap_over_delta": float(np.min(gap)),
                "min_force_over_force_scale": float(np.min(p)),
                "complementarity_norm": float(np.linalg.norm(gap * p)),
            }

        def relative_difference(a, b):
            return float(
                np.linalg.norm(a - b) / max(np.linalg.norm(b), np.finfo(float).tiny)
            )

        stage("validating both solutions")
        result = {
            "n": n,
            "displacement_dofs": nd,
            "contact_nodes": nc,
            "assembly_s": assembly_time,
            "factorization_s": factor_time,
            "primal_recovery_s": primal_recovery_time,
            "dual_recovery_s": recovery_time,
            "primal": primal,
            "dual": dual,
            "primal_kkt": metrics(y, pp),
            "dual_kkt": metrics(yd, p),
            "relative_displacement_difference": relative_difference(y, yd),
            "relative_contact_force_difference": relative_difference(pp, p),
            "total_force_primal_N": float(E * DELTA * F * np.sum(pp)),
            "total_force_dual_N": float(E * DELTA * F * np.sum(p)),
        }
        stage("validation complete")
        return result
    finally:
        stage("destroying PETSc solver and work vectors")
        if S is not None:
            S.destroy()
        A.destroy()
        stage("destroying stiffness matrix")
        matrix.destroy()
        # Release DOLFINx objects only after destroying the PETSc objects.
        del fem_owners
        stage("cleanup complete")


def benchmark(meshes=MESHES, tol=TOL, max_iter=MAX_ITER):
    configure_diagnostics()
    results = []
    for n in meshes:
        print(f"N={n}: comparing primal and flexibility contact", flush=True)
        result = solve(n, tol, max_iter)
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)
        if not result["primal"]["converged"] or not result["dual"]["converged"]:
            print("WARNING: at least one method did not converge.", flush=True)
    return results


def plot_results(results, tol=TOL):
    import matplotlib.pyplot as plt

    meshes = [r["n"] for r in results]
    primal_times = [r["primal"]["time_s"] + r["primal_recovery_s"] for r in results]
    dual_times = [
        r["factorization_s"] + r["dual"]["time_s"] + r["dual_recovery_s"]
        for r in results
    ]

    fig, (ax_time, ax_residual) = plt.subplots(
        1, 2, figsize=(9, 3.6), sharex=True, layout="constrained"
    )
    for method, label, style, times in (
        ("primal", "Primal", "o-", primal_times),
        ("dual", "Flexibility", "s--", dual_times),
    ):
        residuals = [r[method]["residual"] for r in results]
        ax_time.semilogy(meshes, times, style, label=label)
        ax_residual.plot(meshes, residuals, style, label=label)

    ax_time.set_ylabel("Solve time incl. factorization and recovery (s)")
    ax_residual.set_ylabel("Final CG residual")
    ax_residual.set_yscale("symlog", linthresh=max(tol / 100, np.finfo(float).eps))
    ax_residual.axhline(tol, color="0.5", linestyle=":", label="Tolerance")
    ax_time.set_xticks(meshes)
    for ax in (ax_time, ax_residual):
        ax.set_xlabel("Mesh subdivisions per edge")
        ax.grid(alpha=0.25)
        ax.legend()

    # fig.savefig("contact_benchmark.png", dpi=200)
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    plot_results(benchmark())
