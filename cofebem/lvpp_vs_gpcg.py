import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gc
import tracemalloc
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

MESHES = [(12, 12, 8), (20, 20, 8), (28, 28, 8), (36, 36, 8)]
LENGTH = 1.0
HEIGHT = 0.5
E = 1e7
NU = 0.3
RADIUS = 2.0
INDENTATION = 0.01
TOL = 1e-8
REFERENCE_TOL = TOL / 100.0
REPEATS = 3
GPCG_MAX_ITER = 10000
LVPP_ALPHA = 1.0
LVPP_GROWTH = 2.0
LVPP_MAX_ITER = 100
LVPP_MAX_NEWTON = 50
LVPP_CG_TOL = 1e-11
OUT = Path("results/gpcg_lvpp")


def residual(x, w):
    return float(np.linalg.norm(np.minimum(x, w), np.inf))


def gpcg(M, q, tol=1e-8, max_iter=10000, z0=None, record=False):
    start = perf_counter()
    z = np.zeros_like(q) if z0 is None else np.maximum(z0, 0.0).copy()
    matvecs = 0
    iterations = 0
    changes = 0
    history = []
    status = "max_iter"

    def apply(v):
        nonlocal matvecs
        matvecs += 1
        return M @ v

    def observe(w):
        value = residual(z, w)
        if record:
            history.append((perf_counter() - start, matvecs, value))
        return value

    w = apply(z) + q
    fresh = True
    active = (z == 0.0) & (w >= 0.0)
    eps = np.finfo(float).eps

    while iterations < max_iter:
        if observe(w) <= tol:
            if fresh:
                status = "converged"
                break
            w = apply(z) + q
            fresh = True
            continue

        r = np.where(active, 0.0, -w)
        if np.linalg.norm(r, np.inf) <= tol:
            candidates = np.where(active & (w < -tol), w, np.inf)
            j = np.argmin(candidates)
            if not np.isfinite(candidates[j]):
                w = apply(z) + q
                fresh = True
                if observe(w) <= tol:
                    status = "converged"
                else:
                    status = "stagnated"
                break
            active[j] = False
            changes += 1
            iterations += 1
            continue

        d = r.copy()
        rr = r @ r
        while iterations < max_iter:
            d[active] = 0.0
            Md = apply(d)
            curvature = d @ Md
            if not np.isfinite(curvature) or curvature <= 0.0:
                status = "nonpositive_curvature"
                break
            alpha_cg = rr / curvature
            decreasing = d < 0.0
            alpha_max = np.min(-z[decreasing] / d[decreasing], initial=np.inf)
            alpha = min(alpha_cg, alpha_max)
            if not np.isfinite(alpha) or alpha < 0.0:
                status = "invalid_step"
                break

            z += alpha * d
            w += alpha * Md
            fresh = False
            iterations += 1
            zero_tol = 1000.0 * eps * max(1.0, np.linalg.norm(z, np.inf))
            if np.any(z < -zero_tol):
                status = "infeasible_step"
                break

            hit_boundary = np.isfinite(alpha_max) and alpha_max <= alpha_cg
            snap = z < 0.0
            if hit_boundary:
                hit = (z <= zero_tol) & decreasing
                active[hit] = True
                snap |= hit
                changes += 1
            changed = np.any(z[snap] != 0.0)
            z[snap] = 0.0
            if changed:
                w = apply(z) + q
                fresh = True
            observe(w)
            if hit_boundary:
                break

            r_new = np.where(active, 0.0, -w)
            if np.linalg.norm(r_new, np.inf) <= tol:
                break
            rr_new = r_new @ r_new
            if not np.isfinite(rr_new) or rr_new <= 0.0:
                status = "numerical_breakdown"
                break
            if changed:
                break
            d = r_new + (rr_new / rr) * d
            rr = rr_new

        if status != "max_iter":
            break

    w = apply(z) + q
    value = observe(w)
    converged = value <= tol and status in ("max_iter", "converged")
    if converged:
        status = "converged"
    return (
        z,
        w,
        {
            "converged": converged,
            "status": status,
            "iterations": iterations,
            "active_set_changes": changes,
            "matvecs": matvecs,
            "residual": value,
            "history": np.asarray(history).reshape(-1, 3),
        },
    )


def lvpp(
    M,
    q,
    z0=None,
    alpha=1.0,
    growth=2.0,
    tol=1e-8,
    max_iter=100,
    max_newton=50,
    cg_tol=1e-11,
    max_cg=None,
    record=False,
):
    start = perf_counter()
    n = q.size
    x = np.ones(n) if z0 is None else np.asarray(z0, dtype=float).copy()
    if np.any(x <= 0.0):
        raise ValueError("LVPP requires a strictly positive initial vector.")
    psi = np.log(x)
    matvecs = 0
    newton_iterations = 0
    cg_iterations = 0
    history = []
    status = "max_iter"

    def apply(v):
        nonlocal matvecs
        matvecs += 1
        return M @ v

    def observe(w):
        value = residual(x, w)
        if record:
            history.append((perf_counter() - start, matvecs, value))
        return value

    def count_cg(_):
        nonlocal cg_iterations
        cg_iterations += 1

    w = apply(x) + q
    value = observe(w)
    outer = 0
    inner_tol = 0.01 * tol

    while outer < max_iter and value > tol:
        outer += 1
        previous = psi.copy()
        F = w.copy()
        for _ in range(max_newton):
            if np.linalg.norm(F, np.inf) <= inner_tol:
                break
            root = np.exp(0.5 * psi)
            H = LinearOperator(
                (n, n),
                matvec=lambda v: v + alpha * root * apply(root * v),
                dtype=float,
            )
            y, flag = cg(
                H,
                -alpha * root * F,
                rtol=cg_tol,
                atol=0.0,
                maxiter=max_cg,
                callback=count_cg,
            )
            if flag != 0 or not np.all(np.isfinite(y)):
                status = "cg_failed"
                break

            direction = -alpha * (F + apply(root * y))
            step = 1.0
            norm_F = np.linalg.norm(F)
            for _ in range(50):
                trial_psi = psi + step * direction
                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    trial_x = np.exp(trial_psi)
                if np.all(np.isfinite(trial_x)):
                    trial_w = apply(trial_x) + q
                    trial_F = trial_w + (trial_psi - previous) / alpha
                    if (
                        np.all(np.isfinite(trial_F))
                        and np.linalg.norm(trial_F) <= (1 - 1e-4 * step) * norm_F
                    ):
                        break
                step *= 0.5
            else:
                status = "line_search_failed"
                break

            psi, x, w, F = trial_psi, trial_x, trial_w, trial_F
            newton_iterations += 1
            value = observe(w)
            if value <= tol:
                break
        else:
            if np.linalg.norm(F, np.inf) > inner_tol:
                status = "newton_failed"

        value = residual(x, w)
        if value <= tol or status != "max_iter":
            break
        alpha *= growth

    w = apply(x) + q
    value = observe(w)
    if value <= tol:
        status = "converged"
    return (
        x,
        w,
        {
            "converged": status == "converged",
            "status": status,
            "iterations": outer,
            "newton_iterations": newton_iterations,
            "cg_iterations": cg_iterations,
            "matvecs": matvecs,
            "residual": value,
            "history": np.asarray(history).reshape(-1, 3),
        },
    )


def sample_sc(nx, ny, nz, length, height, E, nu, radius, indentation):
    from mpi4py import MPI
    from petsc4py import PETSc
    from dolfinx.mesh import create_box, locate_entities_boundary, CellType
    from dolfinx.fem import functionspace, form, dirichletbc, locate_dofs_topological
    from dolfinx.fem.petsc import assemble_matrix
    from ufl import TrialFunction, TestFunction, Identity, sym, grad, tr, inner, dx

    if MPI.COMM_WORLD.size != 1:
        raise ValueError("Run this dense sampled benchmark with one MPI process.")
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise ValueError("This benchmark requires real double-precision PETSc.")
    start = perf_counter()
    mesh = create_box(
        MPI.COMM_WORLD,
        [
            np.array([-length / 2, -length / 2, 0.0]),
            np.array([length / 2, length / 2, height]),
        ],
        [nx, ny, nz],
        cell_type=CellType.tetrahedron,
    )
    V = functionspace(mesh, ("Lagrange", 1, (3,)))
    bottom = locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], 0.0))
    top = locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], height))
    fixed = locate_dofs_topological(V, 2, bottom)
    contact = locate_dofs_topological(V, 2, top)
    bc = dirichletbc(np.zeros(3, dtype=PETSc.ScalarType), fixed, V)
    u, v = TrialFunction(V), TestFunction(V)
    mu = E / (2.0 * (1.0 + nu))
    lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    strain = sym(grad(u))
    sigma = lmbda * tr(strain) * Identity(3) + 2.0 * mu * strain
    K = assemble_matrix(form(inner(sigma, sym(grad(v))) * dx), bcs=[bc])
    K.assemble()
    K.setOption(PETSc.Mat.Option.SPD, True)
    assembly_s = perf_counter() - start

    factor_start = perf_counter()
    ksp = PETSc.KSP().create(mesh.comm)
    ksp.setOperators(K)
    ksp.setType("preonly")
    ksp.getPC().setType("cholesky")
    ksp.getPC().setFactorSolverType("mumps")
    ksp.setErrorIfNotConverged(True)
    ksp.setUp()
    factor_s = perf_counter() - factor_start

    # The top normal is +ez; compressive nodal forces act along -ez.
    scalar_dofs = 3 * contact + 2
    coordinates = V.tabulate_dof_coordinates()[contact]
    q = (coordinates[:, 0] ** 2 + coordinates[:, 1] ** 2) / (2 * radius) - indentation
    nc = contact.size
    Sc = np.empty((nc, nc))
    rhs, displacement = K.createVecLeft(), K.createVecRight()
    sample_start = perf_counter()
    for j, dof in enumerate(scalar_dofs):
        rhs.set(0.0)
        rhs.array_w[dof] = -1.0
        ksp.solve(rhs, displacement)
        Sc[:, j] = -displacement.array_r[scalar_dofs]
    sampling_s = perf_counter() - sample_start

    symmetry = np.linalg.norm(Sc - Sc.T, np.inf) / np.linalg.norm(Sc, np.inf)
    if not np.all(np.isfinite(Sc)) or symmetry > 1e-10 or np.any(np.diag(Sc) <= 0):
        raise RuntimeError(
            f"Invalid sampled compliance: symmetry defect {symmetry:.3e}."
        )
    Sc = 0.5 * (Sc + Sc.T)
    ndofs = K.getSize()[0]
    rhs.destroy()
    displacement.destroy()
    ksp.destroy()
    K.destroy()
    return (
        Sc,
        q,
        {
            "ndofs": ndofs,
            "nc": nc,
            "mesh_assembly_s": assembly_s,
            "factor_s": factor_s,
            "sampling_s": sampling_s,
            "setup_s": perf_counter() - start,
            "symmetry_defect": symmetry,
        },
    )


def solver_functions(A, b, x0):
    return {
        "GPCG": lambda: gpcg(A, b, tol=TOL, max_iter=GPCG_MAX_ITER, z0=x0),
        "LVPP": lambda: lvpp(
            A,
            b,
            tol=TOL,
            z0=x0,
            alpha=LVPP_ALPHA,
            growth=LVPP_GROWTH,
            max_iter=LVPP_MAX_ITER,
            max_newton=LVPP_MAX_NEWTON,
            cg_tol=LVPP_CG_TOL,
            max_cg=max(1000, 10 * b.size),
        ),
    }


def solve_case(A, b):
    # Scale in place: both solvers share this single sampled matrix.
    gap_scale = np.linalg.norm(b, np.inf)
    force_scale = gap_scale / np.linalg.norm(A @ np.ones(b.size), np.inf)
    A *= force_scale / gap_scale
    b /= gap_scale
    x0 = np.ones(b.size)
    solvers = solver_functions(A, b, x0)
    times = {name: [] for name in solvers}
    results = {}

    for solve in solvers.values():
        solve()

    for repeat in range(REPEATS):
        order = list(solvers) if repeat % 2 == 0 else list(reversed(solvers))
        for name in order:
            start = perf_counter()
            x, w, info = solvers[name]()
            elapsed = perf_counter() - start
            value = residual(x, A @ x + b)
            if not info["converged"] or value > TOL:
                raise RuntimeError(f"{name}: {info['status']}, residual={value:.3e}")
            times[name].append(elapsed)
            results[name] = {
                "solution": x,
                "residual": value,
                "matvecs": info["matvecs"],
                "iterations": info["iterations"],
            }
        del x, w, info

    # Trace only a separate solve; common inputs already exist before tracing.
    common_bytes = A.nbytes + b.nbytes + x0.nbytes
    for name, solve in solvers.items():
        gc.collect()
        tracemalloc.start()
        x, w, info = solve()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        value = residual(x, A @ x + b)
        if not info["converged"] or value > TOL:
            raise RuntimeError(f"{name} failed during memory measurement.")
        results[name].update(
            {
                "solve_s": float(np.median(times[name])),
                "min_s": float(np.min(times[name])),
                "max_s": float(np.max(times[name])),
                "workspace_mib": peak / 2**20,
                "solve_memory_mib": (common_bytes + peak) / 2**20,
                "sc_mib": A.nbytes / 2**20,
            }
        )
        del x, w, info

    reference, reference_w, reference_info = gpcg(
        A, b, tol=REFERENCE_TOL, max_iter=GPCG_MAX_ITER, z0=x0
    )
    reference_residual = residual(reference, A @ reference + b)
    if not reference_info["converged"] or reference_residual > REFERENCE_TOL:
        raise RuntimeError(
            f"Reference GPCG solve failed: residual={reference_residual:.3e}"
        )
    reference_norm = np.linalg.norm(reference)
    if reference_norm == 0:
        raise ValueError("The accuracy benchmark requires a nonzero contact force.")
    for result in results.values():
        result["relative_error"] = float(
            np.linalg.norm(result.pop("solution") - reference) / reference_norm
        )
        result["reference_residual"] = reference_residual
    return results


def size_axes(ax, rows):
    sizes = sorted({(row["ndofs"], row["nc"]) for row in rows})
    ndofs, nc = np.array(sizes).T
    ax.set_xticks(ndofs, [f"{n:,}" for n in ndofs])
    ax.set_xlabel("Mesh displacement DOFs")
    top = ax.secondary_xaxis("top")
    top.set_xticks(ndofs, [f"{n:,}" for n in nc])
    top.set_xlabel(r"Contact DOFs $N_c$")
    ax.grid(True, which="both", alpha=0.2)


def plot_metric(ax, rows, key, ylabel):
    colors = {"GPCG": "#2166ac", "LVPP": "#d6604d"}
    for name, color in colors.items():
        data = sorted(
            (r for r in rows if r["solver"] == name), key=lambda r: r["ndofs"]
        )
        ndofs = np.array([r["ndofs"] for r in data])
        values = np.array([r[key] for r in data])
        ax.plot(ndofs, values, "o-", color=color, label=name)
        if key == "solve_s":
            ax.fill_between(
                ndofs,
                [r["min_s"] for r in data],
                [r["max_s"] for r in data],
                color=color,
                alpha=0.15,
            )
    ax.set_ylabel(ylabel)
    size_axes(ax, rows)
    ax.legend()


def test1(rows):
    fig, ax = plt.subplots(figsize=(8, 5.2), constrained_layout=True)
    plot_metric(ax, rows, "solve_s", "Contact solve wall time [s]")
    ax.set_yscale("log")
    fig.suptitle(f"Median of {REPEATS} contact solves; shading: minimum to maximum")
    fig.savefig(OUT / "performance.png", dpi=200)
    plt.close(fig)


def test2(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    plot_metric(
        axes[0], rows, "solve_memory_mib", "Matrix + inputs + traced workspace [MiB]"
    )
    plot_metric(axes[1], rows, "workspace_mib", "Peak traced workspace [MiB]")
    base = sorted((r for r in rows if r["solver"] == "GPCG"), key=lambda r: r["ndofs"])
    axes[0].plot(
        [r["ndofs"] for r in base],
        [r["sc_mib"] for r in base],
        "--",
        color="0.4",
        label=r"Stored $S_c$ alone",
    )
    axes[0].legend()
    fig.suptitle(
        "Contact solve memory: Python/NumPy allocations; excludes FEM factorization"
    )
    fig.savefig(OUT / "memory.png", dpi=200)
    plt.close(fig)


def test3(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    plot_metric(
        axes[0],
        rows,
        "relative_error",
        r"Relative force error $\|z-z_{ref}\|_2/\|z_{ref}\|_2$",
    )
    plot_metric(axes[1], rows, "residual", r"$\|\min(x,Ax+b)\|_\infty$")
    for ax in axes:
        ax.set_yscale("symlog", linthresh=1e-16)
        ax.set_ylim(bottom=0.0)
    axes[1].axhline(TOL, linestyle="--", color="0.4", label=f"Tolerance = {TOL:g}")
    axes[1].legend()
    fig.suptitle(
        f"Algebraic contact accuracy; reference: GPCG with tolerance {REFERENCE_TOL:g}"
    )
    fig.savefig(OUT / "accuracy.png", dpi=200)
    plt.close(fig)


def benchmark():
    if REPEATS < 1 or not 0 < REFERENCE_TOL < TOL:
        raise ValueError("Require REPEATS >= 1 and 0 < REFERENCE_TOL < TOL.")
    if (
        min(LENGTH, HEIGHT, E, RADIUS, INDENTATION, TOL, LVPP_ALPHA) <= 0
        or not -1 < NU < 0.5
        or LVPP_GROWTH < 1
    ):
        raise ValueError("Invalid geometry, material or solver parameters.")
    rows = []
    for nx, ny, nz in sorted(set(MESHES)):
        if min(nx, ny) < 2 or nz < 1:
            raise ValueError("Require nx, ny >= 2 and nz >= 1.")
        print(f"\nSampling one Sc for mesh {nx} x {ny} x {nz}", flush=True)
        Sc, q, setup = sample_sc(nx, ny, nz, LENGTH, HEIGHT, E, NU, RADIUS, INDENTATION)
        if q.min() >= 0:
            raise ValueError(
                "No penetrating contact node; refine or increase indentation."
            )
        print(
            f"Mesh DOFs={setup['ndofs']}, Nc={setup['nc']}, "
            f"sampling={setup['sampling_s']:.3f}s",
            flush=True,
        )
        results = solve_case(Sc, q)
        for name, result in results.items():
            rows.append({"mesh": (nx, ny, nz), **setup, "solver": name, **result})
            print(
                f"{name:5s}: time={result['solve_s']:.4f}s, "
                f"memory={result['solve_memory_mib']:.3f}MiB, "
                f"workspace={result['workspace_mib']:.3f}MiB, "
                f"error={result['relative_error']:.3e}, "
                f"residual={result['residual']:.3e}, "
                f"matvecs={result['matvecs']}",
                flush=True,
            )
        del Sc, q
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    results = benchmark()
    test1(results)
    test2(results)
    test3(results)
    print(f"\nSaved performance.png, memory.png and accuracy.png in {OUT}")
