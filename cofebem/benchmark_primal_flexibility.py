import os

THREAD_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
for _key in THREAD_KEYS:
    os.environ.setdefault(_key, "1")

import argparse
import csv
import faulthandler
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

MESHES = (4, 8, 12, 24, 32, 48)
TOL = 1e-8
MAX_ITER = 100000
E = 1e9
NU = 0.3
DELTA = 0.05
DEBUG_NATIVE = True
CENTERS = {"centered": (0.50, 0.50), "offcenter": (0.65, 0.40)}
CASE_LABELS = {
    "centered": "centered indenter at (0.50, 0.50)",
    "offcenter": "off-center indenter at (0.65, 0.40)",
}
METHODS = ("primal", "flexibility")
LABELS = {"primal": "Primal", "flexibility": "Flexibility"}
OUT = Path(__file__).resolve().parent / "results" / "primal_contact"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
STYLE = {
    "primal": dict(color=BLUE, marker="o", linestyle="-"),
    "flexibility": dict(color=ORANGE, marker="s", linestyle="--"),
    "factorization": dict(color=AQUA, marker="^", linestyle=":"),
    "displacement": dict(color=VIOLET, marker="D", linestyle="-"),
    "force": dict(color=AQUA, marker="v", linestyle="--"),
}


def stage(message):
    print("  " + message, flush=True)


def configure_diagnostics():
    stage("importing PETSc")
    from petsc4py import PETSc

    if DEBUG_NATIVE:
        PETSc.Sys.popSignalHandler()
        faulthandler.enable(all_threads=True)
    stage("importing DOLFINx")
    import dolfinx

    versions = {
        "dolfinx": dolfinx.__version__,
        "petsc": ".".join(map(str, PETSc.Sys.getVersion())),
        "numpy": np.__version__,
    }
    print(
        f"DOLFINx {versions['dolfinx']}; PETSc {versions['petsc']}; "
        f"NumPy {versions['numpy']}",
        flush=True,
    )
    return versions


def proc_status_mib(key):
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    if key == "VmHWM":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return None


def elasticity_form(V):
    from dolfinx.fem import form
    from ufl import TrialFunction, TestFunction, Identity, sym, grad, tr, inner, dx

    u, v = TrialFunction(V), TestFunction(V)
    mu = E / (2 * (1 + NU))
    lam = E * NU / ((1 + NU) * (1 - 2 * NU))
    sigma = lam * tr(sym(grad(u))) * Identity(3) + 2 * mu * sym(grad(u))
    return form(inner(sigma, sym(grad(v))) / E * dx)


def box_problem(n, center):
    from mpi4py import MPI
    from petsc4py import PETSc
    from dolfinx.mesh import create_box, locate_entities_boundary, CellType
    from dolfinx.fem import functionspace, dirichletbc, locate_dofs_topological
    from dolfinx.fem.petsc import assemble_matrix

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

    bc_value = np.zeros(3, dtype=PETSc.ScalarType)
    bc = dirichletbc(bc_value, fixed, V)
    stage("compiling elasticity form")
    a = elasticity_form(V)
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

    xy = xyz[:, :2] - np.asarray(center, dtype=float)
    q = (np.sum(xy * xy, axis=1) / 4 - DELTA) / DELTA
    fem_owners = (mesh, V, bc_value, bc, a)
    return A, cdofs, q, fem_owners


class Stiffness:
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
        t0 = perf_counter()
        self.ksp.setUp()
        self.factorization_s = perf_counter() - t0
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
    x = np.array(x0, dtype=float, copy=True)
    idx = np.asarray(indices, dtype=int)
    upper = np.asarray(upper, dtype=float)
    if np.any(x[idx] > upper + 1e-12):
        raise ValueError("Initial point must be feasible")
    g = matvec(x) - b
    n_mv = 1
    previous_free = None
    previous_active = None
    d = None
    old_rr = None
    restarts = 0
    active_set_changes = 0
    cg_iterations = 0
    residual = np.inf

    def report(converged):
        return {
            "converged": converged,
            "iterations": cg_iterations,
            "active_set_changes": active_set_changes,
            "matvecs": n_mv,
            "restarts": restarts,
            "residual": residual,
        }

    for it in range(max_iter + 1):
        at_bound = x[idx] >= upper - 1e-13
        active = at_bound & (g[idx] < 0)
        if previous_active is not None and not np.array_equal(active, previous_active):
            active_set_changes += 1
        previous_active = active.copy()
        free = np.ones(x.size, dtype=bool)
        free[idx[active]] = False
        r = np.where(free, -g, 0.0)
        rr = float(r @ r)
        residual = np.sqrt(rr) / force_scale
        if residual <= tol:
            return x, report(True)
        if it == max_iter:
            break
        restart = previous_free is None or not np.array_equal(free, previous_free)
        if restart:
            d = r.copy()
            restarts += 1
        else:
            d = r + (rr / old_rr) * d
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
        cg_iterations += 1
        if blocked:
            near = (upper - x[idx] <= 1e-12) & (d[idx] > 0)
            x[idx[near]] = upper[near]
        if blocked or (it + 1) % 50 == 0:
            g = matvec(x) - b
            n_mv += 1
        else:
            g += alpha * Ad
        previous_free = None if blocked else free
        old_rr = rr
    return x, report(False)


def dual_contact_cg(matvec, q, tol=1e-8, max_iter=100000):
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


def metrics(A, y, p, q, cdofs, F):
    gap = q - y[cdofs]
    eq = A @ y
    eq[cdofs] += F * p
    return {
        "equilibrium_over_force_scale": float(np.linalg.norm(eq) / F),
        "min_gap_over_delta": float(np.min(gap)),
        "min_force_over_force_scale": float(np.min(p)),
        "complementarity_norm": float(np.linalg.norm(gap * p)),
        "total_reaction_N": float(E * DELTA * F * np.sum(p)),
    }


def run_name(case, n, method):
    return f"{case}_n{n:02d}_{method}"


def export_vtk(V, cdofs, displacement, force_N, path):
    from dolfinx.fem import Function
    from dolfinx.io import VTKFile

    W, parent = V.sub(2).collapse()
    u = Function(V, name="displacement_m")
    u.x.array[:] = DELTA * displacement
    full = np.zeros(u.x.array.size)
    full[cdofs] = force_N
    fn = Function(W, name="contact_force_N")
    fn.x.array[:] = full[np.asarray(parent)]
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with VTKFile(V.mesh.comm, str(path), "w") as vtk:
            vtk.write_function([u, fn])
        return [str(path)]
    except RuntimeError:
        paths = []
        for suffix, field in (("displacement", u), ("force", fn)):
            split = path.with_name(f"{path.stem}_{suffix}.pvd")
            with VTKFile(V.mesh.comm, str(split), "w") as vtk:
                vtk.write_function(field)
            paths.append(str(split))
        return paths


def warm_form_cache():
    for center in CENTERS.values():
        warm = box_problem(1, center)
        warm[0].destroy()
        del warm


def run_method(method, case, n, out, tol=TOL, max_iter=MAX_ITER):
    versions = configure_diagnostics()
    center = CENTERS[case]
    name = run_name(case, n, method)
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stage("warming form cache")
    warm_form_cache()
    baseline_rss = proc_status_mib("VmRSS")
    F = 1 / n**2
    matrix, fem_owners, A, S = None, None, None, None
    try:
        print(f"{name}: timed solve", flush=True)
        t_start = perf_counter()
        matrix, cdofs, q, fem_owners = box_problem(n, center)
        t_assembled = perf_counter()
        nd, nc = matrix.getSize()[0], len(cdofs)
        if method == "primal":
            A = Stiffness(matrix)
            y0 = np.zeros(nd)
            y0[cdofs] = np.minimum(q, 0)
            t_setup = perf_counter()
            stage("starting primal constrained CG")
            y, ascg = upper_bound_cg(
                lambda x: A @ x,
                np.zeros(nd),
                cdofs,
                q,
                y0,
                force_scale=F,
                tol=tol,
                max_iter=max_iter,
            )
            t_ascg = perf_counter()
            grad = A @ y
            pp = np.maximum(-grad[cdofs] / F, 0)
            t_end = perf_counter()
            factorization_s = None
            displacement, force = y, pp
        else:
            S = Flexibility(matrix, cdofs, F)
            t_setup = perf_counter()
            stage("starting flexibility constrained CG")
            p, ascg = dual_contact_cg(lambda x: S @ x, q, tol, max_iter)
            t_ascg = perf_counter()
            stage("recovering flexibility displacement")
            yd = S.recover(p)
            t_end = perf_counter()
            factorization_s = S.factorization_s
            displacement, force = yd, p
        peak_rss = proc_status_mib("VmHWM")
        stage(
            f"ASCG {'converged' if ascg['converged'] else 'did NOT converge'} after "
            f"{ascg['iterations']} CG iterations; peak RSS {peak_rss:.1f} MiB"
        )

        stage("validating solution")
        if A is None:
            A = Stiffness(matrix)
        kkt = metrics(A, displacement, force, q, cdofs, F)
        V = fem_owners[1]
        solution = runs / f"{name}.npz"
        np.savez(
            solution,
            displacement=displacement,
            force=force,
            cdofs=cdofs,
            coordinates=V.tabulate_dof_coordinates(),
        )
        stage("exporting VTK")
        vtk = export_vtk(
            V,
            cdofs,
            displacement,
            E * DELTA * F * force,
            out / "vtk" / case / f"{name}.pvd",
        )
        timings = {
            "end_to_end_s": t_end - t_start,
            "assembly_s": t_assembled - t_start,
            "setup_s": t_setup - t_assembled,
            "factorization_s": factorization_s,
            "ascg_s": t_ascg - t_setup,
            "recovery_s": t_end - t_ascg,
        }
        result = {
            "case": case,
            "center": list(center),
            "n": n,
            "method": method,
            "status": "ok" if ascg["converged"] else "not_converged",
            "nd": nd,
            "nc": nc,
            **timings,
            "peak_rss_mib": peak_rss,
            "baseline_rss_mib": baseline_rss,
            "ascg": ascg,
            "kkt": kkt,
            "total_reaction_N": kkt["total_reaction_N"],
            "solution": str(solution),
            "vtk": vtk,
            "threads": {key: os.environ.get(key) for key in THREAD_KEYS},
            "versions": versions,
        }
        target = runs / f"{name}.json"
        target.with_suffix(".tmp").write_text(json.dumps(result, indent=2))
        target.with_suffix(".tmp").replace(target)
        print(json.dumps(result, indent=2), flush=True)
        return result
    finally:
        stage("destroying PETSc solver and work vectors")
        if S is not None:
            S.destroy()
        if A is not None:
            A.destroy()
        if matrix is not None:
            matrix.destroy()
        del fem_owners
        stage("cleanup complete")


def launch(arguments, log, timeout=None):
    command = [sys.executable, os.path.realpath(__file__), *arguments]
    env = os.environ.copy()
    for key in THREAD_KEYS:
        env[key] = os.environ[key]
    with open(log, "w") as fh:
        try:
            proc = subprocess.run(
                command, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout
            )
            return proc.returncode
        except subprocess.TimeoutExpired:
            return None


def relative_error(a, ref):
    numerator = float(np.linalg.norm(a - ref))
    denominator = float(np.linalg.norm(ref))
    if denominator == 0.0:
        return (0.0 if numerator == 0.0 else None), numerator, True
    return numerator / denominator, numerator, False


def compare(primal, flexibility):
    record = {
        "case": primal["case"],
        "n": primal["n"],
        "nd": primal.get("nd"),
        "nc": primal.get("nc"),
        "valid": primal["status"] == "ok" and flexibility["status"] == "ok",
    }
    if not record["valid"]:
        return record
    ref = np.load(primal["solution"])
    alt = np.load(flexibility["solution"])
    same_order = np.array_equal(ref["cdofs"], alt["cdofs"]) and np.allclose(
        ref["coordinates"], alt["coordinates"], rtol=0, atol=1e-12
    )
    record["dof_order_match"] = bool(same_order)
    if not same_order:
        record["valid"] = False
        return record
    y, pp = ref["displacement"], ref["force"]
    yd, p = alt["displacement"], alt["force"]
    disp, disp_abs, disp_zero = relative_error(yd, y)
    force, force_abs, force_zero = relative_error(p, pp)
    record.update(
        {
            "relative_displacement_error": disp,
            "absolute_displacement_error": disp_abs,
            "zero_reference_displacement_norm": disp_zero,
            "relative_contact_force_error": force,
            "absolute_contact_force_error": force_abs,
            "zero_reference_contact_force_norm": force_zero,
            "reaction_difference_N": flexibility["total_reaction_N"]
            - primal["total_reaction_N"],
        }
    )
    return record


def benchmark(
    meshes=MESHES,
    cases=tuple(CENTERS),
    tol=TOL,
    max_iter=MAX_ITER,
    out=OUT,
    timeout=None,
):
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    common = ["--out", str(out), "--tol", repr(tol), "--max-iter", str(max_iter)]
    print("warming the shared form cache", flush=True)
    if launch(["--warm", *common], runs / "warm.log") != 0:
        raise RuntimeError(f"Form-cache warm-up failed; see {runs / 'warm.log'}")
    results = []
    for case in cases:
        for n in meshes:
            for method in METHODS:
                name = run_name(case, n, method)
                target = runs / f"{name}.json"
                target.unlink(missing_ok=True)
                log = runs / f"{name}.log"
                print(f"{name}: running in a fresh process", flush=True)
                code = launch(
                    ["--worker", method, "--case", case, "--n", str(n), *common],
                    log,
                    timeout,
                )
                if code == 0 and target.exists():
                    result = json.loads(target.read_text())
                else:
                    result = {
                        "case": case,
                        "center": list(CENTERS[case]),
                        "n": n,
                        "method": method,
                        "status": "timeout" if code is None else "crashed",
                        "nd": 3 * (n + 1) ** 3,
                        "nc": (n + 1) ** 2,
                    }
                result["returncode"] = code
                result["log"] = str(log)
                results.append(result)
                if result["status"] == "ok":
                    print(
                        f"  ok: {result['end_to_end_s']:.3f} s end-to-end, "
                        f"{result['ascg']['iterations']} CG iterations, "
                        f"{result['ascg']['active_set_changes']} active-set changes, "
                        f"{result['peak_rss_mib']:.0f} MiB, "
                        f"reaction {result['total_reaction_N']:.6e} N",
                        flush=True,
                    )
                else:
                    print(f"  FAILED ({result['status']}); see {log}", flush=True)
    comparisons = []
    for case in cases:
        for n in meshes:
            pair = {
                r["method"]: r for r in results if r["case"] == case and r["n"] == n
            }
            comparisons.append(compare(pair["primal"], pair["flexibility"]))
    data = {
        "parameters": {
            "meshes": list(meshes),
            "cases": {case: list(CENTERS[case]) for case in cases},
            "tol": tol,
            "max_iter": max_iter,
            "E": E,
            "nu": NU,
            "delta": DELTA,
            "threads": {key: os.environ.get(key) for key in THREAD_KEYS},
        },
        "runs": results,
        "comparisons": comparisons,
    }
    (out / "benchmark_results.json").write_text(json.dumps(data, indent=2))
    return data


def compact(value):
    if value < 1000:
        return f"{value}"
    if value < 10000:
        return f"{value / 1000:.1f}k"
    return f"{value / 1000:.0f}k"


def figure_specs(data, case):
    ok = {
        method: sorted(
            (
                r
                for r in data["runs"]
                if r["case"] == case and r["method"] == method and r["status"] == "ok"
            ),
            key=lambda r: r["nd"],
        )
        for method in METHODS
    }
    valid = sorted(
        (c for c in data["comparisons"] if c["case"] == case and c["valid"]),
        key=lambda c: c["nd"],
    )

    def points(rows, getter):
        return [(r["nd"], r["nc"], getter(r)) for r in rows if getter(r) is not None]

    def series(key, label, style, rows, getter):
        return {
            "key": key,
            "label": label,
            "style": STYLE[style],
            "points": points(rows, getter),
        }

    def method_series(suffix, getter):
        return [series(f"{m}_{suffix}", LABELS[m], m, ok[m], getter) for m in METHODS]

    return {
        "1_end_to_end_time": {
            "title": "End-to-end wall time",
            "panels": [
                {
                    "ylabel": "End-to-end wall time (s)",
                    "yscale": "log",
                    "series": method_series(
                        "end_to_end_s", lambda r: r["end_to_end_s"]
                    ),
                }
            ],
        },
        "2_solver_time_breakdown": {
            "title": "Solver time breakdown",
            "panels": [
                {
                    "ylabel": "Time (s)",
                    "yscale": "log",
                    "series": [
                        series(
                            "primal_ascg_s",
                            "Primal ASCG",
                            "primal",
                            ok["primal"],
                            lambda r: r["ascg_s"],
                        ),
                        series(
                            "flexibility_factorization_s",
                            "Flexibility MUMPS factorization",
                            "factorization",
                            ok["flexibility"],
                            lambda r: r["factorization_s"],
                        ),
                        series(
                            "flexibility_ascg_s",
                            "Flexibility ASCG",
                            "flexibility",
                            ok["flexibility"],
                            lambda r: r["ascg_s"],
                        ),
                    ],
                }
            ],
        },
        "3_ascg_work": {
            "title": "ASCG work",
            "panels": [
                {
                    "ylabel": "Active-set changes",
                    "yscale": "symlog",
                    "series": method_series(
                        "active_set_changes", lambda r: r["ascg"]["active_set_changes"]
                    ),
                },
                {
                    "ylabel": "Total CG iterations",
                    "yscale": "log",
                    "series": method_series(
                        "cg_iterations", lambda r: r["ascg"]["iterations"]
                    ),
                },
            ],
        },
        "4_peak_memory": {
            "title": "Peak memory",
            "panels": [
                {
                    "ylabel": "Peak RSS (MiB)",
                    "yscale": "log",
                    "series": method_series(
                        "peak_rss_mib", lambda r: r["peak_rss_mib"]
                    ),
                }
            ],
        },
        "5_accuracy": {
            "title": "Flexibility accuracy relative to Primal",
            "panels": [
                {
                    "ylabel": "Relative error",
                    "yscale": "log",
                    "series": [
                        series(
                            "relative_displacement_error",
                            r"Displacement, full cube: $\|y_d-y\|/\|y\|$",
                            "displacement",
                            valid,
                            lambda c: c["relative_displacement_error"],
                        ),
                        series(
                            "relative_contact_force_error",
                            r"Contact force, candidate surface: $\|p-p_p\|/\|p_p\|$",
                            "force",
                            valid,
                            lambda c: c["relative_contact_force_error"],
                        ),
                    ],
                }
            ],
        },
    }


def plottable(points, scale):
    return [
        (nd, nc, v)
        for nd, nc, v in points
        if np.isfinite(v) and (v > 0 or scale != "log")
    ]


def axis_limits(values, scale):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    if scale == "symlog":
        return 0.0, max(values.max() * 1.6, 2.0)
    return values.min() / 1.6, values.max() * 1.6


def write_figure_csv(path, data, case, spec):
    rows = sorted(
        {(r["n"], r["nd"], r["nc"]) for r in data["runs"] if r["case"] == case}
    )
    status = {
        (r["n"], r["method"]): r["status"] for r in data["runs"] if r["case"] == case
    }
    columns = [s for panel in spec["panels"] for s in panel["series"]]
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["n", "nd", "nc", "primal_status", "flexibility_status"]
            + [s["key"] for s in columns]
        )
        for n, nd, nc in rows:
            values = []
            for s in columns:
                match = [v for x, _, v in s["points"] if x == nd]
                values.append(repr(float(match[0])) if match else "")
            writer.writerow(
                [n, nd, nc, status.get((n, "primal")), status.get((n, "flexibility"))]
                + values
            )


def plot_results(data, out=OUT):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D

    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    cases = [case for case in CENTERS if any(r["case"] == case for r in data["runs"])]
    specs = {case: figure_specs(data, case) for case in cases}
    saved = []
    for kind in specs[cases[0]]:
        n_panels = len(specs[cases[0]][kind]["panels"])
        all_nd = sorted(
            {
                nd
                for case in cases
                for panel in specs[case][kind]["panels"]
                for s in panel["series"]
                for nd, _, _ in plottable(s["points"], panel["yscale"])
            }
        )
        limits = []
        for j in range(n_panels):
            scale = specs[cases[0]][kind]["panels"][j]["yscale"]
            values = [
                v
                for case in cases
                for s in specs[case][kind]["panels"][j]["series"]
                for _, _, v in plottable(s["points"], scale)
            ]
            limits.append(axis_limits(values, scale))
        for case in cases:
            spec = specs[case][kind]
            fig, axes = plt.subplots(
                1,
                n_panels,
                figsize=(6.6 if n_panels == 1 else 11.0, 5.0),
                layout="constrained",
                squeeze=False,
            )
            mapping = {}
            for j, (ax, panel) in enumerate(zip(axes[0], spec["panels"])):
                for s in panel["series"]:
                    pts = plottable(s["points"], panel["yscale"])
                    mapping.update({nd: nc for nd, nc, _ in pts})
                    ax.plot(
                        [nd for nd, _, _ in pts],
                        [v for _, _, v in pts],
                        label=s["label"],
                        linewidth=2,
                        markersize=6,
                        **s["style"],
                    )
                ax.set_xscale("log")
                if panel["yscale"] == "symlog":
                    ax.set_yscale("symlog", linthresh=1.0)
                else:
                    ax.set_yscale(panel["yscale"])
                if all_nd:
                    ax.set_xlim(all_nd[0] / 1.5, all_nd[-1] * 1.5)
                    ax.set_xticks(all_nd, [compact(nd) for nd in all_nd])
                    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                if limits[j] is not None:
                    ax.set_ylim(*limits[j])
                ax.set_xlabel(r"Total displacement DOFs $n_d$")
                ax.set_ylabel(panel["ylabel"])
                ax.grid(alpha=0.25, which="major")
                ax.grid(alpha=0.08, which="minor", axis="y")
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                if j == 0:
                    ax.legend(frameon=False, loc="best")
            blank = Line2D([], [], linestyle="none")
            entries = sorted(mapping.items())
            if entries:
                fig.legend(
                    [blank] * len(entries),
                    [f"{nd:,} → {nc:,}" for nd, nc in entries],
                    title=r"$n_d$ → $N_c$",
                    loc="outside lower center",
                    ncol=min(len(entries), 3),
                    handlelength=0,
                    handletextpad=0,
                    columnspacing=1.5,
                    frameon=True,
                    framealpha=0.9,
                    edgecolor="0.85",
                    fontsize="small",
                    title_fontsize="small",
                )
            fig.suptitle(f"{spec['title']}: {CASE_LABELS[case]}")
            stem = figures / f"{case}_{kind}"
            fig.savefig(stem.with_suffix(".png"), dpi=200)
            fig.savefig(stem.with_suffix(".pdf"))
            plt.close(fig)
            write_figure_csv(stem.with_suffix(".csv"), data, case, spec)
            saved.append(str(stem.with_suffix(".png")))
    return saved


def print_summary(data):
    header = (
        f"{'case':10s} {'n':>3s} {'method':12s} {'status':14s} {'nd':>8s} {'nc':>6s} "
        f"{'e2e s':>9s} {'ascg s':>9s} {'fact s':>8s} {'CG it':>7s} {'AS chg':>6s} "
        f"{'RSS MiB':>8s} {'reaction N':>12s}"
    )
    print(header)
    for r in data["runs"]:
        if r["status"] in ("ok", "not_converged"):
            fact = r["factorization_s"]
            print(
                f"{r['case']:10s} {r['n']:3d} {r['method']:12s} {r['status']:14s} "
                f"{r['nd']:8d} {r['nc']:6d} {r['end_to_end_s']:9.3f} {r['ascg_s']:9.3f} "
                f"{'' if fact is None else f'{fact:.3f}':>8s} {r['ascg']['iterations']:7d} "
                f"{r['ascg']['active_set_changes']:6d} {r['peak_rss_mib']:8.1f} "
                f"{r['total_reaction_N']:12.5e}"
            )
        else:
            print(f"{r['case']:10s} {r['n']:3d} {r['method']:12s} {r['status']:14s}")
    for c in data["comparisons"]:
        if c["valid"]:
            print(
                f"{c['case']:10s} {c['n']:3d} rel. displacement error "
                f"{c['relative_displacement_error']:.3e}, rel. contact-force error "
                f"{c['relative_contact_force_error']:.3e}"
            )
        else:
            print(f"{c['case']:10s} {c['n']:3d} comparison omitted (failed run)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meshes", type=int, nargs="+", default=list(MESHES))
    parser.add_argument(
        "--cases", nargs="+", choices=list(CENTERS), default=list(CENTERS)
    )
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--max-iter", type=int, default=MAX_ITER)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--worker", choices=METHODS)
    parser.add_argument("--case", choices=list(CENTERS))
    parser.add_argument("--n", type=int)
    parser.add_argument("--warm", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.warm:
        configure_diagnostics()
        warm_form_cache()
        return
    if args.worker:
        run_method(args.worker, args.case, args.n, out, args.tol, args.max_iter)
        return
    if args.plot_only:
        data = json.loads((out / "benchmark_results.json").read_text())
    else:
        data = benchmark(
            args.meshes, tuple(args.cases), args.tol, args.max_iter, out, args.timeout
        )
    print_summary(data)
    for path in plot_results(data, out):
        print(f"saved {path}", flush=True)
    print(f"results in {out}", flush=True)


if __name__ == "__main__":
    main()
