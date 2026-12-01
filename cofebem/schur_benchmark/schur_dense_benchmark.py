import os

THREADS = 1
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = str(THREADS)

import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
import warnings

import numpy as np

# Place beside fem.py, petsc_schur.py, measure.py, hss_kc.py and strumpack_hss.
# Serial; total time ends at the contact solution (no full-volume recovery).
# Disk exchange, process startup and reference validation are outside timers.
MESHES = (20, 30, 40, 50)
LENGTH, E, NU = 1.0, 1e9, 0.3
RADIUS, INDENTATION = 2.0, 0.01
TOL, MAX_ITER = 1e-8, 10000
HSS_TOL, HSS_ATOL = 1e-6, 0.0
HSS_LEAF, HSS_MAX_RANK = 128, 2048
OUT = Path("plots_schur")
REUSE_RESULTS = (
    True  # Set False after rebuilding native libraries or changing hardware.
)
X_AXIS = "ndofs"  # "nc" for normal contact DOFs; Kc has 3*nc rows.

METHODS = ("Dense Kc + LU", "Dense Kc -> HSS + ULV")
COLORS = ("#2166ac", "#d6604d")
_RESULTS = {}


class DenseKc:
    def __init__(self, a, measure):
        from scipy.linalg import LinAlgWarning, lu_factor

        def factor():
            with warnings.catch_warnings():
                warnings.simplefilter("error", LinAlgWarning)
                return lu_factor(
                    np.asfortranarray(a), overwrite_a=True, check_finite=False
                )

        self.factors = measure("kc_factor_s", factor)
        self.stats = {
            "kc_solver": "LAPACK LU",
            "lu_mib": sum(x.nbytes for x in self.factors) / 2**20,
        }

    def solve(self, rhs):
        from scipy.linalg import lu_solve

        return lu_solve(self.factors, rhs, check_finite=False)

    def close(self):
        self.factors = None


class Sc:
    def __init__(self, solver, normals, scale, comm):
        self.solver, self.normals = solver, normals
        self.scale, self.comm = scale, comm
        self.nc_loc = len(normals)

    def __matmul__(self, force):
        # Sc_nn = N Kc^{-1} N^T; only linear solves, never an explicit inverse.
        rhs = np.ascontiguousarray(force[:, None] * self.normals).ravel()
        displacement = self.solver.solve(rhs).reshape(self.normals.shape)
        return self.scale * np.sum(displacement * self.normals, axis=1)


def load_dependencies():
    import fem as F

    F.load_fem()
    if F.MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Run this benchmark with plain Python: serial only.")
    if np.dtype(F.PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError("Real double-precision PETSc is required.")
    if not F.PETSc.Sys.hasExternalPackage("mumps"):
        raise RuntimeError("PETSc must include MUMPS for dense Schur extraction.")
    return F


def build_kc(n, folder, cfg):
    F = load_dependencies()
    from measure import Measure, kd_order, memory
    from petsc_schur import set_schur_indices, copy_schur

    folder = Path(folder)
    comm, PETSc = F.MPI.COMM_WORLD, F.PETSc
    measure = Measure(comm)
    L = cfg["length"]
    start = perf_counter()
    mesh = measure(
        "mesh_s",
        lambda: F.create_box(
            comm, [np.zeros(3), np.full(3, L)], [n, n, n], F.CellType.tetrahedron
        ),
    )

    def bottom(x):
        return np.isclose(x[2], 0.0, rtol=0.0, atol=1e-10 * L)

    def top(x):
        return np.isclose(x[2], L, rtol=0.0, atol=1e-10 * L)

    def no_traction(x):
        return np.zeros(x.shape[1], dtype=bool)

    options = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "mat_mumps_icntl_35": 0,
        "mat_mumps_icntl_10": 0,
    }
    problem, mt, _, _, _ = measure(
        "forms_s",
        lambda: F.problem_setup(
            mesh,
            ("Lagrange", 1),
            {"E": cfg["E"], "nu": cfg["nu"]},
            bottom,
            no_traction,
            top,
            petsc_options=options,
        ),
    )
    V, K, ksp = problem.u.function_space, problem.A, problem.solver
    dofs, normals = measure("normals_s", lambda: F.boundary_normals(problem, mt, 2))
    if V.dofmap.index_map_bs != 3 or len(dofs) != (n + 1) ** 2:
        raise RuntimeError("Expected a vector P1 cube with (n+1)^2 contact nodes.")
    coordinates = V.tabulate_dof_coordinates()[dofs, :3].copy()
    nodes = V.dofmap.index_map.local_to_global(dofs.astype(np.int32))
    contact = (3 * nodes[:, None] + np.arange(3)).ravel().astype(PETSc.IntType)

    def assemble():
        K.zeroEntries()
        F.assemble_matrix(K, problem.a, bcs=problem.bcs)
        K.assemble()

    measure("assembly_s", assemble)

    def factor():
        ksp.setOperators(K)
        ksp.setErrorIfNotConverged(True)
        pc = ksp.getPC()
        pc.setFactorSetUpSolverType()
        factor_matrix = pc.getFactorMatrix()
        factor_matrix.setMumpsIcntl(35, 0)
        factor_matrix.setMumpsIcntl(10, 0)
        set_schur_indices(factor_matrix, contact, comm)
        ksp.setUp()

    measure("schur_build_s", factor)
    a = measure(
        "schur_copy_s",
        lambda: copy_schur(ksp.getPC().getFactorMatrix(), len(contact), comm),
    )
    if not np.all(np.isfinite(a)):
        raise RuntimeError("Nonfinite entries in the dense Schur complement.")
    order = kd_order(coordinates)
    perm = (3 * order[:, None] + np.arange(3)).ravel()
    xy = coordinates[:, :2] - L / 2
    gap_scale = cfg["indentation"]
    q = (np.sum(xy * xy, axis=1) / (2 * cfg["radius"]) - gap_scale) / gap_scale
    force_scale = cfg["E"] * L * gap_scale / n**2
    built = {
        "n": n,
        "ndofs": K.getSize()[0],
        "nc": len(dofs),
        "kc_size": len(contact),
        "dense_kc_gib": a.nbytes / 2**30,
        "build_s": perf_counter() - start,
        "build_peak_gib": memory()["peak_mib"] / 1024,
        "build_times": measure.times,
    }
    # One common dense Kc per mesh; temporary disk exchange is outside timers.
    np.save(folder / "kc.npy", a)
    np.savez(
        folder / "contact.npz",
        normals=normals,
        perm=perm,
        q=q,
        force_scale=force_scale,
        gap_scale=gap_scale,
    )
    (folder / "build.json").write_text(json.dumps(built))
    print(
        f"  Kc: {len(contact)} x {len(contact)}, {a.nbytes / 2**30:.3f} GiB, "
        f"FEM + Schur: {built['build_s']:.3f}s",
        flush=True,
    )
    ksp.reset()  # LinearProblem owns and destroys its PETSc objects.


def run_case(method, folder, cfg):
    F = load_dependencies()
    from measure import Measure, memory
    from scipy.linalg import lu_factor, lu_solve

    if method == METHODS[1]:
        from hss_kc import HssKc
        import strumpack_hss

    folder = Path(folder)
    comm = F.MPI.COMM_WORLD
    built = json.loads((folder / "build.json").read_text())
    with np.load(folder / "contact.npz") as data:
        normals, perm, q = data["normals"], data["perm"], data["q"]
        force_scale, gap_scale = float(data["force_scale"]), float(data["gap_scale"])
    a = np.load(folder / "kc.npy")
    measure = Measure(comm)
    start = perf_counter()
    solver = None
    try:
        if method == METHODS[0]:
            solver = DenseKc(a, measure)
        else:
            args = SimpleNamespace(
                hss_tol=cfg["hss_tol"],
                hss_atol=cfg["hss_atol"],
                hss_leaf=cfg["hss_leaf"],
                hss_max_rank=cfg["hss_max_rank"],
            )
            solver = HssKc(a, None, perm, comm, measure, args)
        del a
        gc.collect()
        M = Sc(solver, normals, force_scale / gap_scale, comm)
        setup_s = perf_counter() - start
        z, _, info = measure(
            "contact_s", lambda: F.gpcg(M, q, tol=cfg["tol"], max_iter=cfg["max_iter"])
        )
        case_s = perf_counter() - start
        case_peak = memory()["peak_mib"] / 1024
        solve_rss = memory()["rss_mib"]
        profile = info.pop("local_times")
        action_s = (profile["matvec_cg_s"] + profile["matvec_other_s"]) / info[
            "matvec_count"
        ]

        # Reference refinement and error checks do not enter time or peak RSS.
        if method == METHODS[0]:
            z_ref, _, checked = F.gpcg(
                M, q, tol=cfg["tol"] / 100, max_iter=cfg["max_iter"], z0=z.copy()
            )
            if not checked["converged"]:
                raise RuntimeError("The tighter dense-LU reference did not converge.")
            np.savez(
                folder / "reference.npz",
                force=force_scale * z_ref,
                dense_force=force_scale * z,
            )
        with np.load(folder / "reference.npz") as reference:
            f_ref = reference["force"]
            denominator = np.linalg.norm(f_ref)
            if denominator == 0 or not np.isfinite(denominator):
                raise RuntimeError("The reference has zero or invalid contact force.")
            error = float(np.linalg.norm(force_scale * z - f_ref) / denominator)
            dense_error = float(
                np.linalg.norm(force_scale * z - reference["dense_force"])
                / max(np.linalg.norm(reference["dense_force"]), np.finfo(float).tiny)
            )
        if not np.all(np.isfinite(z)) or not np.isfinite(error):
            raise RuntimeError(f"{method} produced nonfinite contact results.")
        # The build and case run in separate processes, so their peaks are NOT added.
        row = dict(
            built,
            method=method,
            time=built["build_s"] + case_s,
            setup_s=setup_s,
            contact_s=measure.times["contact_s"],
            factor_s=measure.times["kc_factor_s"],
            compress_s=measure.times.get("hss_compress_s", 0.0),
            action_s=action_s,
            case_peak_gib=case_peak,
            memory=max(built["build_peak_gib"], case_peak),
            solve_rss_gib=None if solve_rss is None else solve_rss / 1024,
            error=error,
            error_vs_dense=dense_error,
            iterations=info["cg_iterations"],
            matvecs=info["matvec_count"],
            converged=info["converged"],
            residual=info["rel_residual"],
            numerical_breakdown=info["numerical_breakdown"],
            solver_stats=solver.stats,
        )
        status = "converged" if row["converged"] else "NOT CONVERGED"
        print(
            f"  {method}: total={row['time']:.3f}s, contact={row['contact_s']:.3f}s, "
            f"Sc={1e3 * action_s:.3f}ms, peak={row['memory']:.3f} GiB, "
            f"error={error:.3e}, CG={row['iterations']}, "
            f"Sc calls={row['matvecs']}, {status}",
            flush=True,
        )
        if solver.stats.get("hss_rank_cap_reached", False):
            print(
                "  HSS reached HSS_MAX_RANK; inspect accuracy or increase the cap.",
                flush=True,
            )
        index = METHODS.index(method)
        (folder / f"result_{index}.json").write_text(json.dumps(row, allow_nan=False))
    finally:
        if solver is not None:
            solver.close()


def launch(task, folder, cfg, **values):
    environment = os.environ.copy()
    environment["SCHUR_DENSE_HSS_JOB"] = json.dumps(
        dict(task=task, folder=str(folder), cfg=cfg, **values)
    )
    subprocess.run(
        [sys.executable, "-u", str(Path(__file__).resolve())],
        env=environment,
        check=True,
    )


def benchmark():
    cfg = dict(
        meshes=list(MESHES),
        length=LENGTH,
        E=E,
        nu=NU,
        radius=RADIUS,
        indentation=INDENTATION,
        tol=TOL,
        max_iter=MAX_ITER,
        hss_tol=HSS_TOL,
        hss_atol=HSS_ATOL,
        hss_leaf=HSS_LEAF,
        hss_max_rank=HSS_MAX_RANK,
        threads=THREADS,
    )
    if (
        not MESHES
        or any(int(n) != n or n < 2 for n in MESHES)
        or min(LENGTH, E, RADIUS, INDENTATION) <= 0
        or not -1 < NU < 0.5
        or not 0 < TOL < 1
        or not 0 < HSS_TOL < 1
        or HSS_ATOL < 0
        or min(MAX_ITER, HSS_LEAF, HSS_MAX_RANK, THREADS) < 1
    ):
        raise ValueError("Invalid mesh, material, tolerance or solver settings.")
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE"):
        if int(os.environ.get(name, "1")) > 1:
            raise RuntimeError("Run with plain Python, not a multi-rank MPI launcher.")
    source = Path(__file__).resolve()
    files = [source] + [
        source.with_name(name)
        for name in ("fem.py", "petsc_schur.py", "measure.py", "hss_kc.py")
    ]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Place this script beside: " + ", ".join(missing))
    cfg["source_hash"] = hashlib.sha256(
        b"".join(p.read_bytes() for p in files)
    ).hexdigest()
    key = json.dumps(cfg, sort_keys=True)
    if key in _RESULTS:
        return _RESULTS[key]
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "schur_results.json"
    if REUSE_RESULTS and cache.is_file():
        previous = json.loads(cache.read_text())
        if previous.get("config") == cfg:
            print(f"Reusing {cache}; set REUSE_RESULTS=False to rerun.", flush=True)
            _RESULTS[key] = previous["results"]
            return _RESULTS[key]
    rows = []
    with tempfile.TemporaryDirectory(prefix="schur_dense_hss_") as temporary:
        root = Path(temporary)
        launch("check", root, cfg)
        for n in MESHES:
            folder = root / str(n)
            folder.mkdir()
            print(f"N={n}: building common dense Kc", flush=True)
            launch("build", folder, cfg, n=int(n))
            for method in METHODS:
                launch("solve", folder, cfg, method=method)
                rows.append(
                    json.loads(
                        (folder / f"result_{METHODS.index(method)}.json").read_text()
                    )
                )
            # Remove each large temporary Kc before starting the next mesh.
            for p in folder.iterdir():
                p.unlink()
            folder.rmdir()
    cache.write_text(
        json.dumps({"config": cfg, "results": rows}, indent=2, allow_nan=False)
    )
    _RESULTS[key] = rows
    return rows


def plot_test(results, panels, title, filename, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = benchmark() if results is None else results
    if X_AXIS not in ("ndofs", "nc"):
        raise ValueError('X_AXIS must be "ndofs" or "nc".')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(7.0 * len(panels), 4.8),
        squeeze=False,
        constrained_layout=True,
    )
    for ax, (key, ylabel, logarithmic) in zip(axes[0], panels):
        for method, color in zip(METHODS, COLORS):
            subset = sorted(
                (r for r in rows if r["method"] == method), key=lambda r: r[X_AXIS]
            )
            x = np.array([r[X_AXIS] for r in subset])
            y = np.array([r[key] for r in subset], dtype=float)
            if key == "error":
                y = np.maximum(y, np.finfo(float).eps)
            ok = np.array([r["converged"] for r in subset], dtype=bool)
            ax.plot(
                x,
                np.where(ok, y, np.nan),
                "o-",
                label=method,
                color=color,
                linewidth=1.8,
            )
            if not np.all(ok):
                ax.scatter(
                    x[~ok],
                    y[~ok],
                    marker="x",
                    color=color,
                    s=80,
                    label=f"{method}: not converged",
                )
        ax.set(
            xlabel="Volume DOFs" if X_AXIS == "ndofs" else "Normal contact DOFs Nc",
            ylabel=ylabel,
            xscale="log",
        )
        if logarithmic:
            ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=9)
    fig.suptitle(title)
    path = out / filename
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def test1(results=None, out=OUT):
    return plot_test(
        results,
        [
            ("time", "Total computation time [s]", True),
            ("contact_s", "GPCG contact time [s]", True),
        ],
        "FEM + dense Schur + compression/factorization + contact",
        "test1_performance.png",
        out,
    )


def test2(results=None, out=OUT):
    return plot_test(
        results,
        [("error", "Relative contact-force L2 error", True)],
        "Both methods vs dense LU at 100x tighter GPCG tolerance",
        "test2_accuracy.png",
        out,
    )


def test3(results=None, out=OUT):
    return plot_test(
        results,
        [("memory", "Peak RSS [GiB]", True)],
        "Maximum of common Schur-build and method-process peaks",
        "test3_memory.png",
        out,
    )


def test4(results=None, out=OUT):
    return plot_test(
        results,
        [
            ("iterations", "GPCG conjugate-gradient steps", False),
            ("matvecs", "Sc applications", False),
        ],
        "Contact work at the same stopping tolerance",
        "test4_iterations.png",
        out,
    )


if __name__ == "__main__":
    if "SCHUR_DENSE_HSS_JOB" in os.environ:
        job = json.loads(os.environ["SCHUR_DENSE_HSS_JOB"])
        task = job.pop("task")
        if task == "check":
            load_dependencies()
            from scipy.linalg import lu_factor, lu_solve
            from hss_kc import HssKc

            try:
                import strumpack_hss
            except ImportError as exc:
                raise ImportError(
                    "This benchmark needs your compiled strumpack_hss module."
                ) from exc
        elif task == "build":
            build_kc(**job)
        elif task == "solve":
            run_case(**job)
        else:
            raise ValueError(f"Unknown internal task: {task}")
    else:
        results = benchmark()
        test1(results)
        test2(results)
        test3(results)
        test4(results)
