"""Graph-colored peeling vs dense column sampling for the contact compliance.

Builds two explicit approximations of the normal contact compliance
S_c = N^T K^{-1} N of the sphere-on-cube case of Sc_Matfree.py, and solves the
same frictionless contact LCP with both through the active-set CG (gpcg):

  dense    full dense column sampling, S_c e_j for every contact node j;
  peeling  H^1 matrix from graph-colored randomized peeling (Levitt and
           Martinsson, arXiv:2205.03406v2, Alg. 4.1; cofebem.hmatrices.peeling);
  matfree  no construction: gpcg applies S_c through one factorized solve per
           product. This is the contact reference on every mesh.

Operator and conventions (from Sc_Matfree.Sc_nn). fc_n >= 0 are nodal normal
contact FORCES [N]; the load applied to the body is -fc_n * n at each contact
node with n the unit outward normal assembled from FacetNormal; S_c returns the
normal nodal displacements u.n [m]. Force and displacement are work conjugate,
so S_c = B K^{-1} B^T with B = N^T (selection + projection) is symmetric
positive definite; gaps are g = g_t + S_c fc_n with g_t = g0 - u_t.n. gpcg works
in z = fc_n / force_scale and w = g / gap_scale, i.e. with the operator
(force_scale / gap_scale) S_c, a positive multiple of S_c.

All methods use one MUMPS factorization of K per worker process and the same
batched action (dense right-hand sides of width --batch through MatMatSolve on
that factor); validation uses fresh single-vector Sc_nn products on the same
factor. Workers run in separate processes (isolated peak RSS), serially, with a
fixed thread count and one MPI rank.

Peak construction RAM: after factorization and one warm-up batch the process
peak RSS is reset (/proc/self/clear_refs = 5) and the current RSS taken as the
common baseline; incremental peak = VmHWM after the first build - baseline.
glibc's mmap threshold is pinned (MALLOC_MMAP_THRESHOLD_) so that large arrays
are returned to the OS and not hidden in a recycled heap.

Usage:
    python cofebem/peeling_benchmark.py sweep            # full sweep + plots
    python cofebem/peeling_benchmark.py sweep --meshes 24 40 --repeats 1  # smoke
    python cofebem/peeling_benchmark.py plot --input results/peeling_benchmark
"""

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from time import perf_counter

import numpy as np

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
METHODS = ("matfree", "dense", "peeling")


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


def proc_status():
    text = Path("/proc/self/status").read_text()
    return {
        key: 1024 * int(re.search(key + r":\s+(\d+)", text).group(1))
        for key in ("VmRSS", "VmHWM")
    }


def reset_peak_rss():
    """Reset VmHWM to the current RSS (Linux >= 4.0); returns the baseline."""
    Path("/proc/self/clear_refs").write_text("5")
    return proc_status()["VmRSS"]


# ---------------------------------------------------------------------------
# Problem setup (Sc_Matfree sphere-on-cube case)
# ---------------------------------------------------------------------------


def setup_case(args):
    """Mesh, forms, assembly and the single factorization; returns a dict."""
    import cofebem.Sc_Matfree as mf

    mf.load_fem()
    from mpi4py import MPI
    from petsc4py import PETSc

    comm = MPI.COMM_WORLD
    if comm.size != 1:
        raise RuntimeError("The peeling benchmark runs on one MPI rank.")
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError("Real double-precision PETSc is required.")
    L = args.length
    times = {}
    t0 = perf_counter()
    mesh = mf.create_box(
        comm,
        [[0.0, 0.0, 0.0], [L, L, L]],
        [args.n, args.n, args.nz],
        mf.CellType.hexahedron,
    )
    times["mesh_s"] = perf_counter() - t0

    atol = 1e-10 * L
    t0 = perf_counter()
    problem, mt, *_ = mf.problem_setup(
        mesh,
        ("Lagrange", 1),
        {"E": args.E, "nu": args.nu},
        lambda x: np.isclose(x[2], 0.0, rtol=0.0, atol=atol),
        lambda x: np.isclose(x[1], L, rtol=0.0, atol=atol)
        & ((x[0] - L / 2) ** 2 + (x[2] - L / 2) ** 2 <= (0.2 * L) ** 2),
        lambda x: np.isclose(x[2], L, rtol=0.0, atol=atol),
        t0=[0.0, 0.0, args.traction_z],
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": args.pc,
            "pc_factor_mat_solver_type": "mumps",
        },
    )
    times["forms_s"] = perf_counter() - t0
    mumps_args = argparse.Namespace(
        ordering="metis",
        scaling=7,
        mumps_print_level=0,
        blr_variant=0,
        blr_cb_compression=False,
        mumps_icntl=[],
        blr_tol=0.0,
        compression="none",
    )
    t0 = perf_counter()
    Sc = mf.Sc_nn(problem, mt, mumps=mf.mumps_settings(mumps_args))
    times["operator_setup_s"] = perf_counter() - t0
    times.update({k: v for k, v in Sc.times.items()})

    V = problem.u.function_space
    x_c = V.tabulate_dof_coordinates()[Sc.dofs_c, : Sc.gdim]
    r2 = (x_c[:, 0] - L / 2) ** 2 + (x_c[:, 1] - L / 2) ** 2
    g0 = r2 / (2.0 * args.radius) - args.indentation
    t0 = perf_counter()
    b = mf.external_load(problem)
    u_t = mf.Function(V)
    Sc.ksp.solve(b, u_t.x.petsc_vec)
    uc_t_n = np.sum(u_t.x.array.reshape(-1, Sc.gdim)[Sc.dofs_c] * Sc.normals, axis=1)
    b.destroy()
    times["external_load_s"] = perf_counter() - t0
    times["shared_setup_s"] = sum(
        times[k] for k in ("mesh_s", "forms_s", "operator_setup_s", "external_load_s")
    )
    gap_scale = args.indentation
    return {
        "mf": mf,
        "comm": comm,
        "Sc": Sc,
        "problem": problem,
        "x_c": x_c,
        "g_t": g0 - uc_t_n,
        "gap_scale": gap_scale,
        "force_scale": args.E * L * gap_scale / Sc.nc,
        "ndofs": Sc.K.getSize()[0],
        "nc": Sc.nc,
        "times": times,
        "normals_max_dev": float(np.max(np.abs(Sc.normals - Sc.normals.mean(0)))),
    }


class BlockCompliance:
    """Batched S_c P through the Sc_nn factor (MatMatSolve, dense RHS).

    The contact rows of the right-hand side are written in place; all other
    rows stay zero. Columns are processed in batches of ``batch``; one pair of
    nd x batch dense matrices is allocated once and a shorter last batch uses a
    column view of it (MatDenseGetSubMatrix), so no batch allocates memory.
    """

    def __init__(self, Sc, batch):
        from petsc4py import PETSc

        self.PETSc = PETSc
        self.Sc = Sc
        self.F = Sc.ksp.getPC().getFactorMatrix()
        self.batch = int(batch)
        self.nd = Sc.K.getSize()[0]
        self.nc = Sc.nc_loc
        g = Sc.gdim
        self.rows = (Sc.dofs_c[:, None] * g + np.arange(g)).ravel()
        self.normals = Sc.normals
        self.mats = {}
        self.columns = 0
        self.columns_T = 0

    def _full(self):
        if not self.mats:
            PETSc = self.PETSc
            pair = []
            for _ in range(2):
                M = PETSc.Mat().createDense((self.nd, self.batch), comm=PETSc.COMM_SELF)
                M.setUp()
                M.getDenseArray(readonly=False)[:] = 0.0
                M.assemble()
                pair.append(M)
            self.mats = {"full": tuple(pair)}
        return self.mats["full"]

    def __call__(self, P, transpose=False):
        P = np.asarray(P, dtype=float)
        squeeze = P.ndim == 1
        P = P.reshape(self.nc, -1)
        out = np.empty_like(P)
        g = self.Sc.gdim
        for j in range(0, P.shape[1], self.batch):
            Pj = P[:, j : j + self.batch]
            w = Pj.shape[1]
            Bf, Xf = self._full()
            view = w != self.batch
            if view:
                B = Bf.getDenseSubMatrix(cbegin=0, cend=w)
                X = Xf.getDenseSubMatrix(cbegin=0, cend=w)
            else:
                B, X = Bf, Xf
            rhs = B.getDenseArray(readonly=False)
            rhs[self.rows, :] = (self.normals[:, :, None] * Pj[:, None, :]).reshape(
                -1, w
            )
            B.assemble()
            if transpose:
                self.Sc.ksp.matSolveTranspose(B, X)
                self.columns_T += w
            else:
                self.F.matSolve(B, X)
                self.columns += w
            u = X.getDenseArray(readonly=True)[self.rows, :].reshape(self.nc, g, w)
            out[:, j : j + w] = np.einsum("igw,ig->iw", u, self.normals)
            if view:
                Bf.restoreDenseSubMatrix(B)
                Xf.restoreDenseSubMatrix(X)
        return out[:, 0] if squeeze else out

    def T(self, P):
        return self(P, transpose=True)

    def destroy(self):
        for pair in self.mats.values():
            for M in pair:
                M.destroy()
        self.mats = {}


class SolverOperator:
    """gpcg operator (force_scale / gap_scale) * S for any S @ x."""

    def __init__(self, matvec, factor, comm, n):
        self.matvec, self.factor, self.comm, self.nc_loc = matvec, factor, comm, n

    def __matmul__(self, z):
        return self.factor * self.matvec(z)


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


def stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {
        "median": float(np.median(v)),
        "min": float(min(v)),
        "max": float(max(v)),
        "n": len(v),
    }


def repeated(fn, repeats, max_s):
    """Run fn(i) up to `repeats` times; stop after a run longer than max_s.

    The previous result is released before the next run starts.
    """
    times, result = [], None
    for i in range(repeats):
        if result is not None:
            result = None
            gc.collect()
        t0 = perf_counter()
        result = fn(i)
        times.append(perf_counter() - t0)
        if times[-1] > max_s:
            break
    return result, times


def symmetrize_inplace(S, block=1024):
    """S <- (S + S^T) / 2 block by block; returns ||S - S^T||_F / ||S||_F before."""
    n = S.shape[0]
    defect = total = 0.0
    for i in range(0, n, block):
        for j in range(i, n, block):
            A = S[i : i + block, j : j + block]
            B = S[j : j + block, i : i + block]
            mean = 0.5 * (A + B.T)
            weight = 1.0 if i == j else 2.0
            defect += weight * float(np.sum((A - B.T) ** 2))
            total += float(np.sum(A * A)) + (0.0 if i == j else float(np.sum(B * B)))
            S[i : i + block, j : j + block] = mean
            S[j : j + block, i : i + block] = mean.T
    return float(np.sqrt(defect / total))


def relerr(a, ref):
    return float(
        np.linalg.norm(a - ref) / max(np.linalg.norm(ref), np.finfo(float).tiny)
    )


def symmetry_check(apply, nc, seed, probes=8):
    """Defect of X^T S X for random X, in the force/displacement coordinates."""
    X = np.random.default_rng([seed, 101]).standard_normal((nc, probes))
    G = X.T @ apply(X)
    return {
        "symmetry_defect": float(np.linalg.norm(G - G.T) / np.linalg.norm(G)),
        "min_rayleigh_m_per_N": float(np.min(np.diag(G) / np.sum(X * X, axis=0))),
    }


def run_contact(case, matvec, args):
    """Timed gpcg (repeated), then checks with the matrix-free action."""
    mf, Sc = case["mf"], case["Sc"]
    fs, gs = case["force_scale"], case["gap_scale"]
    M = SolverOperator(matvec, fs / gs, case["comm"], case["nc"])
    q = case["g_t"] / gs
    out, times = repeated(
        lambda i: mf.gpcg(M, q, tol=args.tol, max_iter=args.max_iter),
        args.repeats,
        args.repeat_max_s,
    )
    z, w, info = out
    info.pop("local_times", None)
    # Outside the timed solve: gaps of these forces with the original operator.
    fc_n = fs * z
    g_ref = case["g_t"] + Sc @ fc_n
    w_ref = g_ref / gs
    znorm, wnorm = np.max(np.abs(z)), np.max(np.abs(w_ref))
    metrics = {
        "total_reaction_N": float(fc_n.sum()),
        "active_nodes": int(np.count_nonzero(z > 0)),
        "min_force_scaled": float(z.min()),
        "min_gap_scaled": float(w_ref.min()),
        "gap_violation_scaled": float(max(0.0, -w_ref.min())),
        # max |z_i w_i| / ((1 + |z|_inf)(1 + |w|_inf)), w from the true operator.
        "complementarity_scaled": float(
            np.max(np.abs(z * w_ref)) / ((1.0 + znorm) * (1.0 + wnorm))
        ),
        "natural_residual_true": float(
            np.max(np.abs(np.minimum(z, w_ref))) / (1.0 + znorm + wnorm)
        ),
        "gap_change_scaled": float(np.max(np.abs(w_ref - w))),
    }
    return (
        {"cg_times_s": times, "cg": stats(times), "info": info, "contact": metrics},
        fc_n,
        g_ref,
    )


def compare_solutions(fc_n, ref_path, reaction=None):
    if not Path(ref_path).exists():
        return None
    ref = np.load(ref_path)
    p_ref = ref["fc_n"]
    return {
        "force_rel_diff": relerr(fc_n, p_ref),
        "reaction_rel_diff": float(abs(fc_n.sum() - p_ref.sum()) / abs(p_ref.sum())),
        "active_set_mismatch": int(np.count_nonzero((fc_n > 0) != (p_ref > 0))),
    }


def smallest_eig(A):
    from scipy.linalg import eigh

    return float(eigh(0.5 * (A + A.T), eigvals_only=True, subset_by_index=[0, 0])[0])


def validate_operator(case, H, args, dense_path):
    """Independent checks of the peeled operator against fresh products."""
    Sc, coords = case["Sc"], case["face"]
    nc = case["nc"]
    rng = np.random.default_rng([args.seed, 202])
    lo, hi = coords.min(0), coords.max(0)
    mid = 0.5 * (lo + hi)
    targets = {
        "center": mid,
        "edge_x": np.array([lo[0], mid[1]]),
        "edge_y": np.array([mid[0], lo[1]]),
        "corner_lo": lo,
        "corner_hi": hi,
    }
    cols = {
        k: int(np.argmin(np.linalg.norm(coords - t, axis=1)))
        for k, t in targets.items()
    }
    for i, j in enumerate(rng.choice(nc, args.heldout_random, replace=False)):
        cols[f"random_{i}"] = int(j)
    col_err = {}
    for name, j in cols.items():
        e = np.zeros(nc)
        e[j] = 1.0
        ref = Sc @ e  # fresh matrix-free application
        col_err[name] = relerr(H @ e, ref)
    vec_err = []
    for i in range(args.random_vectors):
        x = rng.standard_normal(nc)
        vec_err.append(relerr(H @ x, Sc @ x))
    X = rng.standard_normal((nc, 8))
    HX = H @ X
    G = X.T @ HX
    out = {
        "heldout_columns": cols,
        "heldout_rel_err": col_err,
        "heldout_rel_err_median": float(np.median(list(col_err.values()))),
        "heldout_rel_err_max": float(max(col_err.values())),
        "random_vec_rel_err_median": float(np.median(vec_err)),
        "random_vec_rel_err_max": float(max(vec_err)),
        "symmetry_defect": float(np.linalg.norm(G - G.T) / np.linalg.norm(G)),
        "min_rayleigh_m_per_N": float(np.min(np.diag(G) / np.sum(X * X, axis=0))),
        "frobenius_rel_err": None,
        "lambda_min": None,
    }
    if dense_path is not None and Path(dense_path).exists():
        S = np.load(dense_path, mmap_mode="r")
        num = den = 0.0
        for i in range(0, nc, 512):
            E = np.zeros((nc, min(512, nc - i)))
            E[np.arange(i, i + E.shape[1]), np.arange(E.shape[1])] = 1.0
            rows = (H.T @ E).T  # rows i: of H
            ref = np.asarray(S[i : i + E.shape[1]])
            num += float(np.sum((rows - ref) ** 2))
            den += float(np.sum(ref * ref))
        out["frobenius_rel_err"] = float(np.sqrt(num / den))
    if nc <= args.eig_max_nc:
        out["lambda_min"] = smallest_eig(H.to_dense())
    return out


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def paths(args):
    out = Path(args.out)
    return {
        "dense": out / "dense" / f"S_{args.n}.npy",
        "sol": lambda m: out / "solutions" / f"{args.n}_{m}.npz",
        "record": out / "runs" / f"{args.n}_{args.method}.json",
    }


def worker(args):
    from cofebem.hmatrices.peeling import PeelingOptions, face_coordinates, peel

    P = paths(args)
    for key in ("dense", "record"):
        P[key].parent.mkdir(parents=True, exist_ok=True)
    P["sol"]("x").parent.mkdir(parents=True, exist_ok=True)
    t_start = perf_counter()
    case = setup_case(args)
    Sc, nc = case["Sc"], case["nc"]
    case["face"], planarity = face_coordinates(case["x_c"], Sc.normals)
    action = BlockCompliance(Sc, args.batch)
    record = {
        "schema": "peeling_benchmark/1",
        "status": "ok",
        "method": args.method,
        "n": args.n,
        "mesh": [args.n, args.n, args.nz],
        "ndofs": case["ndofs"],
        "nc": nc,
        "batch": args.batch,
        "setup_times": case["times"],
        "face_planarity": planarity,
        "normals_max_dev": case["normals_max_dev"],
        "flags": [],
    }

    # Warm-up (common to every method): one batch and one single solve, so the
    # MUMPS solve workspace and the batch matrices exist before the baseline.
    rng = np.random.default_rng([args.seed, 7])
    P0 = rng.standard_normal((nc, min(args.batch, nc)))
    Y0 = action(P0)
    single = np.column_stack([Sc @ P0[:, j] for j in range(min(4, P0.shape[1]))])
    record["block_vs_single_rel_diff"] = relerr(Y0[:, : single.shape[1]], single)
    record["operator_check"] = symmetry_check(action, nc, args.seed)
    symmetric = record["operator_check"]["symmetry_defect"] <= args.symmetry_tol
    record["symmetric_reuse"] = bool(symmetric)
    if not symmetric:
        record["flags"].append(
            "action not symmetric to --symmetry-tol: transpose samples computed"
        )
    del P0, Y0, single
    action.columns = action.columns_T = 0
    gc.collect()

    if args.method == "matfree":
        result, fc_n, g_ref = run_contact(case, lambda x: Sc @ x, args)
        record.update(result)
        np.savez(P["sol"]("matfree"), fc_n=fc_n, g=g_ref)

    elif args.method == "dense":
        baseline = reset_peak_rss()

        def build(_):
            S = np.empty((nc, nc))
            for j in range(0, nc, args.batch):
                w = min(args.batch, nc - j)
                E = np.zeros((nc, w))
                E[np.arange(j, j + w), np.arange(w)] = 1.0
                S[:, j : j + w] = action(E)
            # Store transpose pairs consistently, as the peeled operator does.
            defect["value"] = symmetrize_inplace(S)
            return S

        peak, defect = {}, {}

        def build_and_measure(i):
            S = build(i)
            if i == 0:
                peak["hwm"] = proc_status()["VmHWM"]
            return S

        S, times = repeated(build_and_measure, args.repeats, args.repeat_max_s)
        record["build_times_s"] = times
        record["build"] = stats(times)
        record["rhs_solves"] = action.columns // len(times)
        record["stored_bytes"] = int(S.nbytes)
        record["peak_incremental_bytes"] = int(peak["hwm"] - baseline)
        record["baseline_rss_bytes"] = int(baseline)
        record["dense_symmetry_defect"] = defect["value"]  # before symmetrizing
        np.save(P["dense"], S)
        if nc <= args.eig_max_nc:
            lam = smallest_eig(S)
            record["lambda_min_m_per_N"] = lam
            record["lambda_min_solver"] = lam * case["force_scale"] / case["gap_scale"]
        result, fc_n, g_ref = run_contact(case, lambda x: S @ x, args)
        record.update(result)
        np.savez(P["sol"]("dense"), fc_n=fc_n, g=g_ref)
        ref = compare_solutions(fc_n, P["sol"]("matfree"))
        record["vs_matfree"] = ref

    elif args.method == "peeling":
        opts = PeelingOptions(
            rank=args.rank,
            oversampling=args.oversampling,
            leaf_size=args.leaf_size,
            seed=args.seed,
            batch_columns=args.probe_batch,
            rank_tol=args.rank_tol,
        )
        baseline = reset_peak_rss()
        peak = {}

        def build(i):
            out = peel(
                action,
                case["face"],
                opts,
                symmetric=symmetric,
                apply_T=None if symmetric else action.T,
                log=(lambda m: print("    " + m, flush=True)) if i == 0 else None,
            )
            if i == 0:
                peak["hwm"] = proc_status()["VmHWM"]
            return out

        (H, tree, report), times = repeated(build, args.repeats, args.repeat_max_s)
        record["build_times_s"] = times
        record["build"] = stats(times)
        record["rhs_solves"] = (action.columns + action.columns_T) // len(times)
        record["peeling"] = report
        record["stored_bytes"] = report["storage"]["total_bytes"]
        record["peak_incremental_bytes"] = int(peak["hwm"] - baseline)
        record["baseline_rss_bytes"] = int(baseline)
        # Outside the timed build: partition, operator and contact checks.
        t0 = perf_counter()
        nfar, nnear = tree.check_partition()
        record["partition_check"] = {
            "ok": True,
            "far_blocks": nfar,
            "near_blocks": nnear,
            "time_s": perf_counter() - t0,
        }
        dense = P["dense"] if P["dense"].exists() else None
        v = validate_operator(case, H, args, dense)
        if v["lambda_min"] is not None:
            v["lambda_min_solver"] = (
                v["lambda_min"] * case["force_scale"] / case["gap_scale"]
            )
        record["validation"] = v
        result, fc_n, g_ref = run_contact(case, lambda x: H @ x, args)
        record.update(result)
        np.savez(P["sol"]("peeling"), fc_n=fc_n, g=g_ref)
        record["vs_dense"] = compare_solutions(fc_n, P["sol"]("dense"))
        record["vs_matfree"] = compare_solutions(fc_n, P["sol"]("matfree"))
        op_err = max(v["heldout_rel_err_max"], v["random_vec_rel_err_max"])
        if op_err > args.accept_op_rtol:
            record["flags"].append(
                f"operator error {op_err:.2e} > {args.accept_op_rtol:g} "
                f"(rank={args.rank}, oversampling={args.oversampling}, leaf={args.leaf_size})"
            )
        if v["lambda_min"] is not None and v["lambda_min"] <= 0:
            record["flags"].append("peeled operator not positive definite")
        if args.remove_dense and dense is not None:
            dense.unlink()
    else:
        raise ValueError(args.method)

    acceptance(record, args)
    record["worker_total_s"] = perf_counter() - t_start
    record["versions"] = versions()
    record["threads"] = {k: os.environ.get(k) for k in THREAD_VARS}
    record["host"] = platform.node()
    action.destroy()
    P["record"].write_text(json.dumps(record, indent=2))
    summary = (
        f"  {args.method}: N={args.n} nc={nc} ndofs={case['ndofs']} "
        f"cg={record['cg']['median']:.3g}s it={record['info']['cg_iterations']} "
        f"conv={record['info']['converged']} reaction={record['contact']['total_reaction_N']:.6g}"
    )
    if "build" in record:
        summary += (
            f" build={record['build']['median']:.3g}s solves={record['rhs_solves']}"
            f" stored={record['stored_bytes'] / 2**20:.1f}MiB"
            f" peak+={record['peak_incremental_bytes'] / 2**20:.1f}MiB"
        )
    print(summary, flush=True)
    if args.method == "peeling":
        v = record["validation"]
        print(
            f"    frob={v['frobenius_rel_err']} heldout med/max="
            f"{v['heldout_rel_err_median']:.2e}/{v['heldout_rel_err_max']:.2e} "
            f"random max={v['random_vec_rel_err_max']:.2e} lam_min={v['lambda_min']} "
            f"vs_dense={record['vs_dense']} vs_matfree={record['vs_matfree']}",
            flush=True,
        )
    for flag in record["flags"]:
        print("    FLAG: " + flag, flush=True)
    return 0


def acceptance(record, args):
    c = record["contact"]
    checks = {
        "converged": bool(record["info"]["converged"]),
        "gap_violation": c["gap_violation_scaled"] <= args.accept_gap_tol,
        "complementarity": c["complementarity_scaled"] <= args.accept_residual_tol,
        "natural_residual": c["natural_residual_true"] <= args.accept_residual_tol,
        "nonnegative_force": c["min_force_scaled"] >= 0.0,
    }
    for key in ("vs_dense", "vs_matfree"):
        ref = record.get(key)
        if ref is not None:
            checks[f"{key}_force"] = ref["force_rel_diff"] <= args.accept_force_rtol
            checks[f"{key}_reaction"] = (
                ref["reaction_rel_diff"] <= args.accept_force_rtol
            )
    record["acceptance"] = checks
    record["accepted"] = all(checks.values())
    for name, ok in checks.items():
        if not ok:
            record["flags"].append(f"acceptance check failed: {name}")


def versions():
    import dolfinx
    from petsc4py import PETSc
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "dolfinx": dolfinx.__version__,
        "petsc": list(PETSc.Sys.getVersion()),
        "mumps": __import__("cofebem.Sc_Matfree", fromlist=["x"]).mumps_version(),
    }


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

FORWARD = (
    "nz",
    "length",
    "E",
    "nu",
    "radius",
    "indentation",
    "traction_z",
    "tol",
    "max_iter",
    "pc",
    "batch",
    "probe_batch",
    "rank",
    "oversampling",
    "leaf_size",
    "seed",
    "rank_tol",
    "repeats",
    "repeat_max_s",
    "eig_max_nc",
    "heldout_random",
    "random_vectors",
    "symmetry_tol",
    "accept_op_rtol",
    "accept_force_rtol",
    "accept_gap_tol",
    "accept_residual_tol",
)


def worker_command(args, n, method):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "worker",
        "--n",
        str(n),
        "--method",
        method,
        "--out",
        str(args.out),
    ]
    for key in FORWARD:
        cmd += ["--" + key.replace("_", "-"), str(getattr(args, key))]
    if not args.remove_dense:
        cmd.append("--keep-dense")
    return cmd


def sweep(args):
    out = Path(args.out).resolve()
    args.out = out
    (out / "logs").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in THREAD_VARS:
        env[key] = str(args.threads)
    env["MALLOC_MMAP_THRESHOLD_"] = "131072"
    env["MALLOC_TRIM_THRESHOLD_"] = "131072"
    settings = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
    }
    settings["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    settings["host"] = platform.node()
    settings["cpu"] = cpu_model()
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    for n in args.meshes:
        nc = (n + 1) ** 2
        for method in args.methods:
            record_path = out / "runs" / f"{n}_{method}.json"
            if args.resume and record_path.exists():
                print(f"N={n} {method}: kept existing record", flush=True)
                continue
            if method == "dense" and 8 * nc**2 > args.dense_max_gb * 2**30:
                record_path.parent.mkdir(parents=True, exist_ok=True)
                reason = (
                    f"dense array {8 * nc**2 / 2**30:.1f} GiB exceeds "
                    f"--dense-max-gb {args.dense_max_gb:g}"
                )
                record_path.write_text(
                    json.dumps(
                        {
                            "schema": "peeling_benchmark/1",
                            "status": "skipped",
                            "reason": reason,
                            "method": method,
                            "n": n,
                            "mesh": [n, n, args.nz],
                            "nc": nc,
                        },
                        indent=2,
                    )
                )
                print(f"N={n} dense: skipped ({reason})", flush=True)
                continue
            print(f"N={n} {method}: running", flush=True)
            log = out / "logs" / f"{n}_{method}.log"
            t0 = perf_counter()
            with open(log, "w") as fh:
                proc = subprocess.Popen(
                    worker_command(args, n, method),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                for line in proc.stdout:
                    fh.write(line)
                    if line.startswith("  ") or "FLAG" in line:
                        print(line, end="", flush=True)
                code = proc.wait()
            if code != 0:
                record_path.parent.mkdir(parents=True, exist_ok=True)
                record_path.write_text(
                    json.dumps(
                        {
                            "schema": "peeling_benchmark/1",
                            "status": "failed",
                            "reason": f"exit code {code}; see {log}",
                            "method": method,
                            "n": n,
                            "mesh": [n, n, args.nz],
                            "nc": nc,
                        },
                        indent=2,
                    )
                )
                print(f"N={n} {method}: FAILED (exit {code}), log {log}", flush=True)
            print(f"N={n} {method}: {perf_counter() - t0:.1f}s wall", flush=True)
    rows = collect(out)
    write_tables(rows, out)
    for path in plot_all(rows, out):
        print(f"figure: {path}", flush=True)
    return 0


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def collect(out):
    rows = []
    for path in sorted(Path(out, "runs").glob("*.json")):
        rows.append(json.loads(path.read_text()))
    rows.sort(key=lambda r: (r["n"], METHODS.index(r["method"])))
    return rows


def flatten(record):
    """One CSV row per run; missing values stay empty."""
    get = lambda *keys: _dig(record, keys)
    row = {
        "method": record["method"],
        "status": record["status"],
        "reason": record.get("reason", ""),
        "mesh": "x".join(map(str, record["mesh"])),
        "n": record["n"],
        "ndofs": record.get("ndofs"),
        "nc": record["nc"],
        "batch": record.get("batch"),
        "shared_setup_s": get("setup_times", "shared_setup_s"),
        "factor_s": get("setup_times", "factor_s"),
        "build_median_s": get("build", "median"),
        "build_min_s": get("build", "min"),
        "build_max_s": get("build", "max"),
        "build_repeats": get("build", "n"),
        "rhs_solves": record.get("rhs_solves"),
        "stored_bytes": record.get("stored_bytes"),
        "peak_incremental_bytes": record.get("peak_incremental_bytes"),
        "cg_median_s": get("cg", "median"),
        "cg_min_s": get("cg", "min"),
        "cg_max_s": get("cg", "max"),
        "cg_repeats": get("cg", "n"),
        "cg_converged": get("info", "converged"),
        "cg_iterations": get("info", "cg_iterations"),
        "active_set_changes": get("info", "active_set_changes"),
        "matvecs": get("info", "matvec_count"),
        "cg_rel_residual": get("info", "rel_residual"),
        "total_reaction_N": get("contact", "total_reaction_N"),
        "active_nodes": get("contact", "active_nodes"),
        "gap_violation_scaled": get("contact", "gap_violation_scaled"),
        "complementarity_scaled": get("contact", "complementarity_scaled"),
        "natural_residual_true": get("contact", "natural_residual_true"),
        "force_rel_diff_vs_dense": get("vs_dense", "force_rel_diff"),
        "reaction_rel_diff_vs_dense": get("vs_dense", "reaction_rel_diff"),
        "force_rel_diff_vs_matfree": get("vs_matfree", "force_rel_diff"),
        "reaction_rel_diff_vs_matfree": get("vs_matfree", "reaction_rel_diff"),
        "frobenius_rel_err": get("validation", "frobenius_rel_err"),
        "heldout_rel_err_median": get("validation", "heldout_rel_err_median"),
        "heldout_rel_err_max": get("validation", "heldout_rel_err_max"),
        "random_vec_rel_err_median": get("validation", "random_vec_rel_err_median"),
        "random_vec_rel_err_max": get("validation", "random_vec_rel_err_max"),
        "symmetry_defect_action": get("operator_check", "symmetry_defect"),
        "symmetry_defect_operator": get("validation", "symmetry_defect"),
        "lambda_min_solver": get("validation", "lambda_min_solver")
        or record.get("lambda_min_solver"),
        "depth": get("peeling", "depth"),
        "leaf_size_max": get("peeling", "leaf_size_max"),
        "colors_per_level": ";".join(
            f"{l['level']}:{l['colors']}" for l in get("peeling", "levels") or []
        ),
        "solves_per_level": ";".join(
            f"{l['level']}:{l['probe_columns']}" for l in get("peeling", "levels") or []
        ),
        "accepted": record.get("accepted"),
        "flags": " | ".join(record.get("flags", [])),
    }
    return row


def _dig(d, keys):
    for k in keys:
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def write_tables(rows, out):
    out = Path(out)
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    flat = [flatten(r) for r in rows]
    with open(out / "results.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    levels = []
    for r in rows:
        for l in _dig(r, ("peeling", "levels")) or []:
            levels.append({"n": r["n"], "nc": r["nc"], **{k: v for k, v in l.items()}})
    if levels:
        keys = sorted(
            {k for l in levels for k in l},
            key=lambda k: (k not in ("n", "nc", "level"), k),
        )
        with open(out / "peeling_levels.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(levels)
    return out / "results.csv"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# First three slots of the reference categorical palette (validated all-pairs
# in light mode); fixed per method, never reassigned. Markers are a secondary
# encoding so identity never rests on color alone.
STYLE = {
    "peeling": {
        "color": "#2a78d6",
        "marker": "o",
        "label": "Graph-colored peeling (H¹)",
    },
    "dense": {"color": "#eb6834", "marker": "s", "label": "Dense column sampling"},
    "matfree": {"color": "#1baf7a", "marker": "^", "label": "Matrix-free S (no build)"},
}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def _axes_style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", color=GRID, linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK_2)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _series(rows, method, key):
    """(nc, median, low, high) for ok runs; key -> (median, min, max) getters."""
    pts = []
    for r in rows:
        if r["method"] != method or r["status"] != "ok":
            continue
        values = key(r)
        if values is None or values[0] is None:
            continue
        pts.append((r["nc"], *values))
    return sorted(pts)


def _plot_series(ax, rows, method, key, spread=True):
    pts = _series(rows, method, key)
    if not pts:
        return
    s = STYLE[method]
    x = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    ax.plot(
        x,
        y,
        color=s["color"],
        marker=s["marker"],
        markersize=7,
        linewidth=2,
        label=s["label"],
        markeredgecolor=SURFACE,
        markeredgewidth=1.2,
    )
    if spread:
        lo = np.array([p[2] if p[2] is not None else p[1] for p in pts])
        hi = np.array([p[3] if p[3] is not None else p[1] for p in pts])
        ax.errorbar(
            x,
            y,
            yerr=[y - lo, hi - y],
            fmt="none",
            ecolor=s["color"],
            elinewidth=1.2,
            capsize=3,
        )


def _mark_skipped(ax, rows, method):
    """Annotate dense runs recorded as skipped/failed at their nc."""
    missing = [r for r in rows if r["method"] == method and r["status"] != "ok"]
    for r in missing:
        ax.axvline(r["nc"], color=GRID, linewidth=1.2, linestyle=":", zorder=0)
        ax.annotate(
            f"{STYLE[method]['label'].split(' ')[0]} {r['status']}",
            xy=(r["nc"], 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(-3, 4),
            textcoords="offset points",
            rotation=90,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=INK_2,
        )


def _finish(fig, axes, title, note):
    for ax in axes:
        ax.set_xlabel("Potential contact DOFs $n_c$")
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
        fontsize=9,
        labelcolor=INK,
    )
    fig.suptitle(title, color=INK, fontsize=11.5, y=0.995)
    fig.text(
        0.5, 0.005, note, ha="center", va="bottom", fontsize=7.5, color=INK_2, wrap=True
    )


def _save(fig, out, name):
    paths = []
    for ext in ("png", "pdf"):
        path = Path(out) / "figures" / f"{name}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, facecolor="white")
        paths.append(path)
    return paths


def _setup_note(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return ""
    r = ok[0]
    meshes = sorted({r["n"] for r in rows})
    th = (r.get("threads") or {}).get("OMP_NUM_THREADS")
    peel = next((x for x in ok if x["method"] == "peeling"), None)
    po = (peel or {}).get("peeling", {}).get("options", {})
    extra = (
        (
            f"; peeling k={po.get('rank')}, p={po.get('oversampling')}, "
            f"leaf≤{po.get('leaf_size')}"
        )
        if po
        else ""
    )
    return (
        f"Meshes N×N×{r['mesh'][2]} hex Q1, N={', '.join(map(str, meshes))}; "
        f"MUMPS Cholesky, float64, 1 MPI rank, {th} thread(s), RHS batch {r['batch']}"
        f"{extra}. Median of repeats; bars show min–max."
    )


def plot_all(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    note = _setup_note(rows)
    paths = []
    med = lambda d: None if d is None else (d.get("median"), d.get("min"), d.get("max"))

    # 1. Construction wall time and RHS solves.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for m in ("dense", "peeling"):
        _plot_series(axes[0], rows, m, lambda r: med(r.get("build")))
        _plot_series(
            axes[1], rows, m, lambda r: (r.get("rhs_solves"), None, None), spread=False
        )
    axes[0].set(
        xscale="log",
        yscale="log",
        ylabel="Build wall time after factorization [s]",
        title="(a) Operator construction time",
    )
    axes[1].set(
        xscale="log",
        yscale="log",
        ylabel="Elasticity solves (RHS columns)",
        title="(b) Right-hand sides solved during construction",
    )
    for ax in axes:
        _mark_skipped(ax, rows, "dense")
        _axes_style(ax)
    _finish(
        fig,
        axes,
        "Building $S_c$: graph-colored peeling vs dense column sampling",
        note,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    paths += _save(fig, out, "construction_time")
    plt.close(fig)

    # 2. Memory: stored operator and incremental peak construction RAM.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    mib = lambda v: None if v is None else v / 2**20
    for m in ("dense", "peeling"):
        _plot_series(
            axes[0],
            rows,
            m,
            lambda r: (mib(r.get("stored_bytes")), None, None),
            spread=False,
        )
        _plot_series(
            axes[1],
            rows,
            m,
            lambda r: (mib(r.get("peak_incremental_bytes")), None, None),
            spread=False,
        )
    axes[0].set(
        xscale="log",
        yscale="log",
        ylabel="Stored operator [MiB]",
        title="(a) Stored operator (factors, leaves, indices, metadata)",
    )
    axes[1].set(
        xscale="log",
        yscale="log",
        ylabel="Incremental peak RSS [MiB]",
        title="(b) Peak RAM of the first build above post-factorization RSS",
    )
    for ax in axes:
        _mark_skipped(ax, rows, "dense")
        _axes_style(ax)
    _finish(
        fig,
        axes,
        "Memory footprint of $S_c$ vs mesh size",
        note + " RSS from /proc VmHWM after a reset; isolated processes.",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    paths += _save(fig, out, "memory")
    plt.close(fig)

    # 3. Contact solve: gpcg wall time and total CG iterations.
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1, 1.15]}
    )
    order = ("peeling", "dense", "matfree")
    for m in order:
        _plot_series(axes[0], rows, m, lambda r: med(r.get("cg")))
    axes[0].set(
        xscale="log",
        yscale="log",
        ylabel="Active-set CG wall time [s]",
        title="(a) Solve time with each operator (build excluded)",
    )
    _mark_skipped(axes[0], rows, "dense")
    meshes = sorted({r["nc"] for r in rows})
    width = 0.8 / len(order)
    xs = np.arange(len(meshes))
    for k, m in enumerate(order):
        vals = []
        for nc in meshes:
            r = next((r for r in rows if r["nc"] == nc and r["method"] == m), None)
            vals.append(
                np.nan
                if r is None or r["status"] != "ok"
                else r["info"]["cg_iterations"]
            )
        pos = xs + (k - (len(order) - 1) / 2) * width
        axes[1].bar(
            pos,
            vals,
            width=width - 0.02,
            color=STYLE[m]["color"],
            edgecolor=SURFACE,
            linewidth=2,
            label=STYLE[m]["label"],
        )
        for p, v in zip(pos, vals):
            if np.isnan(v):
                axes[1].text(
                    p,
                    0.5,
                    "n/a",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7,
                    color=INK_2,
                )
    axes[1].set_xticks(xs, [f"{nc}" for nc in meshes], rotation=30)
    axes[1].set(
        ylabel="Inner CG iterations (all active-set phases)",
        title="(b) Total CG iterations per mesh",
    )
    axes[1].grid(False, axis="x")
    for ax in axes:
        _axes_style(ax)
    axes[1].grid(False, axis="x")
    _finish(
        fig,
        axes,
        "Sphere-on-cube contact solve (gpcg, same tolerance, zero start, no PC)",
        note + " Outer active-set changes and matvecs are in results.csv.",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    paths += _save(fig, out, "contact_solve")
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_common(p):
    p.add_argument("--nz", type=int, default=5, help="Elements through the thickness")
    p.add_argument("--length", type=float, default=1.0)
    p.add_argument("--E", type=float, default=1e9)
    p.add_argument("--nu", type=float, default=0.3)
    p.add_argument("--radius", type=float, default=2.0, help="Sphere radius [m]")
    p.add_argument("--indentation", type=float, default=0.002, help="[m]")
    p.add_argument("--traction-z", type=float, default=0.0)
    p.add_argument("--tol", type=float, default=1e-9, help="gpcg relative tolerance")
    p.add_argument("--max-iter", type=int, default=10000)
    p.add_argument("--pc", choices=("cholesky", "lu"), default="cholesky")
    p.add_argument("--batch", type=int, default=64, help="RHS per MatMatSolve")
    p.add_argument(
        "--probe-batch",
        type=int,
        default=256,
        help="Probe columns streamed per peeling sample",
    )
    p.add_argument("--rank", type=int, default=15, help="Peeling rank k")
    p.add_argument("--oversampling", type=int, default=10, help="Peeling p")
    p.add_argument("--leaf-size", type=int, default=128, help="Max points per leaf")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--rank-tol",
        type=float,
        default=1e-13,
        help="Relative singular-value cut of the sketches",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--repeat-max-s",
        type=float,
        default=300.0,
        help="No further repeats after a run longer than this",
    )
    p.add_argument(
        "--eig-max-nc",
        type=int,
        default=7000,
        help="Smallest-eigenvalue check up to this many contact DOFs",
    )
    p.add_argument("--heldout-random", type=int, default=5)
    p.add_argument("--random-vectors", type=int, default=8)
    p.add_argument("--symmetry-tol", type=float, default=1e-10)
    p.add_argument("--accept-op-rtol", type=float, default=1e-4)
    p.add_argument("--accept-force-rtol", type=float, default=1e-3)
    p.add_argument("--accept-gap-tol", type=float, default=1e-3)
    p.add_argument("--accept-residual-tol", type=float, default=1e-3)
    p.add_argument(
        "--keep-dense",
        dest="remove_dense",
        action="store_false",
        help="Keep the dense reference .npy files",
    )
    p.add_argument("--out", default="results/peeling_benchmark")


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("worker", help="One method on one mesh (internal)")
    w.add_argument("--n", type=int, required=True)
    w.add_argument("--method", choices=METHODS, required=True)
    add_common(w)
    s = sub.add_parser(
        "sweep", help="All methods on several meshes, then tables and plots"
    )
    s.add_argument(
        "--meshes",
        type=int,
        nargs="+",
        default=[40, 60, 80, 100, 120, 160, 200],
        help="In-plane subdivisions N of the N x N x nz cube",
    )
    s.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    s.add_argument("--threads", type=int, default=1)
    s.add_argument("--dense-max-gb", type=float, default=8.0)
    s.add_argument("--resume", action="store_true", help="Skip runs with a record")
    add_common(s)
    pl = sub.add_parser("plot", help="Tables and figures from existing records")
    pl.add_argument("--input", default="results/peeling_benchmark")
    return p


def main():
    args = parser().parse_args()
    if args.mode == "worker":
        return worker(args)
    if args.mode == "sweep":
        return sweep(args)
    rows = collect(args.input)
    write_tables(rows, args.input)
    for path in plot_all(rows, args.input):
        print(f"figure: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
