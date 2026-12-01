# import os

# for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
#     os.environ.setdefault(name, "1")

# from functools import lru_cache
# import json
# from pathlib import Path
# import resource
# import subprocess
# import sys
# import tempfile
# from time import perf_counter

# import numpy as np

# METHODS = ("MF", "MF + BLR", "MF + BLR + PC")
# COLORS = ("#2166ac", "#d6604d", "#1b9e77")
# MESHES = (20, 30, 50, 60)
# BLR_TOL = 1e-6
# TOL = 1e-8
# PC_RANK = 32
# MPI_RANKS = 1


# def load_fem():
#     global MPI, PETSc, create_box, locate_entities_boundary, CellType
#     global functionspace, form, dirichletbc, locate_dofs_topological, assemble_matrix
#     global TrialFunction, TestFunction, Identity, sym, grad, tr, inner, dx
#     from mpi4py import MPI
#     from petsc4py import PETSc
#     from dolfinx.mesh import create_box, locate_entities_boundary, CellType
#     from dolfinx.fem import functionspace, form, dirichletbc, locate_dofs_topological
#     from dolfinx.fem.petsc import assemble_matrix
#     from ufl import TrialFunction, TestFunction, Identity, sym, grad, tr, inner, dx


# class Sc:
#     def __init__(self, n, blr_tol=None):
#         self.comm = MPI.COMM_WORLD
#         if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
#             raise ValueError("Real double-precision PETSc is required.")
#         mesh = create_box(
#             self.comm,
#             [np.zeros(3), np.ones(3)],
#             [n, n, n],
#             cell_type=CellType.tetrahedron,
#         )
#         self.V = V = functionspace(mesh, ("Lagrange", 1, (3,)))
#         bottom = locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], 0.0))
#         top = locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], 1.0))
#         fixed = locate_dofs_topological(V, 2, bottom)
#         contact = locate_dofs_topological(V, 2, top)
#         contact = contact[contact < V.dofmap.index_map.size_local]
#         self.dofs = 3 * contact + 2
#         self.nc_loc = contact.size
#         self.nc = self.comm.allreduce(self.nc_loc, op=MPI.SUM)
#         coordinates = V.tabulate_dof_coordinates()[contact]
#         ij = np.rint(n * coordinates[:, :2]).astype(np.int64)
#         self.ids = ij[:, 0] + (n + 1) * ij[:, 1]

#         E, nu = 1e9, 0.3
#         mu = E / (2.0 * (1.0 + nu))
#         lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
#         u, v = TrialFunction(V), TestFunction(V)
#         sigma = lmbda * tr(sym(grad(u))) * Identity(3) + 2.0 * mu * sym(grad(u))
#         bc = dirichletbc(np.zeros(3, dtype=PETSc.ScalarType), fixed, V)
#         self.K = assemble_matrix(form(inner(sigma, sym(grad(v))) * dx), bcs=[bc])
#         self.K.assemble()
#         self.K.setOption(PETSc.Mat.Option.SPD, True)
#         self.ndofs = self.K.getSize()[0]

#         # Parabolic indenter, radius 2, indentation 0.01; no external load.
#         self.gap_scale = 0.01
#         self.force_scale = E * self.gap_scale / n**2
#         xy = coordinates[:, :2] - 0.5
#         self.q = (np.sum(xy * xy, axis=1) / 4.0 - self.gap_scale) / self.gap_scale

#         self.ksp = PETSc.KSP().create(self.comm)
#         self.ksp.setOptionsPrefix("bench_")
#         self.ksp.setOperators(self.K)
#         self.ksp.setType("preonly")
#         pc = self.ksp.getPC()
#         pc.setType("cholesky")
#         pc.setFactorSolverType("mumps")
#         self.ksp.setErrorIfNotConverged(True)
#         controls = {
#             "icntl_4": 0,
#             "icntl_7": 7,
#             "icntl_8": 7,
#             "icntl_10": 0,
#             "icntl_11": 0,
#             "icntl_28": 1,
#             "icntl_35": 0 if blr_tol is None else 2,
#             "icntl_36": 0,
#             "icntl_37": 0,
#             "cntl_7": 0.0 if blr_tol is None else blr_tol,
#         }
#         options = PETSc.Options()
#         for key, value in controls.items():
#             options["bench_mat_mumps_" + key] = value
#         try:
#             self.ksp.setFromOptions()
#             self.ksp.setUp()
#         finally:
#             for key in controls:
#                 del options["bench_mat_mumps_" + key]
#         factor = pc.getFactorMatrix()
#         if factor.getMumpsIcntl(35) != controls["icntl_35"] or not np.isclose(
#             factor.getMumpsCntl(7), controls["cntl_7"], rtol=1e-12, atol=0.0
#         ):
#             raise RuntimeError("MUMPS did not accept the requested BLR controls.")
#         self.rhs, self.displacement = self.K.createVecLeft(), self.K.createVecRight()

#     def __matmul__(self, x):
#         self.rhs.set(0.0)
#         self.rhs.array_w[self.dofs] = x
#         self.ksp.solve(self.rhs, self.displacement)
#         return (self.force_scale / self.gap_scale) * self.displacement.array_r[
#             self.dofs
#         ]

#     def recover(self, x):
#         self.rhs.set(0.0)
#         self.rhs.array_w[self.dofs] = -self.force_scale * x
#         self.ksp.solve(self.rhs, self.displacement)

#     def destroy(self):
#         self.rhs.destroy()
#         self.displacement.destroy()
#         self.ksp.destroy()
#         self.K.destroy()


# def run_case(n, method, reference, blr_tol, tol, rank):
#     from mpi4py import MPI
#     from nystorm_pc import NystromPreconditioner, gpcg

#     load_fem()
#     comm = MPI.COMM_WORLD
#     comm.Barrier()
#     start = perf_counter()
#     M = Sc(n, None if method == "MF" else blr_tol)
#     P = NystromPreconditioner(M, rank=rank, seed=0) if method == METHODS[2] else None
#     x, _, info = gpcg(M, M.q, tol=tol, preconditioner=P)
#     M.recover(x)
#     total_s = comm.allreduce(perf_counter() - start, op=MPI.MAX)

#     # Snapshot before reference refinement/validation, which are not benchmark work.
#     peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
#     peak_bytes = peak if sys.platform == "darwin" else 1024 * peak
#     memory_gib = comm.allreduce(peak_bytes, op=MPI.SUM) / 2**30

#     if method == "MF":
#         x_ref, _, checked = gpcg(M, M.q, tol=tol * 0.01, z0=x.copy())
#         if not checked["converged"]:
#             raise RuntimeError(
#                 "The tighter standard-Cholesky reference did not converge."
#             )
#         blocks = comm.gather((M.ids, M.force_scale * x_ref), root=0)
#         if comm.rank == 0:
#             ids = np.concatenate([b[0] for b in blocks])
#             if np.unique(ids).size != (n + 1) ** 2 or ids.size != (n + 1) ** 2:
#                 raise RuntimeError("Incomplete or duplicated contact-node layout.")
#             forces = np.empty((n + 1) ** 2)
#             for ids, values in blocks:
#                 forces[ids] = values
#             np.save(reference, forces)
#         comm.Barrier()

#     ref = np.load(reference)[M.ids]
#     difference = M.force_scale * x - ref
#     error = np.sqrt(
#         comm.allreduce(float(difference @ difference), op=MPI.SUM)
#         / comm.allreduce(float(ref @ ref), op=MPI.SUM)
#     )
#     row = {
#         "n": n,
#         "ndofs": M.ndofs,
#         "nc": M.nc,
#         "method": method,
#         "time": total_s,
#         "memory": memory_gib,
#         "error": error,
#         "iterations": info["cg_iterations"],
#         "converged": info["converged"],
#         "matvecs": info["matvec_count"],
#         "pc_setup_matvecs": info["preconditioner_setup_matvecs"],
#         "pc_fallbacks": info["preconditioner_fallbacks"],
#         "ranks": comm.size,
#     }
#     M.destroy()
#     if comm.rank == 0:
#         print("BENCH_RESULT " + json.dumps(row), flush=True)
#     return row


# @lru_cache(maxsize=None)
# def benchmark(meshes=MESHES, blr_tol=BLR_TOL, tol=TOL, rank=PC_RANK, ranks=MPI_RANKS):
#     if (
#         not meshes
#         or min(meshes) < 2
#         or rank < 1
#         or ranks < 1
#         or not 0 < tol < 1
#         or not 0 < blr_tol < 1
#     ):
#         raise ValueError(
#             "Require meshes >= 2, rank/ranks >= 1 and tolerances in (0, 1)."
#         )
#     rows = []
#     with tempfile.TemporaryDirectory(prefix="contact_benchmark_") as temporary:
#         for n in meshes:
#             reference = str(Path(temporary) / f"reference_{n}.npy")
#             for method in METHODS:
#                 print(f"N={n}: {method}", flush=True)
#                 command = [sys.executable, str(Path(__file__).resolve())]
#                 if ranks > 1:
#                     command = ["mpiexec", "-n", str(ranks)] + command
#                 environment = os.environ.copy()
#                 environment["CONTACT_BENCHMARK_CASE"] = json.dumps(
#                     {
#                         "n": n,
#                         "method": method,
#                         "reference": reference,
#                         "blr_tol": blr_tol,
#                         "tol": tol,
#                         "rank": rank,
#                     }
#                 )
#                 process = subprocess.run(
#                     command, text=True, capture_output=True, env=environment
#                 )
#                 if process.returncode:
#                     raise RuntimeError(
#                         f"N={n}, {method} failed:\n" + process.stdout + process.stderr
#                     )
#                 messages = [
#                     line.removeprefix("BENCH_RESULT ")
#                     for line in process.stdout.splitlines()
#                     if line.startswith("BENCH_RESULT ")
#                 ]
#                 if len(messages) != 1:
#                     raise RuntimeError("Missing benchmark result:\n" + process.stdout)
#                 row = json.loads(messages[0])
#                 rows.append(row)
#                 status = "converged" if row["converged"] else "NOT CONVERGED"
#                 print(
#                     f"  {row['ndofs']} DOFs, {row['time']:.3f}s, "
#                     f"{row['memory']:.3f} GiB, error={row['error']:.3e}, "
#                     f"CG={row['iterations']}, Sc applications={row['matvecs']} "
#                     f"+ {row['pc_setup_matvecs']} PC setup, "
#                     f"PC fallbacks={row['pc_fallbacks']}, {status}",
#                     flush=True,
#                 )
#     return rows


# def plot_test(results, key, ylabel, title, filename, out, logarithmic=True):
#     import matplotlib

#     matplotlib.use("Agg")
#     import matplotlib.pyplot as plt

#     rows = benchmark() if results is None else results
#     out = Path(out)
#     out.mkdir(parents=True, exist_ok=True)
#     fig, ax = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
#     for method, color in zip(METHODS, COLORS):
#         subset = sorted(
#             (r for r in rows if r["method"] == method), key=lambda r: r["ndofs"]
#         )
#         x = [r["ndofs"] for r in subset]
#         y = [r[key] if r["converged"] or key == "memory" else np.nan for r in subset]
#         if key == "error":
#             y = np.maximum(y, np.finfo(float).eps)
#         ax.plot(x, y, "o-", label=method, color=color, linewidth=1.8)
#         failed = [r for r in subset if not r["converged"]]
#         if failed:
#             ax.scatter(
#                 [r["ndofs"] for r in failed],
#                 [r[key] for r in failed],
#                 marker="x",
#                 color=color,
#                 s=80,
#                 label=f"{method}: not converged",
#             )
#     ax.set(xlabel="Volume DOFs", ylabel=ylabel, title=title, xscale="log")
#     if logarithmic:
#         ax.set_yscale("log")
#     ax.grid(True, which="both", alpha=0.2)
#     ax.spines[["top", "right"]].set_visible(False)
#     ax.legend()
#     path = out / filename
#     fig.savefig(path, dpi=200)
#     plt.close(fig)
#     return path


# def test1(results=None, out="plots"):
#     return plot_test(
#         results,
#         "time",
#         "Total wall time [s]",
#         "Assembly + factorization + PC setup + contact + recovery",
#         "test1_performance.png",
#         out,
#     )


# def test2(results=None, out="plots"):
#     return plot_test(
#         results,
#         "error",
#         "Relative contact-force error",
#         "Accuracy against tighter standard-Cholesky contact solution",
#         "test2_accuracy.png",
#         out,
#     )


# def test3(results=None, out="plots"):
#     rows = benchmark() if results is None else results
#     label = "Peak RSS [GiB]" if rows[0]["ranks"] == 1 else "Sum of rank peak RSS [GiB]"
#     return plot_test(
#         rows,
#         "memory",
#         label,
#         "Peak memory before reference validation",
#         "test3_memory.png",
#         out,
#     )


# def test4(results=None, out="plots"):
#     return plot_test(
#         results,
#         "iterations",
#         "GPCG conjugate-gradient steps",
#         "Contact iterations at the same stopping tolerance",
#         "test4_iterations.png",
#         out,
#         logarithmic=False,
#     )


# if __name__ == "__main__":
#     if "CONTACT_BENCHMARK_CASE" in os.environ:
#         try:
#             run_case(**json.loads(os.environ["CONTACT_BENCHMARK_CASE"]))
#         except Exception:
#             import traceback

#             traceback.print_exc()
#             from mpi4py import MPI

#             if MPI.COMM_WORLD.size > 1:
#                 MPI.COMM_WORLD.Abort(1)
#             raise
#     else:
#         test1()
#         test2()
#         test3()
#         test4()


import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

from functools import lru_cache
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

METHODS = ("MF", "MF + BLR")
COLORS = ("#2166ac", "#d6604d")
MESHES = (20, 30, 50, 60)
BLR_TOL = 1e-6
TOL = 1e-8
MPI_RANKS = 1


def load_fem():
    global MPI, PETSc, create_box, locate_entities_boundary, CellType
    global functionspace, form, dirichletbc, locate_dofs_topological, assemble_matrix
    global TrialFunction, TestFunction, Identity, sym, grad, tr, inner, dx
    from mpi4py import MPI
    from petsc4py import PETSc
    from dolfinx.mesh import create_box, locate_entities_boundary, CellType
    from dolfinx.fem import functionspace, form, dirichletbc, locate_dofs_topological
    from dolfinx.fem.petsc import assemble_matrix
    from ufl import TrialFunction, TestFunction, Identity, sym, grad, tr, inner, dx


class Sc:
    def __init__(self, n, blr_tol=None):
        self.comm = MPI.COMM_WORLD
        if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
            raise ValueError("Real double-precision PETSc is required.")
        mesh = create_box(
            self.comm,
            [np.zeros(3), np.ones(3)],
            [n, n, n],
            cell_type=CellType.tetrahedron,
        )
        self.V = V = functionspace(mesh, ("Lagrange", 1, (3,)))
        bottom = locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], 0.0))
        top = locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], 1.0))
        fixed = locate_dofs_topological(V, 2, bottom)
        contact = locate_dofs_topological(V, 2, top)
        contact = contact[contact < V.dofmap.index_map.size_local]
        self.dofs = 3 * contact + 2
        self.nc_loc = contact.size
        self.nc = self.comm.allreduce(self.nc_loc, op=MPI.SUM)
        coordinates = V.tabulate_dof_coordinates()[contact]
        ij = np.rint(n * coordinates[:, :2]).astype(np.int64)
        self.ids = ij[:, 0] + (n + 1) * ij[:, 1]

        E, nu = 1e9, 0.3
        mu = E / (2.0 * (1.0 + nu))
        lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        u, v = TrialFunction(V), TestFunction(V)
        sigma = lmbda * tr(sym(grad(u))) * Identity(3) + 2.0 * mu * sym(grad(u))
        bc = dirichletbc(np.zeros(3, dtype=PETSc.ScalarType), fixed, V)
        self.K = assemble_matrix(form(inner(sigma, sym(grad(v))) * dx), bcs=[bc])
        self.K.assemble()
        self.K.setOption(PETSc.Mat.Option.SPD, True)
        self.ndofs = self.K.getSize()[0]

        # Parabolic indenter, radius 2, indentation 0.01; no external load.
        self.gap_scale = 0.01
        self.force_scale = E * self.gap_scale / n**2
        xy = coordinates[:, :2] - 0.5
        self.q = (np.sum(xy * xy, axis=1) / 4.0 - self.gap_scale) / self.gap_scale

        self.ksp = PETSc.KSP().create(self.comm)
        self.ksp.setOptionsPrefix("bench_")
        self.ksp.setOperators(self.K)
        self.ksp.setType("preonly")
        pc = self.ksp.getPC()
        pc.setType("cholesky")
        pc.setFactorSolverType("mumps")
        self.ksp.setErrorIfNotConverged(True)
        controls = {
            "icntl_4": 0,
            "icntl_7": 7,
            "icntl_8": 7,
            "icntl_10": 0,
            "icntl_11": 0,
            "icntl_28": 1,
            "icntl_35": 0 if blr_tol is None else 2,
            "icntl_36": 0,
            "icntl_37": 0,
            "cntl_7": 0.0 if blr_tol is None else blr_tol,
        }
        options = PETSc.Options()
        for key, value in controls.items():
            options["bench_mat_mumps_" + key] = value
        try:
            self.ksp.setFromOptions()
            self.ksp.setUp()
        finally:
            for key in controls:
                del options["bench_mat_mumps_" + key]
        factor = pc.getFactorMatrix()
        if factor.getMumpsIcntl(35) != controls["icntl_35"] or not np.isclose(
            factor.getMumpsCntl(7), controls["cntl_7"], rtol=1e-12, atol=0.0
        ):
            raise RuntimeError("MUMPS did not accept the requested BLR controls.")
        self.rhs, self.displacement = self.K.createVecLeft(), self.K.createVecRight()

    def __matmul__(self, x):
        self.rhs.set(0.0)
        self.rhs.array_w[self.dofs] = x
        self.ksp.solve(self.rhs, self.displacement)
        return (self.force_scale / self.gap_scale) * self.displacement.array_r[
            self.dofs
        ]

    def recover(self, x):
        self.rhs.set(0.0)
        self.rhs.array_w[self.dofs] = -self.force_scale * x
        self.ksp.solve(self.rhs, self.displacement)

    def destroy(self):
        self.rhs.destroy()
        self.displacement.destroy()
        self.ksp.destroy()
        self.K.destroy()


def run_case(n, method, reference, blr_tol, tol):
    from mpi4py import MPI
    from nystorm_pc import gpcg

    load_fem()
    comm = MPI.COMM_WORLD
    comm.Barrier()
    start = perf_counter()
    M = Sc(n, None if method == "MF" else blr_tol)
    x, _, info = gpcg(M, M.q, tol=tol)
    M.recover(x)
    total_s = comm.allreduce(perf_counter() - start, op=MPI.MAX)

    # Snapshot before reference refinement/validation, which are not benchmark work.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else 1024 * peak
    memory_gib = comm.allreduce(peak_bytes, op=MPI.SUM) / 2**30

    if method == "MF":
        x_ref, _, checked = gpcg(M, M.q, tol=tol * 0.01, z0=x.copy())
        if not checked["converged"]:
            raise RuntimeError(
                "The tighter standard-Cholesky reference did not converge."
            )
        blocks = comm.gather((M.ids, M.force_scale * x_ref), root=0)
        if comm.rank == 0:
            ids = np.concatenate([b[0] for b in blocks])
            if np.unique(ids).size != (n + 1) ** 2 or ids.size != (n + 1) ** 2:
                raise RuntimeError("Incomplete or duplicated contact-node layout.")
            forces = np.empty((n + 1) ** 2)
            for ids, values in blocks:
                forces[ids] = values
            np.save(reference, forces)
        comm.Barrier()

    ref = np.load(reference)[M.ids]
    difference = M.force_scale * x - ref
    error = np.sqrt(
        comm.allreduce(float(difference @ difference), op=MPI.SUM)
        / comm.allreduce(float(ref @ ref), op=MPI.SUM)
    )
    row = {
        "n": n,
        "ndofs": M.ndofs,
        "nc": M.nc,
        "method": method,
        "time": total_s,
        "memory": memory_gib,
        "error": error,
        "iterations": info["cg_iterations"],
        "converged": info["converged"],
        "matvecs": info["matvec_count"],
        "ranks": comm.size,
    }
    M.destroy()
    if comm.rank == 0:
        print("BENCH_RESULT " + json.dumps(row), flush=True)
    return row


@lru_cache(maxsize=None)
def benchmark(meshes=MESHES, blr_tol=BLR_TOL, tol=TOL, ranks=MPI_RANKS):
    if (
        not meshes
        or min(meshes) < 2
        or ranks < 1
        or not 0 < tol < 1
        or not 0 < blr_tol < 1
    ):
        raise ValueError("Require meshes >= 2, ranks >= 1 and tolerances in (0, 1).")
    rows = []
    with tempfile.TemporaryDirectory(prefix="contact_benchmark_") as temporary:
        for n in meshes:
            reference = str(Path(temporary) / f"reference_{n}.npy")
            for method in METHODS:
                print(f"N={n}: {method}", flush=True)
                command = [sys.executable, str(Path(__file__).resolve())]
                if ranks > 1:
                    command = ["mpiexec", "-n", str(ranks)] + command
                environment = os.environ.copy()
                environment["CONTACT_BENCHMARK_CASE"] = json.dumps(
                    {
                        "n": n,
                        "method": method,
                        "reference": reference,
                        "blr_tol": blr_tol,
                        "tol": tol,
                    }
                )
                process = subprocess.run(
                    command, text=True, capture_output=True, env=environment
                )
                if process.returncode:
                    raise RuntimeError(
                        f"N={n}, {method} failed:\n" + process.stdout + process.stderr
                    )
                messages = [
                    line.removeprefix("BENCH_RESULT ")
                    for line in process.stdout.splitlines()
                    if line.startswith("BENCH_RESULT ")
                ]
                if len(messages) != 1:
                    raise RuntimeError("Missing benchmark result:\n" + process.stdout)
                row = json.loads(messages[0])
                rows.append(row)
                status = "converged" if row["converged"] else "NOT CONVERGED"
                print(
                    f"  {row['ndofs']} DOFs, {row['time']:.3f}s, "
                    f"{row['memory']:.3f} GiB, error={row['error']:.3e}, "
                    f"CG={row['iterations']}, Sc applications={row['matvecs']}, {status}",
                    flush=True,
                )
    return rows


def plot_test(results, key, ylabel, title, filename, out, logarithmic=True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = benchmark() if results is None else results
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
    for method, color in zip(METHODS, COLORS):
        subset = sorted(
            (r for r in rows if r["method"] == method), key=lambda r: r["ndofs"]
        )
        x = [r["ndofs"] for r in subset]
        y = [r[key] if r["converged"] or key == "memory" else np.nan for r in subset]
        if key == "error":
            y = np.maximum(y, np.finfo(float).eps)
        ax.plot(x, y, "o-", label=method, color=color, linewidth=1.8)
        failed = [r for r in subset if not r["converged"]]
        if failed:
            ax.scatter(
                [r["ndofs"] for r in failed],
                [r[key] for r in failed],
                marker="x",
                color=color,
                s=80,
                label=f"{method}: not converged",
            )
    ax.set(xlabel="Volume DOFs", ylabel=ylabel, title=title, xscale="log")
    if logarithmic:
        ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    path = out / filename
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def test1(results=None, out="plots"):
    return plot_test(
        results,
        "time",
        "Total wall time [s]",
        "Assembly + factorization + contact + recovery",
        "test1_performance.png",
        out,
    )


def test2(results=None, out="plots"):
    return plot_test(
        results,
        "error",
        "Relative contact-force error",
        "Accuracy against tighter standard-Cholesky contact solution",
        "test2_accuracy.png",
        out,
    )


def test3(results=None, out="plots"):
    rows = benchmark() if results is None else results
    label = "Peak RSS [GiB]" if rows[0]["ranks"] == 1 else "Sum of rank peak RSS [GiB]"
    return plot_test(
        rows,
        "memory",
        label,
        "Peak memory before reference validation",
        "test3_memory.png",
        out,
    )


def test4(results=None, out="plots"):
    return plot_test(
        results,
        "iterations",
        "GPCG conjugate-gradient steps",
        "Contact iterations at the same stopping tolerance",
        "test4_iterations.png",
        out,
        logarithmic=False,
    )


if __name__ == "__main__":
    if "CONTACT_BENCHMARK_CASE" in os.environ:
        try:
            run_case(**json.loads(os.environ["CONTACT_BENCHMARK_CASE"]))
        except Exception:
            import traceback

            traceback.print_exc()
            from mpi4py import MPI

            if MPI.COMM_WORLD.size > 1:
                MPI.COMM_WORLD.Abort(1)
            raise
    else:
        test1()
        test2()
        test3()
        test4()
