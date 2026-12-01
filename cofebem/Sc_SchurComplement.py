import argparse
import ctypes as C
import json
from pathlib import Path
import resource
import statistics
import sys

import numpy as np


def load_fem():
    global MPI, PETSc, create_box, locate_entities_boundary, meshtags, CellType
    global VTKFile, Constant, Function, functionspace, form, dirichletbc
    global locate_dofs_topological, LinearProblem, assemble_matrix
    global assemble_vector, apply_lifting, Identity, TrialFunction, TestFunction
    global sym, grad, inner, tr, dx, FacetNormal, Measure

    from mpi4py import MPI
    from petsc4py import PETSc
    from dolfinx.mesh import create_box, locate_entities_boundary, meshtags, CellType
    from dolfinx.io import VTKFile
    from dolfinx.fem import (
        Constant,
        Function,
        functionspace,
        form,
        dirichletbc,
        locate_dofs_topological,
    )
    from dolfinx.fem.petsc import (
        LinearProblem,
        assemble_matrix,
        assemble_vector,
        apply_lifting,
    )
    from ufl import (
        Identity,
        TrialFunction,
        TestFunction,
        sym,
        grad,
        inner,
        tr,
        dx,
        FacetNormal,
        Measure,
    )


def problem_setup(
    mesh,
    element,
    material,
    locate_u,
    locate_t,
    locate_c,
    f=None,
    t0=None,
    u0=None,
    petsc_options=None,
):
    tdim = mesh.topology.dim
    fdim = tdim - 1
    gdim = mesh.geometry.dim

    # Material
    E = material["E"]
    nu = material["nu"]

    lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))

    # Function space and forms
    element_type, element_order = element
    V = functionspace(mesh, (element_type, element_order, (gdim,)))
    u = TrialFunction(V)
    v = TestFunction(V)

    def epsilon(w):
        return sym(grad(w))

    def sigma(w):
        return lmbda * tr(epsilon(w)) * Identity(gdim) + 2.0 * mu * epsilon(w)

    if f is None:
        f = np.zeros(gdim)

    if t0 is None:
        t0 = np.zeros(gdim)

    if u0 is None:
        u0 = np.zeros(gdim)

    f = Constant(mesh, np.asarray(f, dtype=PETSc.ScalarType))
    t0 = Constant(mesh, np.asarray(t0, dtype=PETSc.ScalarType))
    u0 = Constant(mesh, np.asarray(u0, dtype=PETSc.ScalarType))

    tc = Function(V)
    tc.name = "tc"

    Gamma_u = locate_entities_boundary(mesh, fdim, locate_u)
    Gamma_t = locate_entities_boundary(mesh, fdim, locate_t)
    Gamma_c = locate_entities_boundary(mesh, fdim, locate_c)

    Gamma_u_id = 0
    Gamma_t_id = 1
    Gamma_c_id = 2

    facet_indices = np.hstack([Gamma_u, Gamma_t, Gamma_c]).astype(np.int32)
    facet_values = np.hstack(
        [
            np.full(Gamma_u.size, Gamma_u_id, dtype=np.int32),
            np.full(Gamma_t.size, Gamma_t_id, dtype=np.int32),
            np.full(Gamma_c.size, Gamma_c_id, dtype=np.int32),
        ]
    )

    has_overlap = np.unique(facet_indices).size != facet_indices.size

    if mesh.comm.allreduce(int(has_overlap)):
        raise ValueError("Gamma_u, Gamma_t and Gamma_c must not share facets.")

    order = np.argsort(facet_indices)
    mt = meshtags(mesh, fdim, facet_indices[order], facet_values[order])
    ds = Measure("ds", domain=mesh, subdomain_data=mt)

    # Dirichlet condition
    Gamma_u_dofs = locate_dofs_topological(V, fdim, Gamma_u)

    bc = dirichletbc(u0, Gamma_u_dofs, V)
    bcs = [bc]

    # Variational problem
    a = inner(sigma(u), epsilon(v)) * dx
    L = inner(f, v) * dx + inner(t0, v) * ds(Gamma_t_id) + inner(tc, v) * ds(Gamma_c_id)

    if petsc_options is None:
        petsc_options = {"ksp_type": "preonly", "pc_type": "lu"}

    problem = LinearProblem(
        a,
        L,
        bcs=bcs,
        petsc_options_prefix="sc_",
        petsc_options=dict(petsc_options),
    )

    problem.u.name = "u"
    return problem, mt, f, t0, tc


def boundary_normals(problem, mt, tag):
    V = problem.u.function_space
    mesh = V.mesh

    fdim, gdim = mesh.topology.dim - 1, mesh.geometry.dim
    facets = mt.find(tag)

    dofs = locate_dofs_topological(V, fdim, facets, remote=True)
    ds = Measure("ds", domain=mesh, subdomain_data=mt)
    v = TestFunction(V)

    b = assemble_vector(form(inner(FacetNormal(mesh), v) * ds(tag)))
    b.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES,
        mode=PETSc.ScatterMode.REVERSE,
    )

    b.ghostUpdate(
        addv=PETSc.InsertMode.INSERT_VALUES,
        mode=PETSc.ScatterMode.FORWARD,
    )

    with b.localForm() as local:
        normals = local.array_r.reshape(-1, gdim)[dofs]

    b.destroy()
    norms = np.linalg.norm(normals, axis=1)

    if mesh.comm.allreduce(int(np.any(norms == 0)), op=MPI.MAX):
        raise ValueError(f"Boundary tag {tag} has an undefined nodal normal.")

    normals /= norms[:, None]

    return dofs, normals


def timed(comm, operation):
    """Barrier before the phase, then maximum elapsed time across ranks."""

    comm.Barrier()
    start = MPI.Wtime()
    result = operation()
    elapsed = MPI.Wtime() - start
    return result, comm.allreduce(elapsed, op=MPI.MAX)


def _api():
    lib = C.CDLL(PETSc.__file__)
    ptr = C.c_void_p
    signatures = {
        "MatFactorSetSchurIS": [ptr, ptr],
        "MatFactorGetSchurComplement": [ptr, C.POINTER(ptr), C.POINTER(C.c_int)],
        "MatFactorRestoreSchurComplement": [ptr, C.POINTER(ptr), C.c_int],
        "MatDenseGetArrayRead": [ptr, C.POINTER(ptr)],
        "MatDenseRestoreArrayRead": [ptr, C.POINTER(ptr)],
    }
    for name, args in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = C.c_int
    return lib


def _check(code, name):
    if code:
        raise RuntimeError(f"PETSc {name} failed with error code {code}")


def set_schur_indices(factor, global_dofs, comm):
    """Register the centralized MUMPS Schur list collectively.

    PETSc expects all Schur indices on rank 0 and an empty IS on every
    other rank. Replicating the same IS on each rank triggers PETSC_ERR_SUP.
    """
    local_dofs = global_dofs if comm.rank == 0 else np.empty(0, dtype=PETSc.IntType)
    indices = PETSc.IS().createGeneral(
        np.asarray(local_dofs, dtype=PETSc.IntType), comm=PETSc.COMM_SELF
    )
    try:
        api = _api()
        _check(
            api.MatFactorSetSchurIS(
                C.c_void_p(int(factor.handle)), C.c_void_p(int(indices.handle))
            ),
            "MatFactorSetSchurIS",
        )
    finally:
        indices.destroy()


def copy_schur(factor, size, comm):
    """Return the dense contact Schur complement on rank zero only.

    Calls to get/restore are collective. The dense-array access is local to
    rank zero, where MUMPS's centralized Schur matrix lives.
    """
    api = _api()
    f = C.c_void_p(int(factor.handle))
    s = C.c_void_p()
    status = C.c_int()
    _check(
        api.MatFactorGetSchurComplement(f, C.byref(s), C.byref(status)),
        "MatFactorGetSchurComplement",
    )
    try:
        if comm.rank != 0:
            return None
        data = C.c_void_p()
        _check(api.MatDenseGetArrayRead(s, C.byref(data)), "MatDenseGetArrayRead")
        try:
            raw = np.ctypeslib.as_array(
                C.cast(data, C.POINTER(C.c_double)), shape=(size * size,)
            )
            return np.array(raw.reshape((size, size), order="F"), order="C")
        finally:
            _check(
                api.MatDenseRestoreArrayRead(s, C.byref(data)),
                "MatDenseRestoreArrayRead",
            )
    finally:
        _check(
            api.MatFactorRestoreSchurComplement(f, C.byref(s), status),
            "MatFactorRestoreSchurComplement",
        )


class Sc_nn:
    def __init__(self, problem, mt, Gamma_c_id=2):
        from scipy.linalg import lu_factor

        self.problem = problem
        self.K = problem.A
        self.ksp = problem.solver
        self.comm = problem.u.function_space.mesh.comm
        self.gdim = problem.u.function_space.mesh.geometry.dim
        self.dtype = np.dtype(PETSc.ScalarType)
        self.times = {}

        V = problem.u.function_space
        (dofs_c, normals), self.times["normals_s"] = timed(
            self.comm, lambda: boundary_normals(problem, mt, Gamma_c_id)
        )
        owned = dofs_c < V.dofmap.index_map.size_local
        self.dofs_c = dofs_c[owned]
        self.normals = np.ascontiguousarray(normals[owned], dtype=self.dtype)
        self.nc_loc = len(self.dofs_c)
        self.counts = self.comm.allgather(self.nc_loc)
        self.nc = sum(self.counts)
        self.shape = (self.nc, self.nc)
        if self.nc == 0:
            raise ValueError("No contact nodes found")
        if V.dofmap.index_map_bs != self.gdim:
            raise ValueError("Expected vector Lagrange space with one block per node")

        # The IS order is rank order, then local contact-node order, then x/y/z.
        nodes = V.dofmap.index_map.local_to_global(self.dofs_c.astype(np.int32))
        local_components = (self.gdim * nodes[:, None] + np.arange(self.gdim)).ravel()
        global_components = np.concatenate(self.comm.allgather(local_components))
        if np.unique(global_components).size != self.gdim * self.nc:
            raise ValueError("Contact DOFs must be owned uniquely across ranks")

        def build_K():
            self.K.zeroEntries()
            assemble_matrix(self.K, problem.a, bcs=problem.bcs)
            self.K.assemble()

        _, self.times["assembly_s"] = timed(self.comm, build_K)

        def build_schur():
            if self.ksp.getType() != "preonly" or self.ksp.getPC().getType() != "lu":
                raise ValueError("Sc_nn requires KSP preonly + LU + MUMPS")
            self.ksp.setOperators(self.K)
            self.ksp.setErrorIfNotConverged(True)
            pc = self.ksp.getPC()
            pc.setFactorSetUpSolverType()
            if pc.getFactorSolverType() != "mumps":
                raise ValueError("The PETSc factor solver must be MUMPS")
            set_schur_indices(pc.getFactorMatrix(), global_components, self.comm)
            self.ksp.setUp()  # MUMPS analysis + partial factorization

        _, self.times["schur_build_s"] = timed(self.comm, build_schur)
        factor = self.ksp.getPC().getFactorMatrix()
        self.Kc, self.times["schur_copy_s"] = timed(
            self.comm, lambda: copy_schur(factor, self.gdim * self.nc, self.comm)
        )

        def factor_Kc():
            if self.comm.rank == 0:
                if not np.all(np.isfinite(self.Kc)):
                    raise RuntimeError(
                        "MUMPS returned a non-finite contact Schur matrix"
                    )
                self.Kc_lu = lu_factor(self.Kc, check_finite=False)

        _, self.times["kc_lu_s"] = timed(self.comm, factor_Kc)

    def __matmul__(self, fc_n):
        from scipy.linalg import lu_solve

        local = np.asarray(fc_n, dtype=self.dtype).reshape(-1)
        rhs = (local[:, None] * self.normals).ravel()
        pieces = self.comm.gather(rhs, root=0)
        if self.comm.rank == 0:
            uc = lu_solve(self.Kc_lu, np.concatenate(pieces), check_finite=False)
            blocks = []
            offset = 0
            for count in self.counts:
                blocks.append(uc[offset : offset + self.gdim * count])
                offset += self.gdim * count
        else:
            blocks = None
        uc_loc = self.comm.scatter(blocks, root=0).reshape(-1, self.gdim)
        return np.sum(uc_loc * self.normals, axis=1)

    def destroy(self):
        # Kc and its LU are NumPy/SciPy arrays owned by this object.
        self.Kc = None
        self.Kc_lu = None


class ScaledOperator:

    def __init__(self, M, factor):

        self.M = M

        self.factor = factor

        self.comm = M.comm

        self.nc_loc = M.nc_loc

    def __matmul__(self, z):

        return self.factor * (self.M @ z)


with Mumps:
    Kc dense but LU of K BLR ask Kc 

with Strumpack:
    Kc dense but LU of K BLR, HSS, HODLR
    
    Sc = inv(Kc)
def gpcg(M, q, tol=1e-8, max_iter=10000, z0=None):

    comm = M.comm

    q = np.asarray(q, dtype=np.float64).reshape(-1)

    n = q.size

    eps = np.finfo(np.float64).eps

    z = (
        np.zeros(n, dtype=np.float64)
        if z0 is None
        else np.maximum(np.asarray(z0, dtype=np.float64).reshape(-1), 0.0)
    )

    invalid = (
        n != M.nc_loc
        or z.size != n
        or not np.all(np.isfinite(q))
        or not np.all(np.isfinite(z))
    )

    if comm.allreduce(invalid, op=MPI.LOR):

        raise ValueError(
            "q and z0 must be finite vectors matching the local operator size."
        )

    if tol < 0 or max_iter < 0:

        raise ValueError("tol and max_iter must be nonnegative.")

    def norms(*vectors):

        # Compute several global infinity norms in one reduction.

        local = np.array([np.max(np.abs(v), initial=0.0) for v in vectors])

        total = np.empty_like(local)

        comm.Allreduce(local, total, op=MPI.MAX)

        return total

    def dot(x, y):

        return comm.allreduce(float(x @ y), op=MPI.SUM)

    matvec_count = 0

    cg_iterations = 0

    active_set_changes = 0

    work_count = 0

    numerical_breakdown = False

    w = M @ z + q

    matvec_count += 1

    fresh = True

    active = (z == 0.0) & (w >= 0.0)

    while work_count < max_iter:

        z_norm, w_norm, residual = norms(z, w, np.minimum(z, w))

        scale = 1.0 + z_norm + w_norm

        if residual <= tol * scale:

            if fresh:

                break

            w = M @ z + q

            matvec_count += 1

            fresh = True

            continue

        r = np.where(active, 0.0, -w)

        if norms(r)[0] <= tol * scale:

            candidates = np.where(active & (w < -tol * scale), w, np.inf)

            j = int(np.argmin(candidates)) if n else -1

            value = float(candidates[j]) if n else np.inf

            value, rank = comm.allreduce((value, comm.rank), op=MPI.MINLOC)

            if not np.isfinite(value):

                if fresh:

                    break

                w = M @ z + q

                matvec_count += 1

                fresh = True

                continue

            # Only its owning rank changes the selected constraint.

            if comm.rank == rank:

                active[j] = False

            active_set_changes += 1

            work_count += 1

            continue

        d = r.copy()

        rr = dot(r, r)

        # CG on the current free face.

        while work_count < max_iter:

            d[active] = 0.0

            Md = M @ d

            matvec_count += 1

            curvature = dot(d, Md)

            if not np.isfinite(curvature) or curvature <= 0.0:

                numerical_breakdown = True

                break

            alpha_cg = rr / curvature

            # Global feasible step length.

            decreasing = d < 0.0

            local_step = np.min(
                -z[decreasing] / d[decreasing],
                initial=np.inf,
            )

            alpha_max = comm.allreduce(float(local_step), op=MPI.MIN)

            alpha = min(alpha_cg, alpha_max)

            if alpha < 0.0 or not np.isfinite(alpha):

                numerical_breakdown = True

                break

            z += alpha * d

            w += alpha * Md

            fresh = False

            cg_iterations += 1

            work_count += 1

            z_norm = norms(z)[0]

            zero_tol = 1000.0 * eps * max(1.0, z_norm)

            if comm.allreduce(bool(np.any(z < -zero_tol)), op=MPI.LOR):

                numerical_breakdown = True

                break

            hit_boundary = np.isfinite(alpha_max) and alpha_max <= alpha_cg

            snap = z < 0.0

            if hit_boundary:

                hit = (z <= zero_tol) & decreasing

                active[hit] = True

                snap |= hit

                active_set_changes += 1

            changed = comm.allreduce(bool(np.any(z[snap] != 0.0)), op=MPI.LOR)

            z[snap] = 0.0

            if changed:

                w = M @ z + q

                matvec_count += 1

                fresh = True

            if hit_boundary:

                break

            r_new = np.where(active, 0.0, -w)

            z_norm, w_norm, r_norm = norms(z, w, r_new)

            if r_norm <= tol * (1.0 + z_norm + w_norm):

                break

            rr_new = dot(r_new, r_new)

            if not np.isfinite(rr_new) or rr_new <= 0.0:

                numerical_breakdown = True

                break

            if changed:

                break

            d *= rr_new / rr

            d += r_new

            rr = rr_new

        if numerical_breakdown:

            break

    # Compute the final residual from the actual operator action.

    if not fresh:

        w = M @ z + q

        matvec_count += 1

    z_norm, w_norm, residual = norms(z, w, np.minimum(z, w))

    rel_residual = residual / (1.0 + z_norm + w_norm)

    info = {
        "converged": bool(not numerical_breakdown and rel_residual <= tol),
        "numerical_breakdown": numerical_breakdown,
        "cg_iterations": cg_iterations,
        "active_set_changes": active_set_changes,
        "work_count": work_count,
        "matvec_count": matvec_count,
        "residual": float(residual),
        "rel_residual": float(rel_residual),
    }

    return z, w, info


def external_load(problem):
    """Assemble external data once; tc is zero in this benchmark."""

    b = assemble_vector(problem.L)

    apply_lifting(b, [problem.a], bcs=[problem.bcs])

    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

    for bc in problem.bcs:

        bc.set(b.array_w)

    return b


def run(args):
    load_fem()

    comm = MPI.COMM_WORLD
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError("This benchmark requires real double-precision PETSc")
    if not PETSc.Sys.hasExternalPackage("mumps"):
        raise RuntimeError("PETSc was built without MUMPS")

    out = Path(args.out)
    if comm.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    comm.Barrier()

    L = args.length
    times = {}
    start = MPI.Wtime()
    mesh, times["mesh_s"] = timed(
        comm,
        lambda: create_box(
            comm, [[0.0, 0.0, 0.0], [L, L, L]], args.mesh, CellType.hexahedron
        ),
    )

    def locate_u(x):
        return np.isclose(x[2], 0.0, rtol=0.0, atol=1e-10 * L)

    def locate_c(x):
        return np.isclose(x[2], L, rtol=0.0, atol=1e-10 * L)

    def locate_t(x):
        return np.isclose(x[1], L, rtol=0.0, atol=1e-10 * L) & (
            (x[0] - L / 2) ** 2 + (x[2] - L / 2) ** 2 <= (0.2 * L) ** 2
        )

    options = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "mat_mumps_icntl_35": 2 if args.mode == "blr" else 0,
    }
    if args.mode == "blr":
        options["mat_mumps_cntl_7"] = args.blr_tol

    result, times["forms_s"] = timed(
        comm,
        lambda: problem_setup(
            mesh,
            ("Lagrange", 1),
            {"E": args.E, "nu": args.nu},
            locate_u,
            locate_t,
            locate_c,
            t0=[0.0, 0.0, args.traction_z],
            petsc_options=options,
        ),
    )
    problem, mt, _, _, _ = result
    Sc, times["operator_setup_s"] = timed(comm, lambda: Sc_nn(problem, mt))
    times.update(Sc.times)

    V = problem.u.function_space
    x_c = V.tabulate_dof_coordinates()[Sc.dofs_c, : Sc.gdim]
    r2 = (x_c[:, 0] - L / 2) ** 2 + (x_c[:, 1] - L / 2) ** 2
    g0 = r2 / (2.0 * args.radius) - args.indentation

    b, times["load_assembly_s"] = timed(comm, lambda: external_load(problem))
    u_t = Function(V, name="u_t")
    times["external_factor_s"] = 0.0
    times["external_solve_s"] = 0.0
    # PETSc cannot MatSolve() a parallel MUMPS factor in Schur mode.
    # A zero external load has exactly zero displacement; otherwise use a
    # separate full-system factor (without Schur indices) for this one solve.
    if b.norm() != 0.0:
        ext_ksp = PETSc.KSP().create(comm)
        try:
            ext_ksp.setType("preonly")
            ext_pc = ext_ksp.getPC()
            ext_pc.setType("lu")
            ext_pc.setFactorSolverType("mumps")
            ext_ksp.setOperators(Sc.K)
            ext_ksp.setErrorIfNotConverged(True)
            _, times["external_factor_s"] = timed(comm, ext_ksp.setUp)
            _, times["external_solve_s"] = timed(
                comm, lambda: ext_ksp.solve(b, u_t.x.petsc_vec)
            )
        finally:
            ext_ksp.destroy()
    uc_t = u_t.x.array.reshape(-1, Sc.gdim)[Sc.dofs_c]
    g_t = g0 - np.sum(uc_t * Sc.normals, axis=1)

    gap_scale = args.indentation
    force_scale = args.E * L * gap_scale / Sc.nc
    M = ScaledOperator(Sc, force_scale / gap_scale)
    (z, w, info), times["gpcg_s"] = timed(
        comm, lambda: gpcg(M, g_t / gap_scale, tol=args.tol, max_iter=args.max_iter)
    )
    fc_n, g = force_scale * z, gap_scale * w
    times["pipeline_s"] = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)

    probe = 1.0 + 0.2 * np.cos(2.0 * np.pi * x_c[:, 0] / L)
    for _ in range(args.warmup):
        Sc @ probe
    samples = []
    for _ in range(args.batches):
        _, seconds = timed(comm, lambda: [Sc @ probe for _ in range(args.matvecs)])
        samples.append(seconds / args.matvecs)
    times["matvec_s"] = statistics.median(samples)

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = rss / (1024.0**2 if sys.platform == "darwin" else 1024.0)
    rss_all = comm.allgather(rss_mib)

    pieces = comm.gather(np.column_stack((x_c, fc_n, g, g0)), root=0)
    if comm.rank == 0:
        contact = np.vstack(pieces)
        order = np.lexsort((contact[:, 2], contact[:, 1], contact[:, 0]))
        contact = contact[order]
        np.savez(
            out / f"contact_{args.mode}.npz",
            x=contact[:, :3],
            fc_n=contact[:, 3],
            g=contact[:, 4],
            g0=contact[:, 5],
        )
        result = {
            "mode": args.mode,
            "blr_tol": args.blr_tol if args.mode == "blr" else None,
            "ranks": comm.size,
            "mesh": args.mesh,
            "model": {
                "length": L,
                "E": args.E,
                "nu": args.nu,
                "radius": args.radius,
                "indentation": args.indentation,
                "traction_z": args.traction_z,
            },
            "ndofs": V.dofmap.index_map.size_global * V.dofmap.index_map_bs,
            "nc": Sc.nc,
            "schur_shape": [Sc.gdim * Sc.nc] * 2,
            "schur_storage": "dense centralized",
            "external_solver": (
                "separate full-system MUMPS factor"
                if times["external_factor_s"]
                else "zero-load shortcut"
            ),
            "times": times,
            "gpcg": info,
            "dense_schur_mib": Sc.Kc.nbytes / (1024.0**2),
            "rss_peak_max_mib": max(rss_all),
            "rss_peak_sum_mib": sum(rss_all),
        }
        (out / f"result_{args.mode}.json").write_text(json.dumps(result, indent=2))
        print(
            f"{args.mode}: ndofs={result['ndofs']} nc={Sc.nc} "
            f"schur={times['schur_build_s']:.3f}s "
            f"Kc_LU={times['kc_lu_s']:.3f}s "
            f"GPCG={times['gpcg_s']:.3f}s "
            f"matvec={times['matvec_s']:.6f}s "
            f"converged={info['converged']}",
            flush=True,
        )

        other = "blr" if args.mode == "dense" else "dense"
        other_path = out / f"result_{other}.json"
        if other_path.exists():
            previous = json.loads(other_path.read_text())
            if (
                previous["mesh"] == result["mesh"]
                and previous["ranks"] == result["ranks"]
                and previous["ndofs"] == result["ndofs"]
                and previous["nc"] == result["nc"]
                and previous["model"] == result["model"]
            ):
                dense = result if args.mode == "dense" else previous
                blr = result if args.mode == "blr" else previous
                with (
                    np.load(out / "contact_dense.npz") as a,
                    np.load(out / "contact_blr.npz") as c,
                ):
                    same_x = a["x"].shape == c["x"].shape and np.allclose(
                        a["x"], c["x"], rtol=0.0, atol=1e-11 * L
                    )
                    force_rel = (
                        float(
                            np.linalg.norm(c["fc_n"] - a["fc_n"])
                            / max(np.linalg.norm(a["fc_n"]), np.finfo(float).tiny)
                        )
                        if same_x
                        else None
                    )
                    gap_scaled = (
                        float(np.max(np.abs(c["g"] - a["g"]), initial=0.0) / gap_scale)
                        if same_x
                        else None
                    )
                keys = (
                    "schur_build_s",
                    "schur_copy_s",
                    "kc_lu_s",
                    "external_factor_s",
                    "external_solve_s",
                    "gpcg_s",
                    "matvec_s",
                    "pipeline_s",
                )
                comparison = {
                    "mesh": args.mesh,
                    "ranks": comm.size,
                    "dense": {key: dense["times"][key] for key in keys},
                    "mumps_blr": {key: blr["times"][key] for key in keys},
                    "dense_over_blr": {
                        key: dense["times"][key] / blr["times"][key]
                        for key in keys
                        if blr["times"][key] > 0
                    },
                    "force_rel_l2": force_rel,
                    "gap_scaled_linf": gap_scaled,
                    "rss_peak_max_mib": [
                        dense["rss_peak_max_mib"],
                        blr["rss_peak_max_mib"],
                    ],
                }
                (out / "comparison.json").write_text(json.dumps(comparison, indent=2))
                print(
                    f"dense vs BLR: force rel L2={force_rel}; "
                    f"gap scaled Linf={gap_scaled}; "
                    f"Schur time ratio={comparison['dense_over_blr']['schur_build_s']:.3g}"
                )

    b.destroy()
    Sc.destroy()
    return 0 if info["converged"] else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("dense", "blr"), required=True)
    p.add_argument("--blr-tol", type=float, default=1e-8)
    p.add_argument("--mesh", nargs=3, type=int, default=[20, 20, 5])
    p.add_argument("--length", type=float, default=1.0)
    p.add_argument("--E", type=float, default=1e9)
    p.add_argument("--nu", type=float, default=0.3)
    p.add_argument("--radius", type=float, default=2.0)
    p.add_argument("--indentation", type=float, default=0.002)
    p.add_argument("--traction-z", type=float, default=0.0)
    p.add_argument("--tol", type=float, default=1e-9)
    p.add_argument("--max-iter", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--matvecs", type=int, default=20)
    p.add_argument("--batches", type=int, default=3)
    p.add_argument("--out", default="results/schur")
    args = p.parse_args()
    if (
        min(args.mesh) < 1
        or args.length <= 0
        or args.E <= 0
        or not -1 < args.nu < 0.5
        or args.radius <= 0
        or args.indentation <= 0
        or args.blr_tol <= 0
        or args.tol <= 0
        or args.max_iter < 1
        or args.matvecs < 1
        or args.batches < 1
        or args.warmup < 0
    ):
        p.error("Invalid mesh, material, tolerance or benchmark parameters")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
