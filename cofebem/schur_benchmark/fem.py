"""FEM setup and the existing GPCG algorithm, with local timing counters."""
import numpy as np


def load_fem():
    # The sweep parent must not initialize MPI before launching mpirun.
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


class ScaledOperator:
    def __init__(self, M, factor):
        self.M = M
        self.factor = factor
        self.comm = M.comm
        self.nc_loc = M.nc_loc

    def __matmul__(self, z):
        return self.factor * (self.M @ z)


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
    profile = {"cg_s": 0.0, "matvec_cg_s": 0.0, "matvec_other_s": 0.0}

    def apply(x, in_cg=False):
        # No additional MPI collective in this fine-grained timer.
        nonlocal matvec_count
        start = MPI.Wtime()
        y = M @ x
        profile["matvec_cg_s" if in_cg else "matvec_other_s"] += MPI.Wtime() - start
        matvec_count += 1
        return y

    w = apply(z) + q
    fresh = True

    active = (z == 0.0) & (w >= 0.0)

    while work_count < max_iter:
        z_norm, w_norm, residual = norms(z, w, np.minimum(z, w))
        scale = 1.0 + z_norm + w_norm

        if residual <= tol * scale:
            if fresh:
                break

            w = apply(z) + q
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

                w = apply(z) + q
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
        cg_start = MPI.Wtime()
        while work_count < max_iter:
            d[active] = 0.0

            Md = apply(d, in_cg=True)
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
                w = apply(z, in_cg=True) + q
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

        profile["cg_s"] += MPI.Wtime() - cg_start
        if numerical_breakdown:
            break

    # Compute the final residual from the actual operator action.
    if not fresh:
        w = apply(z) + q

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
        "local_times": profile,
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
