import operator

import numpy as np
from mpi4py import MPI
from scipy.linalg import cho_solve, cholesky, solve_triangular


class NystromPreconditioner:
    def __init__(self, M, rank=32, seed=0):
        self.M = M
        self.comm = M.comm
        self.nc_loc = M.nc_loc
        rank, seed = operator.index(rank), operator.index(seed)
        if rank < 1 or seed < 0:
            raise ValueError("rank must be positive and seed nonnegative.")

        self.comm.Barrier()
        start = MPI.Wtime()
        nc = self.comm.allreduce(self.nc_loc, op=MPI.SUM)
        k = min(rank, nc)
        self.setup_matvecs = k
        self.active = None
        self.Vf = None
        self.L = None
        self.tau = 1.0
        self.V = np.empty((self.nc_loc, 0))
        self.rank = 0

        if k:
            rng = np.random.default_rng(np.random.SeedSequence([seed, self.comm.rank]))
            omega, _ = self._qr(rng.standard_normal((self.nc_loc, k)))
            Y = np.empty_like(omega)
            for j in range(k):
                y = np.asarray(M @ omega[:, j])
                invalid = (
                    y.shape != (self.nc_loc,)
                    or np.iscomplexobj(y)
                    or not np.all(np.isfinite(y))
                )
                if self.comm.allreduce(invalid, op=MPI.LOR):
                    raise ValueError("M must return finite real local vectors.")
                Y[:, j] = y

            G = self._sum(omega.T @ Y)
            if np.linalg.norm(G - G.T) > 1e-8 * np.linalg.norm(G):
                raise ValueError("The sampled operator is not symmetric enough for CG.")

            norm_Y = np.sqrt(self.comm.allreduce(float(np.sum(Y * Y)), op=MPI.SUM))
            shift = np.finfo(float).eps * norm_Y
            Y += shift * omega
            G = 0.5 * (G + G.T) + shift * self._sum(omega.T @ omega)
            try:
                L = cholesky(G, lower=True, check_finite=True)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    "The Nyström sketch is not SPD; check M and BLR accuracy."
                ) from error

            B = solve_triangular(L, Y.T, lower=True, check_finite=False).T
            Q, R = self._qr(B)
            U, sigma, _ = np.linalg.svd(R, full_matrices=False)
            lam = np.maximum(sigma * sigma - shift, 0.0)
            keep = lam > max(10.0 * np.finfo(float).eps * lam[0], np.finfo(float).tiny)
            if not np.any(keep):
                raise ValueError(
                    "The sketch contains no numerically positive eigenvalues."
                )

            lam = lam[keep]
            self.rank = lam.size
            self.tau = float(lam[-1])
            self.V = np.ascontiguousarray((Q @ U[:, keep]) * np.sqrt(lam - self.tau))

        self.setup_s = self.comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)

    def _sum(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        out = np.empty_like(x)
        self.comm.Allreduce(x, out, op=MPI.SUM)
        return out

    def _qr(self, X):
        Q, R = np.linalg.qr(X, mode="reduced")
        blocks = self.comm.allgather(R)
        Qr, R = np.linalg.qr(np.vstack(blocks), mode="reduced")
        start = sum(block.shape[0] for block in blocks[: self.comm.rank])
        return Q @ Qr[start : start + Q.shape[1]], R

    def set_active(self, active):
        active = np.asarray(active, dtype=bool)
        if self.comm.allreduce(active.shape != (self.nc_loc,), op=MPI.LOR):
            raise ValueError("The active mask must match the local contact layout.")
        changed = self.active is None or not np.array_equal(active, self.active)
        if not self.comm.allreduce(changed, op=MPI.LOR):
            return
        self.active = active.copy()
        self.Vf = self.V[~active]
        if self.rank:
            G = self._sum(self.Vf.T @ self.Vf)
            G.flat[:: self.rank + 1] += self.tau
            self.L = cholesky(G, lower=True, check_finite=False)

    def apply(self, r):
        if self.active is None:
            raise RuntimeError("Call set_active before applying the preconditioner.")
        s = np.zeros_like(r)
        rf = r[~self.active]
        if self.rank:
            rhs = self._sum(self.Vf.T @ rf)
            a = cho_solve((self.L, True), rhs, check_finite=False)
            s[~self.active] = (rf - self.Vf @ a) / self.tau
        else:
            s[~self.active] = rf
        return s


def gpcg(M, q, tol=1e-8, max_iter=10000, z0=None, preconditioner=None):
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

    if not np.isfinite(tol) or tol < 0 or max_iter < 0:
        raise ValueError(
            "tol must be finite and nonnegative; max_iter must be nonnegative."
        )
    if preconditioner is not None and preconditioner.M is not M:
        raise ValueError("Build the preconditioner from the same M passed to gpcg.")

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
    profile = {
        "cg_s": 0.0,
        "matvec_cg_s": 0.0,
        "matvec_other_s": 0.0,
        "preconditioner_s": 0.0,
    }
    preconditioner_applications = 0
    preconditioner_fallbacks = 0
    use_preconditioner = preconditioner is not None

    def apply(x, in_cg=False):
        # No additional MPI collective in this fine-grained timer.
        nonlocal matvec_count
        start = MPI.Wtime()
        y = M @ x
        profile["matvec_cg_s" if in_cg else "matvec_other_s"] += MPI.Wtime() - start
        matvec_count += 1
        return y

    def precondition(r):
        nonlocal preconditioner_applications
        start = MPI.Wtime()
        s = preconditioner.apply(r)
        profile["preconditioner_s"] += MPI.Wtime() - start
        preconditioner_applications += 1
        return s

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

        phase_preconditioned = use_preconditioner
        if phase_preconditioned:
            start = MPI.Wtime()
            preconditioner.set_active(active)
            profile["preconditioner_s"] += MPI.Wtime() - start
            s = precondition(r)
            rho = dot(r, s)
            invalid = not np.all(np.isfinite(s)) or not np.isfinite(rho) or rho <= 0.0
            infeasible = np.any((z == 0.0) & (s < 0.0))
            invalid = comm.allreduce(invalid, op=MPI.LOR)
            infeasible = comm.allreduce(infeasible, op=MPI.LOR)
            if invalid or infeasible:
                phase_preconditioned = False
                preconditioner_fallbacks += 1
                if invalid:
                    use_preconditioner = False

        if not phase_preconditioned:
            s = r.copy()
            rho = dot(r, r)
        d = s.copy()

        # CG on the current free face.
        cg_start = MPI.Wtime()
        while work_count < max_iter:
            d[active] = 0.0

            Md = apply(d, in_cg=True)
            curvature = dot(d, Md)

            if not np.isfinite(curvature) or curvature <= 0.0:
                numerical_breakdown = True
                break

            alpha_cg = rho / curvature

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

            if changed:
                break

            s_new = precondition(r_new) if phase_preconditioned else r_new
            rho_new = dot(r_new, s_new)
            invalid = (
                not np.all(np.isfinite(s_new))
                or not np.isfinite(rho_new)
                or rho_new <= 0.0
            )
            if comm.allreduce(invalid, op=MPI.LOR):
                if phase_preconditioned:
                    use_preconditioner = False
                    preconditioner_fallbacks += 1
                else:
                    numerical_breakdown = True
                break

            d *= rho_new / rho
            d += s_new
            rho = rho_new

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
        "preconditioner_applications": preconditioner_applications,
        "preconditioner_fallbacks": preconditioner_fallbacks,
        "preconditioner_rank": 0 if preconditioner is None else preconditioner.rank,
        "preconditioner_setup_s": (
            0.0 if preconditioner is None else preconditioner.setup_s
        ),
        "preconditioner_setup_matvecs": (
            0 if preconditioner is None else preconditioner.setup_matvecs
        ),
        "residual": float(residual),
        "rel_residual": float(rel_residual),
        "local_times": profile,
    }

    return z, w, info
