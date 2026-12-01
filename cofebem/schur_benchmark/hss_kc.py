"""STRUMPACK HSS Kc: construction, ULV factorization and collective solve."""

import numpy as np
from mpi4py import MPI


class HssKc:
    def __init__(self, a, action, perm, comm, measure, args):
        try:
            import strumpack_hss
        except ImportError as exc:
            raise ImportError(
                "Build the supplied strumpack_hss C++ module; see README.md."
            ) from exc
        self.comm, self.perm = comm, np.asarray(perm, dtype=np.int64)
        self.n = len(perm)
        self.h = strumpack_hss.HSS(
            self.n,
            comm.py2f(),
            args.hss_tol,
            args.hss_atol,
            args.hss_leaf,
            args.hss_max_rank,
        )
        if action is None:

            def compress():
                dense = (
                    np.ascontiguousarray(a[np.ix_(perm, perm)])
                    if comm.rank == 0
                    else np.empty((0, 0))
                )
                self.h.from_dense(dense)

            measure("hss_compress_s", compress)
        else:

            def multiply(x):
                rank_order = np.empty_like(x)
                rank_order[self.perm] = x
                return np.ascontiguousarray(action.apply(rank_order)[self.perm])

            def extract(I, J):
                return np.ascontiguousarray(action.extract(self.perm[I], self.perm[J]))

            measure("hss_compress_s", lambda: self.h.from_callbacks(multiply, extract))
        self.stats = self.h.stats()
        if not self.stats["compressed"]:
            raise RuntimeError(
                "HSS compression did not finish; inspect the rank cap and native solver output."
            )
        measure("kc_factor_s", self.h.factor)
        self.stats.update(self.h.stats())
        self.stats["hss_rank_cap_reached"] = (
            self.stats.get("hss_max_rank", 0) >= args.hss_max_rank
        )
        self.stats["kc_solver"] = "STRUMPACK HSS/ULV"
        self.stats["dense_kc_formed"] = action is None

    def solve(self, rhs):
        # Only O(n) RHS buffers are replicated in this solve.
        ordered = np.empty(self.n, dtype=np.float64)
        if self.comm.rank == 0:
            ordered[:] = rhs[self.perm]
        self.comm.Bcast(ordered, root=0)
        result = self.h.solve(ordered)
        if self.comm.rank == 0:
            x = np.empty(self.n, dtype=np.float64)
            x[self.perm] = result
            return x
        return None

    def close(self):
        self.h.close()  # Collective; run before MPI finalization.
