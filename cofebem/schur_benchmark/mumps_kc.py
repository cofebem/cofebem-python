"""Distributed mumps4py factorization of an explicitly supplied Kc."""
import numpy as np
from mpi4py import MPI


class MumpsKc:
    def __init__(self, a, n, comm, measure, blr=False, tol=1e-8):
        from mumps4py.mumps_solver import MumpsSolver
        self.comm, self.n = comm, n
        self.solver = MumpsSolver(system='double', sym=0, par=1,
                                  verbose=False, mpi_comm=comm)
        s = self.solver
        s.set_icntl(18, 3)  # Distributed assembled COO, 1-based indices.
        s.set_icntl(20, 0)  # Dense centralized RHS.
        s.set_icntl(21, 0)  # Centralized solution.
        s.set_icntl(10, 0)  # Fixed linear action: no adaptive refinement.
        s.set_icntl(35, 2 if blr else 0)
        if blr:
            s.set_cntl(7, tol)  # Absolute dropping threshold, not HSS rel_tol.

        def setup():
            counts = np.array([n // comm.size + (i < n % comm.size)
                               for i in range(comm.size)], dtype=np.int64)
            starts = np.r_[0, np.cumsum(counts)]
            sizes = counts * n
            if np.max(sizes, initial=0) > np.iinfo(np.int32).max or n*n > np.iinfo(np.int32).max:
                raise ValueError('Dense Kc exceeds this Scatterv implementation limit; use hss-mf.')
            local = np.empty((int(counts[comm.rank]), n), dtype=np.float64)
            send = [a, sizes.astype(np.int32), (starts[:-1]*n).astype(np.int32), MPI.DOUBLE] if comm.rank == 0 else None
            comm.Scatterv(send, local, root=0)
            itype = s.int_size
            self.ir = np.repeat(np.arange(starts[comm.rank]+1, starts[comm.rank+1]+1,
                                          dtype=itype), n)
            self.jc = np.tile(np.arange(1, n+1, dtype=itype), len(local))
            self.a = local.ravel()
            s.set_rcd_distributed(self.ir, self.jc, self.a, n)
            # Register the RHS buffer ONCE: mumps4py retains passed arrays.
            self.rhs = np.empty(n, dtype=np.float64) if comm.rank == 0 else None
            s.struct.nrhs = 1
            s.struct.lrhs = n
            if comm.rank == 0:
                s.set_rhs_centralized(self.rhs)
        measure('kc_input_s', setup)
        measure('kc_analysis_s', s.analyze)
        measure('kc_factor_s', s.factorize)
        self.stats = {
            'kc_solver': 'mumps4py', 'kc_blr': blr,
            'input_coo_local_mib': (self.ir.nbytes+self.jc.nbytes+self.a.nbytes)/2**20,
            # Raw MUMPS statistics: keep native definitions/units in the manual.
            'mumps_infog': list(map(int, s.struct.infog)),
            'mumps_rinfog': list(map(float, s.struct.rinfog)),
        }

    def solve(self, rhs):
        if self.comm.rank == 0:
            self.rhs[:] = rhs
        self.solver.solve()  # Collective on ALL MPI ranks, factors reused.
        return self.rhs

    def close(self):
        if self.solver is not None:
            self.solver(-2)
            self.solver.struct = None  # Avoid a second collective in __del__.
            self.solver = None
