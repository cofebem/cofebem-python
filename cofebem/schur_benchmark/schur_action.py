"""Kc actions and selected blocks without allocating a dense Kc."""
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc


class SchurAction:
    def __init__(self, K, local_c, comm, measure, backend='mumps', block=32):
        self.comm, self.block = comm, block
        self.nrhs = self.sample_rhs = self.entry_rhs = 0
        self.apply_calls = self.entry_calls = 0
        self.counts = np.array(comm.allgather(len(local_c)), dtype=np.int64)
        self.offsets = np.r_[0, np.cumsum(self.counts)]
        self.n = int(self.offsets[-1])
        lo, hi = K.getOwnershipRange()
        self.cpos = np.asarray(local_c-lo, dtype=np.int64)
        interior = np.setdiff1d(np.arange(lo, hi, dtype=PETSc.IntType), local_c)
        self.ipos = np.asarray(interior-lo, dtype=np.int64)

        def setup():
            ii = PETSc.IS().createGeneral(interior, comm=comm)
            cc = PETSc.IS().createGeneral(np.asarray(local_c, dtype=PETSc.IntType), comm=comm)
            try:
                self.Kii = K.createSubMatrix(ii, ii)
                self.Kic = K.createSubMatrix(ii, cc)
                self.Kci = K.createSubMatrix(cc, ii)
                self.Kcc = K.createSubMatrix(cc, cc)
            finally:
                ii.destroy(); cc.destroy()
            self.ksp = PETSc.KSP().create(comm)
            self.ksp.setType('preonly')
            pc = self.ksp.getPC()
            pc.setType('lu')
            pc.setFactorSolverType(backend)
            self.ksp.setOperators(self.Kii)
            self.ksp.setErrorIfNotConverged(True)
            self.ksp.setUp()
            self.x = self.Kcc.createVecRight()
            self.y = self.Kcc.createVecLeft()
            self.corr = self.y.duplicate()
            self.b = self.Kii.createVecLeft()
            self.u = self.Kii.createVecRight()
        measure('interior_setup_s', setup)

    def _apply(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != self.n:
            raise ValueError('Schur callback expects an n-by-nrhs array.')
        out = np.empty_like(x)
        lo, hi = self.offsets[self.comm.rank:self.comm.rank+2]
        for j in range(x.shape[1]):
            self.x.array[:] = x[lo:hi, j]
            self.Kic.mult(self.x, self.b)
            self.ksp.solve(self.b, self.u)
            self.Kcc.mult(self.x, self.y)
            self.Kci.mult(self.u, self.corr)
            self.y.axpy(-1.0, self.corr)
            out[:, j] = np.concatenate(self.comm.allgather(self.y.array_r.copy()))
        self.nrhs += x.shape[1]
        self.apply_calls += 1
        return out

    def apply(self, x):
        self.sample_rhs += x.shape[1]
        return self._apply(x)

    def extract(self, I, J):
        I, J = np.asarray(I, dtype=np.int64), np.asarray(J, dtype=np.int64)
        out = np.empty((len(I), len(J)), dtype=np.float64)
        for lo in range(0, len(J), self.block):
            ids = J[lo:lo+self.block]
            basis = np.zeros((self.n, len(ids)), dtype=np.float64)
            basis[ids, np.arange(len(ids))] = 1.0
            out[:, lo:lo+len(ids)] = self._apply(basis)[I]
        self.entry_rhs += len(J)
        self.entry_calls += 1
        return out

    def condense(self, b):
        """Return bc - Kci Kii^{-1} bi in rank-ordered contact layout."""
        local = b.array_r
        self.b.array[:] = local[self.ipos]
        self.ksp.solve(self.b, self.u)
        self.Kci.mult(self.u, self.corr)
        red = local[self.cpos] - self.corr.array_r
        return np.concatenate(self.comm.allgather(red))

    def stats(self):
        return dict(interior_rhs=self.nrhs, sample_rhs=self.sample_rhs,
                    entry_rhs=self.entry_rhs, operator_calls=self.apply_calls,
                    entry_calls=self.entry_calls)

    def close(self):
        self.ksp.destroy()
        for x in (self.x,self.y,self.corr,self.b,self.u,self.Kii,self.Kic,self.Kci,self.Kcc):
            x.destroy()
