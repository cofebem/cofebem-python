import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import fem as F
from measure import kd_order


class Sc_nn:
    def __init__(self, problem, mt, measure, args):
        self.problem, self.K, self.ksp = problem, problem.A, problem.solver
        V = problem.u.function_space
        self.comm, self.gdim = V.mesh.comm, V.mesh.geometry.dim
        self.profile, self.action = None, None
        self.measure, self.case = measure, args.case
        dofs, normals = measure('normals_s', lambda: F.boundary_normals(problem, mt, 2))
        owned = dofs < V.dofmap.index_map.size_local
        self.dofs_c, self.normals = dofs[owned], np.ascontiguousarray(normals[owned])
        self.nc_loc = len(self.dofs_c)
        self.counts = np.asarray(self.comm.allgather(self.nc_loc), dtype=np.int64)
        self.nc, self.dtype = int(self.counts.sum()), np.dtype(np.float64)
        self.shape = (self.nc, self.nc)
        if self.nc == 0 or V.dofmap.index_map_bs != self.gdim:
            raise ValueError('Expected owned contact nodes in a blocked vector Lagrange space.')
        nodes = V.dofmap.index_map.local_to_global(self.dofs_c.astype(np.int32))
        self.local_c = np.asarray((self.gdim*nodes[:,None]+np.arange(self.gdim)).ravel(), dtype=PETSc.IntType)
        global_c = np.concatenate(self.comm.allgather(self.local_c))
        if len(np.unique(global_c)) != self.gdim*self.nc:
            raise ValueError('Contact DOFs are not uniquely owned.')
        self.n = len(global_c)
        self.ccounts = self.gdim*self.counts
        self.displs = np.r_[0,np.cumsum(self.ccounts)[:-1]]
        self.rhs = np.empty(self.n) if self.comm.rank == 0 else None
        self.uc = np.empty(self.gdim*self.nc_loc)
        coords = V.tabulate_dof_coordinates()[self.dofs_c,:self.gdim]
        global_x = np.concatenate(self.comm.allgather(coords))
        order = kd_order(global_x)
        perm = (self.gdim*order[:,None]+np.arange(self.gdim)).ravel()
        self.build_stats = {}

        def assemble():
            self.K.zeroEntries()
            F.assemble_matrix(self.K, problem.a, bcs=problem.bcs)
            self.K.assemble()
        measure('assembly_s', assemble)
        a = None
        if args.case == 'hss-mf':
            from schur_action import SchurAction
            self.action = SchurAction(self.K, self.local_c, self.comm, measure,
                                      args.interior_solver, args.rhs_block)
        else:
            from petsc_schur import set_schur_indices, copy_schur
            def build():
                self.ksp.setOperators(self.K)
                self.ksp.setErrorIfNotConverged(True)
                pc = self.ksp.getPC()
                pc.setFactorSetUpSolverType()
                if pc.getFactorSolverType() != 'mumps':
                    raise ValueError('Dense Schur extraction requires PETSc MUMPS.')
                set_schur_indices(pc.getFactorMatrix(), global_c, self.comm)
                self.ksp.setUp()
            measure('schur_build_s', build)
            factor = self.ksp.getPC().getFactorMatrix()
            self.build_stats['schur_icntl35'] = int(factor.getMumpsIcntl(35))
            a = measure('schur_copy_s', lambda: copy_schur(factor, self.n, self.comm))
            finite = self.comm.bcast(bool(np.all(np.isfinite(a))) if self.comm.rank == 0 else None, root=0)
            if not finite:
                raise RuntimeError('MUMPS returned nonfinite Schur entries.')
            measure.snapshot('after_schur_copy')
            # The complete-K partial factors are no longer needed for contact.
            del factor
            measure('release_s', self.ksp.reset)
        measure.snapshot('source_ready')
        if args.case in ('dense','blr','blr-schur'):
            from mumps_kc import MumpsKc
            self.solver = MumpsKc(a,self.n,self.comm,measure,args.case=='blr',args.blr_tol)
        else:
            from hss_kc import HssKc
            self.solver = HssKc(a,self.action,perm,self.comm,measure,args)
        del a
        self.dense_kc_mib = 0.0 if args.case=='hss-mf' else 8.0*self.n*self.n/2**20
        measure.snapshot('kc_ready')
        if self.action is not None:
            self.build_stats.update(self.action.stats())

    def __matmul__(self, force):
        rhs = np.ascontiguousarray(np.asarray(force)[:,None]*self.normals).ravel()
        t = MPI.Wtime()
        self.comm.Gatherv(rhs, [self.rhs,self.ccounts,self.displs,MPI.DOUBLE] if self.comm.rank==0 else None, root=0)
        t1 = MPI.Wtime()
        x = self.solver.solve(self.rhs)
        t2 = MPI.Wtime()
        self.comm.Scatterv([x,self.ccounts,self.displs,MPI.DOUBLE] if self.comm.rank==0 else None,self.uc,root=0)
        if self.profile is not None:
            self.profile['kc_solve_s'] += t2-t1
            self.profile['contact_comm_s'] += t1-t+MPI.Wtime()-t2
        return np.sum(self.uc.reshape(-1,self.gdim)*self.normals,axis=1)

    def external(self, b):
        if b.norm() == 0.0:
            return np.zeros(self.nc_loc)
        if self.action is not None:
            def solve():
                rhs = self.action.condense(b)
                x = self.solver.solve(rhs if self.comm.rank==0 else None)
                self.comm.Scatterv([x,self.ccounts,self.displs,MPI.DOUBLE] if self.comm.rank==0 else None,self.uc,root=0)
                return np.sum(self.uc.reshape(-1,self.gdim)*self.normals,axis=1)
            return self.measure('external_solve_s', solve)
        ksp = PETSc.KSP().create(self.comm)
        u = self.K.createVecRight()
        try:
            ksp.setType('preonly'); ksp.getPC().setType('lu')
            ksp.getPC().setFactorSolverType('mumps')
            ksp.setOperators(self.K); ksp.setErrorIfNotConverged(True)
            self.measure('external_factor_s', ksp.setUp)
            self.measure('external_solve_s', lambda: ksp.solve(b,u))
            return np.sum(u.array_r.reshape(-1,self.gdim)[self.dofs_c]*self.normals,axis=1)
        finally:
            u.destroy(); ksp.destroy()

    def close(self):
        self.solver.close()
        if self.action is not None:
            self.action.close()
