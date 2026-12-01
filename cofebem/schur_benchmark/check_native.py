"""Small MPI integration checks to run on the target solver installation.

mpirun -n 1 python check_native.py --backend mumps
mpirun -n 4 python check_native.py --backend mumps
mpirun -n 1 python check_native.py --backend hss
mpirun -n 3 python check_native.py --backend hss

Uses small analytic matrices and NumPy only as an independent test reference.
These checks are separate processes and do not enter benchmark measurements.
"""
import argparse
import traceback
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from measure import Measure, kd_order


def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=('mumps','hss'),required=True)
    p.add_argument('--interior-solver',choices=('mumps','strumpack'),default='mumps')
    args=p.parse_args();comm=MPI.COMM_WORLD;measure=Measure(comm)
    n=81
    K=PETSc.Mat().createAIJ([n,n],nnz=3,comm=comm)
    lo,hi=K.getOwnershipRange()
    for i in range(lo,hi):
        cols=np.arange(max(0,i-1),min(n,i+2),dtype=PETSc.IntType)
        K.setValues(i,cols,np.where(cols==i,3.,-1.))
    K.assemble()
    # Reverse each local contact list to exercise all ordering conversions.
    local_c=np.arange(lo,hi,dtype=PETSc.IntType)
    local_c=local_c[local_c%3==0][::-1].copy()
    C=np.concatenate(comm.allgather(local_c));I=np.setdiff1d(np.arange(n),C)
    dense=3*np.eye(n)-np.eye(n,k=1)-np.eye(n,k=-1)
    exact=dense[np.ix_(C,C)]-dense[np.ix_(C,I)]@np.linalg.solve(dense[np.ix_(I,I)],dense[np.ix_(I,C)])
    b=1.+np.sin(np.arange(len(C)))

    def check_solve(solver):
        for rhs in (b,b[::-1].copy(),np.ones(len(C))):
            x=solver.solve(rhs if comm.rank==0 else None)
            err=np.linalg.norm(exact@x-rhs)/np.linalg.norm(rhs) if comm.rank==0 else None
            err=comm.bcast(err,root=0)
            if not np.isfinite(err) or err>1e-7:raise AssertionError(f'Relative Kc residual {err}')
        solver.close()

    if args.backend=='mumps':
        from petsc_schur import set_schur_indices,copy_schur
        from mumps_kc import MumpsKc
        for blr in (False,True):
            ksp=PETSc.KSP().create(comm);ksp.setType('preonly')
            pc=ksp.getPC();pc.setType('lu');pc.setFactorSolverType('mumps')
            ksp.setOperators(K);ksp.setErrorIfNotConverged(True);pc.setFactorSetUpSolverType()
            f=pc.getFactorMatrix();f.setMumpsIcntl(35,2 if blr else 0);f.setMumpsCntl(7,1e-10)
            set_schur_indices(f,C,comm);ksp.setUp()
            a=copy_schur(f,len(C),comm)
            if comm.rank==0:np.testing.assert_allclose(a,exact,rtol=1e-8,atol=1e-9)
            del f;ksp.destroy()
            solver=MumpsKc(a,len(C),comm,measure,blr,1e-10);check_solve(solver)
    else:
        from hss_kc import HssKc
        from schur_action import SchurAction
        args.hss_tol=1e-10;args.hss_atol=0.;args.hss_leaf=4;args.hss_max_rank=len(C)
        # The spatial permutation is deliberately different from rank order.
        coords=np.column_stack((C%9,C//9,np.zeros(len(C))))
        perm=kd_order(coords)
        check_solve(HssKc(exact if comm.rank==0 else None,None,perm,comm,measure,args))
        action=SchurAction(K,local_c,comm,measure,args.interior_solver,block=5)
        test=np.column_stack((b,b[::-1]))
        np.testing.assert_allclose(action.apply(test),exact@test,rtol=1e-12,atol=1e-12)
        ii=np.array([1,3,5]);jj=np.array([0,2,4,6])
        np.testing.assert_allclose(action.extract(ii,jj),exact[np.ix_(ii,jj)],rtol=1e-12,atol=1e-12)
        rhs=K.createVecLeft();rhs.array[:]=np.cos(np.arange(lo,hi))
        reduced=action.condense(rhs)
        full=np.cos(np.arange(n))
        expected=full[C]-dense[np.ix_(C,I)]@np.linalg.solve(dense[np.ix_(I,I)],full[I])
        np.testing.assert_allclose(reduced,expected,rtol=1e-12,atol=1e-12)
        rhs.destroy()
        solver=HssKc(None,action,perm,comm,measure,args)
        check_solve(solver)
        work=action.stats()
        assert work['interior_rhs']==work['sample_rhs']+work['entry_rhs']
        action.close()
    K.destroy()
    if comm.rank==0:print(f'PASS: {args.backend} native integration on {comm.size} rank(s)',flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc()
        if MPI.COMM_WORLD.size>1:MPI.COMM_WORLD.Abort(1)
        raise
