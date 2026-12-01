"""Checks needing only NumPy/SciPy/Matplotlib. No native-solver verification.

Run: python check_local.py --plots /tmp/schur_plot_check
All plot fixtures are explicitly synthetic and are never benchmark results.
"""
import argparse
import copy
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS, ModuleType
import numpy as np
import fem
from measure import breakdown, kd_order
from schur_scaling import CASES, LABELS, summarize, compare

class Comm:
    rank=0;size=1
    def Barrier(self):pass
    def allreduce(self,x,op=None):return x
    def Allreduce(self,x,y,op=None):y[:]=x
    def allgather(self,x):return [x]
    def Scatterv(self,x,y,root=0):y.flat[:]=np.asarray(x[0]).ravel()
    def Bcast(self,x,root=0):pass
    def py2f(self):return 0

comm=Comm()
mpi=NS(MAX=1,SUM=2,MIN=3,LOR=4,MINLOC=5,DOUBLE=6,Wtime=time.perf_counter)
fem.MPI=mpi
mpi_module=ModuleType('mpi4py');mpi_module.MPI=mpi
sys.modules['mpi4py']=mpi_module

class Op:
    def __init__(self,a):self.a=a;self.comm=comm;self.nc_loc=len(a);self.calls=0
    def __matmul__(self,x):self.calls+=1;return self.a@x


def check_gpcg():
    rng=np.random.default_rng(73)
    for n in (1,2,7,20):
        for repeat in range(10):
            a=rng.normal(size=(n,n));a=a.T@a+np.eye(n)
            # Construct a known complementary solution, not another solver.
            z=np.maximum(rng.normal(size=n),0)
            w=np.where(z>0,0,rng.uniform(.1,1,n));q=w-a@z
            op=Op(a);x,y,info=fem.gpcg(op,q,tol=1e-11)
            assert info['converged'] and info['matvec_count']==op.calls
            np.testing.assert_allclose(x,z,atol=1e-8,rtol=1e-8)
            np.testing.assert_allclose(y,w,atol=1e-8,rtol=1e-8)
            assert info['local_times']['cg_s']>=info['local_times']['matvec_cg_s']>=0
    _,_,info=fem.gpcg(Op(-np.eye(1)),np.array([-1.]))
    assert info['numerical_breakdown'] and not info['converged']
    print('PASS: 40 known-solution GPCG cases and negative-curvature detection')


def check_adapters():
    # The fake native solver checks the mumps4py calling contract and uses an
    # independent dense solve to verify COO and persistent-RHS layout.
    class Mumps:
        def __init__(self,**kwargs):
            self.int_size=np.int32;self.struct=NS(infog=[0]*80,rinfog=[0.]*40)
            self.calls=[];self.registrations=0;self.controls={}
        def set_icntl(self,k,v):self.controls[k]=v
        def set_cntl(self,k,v):pass
        def set_rcd_distributed(self,i,j,a,n):
            assert i.dtype==j.dtype==np.int32 and i.min()==j.min()==1
            self.a=np.zeros((n,n));np.add.at(self.a,(i-1,j-1),a)
        def set_rhs_centralized(self,b):self.b=b;self.registrations+=1
        def analyze(self):self.calls.append('analyze')
        def factorize(self):self.calls.append('factor')
        def solve(self):self.b[:]=np.linalg.solve(self.a,self.b);self.calls.append('solve')
        def __call__(self,job):assert job==-2;self.calls.append('close')
    package=ModuleType('mumps4py');module=ModuleType('mumps4py.mumps_solver');module.MumpsSolver=Mumps
    sys.modules['mumps4py']=package;sys.modules['mumps4py.mumps_solver']=module
    from mumps_kc import MumpsKc
    timer=lambda key,fn:fn()
    a=np.array([[4.,1.,.3],[1.,3.,.2],[.3,.2,2.]])
    kc=MumpsKc(a,3,comm,timer,True);native=kc.solver
    for b in (np.arange(3.),np.ones(3),np.array([-2.,3.,1.])):
        np.testing.assert_allclose(a@kc.solve(b),b,atol=1e-14)
    assert native.registrations==1 and native.controls[35]==2
    assert native.calls==['analyze','factor','solve','solve','solve']
    kc.close();assert native.struct is None and native.calls[-1]=='close'

    class HSS:
        def __init__(self,n,*args):self.n=n
        def from_dense(self,a):self.a=a.copy()
        def from_callbacks(self,mult,elem):
            r=np.arange(self.n*2,dtype=float).reshape(self.n,2)
            self.a=elem(np.arange(self.n),np.arange(self.n))
            np.testing.assert_allclose(mult(r),self.a@r)
        def stats(self):return {'compressed':True}
        def factor(self):pass
        def solve(self,b):return np.linalg.solve(self.a,b)
        def close(self):pass
    module=ModuleType('strumpack_hss');module.HSS=HSS;sys.modules['strumpack_hss']=module
    from hss_kc import HssKc
    action=NS(apply=lambda x:a@x,extract=lambda i,j:a[np.ix_(i,j)])
    args=NS(hss_tol=1e-8,hss_atol=0.,hss_leaf=2,hss_max_rank=3)
    for source in (None,action):
        kc=HssKc(a,source,np.array([2,0,1]),comm,timer,args)
        b=np.array([1.,-3.,2.]);np.testing.assert_allclose(a@kc.solve(b),b,atol=1e-14);kc.close()
    # Invariant ordering under a changed MPI/global-node enumeration.
    x=np.array([[i,j,1.] for i in range(4) for j in range(3)])
    ids=np.random.default_rng(1).permutation(len(x))
    np.testing.assert_array_equal(x[kd_order(x)],x[ids][kd_order(x[ids])])
    print('PASS: mocked MUMPS COO/RHS reuse and HSS permutation/callback contracts')


def fixtures():
    runs=[]
    for cindex,c in enumerate(CASES):
        for p in (1,2,4,8):
            for repeat,mult in enumerate((.94,1.,1.08)):
                s=mult/(p**.65)*(1-.1*cindex)
                t=dict(mesh_s=.03*s,forms_s=.07*s,normals_s=.02*s,assembly_s=.08*s,
                       schur_build_s=0 if c=='hss-mf' else 1.3*s,
                       interior_setup_s=.8*s if c=='hss-mf' else 0.,
                       schur_copy_s=0 if c=='hss-mf' else .1*s,
                       kc_input_s=.08*s if 'hss' not in c else 0.,
                       kc_analysis_s=.2*s if 'hss' not in c else 0.,
                       hss_compress_s=.6*s if 'hss' in c else 0.,kc_factor_s=.5*s,
                       gpcg_s=.9*s,cg_s=.7*s,matvec_cg_s=.5*s,matvec_other_s=.1*s,
                       kc_solve_s=.45*s,contact_comm_s=.06*s,
                       pipeline_s=4.*s,matvec_s=.025*s)
                bd=breakdown(t)
                assert np.isclose(sum(bd.values()),t['pipeline_s'])
                assert np.isclose(sum(bd[k] for k in ('cg_matvec_s','cg_other_s','other_matvec_s','gpcg_other_s')),t['gpcg_s'])
                profiles=[]
                for rank in range(p):
                    mem={key:dict(rss_mib=(230+500/p)*(1+.05*k)*mult,peak_mib=(250+650/p)*mult)
                         for k,key in enumerate(('forms_ready','source_ready','kc_ready','solve_ready','pipeline_end'))}
                    profiles.append(dict(rank=rank,times=t,memory=mem))
                runs.append(dict(synthetic=True,status='completed',case=c,label=LABELS[c],ranks=p,
                    mesh=[50,50,5],model=dict(length=1.),ndofs=46818,nc=2601,tolerances={},hss_options={},threads={},
                    interior_solver='mumps',times=t,info=dict(matvec_count=24,cg_iterations=16,active_set_changes=7),
                    valid=True,check=dict(force_rel_l2=0 if c=='dense' else 1e-9*p,gap_scaled_linf=0 if c=='dense' else 1e-10*p),
                    build_stats=dict(interior_rhs=1300 if c=='hss-mf' else 0,sample_rhs=300,entry_rhs=1000),
                    kc_stats_by_rank=[dict(hss_matrix_mib=80,hss_max_rank=64,ulv_scalar_mib_lower_bound=100) if 'hss' in c else {}],
                    rss_peak_max_mib=(250+650/p)*mult,rss_peak_sum_mib=(250*p+650)*mult,
                    rss_current_sum_mib=(230*p+500)*1.2*mult,dense_kc_input_mib=0 if c=='hss-mf' else 464.5,
                    breakdown=bd,breakdown_total_s=t['pipeline_s'],breakdown_kc_solve_s=t['kc_solve_s'],
                    breakdown_contact_comm_s=t['contact_comm_s'],profile_by_rank=profiles))
    return runs


def check_results(out,render):
    out.mkdir(parents=True,exist_ok=True)
    runs=fixtures();rows=summarize(runs,out)
    assert len(rows)==20
    for r in rows:
        assert np.isclose(sum(v for k,v in r.items() if k.startswith('bd_')),r['breakdown_total_s'])
        assert np.isclose(r['pipeline_efficiency'],r['pipeline_speedup']/r['ranks'])
        if r['case']=='dense':assert r['dense_over_pipeline_s']==1.
    bad=copy.deepcopy(runs)
    bad[0]['valid']=False;bad[0].pop('check')
    check=summarize(bad,out/'invalid')
    assert check[0]['pipeline_speedup'] is None and check[0]['force_rel_l2'] is None
    assert all(r['dense_over_pipeline_s'] is None for r in check if r['ranks']==1)
    mixed=copy.deepcopy(runs);mixed[0]['mesh']=[51,50,5]
    try:summarize(mixed,out/'mixed')
    except ValueError:pass
    else:raise AssertionError('Mixed meshes should be rejected')
    assert summarize([dict(status='failed',case='dense',ranks=1)],out/'failed')==[]
    x=np.array([[0.,0.,1.],[1.,0.,1.],[0.,1.,1.]])
    np.savez(out/'ref.npz',x=x,fc_n=[1.,2.,3.],g=[0.,0.,.1])
    np.savez(out/'cur.npz',x=x[[2,0,1]],fc_n=[3.,1.,2.],g=[.1,0.,0.])
    assert compare(out/'ref.npz',out/'cur.npz',.01,1.)==dict(coordinates_match=True,force_rel_l2=0.,gap_scaled_linf=0.)
    if render:
        from plots import plot_all
        plot_all(rows,runs,out)
        assert len(list(out.glob('*.png')))==9 and len(list(out.glob('*.svg')))==9
        one=[r for r in bad if r['case']=='dense' and r['ranks']==1]
        plot_all(summarize(one,out/'one'),one,out/'one')
        print('PASS: all 18 synthetic figure files, plus single-rank/invalid plot paths')
    print('PASS: additive breakdown, rank comparisons, invalid/mixed/failed results, coordinate matching')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plots',type=Path)
    args=p.parse_args()
    check_gpcg();check_adapters()
    if args.plots:check_results(args.plots,True)
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:check_results(Path(tmp),False)
    print('These checks do not validate native MUMPS, PETSc, MPI, or STRUMPACK execution.')
