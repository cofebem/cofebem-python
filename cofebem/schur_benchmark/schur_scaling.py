"""Schur contact benchmark: MUMPS BLR/no BLR and STRUMPACK HSS Kc."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import random
import shlex
import shutil
import signal
import statistics as st
import subprocess
import sys
import time
import traceback
import numpy as np

CASES = ('dense','blr','blr-schur','hss-dense','hss-mf')
LABELS = {'dense':'MUMPS: no BLR', 'blr':'MUMPS: BLR (Schur + Kc)',
          'blr-schur':'MUMPS: BLR (Schur only)', 'hss-dense':'STRUMPACK: dense → HSS Kc',
          'hss-mf':'STRUMPACK: HSS Kc without dense Kc'}
THREADS = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
           'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')


def worker(args):
    import fem as F
    F.load_fem()
    from measure import Measure, breakdown, memory
    from sc_nn import Sc_nn
    MPI, PETSc = F.MPI, F.PETSc
    comm = MPI.COMM_WORLD
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError('Real double-precision PETSc is required.')
    required = args.interior_solver if args.case=='hss-mf' else 'mumps'
    if not PETSc.Sys.hasExternalPackage(required):
        raise RuntimeError(f'PETSc was built without {required}.')
    # Dependency imports precede the measured pipeline, consistently across cases.
    if args.case.startswith('hss'):
        import strumpack_hss
    else:
        import mumps4py.mumps_solver
    out = Path(args.out).resolve()
    if comm.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    t = Measure(comm)
    L = args.length
    t.snapshot('start')
    comm.Barrier()
    start = MPI.Wtime()
    mesh = t('mesh_s', lambda: F.create_box(comm,[[0.,0.,0.],[L,L,L]],args.mesh,F.CellType.hexahedron))

    def locate_u(x): return np.isclose(x[2],0.,rtol=0.,atol=1e-10*L)
    def locate_c(x): return np.isclose(x[2],L,rtol=0.,atol=1e-10*L)
    def locate_t(x):
        return np.isclose(x[1],L,rtol=0.,atol=1e-10*L) & ((x[0]-L/2)**2+(x[2]-L/2)**2 <= (0.2*L)**2)
    blr = args.case in ('blr','blr-schur')
    opts = {'ksp_type':'preonly','pc_type':'lu','pc_factor_mat_solver_type':'mumps',
            'mat_mumps_icntl_35':2 if blr else 0, 'mat_mumps_cntl_7':args.blr_tol}
    # hss-mf uses a separate Kii solver; the unused LinearProblem KSP needs no MUMPS.
    if args.case=='hss-mf':
        opts={'ksp_type':'preonly','pc_type':'lu','pc_factor_mat_solver_type':args.interior_solver}
    problem,mt,_,_,_ = t('forms_s',lambda:F.problem_setup(mesh,('Lagrange',1),
        {'E':args.E,'nu':args.nu},locate_u,locate_t,locate_c,
        t0=[0.,0.,args.traction_z],petsc_options=opts))
    t.snapshot('forms_ready')
    Sc = t('operator_setup_s', lambda: Sc_nn(problem,mt,t,args))
    V = problem.u.function_space
    x = V.tabulate_dof_coordinates()[Sc.dofs_c,:Sc.gdim]
    g0 = ((x[:,0]-L/2)**2+(x[:,1]-L/2)**2)/(2*args.radius)-args.indentation
    b = t('load_assembly_s',lambda:F.external_load(problem))
    external_route = 'interior condensation + HSS Kc' if Sc.action is not None else 'separate full-K MUMPS factor when load is nonzero'
    ut = Sc.external(b)
    if Sc.action is not None:
        # HSS Kc is now independent of its construction operator.
        t('interior_release_s',Sc.action.close)
        Sc.action = None
    t.snapshot('solve_ready')
    gap_scale = args.indentation
    force_scale = args.E*L*gap_scale/Sc.nc
    M = F.ScaledOperator(Sc,force_scale/gap_scale)
    Sc.profile={'kc_solve_s':0.,'contact_comm_s':0.}
    z,w,info = t('gpcg_s',lambda:F.gpcg(M,(g0-ut)/gap_scale,tol=args.tol,max_iter=args.max_iter))
    fc,g = force_scale*z,gap_scale*w
    t.local['pipeline_s'] = MPI.Wtime()-start
    t.times['pipeline_s'] = comm.allreduce(t.local['pipeline_s'],op=MPI.MAX)
    t.snapshot('pipeline_end')
    t.local.update(info.pop('local_times'))
    t.local.update(Sc.profile)
    Sc.profile=None
    t.local['gpcg_matvec_s']=t.local['matvec_cg_s']+t.local['matvec_other_s']
    t.local['gpcg_matvec_mean_s']=t.local['gpcg_matvec_s']/info['matvec_count']
    profiles=comm.allgather({'rank':comm.rank,'times':t.local,'memory':t.mem})
    critical=max(profiles,key=lambda r:r['times']['pipeline_s'])
    for key in ('cg_s','gpcg_matvec_s','gpcg_matvec_mean_s','kc_solve_s','contact_comm_s'):
        t.times[key]=max(r['times'][key] for r in profiles)

    probe=(1.+.2*np.cos(2*np.pi*x[:,0]/L))*(1.+.1*np.sin(2*np.pi*x[:,1]/L))
    for _ in range(args.matvec_warmup): Sc@probe
    def batch():
        for _ in range(args.matvecs): Sc@probe
    samples=[]
    for _ in range(args.batches):
        t('batch_s',batch)
        samples.append(t.times.pop('batch_s')/args.matvecs)
    t.times['matvec_s']=st.median(samples)
    peaks=[r['memory']['pipeline_end']['peak_mib'] for r in profiles]
    rss=[r['memory']['pipeline_end']['rss_mib'] for r in profiles]
    stats=comm.allgather(Sc.solver.stats)
    pieces=comm.gather(np.column_stack((x,fc,g,g0)),root=0)
    if comm.rank==0:
        contact=np.vstack(pieces)
        contact=contact[np.lexsort((contact[:,2],contact[:,1],contact[:,0]))]
        np.savez(out/'contact.npz',x=contact[:,:3],fc_n=contact[:,3],g=contact[:,4],g0=contact[:,5])
        import dolfinx
        record=dict(schema_version=1,status='completed',case=args.case,label=LABELS[args.case],
            ranks=comm.size,mesh=args.mesh,ndofs=V.dofmap.index_map.size_global*V.dofmap.index_map_bs,
            nc=Sc.nc,schur_shape=[Sc.n,Sc.n],dense_kc_formed=args.case!='hss-mf',
            dense_kc_input_mib=Sc.dense_kc_mib,
            model={k:getattr(args,k) for k in ('length','E','nu','radius','indentation','traction_z')},
            tolerances=dict(blr_absolute=args.blr_tol,hss_relative=args.hss_tol,hss_absolute=args.hss_atol,
                            gpcg=args.tol),
            hss_options=dict(leaf=args.hss_leaf,max_rank=args.hss_max_rank,rhs_block=args.rhs_block),
            interior_solver=args.interior_solver,external_route=external_route,
            times=t.times,info=info,profile_by_rank=profiles,
            breakdown=breakdown(critical['times']),breakdown_rank=critical['rank'],
            breakdown_total_s=critical['times']['pipeline_s'],
            breakdown_kc_solve_s=critical['times']['kc_solve_s'],
            breakdown_contact_comm_s=critical['times']['contact_comm_s'],
            build_stats=Sc.build_stats,kc_stats_by_rank=stats,
            rss_peak_max_mib=max(peaks),rss_peak_sum_mib=sum(peaks),
            rss_current_sum_mib=sum(rss) if all(v is not None for v in rss) else None,
            gap_scale=gap_scale,threads={k:os.environ.get(k) for k in THREADS},host=platform.node(),
            versions=dict(python=platform.python_version(),numpy=np.__version__,dolfinx=dolfinx.__version__,
                          petsc=list(PETSc.Sys.getVersion()),mpi=MPI.Get_library_version().strip()))
        (out/'result.json').write_text(json.dumps(record,indent=2))
        print(f"{args.case}: ranks={comm.size} pipeline={t.times['pipeline_s']:.5g}s "
              f"Kc_factor={t.times.get('kc_factor_s',0):.5g}s GPCG={t.times['gpcg_s']:.5g}s "
              f"peak_sum={sum(peaks):.1f}MiB converged={info['converged']}",flush=True)
    b.destroy(); Sc.close()
    return 0 if info['converged'] else 2


def compare(reference, candidate, gap_scale, length):
    from scipy.spatial import cKDTree  # Coordinate matching only; no SciPy linear solver.
    with np.load(reference) as ref, np.load(candidate) as cur:
        result=dict(coordinates_match=False,force_rel_l2=None,gap_scaled_linf=None)
        if ref['x'].shape!=cur['x'].shape: return result
        dist,ids=cKDTree(cur['x']).query(ref['x'])
        if np.any(dist>1e-11*length) or len(np.unique(ids))!=len(ids): return result
        df=cur['fc_n'][ids]-ref['fc_n']; dg=cur['g'][ids]-ref['g']
        return dict(coordinates_match=True,
            force_rel_l2=float(np.linalg.norm(df)/max(np.linalg.norm(ref['fc_n']),np.finfo(float).tiny)),
            gap_scaled_linf=float(np.max(np.abs(dg),initial=0)/gap_scale))


def summarize(records,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    good=[r for r in records if r.get('status')=='completed']
    if not good:
        (out/'scaling.json').write_text(json.dumps(dict(summary=[],runs=records),indent=2))
        return []
    for key in ('mesh','model','ndofs','nc','tolerances','hss_options','threads','interior_solver'):
        if any(r[key]!=good[0][key] for r in good):
            raise ValueError(f'Mixed {key} in one scaling result set.')
    rows=[]
    time_keys=sorted(set().union(*(r['times'] for r in good)))
    for case in CASES:
        for ranks in sorted({r['ranks'] for r in good if r['case']==case}):
            group=[r for r in good if r['case']==case and r['ranks']==ranks]
            failed=any(r.get('status')=='failed' and r['case']==case and r['ranks']==ranks for r in records)
            r=group[0]
            row=dict(case=case,label=LABELS[case],ranks=ranks,repeats=len(group),valid=not failed and all(x.get('valid',False) for x in group),
                     mesh_nx=r['mesh'][0],mesh_ny=r['mesh'][1],mesh_nz=r['mesh'][2],length=r['model']['length'],ndofs=r['ndofs'],nc=r['nc'])
            def aggregate(key,vals):
                if any(v is None for v in vals):
                    row[key]=row[key+'_min']=row[key+'_max']=None
                else:
                    row[key],row[key+'_min'],row[key+'_max']=st.median(vals),min(vals),max(vals)
            for k in time_keys: aggregate(k,[x['times'].get(k,0.) for x in group])
            for k in ('matvec_count','cg_iterations','active_set_changes'):
                aggregate(k,[x['info'][k] for x in group])
            for k in ('rss_peak_max_mib','rss_peak_sum_mib','rss_current_sum_mib','dense_kc_input_mib'):
                aggregate(k,[x[k] for x in group])
            for k in ('interior_rhs','sample_rhs','entry_rhs'):
                aggregate(k,[x['build_stats'].get(k,0) for x in group])
            for k in ('hss_matrix_mib','hss_max_rank','ulv_scalar_mib_lower_bound'):
                aggregate(k,[x['kc_stats_by_rank'][0].get(k) for x in group])
            for k in r['breakdown']:
                row['bd_'+k]=st.mean(x['breakdown'][k] for x in group)
            for k in ('breakdown_total_s','breakdown_kc_solve_s','breakdown_contact_comm_s'):
                row[k]=st.mean(x[k] for x in group)
            for key in ('force_rel_l2','gap_scaled_linf'):
                vals=[x.get('check',{}).get(key) for x in group]
                row[key]=max(vals) if all(v is not None for v in vals) else None
            rows.append(row)
    for row in rows:
        base=next((r for r in rows if r['case']==row['case'] and r['ranks']==1),None)
        dense=next((r for r in rows if r['case']=='dense' and r['ranks']==row['ranks']),None)
        for k in ('pipeline','kc_factor','gpcg','matvec'):
            valid=base is not None and base['valid'] and row['valid'] and row[k+'_s']>0
            row[k+'_speedup']=base[k+'_s']/row[k+'_s'] if valid else None
            row[k+'_efficiency']=row[k+'_speedup']/row['ranks'] if valid else None
        for k in ('pipeline_s','matvec_s','rss_peak_sum_mib'):
            valid=dense is not None and dense['valid'] and row['valid'] and row[k]>0
            row['dense_over_'+k]=dense[k]/row[k] if valid else None
    with (out/'scaling.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'scaling.json').write_text(json.dumps(dict(summary=rows,runs=records),indent=2))
    return rows


def sweep(args):
    if any(k in os.environ for k in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','PMIX_RANK')):
        raise RuntimeError('Launch sweep with plain Python, not mpirun.')
    launcher=shlex.split(args.mpi_command)
    if not launcher or shutil.which(launcher[0]) is None:
        raise RuntimeError(f'MPI launcher not found: {args.mpi_command}')
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    for k in THREADS: env[k]=str(args.threads)
    env.update(OMP_DYNAMIC='FALSE',MKL_DYNAMIC='FALSE',PYTHONUNBUFFERED='1')
    ranks=sorted(set([1]+args.ranks))
    cases=[c for c in CASES if c in set(['dense']+args.cases)]
    base=[sys.executable,str(Path(__file__).resolve()),'run','--mesh',*map(str,args.mesh)]
    for name in ('length','E','nu','radius','indentation','traction_z','tol','max_iter','blr_tol',
                 'hss_tol','hss_atol','hss_leaf','hss_max_rank','rhs_block','interior_solver',
                 'matvecs','batches','matvec_warmup'):
        base+=['--'+name.replace('_','-'),str(getattr(args,name))]
    def launch(case,p,label):
        folder=out/f'{case}_p{p:03d}_{label}';folder.mkdir(exist_ok=True)
        result=folder/'result.json'
        if result.exists():result.unlink()
        cmd=launcher+shlex.split(args.mpi_args)+['-n',str(p)]+base+['--case',case,'--out',str(folder)]
        (folder/'command.json').write_text(json.dumps(cmd,indent=2))
        print(f'{label}: {case}, {p} rank(s)',flush=True)
        begin=time.perf_counter()
        try:
            with (folder/'run.log').open('w') as f:
                with subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,
                                      start_new_session=True) as process:
                    try:
                        code=process.wait(timeout=args.timeout or None)
                    except BaseException:
                        # Terminate this job's process group, including local MPI children.
                        try: os.killpg(process.pid,signal.SIGKILL)
                        except ProcessLookupError: pass
                        process.wait()
                        raise
            if code not in (0,2) or not result.exists():
                raise RuntimeError(f'exit {code}; see {folder / "run.log"}')
            r=json.loads(result.read_text());r['exit_code']=code
        except (subprocess.TimeoutExpired,RuntimeError,OSError,json.JSONDecodeError) as exc:
            r=dict(status='failed',case=case,ranks=p,error=str(exc))
        r.update(directory=str(folder),job_s=time.perf_counter()-begin)
        return r
    for case in cases:
        for p in ranks:
            for i in range(args.warmup_runs): launch(case,p,f'warmup{i+1:02d}')
    records=[];rng=random.Random(17)
    for repeat in range(args.repeats):
        jobs=[(c,p) for c in cases for p in ranks];rng.shuffle(jobs)
        for case,p in jobs:
            records.append(launch(case,p,f'run{repeat+1:02d}'))
            (out/'runs.partial.json').write_text(json.dumps(records,indent=2))
    reference=next((r for r in records if r.get('status')=='completed' and r['case']=='dense'
                    and r['ranks']==1 and r['info']['converged']),None)
    for r in records:
        r['valid']=False
        if r.get('status')!='completed' or reference is None:continue
        check=compare(Path(reference['directory'])/'contact.npz',Path(r['directory'])/'contact.npz',
                      r['gap_scale'],args.length)
        r['check']=check
        r['valid']=bool(r['info']['converged'] and r['ndofs']==reference['ndofs'] and r['nc']==reference['nc']
                        and check['coordinates_match'] and check['force_rel_l2']<=args.check_rtol
                        and check['gap_scaled_linf']<=args.check_rtol)
    rows=summarize(records,out)
    from plots import plot_all
    plot_all(rows,records,out)
    for r in rows:
        print(f"{r['case']:10s} p={r['ranks']:3d} pipeline={r['pipeline_s']:.5g}s "
              f"matvec={1000*r['matvec_s']:.4g}ms peak_sum={r['rss_peak_sum_mib']:.1f}MiB valid={r['valid']}")
    failures=[r for r in records if r.get('status')=='failed']
    if failures:print(f'{len(failures)} runs failed; failures are recorded in scaling.json and run.log files.')
    print(f'Results: {out}')
    return 0 if records and all(r['valid'] for r in records) else 2


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    plot=sub.add_parser('plot',help='Regenerate figures from scaling.json without MPI imports')
    plot.add_argument('--input',required=True);plot.add_argument('--out')
    for name in ('run','sweep'):
        a=sub.add_parser(name)
        a.add_argument('--mesh',nargs=3,type=int,default=[20,20,5],metavar=('NX','NY','NZ'))
        for key,default in (('length',1.),('E',1e9),('nu',.3),('radius',2.),('indentation',.002),('traction-z',0.),
                            ('tol',1e-9),('blr-tol',1e-8),('hss-tol',1e-8),('hss-atol',0.)):
            a.add_argument('--'+key,type=float,default=default)
        for key,default in (('max-iter',10000),('hss-leaf',128),('hss-max-rank',1024),('rhs-block',32),
                            ('matvecs',20),('batches',3),('matvec-warmup',2)):
            a.add_argument('--'+key,type=int,default=default)
        a.add_argument('--interior-solver',choices=('mumps','strumpack'),default='mumps')
        a.add_argument('--out',default='results/schur_scaling' if name=='sweep' else 'results/schur_run')
        if name=='run':a.add_argument('--case',choices=CASES,required=True)
        else:
            a.add_argument('--cases',nargs='+',choices=CASES,default=['dense','blr'])
            a.add_argument('--ranks',nargs='+',type=int,default=[1,2,4,8])
            a.add_argument('--repeats',type=int,default=3)
            a.add_argument('--warmup-runs',type=int,default=1)
            a.add_argument('--threads',type=int,default=1)
            a.add_argument('--mpi-command',default='mpirun');a.add_argument('--mpi-args',default='')
            a.add_argument('--timeout',type=float,default=3600)
            a.add_argument('--check-rtol',type=float,default=1e-5)
    return p


def main():
    p=parser();args=p.parse_args()
    if args.command=='plot':
        src=Path(args.input);data=json.loads(src.read_text())
        out=Path(args.out) if args.out else src.resolve().parent
        records=data['runs'];rows=summarize(records,out)
        from plots import plot_all
        plot_all(rows,records,out)
        return 0
    if (min(args.mesh)<1 or args.length<=0 or args.E<=0 or not -1<args.nu<.5 or args.radius<=0
        or args.indentation<=0 or min(args.tol,args.blr_tol,args.hss_tol)<=0 or args.hss_atol<0
        or min(args.max_iter,args.hss_leaf,args.hss_max_rank,args.rhs_block,args.matvecs,args.batches)<1
        or args.matvec_warmup<0):p.error('Invalid model, tolerance or benchmark parameters.')
    if args.command=='sweep':
        if min(args.ranks)<1 or min(args.repeats,args.threads)<1 or args.warmup_runs<0 or args.check_rtol<=0 or args.timeout<0:
            p.error('Invalid sweep parameters.')
        return sweep(args)
    try:
        return worker(args)
    except Exception:
        traceback.print_exc()
        # A rank-local Python error must not leave peers blocked in MPI.
        try:
            from mpi4py import MPI
        except ImportError:
            return 1
        if MPI.COMM_WORLD.size>1: MPI.COMM_WORLD.Abort(1)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
