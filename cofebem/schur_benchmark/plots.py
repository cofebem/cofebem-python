"""Reproducible PNG/SVG plots; importing this module never initializes MPI."""
from pathlib import Path
import statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from schur_scaling import CASES, LABELS

COLORS=dict(zip(CASES,['#2464a5','#dc7130','#669c42','#8861a9','#078d91']))
PHASES=[
    ('Mesh / forms / normals', ['mesh_s','forms_s','normals_s'], '#b5bfd0'),
    ('Sparse assembly', ['assembly_s'], '#6c8fab'),
    ('Schur / interior factor', ['schur_build_s','interior_setup_s'], '#205b92'),
    ('Kc copy / input / analysis', ['schur_copy_s','kc_input_s','kc_analysis_s'], '#59a6b8'),
    ('HSS compression', ['hss_compress_s'], '#9970b0'),
    ('Kc factor (LU / ULV)', ['kc_factor_s'], '#d27130'),
    ('External load', ['load_assembly_s','external_factor_s','external_solve_s'], '#bba53d'),
    ('CG matvecs', ['cg_matvec_s'], '#167665'),
    ('CG other work', ['cg_other_s'], '#70b6a0'),
    ('Other GPCG matvecs', ['other_matvec_s'], '#de847c'),
    ('GPCG other work', ['gpcg_other_s'], '#b44947'),
    ('Release / other', ['release_s','interior_release_s','other_s'], '#b8b8b8')]
GPCG=[PHASES[i] for i in (7,8,9,10)]


def plot_all(rows,records,out):
    if not rows: return
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,
                         'figure.dpi':110,'savefig.dpi':180,'svg.fonttype':'none',
                         'axes.spines.top':False,'axes.spines.right':False})
    cases=[c for c in CASES if any(r['case']==c for r in rows)]
    ranks=sorted({r['ranks'] for r in rows})
    r=rows[0]
    mesh=f"Mesh {r['mesh_nx']} × {r['mesh_ny']} × {r['mesh_nz']} cells; box {r['length']:g}³; {r['ndofs']:,} DOFs; {r['nc']:,} contact nodes"
    if any(x.get('synthetic',False) for x in records):mesh='SYNTHETIC PLOT TEST — '+mesh
    invalid=any(not r['valid'] for r in rows)
    failed=[r for r in records if r.get('status')=='failed']
    missing=sorted(set(r['case'] for r in failed))
    footer='Median of repeated runs; whiskers show min–max.'
    if invalid:footer+=' Red ×: validation failed or a repeat failed.'
    if failed:footer+=' Failed runs: '+', '.join(missing)+'. See scaling.json.'

    def finish(fig,name,title,note='',legend=True):
        fig.suptitle(title+'\n'+mesh,fontsize=14,y=.992)
        if legend:
            handles=[Line2D([],[],color=COLORS[c],marker='o',label=LABELS[c]) for c in cases]
            fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=2,frameon=False,fontsize=9)
        fig.text(.015,.018,(note or footer),fontsize=8,color='#505660',va='bottom',wrap=True)
        fig.tight_layout(rect=(0,.16 if legend else .085,1,.91))
        for ext in ('png','svg'):fig.savefig(out/f'{name}.{ext}',bbox_inches='tight')
        plt.close(fig)

    def lines(ax,key,title,ylabel,scale=1.,log=False,whisker=True):
        drawn=False
        for c in cases:
            rr=sorted((r for r in rows if r['case']==c),key=lambda r:r['ranks'])
            x=np.array([r['ranks'] for r in rr])
            y=np.array([np.nan if r.get(key) is None else scale*r[key] for r in rr])
            if log:y=np.where(y>0,y,np.nan)
            if not np.any(np.isfinite(y)):continue
            drawn=True
            ax.plot(x,y,'o-',color=COLORS[c],lw=1.8,ms=5)
            if whisker and all(r.get(key+'_min') is not None for r in rr):
                lo=np.array([scale*r[key+'_min'] for r in rr]);hi=np.array([scale*r[key+'_max'] for r in rr])
                ax.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt='none',
                            color=COLORS[c],alpha=.55,capsize=3)
            bad=np.array([not r['valid'] for r in rr])
            if bad.any():ax.scatter(x[bad],y[bad],marker='x',s=80,c='#b32027',zorder=6)
        ax.set(title=title,xlabel='MPI ranks',ylabel=ylabel)
        if len(ranks)>1:ax.set_xscale('log',base=2)
        ax.set_xticks(ranks,labels=[str(p) for p in ranks])
        if log and drawn:ax.set_yscale('log')
        elif not log:ax.set_ylim(bottom=0)
        ax.grid(True,alpha=.2)
        if not drawn:ax.text(.5,.5,'No eligible measurements',ha='center',transform=ax.transAxes,color='#777777')

    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,(key,title,unit,scale) in zip(axes.flat,[
        ('pipeline_s','End-to-end pipeline','Wall time [s]',1),
        ('schur_build_s','MUMPS Schur construction','Wall time [s]',1),
        ('kc_factor_s','Kc factorization: LU / ULV','Wall time [s]',1),
        ('gpcg_s','Complete GPCG solve','Wall time [s]',1),
        ('matvec_s','Fixed-work contact matvec','Wall time [ms]',1000),
        ('hss_compress_s','HSS construction','Wall time [s]',1)]):
        lines(ax,key,title,unit,scale,log=True)
    finish(fig,'01_wall_time','Wall time versus MPI ranks')

    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,key,title,unit,scale in [
        (axes[0,0],'pipeline_speedup','Pipeline speedup','T(1) / T(p)',1),
        (axes[0,1],'pipeline_efficiency','Pipeline efficiency','Efficiency [%]',100),
        (axes[1,0],'matvec_speedup','Contact matvec speedup','T(1) / T(p)',1),
        (axes[1,1],'matvec_efficiency','Contact matvec efficiency','Efficiency [%]',100)]:
        lines(ax,key,title,unit,scale,whisker=False)
        ax.plot(ranks,ranks if 'speedup' in key else [100]*len(ranks),'--',color='#777777',lw=1)
    finish(fig,'02_strong_scaling','Strong scaling at fixed mesh size',
           'Each backend uses its own 1-rank baseline. Dashed: ideal scaling. Only validated groups contribute.')

    fig,axes=plt.subplots(1,3,figsize=(14,5.8))
    for ax,(k,title) in zip(axes,[('rss_peak_max_mib','Largest per-rank peak RSS'),
                                 ('rss_peak_sum_mib','Sum of per-rank peak RSS'),
                                 ('rss_current_sum_mib','Sum of RSS at pipeline end')]):
        lines(ax,k,title,'Memory [MiB]')
    finish(fig,'03_memory','Process memory versus MPI ranks',
           'Peak RSS covers process lifetime through pipeline end, including imports. Sum of peaks is not a simultaneous peak.\n'+footer)

    fig,axes=plt.subplots(1,3,figsize=(14,5.8))
    for ax,k,title in zip(axes,['pipeline_s','matvec_s','rss_peak_sum_mib'],
                         ['Pipeline time reduction','Contact matvec time reduction','Summed peak memory reduction']):
        lines(ax,'dense_over_'+k,title,'No-BLR value / case value',whisker=False)
        ax.axhline(1.,c='#777777',ls='--',lw=1)
    finish(fig,'04_vs_no_blr','BLR and HSS relative to no BLR at the same rank count',
           'Ratios above 1 favor the compressed case. Only validated groups contribute; equal tolerances do not mean equal accuracy.')

    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,k,title,unit in [(axes[0,0],'cg_iterations','CG iterations','Count'),
                          (axes[0,1],'matvec_count','GPCG contact matvecs','Count'),
                          (axes[1,0],'interior_rhs','HSS-from-operator construction cost','Kii RHS solves'),
                          (axes[1,1],'hss_max_rank','Largest HSS off-diagonal rank','Rank')]:
        lines(ax,k,title,unit)
    finish(fig,'05_work','Iteration counts and compression work',
           'Kii RHS solves include randomized sampling and selected-block extraction; excluded from GPCG matvec counts.\n'+footer)

    def stacks(name,title,phases):
        ncol=min(3,len(cases));nrow=(len(cases)+ncol-1)//ncol
        fig,axs=plt.subplots(nrow,ncol,figsize=(5*ncol,3.9*nrow+1.5),squeeze=False,sharey=True)
        used=[]
        for ax,c in zip(axs.flat,cases):
            rr=sorted((r for r in rows if r['case']==c),key=lambda r:r['ranks'])
            x=np.arange(len(rr));bottom=np.zeros(len(rr))
            for label,keys,color in phases:
                y=np.array([sum(r.get('bd_'+k,0) for k in keys) for r in rr])
                if np.any(y>0):
                    ax.bar(x,y,bottom=bottom,color=color,width=.68,label=label)
                    if label not in [p.get_label() for p in used]:used.append(Patch(facecolor=color,label=label))
                bottom+=y
            for i,r in enumerate(rr):
                if not r['valid']:ax.plot(i,bottom[i],marker='x',color='#b32027',ms=8,mew=2)
            ax.set(title=LABELS[c],xlabel='MPI ranks',ylabel='Wall time [s]')
            ax.set_xticks(x,labels=[str(r['ranks']) for r in rr]);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        for ax in list(axs.flat)[len(cases):]:ax.set_visible(False)
        fig.suptitle(title+'\n'+mesh,fontsize=14,y=.995)
        fig.legend(handles=used,loc='lower center',bbox_to_anchor=(.5,.045),ncol=min(4,len(used)),fontsize=8,frameon=False)
        fig.text(.015,.012,'Mean of repeats, using each run’s slowest pipeline rank. Segments are disjoint; red × flags invalid groups.',fontsize=8,color='#505660')
        fig.tight_layout(rect=(0,.20 if nrow==1 else .14,1,.90 if nrow==1 else .93))
        for ext in ('png','svg'):fig.savefig(out/f'{name}.{ext}',bbox_inches='tight')
        plt.close(fig)
    stacks('06_pipeline_breakdown','End-to-end wall time by computation',PHASES)
    stacks('07_gpcg_breakdown','GPCG wall time: matvecs and other iteration work',GPCG)

    stages=[('forms_ready','Forms'),('source_ready','Schur / Kii'),('kc_ready','Kc factor'),
            ('solve_ready','Before GPCG'),('pipeline_end','After GPCG')]
    ncol=min(3,len(cases));nrow=(len(cases)+ncol-1)//ncol
    fig,axs=plt.subplots(nrow,ncol,figsize=(5*ncol,3.7*nrow+1),squeeze=False)
    for ax,c in zip(axs.flat,cases):
        for p in ranks:
            runs=[r for r in records if r.get('status')=='completed' and r['case']==c and r['ranks']==p]
            if not runs:continue
            y=[]
            for key,_ in stages:
                vals=[]
                for run in runs:
                    mem=[r['memory'].get(key,{}).get('rss_mib') for r in run['profile_by_rank']]
                    if mem and all(v is not None for v in mem):vals.append(sum(mem))
                y.append(st.median(vals) if vals else np.nan)
            ax.plot(range(len(stages)),y,'o-',label=f'{p} rank'+('s' if p>1 else ''),ms=4)
        ax.set(title=LABELS[c],ylabel='Summed current RSS [MiB]')
        ax.set_xticks(range(len(stages)),labels=[s[1] for s in stages],rotation=25,ha='right')
        ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.legend(fontsize=8,frameon=False)
    for ax in list(axs.flat)[len(cases):]:ax.set_visible(False)
    finish(fig,'08_memory_stages','Memory at computation boundaries',
           'Median of summed rank snapshots. Allocator retention and runtime memory are included. These are snapshots, not phase peaks.',legend=False)

    fig,axes=plt.subplots(1,2,figsize=(11,5.8))
    for ax,key,title in [(axes[0],'force_rel_l2','Force relative L2 difference'),
                         (axes[1],'gap_scaled_linf','Gap max difference / indentation')]:
        # Exact zeros are marked at a display floor, not claimed as a nonzero error.
        positive=[r[key] for r in rows if r.get(key) is not None and r[key]>0]
        floor=min(positive)/10 if positive else 1e-16
        for c in cases:
            rr=sorted((r for r in rows if r['case']==c and r.get(key) is not None),key=lambda r:r['ranks'])
            ax.plot([r['ranks'] for r in rr],[max(r[key],floor) for r in rr],'o-',color=COLORS[c],lw=1.5)
            for r in rr:
                if not r['valid']:ax.plot(r['ranks'],max(r[key],floor),marker='x',ms=8,c='#b32027')
        ax.set(title=title,xlabel='MPI ranks',ylabel='Difference (dimensionless)',yscale='log')
        if len(ranks)>1:ax.set_xscale('log',base=2)
        ax.set_xticks(ranks,labels=list(map(str,ranks)));ax.grid(alpha=.2)
        ax.text(.03,.03,f'Zero displayed at {floor:.1e}',transform=ax.transAxes,fontsize=8,color='#666666')
    finish(fig,'09_accuracy','Solution agreement with the one-rank no-BLR reference',
           'Maximum difference across repeats. This measures backend agreement, not discretization error. Red × flags invalid groups.')
