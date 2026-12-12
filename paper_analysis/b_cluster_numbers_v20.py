"""B-cluster checks for v20 (premortem 2026-11-01): B1 flow table, B4 sigma reconciliation, B2 single-camera ICC, B3 release-offset control."""
import os, sys, json, collections, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
ROOT=os.path.expanduser('~/microplastic-project-corrected'); sys.path.insert(0,os.path.join(ROOT,'analysis_3d'))
import refraction_correction_v11 as rc
out=[]
def P(*a): s=' '.join(str(x) for x in a); print(s); out.append(s)
def icc1(df,col,gcol='pid'):
    g=df.groupby(gcol)[col]; n,N=g.ngroups,len(df); k=g.size(); k0=(N-(k**2).sum()/N)/(n-1)
    msb=(k*(g.mean()-df[col].mean())**2).sum()/(n-1); msw=((df[col]-g.transform('mean'))**2).sum()/(N-n)
    icc=(msb-msw)/(msb+(k0-1)*msw); F=msb/msw
    FL=F/stats.f.ppf(.975,n-1,N-n); FU=F*stats.f.ppf(.975,N-n,n-1)
    return float(icc),float((FL-1)/(FL+k0-1)),float((FU-1)/(FU+k0-1)),n,N
def fmt(r): return f'{r[0]:.2f} ({r[1]:.2f}–{r[2]:.2f}; {r[3]} particles, {r[4]} runs)'
short={'Box Prism':'BSP','Cube':'cube','Cylinder':'cyl','Disk':'disk','Half Cylinder':'HC','Wedge Prism':'WSP','Elliptic Cylinder':'disk','Sphere':'sph'}
summ=pd.read_csv(os.path.join(HERE,'corrected_particle_summary.csv')); summ['pid']=summ.category+'|'+summ.code
set240=set(summ.pid); sph=set(summ[summ.shape_name=='Sphere'].pid)
raw=pd.read_csv(os.path.join(HERE,'results_3d_refraction_v11.csv')); raw['key']=raw.category+'|'+raw.code+'|'+raw.repeat+'|'+raw.date.astype(str); raw['pid']=raw.category+'|'+raw.code
sm=pd.read_csv(os.path.join(HERE,'results_3d_refraction_smoothed_v11.csv')); sm['pid']=sm.category+'|'+sm.code

# ================================================================ B1 flow table
P('== B1. Sample-flow table ==')
ex=json.load(open(os.path.join(ROOT,'processed_results','experiments.json')))['experiments']
E=pd.DataFrame(ex); E['pid']=E.category+'|'+E.code; E['rel']=E.pid+'|'+E.date.astype(str)+'|'+E.repeat
P(f'registry: {len(E)} single-view recordings, {E.pid.nunique()} particles, {E.rel.nunique()} releases (all fabricated particles)')
E240=E[E.pid.isin(set240)]; P(f'restricted to the 240 analysed particles: {len(E240)} recordings, {E240.pid.nunique()} particles, {E240.rel.nunique()} releases; spheres: {E240[E240.pid.isin(sph)].rel.nunique()} releases / {len(E240[E240.pid.isin(sph)])} recordings')
P(f'   recordings per release: {E240.groupby("rel").size().value_counts().sort_index().to_dict()} (1 = one camera only recorded/registered)')
P(f'   status: {E240.status.value_counts().to_dict()}; fail reasons: {dict(collections.Counter(E240[E240.status!="success"].fail_reason))}')
P(f'   all-particle registry fail reasons: {dict(collections.Counter(E[E.status!="success"].fail_reason))} (sum {int((E.status!="success").sum())})')
succ=E240[E240.status=='success']; rel_ok=succ.groupby('rel').view.nunique()
P(f'   releases with ≥1 successful view: {len(rel_ok)}; with both views successful: {int((rel_ok==2).sum())}; one view only: {int((rel_ok==1).sum())}')
sys.path.insert(0,os.path.join(ROOT,'analysis_3d')); from pair_finder import find_paired_experiments
pairs=find_paired_experiments(os.path.join(ROOT,'processed_results','experiments.json')); pid_pairs=set()
for pr in pairs: pid_pairs.add(pr['MAK']['id']); pid_pairs.add(pr['ANG']['id'])
pr_rel=set(); 
for pr in pairs: e=pr['MAK']; pr_rel.add(f"{e['category']}|{e['code']}|{e['date']}|{e['repeat']}")
P(f'   pair_finder pairs: {len(pairs)} (releases in 240 set: {len(pr_rel & set(E240.rel))}; spheres among pairs: {len([r for r in pr_rel if r.split("|")[0]+"|"+r.split("|")[1] in sph])})')
P(f'   3D reconstructed: {len(raw)} runs, {raw.pid.nunique()} particles; releases paired but not reconstructed: {len(pr_rel)-len(raw)}')
sv=pd.read_csv(os.path.join(HERE,'single_view_drift_v16.csv')); sv['pid']=sv.category+'|'+sv.code
sv240=sv[sv.pid.isin(set240)]; P(f'   single-view tracks with ≥10 frames (single_view_drift_v16): {len(sv)} all / {len(sv240)} in 240 set; paired {int(sv240.paired.sum())}, unpaired {int((~sv240.paired).sum())} (non-sphere unpaired {int((~sv240.paired & ~sv240.pid.isin(sph)).sum())})')
vel=pd.read_csv(os.path.join(HERE,'corrected_velocities_per_experiment.csv'))
P(f'   velocity records (corrected pipeline): {len(vel)} for {vel.groupby(["category","code"]).ngroups} particles ({vel.code.str.match(r"^SP-").sum()} sphere records); mean {len(vel)/240:.2f}/particle; mismatch flag {int(vel.sure_uyusmazlik.sum())}')
old=pd.read_csv(os.path.join(ROOT,'data','training_data_v2_features.csv')); P(f'   training_data_v2_features.csv (the "879"): {len(old)} rows, {old.groupby(["category","code"]).ngroups} particles — OLD pipeline; paper §2.3 says 879/1,440')
rep=raw.groupby('pid').size(); P(f'   repeats among 3D particles: 1 run {int((rep==1).sum())}, 2 runs {int((rep==2).sum())}, 3 runs {int((rep==3).sum())}; runs in ≥2 group {int(rep[rep>=2].sum())}')

# ================================================================ B4 sigma reconciliation
P('\n== B4. Amplitude sigma: mm vs sigma/Deq ==')
def pl(df,col): return df.groupby(['pid','shape_name'],as_index=False)[col].mean()
for lab,df in [('raw refraction-corrected',raw),('smoothed 0.18 s refraction-corrected',sm)]:
    a=pl(df,'amplitude_cm'); an=pl(df,'amplitude_normalized'); d=pl(df,'d_eq_cm')
    m=a.merge(an,on=['pid','shape_name']).merge(d,on=['pid','shape_name']); m['S']=m.shape_name.map(short)
    g=m.groupby('S').agg(sig_mm=('amplitude_cm',lambda x:10*x.mean()),sig_sd=('amplitude_cm',lambda x:10*x.std()),sig_norm=('amplitude_normalized','mean'),Deq_mm=('d_eq_cm',lambda x:10*x.mean()))
    g['norm_x_Deq_mm']=g.sig_norm*g.Deq_mm; g['ratio_of_means']=g.sig_mm/g.Deq_mm
    P(f'   [{lab}] all particles: sigma {10*m.amplitude_cm.mean():.2f} ± {10*m.amplitude_cm.std():.2f} mm; sigma/Deq mean {m.amplitude_normalized.mean():.2f}')
    P(g.round(2).to_string())
hn=pd.read_csv(os.path.join(HERE,'horizontal_noise_per_run_v10.csv')); P(f'   horizontal_noise_per_run_v10 sigma_mm (run-level, pre-refraction?): mean {hn.sigma_mm.mean():.2f}; by shape {hn.groupby("shape").sigma_mm.mean().round(2).to_dict()}')
P('   Table 2 (v19) sigma/Deq: BSP 0.71, cube 0.92, WSP 1.44, disk 0.27; text §3.3: 2.3 ± 2.2 mm, HC 1.3, disk 1.4, cube 3.2 mm')

# ================================================================ B2 single-camera ICC
P('\n== B2. Single-camera ICC of lateral drift (no pairing) ==')
sv['view']=sv.id.str.extract(r'-(MAK|ANG)-')[0]
for lab,q in [('all 240-set tracks',sv240),('non-sphere',sv240[~sv240.pid.isin(sph)]),('paired only',sv240[sv240.paired]),('unpaired only',sv240[~sv240.paired])]:
    for v in ['MAK','ANG']:
        x=q[q.id.str.contains(f'-{v}-')].copy(); k=x.groupby('pid').size(); x=x[x.pid.isin(k[k>=2].index)]
        if len(x)>10: P(f'   {lab:22s} {v}: ICC(eps1) {fmt(icc1(x,"eps1"))}; log: {icc1(x.assign(l=np.log(x.eps1.clip(lower=1e-3))),"l")[0]:.2f}')
# 3D eps ICC with the same function for reference
k=raw.groupby('pid').size(); r2=raw[raw.pid.isin(k[k>=2].index)]
P(f'   reference 3D: ICC(eps) {fmt(icc1(r2,"drift_gradient"))}; ICC(delta*) {icc1(r2,"drift_normalized")[0]:.2f}; ICC(w) {icc1(r2,"settling_velocity_cm_s")[0]:.2f}; ICC(V) {icc1(r2,"horizontal_drift_velocity_cm_s")[0]:.2f}; ICC(sigma) {icc1(r2,"amplitude_cm")[0]:.2f}; ICC(phi) {icc1(r2,"tortuosity_pct")[0]:.2f}')
# per-axis eps from 3D tracks (x and y separately), ICC per axis
tracks=list(rc.iter_corrected()); rows=[]
for key,ref,tr in tracks:
    x,y,z=tr['x_cm'].values,tr['y_cm'].values,tr['z_cm'].values; dz=abs(z[-1]-z[0])
    rows.append(dict(key=key,eps_x=abs(x[-1]-x[0])/dz,eps_y=abs(y[-1]-y[0])/dz,x0=x[0],y0=y[0],x1=x[-1],y1=y[-1]))
T=pd.DataFrame(rows).merge(raw[['key','pid','shape_name','drift_gradient','amplitude_cm','tortuosity_pct','settling_velocity_cm_s','horizontal_drift_velocity_cm_s','drift_normalized']],on='key')
k=T.groupby('pid').size(); T2=T[T.pid.isin(k[k>=2].index)]
P(f'   3D per-axis (same runs): ICC(eps_x, MAK axis) {fmt(icc1(T2,"eps_x"))}; ICC(eps_y, ANG axis) {fmt(icc1(T2,"eps_y"))}')
# within-particle CV of eps1 single-view
for v in ['MAK','ANG']:
    x=sv240[sv240.id.str.contains(f'-{v}-')]; k=x.groupby('pid').size(); x=x[x.pid.isin(k[k>=2].index)]
    cv=(x.groupby('pid').eps1.std()/x.groupby('pid').eps1.mean()).median(); P(f'   single-view {v}: median within-particle CV of eps1 {cv*100:.0f}%')

# ================================================================ B3 release offset
P('\n== B3. Release-offset control ==')
dgn=pd.read_csv(os.path.join(HERE,'refraction_diagnostics_v11.csv')); dgn['r0']=np.hypot(dgn.x0,dgn.y0)
J=T.merge(dgn[['key','r0','r_max','fallback']],on='key'); J['S']=J.shape_name.map(short)
P(f'   runs {len(J)}; r0 median {J.r0.median():.1f}, 90th {J.r0.quantile(.9):.1f} cm; Spearman r0–eps {stats.spearmanr(J.r0,J.drift_gradient)[0]:+.2f} (p {stats.spearmanr(J.r0,J.drift_gradient)[1]:.1e})')
# outward test with n
r1=np.hypot(J.x1,J.y1); outward=(r1>J.r0); n=len(J); kout=int(outward.sum()); p=stats.binomtest(kout,n,0.5).pvalue
P(f'   direction outward (r_end > r_start): {kout}/{n} = {kout/n*100:.0f}%, two-sided binomial p = {p:.3f}; particle-level (mean of runs>0.5): {int(((J.assign(o=outward)).groupby("pid").o.mean()>0.5).sum())}/{J.pid.nunique()}')
# radial component of drift vs tangential
dr=r1-J.r0; dtot=np.hypot(J.x1-J.x0,J.y1-J.y0); P(f'   radial share of drift |Δr|/|Δ|: median {np.median(np.abs(dr)/dtot.clip(lower=1e-6)):.2f}; signed Δr median {dr.median():+.2f} cm')
for thr in [2,3,5,100]:
    q=J[J.r0<=thr]; k=q.groupby('pid').size(); q2=q[q.pid.isin(k[k>=2].index)]
    kw=stats.kruskal(*[x.drift_gradient.values for _,x in q.groupby('S')]).pvalue; kwphi=stats.kruskal(*[x.tortuosity_pct.values for _,x in q.groupby('S')]).pvalue
    icc=icc1(q2,'drift_gradient') if len(q2)>10 else (np.nan,)*5
    P(f'   r0 ≤ {thr:3d} cm: {len(q)} runs/{q.pid.nunique()} particles; eps median {q.drift_gradient.median():.3f}; KW eps by shape p={kw:.1e}, phi p={kwphi:.1e}; ICC(eps) {icc[0]:.2f} ({icc[1]:.2f}–{icc[2]:.2f}; {icc[3]} particles); shape medians eps {q.groupby("S").drift_gradient.median().round(3).to_dict()}')
# partial out r0: residual eps after linear regression on r0, then ICC
b=np.polyfit(J.r0,J.drift_gradient,1); J['eps_res']=J.drift_gradient-np.polyval(b,J.r0)+J.drift_gradient.mean()
k=J.groupby('pid').size(); J2=J[J.pid.isin(k[k>=2].index)]
P(f'   eps ~ r0 slope {b[0]:+.4f} per cm (R² {stats.pearsonr(J.r0,J.drift_gradient)[0]**2:.2f}); ICC of r0-adjusted eps {fmt(icc1(J2,"eps_res"))} vs unadjusted {icc1(J2,"drift_gradient")[0]:.2f}')
# does r0 differ between releases of a particle? ICC of r0 itself
P(f'   ICC(r0) across releases of a particle: {icc1(J2,"r0")[0]:.2f} (release position is not reproduced between releases if low)')
for col in ['amplitude_cm','tortuosity_pct','settling_velocity_cm_s','horizontal_drift_velocity_cm_s']:
    P(f'   Spearman r0 vs {col}: {stats.spearmanr(J.r0,J[col])[0]:+.2f} (p {stats.spearmanr(J.r0,J[col])[1]:.2g})')
# shape-specific r0-eps
P('   per-shape Spearman r0–eps: '+'; '.join(f'{s} {stats.spearmanr(x.r0,x.drift_gradient)[0]:+.2f} (n={len(x)})' for s,x in J.groupby('S')))
open(os.path.join(HERE,'b_cluster_numbers_v20.txt'),'w').write('\n'.join(out)+'\n'); J.to_csv(os.path.join(HERE,'release_offset_runs_v20.csv'),index=False)
