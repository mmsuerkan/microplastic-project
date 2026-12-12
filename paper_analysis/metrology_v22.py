"""B9–B13 metrology checks for v22."""
import os, sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import stats
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
ROOT=os.path.expanduser('~/microplastic-project-corrected'); BASE=os.path.join(ROOT,'processed_results')
import refraction_correction_v11 as rc, refraction_model_v11 as rm
out=[]
def P(*a): s=' '.join(str(x) for x in a); print(s); out.append(s)
summ=pd.read_csv('corrected_particle_summary.csv'); s240=set(summ.category+'|'+summ.code)
ex=json.load(open(os.path.join(BASE,'experiments.json')))['experiments']
E=pd.DataFrame([dict(id=e['id'],pid=e['category']+'|'+e['code'],rel=e['category']+'|'+e['code']+'|'+str(e['date'])+'|'+e['repeat'],view=e['view'],status=e['status'],path=e['path'],
                     nfr=(e.get('metrics') or {}).get('Toplam Frame'),dur=(e.get('metrics') or {}).get('Video Suresi')) for e in ex])
E=E[(E.status=='success')&E.pid.isin(s240)]
# ---------------------------------------------------------------- B12 pixel scale
P('== B12. Pixel scale from the window travel (Y range / 28.5 cm) ==')
rows=[]
for r in E.itertuples():
    f=os.path.join(BASE,r.path,'auto_tracking_results.csv')
    if not os.path.exists(f): continue
    c=pd.read_csv(f)
    if len(c)<10: continue
    rows.append(dict(id=r.id,rel=r.rel,view=r.view,n=len(c),yrange=c['Y'].max()-c['Y'].min(),xr=c['X'].max()-c['X'].min()))
T=pd.DataFrame(rows); T['px_per_mm']=T.yrange/285.0
P('   tracks:',len(T),'| px/mm by camera: '+'; '.join(f'{v} median {g.px_per_mm.median():.2f} (5–95%: {g.px_per_mm.quantile(.05):.2f}–{g.px_per_mm.quantile(.95):.2f}; n={len(g)})' for v,g in T.groupby('view')))
P('   => mm/px: '+'; '.join(f'{v} {1/g.px_per_mm.median():.3f}' for v,g in T.groupby('view'))+f'; centroid noise 0.14–0.24 mm = {0.14*T.px_per_mm.median():.2f}–{0.24*T.px_per_mm.median():.2f} px')
P(f'   frames per track: median {T.n.median():.0f}, 5–95% {T.n.quantile(.05):.0f}–{T.n.quantile(.95):.0f}; frame quantisation of the two crossings at 50 fps: ±1 frame each → ±{2/T.n.median()*100:.1f}% of T at the median track length')
# ---------------------------------------------------------------- B11 time base: frame counts MAK vs ANG for the same release
P('\n== B11. Camera time base: frame count and single-camera w, MAK vs ANG, same release ==')
W=T.pivot_table(index='rel',columns='view',values='n',aggfunc='first').dropna(); W['ratio']=W.MAK/W.ANG
P(f'   releases with both tracks: {len(W)}; n_MAK/n_ANG median {W.ratio.median():.3f}, IQR {W.ratio.quantile(.25):.3f}–{W.ratio.quantile(.75):.3f}, 5–95% {W.ratio.quantile(.05):.3f}–{W.ratio.quantile(.95):.3f}; |1−ratio| median {np.abs(1-W.ratio).median()*100:.1f}%, 90th {np.abs(1-W.ratio).quantile(.9)*100:.1f}%')
P(f'   sign: MAK longer in {(W.ratio>1).mean()*100:.0f}% of releases (a systematic rate/trim difference would give ~0% or ~100%)')
v=pd.read_csv('corrected_velocities_per_experiment.csv'); v['rel']=v.category+'|'+v.code+'|'+v.date.astype(str)+'|'+v['repeat']
V=v.pivot_table(index='rel',columns='view',values='v_corr',aggfunc='first').dropna(); V['ratio']=V.MAK/V.ANG
P(f'   single-camera w, same release: {len(V)} pairs; w_MAK/w_ANG median {V.ratio.median():.3f}, IQR {V.ratio.quantile(.25):.3f}–{V.ratio.quantile(.75):.3f}; |1−ratio| median {np.abs(1-V.ratio).median()*100:.1f}%, 90th {np.abs(1-V.ratio).quantile(.9)*100:.1f}%; w_MAK > w_ANG in {(V.ratio>1).mean()*100:.0f}%')
P(f'   the 3D pipeline takes T = mean(n_MAK, n_ANG)/50 → w uncertainty from the camera disagreement = half the difference: median {np.abs(1-W.ratio).median()*50:.1f}%, 90th {np.abs(1-W.ratio).quantile(.9)*50:.1f}%')
sc=pd.read_csv('camera_sync_check.csv'); P(f'   camera_sync_check: dt_meta unique values {sorted(sc.dt_meta.round(5).unique())[:6]}; slope (divergence growth) median {sc.slope.median():.3f}, lin_r2 median {sc.lin_r2.median():.2f}')
# ---------------------------------------------------------------- B9 frequency resolution
P('\n== B9. Dominant frequency vs record length ==')
A=pd.read_csv('tortuosity_null_v16.csv'); A['T']=A.n*0.02; A['cycles']=A.f_dom*A['T']; A['fres']=1/A['T']
g=A.groupby('shape').agg(n=('key','size'),T_med=('T','median'),fdom_med=('f_dom','median'),fres_med=('fres','median'),cycles_med=('cycles','median'),share_lt3=('cycles',lambda x:(x<3).mean()*100),peak=('peak_frac','median'),St=('St','median'))
P(g.round(2).to_string())
P(f'   f_dom = 1.78 Hz shared by disks and box prisms? disks f_dom values: {sorted(A[A["shape"]=="Disk"].f_dom.round(2).unique())[:8]}; BSP: {sorted(A[A["shape"]=="BSP"].f_dom.round(2).unique())[:8]}')
P(f'   rfft grid: T≈{A["T"].median():.1f} s → bins every {1/A["T"].median():.2f} Hz; for disks T={A[A["shape"]=="Disk"]["T"].median():.1f} s → {1/A[A["shape"]=="Disk"]["T"].median():.2f} Hz bins; disk peak_frac median {A[A["shape"]=="Disk"].peak_frac.median():.2f} vs others {A[A["shape"]!="Disk"].peak_frac.median():.2f}')
# ---------------------------------------------------------------- B10 disk planar vs spiral, phase sensitivity
P('\n== B10. Disks: planar zigzag or spiral? PCA of detrended (x, y); sensitivity to an x–y phase shift ==')
rows=[]
for key,ref,tr in rc.iter_corrected():
    if ref['shape_name']!='Elliptic Cylinder': continue
    x,y,t=tr['x_cm'].values,tr['y_cm'].values,tr['time'].values
    def pca_ratio(x,y):
        rx=x-np.polyval(np.polyfit(t[:len(x)],x,1),t[:len(x)]); ry=y-np.polyval(np.polyfit(t[:len(y)],y,1),t[:len(y)])
        ev=np.linalg.eigvalsh(np.cov(np.vstack([rx,ry]))); return np.sqrt(ev[0]/ev[1])
    r0=pca_ratio(x,y); sh=[]
    for s in (-4,4,-9,9):
        if s>0: sh.append(pca_ratio(x[:-s],y[s:]))
        else: sh.append(pca_ratio(x[-s:],y[:s]))
    rows.append(dict(key=key,ratio=r0,ratio_pm4=np.mean(sh[:2]),ratio_pm9=np.mean(sh[2:]),n=len(x)))
D=pd.DataFrame(rows); P(f'   {len(D)} disk runs: minor/major axis ratio of the horizontal oscillation median {D.ratio.median():.2f} (IQR {D.ratio.quantile(.25):.2f}–{D.ratio.quantile(.75):.2f}); with y shifted ±4 frames {D.ratio_pm4.median():.2f}, ±9 frames {D.ratio_pm9.median():.2f}  (0 = planar zigzag, 1 = circular spiral)')
P(f'   disk period 0.56 s = 28 frames; a 9-frame shift = {9/28*360:.0f}° phase; the normalised-z pairing removes a uniform rate difference, so the residual phase error is below the raw divergence')
# ---------------------------------------------------------------- B13 refraction: model vs paraxial, and window-line parallax
P('\n== B13. Refraction magnification and window-line parallax ==')
m0=float(rm.local_magnification(0.0,0.0)); R,L,N=rm.R,rm.L,rm.N; rho=(L-R)+R/N
P(f'   model on-axis magnification {m0:.3f} (R={R}, L={L}, N={N}); paraxial value for an object at the centre, referred to the true distance L: n = {N}; the model refers lateral position to the reduced distance ρ = (L−R)+R/N = {rho:.1f} cm (apparent depth), as does the pixel scale from the particle\'s own vertical travel → {m0:.3f} × L/ρ = {m0*L/rho:.3f} ≈ n. The two values describe the same optics with two scale conventions.')
for Lc in (120,130,140):
    rho=(Lc-R)+R/N; P(f'   L = {Lc} cm: if the window lines are judged on the NEAR wall (distance L−R), a particle on the axis travels 28.5 × ρ/(L−R) = {28.5*rho/(Lc-R):.1f} cm between the crossings (w low by {(1-(Lc-R)/rho)*100:.1f}%); on the FAR wall (L+R): {28.5*rho/(Lc+R):.1f} cm (w high by {(rho/(Lc+R)-1)*-100:.1f}%)')
sp=pd.read_csv('sphere_table_v16.csv'); P('   sphere check (Table S5) median predicted/measured ratios: '+str(sp.columns.tolist()[:8]))
open('metrology_v22.txt','w').write('\n'.join(out)+'\n')
