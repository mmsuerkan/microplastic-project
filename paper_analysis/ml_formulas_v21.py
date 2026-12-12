"""B7 + B8 for v21: explicit MP formulas on the 240 particles and ML grouped validation.
Formula sources: Dietrich (1982) as in ml_validation_v10; Waldschlaeger & Schuettrumpf (2019) sinking, non-fibre:
C_D = 3/(CSF Re^(1/3)) on the nominal diameter (as implemented in TrackMPD v2, waldschlager.m); Khatmullina & Isachenko (2017)
cylinders: w = pi/(2 nu) g' D L / (55.238 L + 12.691), mm units (TrackMPD khatmullina.m); Goral et al. (2023) Table 4 / Eqs (6),(17),(19):
C_D = 4 g (s-1) d_D / (3 w^2), Re_p = w d_p / nu, shape-wise d_D, d_p and C_D."""
import os, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ml_validation_v10 as mv
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.metrics import r2_score
HERE=mv.HERE; RHO_W, NU, G = mv.RHO_W, mv.NU, mv.G
out=[]
def P(*a): s=' '.join(str(x) for x in a); print(s); out.append(s)
def err(y,p):
    m=np.isfinite(p); y,p=y[m],p[m]
    return f'n={len(y):3d} R2 {r2_score(y,p):6.3f} | RMSE {np.sqrt(np.mean((p-y)**2)):5.2f} | MAPE {np.mean(np.abs(p-y)/y)*100:4.0f}% | median pred/meas {np.median(p/y):.2f} | within 20%: {np.mean(np.abs(p-y)/y<=.2)*100:3.0f}%'
d=mv.load(); y=d.w_corr.values
# ---------------------------------------------------------------- formulas
def w_iter(dD, dp, rho, cd_fun):
    w=0.05
    for _ in range(300):
        re=max(w*dp/NU,1e-6); wn=np.sqrt(4*G*dD*(rho-RHO_W)/(3*RHO_W*cd_fun(re))); w=0.5*w+0.5*wn
    return w
def schiller(re): return max(24/re*(1+0.15*re**0.687),0.44)
def goral(r):
    k=r.shape_name
    if k=='Sphere': dD=dp=r.a/1000; cd=schiller
    elif k=='Cylinder':  # a = diameter, b = length
        dia,L=r.a/1000,r.b/1000; dD=3*np.pi*dia/8; dp=(1.5*dia**2*L)**(1/3); cd=lambda re: max(19*re**-0.6,0.86)
    elif k=='Elliptic Cylinder':  # disk: face diameter a, thickness t
        dia=r.a/1000; t=mv.DISK_T[int(round(r.a))]/1000; dD=1.5*t; dp=dia; cd=lambda re:1.12
    elif k=='Cube': a=r.a/1000; dD=1.5*a; dp=a; cd=lambda re:1.12
    elif k=='Box Shape Prism':
        a,b,c=sorted([r.a,r.b,r.c],reverse=True); a,b,c=a/1000,b/1000,c/1000; dD=1.5*c; dp=np.sqrt(a*b); cd=lambda re:1.31
    else: return np.nan, np.nan
    w=w_iter(dD,dp,r.density,cd); return 100*w, w*dp/NU
def ws2019(r):
    a,b,c=mv.dims(r); csf=c/np.sqrt(a*b); dn=(6*mv.true_volume(r)/np.pi)**(1/3)/1000
    return 100*w_iter(dn,dn,r.density,lambda re: 3/(csf*re**(1/3)))
def ki2017(r):
    if r.shape_name!='Cylinder': return np.nan
    D,L=r.a,r.b; gp=G*1000*(r.density-RHO_W)/RHO_W; nu=NU*1e6
    return (np.pi/2/nu*gp*D*L/(55.238*L+12.691))/10   # mm/s -> cm/s
F=pd.DataFrame({'dietrich':mv.formulas(d)['dietrich'].values,'ws2019':[ws2019(r) for r in d.itertuples()],
                'ki2017':[ki2017(r) for r in d.itertuples()],'goral':[goral(r)[0] for r in d.itertuples()],'goral_re':[goral(r)[1] for r in d.itertuples()]},index=d.index)
oof0,r0=mv.cv(d,KFold(5,shuffle=True,random_state=42))
P('== B8. Explicit formulas on the 240 particles (no fitting) vs ensemble OOF (random folds, seed 42) ==')
for col,lab in [('dietrich','Dietrich 1982 (CSF, P=3.5; disks at CSF 0.2)'),('ws2019','W&S 2019 sinking: C_D=3/(CSF Re^1/3), d_n'),('goral','Goral 2023 shape-wise (sph/cyl/disk/cube/box)'),('ki2017','K&I 2017 cylinders only')]:
    P(f'   {lab:48s} {err(y,F[col].values)}')
    m=np.isfinite(F[col].values); P(f'   {"   ensemble OOF on the same particles":48s} {err(y[m],oof0[m])}')
P('   Goral per shape: '+'; '.join(f'{s} MAPE {np.mean(np.abs(F.goral[d.shape_name==s]-y[d.shape_name==s])/y[d.shape_name==s])*100:.0f}% (median ratio {np.median(F.goral[d.shape_name==s]/y[d.shape_name==s]):.2f}, n={int((d.shape_name==s).sum())})' for s in ['Sphere','Cylinder','Elliptic Cylinder','Cube','Box Shape Prism']))
P('   Goral Re_p range per shape (validity: cyl ≥1, disk >220, cube >180, prism >70): '+'; '.join(f'{s} {F.goral_re[d.shape_name==s].min():.0f}–{F.goral_re[d.shape_name==s].max():.0f}' for s in ['Cylinder','Elliptic Cylinder','Cube','Box Shape Prism']))
P('   W&S per shape MAPE: '+'; '.join(f'{s} {np.mean(np.abs(F.ws2019[d.shape_name==s]-y[d.shape_name==s])/y[d.shape_name==s])*100:.0f}%' for s in sorted(d.shape_name.unique())))
P('   K&I cylinders: our cylinder Re on d_n '+f'{(F.goral_re[d.shape_name=="Cylinder"]).median():.0f} median; K&I fitted on Re < ~10')
# ---------------------------------------------------------------- B7 ML
P('\n== B7. ML grouped validation ==')
batch=(d.category+'|'+d.shape_name).values; X=d[mv.FEATS].values
oofL,_=mv.cv(d,LeaveOneGroupOut(),batch)
P(f'   leave-one-batch-out (21 batches): pooled R2 {r2_score(y,oofL):.3f} | RMSE {np.sqrt(np.mean((oofL-y)**2)):.2f} | MAPE {np.mean(np.abs(oofL-y)/y)*100:.0f}% | within 20%: {np.mean(np.abs(oofL-y)/y<=.2)*100:.0f}%')
pb=pd.DataFrame({'batch':batch,'y':y,'p':oofL}); tb=pb.groupby('batch').apply(lambda g: pd.Series({'n':len(g),'MAPE':np.mean(np.abs(g.p-g.y)/g.y)*100,'bias':np.mean(g.p/g.y)}))
P('   per-batch LOBO MAPE (%), n: '+'; '.join(f'{b} {r.MAPE:.0f} ({int(r.n)})' for b,r in tb.sort_values('MAPE').iterrows()))
P(f'   LOBO MAPE median over batches {tb.MAPE.median():.0f}%, IQR {tb.MAPE.quantile(.25):.0f}–{tb.MAPE.quantile(.75):.0f}%')
# repeated random grouped 5-fold
ub=np.array(sorted(set(batch))); rg=[]
for seed in range(5):
    rng=np.random.default_rng(seed); perm=rng.permutation(len(ub)); fold_of={b:i%5 for i,b in zip(range(len(ub)),ub[perm])}
    f=np.array([fold_of[b] for b in batch]); oof=np.zeros(len(y))
    for k in range(5):
        tr,te=np.where(f!=k)[0],np.where(f==k)[0]; oof[te],_=mv.fit_predict(X[tr],y[tr],X[te])
    rg.append(r2_score(y,oof))
P(f'   grouped 5-fold, 5 random batch-to-fold assignments: pooled R2 {np.mean(rg):.3f} ± {np.std(rg):.3f} (range {min(rg):.2f}–{max(rg):.2f}); GroupKFold(5) deterministic (paper): {r2_score(y,mv.cv(d,__import__("sklearn.model_selection",fromlist=["GroupKFold"]).GroupKFold(5),batch)[0]):.3f}')
# batch-mean vs ensemble, paired, with/without spheres
sph=(d.shape_name=='Sphere').values
def bm_oof(kf):
    bm=np.zeros(len(y))
    for tr,te in kf.split(X):
        for i in te:
            same=tr[batch[tr]==batch[i]]; bm[i]=y[same].mean() if len(same) else y[tr].mean()
    return bm
rows=[]
for seed in (42,1,2,3,4):
    kf=KFold(5,shuffle=True,random_state=seed); oof,_=mv.cv(d,kf); bm=bm_oof(kf)
    rows.append(dict(seed=seed,ens_all=r2_score(y,oof),bm_all=r2_score(y,bm),ens_ns=r2_score(y[~sph],oof[~sph]),bm_ns=r2_score(y[~sph],bm[~sph]),
                     ens20=np.mean(np.abs(oof-y)/y<=.2)*100,bm20=np.mean(np.abs(bm-y)/y<=.2)*100))
R=pd.DataFrame(rows); dif=R.ens_all-R.bm_all; difn=R.ens_ns-R.bm_ns
P(f'   pooled R2 over 5 fold assignments: ensemble {R.ens_all.mean():.3f} ± {R.ens_all.std(ddof=0):.3f}, batch mean {R.bm_all.mean():.3f} ± {R.bm_all.std(ddof=0):.3f}, paired difference {dif.mean():+.3f} ± {dif.std(ddof=0):.3f}')
P(f'   without the 16 spheres (same predictions rescored): ensemble {R.ens_ns.mean():.3f} ± {R.ens_ns.std(ddof=0):.3f}, batch mean {R.bm_ns.mean():.3f} ± {R.bm_ns.std(ddof=0):.3f}, paired difference {difn.mean():+.3f} ± {difn.std(ddof=0):.3f}')
P(f'   share within ±20%: ensemble {R.ens20.mean():.0f}%, batch mean {R.bm20.mean():.0f}%')
# density variants
def nominal(cat):
    c=cat.upper()
    for k,v in [('ABS',1050),('PLA',1240),('PA',1140),('RESIN',1150)]:
        if k in c: return v
    return 1180  # BSP, WSP, C, HC batches are PMMA
e=d.copy(); e['density']=e.category.map(nominal)
feats_nd=[f for f in mv.FEATS if f!='density']
for lab,dd,fe in [('caliper density (paper)',d,mv.FEATS),('nominal polymer density',e,mv.FEATS),('density removed',d,feats_nd)]:
    o1,r1=mv.cv(dd,KFold(5,shuffle=True,random_state=42),feats=fe); oL,_=mv.cv(dd,LeaveOneGroupOut(),batch,feats=fe)
    P(f'   {lab:28s} random folds R2 {r1.mean():.3f} (pooled {r2_score(y,o1):.3f}) | LOBO pooled R2 {r2_score(y,oL):.3f}, MAPE {np.mean(np.abs(oL-y)/y)*100:.0f}%')
open(os.path.join(HERE,'ml_formulas_v21.txt'),'w').write('\n'.join(out)+'\n'); F.assign(w=y,shape=d.shape_name.values,batch=batch,oof=oof0,lobo=oofL).to_csv(os.path.join(HERE,'ml_formulas_v21.csv'),index=False)
