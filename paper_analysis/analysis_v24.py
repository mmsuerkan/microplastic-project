"""Remaining B items for v24: B16 yield, B5 phi_x in Table 3, B15 continuous descriptors, B17 Galileo/density ratio, B19 particle-level tests, nested XGB/LGBM, Fig. 6 with grouped permutation importance, Text S6 tables."""
import os, sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import stats
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import ml_validation_v10 as mv
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.metrics import r2_score
out=[]
def P(*a): s=' '.join(str(x) for x in a); print(s); out.append(s)
short={'Box Shape Prism':'BSP','Cube':'Cube','Cylinder':'Cyl','Elliptic Cylinder':'Disk','Half Cylinder':'HC','Wedge Shape Prism':'WSP','Sphere':'Sph'}
summ=pd.read_csv('corrected_particle_summary.csv'); summ['pid']=summ.category+'|'+summ.code
raw=pd.read_csv('results_3d_refraction_v11.csv'); raw['pid']=raw.category+'|'+raw.code; raw['key']=raw.category+'|'+raw.code+'|'+raw.repeat+'|'+raw.date.astype(str)
nl=pd.read_csv('tortuosity_null_v16.csv'); nl['pid']=nl.key.str.split('|').str[:2].str.join('|')
# ---------------------------------------------------------------- B16 yield
P('== B16. Reconstructed (161) vs not reconstructed particles ==')
summ['rec']=summ.pid.isin(set(raw.pid)); ns=summ[summ.shape_name!='Sphere']
a,b=ns[ns.rec],ns[~ns.rec]
P(f'   non-spherical: reconstructed {len(a)}, not {len(b)}; w median {a.w_corr.median():.1f} vs {b.w_corr.median():.1f} cm/s (MWU p={stats.mannwhitneyu(a.w_corr,b.w_corr).pvalue:.2f}); Deq median {a.Deq.median():.2f} vs {b.Deq.median():.2f} mm (p={stats.mannwhitneyu(a.Deq,b.Deq).pvalue:.2f}); density median {a.density.median():.0f} vs {b.density.median():.0f} (p={stats.mannwhitneyu(a.density,b.density).pvalue:.2f})')
P('   yield by shape (3D particles / particles): '+'; '.join(f'{short[s]} {g.rec.sum()}/{len(g)} ({g.rec.mean()*100:.0f}%)' for s,g in ns.groupby('shape_name')))
P('   yield by polymer batch: '+'; '.join(f'{c} {g.rec.sum()}/{len(g)}' for c,g in ns.groupby('category')))
T=pd.read_csv('release_offset_runs_v20.csv') if os.path.exists('release_offset_runs_v20.csv') else None
# ---------------------------------------------------------------- B5 phi_x in Table 3 (resin batches)
P('\n== B5. Same-batch comparison with the noise-corrected tortuosity phi_x ==')
rng=np.random.default_rng(0)
def perm_kw(groups,n=20000):
    allv=np.concatenate(groups); sizes=[len(g) for g in groups]; H0=stats.kruskal(*groups).statistic; cnt=0
    for _ in range(n):
        p=rng.permutation(allv); i=0; gs=[]
        for s in sizes: gs.append(p[i:i+s]); i+=s
        if stats.kruskal(*gs).statistic>=H0: cnt+=1
    return (cnt+1)/(n+1)
px=nl.groupby('pid').phi_excess.mean()
for cat,lab in [('RESIN (a=6 r=3)','6 mm'),('RESIN (a=9 r=4.5)','9 mm')]:
    sub=summ[(summ.category==cat)&(summ.shape_name!='Sphere')&summ.rec].copy(); sub['phix']=sub.pid.map(px)
    meds={short[s]:g.phix.median() for s,g in sub.groupby('shape_name')}; groups=[g.phix.dropna().values for _,g in sub.groupby('shape_name')]
    pval=perm_kw(groups); P(f'   {lab}: phi_x medians {dict((k,round(v,1)) for k,v in meds.items())}, permutation p = {pval:.3g}; disk/cylinder ratio {meds["Disk"]/meds["Cyl"]:.1f}, disk/cube {meds["Disk"]/meds["Cube"]:.1f}')
# ---------------------------------------------------------------- B15 continuous descriptors (161 particles)
P('\n== B15. Continuous shape descriptors vs drift metrics (particle level, 161) ==')
rows=[]
for r in summ[summ.rec].itertuples():
    a_,b_,c_=mv.dims(r); rows.append(dict(pid=r.pid,CSF=c_/np.sqrt(a_*b_),flat=c_/b_,elong=b_/a_,dv=(6*mv.true_volume(r)/np.pi)**(1/3),s=r.density/998.0,shape=short[r.shape_name]))
G=pd.DataFrame(rows)
pm=raw.groupby('pid').agg(eps=('drift_gradient','mean'),dstar=('drift_normalized','mean'),sig=('amplitude_normalized','mean'),phi=('tortuosity_pct','mean'),w=('settling_velocity_cm_s','mean'),V=('horizontal_drift_velocity_cm_s','mean')).reset_index()
G=G.merge(pm,on='pid').merge(px.rename('phix').reset_index(),on='pid')
for y in ['eps','dstar','sig','phix','w']:
    P(f'   {y:5s}: Spearman vs CSF {stats.spearmanr(G.CSF,G[y])[0]:+.2f} (p {stats.spearmanr(G.CSF,G[y])[1]:.1e}), flatness c/b {stats.spearmanr(G.flat,G[y])[0]:+.2f}, elongation b/a {stats.spearmanr(G.elong,G[y])[0]:+.2f}, dv {stats.spearmanr(G.dv,G[y])[0]:+.2f}, s {stats.spearmanr(G.s,G[y])[0]:+.2f}')
    X=np.column_stack([np.ones(len(G)),G.CSF,G.elong,np.log(G.dv),G.s]); yy=np.log(G[y].clip(lower=1e-3))
    b=np.linalg.lstsq(X,yy,rcond=None)[0]; r2=1-((yy-X@b)**2).sum()/((yy-yy.mean())**2).sum()
    D=pd.get_dummies(G['shape'],drop_first=True).astype(float).values; X2=np.column_stack([X,D]); b2=np.linalg.lstsq(X2,yy,rcond=None)[0]; r22=1-((yy-X2@b2)**2).sum()/((yy-yy.mean())**2).sum()
    P(f'          log {y} ~ CSF + b/a + log dv + s: R² {r2:.2f}; + shape class: {r22:.2f}')
# ---------------------------------------------------------------- B17 Galileo number, density ratio
P('\n== B17. Galileo number and density ratio by shape (particle level) ==')
G['Ga']=np.sqrt(9.81*(G.s-1).clip(lower=1e-6)*(G.dv/1000)**3)/1e-6
for s,g in G.groupby('shape'): P(f'   {s:4s}: Ga {g.Ga.quantile(.05):.0f}–{g.Ga.quantile(.95):.0f} (median {g.Ga.median():.0f}); ρp/ρw {g.s.min():.2f}–{g.s.max():.2f}')
P(f'   all: Ga {G.Ga.min():.0f}–{G.Ga.max():.0f}; density ratio {G.s.min():.2f}–{G.s.max():.2f}')
# ---------------------------------------------------------------- B19 particle-level versions of the §3.5 tests
P('\n== B19. Particle-level inference for the entry-offset and persistence tests ==')
import refraction_correction_v11 as rc
rows=[]
for key,ref,tr in rc.iter_corrected():
    x,y,z=tr['x_cm'].values,tr['y_cm'].values,tr['z_cm'].values; n=len(x)//2; dz=abs(z[-1]-z[0]); d=np.array([x[-1]-x[0],y[-1]-y[0]]); r0v=np.array([x[0],y[0]]); r0=np.hypot(*r0v)
    d1=np.array([x[n]-x[0],y[n]-y[0]]); d2=np.array([x[-1]-x[n],y[-1]-y[n]])
    rows.append(dict(key=key,r0c=r0,cos=(d@r0v)/(np.linalg.norm(d)*r0+1e-9),cosh=(d1@d2)/(np.linalg.norm(d1)*np.linalg.norm(d2)+1e-9)))
C=pd.DataFrame(rows).merge(raw[['key','pid','drift_gradient']],on='key').merge(pd.read_csv('refraction_diagnostics_v11.csv')[['key','fallback']],on='key'); C=C[~C.fallback]
pl=C.groupby('pid').agg(r0=('r0c','mean'),eps=('drift_gradient','mean'),cos=('cos','mean'),cosh=('cosh','mean'),n=('key','size')).reset_index()
P(f'   particle level (n={len(pl)}): Spearman r0–eps {stats.spearmanr(pl.r0,pl.eps)[0]:+.2f} (p {stats.spearmanr(pl.r0,pl.eps)[1]:.1e}) vs run level +0.29')
q=pl[pl.r0>0.5]; k=int((q.cos>0).sum()); P(f'   outward at particle level: {k}/{len(q)} = {k/len(q)*100:.0f}%, binomial p = {stats.binomtest(k,len(q)).pvalue:.2f} (run level 55%, p 0.14)')
k=int((pl.cosh>0).sum()); P(f'   half-window persistence at particle level: {k}/{len(pl)} = {k/len(pl)*100:.0f}%, p = {stats.binomtest(k,len(pl)).pvalue:.1e} (run level 66%)')
# ---------------------------------------------------------------- nested XGBoost / LightGBM
P('\n== Nested-CV gradient boosting baselines (outer 5-fold seed 42, inner 3-fold randomised search, 20 draws) ==')
d=mv.load(); X,y=d[mv.FEATS].values,d.w_corr.values
import xgboost as xgb, lightgbm as lgb
spaces={'XGBoost':(xgb.XGBRegressor(random_state=42,verbosity=0,n_jobs=4),{'n_estimators':[100,200,400],'max_depth':[2,3,4,6],'learning_rate':[0.03,0.05,0.1,0.2],'subsample':[0.7,0.85,1.0],'min_child_weight':[1,3,5]}),
        'LightGBM':(lgb.LGBMRegressor(random_state=42,verbose=-1,n_jobs=4),{'n_estimators':[100,200,400],'num_leaves':[4,8,15,31],'learning_rate':[0.03,0.05,0.1,0.2],'min_child_samples':[3,5,10],'subsample':[0.7,0.85,1.0],'subsample_freq':[1]})}
for name,(est,grid) in spaces.items():
    r2s=[]; oof=np.zeros(len(y))
    for tr,te in KFold(5,shuffle=True,random_state=42).split(X):
        rs=RandomizedSearchCV(est,grid,n_iter=20,cv=KFold(3,shuffle=True,random_state=1),scoring='r2',random_state=0,n_jobs=1).fit(X[tr],y[tr])
        oof[te]=rs.predict(X[te]); r2s.append(r2_score(y[te],oof[te]))
    P(f'   {name}: nested-CV R² {np.mean(r2s):.3f} ± {np.std(r2s):.3f} (pooled {r2_score(y,oof):.3f}); default-setting fold R²: {np.mean([r2_score(y[te],est.__class__(**{k:v for k,v in est.get_params().items() if k in ("random_state","verbosity","verbose","n_jobs")}).fit(X[tr],y[tr]).predict(X[te])) for tr,te in KFold(5,shuffle=True,random_state=42).split(X)]):.3f}')
P('   ensemble (RF 70% + MLP 30%), nested: 0.860 ± 0.047 (Section 3.6)')
# ---------------------------------------------------------------- Fig. 6 with grouped permutation importance
P('\n== Fig. 6 redraw: (B) grouped permutation importance ==')
from sklearn.ensemble import RandomForestRegressor
oof0,r0=mv.cv(d,KFold(5,shuffle=True,random_state=42))
groups={'Dimensions a, b, c':[0,1,2],'Density':[3],'Shape code':[4],'Derived (V, S, a/b, V/S)':[5,6,7,8]}
imp={k:[] for k in groups}; rng2=np.random.default_rng(0)
for tr,te in KFold(5,shuffle=True,random_state=42).split(X):
    pred_base,rf=mv.fit_predict(X[tr],y[tr],X[te]); base=r2_score(y[te],pred_base)
    from sklearn.preprocessing import StandardScaler; from sklearn.neural_network import MLPRegressor
    sc=StandardScaler().fit(X[tr]); nn=MLPRegressor(hidden_layer_sizes=(128,),alpha=0.01,random_state=42,max_iter=2000,early_stopping=True).fit(sc.transform(X[tr]),y[tr])
    for k,cols in groups.items():
        drops=[]
        for _ in range(10):
            Xp=X[te].copy(); perm=rng2.permutation(len(te))
            for c in cols: Xp[:,c]=X[te][perm,c]
            drops.append(base-r2_score(y[te],0.7*rf.predict(Xp)+0.3*nn.predict(sc.transform(Xp))))
        imp[k].append(np.mean(drops))
I={k:(np.mean(v),np.std(v)) for k,v in imp.items()}; P('   ensemble grouped permutation importance: '+'; '.join(f'{k} {m:.2f} ± {s:.2f}' for k,(m,s) in I.items()))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif'],'mathtext.fontset':'stix','font.size':12,'savefig.dpi':300})
style={'Cylinder':('C0','o','Cylinder'),'Half Cylinder':('C1','s','Half cylinder'),'Cube':('C2','D','Cube'),'Elliptic Cylinder':('C3','^','Disk'),'Box Shape Prism':('C4','v','Box prism'),'Wedge Shape Prism':('C5','P','Wedge prism'),'Sphere':('0.35','*','Sphere')}
fig,ax=plt.subplots(1,2,figsize=(11.9,5.2)); lim=31; xx=np.linspace(0,lim,50)
ax[0].fill_between(xx,0.8*xx,1.2*xx,color='0.9',label=r'$\pm$20%'); ax[0].plot(xx,xx,'k-',lw=1)
for k,(c,m,lab) in style.items():
    g=(d.shape_name==k).values; ax[0].scatter(d.w_corr[g],oof0[g],s=50,c=c,marker=m,edgecolors='k',linewidths=0.4,alpha=0.8,label=lab)
within=np.mean(np.abs(oof0-y)/y<=0.2)*100
ax[0].text(0.03,0.97,f'$R^2$ = {r0.mean():.3f} $\\pm$ {r0.std():.3f} (5-fold CV)\n{within:.0f}% within $\\pm$20%',transform=ax[0].transAxes,va='top')
ax[0].set_xlim(0,lim); ax[0].set_ylim(0,lim); ax[0].set_xlabel('Measured settling velocity (cm/s)'); ax[0].set_ylabel('Predicted settling velocity (cm/s)'); ax[0].set_title('(A)',fontweight='bold',loc='left'); ax[0].legend(fontsize=8.5,loc='lower right',framealpha=0.95)
names=list(I.keys())[::-1]; vals=[I[k][0] for k in names]; errs=[I[k][1] for k in names]
ax[1].barh(names,vals,xerr=errs,color='steelblue',ecolor='k',capsize=3)
for i,v in enumerate(vals): ax[1].text(v+errs[i]+0.01,i,f'{v:.2f}',va='center',fontsize=10)
ax[1].set_xlabel('Drop in out-of-fold $R^2$ when the feature group is shuffled'); ax[1].set_xlim(0,max(vals)*1.45); ax[1].set_title('(B)',fontweight='bold',loc='left')
fig.tight_layout(); os.makedirs('figures_v24',exist_ok=True)
for ext in ('png','pdf'): fig.savefig(f'figures_v24/Fig6_ml_permutation.{ext}')
P(f'   within ±20%: {within:.0f}%')
# ---------------------------------------------------------------- Text S6 tables
F=pd.read_csv('ml_formulas_v21.csv'); F['pid']=d.category.values+'|'+d.code.values
tb=F.groupby('batch').apply(lambda g: pd.Series({'n':len(g),'shape':g['shape'].iloc[0],'w_mean':g.w.mean(),'MAPE_random':np.mean(np.abs(g.oof-g.w)/g.w)*100,'MAPE_LOBO':np.mean(np.abs(g.lobo-g.w)/g.w)*100,'bias_LOBO':np.mean(g.lobo/g.w)})).reset_index()
tb['batch']=tb.batch.str.split('|').str[0]; tb['shape']=tb['shape'].map(short); tb=tb.sort_values('MAPE_LOBO'); tb.to_csv('table_S7_lobo_batches_v24.csv',index=False)
P('\n== Table S7 (LOBO per batch) ==\n'+tb.round(1).to_string(index=False))
open('analysis_v24.txt','w').write('\n'.join(out)+'\n'); G.to_csv('descriptors_v24.csv',index=False)
