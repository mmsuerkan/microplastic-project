#!/usr/bin/env python3
"""v26 (part 2): Table 3 rows, Psi test, Dietrich on the particles denser than water, nested XGBoost/LightGBM,
for the manuscript densities ('old') and the corrected cylinder densities ('fixed'). Output: rerun_ml2_v26.txt"""
import os, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.metrics import r2_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv
FIX = pd.read_csv(os.path.join(HERE, 'corrected_density_v26.csv'))[['category', 'code', 'density_fixed']]
_load = mv.load
def load_variant(kind):
    d = _load()
    if kind == 'fixed':
        d = d.merge(FIX, on=['category', 'code']); d['density'] = d.density_fixed; d = d.drop(columns='density_fixed')
    return d
out = []
P = lambda s: (print(s, flush=True), out.append(s))
g = pd.read_csv(os.path.join(mv.REPO, 'epe_analysis', 'gogus_reconciled.csv')); pc = [c for c in g.columns if c.lower() == 'psi'][0]
for kind in ('old', 'fixed'):
    d = load_variant(kind); y = d.w_corr.values; X = d[mv.FEATS].values
    P(f'\n######## {kind}')
    tab = []; mv.table4_rows(d, tab); [P(s) for s in tab]
    oof, r = mv.cv(d, KFold(5, shuffle=True, random_state=42))
    trs = []
    for tr, te in KFold(5, shuffle=True, random_state=42).split(X):
        trs.append(r2_score(y[tr], mv.fit_predict(X[tr], y[tr], X[tr])[0]))
    P(f'  full 240: CV R2 {r.mean():.3f} ± {r.std():.3f} | train {np.mean(trs):.3f} | gap {np.mean(trs)-r.mean():.3f}')
    f = mv.formulas(d); ok = np.isfinite(f.dietrich.values) & (d.density.values > mv.RHO_W)
    P(f'  subset denser than water: n={ok.sum()} | Dietrich R2 {r2_score(y[ok], f.dietrich.values[ok]):.3f} MAPE {np.mean(np.abs(f.dietrich.values[ok]-y[ok])/y[ok])*100:.0f}% | '
      f'ensemble OOF on same R2 {r2_score(y[ok], oof[ok]):.3f} MAPE {np.mean(np.abs(oof[ok]-y[ok])/y[ok])*100:.0f}%')
    # Psi test
    e = d.merge(g[['category', 'code', pc]].rename(columns={pc: 'psi'}), on=['category', 'code']); F = mv.FEATS + ['psi']
    o2, r2 = mv.cv(e, KFold(5, shuffle=True, random_state=42), feats=F)
    Xe, ye = e[F].values, e.w_corr.values; rng = np.random.default_rng(42); imp = {k: [] for k in F}
    for tr, te in KFold(5, shuffle=True, random_state=42).split(Xe):
        rf = mv.RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=4, random_state=42).fit(Xe[tr], ye[tr])
        sc = mv.StandardScaler().fit(Xe[tr])
        nn = mv.MLPRegressor(hidden_layer_sizes=(128,), alpha=0.01, random_state=42, max_iter=2000, early_stopping=True).fit(sc.transform(Xe[tr]), ye[tr])
        pred = lambda Z: 0.7 * rf.predict(Z) + 0.3 * nn.predict(sc.transform(Z)); b0 = r2_score(ye[te], pred(Xe[te]))
        for k in F:
            i = F.index(k); v = []
            for _ in range(30):
                Z = Xe[te].copy(); Z[:, i] = Z[rng.permutation(len(Z)), i]; v.append(b0 - r2_score(ye[te], pred(Z)))
            imp[k].append(np.mean(v))
    s = sorted(((np.mean(v), np.std(v), k) for k, v in imp.items()), reverse=True)
    P(f'  Psi as 10th feature: CV R2 {r2.mean():.3f} ± {r2.std():.3f}; permutation: ' + ', '.join(f'{k} {m:.3f}±{sd:.3f}' for m, sd, k in s))
    # nested boosting
    import xgboost as xgb, lightgbm as lgb
    spaces = {'XGBoost': (xgb.XGBRegressor(random_state=42, verbosity=0, n_jobs=4), {'n_estimators': [100, 200, 400], 'max_depth': [2, 3, 4, 6], 'learning_rate': [0.03, 0.05, 0.1, 0.2], 'subsample': [0.7, 0.85, 1.0], 'min_child_weight': [1, 3, 5]}),
              'LightGBM': (lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=4), {'n_estimators': [100, 200, 400], 'num_leaves': [4, 8, 15, 31], 'learning_rate': [0.03, 0.05, 0.1, 0.2], 'min_child_samples': [3, 5, 10], 'subsample': [0.7, 0.85, 1.0], 'subsample_freq': [1]})}
    for name, (est, grid) in spaces.items():
        rs2 = []; dflt = []
        for tr, te in KFold(5, shuffle=True, random_state=42).split(X):
            rs = RandomizedSearchCV(est, grid, n_iter=20, cv=KFold(3, shuffle=True, random_state=1), scoring='r2', random_state=0, n_jobs=1).fit(X[tr], y[tr])
            rs2.append(r2_score(y[te], rs.predict(X[te])))
            dflt.append(r2_score(y[te], est.__class__(random_state=42, n_jobs=4, **({'verbosity': 0} if name == 'XGBoost' else {'verbose': -1})).fit(X[tr], y[tr]).predict(X[te])))
        P(f'  {name}: default fold R2 {np.mean(dflt):.3f}; nested tuned {np.mean(rs2):.3f} ± {np.std(rs2):.3f}')
open(os.path.join(HERE, 'rerun_ml2_v26.txt'), 'w').write('\n'.join(out) + '\n')
