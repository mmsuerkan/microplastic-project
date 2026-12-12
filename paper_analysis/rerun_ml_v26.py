#!/usr/bin/env python3
"""v26: ML numbers recomputed with the corrected cylinder densities (density_fix_v26.py).
Scenarios: 'old' (densities as in the manuscript), 'fixed' (corrected), 'fixed_noABScyl' (corrected, the 17 ABS
cylinders, whose corrected density lies below that of water, removed). Output: rerun_ml_v26.txt"""
import os, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.metrics import r2_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv
_orig_load = mv.load
FIX = pd.read_csv(os.path.join(HERE, 'corrected_density_v26.csv'))[['category', 'code', 'density_fixed']]

def load_variant(kind):
    d = _orig_load()
    if kind == 'old':
        return d
    d = d.merge(FIX, on=['category', 'code']); d['density'] = d.density_fixed; d = d.drop(columns='density_fixed')
    if kind == 'fixed_noABScyl':
        d = d[d.category != 'ABS C'].reset_index(drop=True)
    return d

def err(y, p): return f'R2 {r2_score(y, p):.3f} | MAPE {np.mean(np.abs(p-y)/y)*100:.0f}% | within 20% {np.mean(np.abs(p-y)/y<=.2)*100:.0f}%'

out = []
P = lambda s: (print(s), out.append(s))
for kind in ('old', 'fixed', 'fixed_noABScyl'):
    d = load_variant(kind); y = d.w_corr.values
    P(f'\n######## {kind}: {len(d)} particles; density range {d.density.min():.0f}-{d.density.max():.0f} kg/m3')
    oof, r = mv.cv(d, KFold(5, shuffle=True, random_state=42))
    P(f'  random 5-fold: fold-mean R2 {r.mean():.3f} ± {r.std():.3f} | pooled {err(y, oof)}')
    P('  MAPE by shape: ' + ', '.join(f'{k} {np.mean(np.abs(oof[d.shape_name==k]-y[d.shape_name==k])/y[d.shape_name==k])*100:.0f}%' for k in sorted(d.shape_name.unique())))
    batch = (d.category + '|' + d.shape_name).values
    oL, _ = mv.cv(d, LeaveOneGroupOut(), batch)
    P(f'  leave-one-batch-out ({len(set(batch))} batches): pooled {err(y, oL)}')
    f = mv.formulas(d)
    ok = np.isfinite(f.dietrich.values)
    P(f'  Dietrich (1982) on {ok.sum()} particles with rho > rho_w: {err(y[ok], f.dietrich.values[ok])}')
    if kind != 'old':
        tab = []; mv.table4_rows(d, tab); [P(s) for s in tab[1:4]]
    # permutation importance (same protocol as permutation_importance_v25.py)
    F = mv.FEATS; X = d[F].values; rng = np.random.default_rng(42)
    G = {'size (a,b,c,volume,surface area)': ['a', 'b', 'c', 'volume', 'surface_area'], 'density': ['density']}
    single = {k: [] for k in F}; grp = {k: [] for k in G}
    for tr, te in KFold(5, shuffle=True, random_state=42).split(X):
        Xte, yte = X[te], y[te]
        rf = mv.RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=4, random_state=42).fit(X[tr], y[tr])
        sc = mv.StandardScaler().fit(X[tr])
        nn = mv.MLPRegressor(hidden_layer_sizes=(128,), alpha=0.01, random_state=42, max_iter=2000, early_stopping=True).fit(sc.transform(X[tr]), y[tr])
        pred = lambda Z: 0.7 * rf.predict(Z) + 0.3 * nn.predict(sc.transform(Z))
        r0 = r2_score(yte, pred(Xte))
        def drop(cols):
            idx = [F.index(c) for c in cols]; v = []
            for _ in range(30):
                Z = Xte.copy(); p = rng.permutation(len(Z)); Z[:, idx] = Z[p][:, idx]; v.append(r0 - r2_score(yte, pred(Z)))
            return np.mean(v)
        for k in F: single[k].append(drop([k]))
        for k, c in G.items(): grp[k].append(drop(c))
    s = sorted(((np.mean(v), np.std(v), k) for k, v in single.items()), reverse=True)
    P('  permutation (drop in R2): ' + ', '.join(f'{k} {m:.3f}±{sd:.3f}' for m, sd, k in s))
    P('  grouped: ' + ', '.join(f'{k} {np.mean(v):.2f}±{np.std(v):.2f}' for k, v in grp.items()))
    imp = mv.fit_predict(X, y, X)[1].feature_importances_
    P('  RF impurity (all data): ' + ', '.join(f'{k} {v:.3f}' for v, k in sorted(zip(imp, F), reverse=True)))
open(os.path.join(HERE, 'rerun_ml_v26.txt'), 'w').write('\n'.join(out) + '\n')
