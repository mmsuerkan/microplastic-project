#!/usr/bin/env python3
"""
§3.8 Psi test redone with permutation importance of the whole ensemble (follow-up to the v11 review comment).
Same protocol as permutation_importance_v25.py (KFold(5, shuffle, 42); 30 shuffles per feature in each held-out fold;
drop in R2), with the Gogus bounding-prism factor Psi (gogus_reconciled.csv) as a tenth feature.
Also reported: RF impurity importances (fold means, as in methods_numbers.py) and grouped permutations.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv

NREP = 30
g = pd.read_csv(os.path.join(mv.REPO, 'epe_analysis', 'gogus_reconciled.csv'))
pc = [c for c in g.columns if c.lower() == 'psi'][0]
d = mv.load().merge(g[['category', 'code', pc]].rename(columns={pc: 'psi'}), on=['category', 'code'])
assert len(d) == 240
F = mv.FEATS + ['psi']
GROUPS = {'size (a, b, c, volume, surface area)': ['a', 'b', 'c', 'volume', 'surface_area'],
          'form (shape code, aspect ratio, Psi)': ['shape_enc', 'aspect_ratio', 'psi'],
          'form without Psi (shape code, aspect ratio)': ['shape_enc', 'aspect_ratio'],
          'Psi + shape code': ['psi', 'shape_enc']}
X, y = d[F].values, d.w_corr.values
rng = np.random.default_rng(42)
single = {f: [] for f in F}; grouped = {k: [] for k in GROUPS}; base, imp = [], []
for tr, te in KFold(5, shuffle=True, random_state=42).split(X):
    rf = mv.RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=4, random_state=42).fit(X[tr], y[tr])
    sc = mv.StandardScaler().fit(X[tr])
    nn = mv.MLPRegressor(hidden_layer_sizes=(128,), alpha=0.01, random_state=42, max_iter=2000, early_stopping=True).fit(sc.transform(X[tr]), y[tr])
    pred = lambda Z: 0.7 * rf.predict(Z) + 0.3 * nn.predict(sc.transform(Z))
    Xte, yte = X[te], y[te]; r0 = r2_score(yte, pred(Xte)); base.append(r0); imp.append(rf.feature_importances_)
    def drop(cols):
        idx = [F.index(c) for c in cols]; v = []
        for _ in range(NREP):
            Z = Xte.copy(); p = rng.permutation(len(Z)); Z[:, idx] = Z[p][:, idx]; v.append(r0 - r2_score(yte, pred(Z)))
        return np.mean(v)
    for f in F: single[f].append(drop([f]))
    for k, cols in GROUPS.items(): grouped[k].append(drop(cols))
s = pd.DataFrame({f: (np.mean(v), np.std(v)) for f, v in single.items()}, index=['mean', 'sd']).T
s['impurity'] = np.mean(imp, axis=0); s = s.sort_values('mean', ascending=False)
out = [f'10 features (9 + Psi): fold R2 {np.mean(base):.3f} +/- {np.std(base):.3f}  (manuscript: 0.863 +/- 0.030)',
       '\nfeature          permutation dR2 (mean +/- sd over folds) | rank | RF impurity | rank']
ir = s.impurity.rank(ascending=False).astype(int)
for i, (f, r) in enumerate(s.iterrows(), 1):
    out.append(f'  {f:14s} {r["mean"]:.3f} +/- {r["sd"]:.3f} | {i:2d} | {r["impurity"]:.3f} | {ir[f]:2d}')
out.append('\ngrouped permutation:'); out += [f'  {k:45s} {np.mean(v):.3f} +/- {np.std(v):.3f}' for k, v in grouped.items()]
out.append('\nSpearman rho of Psi with: ' + ', '.join(f'{c} {d[["psi", c]].corr("spearman").iloc[0, 1]:+.2f}' for c in mv.FEATS))
txt = '\n'.join(out); print(txt)
open(os.path.join(HERE, 'permutation_importance_psi_v25.txt'), 'w').write(txt + '\n')
s.to_csv(os.path.join(HERE, 'permutation_importance_psi_v25.csv'))
