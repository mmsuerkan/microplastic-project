#!/usr/bin/env python3
"""
Permutation importance for the whole ensemble (RF 70% + MLP 30%), as requested in the v11 review
comment (G. N. Yilmaz): impurity importances of the RF component can mislead for correlated features.

Protocol: same KFold(5, shuffle, 42) as the baseline CV (R2 = 0.859). In each fold the ensemble is fitted
on the training part; each feature is permuted 30 times in the held-out fold and the drop in R2 is recorded.
Reported: mean drop over folds (and its SD across folds).
Because permuting one of several correlated features underestimates them (the others still carry the
information), groups of correlated features are also permuted jointly (grouped permutation importance).
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ml_validation_v10 as mv

NREP = 30
GROUPS = {'size (a, b, c, volume, surface area)': ['a', 'b', 'c', 'volume', 'surface_area'],
          'form (shape code, aspect ratio)': ['shape_enc', 'aspect_ratio'],
          'V/SA ratio': ['vol_surf_ratio'],
          'density': ['density'],
          'all geometry (size + form + V/SA)': ['a', 'b', 'c', 'volume', 'surface_area', 'shape_enc', 'aspect_ratio', 'vol_surf_ratio']}


def main():
    d = mv.load(); F = mv.FEATS
    X, y = d[F].values, d.w_corr.values
    rng = np.random.default_rng(42)
    single = {f: [] for f in F}; grouped = {g: [] for g in GROUPS}; base = []
    for tr, te in KFold(5, shuffle=True, random_state=42).split(X):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        rf = mv.RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=4, random_state=42).fit(Xtr, ytr)
        sc = mv.StandardScaler().fit(Xtr)
        nn = mv.MLPRegressor(hidden_layer_sizes=(128,), alpha=0.01, random_state=42, max_iter=2000, early_stopping=True).fit(sc.transform(Xtr), ytr)
        pred = lambda Z: 0.7 * rf.predict(Z) + 0.3 * nn.predict(sc.transform(Z))
        r0 = r2_score(yte, pred(Xte)); base.append(r0)
        def drop(cols):
            idx = [F.index(c) for c in cols]; v = []
            for _ in range(NREP):
                Z = Xte.copy(); p = rng.permutation(len(Z)); Z[:, idx] = Z[p][:, idx]   # joint permutation keeps within-group correlation
                v.append(r0 - r2_score(yte, pred(Z)))
            return np.mean(v)
        for f in F: single[f].append(drop([f]))
        for g, cols in GROUPS.items(): grouped[g].append(drop(cols))
    out = [f'baseline fold R2 {np.mean(base):.3f} +/- {np.std(base):.3f}', '\n=== single-feature permutation importance (drop in R2, held-out folds) ===']
    s = pd.DataFrame({f: (np.mean(v), np.std(v)) for f, v in single.items()}, index=['mean', 'sd']).T.sort_values('mean', ascending=False)
    out += [f'  {f:16s} {r["mean"]:.3f} +/- {r["sd"]:.3f}  (share {r["mean"] / s["mean"].clip(lower=0).sum() * 100:.0f}%)' for f, r in s.iterrows()]
    out.append('\n=== grouped permutation importance ===')
    out += [f'  {g:40s} {np.mean(v):.3f} +/- {np.std(v):.3f}' for g, v in grouped.items()]
    C = d[F].corr(method='spearman').round(2)
    out.append('\n=== Spearman correlation among features ===\n' + C.to_string())
    txt = '\n'.join(out); print(txt)
    open(os.path.join(mv.HERE, 'permutation_importance_v25.txt'), 'w').write(txt + '\n')
    s.to_csv(os.path.join(mv.HERE, 'permutation_importance_v25.csv'))


if __name__ == '__main__':
    main()
