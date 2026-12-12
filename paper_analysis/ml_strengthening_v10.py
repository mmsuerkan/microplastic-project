#!/usr/bin/env python3
"""
Second set of ML checks for manuscript v10 (complements ml_validation_v10.py):
  A. spheres: R2 of the baseline out-of-fold predictions without the 16 spheres, per-shape error,
     and the model retrained on the 224 non-spherical particles
  B. nested cross-validation: hyperparameters and ensemble weight chosen inside each outer fold
  C. fair scalar-descriptor test: size + density + ONE shape scalar (Psi or CSF) against the full
     nine-feature set  (adding Psi to a, b, c, V is uninformative because Psi is a function of them)
  D. 3D-feature test repeated with the REPEATABLE trajectory metrics (V, sigma) instead of
     delta*, phi, epsilon
Same ensemble and folds as the manuscript unless stated. Output: ml_strengthening_numbers_v10.txt
"""
import os
import sys
import warnings
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ml_validation_v10 as mv          # noqa: E402

REPO = mv.REPO
OUTER = KFold(5, shuffle=True, random_state=42)


def ens(Xtr, ytr, Xte, depth=10, leaf=4, alpha=0.01, w_rf=0.7):
    rf = RandomForestRegressor(n_estimators=100, max_depth=depth, min_samples_leaf=leaf, random_state=42).fit(Xtr, ytr)
    sc = StandardScaler().fit(Xtr)
    nn = MLPRegressor(hidden_layer_sizes=(128,), alpha=alpha, random_state=42, max_iter=2000, early_stopping=True).fit(sc.transform(Xtr), ytr)
    return rf.predict(Xte), nn.predict(sc.transform(Xte)), w_rf


def cv_feats(d, feats, target='w_corr'):
    X, y = d[feats].values, d[target].values
    oof, r2s = np.zeros(len(d)), []
    for tr, te in OUTER.split(X):
        a, b, w = ens(X[tr], y[tr], X[te])
        oof[te] = w * a + (1 - w) * b
        r2s.append(r2_score(y[te], oof[te]))
    return oof, np.array(r2s)


def line(lab, y, oof, r2s):
    return (f'{lab:58s} R2 {r2s.mean():.3f} +/- {r2s.std():.3f} | pooled {r2_score(y, oof):.3f} | '
            f'MAPE {np.mean(np.abs(oof-y)/y)*100:.1f}%')


def main():
    d = mv.load()
    y = d.w_corr.values
    out = []

    # ---------------- A. spheres
    out.append('=== A. spheres ===')
    oof, r2s = cv_feats(d, mv.FEATS)
    ns = (d.shape_name != 'Sphere').values
    out.append(line('baseline, all 240', y, oof, r2s))
    out.append(f'  same out-of-fold predictions, spheres excluded from the score (n = {ns.sum()}): pooled R2 {r2_score(y[ns], oof[ns]):.3f}, '
               f'MAPE {np.mean(np.abs(oof[ns]-y[ns])/y[ns])*100:.1f}%')
    d224 = d[ns].reset_index(drop=True)
    o2, r2 = cv_feats(d224, mv.FEATS)
    out.append(line('retrained on the 224 non-spherical particles', d224.w_corr.values, o2, r2))
    out.append('  per shape (baseline OOF): ' + '; '.join(
        f'{k} R2 {r2_score(y[d.shape_name==k], oof[d.shape_name==k]):.2f}, MAPE {np.mean(np.abs(oof[d.shape_name==k]-y[d.shape_name==k])/y[d.shape_name==k])*100:.0f}%'
        for k in sorted(d.shape_name.unique())))
    out.append(f'  target variance: all {y.var():.1f}, without spheres {y[ns].var():.1f} (cm/s)^2')

    # ---------------- B. nested CV
    out.append('\n=== B. nested cross-validation (inner 3-fold selection of RF depth/leaf, MLP alpha, ensemble weight) ===')
    X = d[mv.FEATS].values
    grid_rf = list(itertools.product((5, 10, None), (2, 4, 8)))
    grid_a = (0.001, 0.01, 0.1)
    grid_w = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    oofn, r2n, chosen = np.zeros(len(d)), [], []
    for tr, te in OUTER.split(X):
        inner = KFold(3, shuffle=True, random_state=0)
        best_rf, best_a = None, None
        sc_rf = {}
        for dep, lf in grid_rf:
            p = np.zeros(len(tr))
            for itr, ite in inner.split(tr):
                p[ite] = RandomForestRegressor(n_estimators=100, max_depth=dep, min_samples_leaf=lf, random_state=42).fit(X[tr][itr], y[tr][itr]).predict(X[tr][ite])
            sc_rf[(dep, lf)] = (r2_score(y[tr], p), p)
        best_rf = max(sc_rf, key=lambda k: sc_rf[k][0])
        sc_nn = {}
        for a in grid_a:
            p = np.zeros(len(tr))
            for itr, ite in inner.split(tr):
                s = StandardScaler().fit(X[tr][itr])
                p[ite] = MLPRegressor(hidden_layer_sizes=(128,), alpha=a, random_state=42, max_iter=2000, early_stopping=True).fit(s.transform(X[tr][itr]), y[tr][itr]).predict(s.transform(X[tr][ite]))
            sc_nn[a] = (r2_score(y[tr], p), p)
        best_a = max(sc_nn, key=lambda k: sc_nn[k][0])
        best_w = max(grid_w, key=lambda w: r2_score(y[tr], w * sc_rf[best_rf][1] + (1 - w) * sc_nn[best_a][1]))
        a_, b_, _ = ens(X[tr], y[tr], X[te], depth=best_rf[0], leaf=best_rf[1], alpha=best_a)
        oofn[te] = best_w * a_ + (1 - best_w) * b_
        r2n.append(r2_score(y[te], oofn[te]))
        chosen.append((best_rf, best_a, best_w))
    out.append(line('nested CV (selection inside each outer fold)', y, oofn, np.array(r2n)))
    out.append('  chosen per outer fold (RF depth, leaf | alpha | RF weight): ' + '; '.join(f'{c[0][0]},{c[0][1]} | {c[1]} | {c[2]}' for c in chosen))

    # ---------------- C. fair scalar-descriptor test
    out.append('\n=== C. scalar shape descriptors: size + density + one scalar vs the full nine features ===')
    g = pd.read_csv(os.path.join(REPO, 'epe_analysis', 'gogus_reconciled.csv'))[['category', 'code', 'Psi']]
    e = d.merge(g, on=['category', 'code'])
    assert len(e) == 240
    dm = [mv.dims(r) for r in e.itertuples()]
    e['CSF'] = [c / np.sqrt(a * b) for a, b, c in dm]
    e['d_v'] = [(6 * mv.true_volume(r) / np.pi) ** (1 / 3) for r in e.itertuples()]
    ye = e.w_corr.values
    for lab, feats in (('size + density                      (d_v, rho)', ['d_v', 'density']),
                       ('size + density + Psi                (d_v, rho, Psi)', ['d_v', 'density', 'Psi']),
                       ('size + density + CSF                (d_v, rho, CSF)', ['d_v', 'density', 'CSF']),
                       ('size + density + Psi + CSF', ['d_v', 'density', 'Psi', 'CSF']),
                       ('full nine features', mv.FEATS)):
        o, r = cv_feats(e, feats)
        out.append(line(lab, ye, o, r))

    # ---------------- D. repeatable trajectory metrics as features (161 particles)
    out.append('\n=== D. 3D-feature test with the repeatable metrics (161 particles, target w_corr) ===')
    r3 = pd.read_csv(os.path.join(REPO, 'analysis_3d', 'results_3d.csv'))
    t = r3.groupby(['category', 'code'])[['horizontal_drift_velocity_cm_s', 'amplitude_cm', 'drift_normalized', 'tortuosity_pct', 'drift_gradient']].mean().reset_index()
    m = d.merge(t, on=['category', 'code'])
    ym = m.w_corr.values
    for lab, extra in (('nine features', []), ('+ delta*, phi, eps (manuscript test)', ['drift_normalized', 'tortuosity_pct', 'drift_gradient']),
                       ('+ V, sigma (repeatable metrics)', ['horizontal_drift_velocity_cm_s', 'amplitude_cm']), ('+ sigma only', ['amplitude_cm'])):
        o, r = cv_feats(m, mv.FEATS + extra)
        out.append(line(lab, ym, o, r))
    out.append(f'  (Spearman correlation of particle-mean V with w_corr: {m.horizontal_drift_velocity_cm_s.corr(m.w_corr, method="spearman"):.2f})')

    txt = '\n'.join(out)
    open(os.path.join(HERE, 'ml_strengthening_numbers_v10.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
