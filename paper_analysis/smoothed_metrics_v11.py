#!/usr/bin/env python3
"""
v11 metric protocol: every trajectory metric is computed from positions smoothed with a
Savitzky-Golay filter (window 9 frames = 0.18 s at 50 fps, order 2).

Why: path length is resolution dependent. Unsmoothed, the centroid noise (~0.2 mm per axis) adds to
the path at every frame, so the tortuosity of slow particles is inflated the most (elliptic
cylinders: 23.5 % raw vs ~10 % smoothed); see horizontal_noise_window_sensitivity_v10.csv.
0.18 s lies well above the frame-scale noise and well below the oscillation period of the particles
(the helical period of the disks is ~0.7-1 s).

Outputs (this folder):
  results_3d_smoothed_v11.csv   same columns as results_3d.csv -> feeds make_figures_v10.py
  smoothed_numbers_v11.txt      every number quoted in the manuscript that depends on the protocol
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import horizontal_noise_check_v10 as h          # noqa: E402  (py3.9-safe loaders for the repo pipeline)

WIN, ORDER = 9, 2
metrics_mod = h._load('trajectory_metrics')
SHAPES = ['Box Shape Prism', 'Cube', 'Cylinder', 'Elliptic Cylinder', 'Half Cylinder', 'Wedge Shape Prism']


def smoothed_results():
    ref = pd.read_csv(os.path.join(h.ROOT, 'analysis_3d', 'results_3d.csv'))
    ref['key'] = ref.category + '|' + ref.code + '|' + ref.repeat + '|' + ref.date.astype(str)
    ref = ref.set_index('key')
    base = os.path.join(h.ROOT, 'processed_results')
    rows = []
    for pair in h.find_paired_experiments(os.path.join(base, 'experiments.json')):
        key = f"{pair['MAK']['category']}|{pair['code']}|{pair['repeat']}|{pair['date']}"
        if key not in ref.index:
            continue
        tr = h.reconstruct_trajectory_3d(os.path.join(base, pair['MAK']['path'], 'auto_tracking_results.csv'),
                                         os.path.join(base, pair['ANG']['path'], 'auto_tracking_results.csv'))
        t = tr['time'].values
        for c in ('x_cm', 'y_cm', 'z_cm'):
            tr[c] = savgol_filter(tr[c].values, WIN, ORDER)
        tr['vx'], tr['vy'], tr['vz'] = (np.gradient(tr[c].values, t) for c in ('x_cm', 'y_cm', 'z_cm'))
        r = ref.loc[key].to_dict()
        r.update(metrics_mod.compute_all_metrics(tr, r['d_eq_cm']))
        rows.append(r)
    d = pd.DataFrame(rows)
    assert len(d) == len(ref)
    return d, ref.reset_index()


def icc1(df, col):
    g = df.groupby('pid')[col]
    n, N, k = g.ngroups, len(df), g.size()
    k0 = (N - (k ** 2).sum() / N) / (n - 1)
    msb = (k * (g.mean() - df[col].mean()) ** 2).sum() / (n - 1)
    msw = ((df[col] - g.transform('mean')) ** 2).sum() / (N - n)
    return float((msb - msw) / (msb + (k0 - 1) * msw))


def boot(df, col, nboot=2000, seed=42):
    rng = np.random.default_rng(seed)
    ids = df.pid.unique()
    groups = {i: g for i, g in df.groupby('pid')}
    v = [icc1(pd.concat([groups[i].assign(pid=str(j)) for j, i in enumerate(rng.choice(ids, len(ids)))], ignore_index=True), col)
         for _ in range(nboot)]
    return np.percentile(v, [2.5, 97.5])


def main():
    d, raw = smoothed_results()
    d.drop(columns=['key'], errors='ignore').to_csv(os.path.join(HERE, 'results_3d_smoothed_v11.csv'), index=False)
    C = dict(w='settling_velocity_cm_s', V='horizontal_drift_velocity_cm_s', ds='drift_normalized', phi='tortuosity_pct',
             eps='drift_gradient', re='reynolds_number', sig='amplitude_cm')
    d['pid'] = d.category + '|' + d.code
    out = [f'PROTOCOL: Savitzky-Golay, window {WIN} frames ({WIN/50:.2f} s), order {ORDER}; runs {len(d)}, particles {d.pid.nunique()}']
    chg = {k: (np.median(d[c]) / np.median(raw[c])) for k, c in C.items()}
    out.append('median smoothed/raw: ' + ', '.join(f'{k} {v:.3f}' for k, v in chg.items()))

    p = d.groupby(['pid', 'shape_name'])[list(C.values())].mean().reset_index()
    out.append('\nTABLE 2 (particle level, mean ± sd):  shape | N | w | V | delta* | phi | eps | Re')
    fmt = lambda s, n: f'{s.mean():.{n}f}±{s.std():.{n}f}'
    for k in SHAPES + ['All']:
        g = p if k == 'All' else p[p.shape_name == k]
        out.append(f'  {k:18s} {len(g):3d} | {fmt(g[C["w"]],2)} | {fmt(g[C["V"]],2)} | {fmt(g[C["ds"]],2)} | {fmt(g[C["phi"]],2)} | {fmt(g[C["eps"]],3)} | {g[C["re"]].mean():.0f}±{g[C["re"]].std():.0f}')
    ec, cy = p[p.shape_name == 'Elliptic Cylinder'][C['phi']], p[p.shape_name == 'Cylinder'][C['phi']]
    out.append(f'phi: run-level range {d[C["phi"]].min():.1f}-{d[C["phi"]].max():.1f} %; EC/cylinder ratio of means {ec.mean()/cy.mean():.2f}')
    out.append(f'eps: run-level range {d[C["eps"]].min():.3f}-{d[C["eps"]].max():.3f}; particle mean {p[C["eps"]].mean():.3f}')

    out.append('\nKRUSKAL-WALLIS across shapes (particle level):')
    for k in ('w', 'ds', 'phi', 'eps', 'V'):
        H, pv = stats.kruskal(*[p.loc[p.shape_name == s, C[k]] for s in SHAPES])
        out.append(f'  {k:4s} H = {H:5.1f}  p = {pv:.1e}')
    u = stats.mannwhitneyu(p.loc[p.shape_name == 'Cylinder', C['w']], p.loc[p.shape_name == 'Elliptic Cylinder', C['w']])
    out.append(f'  Mann-Whitney cylinders vs EC in w: p = {u.pvalue:.1e}')
    u = stats.mannwhitneyu(ec, p.loc[p.shape_name != 'Elliptic Cylinder', C['phi']])
    out.append(f'  Mann-Whitney EC vs all others in phi: p = {u.pvalue:.1e}')

    out.append('\nHORIZONTAL VELOCITY:')
    out.append(f'  particle mean V {p[C["V"]].mean():.2f}±{p[C["V"]].std():.2f}; mean V / mean w = {p[C["V"]].mean()/p[C["w"]].mean():.3f}')
    vw = d[C['V']] / d[C['w']]
    out.append(f'  run-level V/w range {vw.min():.2f}-{vw.max():.2f}; 95th pct {vw.quantile(.95):.2f}; runs with V/w>1: {(vw>1).sum()}')
    vnet = d.drift_cm / d.duration_s
    out.append(f'  net lateral velocity / V: median {np.median(vnet/d[C["V"]]):.2f};  w/V range {(1/vw).min():.2f}-{(1/vw).max():.1f}')
    wv = 1 / vw
    for k in ('ds', 'eps'):
        m = d[C[k]] > 0
        sl, ic, r, _, _ = stats.linregress(np.log(wv[m]), np.log(d.loc[m, C[k]]))
        out.append(f'  power law {k} ~ (w/V)^{sl:+.2f}, R2 = {r*r:.3f}')

    out.append('\nTORTUOSITY-DRIFT CORRELATION (Pearson phi vs delta*):')
    r, pv = stats.pearsonr(d[C['phi']], d[C['ds']]); out.append(f'  runs      r = {r:+.2f} (p = {pv:.1e})')
    r, pv = stats.pearsonr(p[C['phi']], p[C['ds']]); out.append(f'  particles r = {r:+.2f} (p = {pv:.3f}), r2 = {r*r:.3f}')
    out.append('  within shape (runs): ' + ', '.join(f'{s} {stats.pearsonr(g[C["phi"]], g[C["ds"]])[0]:+.2f}' for s, g in d.groupby('shape_name')))
    e = d[d.shape_name == 'Elliptic Cylinder']
    out.append(f'  EC: max phi {e[C["phi"]].max():.1f} %, max eps {e[C["eps"]].max():.3f}; '
               f'runs with eps>0.30: {(d[C["eps"]]>0.30).sum()}, their max phi {d.loc[d[C["eps"]]>0.30, C["phi"]].max():.1f} %')

    out.append('\nICC(1) (particles with >=2 runs):  metric | ICC [95% CI] | shape-adjusted [95% CI] | within-particle CV (median %)')
    kk = d.groupby('pid').size()
    r2 = d[d.pid.isin(kk[kk >= 2].index)].copy()
    out.append(f'  particles {r2.pid.nunique()}, runs {len(r2)}')
    for lab in ('w', 'V', 'phi', 'sig', 'ds', 'eps'):
        c = C[lab]
        r2[c + '_adj'] = r2[c] - r2.groupby('shape_name')[c].transform('mean')
        a, b = boot(r2, c), boot(r2, c + '_adj')
        cv = r2.groupby('pid')[c].agg(lambda x: x.std(ddof=1) / x.mean()).median() * 100
        out.append(f'  {lab:4s} {icc1(r2, c):.2f} [{a[0]:.2f}, {a[1]:.2f}] | {icc1(r2, c+"_adj"):.2f} [{b[0]:.2f}, {b[1]:.2f}] | {cv:.0f}')
    txt = '\n'.join(out)
    open(os.path.join(HERE, 'smoothed_numbers_v11.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
