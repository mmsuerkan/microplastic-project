#!/usr/bin/env python3
"""Every manuscript number that depends on the horizontal coordinates, recomputed from the
refraction-corrected trajectories (results_3d_refraction_v11.csv). Output: refraction_numbers_v11.txt"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from smoothed_metrics_v11 import icc1, boot
SH = ['Box Shape Prism', 'Cube', 'Cylinder', 'Elliptic Cylinder', 'Half Cylinder', 'Wedge Shape Prism']
C = dict(w='settling_velocity_cm_s', V='horizontal_drift_velocity_cm_s', ds='drift_normalized', phi='tortuosity_pct', eps='drift_gradient', re='reynolds_number', sig='amplitude_cm')
def holm(pv):
    pv = np.array(pv); o = np.argsort(pv); adj = np.empty(len(pv)); run = 0
    for rank, i in enumerate(o):
        run = max(run, (len(pv) - rank) * pv[i]); adj[i] = min(1, run)
    return adj
def main():
    d = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_v11.csv')); d['pid'] = d.category + '|' + d.code
    s = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_smoothed_v11.csv')); s['pid'] = s.category + '|' + s.code
    out = []
    fm = lambda x, n: f'{x.mean():.{n}f}±{x.std():.{n}f}'
    for lab, t in (('TABLE 2 (unsmoothed)', d), ('TABLE S1 (smoothed 0.18 s)', s)):
        p = t.groupby(['pid', 'shape_name'])[list(C.values())].mean().reset_index()
        out.append(f'\n{lab}: shape | N | w | V | delta* | phi | eps | Re')
        for k in SH + ['All']:
            g = p if k == 'All' else p[p.shape_name == k]
            out.append(f'  {k:18s} {len(g):3d} | {fm(g[C["w"]],2)} | {fm(g[C["V"]],2)} | {fm(g[C["ds"]],2)} | {fm(g[C["phi"]],2)} | {fm(g[C["eps"]],3)} | {g[C["re"]].mean():.0f}±{g[C["re"]].std():.0f}')
    p = d.groupby(['pid', 'shape_name'])[list(C.values())].mean().reset_index()
    ps = s.groupby(['pid', 'shape_name'])[list(C.values())].mean().reset_index()
    out.append(f'\nphi run range {d[C["phi"]].min():.1f}-{d[C["phi"]].max():.1f}; eps run range {d[C["eps"]].min():.3f}-{d[C["eps"]].max():.3f}; eps particle mean {p[C["eps"]].mean():.3f}')
    out.append(f'sigma particle level: {p[C["sig"]].mean()*10:.1f} ± {p[C["sig"]].std()*10:.1f} mm; by shape ' + ', '.join(f'{k} {v*10:.1f}' for k, v in p.groupby("shape_name")[C["sig"]].mean().items()))
    out.append('\nKRUSKAL-WALLIS (particle level)')
    for k in ('w', 'ds', 'phi', 'eps', 'V'):
        H, pv = stats.kruskal(*[p.loc[p.shape_name == x, C[k]] for x in SH]); out.append(f'  {k:4s} H={H:.1f} p={pv:.1e}')
    H, pv = stats.kruskal(*[ps.loc[ps.shape_name == x, C['phi']] for x in SH]); out.append(f'  phi smoothed: H={H:.1f} p={pv:.1e}')
    e_s = ps[ps.shape_name == 'Elliptic Cylinder'][C['phi']]; o_s = ps[ps.shape_name != 'Elliptic Cylinder'][C['phi']]
    out.append(f'  smoothed phi: disks {e_s.mean():.1f} ± {e_s.std():.1f}; other shape means {ps[ps.shape_name!="Elliptic Cylinder"].groupby("shape_name")[C["phi"]].mean().min():.1f}-{ps[ps.shape_name!="Elliptic Cylinder"].groupby("shape_name")[C["phi"]].mean().max():.1f}; MW disks vs others p={stats.mannwhitneyu(e_s,o_s).pvalue:.1e}')
    import itertools
    pairs = list(itertools.combinations(SH, 2))
    for col, lab in ((C['w'], 'w'), (C['phi'], 'phi')):
        adj = holm([stats.mannwhitneyu(p.loc[p.shape_name == a, col], p.loc[p.shape_name == b, col]).pvalue for a, b in pairs])
        sig = [(a[:4] + '-' + b[:4], f'{q:.1e}') for (a, b), q in zip(pairs, adj) if q < 0.05]
        out.append(f'  Holm {lab}: {len(sig)}/15 significant: {sig}')
    out.append('\nHORIZONTAL VELOCITY')
    out.append(f'  particle mean V {fm(p[C["V"]],2)}; mean V/mean w = {p[C["V"]].mean()/p[C["w"]].mean():.3f}; by shape ' + ', '.join(f'{k} {fm(g[C["V"]],2)}' for k, g in p.groupby('shape_name')))
    vw = d[C['V']] / d[C['w']]; vnet = d.drift_cm / d.duration_s
    out.append(f'  run V/w range {vw.min():.2f}-{vw.max():.2f}; 95th pct {vw.quantile(.95):.2f}; runs V/w>1: {(vw>1).sum()}; net/V median {np.median(vnet/d[C["V"]]):.2f}; w/V range {(1/vw).min():.2f}-{(1/vw).max():.1f}')
    for k in ('ds', 'eps'):
        m = d[C[k]] > 0; sl, ic, r, _, _ = stats.linregress(np.log((1/vw)[m]), np.log(d.loc[m, C[k]])); out.append(f'  power law {k} ~ (w/V)^{sl:+.2f}, R2={r*r:.3f}')
    out.append('\nTORTUOSITY-DRIFT')
    r, pv = stats.pearsonr(d[C['phi']], d[C['ds']]); out.append(f'  runs r={r:+.2f} (p={pv:.1e})')
    r, pv = stats.pearsonr(p[C['phi']], p[C['ds']]); out.append(f'  particles r={r:+.2f} (p={pv:.3f}) r2={r*r:.3f}')
    out.append('  within shape: ' + ', '.join(f'{k} {stats.pearsonr(g[C["phi"]], g[C["ds"]])[0]:+.2f}' for k, g in d.groupby('shape_name')))
    e = d[d.shape_name == 'Elliptic Cylinder']
    out.append(f'  disks: max eps {e[C["eps"]].max():.3f}; runs eps>=0.05: {(e[C["eps"]]>=0.05).sum()}/{len(e)}; eps of phi-max run (phi={e[C["phi"]].max():.1f}) = {e.loc[e[C["phi"]].idxmax(), C["eps"]]:.3f}')
    for thr in (0.30, 0.25):
        hi = d[d[C['eps']] > thr]; out.append(f'  runs eps>{thr}: {hi.shape_name.value_counts().to_dict()} max phi {hi[C["phi"]].max() if len(hi) else float("nan"):.1f}')
    out.append(f'  max eps by shape: ' + ', '.join(f'{k} {v:.3f}' for k, v in d.groupby('shape_name')[C['eps']].max().items()) + f'; share eps<0.1: {(d[C["eps"]]<0.1).mean()*100:.0f}%')
    w = pd.read_csv(os.path.join(HERE, 'refraction_phi_windows_v11.csv'))
    pw = w.groupby(['pid', 'shape'])[[c for c in w.columns if c.startswith('phi_')]].mean().reset_index()
    out.append('\nTABLE S2 phi by window (particle means): ' + ' | '.join(f"{c}: disks {pw.loc[pw['shape']=='Elliptic Cylinder',c].mean():.1f} cyl {pw.loc[pw['shape']=='Cylinder',c].mean():.1f} ratio {pw.loc[pw['shape']=='Elliptic Cylinder',c].mean()/pw.loc[pw['shape']=='Cylinder',c].mean():.1f}" for c in pw.columns if c.startswith('phi_')))
    out.append('  all shapes by window: ' + pw.groupby('shape')[[c for c in pw.columns if c.startswith('phi_')]].mean().round(1).to_string().replace('\n', '\n  '))
    out.append(f'  median phi unsmoothed {d[C["phi"]].median():.1f} -> 0.18 s {s[C["phi"]].median():.1f}; V smoothed/unsmoothed median ratio {np.median(s[C["V"]]/d[C["V"]]):.2f}')
    out.append('\nICC(1), particles with >=2 runs: metric | ICC [CI] | shape-adjusted [CI] | within-particle CV %')
    kk = d.groupby('pid').size(); r2 = d[d.pid.isin(kk[kk >= 2].index)].copy(); out.append(f'  particles {r2.pid.nunique()} runs {len(r2)}')
    for lab in ('w', 'V', 'phi', 'sig', 'ds', 'eps'):
        c = C[lab]; r2[c + '_adj'] = r2[c] - r2.groupby('shape_name')[c].transform('mean')
        a, b = boot(r2, c), boot(r2, c + '_adj'); cv = r2.groupby('pid')[c].agg(lambda x: x.std(ddof=1) / x.mean()).median() * 100
        out.append(f'  {lab:4s} {icc1(r2,c):.2f} [{a[0]:.2f}, {a[1]:.2f}] | {icc1(r2,c+"_adj"):.2f} [{b[0]:.2f}, {b[1]:.2f}] | {cv:.0f}')
    kk = s.groupby('pid').size(); s2 = s[s.pid.isin(kk[kk >= 2].index)].copy(); c = C['phi']; s2[c + '_adj'] = s2[c] - s2.groupby('shape_name')[c].transform('mean')
    out.append(f'  phi smoothed: ICC {icc1(s2,c):.2f}, shape-adjusted {icc1(s2,c+"_adj"):.2f}')
    txt = '\n'.join(out); open(os.path.join(HERE, 'refraction_numbers_v11.txt'), 'w').write(txt + '\n'); print(txt)
if __name__ == '__main__':
    main()
