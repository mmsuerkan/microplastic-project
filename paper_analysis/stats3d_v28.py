#!/usr/bin/env python3
"""v28: 3D statistics that depend on D_eq (Table 1, Table 2, Kruskal-Wallis, phi-delta* correlations, ICC,
w/V power laws, ranges), computed from a run-level snapshot and its smoothed counterpart.

Usage: python3 stats3d_v28.py <raw_snapshot.csv> <smoothed_snapshot.csv> <out.txt>
Run once on the v27 inputs (must reproduce the manuscript) and once on the v28 inputs (disk fix)."""
import sys
import numpy as np, pandas as pd
from scipy import stats

RAW, SMO, OUT = sys.argv[1:4]
ORDER = ['Box Shape Prism', 'Cube', 'Cylinder', 'Elliptic Cylinder', 'Half Cylinder', 'Wedge Shape Prism']
out = []
def P(s=''): print(s); out.append(s)

def load(path):
    r = pd.read_csv(path)
    r['pid'] = r.category + '|' + r.code
    r['deq'] = r.d_eq_cm * 10
    r['wV'] = r.settling_velocity_cm_s / r.horizontal_drift_velocity_cm_s
    r['Vw'] = 1 / r.wV
    return r

M = {'w': 'settling_velocity_cm_s', 'V': 'horizontal_drift_velocity_cm_s', 'dstar': 'drift_normalized',
     'phi': 'tortuosity_pct', 'eps': 'drift_gradient', 'Re': 'reynolds_number', 'sig': 'amplitude_cm'}

def particle(r):
    agg = {k: (v, 'mean') for k, v in M.items()}
    agg.update(shape=('shape_name', 'first'), deq=('deq', 'first'), rho=('density_kg_m3', 'first'),
               a=('a_mm', 'first'), b=('b_mm', 'first'), c=('c_mm', 'first'))
    return r.groupby('pid').agg(**agg)

def icc1(df, col):
    g = df.groupby('pid')[col]
    k = g.size(); df2 = df[df.pid.isin(k[k >= 2].index)]
    g = df2.groupby('pid')[col]; n = g.ngroups; N = len(df2); ni = g.size().values
    grand = df2[col].mean(); means = g.mean()
    ssb = (ni * (means.values - grand) ** 2).sum(); ssw = ((df2[col] - df2.pid.map(means)) ** 2).sum()
    msb, msw = ssb / (n - 1), ssw / (N - n)
    k0 = (N - (ni ** 2).sum() / N) / (n - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw), n, N

def icc_boot(df, col, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    k = df.groupby('pid').size(); ids = k[k >= 2].index.values
    sub = {i: g for i, g in df[df.pid.isin(ids)].groupby('pid')}
    vals = []
    for _ in range(B):
        pick = rng.choice(ids, len(ids), replace=True)
        parts = []
        for j, i in enumerate(pick):
            g = sub[i].copy(); g['pid'] = f'b{j}'; parts.append(g)
        vals.append(icc1(pd.concat(parts), col)[0])
    return np.percentile(vals, [2.5, 97.5])

for lab, path in (('UNSMOOTHED', RAW), ('SMOOTHED', SMO)):
    r = load(path); p = particle(r)
    P(f'\n################ {lab}: {len(r)} runs, {len(p)} particles')
    if lab == 'UNSMOOTHED':
        P('\n== Table 1 (particle level) ==')
        for s in ORDER:
            g = p[p['shape'] == s]
            P(f'  {s:18s} N {len(g):3d} | a {g.a.mean():.2f}±{g.a.std():.2f} | b {g.b.mean():.2f}±{g.b.std():.2f} | '
              f'c {g.c.mean():.2f} | rho {g.rho.mean():.0f}±{g.rho.std():.0f} | Deq {g.deq.mean():.2f}±{g.deq.std():.2f}')
        P(f'  161: Deq {p.deq.min():.2f}-{p.deq.max():.2f} (mean {p.deq.mean():.2f}±{p.deq.std():.2f}); rho {p.rho.min():.0f}-{p.rho.max():.0f} (mean {p.rho.mean():.0f}±{p.rho.std():.0f})')
        big = p.sort_values('deq', ascending=False).head(5)
        P('  largest Deq particles: ' + '; '.join(f'{i} ({s}) {d:.2f}' for i, s, d in zip(big.index, big['shape'], big.deq)))
        P('  shape ranking by mean Deq: ' + ' > '.join(f'{s} {v:.2f}' for s, v in p.groupby('shape').deq.mean().sort_values(ascending=False).items()))
    P('\n== Table 2 (particle-level mean ± SD) ==')
    for s in ORDER + ['All']:
        g = p if s == 'All' else p[p['shape'] == s]
        P(f'  {s:18s} N {len(g):3d} | w {g.w.mean():.2f}±{g.w.std():.2f} | V {g.V.mean():.2f}±{g.V.std():.2f} | '
          f'd* {g.dstar.mean():.2f}±{g.dstar.std():.2f} | phi {g.phi.mean():.2f}±{g.phi.std():.2f} | '
          f'eps {g.eps.mean():.3f}±{g.eps.std():.3f} | Re {g.Re.mean():.0f}±{g.Re.std():.0f}')
    P(f'  run-level ranges: Re {r.reynolds_number.min():.0f}-{r.reynolds_number.max():.0f}; d* {r.drift_normalized.min():.2f}-{r.drift_normalized.max():.2f}; '
      f'w/V {r.wV.min():.2f}-{r.wV.max():.2f}; V/w {r.Vw.min():.2f}-{r.Vw.max():.2f}; phi {r.tortuosity_pct.min():.1f}-{r.tortuosity_pct.max():.1f}')
    P(f'  disk Re (particle) {p[p["shape"]=="Elliptic Cylinder"].Re.mean():.0f}±{p[p["shape"]=="Elliptic Cylinder"].Re.std():.0f}; '
      f'disk Re (run) {r[r.shape_name=="Elliptic Cylinder"].reynolds_number.min():.0f}-{r[r.shape_name=="Elliptic Cylinder"].reynolds_number.max():.0f}')
    P('\n== Kruskal-Wallis across 6 shapes (particle level) ==')
    for k in ['w', 'dstar', 'phi', 'eps', 'V', 'Re']:
        h, pv = stats.kruskal(*[p[p['shape'] == s][k] for s in ORDER])
        P(f'  {k:6s} H {h:.1f} p {pv:.2e}')
    ec = p[p['shape'] == 'Elliptic Cylinder']; oth = p[p['shape'] != 'Elliptic Cylinder']
    P(f'  MWU phi disk vs others p {stats.mannwhitneyu(ec.phi, oth.phi).pvalue:.1e}; '
      f'd* disk vs others p {stats.mannwhitneyu(ec.dstar, oth.dstar).pvalue:.1e} (disk median {ec.dstar.median():.2f}, others {oth.dstar.median():.2f})')
    P('  d* rank of shapes by mean: ' + ' > '.join(f'{s} {v:.2f}' for s, v in p.groupby('shape').dstar.mean().sort_values(ascending=False).items()))
    P('\n== phi vs d* (Pearson) ==')
    rr = stats.pearsonr(r.tortuosity_pct, r.drift_normalized); rp = stats.pearsonr(p.phi, p.dstar)
    P(f'  runs r {rr[0]:.3f} (p {rr[1]:.1e}) r2 {rr[0]**2:.3f} | particles r {rp[0]:.3f} (p {rp[1]:.3g}) r2 {rp[0]**2:.3f}')
    P('  within shape (runs): ' + ', '.join(f'{s} {stats.pearsonr(g.tortuosity_pct, g.drift_normalized)[0]:+.2f}' for s, g in r.groupby('shape_name')))
    P('  within shape (particles): ' + ', '.join(f'{s} {stats.pearsonr(g.phi, g.dstar)[0]:+.2f}' for s, g in p.groupby('shape')))
    P('\n== power laws vs w/V (293 runs) ==')
    for k, c in (('d*', 'drift_normalized'), ('eps', 'drift_gradient')):
        ok = (r[c] > 0) & np.isfinite(r.wV)
        sl, ic, rv, pv, se = stats.linregress(np.log(r.wV[ok]), np.log(r[c][ok]))
        P(f'  {k}: exponent {sl:+.2f}, R2 {rv**2:.3f}')
    if lab == 'UNSMOOTHED':
        P('\n== ICC(1), particles with >= 2 runs ==')
        for k, c in (('w', 'settling_velocity_cm_s'), ('V', 'horizontal_drift_velocity_cm_s'), ('phi', 'tortuosity_pct'),
                     ('sigma', 'amplitude_cm'), ('d*', 'drift_normalized'), ('eps', 'drift_gradient')):
            v, n, N = icc1(r, c); lo, hi = icc_boot(r, c)
            cv = r.groupby('pid')[c].agg(lambda x: x.std() / x.mean() if len(x) > 1 else np.nan).median()
            P(f'  {k:6s} ICC {v:.2f} ({lo:.2f}-{hi:.2f}) | n particles {n}, runs {N} | median within-particle CV {cv*100:.0f}%')
        rr2 = r.copy()
        for c in ('drift_normalized', 'drift_gradient'):
            rr2[c] = rr2[c] - rr2.groupby('shape_name')[c].transform('mean')
            P(f'  shape-mean removed {c}: ICC {icc1(rr2, c)[0]:.2f}')

open(OUT, 'w').write('\n'.join(out) + '\n')
