#!/usr/bin/env python3
"""Shape vs size/density/fabrication confounding check (reply to the 2026-10-09 colleague comment).
Particle-level (n=161, refraction-corrected v11 data). Three controls:
 (1) same-resin print batches (a=6 and a=9 mm): cube / cylinder / disk at equal nominal size, same printer and resin;
 (2) size-density window Deq 2.5-5.5 mm, rho 1050-1250 kg/m3 (five shapes, no disks);
 (3) covariate adjustment: y ~ log Deq + rho, F-test for adding shape; Kruskal-Wallis on residuals.
Writes confounding_numbers_v13.txt."""
import pandas as pd, numpy as np
from scipy import stats
import warnings; warnings.filterwarnings('ignore')
r = pd.read_csv('results_3d_refraction_v11.csv'); r['pid'] = r.category + '|' + r.code; r['Deq'] = r.d_eq_cm * 10
pm = r.groupby(['pid', 'shape_name', 'category'], as_index=False).agg(Deq=('Deq', 'mean'), rho=('density_kg_m3', 'mean'),
        w=('settling_velocity_cm_s', 'mean'), V=('horizontal_drift_velocity_cm_s', 'mean'), phi=('tortuosity_pct', 'mean'), eps=('drift_gradient', 'mean'))
short = {'Box Shape Prism': 'BSP', 'Cube': 'Cube', 'Cylinder': 'Cyl', 'Elliptic Cylinder': 'Disk', 'Half Cylinder': 'HC', 'Wedge Shape Prism': 'WSP'}
pm['S'] = pm.shape_name.map(short)
out = []
def P(*a): s = ' '.join(str(x) for x in a); print(s); out.append(s)

P('== (1) same-resin print batches ==')
for cat in ['RESIN (a=6 r=3)', 'RESIN (a=9 r=4.5)']:
    x = pm[pm.category == cat]
    P(f'{cat}: n per shape', x.groupby('S').size().to_dict(), '| Deq med', x.groupby('S').Deq.median().round(1).to_dict(), '| rho med', x.groupby('S').rho.median().round(0).to_dict())
    for col in ['w', 'V', 'phi', 'eps']:
        H, p = stats.kruskal(*[y[col].values for _, y in x.groupby('S')])
        P(f'   {col:4s} medians', x.groupby('S')[col].median().round(3).to_dict(), f'KW p={p:.3f}')
rs = pm[pm.category.str.startswith('RESIN')]
for col in ['w', 'V', 'phi', 'eps']:
    a = rs[rs.S == 'Disk'][col]; b = rs[rs.S != 'Disk'][col]
    P(f'resin disks vs resin cubes+cylinders: {col:4s} {a.median():.2f} (n={len(a)}) vs {b.median():.2f} (n={len(b)}), MWU p={stats.mannwhitneyu(a, b).pvalue:.1e}')

P('\n== (2) size-density window Deq 2.5-5.5 mm, rho 1050-1250 kg/m3 ==')
m = pm[(pm.Deq.between(2.5, 5.5)) & (pm.rho.between(1050, 1250))]
P('n =', len(m), 'per shape', m.groupby('S').size().to_dict())
for col in ['w', 'V', 'phi', 'eps']:
    H, p = stats.kruskal(*[y[col].values for _, y in m.groupby('S')])
    P(f'   {col:4s} medians', m.groupby('S')[col].median().round(3).to_dict(), f'KW H={H:.1f} p={p:.2g}')
for a, b in [('Cube', 'Cyl'), ('BSP', 'Cyl'), ('Cube', 'HC'), ('BSP', 'HC'), ('Cyl', 'WSP'), ('Cyl', 'HC')]:
    P(f'   w {a} vs {b}: {m[m.S == a].w.median():.1f} vs {m[m.S == b].w.median():.1f} cm/s, MWU p={stats.mannwhitneyu(m[m.S == a].w, m[m.S == b].w).pvalue:.3f}')
c = pm[pm.S == 'Cyl']
P(f'cylinders: Spearman w~Deq {stats.spearmanr(c.w, c.Deq)[0]:.2f} (p={stats.spearmanr(c.w, c.Deq)[1]:.1e}); small-light (Deq<=5.5 & rho<=1250) n={((c.Deq <= 5.5) & (c.rho <= 1250)).sum()} w med {c[(c.Deq <= 5.5) & (c.rho <= 1250)].w.median():.1f}; large-or-dense n={((c.Deq > 5.5) | (c.rho > 1250)).sum()} w med {c[(c.Deq > 5.5) | (c.rho > 1250)].w.median():.1f}')

P('\n== (3) covariate adjustment, n=161: y ~ log Deq + rho (+ shape) ==')
def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; yh = X @ b; return yh, ((y - yh) ** 2).sum()
D = pd.get_dummies(pm.S, drop_first=True).astype(float).values
Xb = np.column_stack([np.ones(len(pm)), np.log(pm.Deq), pm.rho]); Xf = np.column_stack([Xb, D])
for col, y in [('log w', np.log(pm.w.values)), ('V', pm.V.values), ('log phi', np.log(pm.phi.values)), ('log eps', np.log(pm.eps.clip(lower=1e-3).values))]:
    yh, rb = ols(y, Xb); _, rf = ols(y, Xf); tss = ((y - y.mean()) ** 2).sum()
    df1 = D.shape[1]; df2 = len(y) - Xf.shape[1]; F = ((rb - rf) / df1) / (rf / df2); p = 1 - stats.f.cdf(F, df1, df2)
    res = pd.Series(y - yh, index=pm.index); H, pk = stats.kruskal(*[res[pm.S == s].values for s in pm.S.unique()])
    P(f'{col:8s} R2 {1 - rb / tss:.2f} -> {1 - rf / tss:.2f}; F({df1},{df2})={F:.1f} p={p:.1e}; KW residuals p={pk:.1e}; residual medians', {k: round(v, 2) for k, v in res.groupby(pm.S).median().items()})
open('confounding_numbers_v13.txt', 'w').write('\n'.join(out) + '\n')
