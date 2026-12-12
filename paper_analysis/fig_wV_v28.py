#!/usr/bin/env python3
"""v28: normalised drift delta* and drift gradient eps versus the velocity ratio w/V (manuscript Section 3.5, Fig. 6
in the v13 numbering), redrawn with the disk fix (delta* of the disks uses D_eq = (a a t)^(1/3)).
Same palette/markers as make_figures_v10.py; a power-law fit (log-log least squares, 293 runs) is overlaid.
Usage: python3 fig_wV_v28.py [snapshot.csv] [outdir]"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results_3d_snapshot_v28.csv')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'figures_v28')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 12, 'savefig.dpi': 300})
SHAPES = ['Cylinder', 'Half Cylinder', 'Cube', 'Elliptic Cylinder', 'Box Shape Prism', 'Wedge Shape Prism']
STYLE = {'Cylinder': ('C0', 'o'), 'Half Cylinder': ('C1', 's'), 'Cube': ('C2', 'D'),
         'Elliptic Cylinder': ('C3', '^'), 'Box Shape Prism': ('C4', 'v'), 'Wedge Shape Prism': ('C5', 'P')}
d = pd.read_csv(CSV)
d['wV'] = d.settling_velocity_cm_s / d.horizontal_drift_velocity_cm_s
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
lines = []
for a, col, lab, tag in ((ax[0], 'drift_normalized', r'Normalised drift $\delta^*$', '(A)'),
                         (ax[1], 'drift_gradient', r'Drift gradient $\varepsilon$', '(B)')):
    for k in SHAPES:
        c, m = STYLE[k]; g = d[d.shape_name == k]
        a.scatter(g.wV, g[col], s=45, c=c, marker=m, edgecolors='k', linewidths=0.4, alpha=0.75, label=k)
    ok = d[col] > 0
    sl, ic, rv, _, _ = stats.linregress(np.log(d.wV[ok]), np.log(d[col][ok]))
    xx = np.logspace(np.log10(d.wV.min()), np.log10(d.wV.max()), 50)
    a.plot(xx, np.exp(ic) * xx ** sl, 'k--', lw=1.2, label=f'power law, exponent {sl:+.2f} ($R^2$ = {rv**2:.2f})')
    lines.append(f'{col}: exponent {sl:+.3f}, R2 {rv**2:.4f}')
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel(r'Velocity ratio $w/V$'); a.set_ylabel(lab)
    a.set_xticks([0.5, 1, 2, 5, 10]); a.set_xticklabels(['0.5', '1', '2', '5', '10'])
    a.grid(True, which='both', ls='--', alpha=0.3); a.text(0.02, 0.96, tag, transform=a.transAxes, fontweight='bold', va='top')
ax[0].legend(fontsize=8, framealpha=0.95, loc='upper left', bbox_to_anchor=(0.0, 0.92))
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, f'Fig6_wV_ratio.{ext}'))
print('\n'.join(lines))
