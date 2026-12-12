#!/usr/bin/env python3
"""
v11 companions to make_figures_v10.py, drawn from the smoothed-trajectory protocol:
  Fig. 3  representative 3D trajectories (particle closest to the shape's median tortuosity; all of its releases)
  Fig. 7  normalised drift and drift gradient against the velocity ratio w/V
Input : results_3d_smoothed_v11.csv (from smoothed_metrics_v11.py) + the raw tracks of the repository
Output: figures_v11/Fig3_trajectories.(png|pdf), figures_v11/Fig7_velocity_ratio.(png|pdf)
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import horizontal_noise_check_v10 as h          # noqa: E402
from smoothed_metrics_v11 import WIN, ORDER     # noqa: E402

OUT = os.path.join(HERE, 'figures_v11')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 11, 'savefig.dpi': 300})
LABEL = {'Elliptic Cylinder': 'Disk'}
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results_3d_smoothed_v11.csv')
OUT = sys.argv[2] if len(sys.argv) > 2 else OUT
FIG7_ONLY = '--fig7-only' in sys.argv
os.makedirs(OUT, exist_ok=True)
ORDERED = ['Cylinder', 'Half Cylinder', 'Cube', 'Elliptic Cylinder', 'Box Shape Prism', 'Wedge Shape Prism']
STYLE = {'Cylinder': ('C0', 'o'), 'Half Cylinder': ('C1', 's'), 'Cube': ('C2', 'D'),
         'Elliptic Cylinder': ('C3', '^'), 'Box Shape Prism': ('C4', 'v'), 'Wedge Shape Prism': ('C5', 'P')}


def main():
    d = pd.read_csv(CSV)
    d['pid'] = d.category + '|' + d.code
    d['key'] = d.category + '|' + d.code + '|' + d.repeat + '|' + d.date.astype(str)
    part = d.groupby(['pid', 'shape_name']).agg(phi=('tortuosity_pct', 'mean'), w=('settling_velocity_cm_s', 'mean'),
                                                n=('key', 'size')).reset_index()
    base = os.path.join(h.ROOT, 'processed_results')
    pairs = {f"{p['MAK']['category']}|{p['code']}|{p['repeat']}|{p['date']}": p
             for p in h.find_paired_experiments(os.path.join(base, 'experiments.json'))}

    fig = plt.figure(figsize=(15, 10))
    for i, shape in enumerate([] if FIG7_ONLY else ORDERED):
        g = part[part.shape_name == shape]
        multi = g[g.n >= 2] if (g.n >= 2).any() else g            # prefer a particle with repeat releases
        rep = multi.iloc[(multi.phi - g.phi.median()).abs().argsort().iloc[0]]
        ax = fig.add_subplot(2, 3, i + 1, projection='3d')
        for key in d.loc[d.pid == rep.pid, 'key']:
            p = pairs[key]
            tr = h.reconstruct_trajectory_3d(os.path.join(base, p['MAK']['path'], 'auto_tracking_results.csv'),
                                             os.path.join(base, p['ANG']['path'], 'auto_tracking_results.csv'))
            x, y, z = (savgol_filter(tr[c].values, WIN, ORDER) for c in ('x_cm', 'y_cm', 'z_cm'))
            x, y, z = x - x[0], y - y[0], -(z - z[0])
            ax.plot(x, y, z, color=STYLE[shape][0], lw=1.6, alpha=0.9)
            ax.plot(x, np.full_like(y, 3), z, color='0.6', lw=0.6, alpha=0.6)      # X-Z projection
            ax.plot(np.full_like(x, -3), y, z, color='0.6', lw=0.6, alpha=0.6)     # Y-Z projection
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_zlim(-28.5, 0)
        ax.set_xlabel('X (cm)', fontsize=9); ax.set_ylabel('Y (cm)', fontsize=9); ax.set_zlabel('Z (cm)', fontsize=9)
        ax.set_title(f'{LABEL.get(shape, shape)}\n' + rf'$w$ = {g.w.mean():.1f} cm/s, $\varphi$ = {g.phi.mean():.1f}%', fontsize=11, fontweight='bold')
        ax.view_init(elev=18, azim=-60)
    fig.tight_layout()
    for ext in (() if FIG7_ONLY else ('png', 'pdf')):
        fig.savefig(os.path.join(OUT, f'Fig3_trajectories.{ext}'))
    plt.close(fig)

    d['wv'] = d.settling_velocity_cm_s / d.horizontal_drift_velocity_cm_s
    fig, ax = plt.subplots(1, 2, figsize=(11.9, 4.7))
    for a, col, lab, ttl in ((ax[0], 'drift_normalized', r'$\delta^*$ (–)', '(A)'), (ax[1], 'drift_gradient', r'$\varepsilon$ (–)', '(B)')):
        for k in ORDERED:
            g = d[d.shape_name == k]
            a.scatter(g.wv, g[col], s=50, c=STYLE[k][0], marker=STYLE[k][1], edgecolors='k', linewidths=0.4, alpha=0.75, label=LABEL.get(k, k))
        a.set_xscale('log'); a.set_xlim(0.5, 30); a.set_xlabel(r'$w/V$ (–)'); a.set_ylabel(lab)
        a.set_title(ttl, fontweight='bold'); a.legend(fontsize=8.5, framealpha=0.95); a.grid(True, which='both', ls='--', alpha=0.3)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'Fig7_velocity_ratio.{ext}'))
    plt.close(fig)
    print('written to', OUT)


if __name__ == '__main__':
    main()
