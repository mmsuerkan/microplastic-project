#!/usr/bin/env python3
"""
Regenerates manuscript Figs. 2, 4, 5, 6 and 10 from the run-level 3D results (n = 293).

Why: the embedded versions carried wrong figure numbers in their titles ("Figure 8" on Fig. 5, etc.),
a missing glyph for the proportionality sign, kernel densities that extended below zero, an empty
panel (Fig. 10C), and -- in Fig. 10 -- histograms for Lofty et al. (2026) although that study
publishes ranges only, not per-particle data. Here no figure carries a title (captions live in the
manuscript), KDEs are reflected at zero, and Lofty et al. appear as reported ranges.

Usage:  python3 make_figures_v10.py [metrics.csv] [outdir]
        metrics.csv defaults to the repository results_3d.csv; pass another file with the same
        columns to redraw the figures for a different metric protocol (e.g. smoothed trajectories).
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/microplastic-project-corrected/analysis_3d/results_3d.csv')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'figures_v10')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 12, 'axes.titlesize': 13, 'axes.titleweight': 'bold',
                     'savefig.dpi': 300})
SHAPES = ['Cylinder', 'Half Cylinder', 'Cube', 'Elliptic Cylinder', 'Box Shape Prism', 'Wedge Shape Prism']
STYLE = {'Cylinder': ('C0', 'o'), 'Half Cylinder': ('C1', 's'), 'Cube': ('C2', 'D'),
         'Elliptic Cylinder': ('C3', '^'), 'Box Shape Prism': ('C4', 'v'), 'Wedge Shape Prism': ('C5', 'P')}
LABEL = {'Elliptic Cylinder': 'Disk'}      # display name (the data files keep the original class name)
LOFTY = {'deq': (0.40, 1.86), 'w': (0.38, 3.38), 're': (2, 55)}      # ranges reported by Lofty et al. (2026)


def save(fig, name):
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'))
    plt.close(fig)


def scatter(ax, d, x, y, size=None, legend=True):
    for k in SHAPES:
        c, m = STYLE[k]
        g = d[d.shape_name == k]
        s = 55 if size is None else 18 + 150 * (g[size] - d[size].min()) / (d[size].max() - d[size].min())
        ax.scatter(g[x], g[y], s=s, c=c, marker=m, edgecolors='k', linewidths=0.4, alpha=0.75, label=LABEL.get(k, k))
    if legend:
        ax.legend(fontsize=8.5, framealpha=0.95)
    ax.grid(True, ls='--', alpha=0.3)


def kde(ax, d, col, log=False, xmax=None):
    """KDE per shape; reflected at zero for non-negative metrics so that no density leaks below 0."""
    for k in SHAPES:
        v = d.loc[d.shape_name == k, col].values
        v = np.log10(v) if log else v
        lo, hi = (v.min() - 0.3, v.max() + 0.3) if log else (0.0, xmax or v.max() * 1.15)
        x = np.linspace(lo, hi, 400)
        kd = gaussian_kde(v)
        y = kd(x) if log else kd(x) + kd(-x)
        xx = 10 ** x if log else x
        ax.plot(xx, y, color=STYLE[k][0], lw=1.8, label=LABEL.get(k, k))
        ax.fill_between(xx, y, color=STYLE[k][0], alpha=0.15)
    if log:
        ax.set_xscale('log')
    ax.set_ylabel('Density')
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7.5, framealpha=0.95)
    ax.grid(True, ls='--', alpha=0.3)


def main():
    d = pd.read_csv(CSV)
    d['deq'] = d.d_eq_cm * 10
    d['w'], d['V'] = d.settling_velocity_cm_s, d.horizontal_drift_velocity_cm_s
    d['phi'], d['eps'], d['dstar'], d['re'] = d.tortuosity_pct, d.drift_gradient, d.drift_normalized, d.reynolds_number
    d['rho'] = d.density_kg_m3

    # Fig. 2 -- size vs density, size distribution
    fig, ax = plt.subplots(1, 2, figsize=(11.9, 4.9))
    scatter(ax[0], d, 'deq', 'rho', size='w')
    ax[0].set_xlabel(r'$D_{eq}$ (mm)'); ax[0].set_ylabel(r'Density (kg/m$^3$)'); ax[0].set_title('(A) Particle size vs. density')
    ax[0].text(0.97, 0.04, r'Marker size $\propto$ $w$', transform=ax[0].transAxes, ha='right', style='italic', fontsize=10)
    kde(ax[1], d, 'deq', xmax=12)
    ax[1].set_xlabel(r'$D_{eq}$ (mm)'); ax[1].set_title('(B) Size distribution by shape')
    save(fig, 'Fig2_size_density')

    # Fig. 4 -- distributions
    fig, ax = plt.subplots(2, 3, figsize=(11.6, 8.6))
    for a, col, lab, ttl in ((ax[0, 0], 'w', r'$w$ (cm/s)', '(A) Settling velocity'), (ax[0, 1], 'V', r'$V$ (cm/s)', '(B) Horizontal velocity')):
        bp = a.boxplot([d.loc[d.shape_name == k, col] for k in SHAPES], patch_artist=True, widths=0.55,
                       flierprops=dict(marker='o', markersize=3.5, alpha=0.6))
        for patch, k in zip(bp['boxes'], SHAPES):
            patch.set_facecolor(STYLE[k][0]); patch.set_alpha(0.6)
        a.set_xticklabels([LABEL.get(k, k).replace(' ', '\n') for k in SHAPES], fontsize=8)
        a.set_ylabel(lab); a.set_title(ttl); a.grid(True, axis='y', ls='--', alpha=0.3)
    kde(ax[0, 2], d, 'dstar'); ax[0, 2].set_xlabel(r'$\delta^*$ (–)'); ax[0, 2].set_title('(C) Normalised drift')
    kde(ax[1, 0], d, 'phi'); ax[1, 0].set_xlabel(r'$\varphi$ (%)'); ax[1, 0].set_title('(D) Tortuosity')
    kde(ax[1, 1], d, 'eps'); ax[1, 1].set_xlabel(r'$\varepsilon$ (–)'); ax[1, 1].set_title('(E) Drift gradient')
    kde(ax[1, 2], d, 're', log=True); ax[1, 2].set_xlabel(r'$Re_p$ (–)'); ax[1, 2].set_title('(F) Reynolds number')
    save(fig, 'Fig4_distributions')

    # Fig. 5 -- decoupling
    fig, ax = plt.subplots(1, 2, figsize=(11.9, 4.9))
    scatter(ax[0], d, 'phi', 'dstar'); ax[0].set_xlabel(r'$\varphi$ (%)'); ax[0].set_ylabel(r'$\delta^*$ (–)'); ax[0].set_title('(A) Tortuosity vs. normalised drift')
    scatter(ax[1], d, 'phi', 'eps'); ax[1].set_xlabel(r'$\varphi$ (%)'); ax[1].set_ylabel(r'$\varepsilon$ (–)'); ax[1].set_title('(B) Tortuosity vs. drift gradient')
    save(fig, 'Fig5_decoupling')

    # Fig. 6 -- velocity dependence
    fig, ax = plt.subplots(1, 2, figsize=(11.9, 5.4))
    scatter(ax[0], d, 'deq', 'w'); ax[0].set_xlabel(r'$D_{eq}$ (mm)'); ax[0].set_ylabel(r'$w$ (cm/s)'); ax[0].set_title('(A) Settling velocity vs. equivalent diameter')
    scatter(ax[1], d, 'rho', 'w', size='deq'); ax[1].set_xlabel(r'Density (kg/m$^3$)'); ax[1].set_ylabel(r'$w$ (cm/s)'); ax[1].set_title('(B) Settling velocity vs. density')
    ax[1].text(0.97, 0.04, r'Marker size $\propto$ $D_{eq}$', transform=ax[1].transAxes, ha='right', style='italic', fontsize=10)
    save(fig, 'Fig6_velocity_dependence')

    # Fig. 10 -- parameter space against the ranges reported by Lofty et al. (2026)
    fig, ax = plt.subplots(1, 3, figsize=(14.8, 4.6))
    for a, col, lab, ttl in ((ax[0], 'deq', r'$D_{eq}$ (mm)', '(A) Particle size'), (ax[1], 'w', r'$w$ (cm/s)', '(B) Settling velocity'),
                             (ax[2], 're', r'$Re_p$ (–)', '(C) Reynolds number')):
        lo, hi = LOFTY[col]
        bins = np.logspace(np.log10(min(lo, d[col].min()) * 0.8), np.log10(d[col].max() * 1.25), 34)
        a.hist(d[col], bins=bins, color='coral', alpha=0.75, edgecolor='white', linewidth=0.4, label='This study (n = 293 runs)')
        a.axvspan(lo, hi, color='steelblue', alpha=0.25, label='Lofty et al. (2026), reported range')
        a.set_xscale('log'); a.set_xlabel(lab); a.set_ylabel('Number of runs'); a.set_title(ttl)
        a.grid(True, which='both', ls='--', alpha=0.25); a.legend(fontsize=8.5, loc='upper left', framealpha=0.95)
        a.set_ylim(top=a.get_ylim()[1] * 1.25)
    save(fig, 'Fig10_parameter_space')
    print('figures written to', OUT)


if __name__ == '__main__':
    main()
