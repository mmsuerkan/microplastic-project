#!/usr/bin/env python3
"""Fig. 9 redrawn: (A) unchanged OOF parity plot; (B) permutation importance of the whole ensemble
(permutation_importance_v25.csv: mean drop in held-out R2 over 5 folds, error bar = SD across folds)."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv

d = mv.load(); oof, r2s = mv.cv(d, KFold(5, shuffle=True, random_state=42)); y = d.w_corr.values
imp = pd.read_csv(os.path.join(HERE, 'permutation_importance_v25.csv'), index_col=0).sort_values('mean')
names = {'a': 'a', 'b': 'b', 'c': 'c', 'density': 'Density', 'shape_enc': 'Shape code', 'volume': 'Volume',
         'surface_area': 'Surface area', 'aspect_ratio': 'Aspect ratio', 'vol_surf_ratio': 'V/SA ratio'}
style = [('Cylinder', '#0072B2', 'o', 'Cylinder'), ('Half Cylinder', '#E69F00', 's', 'Half cylinder'),
         ('Cube', '#009E73', 'D', 'Cube'), ('Wedge Shape Prism', '#8B4513', 'x', 'Wedge prism'),
         ('Box Shape Prism', '#7B3294', 'p', 'Box prism'), ('Elliptic Cylinder', '#CC3311', '^', 'Elliptic cylinder'),
         ('Sphere', '#555555', '*', 'Sphere')]
plt.rcParams.update({'font.size': 13, 'savefig.dpi': 300, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(10.8, 5.04), gridspec_kw={'width_ratios': [1, 1]})
xx = np.linspace(0, 31, 50)
ax[0].fill_between(xx, 0.8 * xx, 1.2 * xx, color='0.92', lw=0)
ax[0].plot(xx, xx, color='0.3', lw=1.3)
ax[0].text(22.2, 18.3, r'$\pm$20%', color='0.45')
for k, c, m, lab in style:
    g = (d.shape_name == k).values
    kw = dict(c=c, marker=m, label=lab, s=36 if m != '*' else 30)
    if m != 'x': kw.update(edgecolors='white', linewidths=0.5)
    ax[0].scatter(y[g], oof[g], **kw)
within = np.mean(np.abs(oof - y) / y <= 0.2) * 100
ax[0].set_title('(A)', loc='left', fontsize=13); ax[0].text(0.03, 0.97, f'R² = {r2s.mean():.3f} ± {r2s.std():.3f} (5-fold CV)\n{within:.0f}% within ±20%', transform=ax[0].transAxes, va='top')
ax[0].set_xlim(0, 30.3); ax[0].set_ylim(0, 30.3)
ax[0].set_xlabel('Measured settling velocity (cm/s)'); ax[0].set_ylabel('Predicted settling velocity (cm/s)')
ax[0].legend(fontsize=10, loc='lower right', frameon=False, handletextpad=0.3)
lbl = [names[i] for i in imp.index]
ax[1].barh(lbl, imp['mean'], xerr=imp['sd'], color='#4682B4', height=0.6, error_kw=dict(ecolor='0.3', capsize=3, lw=1))
for i, (v, s) in enumerate(zip(imp['mean'], imp['sd'])):
    ax[1].text(v + s + 0.005, i, f'{v:.3f}', va='center', fontsize=10, color='0.25')
ax[1].set_xlim(0, (imp['mean'] + imp['sd']).max() * 1.2)
ax[1].xaxis.grid(True, color='0.9'); ax[1].set_axisbelow(True)
ax[1].set_xlabel('Permutation importance of the ensemble\n(decrease in cross-validated R²)')
ax[1].set_title('(B)', loc='left', fontsize=13)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(HERE, f'Fig9_ml_permutation_v25.{ext}'))
