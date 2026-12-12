#!/usr/bin/env python3
"""v30: sensitivity of the ensemble to the assigned densities. Same ensemble, features and seed-42 5-fold CV as
Section 3.7, plus leave-one-batch-out. Scenarios: all 240; without the 17 ABS cylinders (the v14 test); without all
37 ABS particles; without all 77 particles flagged density_imputed (37 ABS, 39 resin, 1 PLA cylinder).
Output: assigned_sensitivity_v30.txt"""
import os, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.metrics import r2_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv
K = ['category', 'code']
fx = pd.read_csv(os.path.join(HERE, 'corrected_density_v30.csv'))[K + ['density_fixed', 'density_imputed']]
d0 = pd.read_csv(os.path.join(HERE, 'ml_features_v28.csv')).merge(
    pd.read_csv(os.path.join(HERE, 'corrected_particle_summary.csv'))[K + ['w_corr']], on=K).merge(fx, on=K)
d0['density'] = d0.density_fixed
out = []; P = lambda s: (print(s, flush=True), out.append(s))
sc = {'all 240': d0,
      'without ABS cylinders': d0[d0.category != 'ABS C'],
      'without all ABS': d0[~d0.category.str.startswith('ABS')],
      'without all assigned densities': d0[~d0.density_imputed.astype(bool)]}
for name, d in sc.items():
    d = d.reset_index(drop=True); y = d.w_corr.values
    oof, r = mv.cv(d, KFold(5, shuffle=True, random_state=42))
    b = (d.category + '|' + d.shape_name).values
    oL, _ = mv.cv(d, LeaveOneGroupOut(), b)
    P(f'{name:32s} n={len(d):3d} batches={len(set(b)):2d} | CV R2 {r.mean():.3f} ± {r.std():.3f} | pooled {r2_score(y, oof):.3f} | '
      f'LOBO R2 {r2_score(y, oL):.3f} MAPE {np.mean(np.abs(oL-y)/y)*100:.0f}%')
open(os.path.join(HERE, 'assigned_sensitivity_v30.txt'), 'w').write('\n'.join(out) + '\n')
