#!/usr/bin/env python3
"""Sensitivity of the main ensemble (Section 3.7) to two recording-timing anomalies in the target w_corr.

w_corr = per-particle mean of v_corr = 28.5 cm / video duration over all MAK and ANG runs. The median MAK/ANG
ratio of v_corr for the same release is 0.95-1.06 on every recording date except
  11.01.2025 (0.59, all resin): MAK videos longer than the marked section,
  01.11.23   (0.67): MAK videos have ~1.5x the frames of ANG (both written as 50 fps).
Scenarios rebuild w_corr after dropping the suspect runs. Same features, densities, seed-42 5-fold CV and
leave-one-batch-out as assigned_sensitivity_v30.py.
Output: target_timing_sensitivity_v30.txt
"""
import os, sys, warnings; warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.metrics import r2_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv
K = ['category', 'code']
v = pd.read_csv(os.path.join(HERE, '..', 'verification', 'corrected_velocities_per_experiment.csv'),
                dtype={'date': str})
fx = pd.read_csv(os.path.join(HERE, 'corrected_density_v30.csv'))[K + ['density_fixed', 'density_imputed']]
base = pd.read_csv(os.path.join(HERE, 'ml_features_v28.csv')).merge(fx, on=K)
base['density'] = base.density_fixed
ref = pd.read_csv(os.path.join(HERE, 'corrected_particle_summary.csv'))[K + ['w_corr']]

m0111 = (v.date == '01.11.23'); m1101 = (v.date == '11.01.2025')
drop = {
    'v30 target (all runs)': np.zeros(len(v), bool),
    '11.01.2025 ANG only': m1101 & (v.view == 'MAK'),
    '+ 01.11.23 ANG only': (m1101 & (v.view == 'MAK')) | (m0111 & (v.view == 'MAK')),
    '+ 01.11.23 MAK only': (m1101 & (v.view == 'MAK')) | (m0111 & (v.view == 'ANG')),
    '+ 01.11.23 particles removed': (m1101 & (v.view == 'MAK')) | m0111,
}
aff = v[m0111 | m1101][K].drop_duplicates()
out = []; P = lambda s: (print(s, flush=True), out.append(s))
P(f'affected particles: {len(aff)} (01.11.23: {v[m0111][K].drop_duplicates().shape[0]}, '
  f'11.01.2025: {v[m1101][K].drop_duplicates().shape[0]}); runs: 01.11.23 {m0111.sum()}, 11.01.2025 {m1101.sum()}')
for name, dm in drop.items():
    w = v[~dm].groupby(K).v_corr.mean().rename('w_corr').reset_index()
    d = base.merge(w, on=K).reset_index(drop=True)
    if name.startswith('v30'):
        chk = d.merge(ref, on=K, suffixes=('', '_ref'))
        assert np.allclose(chk.w_corr, chk.w_corr_ref), 'target rebuild does not match v30'
    y = d.w_corr.values
    oof, r = mv.cv(d, KFold(5, shuffle=True, random_state=42))
    b = (d.category + '|' + d.shape_name).values
    oL, _ = mv.cv(d, LeaveOneGroupOut(), b)
    a = d.set_index(K).index.isin(aff.set_index(K).index)
    res = d.category.str.startswith('RESIN').values
    P(f'{name:30s} n={len(d):3d} | CV R2 {r.mean():.3f} ± {r.std():.3f} | pooled {r2_score(y, oof):.3f} | '
      f'LOBO R2 {r2_score(y, oL):.3f} MAPE {np.mean(np.abs(oL-y)/y)*100:.0f}% | '
      f'resin w {y[res].mean():.2f} pooled-R2 {r2_score(y[res], oof[res]):.3f} | '
      f'affected MAPE {np.mean(np.abs(oof[a]-y[a])/y[a])*100:.1f}%')
open(os.path.join(HERE, 'target_timing_sensitivity_v30.txt'), 'w', encoding='utf-8').write('\n'.join(out) + '\n')
