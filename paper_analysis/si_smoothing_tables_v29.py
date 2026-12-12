#!/usr/bin/env python3
"""
SI Tables S1-S2: effect of trajectory smoothing on the 3D metrics (for the comparison with Lofty et al., 2026).
Inputs (this folder):
  results_3d_snapshot.csv        raw (unsmoothed) metrics = the values reported in the manuscript (copy of results_3d.csv)
  results_3d_smoothed_v11.csv    same 293 runs, positions smoothed by Savitzky-Golay (9 frames, order 2), from smoothed_metrics_v11.py
  horizontal_noise_window_sensitivity_v10.csv   V and phi per run for SG windows 0-25 frames, from horizontal_noise_check_v10.py
Outputs: si_table_s1_smoothing_v29.csv, si_table_s2_window_v29.csv, si_smoothing_numbers_v29.txt
"""
import os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = ['Cylinder', 'Half Cylinder', 'Cube', 'Wedge Shape Prism', 'Box Shape Prism', 'Elliptic Cylinder']
C = dict(w='settling_velocity_cm_s', V='horizontal_drift_velocity_cm_s', ds='drift_normalized', eps='drift_gradient', phi='tortuosity_pct')
K = ['category', 'code', 'repeat', 'date']

raw = pd.read_csv(os.path.join(HERE, 'results_3d_snapshot_v29.csv'))
sm = pd.read_csv(os.path.join(HERE, 'results_3d_smoothed_v29.csv'))
m = raw.merge(sm[K + list(C.values())], on=K, suffixes=('_raw', '_sm'))
assert len(m) == len(raw) == len(sm) == 293
for s in ('raw', 'sm'):
    m[f'vw_{s}'] = m[f'{C["V"]}_{s}'] / m[f'{C["w"]}_{s}']

rows = []
for k in SHAPES + ['All']:
    g = m if k == 'All' else m[m.shape_name == k]
    r = {'Shape': k, 'n runs': len(g)}
    for lab, c in C.items():
        r[f'{lab} raw (median)'] = g[f'{c}_raw'].median(); r[f'{lab} smoothed (median)'] = g[f'{c}_sm'].median()
    r['V/w raw (mean)'] = g.vw_raw.mean(); r['V/w smoothed (mean)'] = g.vw_sm.mean()
    r['w/V raw (min-max)'] = f'{(1/g.vw_raw).min():.2f}-{(1/g.vw_raw).max():.2f}'
    r['w/V smoothed (min-max)'] = f'{(1/g.vw_sm).min():.2f}-{(1/g.vw_sm).max():.2f}'
    rows.append(r)
T1 = pd.DataFrame(rows); T1.to_csv(os.path.join(HERE, 'si_table_s1_smoothing_v29.csv'), index=False)

W = pd.read_csv(os.path.join(HERE, 'horizontal_noise_window_sensitivity_v10.csv'))
wins = [0, 5, 7, 9, 13, 17, 25]
T2 = pd.DataFrame({'window (frames)': wins, 'window (s)': [w / 50 for w in wins],
                   'V median (cm/s)': [W[f'V_{w}'].median() for w in wins],
                   'phi median (%)': [W[f'phi_{w}'].median() for w in wins]})
T2.to_csv(os.path.join(HERE, 'si_table_s2_window_v29.csv'), index=False)

a = T1.iloc[-1]
out = [f'runs {len(m)}; window-sensitivity runs {len(W)}',
       'max |smoothed - raw| over runs: ' + ', '.join(f'{l} {np.abs(m[c+"_sm"]-m[c+"_raw"]).max():.4f}' for l, c in C.items() if l in ('w', 'ds', 'eps')),
       f'All: phi median {a["phi raw (median)"]:.2f} -> {a["phi smoothed (median)"]:.2f} %; V median {a["V raw (median)"]:.2f} -> {a["V smoothed (median)"]:.2f}; '
       f'V/w mean {a["V/w raw (mean)"]:.3f} -> {a["V/w smoothed (mean)"]:.3f}; w/V {a["w/V raw (min-max)"]} -> {a["w/V smoothed (min-max)"]}',
       '\nTable S1\n' + T1.round(3).to_string(index=False), '\nTable S2\n' + T2.round(3).to_string(index=False)]
txt = '\n'.join(out); print(txt)
open(os.path.join(HERE, 'si_smoothing_numbers_v29.txt'), 'w').write(txt + '\n')
