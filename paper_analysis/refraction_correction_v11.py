#!/usr/bin/env python3
"""
Applies the refraction correction (refraction_model_v11.py) to the 293 reconstructed trajectories.

For each paired recording:
  * the trajectory is rebuilt with the project's pipeline (relative apparent coordinates x_cm, y_cm);
  * the apparent position of the first frame relative to the column axis is restored:
        x0 = (X_px[0] - axis_px(date, MAK)) / (px per cm of that track)      (same for ANG)
    where axis_px is the median entry position of all tracks of that date and camera (the particles are
    released on the axis; on 09.01.2025/MAK this gives 460 px against 466 px from the column edges);
  * apparent (x_a, y_a) -> true (x, y) by inverting the two-camera refraction model;
  * velocities and all metrics are recomputed with the project's own trajectory_metrics code.
Outputs: results_3d_refraction_v11.csv (unsmoothed protocol, as in the main text)
         results_3d_refraction_smoothed_v11.csv (Savitzky-Golay 0.18 s, Supplementary Table S1)
         refraction_phi_windows_v11.csv (tortuosity against smoothing window, Supplementary Table S2)
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import horizontal_noise_check_v10 as h            # py3.9-safe loaders of the repository pipeline
import refraction_model_v11 as rm

metrics_mod = h._load('trajectory_metrics')
BASE = os.path.join(h.ROOT, 'processed_results')
WINDOWS = (5, 9, 13, 17, 25)


def axis_table():
    ex = [x for x in json.load(open(os.path.join(BASE, 'experiments.json')))['experiments'] if x.get('status') == 'success']
    rows = []
    for x in ex:
        f = os.path.join(BASE, x['path'], 'auto_tracking_results.csv')
        if os.path.exists(f):
            c = pd.read_csv(f)
            rows.append((x['date'], x['view'], float(c['X'].iloc[0])))
    t = pd.DataFrame(rows, columns=['date', 'view', 'x0'])
    g = t.groupby(['date', 'view']).x0
    ax = g.median()
    ax[g.size() < 5] = np.nan
    glob = t.groupby('view').x0.median()
    return {k: (v if np.isfinite(v) else glob[k[1]]) for k, v in ax.items()}


def first_offset(path, axis_px):
    c = pd.read_csv(os.path.join(BASE, path, 'auto_tracking_results.csv'))
    pxcm = (c['Y'].max() - c['Y'].min()) / 28.5
    return (float(c['X'].iloc[0]) - axis_px) / pxcm


def metrics_for(tr, d_eq, win=None):
    t = tr['time'].values
    tr = tr.copy()
    if win:
        for c in ('x_cm', 'y_cm', 'z_cm'):
            tr[c] = savgol_filter(tr[c].values, win, 2)
    tr['vx'], tr['vy'], tr['vz'] = (np.gradient(tr[c].values, t) for c in ('x_cm', 'y_cm', 'z_cm'))
    return metrics_mod.compute_all_metrics(tr, d_eq)


def iter_corrected():
    """yield (key, reference row as dict, refraction-corrected trajectory DataFrame) for the 293 runs"""
    ref = pd.read_csv(os.path.join(h.ROOT, 'analysis_3d', 'results_3d.csv'))
    ref['key'] = ref.category + '|' + ref.code + '|' + ref.repeat + '|' + ref.date.astype(str)
    ref = ref.set_index('key')
    axis, inv = axis_table(), rm.build_inverse()
    for pair in h.find_paired_experiments(os.path.join(BASE, 'experiments.json')):
        key = f"{pair['MAK']['category']}|{pair['code']}|{pair['repeat']}|{pair['date']}"
        if key not in ref.index:
            continue
        tr = h.reconstruct_trajectory_3d(os.path.join(BASE, pair['MAK']['path'], 'auto_tracking_results.csv'),
                                         os.path.join(BASE, pair['ANG']['path'], 'auto_tracking_results.csv'))
        x0 = first_offset(pair['MAK']['path'], axis[(pair['date'], 'MAK')])
        y0 = first_offset(pair['ANG']['path'], axis[(pair['date'], 'ANG')])
        x, y = inv(tr['x_cm'].values + x0, tr['y_cm'].values + y0)
        if np.hypot(x, y).max() > 12.0:
            x, y = inv(tr['x_cm'].values, tr['y_cm'].values)
        tr['x_cm'], tr['y_cm'] = x, y
        yield key, ref.loc[key].to_dict(), tr


def main():
    ref = pd.read_csv(os.path.join(h.ROOT, 'analysis_3d', 'results_3d.csv'))
    ref['key'] = ref.category + '|' + ref.code + '|' + ref.repeat + '|' + ref.date.astype(str)
    ref = ref.set_index('key')
    axis = axis_table()
    inv = rm.build_inverse()
    raw_rows, sm_rows, win_rows, diag = [], [], [], []
    for pair in h.find_paired_experiments(os.path.join(BASE, 'experiments.json')):
        key = f"{pair['MAK']['category']}|{pair['code']}|{pair['repeat']}|{pair['date']}"
        if key not in ref.index:
            continue
        tr = h.reconstruct_trajectory_3d(os.path.join(BASE, pair['MAK']['path'], 'auto_tracking_results.csv'),
                                         os.path.join(BASE, pair['ANG']['path'], 'auto_tracking_results.csv'))
        x0 = first_offset(pair['MAK']['path'], axis[(pair['date'], 'MAK')])
        y0 = first_offset(pair['ANG']['path'], axis[(pair['date'], 'ANG')])
        xa, ya = tr['x_cm'].values + x0, tr['y_cm'].values + y0
        x, y = inv(xa, ya)
        fallback = bool(np.hypot(x, y).max() > 12.0)      # restored position implausibly close to the wall:
        if fallback:                                      # the absolute position of this run is not trusted,
            x, y = inv(tr['x_cm'].values, tr['y_cm'].values)   # so the on-axis correction is applied instead
        diag.append(dict(key=key, x0=x0, y0=y0, fallback=fallback, r_max=float(np.hypot(x, y).max()),
                         m_x=float(np.ptp(xa) / max(np.ptp(x), 1e-9)), m_y=float(np.ptp(ya) / max(np.ptp(y), 1e-9))))
        tr['x_cm'], tr['y_cm'] = x, y
        base = ref.loc[key].to_dict()
        r = dict(base); r.update(metrics_for(tr, base['d_eq_cm'])); raw_rows.append(r)
        r = dict(base); r.update(metrics_for(tr, base['d_eq_cm'], 9)); sm_rows.append(r)
        w = dict(key=key, shape=base['shape_name'], pid=base['category'] + '|' + base['code'], phi_0=raw_rows[-1]['tortuosity_pct'])
        for k in WINDOWS:
            if len(tr) > k + 2:
                w[f'phi_{k}'] = metrics_for(tr, base['d_eq_cm'], k)['tortuosity_pct']
        win_rows.append(w)
    d = pd.DataFrame(raw_rows); d.drop(columns=['key'], errors='ignore').to_csv(os.path.join(HERE, 'results_3d_refraction_v11.csv'), index=False)
    pd.DataFrame(sm_rows).drop(columns=['key'], errors='ignore').to_csv(os.path.join(HERE, 'results_3d_refraction_smoothed_v11.csv'), index=False)
    pd.DataFrame(win_rows).to_csv(os.path.join(HERE, 'refraction_phi_windows_v11.csv'), index=False)
    g = pd.DataFrame(diag); g.to_csv(os.path.join(HERE, 'refraction_diagnostics_v11.csv'), index=False)
    print(f'on-axis fallback used for {int(g.fallback.sum())} runs')
    print(f'runs {len(d)}; entry offsets |x0| median {g.x0.abs().median():.1f} cm, 95th pct {g.x0.abs().quantile(.95):.1f}; |y0| median {g.y0.abs().median():.1f}, 95th pct {g.y0.abs().quantile(.95):.1f}; largest radius {g.r_max.max():.1f} cm')
    print(f'effective magnification removed: MAK median {g.m_x.median():.2f} (5-95%: {g.m_x.quantile(.05):.2f}-{g.m_x.quantile(.95):.2f}); ANG median {g.m_y.median():.2f} ({g.m_y.quantile(.05):.2f}-{g.m_y.quantile(.95):.2f})')
    for c, lab in (('horizontal_drift_velocity_cm_s', 'V'), ('drift_gradient', 'eps'), ('drift_normalized', 'delta*'), ('tortuosity_pct', 'phi'), ('amplitude_cm', 'sigma'), ('settling_velocity_cm_s', 'w')):
        print(f'  {lab:7s} corrected/uncorrected, median of run ratios: {np.median(d[c].values / ref.loc[d.key if "key" in d else ref.index, c].values):.3f}' if False else
              f'  {lab:7s} mean corrected {d[c].mean():.3f} vs uncorrected {ref[c].mean():.3f}  (ratio {d[c].mean()/ref[c].mean():.3f})')


if __name__ == '__main__':
    main()
