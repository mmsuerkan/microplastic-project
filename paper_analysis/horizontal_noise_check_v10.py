#!/usr/bin/env python3
"""
How much of V (mean horizontal speed) and of the tortuosity is tracking noise?  (read-only check, v10)

For every reconstructed pair the 3D trajectory is rebuilt with the project's own pipeline
(analysis_3d.reconstruct_3d) and three things are computed:
  1. centroid noise sigma_x, sigma_y from second differences of x(t), y(t):
       for white noise on a smooth signal, std(x[i+1] - 2 x[i] + x[i-1]) = sqrt(6) * sigma
  2. V and phi exactly as in the paper (unsmoothed), to confirm we reproduce results_3d.csv
  3. V and phi after a Savitzky-Golay smoothing of the positions (window 9 frames = 0.18 s, order 2)
Output: horizontal_noise_numbers_v10.txt
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = os.path.expanduser('~/microplastic-project-corrected')
sys.path.insert(0, ROOT)


def _load(name):
    """Import a repo module under Python 3.9 (the repo uses 3.10 'int | None' annotations)."""
    import types
    path = os.path.join(ROOT, 'analysis_3d', name + '.py')
    mod = types.ModuleType('analysis_3d.' + name)
    mod.__file__ = path
    sys.modules['analysis_3d.' + name] = mod
    exec(compile('from __future__ import annotations\n' + open(path).read(), path, 'exec'), mod.__dict__)
    return mod


import analysis_3d                                                    # noqa: E402
_load('calibration')
find_paired_experiments = _load('pair_finder').find_paired_experiments
reconstruct_trajectory_3d = _load('reconstruct_3d').reconstruct_trajectory_3d

HERE = os.path.dirname(os.path.abspath(__file__))
WIN, ORDER = 9, 2


def v_and_phi(t, x, y, z):
    vx, vy = np.gradient(x, t), np.gradient(y, t)
    V = float(np.mean(np.hypot(vx, vy)))
    L = float(np.sum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2)))
    D = float(np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2 + (z[-1] - z[0]) ** 2))
    return V, (L - D) / D * 100


def main():
    ref = pd.read_csv(os.path.join(ROOT, 'analysis_3d', 'results_3d.csv'))
    ref['key'] = ref.category + '|' + ref.code + '|' + ref.repeat + '|' + ref.date.astype(str)
    ref = ref.set_index('key')
    base = os.path.join(ROOT, 'processed_results')
    rows = []
    for pair in find_paired_experiments(os.path.join(base, 'experiments.json')):
        key = f"{pair['MAK']['category']}|{pair['code']}|{pair['repeat']}|{pair['date']}"
        if key not in ref.index:
            continue
        try:
            tr = reconstruct_trajectory_3d(os.path.join(base, pair['MAK']['path'], 'auto_tracking_results.csv'),
                                           os.path.join(base, pair['ANG']['path'], 'auto_tracking_results.csv'))
        except Exception:
            continue
        t, x, y, z = (tr[c].values for c in ('time', 'x_cm', 'y_cm', 'z_cm'))
        if len(t) < WIN + 2:
            continue
        sx = np.std(np.diff(x, 2)) / np.sqrt(6)
        sy = np.std(np.diff(y, 2)) / np.sqrt(6)
        V0, p0 = v_and_phi(t, x, y, z)
        xs, ys, zs = (savgol_filter(a, WIN, ORDER) for a in (x, y, z))
        V1, p1 = v_and_phi(t, xs, ys, zs)
        r = ref.loc[key]
        rows.append(dict(key=key, shape=r.shape_name, w=r.settling_velocity_cm_s, V_paper=r.horizontal_drift_velocity_cm_s,
                         phi_paper=r.tortuosity_pct, V_raw=V0, phi_raw=p0, V_smooth=V1, phi_smooth=p1,
                         sigma_mm=10 * np.hypot(sx, sy) / np.sqrt(2), dt=float(np.median(np.diff(t))),
                         Vnet=r.drift_cm / r.duration_s))
    d = pd.DataFrame(rows)
    out = [f'pairs rebuilt: {len(d)} of {len(ref)}',
           f'reproduction check: median |V_raw - V_paper| = {np.median(abs(d.V_raw - d.V_paper)):.3f} cm/s; '
           f'median |phi_raw - phi_paper| = {np.median(abs(d.phi_raw - d.phi_paper)):.3f} %',
           f'centroid noise per axis (second-difference estimate): median {d.sigma_mm.median():.3f} mm '
           f'(IQR {d.sigma_mm.quantile(.25):.3f}-{d.sigma_mm.quantile(.75):.3f})',
           f'V     : raw median {d.V_raw.median():.2f} -> smoothed {d.V_smooth.median():.2f} cm/s '
           f'(median ratio {np.median(d.V_smooth / d.V_raw):.2f})',
           f'V/w   : raw mean {np.mean(d.V_raw / d.w):.3f} -> smoothed {np.mean(d.V_smooth / d.w):.3f}; '
           f'ratio of means raw {d.V_raw.mean() / d.w.mean():.3f} -> smoothed {d.V_smooth.mean() / d.w.mean():.3f}',
           f'phi   : raw median {d.phi_raw.median():.2f} -> smoothed {d.phi_smooth.median():.2f} % '
           f'(median ratio {np.median(d.phi_smooth / d.phi_raw):.2f})',
           f'net lateral velocity delta/T: median {d.Vnet.median():.2f} cm/s; median Vnet/V_raw {np.median(d.Vnet / d.V_raw):.2f}; '
           f'median Vnet/V_smooth {np.median(d.Vnet / d.V_smooth):.2f}',
           '', 'by shape (medians):',
           d.groupby('shape')[['w', 'V_raw', 'V_smooth', 'phi_raw', 'phi_smooth', 'sigma_mm', 'Vnet']].median().round(2).to_string()]
    txt = '\n'.join(out)
    open(os.path.join(HERE, 'horizontal_noise_numbers_v10.txt'), 'w').write(txt + '\n')
    d.to_csv(os.path.join(HERE, 'horizontal_noise_per_run_v10.csv'), index=False)
    print(txt)


if __name__ == '__main__':
    main()
