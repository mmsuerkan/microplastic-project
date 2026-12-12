#!/usr/bin/env python3
"""
Is the unsmoothed tortuosity mostly tracking noise?  (supports Section 2.4 and the Abstract of v10)

For every reconstructed run:
  1. the path is smoothed with a Savitzky-Golay filter over 25 frames (0.5 s, order 2);
  2. the centroid noise of that run is estimated per axis from the second differences of the raw
     track (std of second difference = sqrt(6) * sigma for white noise on a smooth signal);
  3. white noise of that size is added back to the smoothed path (8 draws) and the tortuosity is
     recomputed.
If "smooth path + measured noise" reproduces the raw tortuosity, the raw value is dominated by noise.
Output: tortuosity_noise_test_numbers_v10.txt
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import horizontal_noise_check_v10 as h          # noqa: E402  (py3.9-safe loaders for the repo pipeline)

WIN, ORDER, DRAWS = 25, 2, 8


def phi(x, y, z):
    L = np.sum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2))
    D = np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2 + (z[-1] - z[0]) ** 2)
    return (L - D) / D * 100


def main():
    ref = pd.read_csv(os.path.join(h.ROOT, 'analysis_3d', 'results_3d.csv'))
    ref['key'] = ref.category + '|' + ref.code + '|' + ref.repeat + '|' + ref.date.astype(str)
    ref = ref.set_index('key')
    base = os.path.join(h.ROOT, 'processed_results')
    rng = np.random.default_rng(1)
    rows = []
    for pair in h.find_paired_experiments(os.path.join(base, 'experiments.json')):
        key = f"{pair['MAK']['category']}|{pair['code']}|{pair['repeat']}|{pair['date']}"
        if key not in ref.index:
            continue
        tr = h.reconstruct_trajectory_3d(os.path.join(base, pair['MAK']['path'], 'auto_tracking_results.csv'),
                                         os.path.join(base, pair['ANG']['path'], 'auto_tracking_results.csv'))
        x, y, z = (tr[c].values for c in ('x_cm', 'y_cm', 'z_cm'))
        if len(x) < WIN + 5:
            continue
        sig = [np.std(np.diff(a, 2)) / np.sqrt(6) for a in (x, y, z)]
        sm = [savgol_filter(a, WIN, ORDER) for a in (x, y, z)]
        sim = np.mean([phi(*[a + rng.normal(0, s, len(a)) for a, s in zip(sm, sig)]) for _ in range(DRAWS)])
        rows.append(dict(shape=ref.loc[key].shape_name, w=ref.loc[key].settling_velocity_cm_s, sigma_x_mm=sig[0] * 10,
                         phi_raw=phi(x, y, z), phi_smooth=phi(*sm), phi_sim=sim))
    d = pd.DataFrame(rows)
    e, c = d[d['shape'] == 'Elliptic Cylinder'], d[d['shape'] == 'Cylinder']
    out = [f'runs {len(d)}; smoothing window {WIN} frames ({WIN/50:.2f} s)',
           f'ALL runs, mean tortuosity: raw {d.phi_raw.mean():.1f}% | smooth path + measured white noise {d.phi_sim.mean():.1f}% | smooth path alone {d.phi_smooth.mean():.1f}%',
           f'correlation across runs between raw and simulated tortuosity: r = {d.phi_raw.corr(d.phi_sim):.2f}',
           f'disk/cylinder ratio of mean tortuosity: raw {e.phi_raw.mean()/c.phi_raw.mean():.1f} | smooth path alone {e.phi_smooth.mean()/c.phi_smooth.mean():.1f}',
           '', 'by shape (run-level means):',
           d.groupby('shape')[['w', 'sigma_x_mm', 'phi_raw', 'phi_sim', 'phi_smooth']].mean().round(2).to_string()]
    txt = '\n'.join(out)
    open(os.path.join(HERE, 'tortuosity_noise_test_numbers_v10.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
