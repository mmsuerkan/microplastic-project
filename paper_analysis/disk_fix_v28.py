#!/usr/bin/env python3
"""v28: give the resin disks ("Elliptic Cylinder", RESIN D-1..8, 6 and 9 mm) their real thickness.

Problem (found 2026-12-08): the analysis files store the disks as a = b = face diameter, c = 0. Downstream code then
  - batch_3d_analysis.compute_d_eq_cm replaces c = 0 by c = a, so D_eq = face diameter (6.00 / 9.07 mm), which
    inflates D_eq, Re_p (= w D_eq / nu), delta* (= delta / D_eq) and sigma* for this class;
  - training_data_particle_avg.csv carries volume 141 / 323 mm3 and surface area 108 / 247 mm2 (true: ~24 / ~73 mm3
    and ~72 / ~162 mm2), which enter the ML features volume, surface_area and vol_surf_ratio;
  - gogus_reconciled.csv computes Psi with height = diameter (Psi ~4.3 instead of ~26-29).
The drag analysis (drag_icc_analysis_v10.py, Section 3.7) already uses the mass-based disk volume
V = m / rho_resin(cubes of the same print); this script applies the same volume everywhere else:
  t = V / (pi a^2 / 4), D_eq = (a * a * t)^(1/3), rho = rho_resin (cube mean of the same print).

Outputs (all *_v28, nothing existing is overwritten):
  disk_params_v28.csv                  per-disk a, t, V, S, rho, D_eq old/new
  results_3d_snapshot_v28.csv          from results_3d_snapshot_density_v27.csv
  results_3d_smoothed_v28.csv          from results_3d_smoothed_v11.csv
  corrected_density_v28.csv            from corrected_density_v27.csv (disk density = rho_resin)
  gogus_reconciled_v28.csv             from the repository gogus_reconciled.csv (disk Psi recomputed)
  ml_features_v28.csv                  240-particle ML table (training_data_particle_avg.csv + disk geometry)
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import drag_icc_analysis_v10 as dr

REPO = os.path.expanduser('~/microplastic-project-corrected')
NU = 1.0e-6
EC = 'Elliptic Cylinder'


def disk_params():
    disks = dr.resin_disks()                       # {(size, 'D-k'): {'V': mm3, 'rho': kg/m3}}
    t = pd.read_csv(os.path.join(REPO, 'data', 'training_data_particle_avg.csv'))
    t = t[t.shape_name == EC][['category', 'code', 'a', 'volume', 'surface_area']].copy()
    t['size'] = np.where(t.category.str.contains('a=9'), 9, 6)
    t['V'] = [disks[(s, c.strip())]['V'] for s, c in zip(t['size'], t.code)]
    t['rho'] = [disks[(s, c.strip())]['rho'] for s, c in zip(t['size'], t.code)]
    t['t'] = t.V / (np.pi / 4 * t.a ** 2)
    t['S'] = 2 * np.pi / 4 * t.a ** 2 + np.pi * t.a * t.t
    t['deq_old'] = t.a                                # (a*a*a)^(1/3)
    t['deq_new'] = (t.a * t.a * t.t) ** (1 / 3)
    t['dv'] = (6 * t.V / np.pi) ** (1 / 3)
    return t.rename(columns={'volume': 'V_old', 'surface_area': 'S_old'})


def fix_snapshot(src, dst, P):
    r = pd.read_csv(src)
    m = r.shape_name == EC
    key = r.category + '|' + r.code
    pk = P.set_index(P.category + '|' + P.code)
    deq_new_cm = key[m].map(pk.deq_new) / 10
    assert deq_new_cm.notna().all()
    f = deq_new_cm / r.loc[m, 'd_eq_cm']
    r.loc[m, 'c_mm'] = key[m].map(pk.t).values
    r.loc[m, 'density_kg_m3'] = key[m].map(pk.rho).values
    r.loc[m, 'reynolds_number'] = r.loc[m, 'reynolds_number'] * f
    r.loc[m, 'drift_normalized'] = r.loc[m, 'drift_normalized'] / f
    r.loc[m, 'amplitude_normalized'] = r.loc[m, 'amplitude_normalized'] / f
    r.loc[m, 'd_eq_cm'] = deq_new_cm
    r.to_csv(dst, index=False)
    return int(m.sum()), float(f.min()), float(f.max())


def gogus_disk(row, p):
    """Gogus et al. (2001) cylinder transformation with the real height: a1 = b1 = sqrt(2) d, c1 = t."""
    d, t, V = p.a, p.t, p.V
    a1 = b1 = np.sqrt(2) * d; c1 = t
    psi = (a1 + b1) / (2 * c1) * (a1 * b1 * c1) / V
    return pd.Series({'a1': a1, 'b1': b1, 'c1': c1, 'V_orig': V, 'V_trans': a1 * b1 * c1,
                      'flatness_ratio': (a1 + b1) / (2 * c1), 'volumetric_ratio': a1 * b1 * c1 / V, 'Psi': psi})


def main():
    P = disk_params()
    P.to_csv(os.path.join(HERE, 'disk_params_v28.csv'), index=False)
    out = ['=== v28 disk geometry (mass-based volume, as in Section 3.7) ===']
    for s, g in P.groupby('size'):
        out.append(f'  {s} mm disks (n={len(g)}): a {g.a.iloc[0]:.2f} mm | t {g.t.mean():.3f} ({g.t.min():.3f}-{g.t.max():.3f}) mm | '
                   f'V {g.V.mean():.1f} mm3 (was {g.V_old.iloc[0]:.1f}) | S {g.S.mean():.1f} mm2 (was {g.S_old.iloc[0]:.1f}) | '
                   f'rho {g.rho.iloc[0]:.0f} | D_eq {g.deq_new.mean():.2f} mm (was {g.deq_old.iloc[0]:.2f}) | D_v {g.dv.mean():.2f} mm')
    n, f0, f1 = fix_snapshot(os.path.join(HERE, 'results_3d_snapshot_density_v27.csv'), os.path.join(HERE, 'results_3d_snapshot_v28.csv'), P)
    out.append(f'  raw snapshot: {n} disk runs rescaled, D_eq factor {f0:.3f}-{f1:.3f}')
    n, f0, f1 = fix_snapshot(os.path.join(HERE, 'results_3d_smoothed_v11.csv'), os.path.join(HERE, 'results_3d_smoothed_v28.csv'), P)
    out.append(f'  smoothed snapshot: {n} disk runs rescaled')
    dens = pd.read_csv(os.path.join(HERE, 'corrected_density_v27.csv'))
    k = dens.category + '|' + dens.code; pk = P.set_index(P.category + '|' + P.code)
    m = k.isin(pk.index)
    out.append(f'  density file: {m.sum()} disks, density {dens.loc[m, "density_fixed"].mean():.0f}±{dens.loc[m, "density_fixed"].std():.0f} -> rho_resin')
    dens.loc[m, 'density_fixed'] = k[m].map(pk.rho).values
    dens.to_csv(os.path.join(HERE, 'corrected_density_v28.csv'), index=False)
    g = pd.read_csv(os.path.join(REPO, 'epe_analysis', 'gogus_reconciled.csv'))
    gk = g.category + '|' + g.code; gm = gk.isin(pk.index)
    old_psi = g.loc[gm, 'Psi'].copy()
    for i in g.index[gm]:
        new = gogus_disk(g.loc[i], pk.loc[gk[i]])
        for c, v in new.items(): g.loc[i, c] = v
    g.loc[gm, 'Psi_ratio'] = g.loc[gm, 'Psi'] / g.loc[gm, 'Psi_theoretical']
    g.to_csv(os.path.join(HERE, 'gogus_reconciled_v28.csv'), index=False)
    out.append(f'  Gogus Psi for disks: {old_psi.min():.2f}-{old_psi.max():.2f} -> {g.loc[gm, "Psi"].min():.1f}-{g.loc[gm, "Psi"].max():.1f}')
    t = pd.read_csv(os.path.join(REPO, 'data', 'training_data_particle_avg.csv'))
    tk = t.category + '|' + t.code; tm = tk.isin(pk.index)
    t.loc[tm, 'c'] = tk[tm].map(pk.t).values
    t.loc[tm, 'volume'] = tk[tm].map(pk.V).values
    t.loc[tm, 'surface_area'] = tk[tm].map(pk.S).values
    t.loc[tm, 'vol_surf_ratio'] = t.loc[tm, 'volume'] / t.loc[tm, 'surface_area']
    t.to_csv(os.path.join(HERE, 'ml_features_v28.csv'), index=False)
    out.append(f'  ML feature table: {tm.sum()} disks updated (c, volume, surface_area, vol_surf_ratio)')
    txt = '\n'.join(out); print(txt)
    open(os.path.join(HERE, 'disk_fix_v28.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
