#!/usr/bin/env python3
"""v30 density rules, applied on top of the v28 files (disk geometry fix):

  1. ABS (cylinders, cubes and, from v30, half cylinders) = 1050 kg/m3, the ABS material density of the TUBITAK 222M205 final report
     (Fig. 28b). No ABS-cube measurement exists: the repository maps 'ABS CUBE' to the 'PLA CUBE' sheet
     (prepare_training_data.py), so the ABS cubes carried PLA densities. The v27 imputation of the ABS cylinders
     (1,040 = 'median of the ABS cubes') therefore rested on PLA values.
  2. Every resin particle = density of the resin cubes of the same print (6-mm print 1146.7, 9-mm print
     1157.4 kg/m3), the value the disks already carry. Resin densities in the workbook are mass / nominal (CAD)
     volume; the shape-to-shape spread (spheres 1103 vs 1212) is a volume artefact. Check: the Clift-Gauvin
     sphere drag law reproduces the observed sphere velocities with rho = 1163 / 1169 kg/m3.

Writes corrected_density_v30.csv, results_3d_snapshot_v30.csv, results_3d_smoothed_v30.csv, density_v30.txt."""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RHO_ABS = 1050.0

f = pd.read_csv(os.path.join(HERE, 'corrected_density_v28.csv'))
before = f.copy()
abs_m = f.category.isin(['ABS C', 'ABS CUBE', 'ABS HC'])
f.loc[abs_m, 'density_fixed'] = RHO_ABS
f.loc[abs_m, 'density_imputed'] = True
resin = f.category.str.startswith('RESIN')
# the value the v28 disk volumes were built with (drag_icc_analysis_v10.resin_disks: cubes of the same print, repo workbook)
rho_resin = {c: g.loc[g.shape_name == 'Elliptic Cylinder', 'density_fixed'].iloc[0] for c, g in f[resin].groupby('category')}
f.loc[resin, 'density_fixed'] = f.loc[resin, 'category'].map(rho_resin)
f.loc[resin & (f.shape_name != 'Elliptic Cylinder'), 'density_imputed'] = True
f.to_csv(os.path.join(HERE, 'corrected_density_v30.csv'), index=False)

out = ['v30 density changes (corrected_density_v28 -> v29)']
for (c, s), g in f.groupby(['category', 'shape_name']):
    b = before.loc[g.index, 'density_fixed']
    if not np.allclose(b, g.density_fixed):
        out.append(f'  {c:20s} {s:18s} n={len(g):2d}  {b.mean():7.1f} ± {b.std():5.1f}  ->  {g.density_fixed.mean():7.1f}')
out.append(f'  resin print densities: ' + ', '.join(f'{k} {v:.1f}' for k, v in rho_resin.items()))
out.append(f'  all 240: {f.density_fixed.min():.0f}-{f.density_fixed.max():.0f}, mean {f.density_fixed.mean():.0f} ± {f.density_fixed.std():.0f}')

key = f.set_index(['category', 'code']).density_fixed
for src, dst in [('results_3d_snapshot_v28.csv', 'results_3d_snapshot_v30.csv'),
                 ('results_3d_smoothed_v28.csv', 'results_3d_smoothed_v30.csv')]:
    r = pd.read_csv(os.path.join(HERE, src))
    k = pd.MultiIndex.from_frame(r[['category', 'code']])
    new = key.reindex(k).values
    miss = int(np.isnan(new).sum())
    r.loc[~np.isnan(new), 'density_kg_m3'] = new[~np.isnan(new)]
    r.to_csv(os.path.join(HERE, dst), index=False)
    out.append(f'  {dst}: {len(r)} runs, {miss} without density match (kept)')
txt = '\n'.join(out) + '\n'
open(os.path.join(HERE, 'density_v30.txt'), 'w').write(txt); print(txt)
