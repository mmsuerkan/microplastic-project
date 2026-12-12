#!/usr/bin/env python3
"""v29: as ml_v28.py (disk geometry v28) but with the v29 densities (corrected_density_v29.csv: ABS 1050, one resin density per print) and results_3d_snapshot_v29.csv. Original v28 note:
v28: re-runs every ML number of the manuscript with the disk fix (disk_fix_v28.py) on top of the v27 densities.

Inputs changed relative to v27 (nothing else):
  - 240-particle feature table  -> ml_features_v28.csv   (disk c, volume, surface_area, vol_surf_ratio)
  - densities                   -> corrected_density_v28.csv (disk density = resin cube density, as in Section 3.7)
  - Gogus Psi                   -> gogus_reconciled_v28.csv (disk Psi with the real thickness)
  - 3D features for Table 3     -> results_3d_snapshot_v29.csv (disk delta* with the corrected D_eq)
The v27 driver scripts are executed unchanged except that '_v27' becomes '_v28' in file names, so they read the v28
density file and write *_v28 outputs: rerun_ml_v28.txt, rerun_ml2_v28.txt, permutation_importance(_psi)_v28.*,
Fig9_ml_permutation_v28.*"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv

REDIRECT = {
    os.path.join(mv.REPO, 'epe_analysis', 'gogus_reconciled.csv'): os.path.join(HERE, 'gogus_reconciled_v28.csv'),
    os.path.join(mv.REPO, 'analysis_3d', 'results_3d.csv'): os.path.join(HERE, 'results_3d_snapshot_v29.csv'),
}
_read_csv = pd.read_csv
def read_csv(path, *a, **k):
    p = os.path.abspath(str(path))
    if p in REDIRECT:
        print(f'   [v29 redirect] {os.path.basename(p)} -> {os.path.basename(REDIRECT[p])}', flush=True)
        p = REDIRECT[p]
    return _read_csv(p, *a, **k)
pd.read_csv = read_csv


def load_v28():
    t = pd.read_csv(os.path.join(HERE, 'ml_features_v28.csv'))
    s = pd.read_csv(os.path.join(HERE, 'corrected_particle_summary.csv'))[['category', 'code', 'w_corr']]
    d = t.merge(s, on=['category', 'code'])
    assert len(d) == 240
    return d
mv.load = load_v28


def run(name):
    path = os.path.join(HERE, name)
    src = open(path).read().replace('_v27', '_v29')
    print(f'\n######## {name} (as v29)', flush=True)
    exec(compile(src, name + '(v28)', 'exec'), {'__name__': '__main__', '__file__': path})


for f in sys.argv[1:] or ['rerun_ml_v27.py', 'rerun_ml2_v27.py', 'psi_v27.py', 'fig9_v27.py']:
    run(f)
