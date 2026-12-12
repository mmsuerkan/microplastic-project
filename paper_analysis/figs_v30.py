#!/usr/bin/env python3
"""v30 figures with the class shown as 'Disk': Figs. 2, 4, 5, 7 (make_figures_v10), Fig. 6 (w/V), Fig. 9 (ML).
Inputs: results_3d_snapshot_v30.csv, ml_features_v28.csv + corrected_density_v30.csv. Output: figures_v30/, Fig9_ml_permutation_v30.*"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SNAP, OUT = os.path.join(HERE, 'results_3d_snapshot_v30.csv'), os.path.join(HERE, 'figures_v30')
sys.argv = ['make_figures_v10.py', SNAP, OUT]
exec(compile(open(os.path.join(HERE, 'make_figures_v10.py')).read(), 'make_figures_v10.py', 'exec'), {'__name__': '__main__', '__file__': os.path.join(HERE, 'make_figures_v10.py')})
src = open(os.path.join(HERE, 'fig_wV_v28.py')).read().replace("label=k)", "label={'Elliptic Cylinder': 'Disk'}.get(k, k))")
sys.argv = ['fig_wV_v28.py', SNAP, OUT]
exec(compile(src, 'fig_wV(v30)', 'exec'), {'__name__': '__main__', '__file__': os.path.join(HERE, 'fig_wV_v28.py')})
import ml_validation_v10 as mv
def load_v30():
    t = pd.read_csv(os.path.join(HERE, 'ml_features_v28.csv')).drop(columns='density')
    t = t.merge(pd.read_csv(os.path.join(HERE, 'corrected_density_v30.csv'))[['category', 'code', 'density_fixed']].rename(columns={'density_fixed': 'density'}), on=['category', 'code'])
    s = pd.read_csv(os.path.join(HERE, 'corrected_particle_summary.csv'))[['category', 'code', 'w_corr']]
    d = t.merge(s, on=['category', 'code']); assert len(d) == 240
    return d
mv.load = load_v30
f = 'fig9_permutation_v25.py'
src = open(os.path.join(HERE, f)).read().replace('_v25', '_v30').replace("'Elliptic cylinder')", "'Disk')")
exec(compile(src, f + '(v30)', 'exec'), {'__name__': '__main__', '__file__': os.path.join(HERE, f)})
