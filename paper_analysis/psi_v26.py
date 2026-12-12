#!/usr/bin/env python3
"""v26: Psi test (permutation_importance_psi_v25.py) with the corrected cylinder densities."""
import os, sys, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv
FIX = pd.read_csv(os.path.join(HERE, 'corrected_density_v26.csv'))[['category', 'code', 'density_fixed']]
_load = mv.load
def load_fixed():
    d = _load().merge(FIX, on=['category', 'code']); d['density'] = d.density_fixed
    return d.drop(columns='density_fixed')
mv.load = load_fixed
f = 'permutation_importance_psi_v25.py'
exec(compile(open(os.path.join(HERE, f)).read().replace('_v25', '_v26'), f, 'exec'), {'__name__': '__main__', '__file__': os.path.join(HERE, f)})
