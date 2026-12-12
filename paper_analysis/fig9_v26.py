#!/usr/bin/env python3
"""v26: permutation importance (permutation_importance_v25.py protocol) and Fig. 9 (fig9_permutation_v25.py)
re-run with the corrected cylinder densities. Outputs: permutation_importance_v26.txt/.csv, Fig9_ml_permutation_v26.png/pdf"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv
FIX = pd.read_csv(os.path.join(HERE, 'corrected_density_v26.csv'))[['category', 'code', 'density_fixed']]
_load = mv.load
def load_fixed():
    d = _load().merge(FIX, on=['category', 'code']); d['density'] = d.density_fixed
    return d.drop(columns='density_fixed')
mv.load = load_fixed
for f in ('permutation_importance_v25.py', 'fig9_permutation_v25.py'):
    src = open(os.path.join(HERE, f)).read().replace('_v25', '_v26')
    exec(compile(src, f + '(v26)', 'exec'), {'__name__': '__main__', '__file__': os.path.join(HERE, f)})
