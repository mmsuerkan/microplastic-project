#!/usr/bin/env python3
"""Head of the 3D snapshot chain (the producer of results_3d_snapshot_density_v26.csv was not in the v30 bundle).

results_3d_snapshot_density_v26.csv = REPO/analysis_3d/results_3d.csv with density_kg_m3 replaced by
corrected_density_v26.csv:density_fixed (matched on category + code). Checked 2026-12-12 against the shipped
v26 snapshot: identical (293 rows, 75 densities changed, nothing else).
Run after density_fix_v26.py."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.expanduser('~/microplastic-project-corrected')

s = pd.read_csv(os.path.join(REPO, 'analysis_3d', 'results_3d.csv'))
d = pd.read_csv(os.path.join(HERE, 'corrected_density_v26.csv'))[['category', 'code', 'density_fixed']]
m = s.merge(d, on=['category', 'code'], how='left')
assert len(m) == len(s)
m['density_kg_m3'] = m.density_fixed.fillna(m.density_kg_m3)
m.drop(columns='density_fixed').to_csv(os.path.join(HERE, 'results_3d_snapshot_density_v26.csv'), index=False)
print(f'{len(m)} rows, {m.density_fixed.notna().sum()} with corrected density')
