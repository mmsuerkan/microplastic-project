#!/usr/bin/env python3
"""v27: drag coefficient (true volume, volume-equivalent diameter) recomputed with the corrected cylinder
densities (density_fix_v27.py). Runs drag_icc_analysis_v10.py unchanged except for the density source and the
output names (drag_icc_numbers_v27.txt, figure_drag_v27.png/pdf)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'drag_icc_analysis_v10.py')).read()
src = src.replace('drag_icc_numbers_v10', 'drag_icc_numbers_v27').replace('figure_drag_v10', 'figure_drag_v27').replace("{'Elliptic Cylinder': 'Disk'}", '{}')
patch = '''
_load_v10 = load
def load():
    d = _load_v10()
    fx = pd.read_csv(os.path.join(HERE, 'corrected_density_v27.csv'))[['category', 'code', 'density_fixed']]
    d = d.merge(fx, on=['category', 'code'], how='left')
    ec = d.shape_name == 'Elliptic Cylinder'          # disks keep the mass-based resin density of the v10 analysis
    d.loc[~ec & d.density_fixed.notna(), 'density_kg_m3'] = d.loc[~ec & d.density_fixed.notna(), 'density_fixed']
    d['drho'] = d.density_kg_m3 - RHO_W
    d['CD'] = 4 * G * d.drho * d.dv_cm / (3 * RHO_W * d.w ** 2)
    d['ratio'] = d.CD / cd_sphere(d.Re_v)
    return d.drop(columns='density_fixed')
'''
src = src.replace("\nif __name__ == '__main__':", patch + "\nif __name__ == '__main__':")
g = {'__name__': '__main__', '__file__': os.path.join(HERE, 'drag_icc_analysis_v10.py')}
exec(compile(src, 'drag_icc_analysis_v10.py(v27)', 'exec'), g)
