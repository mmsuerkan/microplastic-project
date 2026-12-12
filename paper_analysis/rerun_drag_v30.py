#!/usr/bin/env python3
"""v30: drag coefficient with the v30 densities (density_v30.py). As rerun_drag_v27.py, plus: every resin particle
gets the mass-based volume V = m / rho_resin (m = workbook density x nominal volume), as the disks already do, so
that the buoyant weight (rho - rho_w) V stays consistent with the measured mass.
Output: drag_icc_numbers_v30.txt, figure_drag_v30.png/pdf."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'drag_icc_analysis_v10.py')).read()
src = src.replace('drag_icc_numbers_v10', 'drag_icc_numbers_v30').replace('figure_drag_v10', 'figure_drag_v30')
patch = '''
_load_v10 = load
def load():
    d = _load_v10()
    fx = pd.read_csv(os.path.join(HERE, 'corrected_density_v30.csv'))[['category', 'code', 'density_old', 'density_fixed']]
    d = d.merge(fx, on=['category', 'code'], how='left')
    ec = d.shape_name == 'Elliptic Cylinder'
    rs = d.category.str.startswith('RESIN') & ~ec & d.density_fixed.notna()
    d.loc[rs, 'volume'] = d.loc[rs, 'volume'] * d.loc[rs, 'density_old'] / d.loc[rs, 'density_fixed']
    d['dv_cm'] = (6 * d.volume / np.pi) ** (1 / 3) / 10
    d.loc[~ec & d.density_fixed.notna(), 'density_kg_m3'] = d.loc[~ec & d.density_fixed.notna(), 'density_fixed']
    d['drho'] = d.density_kg_m3 - RHO_W
    d['CD'] = 4 * G * d.drho * d.dv_cm / (3 * RHO_W * d.w ** 2)
    d['Re_v'] = d.w * d.dv_cm / NU
    d['ratio'] = d.CD / cd_sphere(d.Re_v)
    return d.drop(columns=['density_fixed', 'density_old'])
'''
src = src.replace("\nif __name__ == '__main__':", patch + "\nif __name__ == '__main__':")
g = {'__name__': '__main__', '__file__': os.path.join(HERE, 'drag_icc_analysis_v10.py')}
exec(compile(src, 'drag_icc_analysis_v10.py(v30)', 'exec'), g)
