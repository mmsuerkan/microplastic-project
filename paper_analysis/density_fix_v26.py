#!/usr/bin/env python3
"""
v26: corrected densities for the cylinder batches.

In ALL PARTICLES MEASUREMENTS.xlsx the four cylinder sheets (PMMA Cylinder, P6 CYLINDER, PLA CYLINDER,
ABS CYLINDER) compute the third volume as PI()*(H/3)^2*I instead of PI()*(H/2)^2*I. The averaged volume is
therefore 18.5% too small and the density about 23% too high for every cylinder. This script recomputes the
density as mass / mean of the three correctly computed volumes and writes corrected_density_v26.csv.
"""
import os, re, statistics as st, warnings
import numpy as np, pandas as pd, openpyxl
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.expanduser('~/microplastic-project-corrected/data/ALL PARTICLES MEASUREMENTS.xlsx')
SHEETS = {'PMMA Cylinder': 'C', 'P6 CYLINDER ': 'PA 6', 'PLA CYLINDER ': 'PLA C', 'ABS CYLINDER': 'ABS C'}


def corrected_table():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    rows = []
    for sh, cat in SHEETS.items():
        for r in wb[sh].iter_rows(min_row=3, values_only=True):
            if not isinstance(r[2], (int, float)) or not isinstance(r[1], str):
                continue
            dims = [(r[3], r[4]), (r[5], r[6]), (r[7], r[8])]
            if any(not isinstance(v, (int, float)) for dd in dims for v in dd):
                continue
            n = re.search(r'(\d+)\s*$', r[1].strip())
            V = st.mean(np.pi * (D / 2) ** 2 * H for D, H in dims)
            Vbad = st.mean([np.pi * (dims[0][0] / 2) ** 2 * dims[0][1], np.pi * (dims[1][0] / 2) ** 2 * dims[1][1], np.pi * (dims[2][0] / 3) ** 2 * dims[2][1]])
            rows.append(dict(category=cat, code=f'C-{n.group(1)}', mass_g=r[2], V_mm3=V,
                             density_sheet=r[2] / Vbad * 1e6, density_new=r[2] / V * 1e6))
    return pd.DataFrame(rows)


def main():
    c = corrected_table()
    t = pd.read_csv(os.path.expanduser('~/microplastic-project-corrected/data/training_data_particle_avg.csv'))
    m = t.merge(c, on=['category', 'code'], how='left')
    cyl = m[m.density_new.notna()]
    out = [f'cylinder particles matched: {len(cyl)} of {int((t.shape_name == "Cylinder").sum())} cylinders in the ML set '
           f'(resin cylinders use a single nominal volume and are unaffected)',
           f'check: |training density - sheet density| max {np.abs(cyl.density - cyl.density_sheet).max():.2f} kg/m3']
    for cat, g in cyl.groupby('category'):
        out.append(f'  {cat:6s} n={len(g):2d}  old {g.density.mean():.0f} ± {g.density.std():.0f}  ->  new {g.density_new.mean():.0f} ± {g.density_new.std():.0f}  '
                   f'(range {g.density_new.min():.0f}-{g.density_new.max():.0f}); below water: {(g.density_new < 998).sum()}')
    m['density_fixed'] = m.density_new.fillna(m.density)
    out.append(f'ML-set density range: old {t.density.min():.0f}-{t.density.max():.0f}  ->  new {m.density_fixed.min():.0f}-{m.density_fixed.max():.0f} kg/m3')
    m[['category', 'code', 'shape_name', 'density', 'density_fixed']].rename(columns={'density': 'density_old'}).to_csv(
        os.path.join(HERE, 'corrected_density_v26.csv'), index=False)
    txt = '\n'.join(out); print(txt)
    open(os.path.join(HERE, 'density_fix_v26.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
