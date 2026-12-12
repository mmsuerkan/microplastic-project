#!/usr/bin/env python3
"""v27: replaces the physically inconsistent densities of v26 (rho < rho_w for particles that settled).
17 ABS cylinders (886-977 kg/m3): median measured density of the ABS cubes printed from the same filament (1,040 kg/m3,
also the lower end of the nominal ABS range 1,040-1,060). PLA cylinder C-25 (939 kg/m3): median of the other 27 PLA
cylinders. Writes corrected_density_v27.csv (column density_fixed, flag density_imputed) and
results_3d_snapshot_density_v27.csv."""
import os
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
f = pd.read_csv(os.path.join(HERE, 'corrected_density_v26.csv'))
f['density_imputed'] = False
abs_val = f.loc[f.category == 'ABS CUBE', 'density_fixed'].median()
m = (f.category == 'ABS C') & (f.density_fixed < 1000)
f.loc[m, 'density_fixed'] = abs_val; f.loc[m, 'density_imputed'] = True
pla = (f.category == 'PLA C')
pla_val = f.loc[pla & (f.density_fixed >= 1000), 'density_fixed'].median()
m2 = pla & (f.density_fixed < 1000)
f.loc[m2, 'density_fixed'] = pla_val; f.loc[m2, 'density_imputed'] = True
f.to_csv(os.path.join(HERE, 'corrected_density_v27.csv'), index=False)
s = pd.read_csv(os.path.join(HERE, 'results_3d_snapshot_density_v26.csv'))
s = s.merge(f[['category', 'code', 'density_fixed']], on=['category', 'code'], how='left')
miss = s.density_fixed.isna().sum()
s.loc[s.density_fixed.notna(), 'density_kg_m3'] = s.loc[s.density_fixed.notna(), 'density_fixed']
s.drop(columns='density_fixed').to_csv(os.path.join(HERE, 'results_3d_snapshot_density_v27.csv'), index=False)
txt = (f'ABS cylinders imputed: {m.sum()} -> {abs_val:.1f} kg/m3 (median of {int((f.category=="ABS CUBE").sum())} ABS cubes)\n'
       f'PLA cylinders imputed: {m2.sum()} -> {pla_val:.1f} kg/m3 (median of other PLA cylinders)\n'
       f'all 240: {f.density_fixed.min():.0f}-{f.density_fixed.max():.0f}, mean {f.density_fixed.mean():.0f} +/- {f.density_fixed.std():.0f}\n'
       f'snapshot rows without a density match (kept v26 value): {miss}\n')
p = s.groupby(['category', 'code']).agg(shape=('shape_name', 'first'), rho=('density_kg_m3', 'first'))
txt += f'161 particles: {p.rho.min():.0f}-{p.rho.max():.0f}, mean {p.rho.mean():.0f} +/- {p.rho.std():.0f}\n'
txt += p.groupby('shape').rho.agg(['size', 'mean', 'std', 'min', 'max']).round(0).to_string() + '\n'
open(os.path.join(HERE, 'density_v27.txt'), 'w').write(txt); print(txt)
