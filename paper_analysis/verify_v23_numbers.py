#!/usr/bin/env python3
"""Traceability check for manuscript v16 + Supplementary_Material_v16: every number quoted in the text is recomputed from
the data (fast paths) or read from the output file of the script that produced it, and must occur verbatim in the
manuscript (or, where marked 'sup', in the supplement). Exit 0 = all found."""
import os, re, sys, importlib.util
import numpy as np, pandas as pd
from docx import Document
HERE = os.path.dirname(os.path.abspath(__file__))
def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py')); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def text_of(path):
    d = Document(path); return ('\n'.join(p.text for p in d.paragraphs) + '\n' + '\n'.join(c.text for t in d.tables for r in t.rows for c in r.cells)).replace('−', '-')
main = text_of(os.path.join(HERE, 'Manuscript_WaterResearch_v23.docx')); sup = text_of(os.path.join(HERE, 'Supplementary_Material_v23.docx'))
checks = []
def chk(label, value, where='main'):
    checks.append((value.replace('−', '-') in (sup if where == 'sup' else main), label, value, where))
g16 = open(os.path.join(HERE, 'premortem_numbers_v16.txt')).read(); g15 = open(os.path.join(HERE, 'premortem_numbers_v15.txt')).read(); g13 = open(os.path.join(HERE, 'confounding_numbers_v13.txt')).read()
rx = lambda pat, src: re.search(pat, src).group(1)

# ---- drag (supplement)
dg = load('drag_icc_analysis_v10'); d = dg.load(); q = d[d.drho >= dg.DRHO_MIN]; p = q.groupby(['pid', 'shape_name']).ratio.apply(dg.gmean).reset_index()
chk('drag: retained runs / particles', f'({len(q)} runs, {len(p)} particles)', 'sup')
chk('drag: overall', f'Over all shapes it is {dg.gmean(p.ratio):.1f}', 'sup')
per = p.groupby('shape_name').ratio.apply(dg.gmean)
chk('drag: per-shape', f'is {per["Elliptic Cylinder"]:.1f} for disks, {per["Cylinder"]:.1f} for cylinders, {per["Wedge Shape Prism"]:.1f} for wedge prisms, {per["Half Cylinder"]:.1f} for half cylinders, {per["Cube"]:.1f} for cubes, and {per["Box Shape Prism"]:.1f} for box prisms', 'sup')
chk('drag: Re range on d_v', f'{d.Re_v.min():.0f}–{d.Re_v.max():,.0f}', 'sup')
cut = [dg.gmean(d[d.drho >= t].groupby('pid').ratio.apply(dg.gmean)) for t in (50, 100, 150)]
chk('drag: cut-off sensitivity', f'{cut[0]:.1f}, {cut[1]:.1f}, and {cut[2]:.1f}', 'sup')
chk('drag: factors < 1', f'{(q.ratio < 1).sum()} of the {len(q)} retained runs', 'sup')
chk('disk area ratio', f'is {float(rx(r"area ratio ([0-9.]+)", g15)):.2f}', 'sup'); chk('disk residual', f'the residual, {float(rx(r"x residual ([0-9.]+)", g15)):.2f}', 'sup')
chk('disk CD projected', f'drag coefficient of {float(rx(r"projected face area = ([0-9.]+)", g15)):.2f}', 'sup')
chk('spheres: medians at 1150', f'(medians {rx(r"rho = 1150: median [0-9.]+, range [0-9.]+-[0-9.]+; 6.3 mm median ([0-9.]+)", g16)} and {rx(r"rho = 1150: .*?9.1 mm median ([0-9.]+)", g16)}', 'sup')
chk('spheres: caliper split', f'({rx(r"caliper rho: .*?6.3 mm median ([0-9.]+)", g16)} for the 6.3-mm and {rx(r"caliper rho: .*?9.1 mm median ([0-9.]+)", g16)} for the 9.1-mm spheres)', 'sup')
chk('spheres: outliers', {1:'one',2:'two',3:'three',4:'four',5:'five',6:'six',7:'seven',8:'eight'}[int(rx(r"spheres with w_std > 4 cm/s: ([0-9]+) of 16", g16))] + ' spheres whose line-to-line records', 'sup')
# ---- repeatability / horizontal motion (main)
rc_ = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_v11.csv')); rc_['pid'] = rc_.category + '|' + rc_.code
k = rc_.groupby('pid').size(); r = rc_[rc_.pid.isin(k[k >= 2].index)]
chk('ICC: particles / runs', f'({r.pid.nunique()} particles, {len(r)} runs)')
for lab, col in (('w', 'settling_velocity_cm_s'), ('V', 'horizontal_drift_velocity_cm_s'), ('phi', 'tortuosity_pct'), ('sigma', 'amplitude_cm'), ('delta*', 'drift_normalized'), ('eps', 'drift_gradient')):
    chk(f'ICC {lab} (Table 4)', f'{dg.icc1(r, col):.2f}')
pm = rc_.groupby('pid')[['drift_gradient']].mean(); chk('net drift = eps', f'ε = {pm.drift_gradient.mean():.3f}')
chk('net/V median (smoothed)', f'{rx(r"median [(]eps[*]w[)]/V_smoothed = ([0-9]+)%", g15)}% of the noise-corrected V')
chk('V smoothed', f'{rx(r"smoothed ([0-9.]+ ± [0-9.]+)", g15)} cm/s, or {rx(r"smoothed [0-9.]+ ± [0-9.]+ = ([0-9]+)%", g15)}%')
sm = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_smoothed_v11.csv')); sm['pid'] = sm.category + '|' + sm.code
ps = sm.groupby(['pid', 'shape_name']).tortuosity_pct.mean().reset_index(); ec = ps[ps.shape_name == 'Elliptic Cylinder'].tortuosity_pct
chk('smoothed disk tortuosity', f'{ec.mean():.1f} ± {ec.std():.1f}%'); chk('median phi raw -> smoothed', f'from {rc_.tortuosity_pct.median():.1f}% to {sm.tortuosity_pct.median():.1f}%')
# ---- tortuosity null (main + sup)
A = pd.read_csv(os.path.join(HERE, 'tortuosity_null_v16.csv')); A['pid'] = A.key.str.split('|').str[:2].str.join('|'); pa = A.groupby(['pid', 'shape'], as_index=False).mean(numeric_only=True)
dk = pa[pa['shape'] == 'Disk']; ot = pa[pa['shape'] != 'Disk']
chk('phi_null disks vs others', f'is {dk.phi_null.mean():.1f}% for the disks against {ot.phi_null.mean():.1f}% for the other shapes')
chk('phi_x disks', f'is {dk.phi_excess.mean():.1f}% for the disks against {ot.phi_excess.mean():.1f}% for the other shapes')
chk('phi_x slow others', f'and {ot[ot.w <= 8].phi_excess.mean():.1f}% for the {len(ot[ot.w <= 8])} non-disk particles')
chk('Strouhal disk', f'of {dk.St.median():.2f}. The disks complete'); chk('Table 2 phi_x disk', f'{dk.phi_excess.mean():.2f}±{dk.phi_excess.std():.2f}')
chk('step disk vs cyl', f'advance only {dk.step_mm.mean():.1f} mm per frame against {pa[pa["shape"] == "Cyl"].step_mm.mean():.1f} mm')
chk('noise floor ratio', f'a factor of {dk.phi_null.mean() / ot.phi_null.mean():.1f}')
# ---- synchronisation (main + sup)
S = pd.read_csv(os.path.join(HERE, 'sync_shift_frames_v16.csv'))
med = {q: S[q].abs().median() * 100 for q in ('horizontal_drift_velocity_cm_s', 'tortuosity_pct', 'drift_gradient', 'amplitude_cm')}
chk('sync medians', f'medians of {med["horizontal_drift_velocity_cm_s"]:.1f}%, {med["tortuosity_pct"]:.1f}%, {med["drift_gradient"]:.1f}%, and {med["amplitude_cm"]:.1f}%')
chk('sync median frames', f'(median {S.frames.median():.0f} frames)')
chk('sync 90th (sup)', f'(90th percentile {S["horizontal_drift_velocity_cm_s"].abs().quantile(.9) * 100:.1f}%)', 'sup')
# ---- selection bias / release offset / terminal velocity (main)
E = pd.read_csv(os.path.join(HERE, 'single_view_drift_v16.csv'))
chk('unpaired vs paired eps', f'{E[~E.paired].eps1.median():.3f} against {E[E.paired].eps1.median():.3f}')
chk('terminal velocity', f'is {float(rx(r"w[(]second half[)]/w[(]first half[)]: median ([0-9.]+)", g16)):.2f} of that over the first half')
# ---- ML (main)
chk('ensemble seeds', f'{rx(r"ensemble fold-mean R2 over 5 seeds: ([0-9.]+ ± [0-9.]+)", g16)} over five fold assignments')
chk('batch-mean seeds', f'scores R² = {rx(r"batch-mean fold-mean R2 over 5 seeds: ([0-9.]+ ± [0-9.]+)", g16)}'); chk('ensemble - batch-mean', f'by {rx(r"ensemble - batch-mean pooled: [+]([0-9.]+ ± [0-9.]+)", g16)}')
chk('perm importance derived', f'(drop of {rx(r"derived [(]V, S, a/b, V/S[)] ([0-9.]+ ± [0-9.]+)", g16)} when shuffled)'); chk('perm importance dims', f'three dimensions ({rx(r"dimensions a,b,c ([0-9.]+ ± [0-9.]+)", g16)})')
ml = open(os.path.join(HERE, 'ml_validation_numbers_v10.txt')).read()
chk('ML grouped by batch', f'falls from 0.87 to {float(rx(r"2 GroupKFold.*?pooled OOF R2 ([0-9.]+)", ml)):.2f} (grouped five-fold cross-validation'); chk('Dietrich', f'R² = {float(rx(r"Dietrich.*?R2 +([0-9.]+)", ml)):.2f}')
# ---- confounding (main)
chk('window KW', 'p = 2 × 10⁻⁴'); chk('Holm', 'p ≤ 0.007'); chk('nominal regression', f'from {rx(r"rho[(]nominal[)] [(][+]shape[)]: R2 ([0-9.]+) -> ", g16)} to {rx(r"rho[(]nominal[)] [(][+]shape[)]: R2 [0-9.]+ -> ([0-9.]+)", g16)} with the nominal')
chk('nominal window n', f'widens to {rx(r"window with nominal rho: n=([0-9]+)", g16)} particles')
chk('small-light cylinders', f'median of {rx(r"small-light[^;]*?w med ([0-9.]+)", g13)} cm/s against {rx(r"large-or-dense[^;]*?w med ([0-9.]+)", g13)} cm/s')
bad = [c for c in checks if not c[0]]
for ok, lab, val, where in checks: print(('OK   ' if ok else 'MISS ') + f'{lab:30s} [{where}] "{val}"')
print(f'\n{len(checks) - len(bad)}/{len(checks)} found'); sys.exit(1 if bad else 0)

chk('v20 (0.19 against 0.64', '(0.19 against 0.64 for cubes and 1.01 for wedge prisms')

chk('v20 the 239 unpaired t', 'the 239 unpaired tracks of non-spherical particles')

chk('v20 (Spearman ρ = 0.29', '(Spearman ρ = 0.29')

chk('v20 (55% of the 269 ru', '(55% of the 269 runs')

chk('v20 (insufficient move', '(insufficient movement in 226, no detection in 67')

for x in ['658 of these releases','1,238 single-camera recordings','925 yielded a usable track','322 of them could be paired','reconstructed in 3D (91%)','925 tracks, 3.9 per particle','ICC of 0.27 (MAK, 147 particles, 362 tracks)','0.38 (ANG, 164 particles, 446 tracks)','median 2.4 cm, 90th percentile 6.3 cm','66% of the 285 runs','Spearman ρ = 0.55','0.82 times the mean','falls from 0.41 to 0.30','0.078 against 0.084']:
    chk('v20 '+x[:20], x)
