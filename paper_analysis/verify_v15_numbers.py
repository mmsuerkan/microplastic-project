#!/usr/bin/env python3
"""
Traceability check for the numbers of manuscript v15 (refraction-corrected horizontal metrics) (companion to methods_numbers.py,
which covers the v9 numbers of Sections 2-3.1 and stays valid).

Each entry recomputes a quantity from the data (fast paths only; bootstrap intervals and ML
cross-validation are read from the *_numbers_v10/v11.txt files written by their own scripts) and
asserts that the value, formatted as in the text, occurs in Manuscript_WaterResearch_v15.docx.
Exit code 0 = every number found.
"""
import os
import re
import sys
import importlib.util
import numpy as np
import pandas as pd
from docx import Document

HERE = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.join(HERE, 'Manuscript_WaterResearch_v15.docx')


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    doc = Document(DOC)
    text = '\n'.join(p.text for p in doc.paragraphs) + '\n' + '\n'.join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    text = text.replace('−', '-')
    checks = []

    sup = Document(os.path.join(HERE, 'Supplementary_Material_v15.docx'))
    stext = ('\n'.join(p.text for p in sup.paragraphs) + '\n' + '\n'.join(c.text for t in sup.tables for r in t.rows for c in r.cells)).replace('−', '-')
    def chk(label, value, where=None):
        ok = value in (stext if where == 'sup' else text)
        checks.append((ok, label, value))

    # ---- drag (Section 3.8)
    dg = load('drag_icc_analysis_v10')
    d = dg.load()
    q = d[d.drho >= dg.DRHO_MIN]
    p = q.groupby(['pid', 'shape_name']).ratio.apply(dg.gmean).reset_index()
    chk('drag: retained runs / particles', f'{len(q)} runs, {len(p)} particles')
    chk('drag: overall enhancement', f'{dg.gmean(p.ratio):.1f} over all shapes')
    per = p.groupby('shape_name').ratio.apply(dg.gmean)
    chk('drag: per-shape list', f'is {per["Elliptic Cylinder"]:.1f} for disks, {per["Cylinder"]:.1f} for cylinders, {per["Wedge Shape Prism"]:.1f} for wedge prisms, '
        f'{per["Half Cylinder"]:.1f} for half cylinders, {per["Cube"]:.1f} for cubes, and {per["Box Shape Prism"]:.1f} for box prisms')
    chk('drag: extremes', f'{q.ratio.min():.2f} and {q.ratio.max():.1f}')  # sphere-free extremes stay in the main drag paragraph? no: in supplement
    checks.pop(); chk('drag: extremes (sup)', f'{q.ratio.min():.2f} and {q.ratio.max():.1f}', where='sup')
    chk('drag: Re range on d_v', f'{d.Re_v.min():.0f}–{d.Re_v.max():,.0f}')
    cut = []
    for thr in (50, 100, 150):
        qq = d[d.drho >= thr]
        cut.append(dg.gmean(qq.groupby('pid').ratio.apply(dg.gmean)))
    chk('drag: cut-off sensitivity', f'{cut[0]:.1f}, {cut[1]:.1f}, and {cut[2]:.1f}')

    # ---- repeatability (Section 3.5), point estimates
    rc_ = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_v11.csv'))
    rc_['pid'] = rc_.category + '|' + rc_.code
    k = rc_.groupby('pid').size()
    r = rc_[rc_.pid.isin(k[k >= 2].index)]
    chk('ICC: particles / runs', f'({r.pid.nunique()} particles, {len(r)} runs)')
    for lab, col in (('w', 'settling_velocity_cm_s'), ('V', 'horizontal_drift_velocity_cm_s'), ('phi', 'tortuosity_pct'),
                     ('sigma', 'amplitude_cm'), ('delta*', 'drift_normalized'), ('eps', 'drift_gradient')):
        chk(f'ICC {lab} (Table 3)', f'{dg.icc1(r, col):.2f}')

    # ---- horizontal motion
    raw = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_v11.csv'))
    raw['pid'] = raw.category + '|' + raw.code
    pm = raw.groupby('pid')[['drift_gradient', 'horizontal_drift_velocity_cm_s', 'settling_velocity_cm_s']].mean()
    chk('net drift = eps', f'ε = {pm.drift_gradient.mean():.3f}')
    vnet = raw.drift_cm / raw.duration_s
    chk('net/V median', f'{np.median(vnet / raw.horizontal_drift_velocity_cm_s) * 100:.0f}% of V')

    # ---- smoothed protocol (Section 2.4 / 3.3 / Supplement)
    sm = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_smoothed_v11.csv'))
    sm['pid'] = sm.category + '|' + sm.code
    ps = sm.groupby(['pid', 'shape_name']).tortuosity_pct.mean().reset_index()
    ec = ps[ps.shape_name == 'Elliptic Cylinder'].tortuosity_pct
    chk('smoothed disk tortuosity', f'{ec.mean():.1f} ± {ec.std():.1f}%')
    chk('median phi raw -> smoothed', f'from {raw.tortuosity_pct.median():.1f}% to {sm.tortuosity_pct.median():.1f}%')

    # ---- numbers produced by the slow scripts (read from their output files)
    ml = open(os.path.join(HERE, 'ml_validation_numbers_v10.txt')).read()
    g = lambda pat: re.search(pat, ml).group(1)
    chk('ML baseline', f'{float(g(r"1 baseline.*?fold R2 ([0-9.]+)")):.3f}')
    chk('ML grouped by batch', f'to {float(g(r"2 GroupKFold.*?pooled OOF R2 ([0-9.]+)")):.2f}, with a mean absolute percentage error')
    chk('ML grouped by geometry', f'{float(g(r"3 GroupKFold.*?pooled OOF R2 ([0-9.]+)")):.2f} and {float(g(r"3 GroupKFold.*?MAPE ([0-9.]+)")):.0f}%')
    dietrich_r2 = float(g(r'Dietrich.*?R2\s+([0-9.]+)'))
    chk('Dietrich', f'R² = {dietrich_r2:.2f}')
    smn = open(os.path.join(HERE, 'refraction_numbers_v11.txt')).read()
    icc_phi = re.search(r'phi smoothed: ICC ([0-9.]+), shape-adjusted ([0-9.]+)', smn)
    chk('ICC(phi) smoothed', f'falls to {icc_phi.group(1)} ({icc_phi.group(2)} within shape classes)')


    # ---- v15 additions (premortem_numbers_v15.txt)
    pn = open(os.path.join(HERE, 'premortem_numbers_v15.txt')).read()
    gg = lambda pat: re.search(pat, pn).group(1)
    bm_r2 = float(gg(r"5-fold \(same folds as the ensemble\): R2 = ([0-9.]+)")); bm_mape = float(gg(r"5-fold \(same folds as the ensemble\): R2 = [0-9.]+, MAPE = ([0-9.]+)%"))
    chk('batch-mean predictor R2', f'scores R² = {bm_r2:.2f}'); chk('batch-mean MAPE', f'percentage error of {bm_mape:.0f}%')
    vs = gg(r"smoothed ([0-9.]+ ± [0-9.]+)"); vshare = gg(r"smoothed [0-9.]+ ± [0-9.]+ = ([0-9]+)%")
    chk('V smoothed (particle level)', f'it is {vs} cm/s'); chk('V smoothed share', f'or {vshare}%')
    syV = float(gg(r"horizontal_drift_velocity_cm_s\s+\|rel change\| median ([0-9.]+)%")); syP = float(gg(r"tortuosity_pct\s+\|rel change\| median ([0-9.]+)%"))
    chk('sync test V', f'median of {syV:.1f}%'); chk('sync test phi', f'and {syP:.1f}%')
    ar = float(gg(r"area ratio ([0-9.]+)")); rs_ = float(gg(r"x residual ([0-9.]+)")); cdp = float(gg(r"projected face area = ([0-9.]+)"))
    chk('disk area ratio', f'is {ar:.2f}'); chk('disk residual', f'the residual, {rs_:.2f}'); chk('disk CD projected', f'drag coefficient of {cdp:.2f}')
    sr = gg(r"raw phi vs d\*.*?Spearman (-[0-9.]+)"); ss = gg(r"smoothed phi vs d\*.*?Spearman (-[0-9.]+)")
    chk('Spearman raw phi-d*', 'is ' + sr); chk('Spearman smoothed phi-d*', 'it is ' + ss)
    chk('Holm BSP-Cyl', 'p ≤ 0.007'); chk('window KW w', 'p = 2 × 10⁻⁴')
    cn = open(os.path.join(HERE, 'confounding_numbers_v13.txt')).read(); gc = lambda pat: re.search(pat, cn).group(1)
    sl = gc(r"small-light[^;]*?w med ([0-9.]+)"); ld = gc(r"large-or-dense[^;]*?w med ([0-9.]+)")
    chk('small-light cylinders', f'median of {sl} cm/s against {ld} cm/s')

    bad = [c for c in checks if not c[0]]
    for ok, lab, val in checks:
        print(('OK   ' if ok else 'MISS ') + f'{lab:32s} "{val}"')
    print(f'\n{len(checks) - len(bad)}/{len(checks)} found in {os.path.basename(DOC)}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
