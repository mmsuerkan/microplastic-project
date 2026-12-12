#!/usr/bin/env python3
"""
v10 analyses for Manuscript_WaterResearch_v10.docx
  (1) Drag coefficient with the true particle volume (Section 3.8 / Fig. 9 in v10 numbering)
  (2) Repeat-release persistence of the trajectory metrics (new Section 3.5)

Inputs (read-only):
  ~/microplastic-project-corrected/analysis_3d/results_3d.csv     293 reconstructed runs
  ./corrected_particle_summary.csv                                analytical volumes (240 particles)
Outputs (this folder):
  drag_icc_numbers_v10.txt, figure_drag_v10.png/.pdf

Conventions
  d_v   = (6 V / pi)^(1/3)            volume-equivalent diameter, V = true particle volume
  C_D   = 4 g (rho_p - rho_w) d_v / (3 rho_w w^2)
  Re_v  = w d_v / nu
  sphere reference: Clift & Gauvin (1971), as given in Clift et al. (1978)
  Elliptic cylinders (resin "D" particles) are thin circular disks. Their caliper thickness is one
  value per print size (1.15 and 0.90 mm in ALL PARTICLES MEASUREMENTS.xlsx), and a volume error
  enters C_D amplified by rho_w/(rho_p - rho_w) ~ 6-7. The disk volume is therefore taken from the
  particle mass: V = m / rho_resin, with rho_resin the mean density of the resin cubes of the same
  print (flat faces, small caliper error). The disk density then equals rho_resin by construction.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R3D = os.path.expanduser('~/microplastic-project-corrected/analysis_3d/results_3d.csv')
SUMM = os.path.join(HERE, 'corrected_particle_summary.csv')

RHO_W, NU, G = 998.0, 0.01, 981.0          # kg/m3, cm2/s, cm/s2
LAB_XLSX = os.path.expanduser('~/microplastic-project-corrected/data/ALL PARTICLES MEASUREMENTS.xlsx')
RESIN_SHEETS = {9: 'RESIN (a=9 mm)', 6: 'RESIN (a=6 mm) '}   # disk print size (mm) -> sheet

# ---- the one judgement call in this analysis -------------------------------------------
# C_D is proportional to (rho_p - rho_w), so its relative error is d(rho_p)/(rho_p - rho_w).
# Runs below this excess density are shown in the figure but left out of the enhancement
# statistics. 100 kg/m3 keeps the density-driven C_D error below ~30 % for a 2.5 % volume
# uncertainty. The output file reports the sensitivity to this choice (0/50/100/150).
DRHO_MIN = 100.0
# ----------------------------------------------------------------------------------------

# Sensitivity scenario: nominal densities for the commercially supplied solid polymers.
# PMMA ~1,180 kg/m3 (value quoted in manuscript v5); PA6 ~1,140 kg/m3 (typical datasheet value -- TO BE CONFIRMED
# against the supplier sheet). Batch category -> polymer:
NOMINAL_RHO = {'PMMA': 1180.0, 'PA6': 1140.0}
POLYMER_OF = {'C': 'PMMA', 'HC': 'PMMA', 'BSP': 'PMMA', 'WSP': 'PMMA', 'PA 6': 'PA6'}

SHAPES = ['Cylinder', 'Half Cylinder', 'Cube', 'Elliptic Cylinder', 'Box Shape Prism', 'Wedge Shape Prism']
STYLE = {'Cylinder': ('C0', 'o'), 'Half Cylinder': ('C1', 's'), 'Cube': ('C2', 'D'),
         'Elliptic Cylinder': ('C3', '^'), 'Box Shape Prism': ('C4', 'v'), 'Wedge Shape Prism': ('C5', 'P')}


def cd_sphere(re):
    return 24.0 / re * (1 + 0.15 * re ** 0.687) + 0.42 / (1 + 42500.0 * re ** -1.16)


def gmean(x):
    x = np.asarray(x, float)
    return float(np.exp(np.log(x).mean()))


def resin_disks():
    """Mass-based volume of every resin disk: V = m / (mean density of the resin cubes of the same print)."""
    import warnings
    warnings.filterwarnings('ignore')
    out, rep = {}, []
    for size, sheet in RESIN_SHEETS.items():
        t = pd.read_excel(LAB_XLSX, sheet_name=sheet, header=1).iloc[:, :6]
        t.columns = ['type', 'shape', 'mass_g', 'V_sheet', 'd1', 'rho_sheet']
        t = t.dropna(subset=['mass_g'])
        kind = t['shape'].astype(str).str.split('-').str[0]
        rho = float(t.loc[kind == 'Cube', 'rho_sheet'].mean())
        sd = float(t.loc[kind == 'Cube', 'rho_sheet'].std())
        dk = t[kind == 'D']
        for _, r in dk.iterrows():
            out[(size, str(r['shape']).strip())] = {'V': r.mass_g * 1e6 / rho, 'rho': rho}
        vm = dk.mass_g * 1e6 / rho
        rep.append(f'  disks {size} mm: resin cube density {rho:.0f} +/- {sd:.0f} kg/m3 (n={int((kind=="Cube").sum())}); '
                   f'V_mass {vm.mean():.1f} mm3 vs sheet {dk.V_sheet.mean():.1f} ({(vm/dk.V_sheet-1).mean()*100:+.1f}%), n={len(dk)}')
    resin_disks.report = rep
    return out


def load():
    d = pd.read_csv(R3D)
    s = pd.read_csv(SUMM)[['category', 'code', 'volume']]
    d = d.merge(s, on=['category', 'code'], how='left')
    ec = d.shape_name == 'Elliptic Cylinder'
    disks = resin_disks()
    size = d.loc[ec, 'a_mm'].round().astype(int)
    key = list(zip(size, d.loc[ec, 'code']))
    d.loc[ec, 'volume'] = [disks[k]['V'] for k in key]
    d.loc[ec, 'density_kg_m3'] = [disks[k]['rho'] for k in key]
    assert d.volume.notna().all()
    d['w'] = d.settling_velocity_cm_s
    d['dv_cm'] = (6 * d.volume / np.pi) ** (1 / 3) / 10
    d['drho'] = d.density_kg_m3 - RHO_W
    d['CD'] = 4 * G * d.drho * d.dv_cm / (3 * RHO_W * d.w ** 2)
    d['Re_v'] = d.w * d.dv_cm / NU
    d['ratio'] = d.CD / cd_sphere(d.Re_v)
    d['pid'] = d.category + '|' + d.code
    return d


# ------------------------------------------------------------------ drag
def drag_report(d, out):
    out.append('=== DRAG (true volume, volume-equivalent diameter, Clift-Gauvin reference) ===')
    out.append('Resin disks (elliptic cylinders), mass-based volume:')
    out.extend(resin_disks.report)
    out.append(f'runs {len(d)}, particles {d.pid.nunique()};  d_v {d.dv_cm.min()*10:.2f}-{d.dv_cm.max()*10:.2f} mm;  '
               f'Re_v {d.Re_v.min():.0f}-{d.Re_v.max():.0f}')
    out.append(f'manuscript D_eq vs d_v, median ratio d_v/D_eq by shape: '
               + ', '.join(f'{k} {v:.2f}' for k, v in (d.dv_cm / d.d_eq_cm).groupby(d.shape_name).median().items()))
    out.append('\nSensitivity of the enhancement factor C_D/C_D,sphere to the excess-density cut-off (particle level):')
    for thr in (0, 50, 100, 150):
        q = d[d.drho >= thr]
        p = q.groupby(['pid', 'shape_name']).ratio.apply(gmean).reset_index()
        per = p.groupby('shape_name').ratio.apply(gmean)
        out.append(f'  drho>={thr:3d}: runs {len(q):3d} particles {len(p):3d}  GM {gmean(p.ratio):.2f}  '
                   f'range {q.ratio.min():.2f}-{q.ratio.max():.2f} | '
                   + ', '.join(f'{k} {per[k]:.2f}' for k in SHAPES if k in per))
    q = d[d.drho >= DRHO_MIN]
    p = q.groupby(['pid', 'shape_name']).agg(ratio=('ratio', gmean), CD=('CD', gmean), Re=('Re_v', 'mean')).reset_index()
    out.append(f'\nADOPTED cut-off drho >= {DRHO_MIN:.0f} kg/m3: {len(q)} runs, {len(p)} particles '
               f'({len(d)-len(q)} runs / {d.pid.nunique()-len(p)} particles set aside)')
    out.append(f'  all shapes: GM {gmean(p.ratio):.2f}; run-level range {q.ratio.min():.2f}-{q.ratio.max():.2f}; '
               f'5th-95th pct {q.ratio.quantile(.05):.2f}-{q.ratio.quantile(.95):.2f}')
    for k in SHAPES:
        g = p[p.shape_name == k]
        gr = q[q.shape_name == k]
        if len(g):
            out.append(f'  {k:18s} particles {len(g):3d} runs {len(gr):3d}  GM {gmean(g.ratio):5.2f}  '
                       f'run range {gr.ratio.min():.2f}-{gr.ratio.max():.2f}  C_D GM {gmean(g.CD):.2f}  Re_v {gr.Re_v.min():.0f}-{gr.Re_v.max():.0f}')
    low = d[d.drho < DRHO_MIN]
    out.append('  set aside by shape: ' + ', '.join(f'{k} {v}' for k, v in low.shape_name.value_counts().items()))
    from scipy import stats
    out.append('\nDensity signature (Spearman rho between enhancement factor and excess density, all runs):')
    for k in SHAPES:
        g = d[d.shape_name == k]
        r, pv = stats.spearmanr(g.ratio, g.drho)
        out.append(f'  {k:18s} rho = {r:+.2f} (p = {pv:.1e}, n = {len(g)})')
    # same solid polymer, different shapes -> how far do the caliper-based densities disagree?
    d = d.copy()
    d['poly'] = d.category.map(POLYMER_OF)
    pp = d.dropna(subset=['poly']).drop_duplicates('pid')
    out.append('\nCaliper-based batch densities of the SAME solid polymer by shape (kg/m3, particle means):')
    for poly, g in pp.groupby('poly'):
        out.append(f'  {poly}: ' + ', '.join(f'{k} {v:.0f}' for k, v in g.groupby('shape_name').density_kg_m3.mean().items())
                   + f'   (nominal {NOMINAL_RHO[poly]:.0f})')
    b = d.copy()
    k = b.poly.notna()
    b.loc[k, 'density_kg_m3'] = b.loc[k, 'poly'].map(NOMINAL_RHO)
    b['drho'] = b.density_kg_m3 - RHO_W
    b['CD'] = 4 * G * b.drho * b.dv_cm / (3 * RHO_W * b.w ** 2)
    b['ratio'] = b.CD / cd_sphere(b.Re_v)
    qb = b[b.drho >= DRHO_MIN]
    pb = qb.groupby(['pid', 'shape_name']).ratio.apply(gmean).reset_index()
    perb = pb.groupby('shape_name').ratio.apply(gmean)
    out.append(f'SCENARIO nominal PMMA/PA6 density: runs {len(qb)} particles {len(pb)}  GM {gmean(pb.ratio):.2f}  '
               f'range {qb.ratio.min():.2f}-{qb.ratio.max():.2f} | ' + ', '.join(f'{k} {perb[k]:.2f}' for k in SHAPES if k in perb))

    # within-particle run-to-run spread of C_D
    k2 = d.groupby('pid').filter(lambda g: len(g) >= 2)
    cv = k2.groupby(['pid', 'shape_name']).CD.agg(lambda x: x.std(ddof=1) / x.mean()).reset_index()
    out.append('\nWithin-particle run-to-run CV of C_D (particles with >=2 runs), median by shape: '
               + ', '.join(f'{k} {v*100:.0f}%' for k, v in cv.groupby('shape_name').CD.median().items())
               + f'; all {cv.CD.median()*100:.0f}%')


def drag_figure(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix', 'font.size': 12})
    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    re = np.logspace(np.log10(60), np.log10(4000), 300)
    ax.plot(re, cd_sphere(re), 'k-', lw=2.2, label='Sphere (Clift et al., 1978)', zorder=1)
    for k in SHAPES:
        c, m = STYLE[k]
        g = d[d.shape_name == k]
        hi, lo = g[g.drho >= DRHO_MIN], g[g.drho < DRHO_MIN]
        ax.scatter(hi.Re_v, hi.CD, s=52, c=c, marker=m, edgecolors='k', linewidths=0.4, alpha=0.8, label={'Elliptic Cylinder': 'Disk'}.get(k, k), zorder=3)
        ax.scatter(lo.Re_v, lo.CD, s=52, facecolors='none', edgecolors=c, marker=m, linewidths=1.0, alpha=0.9, zorder=2)
    ax.scatter([], [], s=52, facecolors='none', edgecolors='0.35', marker='o', linewidths=1.0,
               label=r'open: $\rho_p-\rho_w$ < %d kg/m$^3$' % DRHO_MIN)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(60, 4000); ax.set_ylim(0.03, 30)
    ax.set_xlabel(r'$Re_p$ (–)'); ax.set_ylabel(r'$C_D$ (–)')
    ax.grid(True, which='both', ls='--', alpha=0.3)
    ax.legend(fontsize=9.5, loc='upper right', framealpha=0.95)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(HERE, f'figure_drag_v10.{ext}'), dpi=300)


# ------------------------------------------------------------------ repeat persistence
METRICS = [('w', 'settling_velocity_cm_s'), ('V', 'horizontal_drift_velocity_cm_s'), ('phi', 'tortuosity_pct'),
           ('sigma', 'amplitude_cm'), ('delta*', 'drift_normalized'), ('epsilon', 'drift_gradient')]


def icc1(df, col):
    """One-way random-effects ICC(1) for unbalanced groups."""
    g = df.groupby('pid')[col]
    n, N = g.ngroups, len(df)
    k = g.size()
    k0 = (N - (k ** 2).sum() / N) / (n - 1)
    msb = (k * (g.mean() - df[col].mean()) ** 2).sum() / (n - 1)
    msw = ((df[col] - g.transform('mean')) ** 2).sum() / (N - n)
    return float((msb - msw) / (msb + (k0 - 1) * msw))


def boot_ci(df, col, fn, nboot=2000, seed=42):
    rng = np.random.default_rng(seed)
    ids = df.pid.unique()
    groups = {i: g for i, g in df.groupby('pid')}
    vals = []
    for _ in range(nboot):
        pick = rng.choice(ids, len(ids), replace=True)
        b = pd.concat([groups[i].assign(pid=f'{j}') for j, i in enumerate(pick)], ignore_index=True)
        vals.append(fn(b, col))
    return np.percentile(vals, [2.5, 97.5])


def icc_report(d, out):
    out.append('\n=== REPEAT-RELEASE PERSISTENCE (ICC(1), one-way random effects) ===')
    k = d.groupby('pid').size()
    out.append('runs per particle: ' + ', '.join(f'{a} run(s): {b}' for a, b in k.value_counts().sort_index().items()))
    r = d[d.pid.isin(k[k >= 2].index)].copy()
    out.append(f'particles with >=2 reconstructed releases: {r.pid.nunique()} ({len(r)} runs); '
               + ', '.join(f'{a} {b}' for a, b in r.groupby('shape_name').pid.nunique().items()))
    out.append(f'{"metric":9s} {"ICC raw":>8s} {"95% CI":>14s} {"ICC shape-adj.":>15s} {"95% CI":>14s} {"ICC log":>8s} {"within-particle CV (median)":>28s}')
    for lab, col in METRICS:
        a = r.copy()
        a[col + '_adj'] = a[col] - a.groupby('shape_name')[col].transform('mean')
        a[col + '_log'] = np.log(a[col].clip(lower=1e-6))
        raw, adj, lg = icc1(a, col), icc1(a, col + '_adj'), icc1(a, col + '_log')
        ci_r = boot_ci(a, col, icc1)
        ci_a = boot_ci(a, col + '_adj', icc1)
        cv = a.groupby('pid')[col].agg(lambda x: x.std(ddof=1) / x.mean()).median()
        out.append(f'{lab:9s} {raw:8.2f} {f"[{ci_r[0]:.2f}, {ci_r[1]:.2f}]":>14s} {adj:15.2f} '
                   f'{f"[{ci_a[0]:.2f}, {ci_a[1]:.2f}]":>14s} {lg:8.2f} {cv*100:27.0f}%')
    # direction of drift: is the azimuth repeatable? not available in results_3d (magnitudes only)


if __name__ == '__main__':
    d = load()
    out = []
    drag_report(d, out)
    icc_report(d, out)
    drag_figure(d)
    txt = '\n'.join(out)
    open(os.path.join(HERE, 'drag_icc_numbers_v10.txt'), 'w').write(txt + '\n')
    print(txt)
