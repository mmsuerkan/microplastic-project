#!/usr/bin/env python3
"""Numbers requested by the 5-persona premortem of v14 (2026-10-09), computed from the existing data (no lab work).
A. batch-mean predictor baseline for the ML headline (Reviewer 3, M2)
B. noise-corrected horizontal velocity V (Reviewer 1 M7, Reviewer 2 (5))
C. synchronisation sensitivity: ANG track shifted by +/-1 frame against MAK (Reviewer 2 (3))
D. exact permutation p for the same-batch Kruskal-Wallis tests of Table S3 (Reviewer 3, M5)
E. Holm-adjusted pairwise tests inside the size-density window (Reviewer 3, M5)
F. tortuosity-drift correlation on smoothed phi, Spearman, disattenuated (Reviewer 3, M7)
G. disk drag: projected-area geometry vs residual shape drag (Reviewer 1, M3)
H. uncertainty budget components for the horizontal metrics (Reviewer 2 (5))
Writes premortem_numbers_v15.txt."""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
out = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)

# ---------------------------------------------------------------- A. batch-mean predictor
import ml_validation_v10 as mv
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
d = mv.load(); y = d.w_corr.values; batch = (d.category + '|' + d.shape_name).values
P('== A. batch-mean predictor (240 particles, %d batches) ==' % len(set(batch)))
loo = np.array([y[(batch == b) & (np.arange(len(y)) != i)].mean() if ((batch == b).sum() > 1) else np.delete(y, i).mean() for i, b in enumerate(batch)])
P(f'leave-one-out within batch: R2 = {r2_score(y, loo):.3f}, MAPE = {np.mean(np.abs(loo - y) / y) * 100:.1f}%')
oof = np.zeros(len(y))
for tr, te in KFold(5, shuffle=True, random_state=42).split(y):
    for i in te:
        same = tr[batch[tr] == batch[i]]
        oof[i] = y[same].mean() if len(same) else y[tr].mean()
P(f'5-fold (same folds as the ensemble): R2 = {r2_score(y, oof):.3f}, MAPE = {np.mean(np.abs(oof - y) / y) * 100:.1f}%')
sph = d.shape_name.values != 'Sphere'
P(f'   without spheres: R2 = {r2_score(y[sph], oof[sph]):.3f}')
oof_e, r2_e = mv.cv(d, KFold(5, shuffle=True, random_state=42))
P(f'ensemble, same folds: fold-mean R2 = {r2_e.mean():.3f}, pooled OOF R2 = {r2_score(y, oof_e):.3f}, MAPE = {np.mean(np.abs(oof_e - y) / y) * 100:.1f}%')

# ---------------------------------------------------------------- B. noise-corrected V
raw = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_v11.csv')); sm = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_smoothed_v11.csv'))
for df in (raw, sm): df['pid'] = df.category + '|' + df.code
key = ['category', 'code', 'repeat', 'date']
m = raw.merge(sm[key + ['horizontal_drift_velocity_cm_s', 'tortuosity_pct', 'amplitude_cm']], on=key, suffixes=('', '_sm'))
P('\n== B. horizontal velocity V and the noise floor ==')
Vr, Vs, w = m.horizontal_drift_velocity_cm_s, m.horizontal_drift_velocity_cm_s_sm, m.settling_velocity_cm_s
floor = np.sqrt(np.pi / 2) * 0.6
Vq = np.sqrt(np.clip(Vr ** 2 - floor ** 2, 0, None))
pm = m.groupby('pid').agg(Vr=('horizontal_drift_velocity_cm_s', 'mean'), Vs=('horizontal_drift_velocity_cm_s_sm', 'mean'), w=('settling_velocity_cm_s', 'mean'))
pm['Vq'] = m.assign(Vq=Vq).groupby('pid').Vq.mean()
P(f'run level: V raw mean {Vr.mean():.2f}, smoothed(0.18 s) {Vs.mean():.2f}, quadrature-floor({floor:.2f}) {Vq.mean():.2f} cm/s; median Vs/Vr = {np.median(Vs / Vr):.2f}')
P(f'particle level (n={len(pm)}): V raw {pm.Vr.mean():.2f} ± {pm.Vr.std():.2f} = {pm.Vr.mean() / pm.w.mean() * 100:.0f}% of w; smoothed {pm.Vs.mean():.2f} ± {pm.Vs.std():.2f} = {pm.Vs.mean() / pm.w.mean() * 100:.0f}% of w; quadrature {pm.Vq.mean():.2f} = {pm.Vq.mean() / pm.w.mean() * 100:.0f}% of w')
eps_w = (raw.drift_gradient * raw.settling_velocity_cm_s)
P(f'net lateral velocity eps*w: mean {eps_w.mean():.2f} cm/s = {eps_w.mean() / raw.settling_velocity_cm_s.mean() * 100:.0f}% of w; median (eps*w)/V_smoothed = {np.median(eps_w / Vs) * 100:.0f}%')

# ---------------------------------------------------------------- C. synchronisation +/-1 frame
P('\n== C. synchronisation sensitivity: ANG (y) shifted by +/-1 frame against MAK (x) ==')
import refraction_correction_v11 as rc
rows = []
for k, (key_, ref, tr) in enumerate(rc.iter_corrected()):
    d_eq = ref['d_eq_cm'] if 'd_eq_cm' in ref else ref.get('equivalent_diameter_cm')
    base = rc.metrics_for(tr, d_eq)
    if k == 0: P('   metric keys:', [kk for kk in base.keys()][:12])
    for sh in (-1, 1):
        t2 = tr.iloc[1:-1].copy()
        t2['y_cm'] = tr['y_cm'].values[1 + sh:len(tr) - 1 + sh]
        mm = rc.metrics_for(t2, d_eq)
        rows.append({'key': key_, 'shift': sh, **{f'{q}_rel': (mm[q] - base[q]) / base[q] if base[q] else np.nan for q in ('horizontal_drift_velocity_cm_s', 'amplitude_cm', 'tortuosity_pct', 'drift_gradient')}})
sync = pd.DataFrame(rows)
for q in ('horizontal_drift_velocity_cm_s', 'amplitude_cm', 'tortuosity_pct', 'drift_gradient'):
    v = sync[f'{q}_rel'].abs() * 100
    P(f'   {q:32s} |rel change| median {v.median():.1f}%, 90th pct {v.quantile(.9):.1f}%')
sync.to_csv(os.path.join(HERE, 'sync_shift_sensitivity_v15.csv'), index=False)

# ---------------------------------------------------------------- D/E/F. statistics on the particle-level table
r = raw.copy(); r['Deq'] = r.d_eq_cm * 10
pm2 = r.groupby(['pid', 'shape_name', 'category'], as_index=False).agg(Deq=('Deq', 'mean'), rho=('density_kg_m3', 'mean'), w=('settling_velocity_cm_s', 'mean'),
        V=('horizontal_drift_velocity_cm_s', 'mean'), phi=('tortuosity_pct', 'mean'), eps=('drift_gradient', 'mean'), dstar=('drift_normalized', 'mean'))
short = {'Box Shape Prism': 'BSP', 'Cube': 'Cube', 'Cylinder': 'Cyl', 'Elliptic Cylinder': 'Disk', 'Half Cylinder': 'HC', 'Wedge Shape Prism': 'WSP'}
pm2['S'] = pm2.shape_name.map(short)
rng = np.random.default_rng(42)
def perm_kw(groups, nperm=20000):
    vals = np.concatenate(groups); lab = np.concatenate([[i] * len(g) for i, g in enumerate(groups)])
    H0 = stats.kruskal(*groups).statistic; cnt = 0
    for _ in range(nperm):
        p = rng.permutation(lab); Hp = stats.kruskal(*[vals[p == i] for i in range(len(groups))]).statistic
        cnt += Hp >= H0 - 1e-12
    return (cnt + 1) / (nperm + 1)
P('\n== D. Table S3 exact (permutation, 20,000) Kruskal-Wallis p ==')
for cat in ['RESIN (a=6 r=3)', 'RESIN (a=9 r=4.5)']:
    x = pm2[pm2.category == cat]
    P(f'   {cat}:', {c: f'{perm_kw([g[c].values for _, g in x.groupby("S")]):.4f}' for c in ['w', 'V', 'phi', 'eps']})
P('\n== E. window (Deq 2.5-5.5, rho 1050-1250): pairwise w, Holm over 10 pairs ==')
win = pm2[(pm2.Deq.between(2.5, 5.5)) & (pm2.rho.between(1050, 1250))]
shapes = sorted(win.S.unique()); pairs = [(a, b) for i, a in enumerate(shapes) for b in shapes[i + 1:]]
praw = [stats.mannwhitneyu(win[win.S == a].w, win[win.S == b].w).pvalue for a, b in pairs]
order = np.argsort(praw); adj = np.empty(len(praw)); run = 0
for rank, idx in enumerate(order):
    run = max(run, praw[idx] * (len(praw) - rank)); adj[idx] = min(run, 1)
for (a, b), p0, p1 in zip(pairs, praw, adj):
    P(f'   {a}-{b}: raw p = {p0:.4f}, Holm p = {p1:.4f}')
P('\n== F. tortuosity-drift correlation ==')
sm['pid'] = sm.category + '|' + sm.code
ps = sm.groupby('pid').agg(phi_s=('tortuosity_pct', 'mean'), dstar=('drift_normalized', 'mean'), eps=('drift_gradient', 'mean'))
j = pm2.set_index('pid').join(ps[['phi_s']])
for lab, a, b in [('raw phi vs d*', j.phi, j.dstar), ('smoothed phi vs d*', j.phi_s, j.dstar), ('smoothed phi vs eps', j.phi_s, j.eps)]:
    rs, p = stats.spearmanr(a, b); rp, pp = stats.pearsonr(a, b)
    P(f'   {lab:22s} particle level n={len(j)}: Spearman {rs:.2f} (p={p:.3f}), Pearson {rp:.2f} (p={pp:.3f})')
icc_phi_s, icc_d = 0.47, 0.43
rs, _ = stats.spearmanr(j.phi_s, j.dstar)
P(f'   disattenuated Spearman (ICC phi_s {icc_phi_s}, ICC d* {icc_d}): {rs / np.sqrt(icc_phi_s * icc_d):.2f}')

# ---------------------------------------------------------------- G. disk drag decomposition
P('\n== G. disk drag: projected-area geometry vs residual ==')
import drag_icc_analysis_v10 as dg
dd = dg.load(); disks = dd[(dd.shape_name == 'Elliptic Cylinder') & (dd.drho >= dg.DRHO_MIN)].copy()
disks['Dface_cm'] = disks.a_mm / 10
disks['area_ratio'] = (disks.Dface_cm / disks.dv_cm) ** 2
disks['resid'] = disks.ratio / disks.area_ratio
disks['CD_proj'] = disks.CD * (disks.dv_cm / disks.Dface_cm) ** 2
g = lambda s: np.exp(np.log(s).mean())
pd_ = disks.groupby('pid').agg(ratio=('ratio', g), area=('area_ratio', g), resid=('resid', g), CDp=('CD_proj', g), Re=('Re_v', 'mean'))
P(f'   disks retained runs {len(disks)}, particles {len(pd_)}: enhancement {g(pd_.ratio):.1f} = area ratio {g(pd_.area):.2f} x residual {g(pd_.resid):.2f}; C_D on projected face area = {g(pd_.CDp):.2f} (Re_dv {disks.Re_v.min():.0f}-{disks.Re_v.max():.0f})')
for s in ['Cube', 'Box Shape Prism', 'Cylinder']:
    q = dd[(dd.shape_name == s) & (dd.drho >= dg.DRHO_MIN)]
    P(f'   {s:16s} enhancement {g(q.groupby("pid").ratio.apply(g)):.1f}; dv/Deq median {np.median(q.dv_cm * 10 / q.d_eq_cm / 10):.2f}')
vol_disk9 = np.pi / 4 * 9.07 ** 2 * 1.14; vol_cube9 = 9.2 ** 3
P(f'   9-mm disk volume {vol_disk9:.0f} mm3 vs 9.2-mm cube {vol_cube9:.0f} mm3 (ratio {vol_disk9 / vol_cube9:.2f}); d_v {(6 * vol_disk9 / np.pi) ** (1 / 3):.1f} vs {(6 * vol_cube9 / np.pi) ** (1 / 3):.1f} mm')

# ---------------------------------------------------------------- H. uncertainty budget
P('\n== H. uncertainty budget components (horizontal metrics) ==')
import refraction_model_v11 as rm
m0 = float(rm.local_magnification(0.0, 0.0))
P(f'   on-axis magnification {m0:.3f}; axis-depth error +/-2 cm: {float(rm.local_magnification(0.0, 2.0)) / m0 - 1:+.1%} / {float(rm.local_magnification(0.0, -2.0)) / m0 - 1:+.1%}')
L0 = rm.L
for L in (125.0, 135.0):
    rm.L = L; P(f'   camera distance {L:.0f} cm: magnification {float(rm.local_magnification(0.0, 0.0)) / m0 - 1:+.1%}')
rm.L = L0
# wall: two-interface ray trace on the axis (air -> plexiglass -> water), magnification of a small lateral offset at the axis
def apparent_wall(x, y, t, Nw=1.49, N=1.333, R=15.0, L=130.0):
    def miss(alpha):
        Ro = R + t; px, py = Ro * np.sin(alpha), -Ro * np.cos(alpha)
        ux, uy = px, py + L; nrm = np.hypot(ux, uy); ux, uy = ux / nrm, uy / nrm
        nx, ny = -np.sin(alpha), np.cos(alpha)
        def refract(ux, uy, nx, ny, eta):
            cosi = ux * nx + uy * ny; k = np.sqrt(max(1 - eta ** 2 * (1 - cosi ** 2), 0))
            return eta * ux + (k - eta * cosi) * nx, eta * uy + (k - eta * cosi) * ny
        tx, ty = refract(ux, uy, nx, ny, 1 / Nw)
        # intersect with inner circle radius R
        b = 2 * (px * tx + py * ty); c = px ** 2 + py ** 2 - R ** 2; s1 = (-b - np.sqrt(b * b - 4 * c)) / 2
        qx, qy = px + s1 * tx, py + s1 * ty
        nx2, ny2 = -qx / R, -qy / R
        wx, wy = refract(tx, ty, nx2, ny2, Nw / N)
        return (x - qx) * wy - (y - qy) * wx, (nrm, s1, qx, qy, np.arctan2(px, py + L))
    lo, hi = -np.arccos((R + t) / L) * 0.999, np.arccos((R + t) / L) * 0.999
    flo = miss(lo)[0]
    for _ in range(80):
        mid = 0.5 * (lo + hi); fm = miss(mid)[0]
        if np.sign(fm) == np.sign(flo): lo, flo = mid, fm
        else: hi = mid
    a = 0.5 * (lo + hi); _, (d_air, s_wall, qx, qy, theta) = miss(a)
    s_w = np.hypot(x - qx, y - qy)
    return (d_air + s_wall / Nw + s_w / N) * np.sin(theta)
for t in (0.5, 1.0):
    mw = (apparent_wall(0.05, 0, t) - apparent_wall(-0.05, 0, t)) / 0.1
    P(f'   wall {t:.1f} cm (n=1.49) neglected: on-axis magnification {mw:.3f} vs {m0:.3f} -> {mw / m0 - 1:+.1%}')
P(f'   truncation: z travel min {raw.z_travel_cm.min():.1f} of 28.5 cm -> <= {(1 - raw.z_travel_cm.min() / 28.5) * 100:.1f}%')
P(f'   centroid noise: smoothing lowers V by {(1 - np.median(Vs / Vr)) * 100:.0f}% (median run); floor {floor:.2f} cm/s')
open(os.path.join(HERE, 'premortem_numbers_v15.txt'), 'w').write('\n'.join(out) + '\n')
