#!/usr/bin/env python3
"""Numbers for v16 (second 5-persona round on v15, 2026-10-09). All from existing data.
A. tortuosity noise null per run (w-matched): phi_floor, phi_excess, straight-line null; sigma/D_eq; dominant frequency
B. synchronisation test with each run's own z-divergence converted to frames
C. inter-camera scale entry for the uncertainty budget
D. reference-sphere table (16 spheres): d, rho, w runs, predicted w (Clift), ratio
E. selection bias: single-view lateral drift of paired vs unpaired releases; pairing yield per shape; fail reasons
F. ML: 5-seed repetition of ensemble and batch-mean predictor; grouped permutation importance
G. nominal-density check of the Section 3.3 regression and window
H. radial release position vs eps, sigma;  I. vz stationarity (first vs second half);  J. ICC on log eps
Writes premortem_numbers_v16.txt (+ tortuosity_null_v16.csv, sync_shift_frames_v16.csv, sphere_table_v16.csv, single_view_drift_v16.csv)."""
import os, sys, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from scipy.signal import savgol_filter
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import refraction_correction_v11 as rc
import horizontal_noise_check_v10 as h
import drag_icc_analysis_v10 as dg
import ml_validation_v10 as mv
out = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)
short = {'Box Shape Prism': 'BSP', 'Cube': 'Cube', 'Cylinder': 'Cyl', 'Elliptic Cylinder': 'Disk', 'Half Cylinder': 'HC', 'Wedge Shape Prism': 'WSP'}
def phi_of(x, y, z):
    L = np.sum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2)); D = np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2 + (z[-1] - z[0]) ** 2)
    return (L - D) / D * 100

# ------------------------------------------------------------------ load the 293 corrected tracks once
tracks = list(rc.iter_corrected())
P(f'corrected tracks: {len(tracks)}')
raw = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_v11.csv')); raw['key'] = raw.category + '|' + raw.code + '|' + raw.repeat + '|' + raw.date.astype(str)
raw = raw.set_index('key')

# ------------------------------------------------------------------ A. tortuosity noise null
P('\n== A. tortuosity: noise floor per run (w-matched) ==')
rng = np.random.default_rng(1); WIN, DRAWS = 25, 8
rows = []
for key, ref, tr in tracks:
    x, y, z, t = (tr[c].values for c in ('x_cm', 'y_cm', 'z_cm', 'time'))
    if len(x) < WIN + 5: continue
    sig = [np.std(np.diff(a, 2)) / np.sqrt(6) for a in (x, y, z)]
    sm = [savgol_filter(a, WIN, 2) for a in (x, y, z)]
    p_raw, p_sm = phi_of(x, y, z), phi_of(*sm)
    p_sim = np.mean([phi_of(*[a + rng.normal(0, s, len(a)) for a, s in zip(sm, sig)]) for _ in range(DRAWS)])
    # straight-line null with the run's own noise, length and speed
    line = [np.linspace(a[0], a[-1], len(a)) for a in (x, y, z)]
    p_null = np.mean([phi_of(*[a + rng.normal(0, s, len(a)) for a, s in zip(line, sig)]) for _ in range(DRAWS)])
    # oscillation: detrended horizontal coordinates, dominant frequency and sigma
    dt = np.median(np.diff(t)); res = []
    for a in (x, y):
        c = np.polyfit(t, a, 1); r = a - np.polyval(c, t); res.append(r)
    r2 = np.hypot(*res); sigma = np.sqrt(np.mean(res[0] ** 2 + res[1] ** 2))
    f = np.fft.rfftfreq(len(t), dt); spec = np.abs(np.fft.rfft(res[0])) ** 2 + np.abs(np.fft.rfft(res[1])) ** 2
    band = (f >= 0.3) & (f <= 10); fdom = f[band][np.argmax(spec[band])] if band.any() else np.nan
    peak = spec[band].max() / spec[band].sum() if band.any() else np.nan
    w = raw.loc[key, 'settling_velocity_cm_s']; deq = raw.loc[key, 'd_eq_cm']
    rows.append(dict(key=key, shape=short[ref['shape_name']], w=w, deq_cm=deq, n=len(x), step_mm=w * dt * 10, sig_mm=np.mean(sig[:2]) * 10,
                     phi_raw=p_raw, phi_smooth=p_sm, phi_sim=p_sim, phi_null=p_null, phi_floor=p_sim - p_sm, phi_excess=p_raw - (p_sim - p_sm),
                     sigma_cm=sigma, sigma_over_deq=sigma / deq, f_dom=fdom, peak_frac=peak, St=fdom * deq / w if fdom else np.nan))
A = pd.DataFrame(rows); A.to_csv(os.path.join(HERE, 'tortuosity_null_v16.csv'), index=False)
A['pid'] = A.key.str.split('|').str[:2].str.join('|')
pa = A.groupby(['pid', 'shape'], as_index=False).mean(numeric_only=True)
g = pa.groupby('shape')
tab = pd.DataFrame({'n': g.size(), 'w': g.w.mean(), 'step_mm': g.step_mm.mean(), 'noise_mm': g.sig_mm.mean(), 'phi_raw': g.phi_raw.mean(), 'phi_null': g.phi_null.mean(),
                    'phi_floor': g.phi_floor.mean(), 'phi_excess': g.phi_excess.mean(), 'phi_smooth': g.phi_smooth.mean(), 'sigma_mm': g.sigma_cm.mean() * 10, 'sigma/Deq': g.sigma_over_deq.mean(), 'f_dom': g.f_dom.median(), 'St': g.St.median(), 'peak_frac': g.peak_frac.mean()}).round(3)
P(tab.to_string())
P(f'all runs: raw {A.phi_raw.mean():.1f} | sim {A.phi_sim.mean():.1f} | smooth {A.phi_smooth.mean():.1f} | straight-line null {A.phi_null.mean():.1f} | excess {A.phi_excess.mean():.1f}; r(raw, sim) = {A.phi_raw.corr(A.phi_sim):.2f}')
for col in ['phi_excess', 'phi_smooth', 'sigma_over_deq', 'phi_null']:
    H, p = stats.kruskal(*[x[col].values for _, x in pa.groupby('shape')]); d_ = pa[pa['shape'] == 'Disk'][col]; o_ = pa[pa['shape'] != 'Disk'][col]
    P(f'   {col:15s} KW across shapes p = {p:.1e}; disks {d_.mean():.2f} vs others {o_.mean():.2f}, MWU p = {stats.mannwhitneyu(d_, o_).pvalue:.1e}')
slow = pa[(pa['shape'] != 'Disk') & (pa.w <= 8.0)]
for col in ['phi_raw', 'phi_null', 'phi_excess', 'phi_smooth', 'sigma_over_deq']:
    d_ = pa[pa['shape'] == 'Disk'][col]
    P(f'   w-matched (non-disk particles with w <= 8 cm/s, n={len(slow)}, w {slow.w.mean():.1f}, step {slow.step_mm.mean():.2f} mm): {col:14s} disks {d_.mean():.2f} vs slow others {slow[col].mean():.2f}, MWU p = {stats.mannwhitneyu(d_, slow[col]).pvalue:.1e}')
P(f'   disk step {pa[pa["shape"]=="Disk"].step_mm.mean():.2f} mm vs cylinder {pa[pa["shape"]=="Cyl"].step_mm.mean():.2f} mm; noise floor ratio (null) disk/cyl = {pa[pa["shape"]=="Disk"].phi_null.mean() / pa[pa["shape"]=="Cyl"].phi_null.mean():.2f}; excess ratio = {pa[pa["shape"]=="Disk"].phi_excess.mean() / pa[pa["shape"]=="Cyl"].phi_excess.mean():.2f}')
# ICC of phi_excess and sigma/Deq
A['cat'] = A.key.str.split('|').str[0]; A['code'] = A.key.str.split('|').str[1]
k = A.groupby('pid').size(); A2 = A[A.pid.isin(k[k >= 2].index)]
for col in ['phi_excess', 'phi_smooth', 'sigma_over_deq', 'phi_raw']:
    P(f'   ICC(1) {col:14s} = {dg.icc1(A2.rename(columns={col: "v"}), "v"):.2f}')

# ------------------------------------------------------------------ B. synchronisation with per-run divergence
P('\n== B. synchronisation: shift ANG by each run\'s own z-divergence (in frames) ==')
sc = pd.read_csv(os.path.join(HERE, 'camera_sync_check.csv'))
kk = sc.key.str.strip("[]").str.replace("'", "").str.split(', ', expand=True); sc['code'], sc['repeat'], sc['date'] = kk[0], kk[1], kk[2]
sc['frames'] = (sc.d_end.abs() * sc.Tc / 28.5 / 0.02)
P(f'divergence: median |d_end| {sc.d_end.abs().median():.2f} cm, median frames {sc.frames.median():.1f}, 90th pct {sc.frames.quantile(.9):.1f}')
rows = []
for key, ref, tr in tracks:
    cat, code, rep, date = key.split('|'); m = sc[(sc.code == code) & (sc['repeat'] == rep) & (sc.date == date)]
    if m.empty: continue
    fr = int(round(m.frames.iloc[0])); n = len(tr)
    if fr < 1 or fr > n // 4: fr = max(1, min(fr, n // 4))
    d_eq = ref['d_eq_cm']; base = rc.metrics_for(tr, d_eq)
    for sh in (-fr, fr):
        t2 = tr.iloc[fr:n - fr].copy(); t2['y_cm'] = tr['y_cm'].values[fr + sh:n - fr + sh]
        mm = rc.metrics_for(t2, d_eq)
        rows.append({'key': key, 'frames': fr, 'shift': sh, **{q: (mm[q] - base[q]) / base[q] if base[q] else np.nan for q in ('horizontal_drift_velocity_cm_s', 'amplitude_cm', 'tortuosity_pct', 'drift_gradient')}})
S = pd.DataFrame(rows); S.to_csv(os.path.join(HERE, 'sync_shift_frames_v16.csv'), index=False)
P(f'runs tested {S.key.nunique()}; median shift {S.frames.median():.0f} frames')
for q, lab in [('horizontal_drift_velocity_cm_s', 'V'), ('amplitude_cm', 'sigma'), ('drift_gradient', 'eps'), ('tortuosity_pct', 'phi')]:
    v = S[q].abs() * 100; P(f'   {lab:6s} |rel change| median {v.median():.1f}%, 90th pct {v.quantile(.9):.1f}%')

# ------------------------------------------------------------------ C. budget
P('\n== C. inter-camera scale ==')
per_cam = 5.6 / np.sqrt(2); comb = np.sqrt(3.6 ** 2 + per_cam ** 2 + 0.3 ** 2 + S['horizontal_drift_velocity_cm_s'].abs().median() ** 2 * 1e4)
P(f'z-divergence 5.6% -> per-camera scale ~{per_cam:.1f}%; combined systematic (axis 3.6, scale {per_cam:.1f}, wall 0.3, sync {S["horizontal_drift_velocity_cm_s"].abs().median()*100:.1f}) = {comb:.1f}%')

# ------------------------------------------------------------------ D. sphere table
P('\n== D. reference spheres ==')
summ = pd.read_csv(os.path.join(HERE, 'corrected_particle_summary.csv')); sp = summ[summ.shape_name == 'Sphere'].copy()
vel = pd.read_csv(os.path.join(HERE, 'corrected_velocities_per_experiment.csv')); vel = vel[vel.code.str.match(r'^SP-\d+$')]
def w_pred(d_mm, rho):
    d = d_mm / 10; w = 10.0
    for _ in range(200):
        re = w * d / dg.NU; cd = dg.cd_sphere(re); w = np.sqrt(4 * dg.G * (rho - dg.RHO_W) * d / (3 * dg.RHO_W * cd))
    return w
sp['w_pred'] = [w_pred(a, r) for a, r in zip(sp.a, sp.density)]
sp['ratio'] = sp.w_corr / sp.w_pred
runs = vel.groupby('code').v_corr.apply(lambda s: ', '.join(f'{v:.1f}' for v in s)).rename('w_runs')
sp = sp.merge(runs, left_on='code', right_index=True, how='left')
T = sp[['category', 'code', 'a', 'density', 'n_exp', 'w_runs', 'w_corr', 'w_std', 'w_pred', 'ratio']].sort_values(['a', 'code'])
T.to_csv(os.path.join(HERE, 'sphere_table_v16.csv'), index=False)
P(T.round(2).to_string(index=False))
P(f'median ratio {sp.ratio.median():.2f}; min {sp.ratio.min():.2f} ({sp.loc[sp.ratio.idxmin(), "code"]}); max {sp.ratio.max():.2f} ({sp.loc[sp.ratio.idxmax(), "code"]}); with rho = 1150 for all: ratios {np.round(sp.w_corr / [w_pred(a, 1150) for a in sp.a], 2).tolist()}')

# ------------------------------------------------------------------ E. selection bias
P('\n== E. selection bias: single-view lateral drift of paired vs unpaired releases ==')
BASE = os.path.join(h.ROOT, 'processed_results')
ex = json.load(open(os.path.join(BASE, 'experiments.json')))['experiments']
succ = [e for e in ex if e.get('status') == 'success']
paired_ids = set()
for pair in h.find_paired_experiments(os.path.join(BASE, 'experiments.json')):
    paired_ids.add(pair['MAK']['id']); paired_ids.add(pair['ANG']['id'])
rows = []
for e in succ:
    f = os.path.join(BASE, e['path'], 'auto_tracking_results.csv')
    if not os.path.exists(f): continue
    c = pd.read_csv(f)
    if len(c) < 10: continue
    pxcm = (c['Y'].max() - c['Y'].min()) / 28.5
    dx = abs(float(c['X'].iloc[-1]) - float(c['X'].iloc[0])) / pxcm / 1.29
    rows.append(dict(id=e['id'], code=e['code'], category=e['category'], view=e['view'], paired=e['id'] in paired_ids, delta1_cm=dx, eps1=dx / 28.5))
E = pd.DataFrame(rows); E.to_csv(os.path.join(HERE, 'single_view_drift_v16.csv'), index=False)
for lab, q in [('paired', E[E.paired]), ('unpaired', E[~E.paired])]:
    P(f'   {lab:9s} n={len(q):4d}: single-axis eps median {q.eps1.median():.3f}, 90th pct {q.eps1.quantile(.9):.3f}, max {q.eps1.max():.2f}; share eps1 > 0.10: {np.mean(q.eps1 > 0.10) * 100:.0f}%')
P(f'   MWU paired vs unpaired eps1: p = {stats.mannwhitneyu(E[E.paired].eps1, E[~E.paired].eps1).pvalue:.2g}')
import collections
fails = collections.Counter(e.get('fail_reason') for e in ex if e.get('status') != 'success')
P(f'   fail reasons (single-view recordings, n={sum(fails.values())}): {dict(fails)}')
# pairing yield per shape (paired runs / 3 releases per particle in the 240 set)
n240 = summ.groupby('shape_name').size(); paired_runs = raw.reset_index().groupby('shape_name').size()
P('   3D-reconstructed runs per shape / attempted releases (3 x particles): ' + '; '.join(f'{short.get(s, s)} {paired_runs.get(s, 0)}/{3 * n240[s]} ({paired_runs.get(s, 0) / (3 * n240[s]) * 100:.0f}%)' for s in n240.index if s != 'Sphere'))

# ------------------------------------------------------------------ F. ML seeds and permutation importance
P('\n== F. ML: seed repetition and grouped permutation importance ==')
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
d = mv.load(); y = d.w_corr.values; batch = (d.category + '|' + d.shape_name).values; X = d[mv.FEATS].values
ens_fold, ens_pool, bm_fold, bm_pool, gap = [], [], [], [], []
for seed in (42, 1, 2, 3, 4):
    kf = KFold(5, shuffle=True, random_state=seed)
    oof, r2s = mv.cv(d, kf); ens_fold.append(r2s.mean()); ens_pool.append(r2_score(y, oof))
    bm = np.zeros(len(y)); r2b = []
    for tr, te in kf.split(X):
        for i in te:
            same = tr[batch[tr] == batch[i]]; bm[i] = y[same].mean() if len(same) else y[tr].mean()
        r2b.append(r2_score(y[te], bm[te]))
    bm_fold.append(np.mean(r2b)); bm_pool.append(r2_score(y, bm)); gap.append(r2_score(y, oof) - r2_score(y, bm))
P(f'ensemble fold-mean R2 over 5 seeds: {np.mean(ens_fold):.3f} ± {np.std(ens_fold):.3f} (pooled {np.mean(ens_pool):.3f} ± {np.std(ens_pool):.3f})')
P(f'batch-mean fold-mean R2 over 5 seeds: {np.mean(bm_fold):.3f} ± {np.std(bm_fold):.3f} (pooled {np.mean(bm_pool):.3f} ± {np.std(bm_pool):.3f}); ensemble - batch-mean pooled: {np.mean(gap):+.3f} ± {np.std(gap):.3f}')
groups = {'dimensions a,b,c': [0, 1, 2], 'density': [3], 'shape code': [4], 'derived (V, S, a/b, V/S)': [5, 6, 7, 8]}
imp = {k: [] for k in groups}; rng2 = np.random.default_rng(0)
for tr, te in KFold(5, shuffle=True, random_state=42).split(X):
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=4, random_state=42).fit(X[tr], y[tr])
    base = r2_score(y[te], rf.predict(X[te]))
    for k, cols in groups.items():
        drops = []
        for _ in range(10):
            Xp = X[te].copy(); perm = rng2.permutation(len(te))
            for c in cols: Xp[:, c] = X[te][perm, c]
            drops.append(base - r2_score(y[te], rf.predict(Xp)))
        imp[k].append(np.mean(drops))
P('grouped permutation importance (drop in out-of-fold R2, RF component): ' + '; '.join(f'{k} {np.mean(v):.2f} ± {np.std(v):.2f}' for k, v in imp.items()))

# ------------------------------------------------------------------ G. nominal-density check
P('\n== G. Section 3.3 regression and window with nominal polymer densities ==')
r = raw.reset_index(); r['Deq'] = r.d_eq_cm * 10
pm = r.groupby(['category', 'code', 'shape_name'], as_index=False).agg(Deq=('Deq', 'mean'), rho=('density_kg_m3', 'mean'), w=('settling_velocity_cm_s', 'mean'), V=('horizontal_drift_velocity_cm_s', 'mean'), phi=('tortuosity_pct', 'mean'), eps=('drift_gradient', 'mean'))
pm['S'] = pm.shape_name.map(short)
def nominal(cat):
    c = cat.upper()
    for k, v in [('ABS', 1050), ('PLA', 1240), ('PA', 1140), ('PMMA', 1180), ('RESIN', 1150)]:
        if k in c: return v
    return np.nan
pm['rho_nom'] = pm.category.map(nominal); miss = pm.rho_nom.isna().sum(); pm['rho_nom'] = pm.rho_nom.fillna(pm.rho)
P(f'particles without a nominal density (caliper value kept): {miss}; categories: {sorted(pm[pm.category.map(nominal).isna()].category.unique())}')
D = pd.get_dummies(pm.S, drop_first=True).astype(float).values
def ftest(y, Xb, Xf):
    def rss(X): b = np.linalg.lstsq(X, y, rcond=None)[0]; return ((y - X @ b) ** 2).sum()
    rb, rf = rss(Xb), rss(Xf); tss = ((y - y.mean()) ** 2).sum(); df1 = Xf.shape[1] - Xb.shape[1]; df2 = len(y) - Xf.shape[1]
    F = ((rb - rf) / df1) / (rf / df2); return 1 - rb / tss, 1 - rf / tss, 1 - stats.f.cdf(F, df1, df2)
for lab, rho in [('caliper', pm.rho), ('nominal', pm.rho_nom)]:
    Xb = np.column_stack([np.ones(len(pm)), np.log(pm.Deq), rho]); Xf = np.column_stack([Xb, D])
    r2b, r2f, p = ftest(np.log(pm.w.values), Xb, Xf); P(f'   log w ~ log Deq + rho({lab}) (+shape): R2 {r2b:.2f} -> {r2f:.2f}, F p = {p:.1e}')
    win = pm[(pm.Deq.between(2.5, 5.5)) & (rho.between(1050, 1250))]
    Hk, pk = stats.kruskal(*[x.w.values for _, x in win.groupby('S')])
    P(f'   window with {lab} rho: n={len(win)} {win.groupby("S").size().to_dict()}; KW w p = {pk:.1e}; medians {win.groupby("S").w.median().round(1).to_dict()}')

# ------------------------------------------------------------------ H. radial position
P('\n== H. radial release position vs drift and amplitude ==')
dgn = pd.read_csv(os.path.join(HERE, 'refraction_diagnostics_v11.csv')); dgn['r0'] = np.hypot(dgn.x0, dgn.y0)
j = dgn.merge(raw.reset_index()[['key', 'drift_gradient', 'amplitude_cm', 'tortuosity_pct', 'settling_velocity_cm_s']], on='key')
P(f'   r0 median {j.r0.median():.1f} cm, 90th pct {j.r0.quantile(.9):.1f}, r_max 90th pct {j.r_max.quantile(.9):.1f} cm (inner radius 15); fallback runs {int(j.fallback.sum())}')
for col in ['drift_gradient', 'amplitude_cm', 'tortuosity_pct', 'settling_velocity_cm_s']:
    rs, p = stats.spearmanr(j.r0, j[col]); P(f'   Spearman r0 vs {col}: {rs:+.2f} (p = {p:.2g})')
near = j[j.r_max > 10]; P(f'   runs reaching r > 10 cm: {len(near)}; their eps median {near.drift_gradient.median():.3f} vs others {j[j.r_max <= 10].drift_gradient.median():.3f}')

# ------------------------------------------------------------------ I. vz stationarity; J. ICC on log eps
P('\n== I. terminal velocity: first vs second half of the window ==')
rat = []
for key, ref, tr in tracks:
    z, t = tr['z_cm'].values, tr['time'].values; n = len(z) // 2
    w1 = abs(z[n] - z[0]) / (t[n] - t[0]); w2 = abs(z[-1] - z[n]) / (t[-1] - t[n]); rat.append(w2 / w1)
rat = np.array(rat); P(f'   w(second half)/w(first half): median {np.median(rat):.3f}, IQR {np.percentile(rat, 25):.3f}-{np.percentile(rat, 75):.3f}, share within ±5%: {np.mean(np.abs(rat - 1) < 0.05) * 100:.0f}%')
P('\n== J. ICC(1) on log eps ==')
rr = raw.reset_index(); rr['pid'] = rr.category + '|' + rr.code; k = rr.groupby('pid').size(); rr2 = rr[rr.pid.isin(k[k >= 2].index)].copy()
rr2['log_eps'] = np.log(rr2.drift_gradient.clip(lower=1e-3)); rr2['log_dstar'] = np.log(rr2.drift_normalized.clip(lower=1e-3))
P(f'   ICC eps {dg.icc1(rr2, "drift_gradient"):.2f} -> log eps {dg.icc1(rr2, "log_eps"):.2f}; ICC d* {dg.icc1(rr2, "drift_normalized"):.2f} -> log d* {dg.icc1(rr2, "log_dstar"):.2f}')
# per-shape ICC of eps
for s, x in rr2.groupby('shape_name'):
    kk2 = x.groupby('pid').size()
    if (kk2 >= 2).sum() >= 5: P(f'   ICC(eps) {short[s]:5s} ({(kk2 >= 2).sum()} particles): {dg.icc1(x, "drift_gradient"):.2f}')
# K. retained runs with factor < 1
dd = dg.load(); q = dd[dd.drho >= dg.DRHO_MIN]; P(f'\n== K. retained drag runs with enhancement factor < 1: {(q.ratio < 1).sum()} of {len(q)} ==')
open(os.path.join(HERE, 'premortem_numbers_v16.txt'), 'w').write('\n'.join(out) + '\n')
