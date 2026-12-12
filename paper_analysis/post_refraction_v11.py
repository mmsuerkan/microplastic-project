#!/usr/bin/env python3
"""v11 follow-ups on the refraction-corrected trajectories: (1) noise test of the tortuosity, centroid noise and
the effect of smoothing on V; (2) Fig. 3 (display paths smoothed over 0.5 s); (3) the ML rows that use 3D features."""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import refraction_correction_v11 as rc
import ml_validation_v10 as mv
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

def phi(x, y, z):
    L = np.sum(np.sqrt(np.diff(x)**2 + np.diff(y)**2 + np.diff(z)**2)); D = np.sqrt((x[-1]-x[0])**2 + (y[-1]-y[0])**2 + (z[-1]-z[0])**2); return (L - D) / D * 100

def main():
    out, rows, paths = [], [], {}
    rng = np.random.default_rng(1)
    for key, base, tr in rc.iter_corrected():
        x, y, z, t = (tr[c].values for c in ('x_cm', 'y_cm', 'z_cm', 'time'))
        if len(x) < 30: continue
        sig = [np.std(np.diff(a, 2)) / np.sqrt(6) for a in (x, y, z)]
        sm = [savgol_filter(a, 25, 2) for a in (x, y, z)]
        sim = np.mean([phi(*[a + rng.normal(0, s_, len(a)) for a, s_ in zip(sm, sig)]) for _ in range(8)])
        V0 = np.mean(np.hypot(np.gradient(x, t), np.gradient(y, t))); x9, y9 = savgol_filter(x, 9, 2), savgol_filter(y, 9, 2)
        V9 = np.mean(np.hypot(np.gradient(x9, t), np.gradient(y9, t)))
        rows.append(dict(key=key, shape=base['shape_name'], pid=base['category'] + '|' + base['code'], sigma_mm=10 * np.hypot(sig[0], sig[1]) / np.sqrt(2),
                         phi_raw=phi(x, y, z), phi_sim=sim, phi_smooth=phi(*sm), V0=V0, V9=V9))
        paths[key] = (sm[0] - sm[0][0], sm[1] - sm[1][0], -(sm[2] - sm[2][0]))
    d = pd.DataFrame(rows); e, c = d[d['shape'] == 'Elliptic Cylinder'], d[d['shape'] == 'Cylinder']
    out += ['=== noise (refraction-corrected) ===', f'centroid noise per axis: median {d.sigma_mm.median():.2f} mm',
            f'V: smoothing over 0.18 s lowers it by {(1-np.median(d.V9/d.V0))*100:.0f}% (median)',
            f'tortuosity means: raw {d.phi_raw.mean():.1f} | smooth path (0.5 s) + measured noise {d.phi_sim.mean():.1f} | smooth path alone {d.phi_smooth.mean():.1f}; r(raw, simulated) = {d.phi_raw.corr(d.phi_sim):.2f}',
            f'disk/cylinder: raw {e.phi_raw.mean()/c.phi_raw.mean():.1f} | smooth path alone {e.phi_smooth.mean()/c.phi_smooth.mean():.1f}']
    # ---- Fig. 3
    res = pd.read_csv(os.path.join(HERE, 'results_3d_refraction_v11.csv')); res['pid'] = res.category + '|' + res.code
    res['key'] = res.category + '|' + res.code + '|' + res.repeat + '|' + res.date.astype(str)
    part = res.groupby(['pid', 'shape_name']).agg(phi=('tortuosity_pct', 'mean'), n=('key', 'size')).reset_index()
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 11, 'savefig.dpi': 300})
    order = ['Cylinder', 'Half Cylinder', 'Cube', 'Elliptic Cylinder', 'Box Shape Prism', 'Wedge Shape Prism']; cols = dict(zip(order, ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']))
    fig = plt.figure(figsize=(15, 10))
    for i, sh in enumerate(order):
        g = part[part.shape_name == sh]; multi = g[g.n >= 2]
        rep = multi.iloc[(multi.phi - g.phi.median()).abs().argsort().iloc[0]]
        ax = fig.add_subplot(2, 3, i + 1, projection='3d')
        for key in res.loc[res.pid == rep.pid, 'key']:
            if key in paths:
                x, y, z = paths[key]; ax.plot(x, y, z, color=cols[sh], lw=1.7)
                ax.plot(x, np.full_like(y, 2.5), z, color='0.6', lw=0.6, alpha=0.7); ax.plot(np.full_like(x, -2.5), y, z, color='0.6', lw=0.6, alpha=0.7)
        ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5); ax.set_zlim(-28.5, 0)
        ax.set_xlabel('X (cm)', fontsize=9); ax.set_ylabel('Y (cm)', fontsize=9); ax.set_zlabel('Z (cm)', fontsize=9)
        rr = res[res.shape_name == sh]
        ax.set_title(f"{'Disk' if sh == 'Elliptic Cylinder' else sh}\n" + rf"$w$ = {rr.settling_velocity_cm_s.mean():.1f} cm/s, $\varphi$ = {rr.tortuosity_pct.mean():.1f}%", fontsize=11, fontweight='bold')
        ax.view_init(elev=18, azim=-60)
    fig.tight_layout(); os.makedirs(os.path.join(HERE, 'figures_v11_refraction'), exist_ok=True)
    for ext in ('png', 'pdf'): fig.savefig(os.path.join(HERE, 'figures_v11_refraction', f'Fig3_trajectories.{ext}'))
    # ---- ML rows with 3D features
    dd = mv.load(); t = res.groupby(['category', 'code'])[['drift_normalized', 'tortuosity_pct', 'drift_gradient', 'horizontal_drift_velocity_cm_s', 'amplitude_cm']].mean().reset_index()
    mg = dd.merge(t, on=['category', 'code']); out.append(f'\n=== ML with 3D features, {len(mg)} particles, corrected trajectories ===')
    for lab, extra in (('nine features', []), ('+ delta*, phi, eps', ['drift_normalized', 'tortuosity_pct', 'drift_gradient']), ('+ V, sigma', ['horizontal_drift_velocity_cm_s', 'amplitude_cm']), ('+ sigma', ['amplitude_cm'])):
        X, yv = mg[mv.FEATS + extra].values, mg.w_corr.values; cvs, trs = [], []
        for tr_, te in KFold(5, shuffle=True, random_state=42).split(X):
            pte, _ = mv.fit_predict(X[tr_], yv[tr_], X[te]); ptr, _ = mv.fit_predict(X[tr_], yv[tr_], X[tr_]); cvs.append(r2_score(yv[te], pte)); trs.append(r2_score(yv[tr_], ptr))
        out.append(f'  {lab:22s} CV R2 {np.mean(cvs):.3f} ± {np.std(cvs):.3f} | train {np.mean(trs):.3f} | gap {np.mean(trs)-np.mean(cvs):.3f}')
    out.append(f'  Spearman(V, w_corr) = {mg.horizontal_drift_velocity_cm_s.corr(mg.w_corr, method="spearman"):.2f}')
    txt = '\n'.join(out); open(os.path.join(HERE, 'post_refraction_numbers_v11.txt'), 'w').write(txt + '\n'); print(txt)
if __name__ == '__main__':
    main()
