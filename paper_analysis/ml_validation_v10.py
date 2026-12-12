#!/usr/bin/env python3
"""
ML robustness checks for manuscript v10 (same ensemble, same nine features, corrected target w_corr):
  1. baseline: KFold(5, shuffle, seed 42)                      -> must reproduce R2 = 0.859 +/- 0.033
  2. GroupKFold by production batch (polymer batch x shape)      -> no batch in both train and validation
  3. GroupKFold by nominal geometry (batch x shape x rounded a,b,c) -> no near-identical twins across folds
  4. leave-one-shape-out                                         -> extrapolation to an unseen shape
  5. explicit formulas on the same 240 particles: sphere law (Clift-Gauvin), Dietrich (1982),
     Waldschlaeger & Schuettrumpf (2019)
  6. sensitivity: disk (EC) features rebuilt from the mass-based volume instead of the inflated 323/141 mm3
  7. Fig. 9 redrawn with the palette/markers of the other figures (figures_v10/Fig9_ml.png)

Dietrich (1982): Eqs. (5), (6), (9), (16) and (18) were checked term by term against the original
paper on 2026-09-18: R1 polynomial; R2 = log(1-(1-CSF)/0.85) - (1-CSF)^2.3 tanh(logD*-4.6)
+ 0.3(0.5-CSF)(1-CSF)^2 (logD*-4.6); R3 = [0.65 - (CSF/2.83) tanh(logD*-4.6)]^(1+(3.5-P)/2.5);
D* and W* on the nominal (= volume-equivalent) diameter. Eq. (16) cannot be used for CSF <= 0.15,
hence the disks are evaluated at CSF = 0.2. P = 3.5 is Dietrich's "typical roundness"; P = 2.0 is
his value for crushed rock (sensitivity: MAPE 29 %, median predicted/measured 0.89).
!! The Waldschlaeger & Schuettrumpf (2019) drag law below is still typed from memory and is NOT
!! used in the manuscript.
"""
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GroupKFold, LeaveOneGroupOut
from sklearn.metrics import r2_score

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.expanduser('~/microplastic-project-corrected')
FEATS = ['a', 'b', 'c', 'density', 'shape_enc', 'volume', 'surface_area', 'aspect_ratio', 'vol_surf_ratio']
RHO_W, NU, G = 998.0, 1.0e-6, 9.81
DISK_T = {9: 1.14, 6: 0.84}          # mm, mass-based effective thickness (drag_icc_analysis_v10.py)


def load():
    t = pd.read_csv(os.path.join(REPO, 'data', 'training_data_particle_avg.csv'))
    s = pd.read_csv(os.path.join(HERE, 'corrected_particle_summary.csv'))[['category', 'code', 'w_corr']]
    d = t.merge(s, on=['category', 'code'])
    assert len(d) == 240
    return d


def fit_predict(Xtr, ytr, Xte):
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=4, random_state=42).fit(Xtr, ytr)
    sc = StandardScaler().fit(Xtr)
    nn = MLPRegressor(hidden_layer_sizes=(128,), alpha=0.01, random_state=42, max_iter=2000, early_stopping=True).fit(sc.transform(Xtr), ytr)
    return 0.7 * rf.predict(Xte) + 0.3 * nn.predict(sc.transform(Xte)), rf


def cv(d, splitter, groups=None, feats=FEATS):
    X, y = d[feats].values, d.w_corr.values
    oof, r2s = np.zeros(len(d)), []
    for tr, te in splitter.split(X, y, groups):
        oof[te], _ = fit_predict(X[tr], y[tr], X[te])
        if len(te) > 5:
            r2s.append(r2_score(y[te], oof[te]))
    return oof, np.array(r2s)


def describe(lab, y, oof, r2s):
    mape = np.mean(np.abs(oof - y) / y) * 100
    return (f'{lab:52s} fold R2 {r2s.mean():.3f} +/- {r2s.std():.3f} | pooled OOF R2 {r2_score(y, oof):.3f} | '
            f'RMSE {np.sqrt(np.mean((oof-y)**2)):.2f} cm/s | MAPE {mape:.1f}% | within 20%: {np.mean(np.abs(oof-y)/y <= 0.2)*100:.0f}%')


# ---------------------------------------------------------------- explicit formulas
def dims(r):
    """three orthogonal dimensions (mm), longest first"""
    k = r.shape_name
    if k == 'Sphere':
        v = [r.a] * 3
    elif k == 'Cylinder':
        v = [r.a, r.a, r.b]
    elif k == 'Half Cylinder':
        v = [r.a, r.a / 2, r.b]
    elif k == 'Elliptic Cylinder':
        v = [r.a, r.a, DISK_T[int(round(r.a))]]
    else:
        v = [r.a, r.b, r.c]
    return sorted(v, reverse=True)


def true_volume(r):
    return np.pi / 4 * r.a ** 2 * DISK_T[int(round(r.a))] if r.shape_name == 'Elliptic Cylinder' else r.volume


def w_from_cd(dv, rho, cd_fun):
    """terminal velocity (m/s) by fixed-point iteration on C_D(Re)"""
    w = 0.05
    for _ in range(200):
        re = max(w * dv / NU, 1e-6)
        wn = np.sqrt(4 * G * dv * (rho - RHO_W) / (3 * RHO_W * cd_fun(re)))
        w = 0.5 * w + 0.5 * wn
    return w


def cd_sphere(re):
    return 24 / re * (1 + 0.15 * re ** 0.687) + 0.42 / (1 + 42500 * re ** -1.16)


def dietrich(dv, rho, csf, P=3.5):
    Ds = (rho - RHO_W) * G * dv ** 3 / (RHO_W * NU ** 2)
    L = np.log10(Ds)
    R1 = -3.76715 + 1.92944 * L - 0.09815 * L ** 2 - 0.00575 * L ** 3 + 0.00056 * L ** 4
    R2 = np.log10(1 - (1 - csf) / 0.85) - (1 - csf) ** 2.3 * np.tanh(L - 4.6) + 0.3 * (0.5 - csf) * (1 - csf) ** 2 * (L - 4.6)
    R3 = (0.65 - csf / 2.83 * np.tanh(L - 4.6)) ** (1 + (3.5 - P) / 2.5)
    Ws = R3 * 10 ** (R1 + R2)
    return (Ws * (rho - RHO_W) * G * NU / RHO_W) ** (1 / 3)


def formulas(d):
    rows = []
    for r in d.itertuples():
        a, b, c = dims(r)
        csf = c / np.sqrt(a * b)
        dv = (6 * true_volume(r) / np.pi) ** (1 / 3) / 1000
        rows.append(dict(sphere=100 * w_from_cd(dv, r.density, cd_sphere),
                         dietrich=100 * dietrich(dv, r.density, max(csf, 0.2)),   # Dietrich's fit is limited to CSF >= 0.2; disks (CSF ~0.13) are evaluated at the limit
                         ws2019=100 * w_from_cd(dv, r.density, lambda re: 3 / (csf * re ** (1 / 3)))))
    return pd.DataFrame(rows, index=d.index)


# ---------------------------------------------------------------- figure 9
def fig9(d, oof, rf, r2s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix', 'font.size': 12, 'savefig.dpi': 300})
    style = {'Cylinder': ('C0', 'o', 'Cylinder'), 'Half Cylinder': ('C1', 's', 'Half Cylinder'), 'Cube': ('C2', 'D', 'Cube'),
             'Elliptic Cylinder': ('C3', '^', 'Disk'), 'Box Shape Prism': ('C4', 'v', 'Box Shape Prism'),
             'Wedge Shape Prism': ('C5', 'P', 'Wedge Shape Prism'), 'Sphere': ('0.35', '*', 'Sphere')}
    fig, ax = plt.subplots(1, 2, figsize=(11.9, 5.2))
    lim = 31
    xx = np.linspace(0, lim, 50)
    ax[0].fill_between(xx, 0.8 * xx, 1.2 * xx, color='0.9', label=r'$\pm$20%')
    ax[0].plot(xx, xx, 'k-', lw=1)
    for k, (c, m, lab) in style.items():
        g = d.shape_name == k
        ax[0].scatter(d.w_corr[g], oof[g], s=50, c=c, marker=m, edgecolors='k', linewidths=0.4, alpha=0.8, label=lab)
    within = np.mean(np.abs(oof - d.w_corr) / d.w_corr <= 0.2) * 100
    ax[0].text(0.03, 0.97, f'$R^2$ = {r2s.mean():.3f} $\\pm$ {r2s.std():.3f} (5-fold CV)\n{within:.0f}% within $\\pm$20%', transform=ax[0].transAxes, va='top')
    ax[0].set_xlim(0, lim); ax[0].set_ylim(0, lim)
    ax[0].set_xlabel('Measured settling velocity (cm/s)'); ax[0].set_ylabel('Predicted settling velocity (cm/s)')
    ax[0].set_title('(A)', fontweight='bold', loc='left'); ax[0].legend(fontsize=8.5, loc='lower right', framealpha=0.95)
    names = {'a': 'a', 'b': 'b', 'c': 'c', 'density': 'Density', 'shape_enc': 'Shape code', 'volume': 'Volume',
             'surface_area': 'Surface area', 'aspect_ratio': 'Aspect ratio', 'vol_surf_ratio': 'V/SA ratio'}
    imp = pd.Series(rf.feature_importances_, index=[names[f] for f in FEATS]).sort_values()
    ax[1].barh(imp.index, imp.values, color='steelblue')
    for i, v in enumerate(imp.values):
        ax[1].text(v + 0.003, i, f'{v:.3f}', va='center', fontsize=10)
    ax[1].set_xlabel('Random Forest feature importance'); ax[1].set_xlim(0, imp.max() * 1.18)
    ax[1].set_title('(B)', fontweight='bold', loc='left')
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, 'figures_v10'), exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(HERE, 'figures_v10', f'Fig9_ml.{ext}'))
    return imp.sort_values(ascending=False), within


def table4_rows(d, out):
    """Table 4, rows 1-3: the 161 particles with 3D data, corrected target (the repository script
    train_with_3d_features.py still uses the old single-camera target 'velocity_mean')."""
    r = pd.read_csv(os.path.join(REPO, 'analysis_3d', 'results_3d.csv'))
    t = r.groupby(['category', 'code'])[['drift_normalized', 'tortuosity_pct', 'drift_gradient']].mean().reset_index()
    mg = d.merge(t, on=['category', 'code'])
    out.append(f'\n=== Table 4 rows 1-3 ({len(mg)} particles with 3D data, target w_corr) ===')
    f12 = FEATS + ['drift_normalized', 'tortuosity_pct', 'drift_gradient']
    for lab, feats, rf_only in (('Baseline RF (161)', FEATS, True), ('Baseline Ensemble (161)', FEATS, False), ('3D Enhanced Ensemble', f12, False)):
        X, y = mg[feats].values, mg.w_corr.values
        cvs, trs = [], []
        for tr, te in KFold(5, shuffle=True, random_state=42).split(X):
            pred_te, rf = fit_predict(X[tr], y[tr], X[te])
            pred_tr, _ = fit_predict(X[tr], y[tr], X[tr])
            if rf_only:
                pred_te, pred_tr = rf.predict(X[te]), rf.predict(X[tr])
            cvs.append(r2_score(y[te], pred_te)); trs.append(r2_score(y[tr], pred_tr))
        out.append(f'  {lab:26s} CV R2 {np.mean(cvs):.3f} +/- {np.std(cvs):.3f} | train {np.mean(trs):.3f} | gap {np.mean(trs)-np.mean(cvs):.3f}')
    rng = np.random.default_rng(42)
    v = [cv(d.sample(161, random_state=int(rng.integers(1e9))), KFold(5, shuffle=True, random_state=42))[1].mean() for _ in range(30)]
    out.append(f'  random 161-particle subsets of the 240 (30 draws): R2 {np.mean(v):.2f} +/- {np.std(v):.2f}')


def main():
    d = load()
    y = d.w_corr.values
    out = ['=== ML validation (target w_corr, 240 particles, RF 70% + MLP(128) 30%) ===']
    oof0, r0 = cv(d, KFold(5, shuffle=True, random_state=42))
    out.append(describe('1 baseline KFold(5, shuffle, 42)', y, oof0, r0))
    batch = (d.category + '|' + d.shape_name).values
    oof1, r1 = cv(d, GroupKFold(5), batch)
    out.append(describe(f'2 GroupKFold by batch ({len(set(batch))} batches)', y, oof1, r1))
    twin = (d.category + '|' + d.shape_name + '|' + d.a.round().astype(int).astype(str) + '|' + d.b.round().astype(int).astype(str)
            + '|' + d.c.round().astype(int).astype(str)).values
    oof2, r2 = cv(d, GroupKFold(5), twin)
    out.append(describe(f'3 GroupKFold by nominal geometry ({len(set(twin))} groups)', y, oof2, r2))
    oof3, _ = cv(d, LeaveOneGroupOut(), d.shape_name.values)
    out.append(describe('4 leave-one-shape-out (7 shapes)', y, oof3, np.array([r2_score(y[d.shape_name == k], oof3[d.shape_name == k]) for k in d.shape_name.unique()])))
    out.append('   per held-out shape, MAPE %: ' + ', '.join(f'{k} {np.mean(np.abs(oof3[d.shape_name==k]-y[d.shape_name==k])/y[d.shape_name==k])*100:.0f}' for k in sorted(d.shape_name.unique())))

    out.append('\n=== explicit formulas on the same 240 particles (no fitting) ===')
    f = formulas(d)
    out.append('   (Dietrich evaluated at CSF = 0.2 for the 16 disks, whose CSF ~0.13 lies outside the range of his fit)')
    for col, lab in (('sphere', 'sphere drag law (Clift-Gauvin), volume-equivalent d'), ('dietrich', 'Dietrich (1982), CSF, P = 3.5'),
                     ('ws2019', 'Waldschlaeger & Schuettrumpf (2019), C_D = 3/(CSF Re^1/3)')):
        p = f[col].values
        out.append(f'{lab:60s} R2 {r2_score(y, p):6.3f} | RMSE {np.sqrt(np.mean((p-y)**2)):.2f} cm/s | MAPE {np.mean(np.abs(p-y)/y)*100:.0f}% | '
                   f'median pred/meas {np.median(p/y):.2f} | within 20%: {np.mean(np.abs(p-y)/y<=0.2)*100:.0f}%')
    out.append(f'{"ensemble, out-of-fold (baseline CV)":60s} R2 {r2_score(y, oof0):6.3f} | RMSE {np.sqrt(np.mean((oof0-y)**2)):.2f} cm/s | '
               f'MAPE {np.mean(np.abs(oof0-y)/y)*100:.0f}% | median pred/meas {np.median(oof0/y):.2f} | within 20%: {np.mean(np.abs(oof0-y)/y<=0.2)*100:.0f}%')

    out.append('\n=== sensitivity: disk features from the mass-based volume ===')
    e = d.copy()
    k = e.shape_name == 'Elliptic Cylinder'
    t = e.loc[k, 'a'].round().astype(int).map(DISK_T)
    e.loc[k, 'c'] = t
    e.loc[k, 'volume'] = np.pi / 4 * e.loc[k, 'a'] ** 2 * t
    e.loc[k, 'surface_area'] = 2 * np.pi / 4 * e.loc[k, 'a'] ** 2 + np.pi * e.loc[k, 'a'] * t
    e.loc[k, 'vol_surf_ratio'] = e.loc[k, 'volume'] / e.loc[k, 'surface_area']
    out.append('   disk volume in the training file: ' + ', '.join(f'{v:.0f}' for v in sorted(d.loc[k, "volume"].round().unique()))
               + ' mm3 -> mass-based: ' + ', '.join(f'{v:.0f}' for v in sorted(e.loc[k, "volume"].round().unique())) + ' mm3')
    oof4, r4 = cv(e, KFold(5, shuffle=True, random_state=42))
    out.append(describe('6 baseline CV with corrected disk features', y, oof4, r4))

    table4_rows(d, out)
    _, rf = fit_predict(d[FEATS].values, y, d[FEATS].values)
    imp, within = fig9(d, oof0, rf, r0)
    out.append('\nRF importances (all data): ' + ', '.join(f'{a} {b:.3f}' for a, b in imp.items()))
    txt = '\n'.join(out)
    open(os.path.join(HERE, 'ml_validation_numbers_v10.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
