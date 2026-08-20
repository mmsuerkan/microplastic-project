# -*- coding: utf-8 -*-
"""
methods_numbers.py — Manuscript_WaterResearch_v3, §2 (Materials and methods)
bölümünde geçen TÜM türetilebilir sayıları ham veriden yeniden üretir ve
makaledeki değerlerle karşılaştırır.

Girdi kaynakları
  repo  : ~/microplastic-project  (data/, trackers/, processed_results/)
  yerel : bu klasördeki corrected_*.csv, ml_corrected/, results_3d_snapshot.csv

Çalıştırma:  python3 methods_numbers.py
Çıktı: her iddia için  MAKALE | HESAP | DURUM  satırı + özet.

Betikten üretilemeyen (laboratuvar defteri / tez / rapor kaynaklı) sabitler
en sonda ayrı listelenir; bunlar ölçüm protokolü bilgileridir, veri
dosyalarından türetilemez.
"""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

SUB = os.path.dirname(os.path.abspath(__file__))
# Betik depo içindeyse (verification/) depo kökü = üst dizin; değilse yerel klon
_parent = os.path.dirname(SUB)
REPO = _parent if os.path.isdir(os.path.join(_parent, 'data')) \
    else os.path.join(os.path.expanduser('~'), 'microplastic-project')

rows = []


def check(claim, manuscript, computed, tol=None, fmt=str):
    """tol=None → tam eşitlik (string karşılaştırma); tol=x → |fark| ≤ x."""
    if tol is None:
        ok = str(manuscript) == str(computed)
    else:
        ok = abs(float(manuscript) - float(computed)) <= tol
    rows.append((claim, fmt(manuscript), fmt(computed), 'OK' if ok else 'FARK'))
    return ok


# ---------------------------------------------------------------- veri yükle
pa = pd.read_csv(os.path.join(REPO, 'data', 'training_data_particle_avg.csv'))
v2 = pd.read_csv(os.path.join(REPO, 'data', 'training_data_v2_features.csv'))
cps = pd.read_csv(os.path.join(SUB, 'corrected_particle_summary.csv'))
cve = pd.read_csv(os.path.join(SUB, 'corrected_velocities_per_experiment.csv'))
params = json.load(open(os.path.join(SUB, 'ml_corrected', 'model_params_corrected.json')))


def load_results_3d():
    p1 = os.path.join(REPO, 'analysis_3d', 'results_3d.csv')
    if os.path.exists(p1):
        return pd.read_csv(p1), 'repo dosyası'
    try:
        out = subprocess.run(
            ['git', '-C', REPO, 'show', 'origin/main:analysis_3d/results_3d.csv'],
            capture_output=True, text=True, check=True)
        from io import StringIO
        return pd.read_csv(StringIO(out.stdout)), 'git origin/main'
    except Exception:
        return pd.read_csv(os.path.join(SUB, 'results_3d_snapshot.csv')), 'yerel snapshot'


r3, r3_src = load_results_3d()

# ------------------------------------------------------- §2.1 parçacık seti
check('§2.1 analiz edilen parçacık sayısı', 240, len(pa))

polymer = pa['category'].str.strip().str.upper().map(
    lambda c: 'ABS' if c.startswith('ABS')
    else 'PLA' if c.startswith('PLA')
    else 'PA6' if c.startswith('PA')
    else 'Resin' if c.startswith('RESIN')
    else 'PS' if c.startswith('PS')
    else 'PMMA')
check('§2.1 polimer türü sayısı (PS yok)', 5, polymer.nunique())
ec_cats = pa.loc[pa['shape_name'].str.contains('Elliptic', case=False), 'category'].unique()
check('§2.1 eliptik silindirler yalnız resin partilerinde', True,
      bool(all(c.upper().startswith('RESIN') for c in ec_cats)))
check('§2.1 küre adedi (n)', 16, int((pa['shape_name'].str.strip() == 'Sphere').sum()))

# Deq: küre → a (çap); c>0 → (abc)^⅓ ; silindirik (c=0) → çap iki kez (a·a·b)^⅓
deq = np.where(pa['shape_name'].str.strip() == 'Sphere', pa['a'],
               np.where(pa['c'] > 0,
                        (pa['a'] * pa['b'] * pa['c']) ** (1 / 3),
                        (pa['a'] * pa['a'] * pa['b']) ** (1 / 3)))
check('§2.1 Deq min (mm)', 1.84, round(float(deq.min()), 2), tol=0.005)
check('§2.1 Deq max (mm)', 9.25, round(float(deq.max()), 2), tol=0.005)
check('§2.1 Deq ortalama (mm) [240 set]', 4.71, round(float(deq.mean()), 2), tol=0.005)
check('§2.1 Deq std (mm) [240 set]', 2.04, round(float(deq.std(ddof=1)), 2), tol=0.005)

# PMMA parti (şekil) yoğunluk ortalamaları — lab Excel'i
# yoğunluk = ağırlık (gr) / ortalama hacim (mm³) → ×1e6 → kg/m³
xl = pd.ExcelFile(os.path.join(REPO, 'data', 'ALL PARTICLES MEASUREMENTS.xlsx'))
pmma_sheets = [s for s in xl.sheet_names if s.strip().upper().startswith('PMMA')]
batch_means = {}
fabricated = {}
for s in xl.sheet_names:
    sh = pd.read_excel(xl, s, header=None)
    vol_col = None
    for i in range(sh.shape[1]):
        if sh[i].astype(str).str.contains('Volume-Average', na=False).any():
            vol_col = i
            break
    w = pd.to_numeric(sh[2], errors='coerce')          # Weight (gr) sütunu
    fabricated[s.strip()] = int(w.notna().sum())
    if vol_col is not None:
        vol = pd.to_numeric(sh[vol_col], errors='coerce')
        dens = (w / vol * 1e6).dropna()
        batch_means[s.strip()] = float(dens.mean())
pmma_means = [batch_means[s.strip()] for s in pmma_sheets if s.strip() in batch_means]
check('§2.1 PMMA parti ort. min (kg/m³)', 1136, round(min(pmma_means)), tol=6)
check('§2.1 PMMA parti ort. max (kg/m³)', 1458, round(max(pmma_means)), tol=6)
check('§2.3 üretilen düzenli parçacık (372)', 372, sum(fabricated.values()))

# ----------------------------------------------------------- §2.2 deney akışı
check('§2.2 salım denemesi (240×3)', 720, 240 * 3)

exp = json.load(open(os.path.join(REPO, 'processed_results', 'experiments.json')))
groups = {}
for e in exp['experiments']:
    if e['status'] != 'success' or e['view'] not in ('MAK', 'ANG'):
        continue
    groups.setdefault((e['code'], e['repeat'], e['date']), set()).add(e['view'])
pairs = sum(1 for v in groups.values() if v == {'MAK', 'ANG'})
check('§2.2 senkron MAK+ANG çift (pair_finder kuralı)', 348, pairs)
check('§2.3 alım başarı oranı (%)', 48.3, round(100 * pairs / 720, 1), tol=0.05)
check('§2.2/2.3 3B yeniden kurulan yörünge', 293, len(r3))
check('§2.3 yeniden kurma oranı (%)', 84.2, round(100 * len(r3) / pairs, 1), tol=0.05)
check('§2.3 ≥1 3B yörüngeli benzersiz parçacık', 161,
      int(r3.groupby(['category', 'code']).ngroups))
check('§2.2 duvar oranı Deq,max/Dcol', 0.031, round(float(deq.max()) / 300, 3), tol=0.0005)

# §3.1 — 3D analiz setinin (161 benzersiz parçacık) istatistikleri
u3 = r3.groupby(['category', 'code']).first()
d161 = u3['d_eq_cm'] * 10
check('§3.1 Deq ortalama (mm) [161 set]', 4.62, round(float(d161.mean()), 2), tol=0.005)
check('§3.1 Deq std (mm) [161 set]', 2.01, round(float(d161.std(ddof=1)), 2), tol=0.005)
check('§3.1 yoğunluk min (kg/m³) [161]', 1007, round(float(u3['density_kg_m3'].min())))
check('§3.1 yoğunluk max (kg/m³) [161]', 1496, round(float(u3['density_kg_m3'].max())))
check('§3.1 yoğunluk ort (kg/m³) [161]', 1180, round(float(u3['density_kg_m3'].mean())))
check('§3.1 yoğunluk std (kg/m³) [161]', 111, round(float(u3['density_kg_m3'].std(ddof=1))))

# §3.3–3.4 / Tablo 2 — şekil istatistikleri (161 benzersiz parçacık; Tablo 2 tanımı)
mcols = {'w': 'settling_velocity_cm_s', 'V': 'horizontal_drift_velocity_cm_s',
         'phi': 'tortuosity_pct', 'dstar': 'drift_normalized'}
uu = r3.groupby(['category', 'code']).agg(
    {**{v: 'mean' for v in mcols.values()}, 'shape_name': 'first'}).reset_index()
def ss(shape, col):
    g = uu[uu['shape_name'] == shape][mcols[col]]
    return round(float(g.mean()), 2), round(float(g.std(ddof=1)), 2)
check('§3.3 silindir w ort (Tablo 2)', 11.32, ss('Cylinder', 'w')[0], tol=0.005)
check('§3.3 silindir w std', 3.92, ss('Cylinder', 'w')[1], tol=0.005)
check('§3.3 EC w ort', 5.80, ss('Elliptic Cylinder', 'w')[0], tol=0.005)
check('§3.3 EC w std', 0.69, ss('Elliptic Cylinder', 'w')[1], tol=0.005)
check('§3.3 tüm-şekil V ort', 3.09, round(float(uu[mcols['V']].mean()), 2), tol=0.005)
check('§3.3 V/w oranı (%33)', 33, round(100 * uu[mcols['V']].mean() / uu[mcols['w']].mean()), tol=0.5)
check('§3.3 silindir V ort', 3.54, ss('Cylinder', 'V')[0], tol=0.005)
check('§3.3 wedge V ort (en düşük)', 2.29, ss('Wedge Shape Prism', 'V')[0], tol=0.005)
check('özet EC φ ort', 23.5, round(float(uu[uu.shape_name == 'Elliptic Cylinder'][mcols['phi']].mean()), 1), tol=0.05)
check('özet silindir φ ort', 7.5, round(float(uu[uu.shape_name == 'Cylinder'][mcols['phi']].mean()), 1), tol=0.05)
vw = r3['horizontal_drift_velocity_cm_s'] / r3['settling_velocity_cm_s']
check('§3.3 V/w min', 0.13, round(float(vw.min()), 2), tol=0.005)
check('§3.3 V/w max', 1.53, round(float(vw.max()), 2), tol=0.005)
check('§3.3 V/w p95', 0.50, round(float(vw.quantile(0.95)), 2), tol=0.005)
from scipy import stats as sstats
r293, p293 = sstats.pearsonr(r3[mcols['phi']], r3[mcols['dstar']])
r161, p161 = sstats.pearsonr(uu[mcols['phi']], uu[mcols['dstar']])
check('§3.4 φ–δ* r (293 deney)', -0.25, round(float(r293), 2), tol=0.005)
check('§3.4 φ–δ* r (161 parçacık)', -0.21, round(float(r161), 2), tol=0.005)
check('§3.4 φ–δ* p (161)', 0.007, round(float(p161), 3), tol=0.0005)
check('Tablo 4 3B parçacık sayısı', 161, int(uu.shape[0]))
check('§3.8 EC adedi (ML seti)', 16, int(pa['shape_name'].str.contains('Elliptic').sum()))
check('Fig2/Tablo1 EC Deq (mm)', 7.89, round(float(10 * uu.merge(
    r3.groupby(['category', 'code'])['d_eq_cm'].first().reset_index(),
    on=['category', 'code'])[uu.merge(
    r3.groupby(['category', 'code'])['d_eq_cm'].first().reset_index(),
    on=['category', 'code']).shape_name == 'Elliptic Cylinder']['d_eq_cm'].mean()), 2), tol=0.005)

zt = r3['z_travel_cm']
rows.append(('§2.4 Δz (cm)', '28.5 (min 28.2)',
             f'medyan {zt.median():.1f}, min {zt.min():.2f}, %{100*(zt > 28.4).mean():.0f}\'i 28.5',
             'OK' if zt.median() > 28.4 and zt.min() > 28.0 else 'FARK'))

# ------------------------------------------- §2.3 izleme kodu + tekrarlılık
trk = open(os.path.join(REPO, 'trackers', 'auto_particle_tracker_v3.py')).read()
code_checks = {
    'CLAHE kontrast': 'createCLAHE' in trk,
    'medyan arka plan': 'np.median' in trk,
    'morfolojik açma/kapama': 'MORPH_OPEN' in trk and 'MORPH_CLOSE' in trk,
    'görüntü momenti': 'cv2.moments' in trk,
    '50 px arama yarıçapı': re.search(r'SEARCH_RADIUS\s*=\s*50', trk) is not None,
    '50 fps': re.search(r'fps\s*=\s*50', trk) is not None,
}
for k, ok in code_checks.items():
    rows.append((f'§2.3 izleme kodu: {k}', 'kodda var', 'var' if ok else 'YOK',
                 'OK' if ok else 'FARK'))

check('§2.3 kullanılabilir hız ölçümü', 879, len(v2))
check('§2.3 879 ölçümün geldiği parçacık', 240, int(v2.groupby(['category', 'code']).ngroups))
check('§2.3 parçacık başına en çok kayıt (3 tekrar × 2 kamera)', 6,
      int(v2.groupby(['category', 'code']).size().max()))

# Tekrarlılık: otomatik izleyicinin her koşusunun kendi parçacık
# ortalamasından sapması (epe_analysis_all.csv, 925 koşu). cm/s değerleri
# ×1.577 piksel-kalibrasyon düzeltmesiyle rapor edilir; yüzdeler ölçekten
# bağımsızdır.
CAL = 1.577
epe = pd.read_csv(os.path.join(REPO, 'epe_analysis', 'epe_analysis_all.csv'))
dev = epe['velocity_error_cms'] * CAL
rel = epe['velocity_error_pct']
check('§2.3 izleyici koşu sayısı', 925, len(epe))
check('§2.3 tekrar sapması ort. (cm/s)', 1.10, round(float(dev.mean()), 2), tol=0.005)
check('§2.3 tekrar sapması medyan (cm/s)', 0.56, round(float(dev.median()), 2), tol=0.005)
check('§2.3 göreli sapma ort. (%)', 13.7, round(float(rel.mean()), 1), tol=0.05)
check('§2.3 göreli sapma medyan (%)', 7.3, round(float(rel.median()), 1), tol=0.05)

# ---------------------------------------------------------------- §2.5 ML
check('§2.5 özellik sayısı', 9, len(params['feature_columns']))
check('§2.5 RF ağaç sayısı', 100, params['rf_params']['n_estimators'])
check('§2.5 RF max derinlik', 10, params['rf_params']['max_depth'])
check('§2.5 RF min yaprak', 4, params['rf_params']['min_samples_leaf'])
check('§2.5 NN gizli katman', '[128]', str(params['nn_params']['hidden_layer_sizes']))
check('§2.5 NN α (L2)', 0.01, params['nn_params']['alpha'])
check('§2.5 NN max iterasyon', 2000, params['nn_params']['max_iter'])
check('§2.5 topluluk ağırlığı RF/NN', '0.7/0.3',
      f"{params['ensemble_weights']['rf_weight']}/{params['ensemble_weights']['nn_weight']}")

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

# Özellikler particle_avg'den, hedef (w_corr) düzeltilmiş özetten;
# satır sırası eğitimdekiyle aynı olsun diye cps sırası korunur
feat = pa.rename(columns={'vol_surface_ratio': 'vol_surf_ratio'})
if 'vol_surf_ratio' not in feat.columns:
    feat['vol_surf_ratio'] = feat['volume'] / feat['surface_area']
ml = cps[['category', 'code', 'w_corr']].merge(feat, on=['category', 'code'])
assert len(ml) == 240, len(ml)
X = ml[params['feature_columns']].values
y = ml['w_corr'].values
kf = KFold(n_splits=5, shuffle=True, random_state=42)
r2s, fold_rmse = [], []
for tr, te in kf.split(X):
    rf = RandomForestRegressor(**params['rf_params']).fit(X[tr], y[tr])
    sc = StandardScaler().fit(X[tr])
    nn = MLPRegressor(hidden_layer_sizes=tuple(params['nn_params']['hidden_layer_sizes']),
                      alpha=params['nn_params']['alpha'],
                      random_state=params['nn_params']['random_state'],
                      max_iter=params['nn_params']['max_iter'],
                      early_stopping=params['nn_params']['early_stopping'],
                      ).fit(sc.transform(X[tr]), y[tr])
    p = 0.7 * rf.predict(X[te]) + 0.3 * nn.predict(sc.transform(X[te]))
    r2s.append(r2_score(y[te], p))
    fold_rmse.append(float(np.sqrt(mean_squared_error(y[te], p))))
cv_r2, cv_std = float(np.mean(r2s)), float(np.std(r2s))
rmse = float(np.mean(fold_rmse))   # kat-başına RMSE ortalaması (eğitimdeki tanım)
check('§2.5/3.8 CV R² (5-kat)', 0.859, round(cv_r2, 3), tol=0.002)
check('§2.5/3.8 CV R² std', 0.033, round(cv_std, 3), tol=0.002)
check('§3.8 RMSE (cm/s)', 1.51, round(rmse, 2), tol=0.01)

# XGBoost / LightGBM taban çizgileri — düzeltilmiş hedefle, aynı katlarla.
# (Deney6 dosyasındaki 0.81/0.83/0.82 değerleri ESKİ velocity_mean hedefine
# aittir ve makalede artık kullanılmamaktadır.)
try:
    from xgboost import XGBRegressor
    r2d = np.mean([r2_score(y[te], XGBRegressor(random_state=42, verbosity=0)
                            .fit(X[tr], y[tr]).predict(X[te])) for tr, te in kf.split(X)])
    check('§2.5 XGBoost varsayılan CV R²', 0.77, round(float(r2d), 2), tol=0.005)
    grid = [(100, 3, 0.1), (100, 5, 0.1), (100, 7, 0.1),
            (200, 5, 0.05), (200, 5, 0.1), (50, 5, 0.2)]
    best = max(np.mean([r2_score(y[te], XGBRegressor(n_estimators=n, max_depth=d,
                        learning_rate=lr, random_state=42, verbosity=0)
                        .fit(X[tr], y[tr]).predict(X[te])) for tr, te in kf.split(X)])
               for n, d, lr in grid)
    check('§2.5 XGBoost ayarlı CV R² (Deney6 ızgarası)', 0.82, round(float(best), 2), tol=0.005)
except ImportError:
    rows.append(('§2.5 XGBoost CV R²', '0.77/0.82', 'kütüphane yok', 'FARK'))
try:
    from lightgbm import LGBMRegressor
    r2l = np.mean([r2_score(y[te], LGBMRegressor(random_state=42, verbose=-1)
                            .fit(X[tr], y[tr]).predict(X[te])) for tr, te in kf.split(X)])
    check('§2.5 LightGBM varsayılan CV R²', 0.80, round(float(r2l), 2), tol=0.005)
except ImportError:
    rows.append(('§2.5 LightGBM CV R²', 0.80, 'kütüphane yok', 'FARK'))

# §2.3 — parallaks hata bütçesi (sürüklenme istatistikleri)
dr = r3['drift_cm']
check('§2.3 sürüklenme medyanı (cm)', 1.2, round(float(dr.median()), 1), tol=0.05)
check('§2.3 sürüklenme p95 (cm)', 5.9, round(float(dr.quantile(0.95)), 1), tol=0.05)
check('§2.3 ölçek hatası p95 (%, d=150cm)', 3.9,
      round(100 * float(dr.quantile(0.95)) / 150, 1), tol=0.05)

# §3.3 — Kruskal–Wallis şekil testleri + §3.7 küre doğrulaması
from scipy import stats as sstats2
kw_expect = {'settling_velocity_cm_s': ('w', 54.3, 1e-9),
             'drift_normalized': ('δ*', None, 1e-6),
             'tortuosity_pct': ('φ', None, 1e-5),
             'drift_gradient': ('ε', None, 1e-3),
             'horizontal_drift_velocity_cm_s': ('V', None, 6.1e-3)}
uu2 = r3.groupby(['category', 'code']).agg(
    {**{c: 'mean' for c in kw_expect}, 'shape_name': 'first'}).reset_index()
shp6 = sorted(uu2['shape_name'].unique())
for col, (lbl, H_m, p_ceil) in kw_expect.items():
    H, p = sstats2.kruskal(*[uu2[uu2.shape_name == s6][col].values for s6 in shp6])
    if H_m: check(f'§3.3 KW {lbl} H', H_m, round(float(H), 1), tol=0.05)
    rows.append((f'§3.3 KW {lbl} p < esik', f'p<{p_ceil:g}', f'{p:.1e}',
                 'OK' if p < p_ceil * 1.01 else 'FARK'))
sphv = cps[cps['shape_name'].str.strip() == 'Sphere'].copy()
rho_w, nu_w, g_ = 998.2, 1.0e-6, 9.81
def w_th(d_m, rho_p):
    w = 0.1
    for _ in range(200):
        Re_ = max(w * d_m / nu_w, 1e-9)
        CDv = 24 / Re_ * (1 + 0.15 * Re_ ** 0.687) + 0.42 / (1 + 42500 / Re_ ** 1.16)
        wn = np.sqrt(4 * g_ * d_m * (rho_p - rho_w) / (3 * rho_w * CDv))
        if abs(wn - w) < 1e-10: break
        w = 0.5 * w + 0.5 * wn
    return w
ratios = sphv['w_corr'] / [100 * w_th(r_.a / 1000, r_.density) for r_ in sphv.itertuples()]
check('§3.7 küre oran medyanı (Clift–Gauvin)', 1.04, round(float(ratios.median()), 2), tol=0.005)
check('§3.7 küre oran min', 0.71, round(float(ratios.min()), 2), tol=0.005)
check('§3.7 küre oran max', 1.50, round(float(ratios.max()), 2), tol=0.005)

# §3.6 — w/V aralığı ve güç-yasası yokluğu (Fig 7)
wv = r3['settling_velocity_cm_s'] / r3['horizontal_drift_velocity_cm_s']
check('§3.6 w/V min', 0.65, round(float(wv.min()), 2), tol=0.005)
check('§3.6 w/V max', 7.5, round(float(wv.max()), 1), tol=0.05)
mvalid = (wv > 0) & (r3['drift_normalized'] > 0)
lb, la = np.polyfit(np.log(wv[mvalid]), np.log(r3['drift_normalized'][mvalid]), 1), None
pred = lb[0] * np.log(wv[mvalid]) + lb[1]
ly = np.log(r3['drift_normalized'][mvalid])
r2_pl = 1 - ((ly - pred) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()
check('§3.6 δ*–w/V üstel (+0.4)', 0.4, round(float(lb[0]), 1), tol=0.05)
check('§3.6 δ*–w/V R² ≤ 0.02', True, bool(r2_pl <= 0.02))

# §3.8 Göğüş şekil faktörü — gogus_reconciled.csv (240 parçacık) + 10-özellik ML
gr = pd.read_csv(os.path.join(REPO, 'epe_analysis', 'gogus_reconciled.csv'))
psi_col = [c for c in gr.columns if c.lower() == 'psi'][0]
gr = gr.rename(columns={psi_col: 'psi'})
check('§3.8 Ψ hesaplanan parçacık', 240, len(gr))
psi_theory = {'Cylinder': 3.6, 'Cube': 2.83, 'Half Cylinder': 3.6,
              'Wedge Shape Prism': 9.51, 'Elliptic Cylinder': 3.6, 'Sphere': 1.91}
expect = {'Cylinder': (1.36, 44), 'Cube': (1.18, 46), 'Half Cylinder': (0.86, 15),
          'Wedge Shape Prism': (1.78, 73), 'Elliptic Cylinder': (1.51, 21), 'Sphere': (1.00, 0)}
for shp, (ratio_m, cv_m) in expect.items():
    sser = gr[gr['shape_name'] == shp]['psi']
    check(f'§3.8 Ψ oran {shp}', ratio_m, round(float(sser.mean() / psi_theory[shp]), 2), tol=0.005)
    check(f'§3.8 Ψ CV% {shp}', cv_m,
          round(100 * float(sser.std(ddof=1)) / max(float(sser.mean()), 1e-9)), tol=0.5)
ml10 = ml.merge(gr[['category', 'code', 'psi']], on=['category', 'code'])
X10 = ml10[params['feature_columns'] + ['psi']].values
y10 = ml10['w_corr'].values
r2s10, imps10 = [], []
for tr, te in kf.split(X10):
    rf = RandomForestRegressor(**params['rf_params']).fit(X10[tr], y10[tr])
    sc = StandardScaler().fit(X10[tr])
    nn = MLPRegressor(hidden_layer_sizes=(128,), alpha=0.01, random_state=42,
                      max_iter=2000, early_stopping=True).fit(sc.transform(X10[tr]), y10[tr])
    r2s10.append(r2_score(y10[te], 0.7 * rf.predict(X10[te]) + 0.3 * nn.predict(sc.transform(X10[te]))))
    imps10.append(rf.feature_importances_)
imp10 = np.mean(imps10, axis=0)
check('§3.8 10-özellik (9+Ψ) CV R²', 0.863, round(float(np.mean(r2s10)), 3), tol=0.002)
check('§3.8 Ψ önem sırası (RF)', 1, int(np.argsort(-imp10).tolist().index(len(params['feature_columns'])) + 1))
check('§3.8 Ψ önemi', 0.18, round(float(imp10[-1]), 2), tol=0.005)
check('§3.8 shape_enc önemi (Ψ varken)', 0.01,
      round(float(imp10[params['feature_columns'].index('shape_enc')]), 2), tol=0.005)

# ------------------------------------------------------------------ rapor
w1 = max(len(r[0]) for r in rows)
print(f'results_3d kaynağı: {r3_src}\n')
print(f'{"İDDİA":<{w1}} | {"MAKALE":>14} | {"HESAP":>34} | DURUM')
print('-' * (w1 + 60))
for c, m, h, s in rows:
    print(f'{c:<{w1}} | {str(m):>14} | {str(h):>34} | {s}')
n_ok = sum(1 for r in rows if r[3] == 'OK')
print(f'\nÖZET: {n_ok}/{len(rows)} OK')

print("""
Betikten üretilemeyen protokol sabitleri (kaynak: TÜBİTAK 222M205 sonuç
raporu + Oktamış (2026) yüksek lisans tezi + video meta verisi):
  kolon 2.5 m × 30 cm iç çap (30 cm ayrıca 2188 deney X-uç-noktası analiziyle
  doğrulandı), 28.5 cm ölçüm kesiti, şebeke suyu + 24 sa dinlendirme,
  20 ± 2 °C, Imaging Source polarize lensli kameralar, IC Capture,
  1224 × 1024 çözünürlük (video moov atomundan doğrulandı), kazanç 26–27 dB,
  poz 1/100 s, 1 saat suda bekletme, vakum cımbızı ile 3–4 cm derinlikten
  salım, 200 PMMA yönelim ön çalışması, ATR-FTIR (ODTÜ Merkez Lab),
  Raise3D-N2 yazıcı, Zeiss Surfcom 130 profilometre.
""")
sys.exit(0 if n_ok == len(rows) else 1)
