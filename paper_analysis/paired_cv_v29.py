#!/usr/bin/env python3
"""v29: paired comparison of the manuscript ensemble (0.7 RF + 0.3 MLP) with nested-tuned XGBoost and LightGBM.
Same 240 particles, nine features and v29 densities as ml_v29.py. Every model sees exactly the same folds.
  A. repeated random CV: 10 repeats x KFold(5), seeds 0..9 -> 50 paired fold differences.
     Inference: Nadeau & Bengio (2003) corrected resampled t-test (variance x (1/J + n_te/n_tr)), because
     fold scores from overlapping training sets are not independent; the naive t-test is reported for contrast.
  B. leave-one-batch-out (category x shape), pooled OOF R2 / MAPE per model.
Boosting is tuned inside each outer training set (RandomizedSearchCV, 20 draws, inner KFold(3)) - the same
search space as rerun_ml2_v27.py. Output: paired_cv_v29.txt"""
import os, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, LeaveOneGroupOut, RandomizedSearchCV
from sklearn.metrics import r2_score
import xgboost as xgb, lightgbm as lgb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv

t = pd.read_csv(os.path.join(HERE, 'ml_features_v28.csv'))
s = pd.read_csv(os.path.join(HERE, 'corrected_particle_summary.csv'))[['category', 'code', 'w_corr']]
fx = pd.read_csv(os.path.join(HERE, 'corrected_density_v29.csv'))[['category', 'code', 'density_fixed']]
d = t.merge(s, on=['category', 'code']).merge(fx, on=['category', 'code'])
d['density'] = d.density_fixed; assert len(d) == 240
X, y = d[mv.FEATS].values, d.w_corr.values
batch = (d.category + '|' + d.shape_name).values

SPACES = {
    'XGBoost': (lambda: xgb.XGBRegressor(random_state=42, verbosity=0, n_jobs=1),
                {'n_estimators': [100, 200, 400], 'max_depth': [2, 3, 4, 6], 'learning_rate': [0.03, 0.05, 0.1, 0.2],
                 'subsample': [0.7, 0.85, 1.0], 'min_child_weight': [1, 3, 5]}),
    'LightGBM': (lambda: lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=1),
                 {'n_estimators': [100, 200, 400], 'num_leaves': [4, 8, 15, 31], 'learning_rate': [0.03, 0.05, 0.1, 0.2],
                  'min_child_samples': [3, 5, 10], 'subsample': [0.7, 0.85, 1.0], 'subsample_freq': [1]}),
}
MODELS = ['Ensemble'] + list(SPACES)


def predict(name, Xtr, ytr, Xte):
    if name == 'Ensemble':
        return mv.fit_predict(Xtr, ytr, Xte)[0]
    make, grid = SPACES[name]
    rs = RandomizedSearchCV(make(), grid, n_iter=20, cv=KFold(3, shuffle=True, random_state=1),
                            scoring='r2', random_state=0, n_jobs=8).fit(Xtr, ytr)
    return rs.predict(Xte)


out = []
P = lambda s: (print(s, flush=True), out.append(s))
mape = lambda p: np.mean(np.abs(p - y) / y) * 100

# ---------------- A. repeated 5-fold
R, K = 10, 5
fold = {m: [] for m in MODELS}; pooled = {m: [] for m in MODELS}
for rep in range(R):
    oof = {m: np.zeros(len(y)) for m in MODELS}
    for tr, te in KFold(K, shuffle=True, random_state=rep).split(X):
        for m in MODELS:
            oof[m][te] = predict(m, X[tr], y[tr], X[te])
            fold[m].append(r2_score(y[te], oof[m][te]))
    for m in MODELS:
        pooled[m].append(r2_score(y, oof[m]))
    P(f'repeat {rep}: ' + ' | '.join(f'{m} pooled {pooled[m][-1]:.3f}' for m in MODELS))

P(f'\n=== A. {R} x {K}-fold, identical folds for every model (n = {len(y)}) ===')
for m in MODELS:
    f = np.array(fold[m])
    P(f'  {m:9s} fold R2 {f.mean():.3f} ± {f.std(ddof=1):.3f} | pooled OOF R2 per repeat {np.mean(pooled[m]):.3f} '
      f'(range {np.min(pooled[m]):.3f}-{np.max(pooled[m]):.3f})')
J = R * K; ratio = (len(y) / K) / (len(y) - len(y) / K)
for m in SPACES:
    diff = np.array(fold[m]) - np.array(fold['Ensemble'])
    mu, sd = diff.mean(), diff.std(ddof=1)
    se_naive = sd / np.sqrt(J); se_nb = sd * np.sqrt(1 / J + ratio)
    tq = stats.t.ppf(0.975, J - 1)
    p_naive = 2 * stats.t.sf(abs(mu / se_naive), J - 1); p_nb = 2 * stats.t.sf(abs(mu / se_nb), J - 1)
    pd_ = np.array(pooled[m]) - np.array(pooled['Ensemble'])
    P(f'  {m} - Ensemble: mean fold diff {mu:+.4f} (SD {sd:.4f}); folds won {np.mean(diff > 0)*100:.0f}% | '
      f'corrected 95% CI [{mu - tq*se_nb:+.4f}, {mu + tq*se_nb:+.4f}], p = {p_nb:.3f} | '
      f'naive CI [{mu - tq*se_naive:+.4f}, {mu + tq*se_naive:+.4f}], p = {p_naive:.4f} | '
      f'pooled diff per repeat {pd_.mean():+.4f}, boosting ahead in {np.sum(pd_ > 0)}/{R} repeats')

# ---------------- B. leave-one-batch-out
P(f'\n=== B. leave-one-batch-out ({len(set(batch))} batches), pooled OOF ===')
for m in MODELS:
    oof = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, batch):
        oof[te] = predict(m, X[tr], y[tr], X[te])
    P(f'  {m:9s} R2 {r2_score(y, oof):.3f} | MAPE {mape(oof):.0f}% | within 20% {np.mean(np.abs(oof-y)/y <= .2)*100:.0f}%')

open(os.path.join(HERE, 'paired_cv_v29.txt'), 'w').write('\n'.join(out) + '\n')
