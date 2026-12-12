#!/usr/bin/env python3
"""v29: the manuscript ensemble over 10 random 5-fold partitions (seeds 0-9) plus the manuscript seed 42.
Reports the fold-mean R2 (the statistic quoted in Section 3.7 / Table 3) and the pooled OOF R2 per partition.
Output: repeated_cv_ensemble_v29.txt"""
import os, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_validation_v10 as mv
t = pd.read_csv(os.path.join(HERE, 'ml_features_v28.csv'))
s = pd.read_csv(os.path.join(HERE, 'corrected_particle_summary.csv'))[['category', 'code', 'w_corr']]
fx = pd.read_csv(os.path.join(HERE, 'corrected_density_v29.csv'))[['category', 'code', 'density_fixed']]
d = t.merge(s, on=['category', 'code']).merge(fx, on=['category', 'code']); d['density'] = d.density_fixed
y = d.w_corr.values; out = []
P = lambda x: (print(x), out.append(x))
fm, po = [], []
for seed in list(range(10)) + [42]:
    oof, r = mv.cv(d, KFold(5, shuffle=True, random_state=seed))
    P(f'seed {seed:2d}: fold-mean R2 {r.mean():.3f} ± {r.std():.3f} | pooled OOF R2 {r2_score(y, oof):.3f} | within 20% {np.mean(np.abs(oof-y)/y<=.2)*100:.0f}%')
    if seed != 42: fm.append(r.mean()); po.append(r2_score(y, oof))
P(f'seeds 0-9: fold-mean R2 {np.mean(fm):.3f} (range {min(fm):.3f}-{max(fm):.3f}, SD {np.std(fm, ddof=1):.3f}); pooled {np.mean(po):.3f} (range {min(po):.3f}-{max(po):.3f})')
open(os.path.join(HERE, 'repeated_cv_ensemble_v29.txt'), 'w').write('\n'.join(out) + '\n')
