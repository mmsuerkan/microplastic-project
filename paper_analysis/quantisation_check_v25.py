#!/usr/bin/env python3
"""Is the 6-17 Hz excess in the horizontal position spectrum produced by integer-pixel quantisation?
For every view record: low-pass the measured X (pixels) below the SG -3 dB frequency (zero-phase Butterworth, 6 Hz) to get a
smooth path, re-quantise it to integer pixels (round), and compare the f^2-weighted power in 6-17 Hz with that of the
measured X. Ratio ~1 -> quantisation of a smooth path reproduces the band; ratio << 1 -> the band is not quantisation."""
import os, sys, numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, periodogram, detrend
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import horizontal_noise_check_v10 as h
base = os.path.join(h.ROOT, 'processed_results')
ref = pd.read_csv(os.path.join(HERE, 'results_3d_snapshot.csv')); ref['key'] = ref.category + '|' + ref.code + '|' + ref.repeat + '|' + ref.date.astype(str)
keys = set(ref.key); shape = dict(zip(ref.key, ref.shape_name))
b, a = butter(4, 6.0, fs=50.0)
rows = []
for pair in h.find_paired_experiments(os.path.join(base, 'experiments.json')):
    key = f"{pair['MAK']['category']}|{pair['code']}|{pair['repeat']}|{pair['date']}"
    if key not in keys: continue
    for v in ('MAK', 'ANG'):
        X = pd.read_csv(os.path.join(base, pair[v]['path'], 'auto_tracking_results.csv')).X.values.astype(float)
        if len(X) < 40: continue
        xs = filtfilt(b, a, X); xq = np.round(xs)
        def band(x):
            f, P = periodogram(detrend(x), fs=50.0, window='hann', nfft=1024); m = (f >= 6) & (f <= 17)
            return (P[m] * f[m] ** 2).sum()
        rows.append(dict(key=key, shape=shape[key], view=v, zero_steps=np.mean(np.diff(X) == 0), ratio=band(xq) / band(X),
                         smooth_only=band(xs) / band(X)))
D = pd.DataFrame(rows); D.to_csv(os.path.join(HERE, 'quantisation_check_v25.csv'), index=False)
q = lambda s: f'{s.median():.2f} [{s.quantile(.25):.2f}-{s.quantile(.75):.2f}]'
txt = '\n'.join([f'records {len(D)}', 'frames with zero horizontal pixel step: ' + q(D.zero_steps),
                 '6-17 Hz velocity-weighted power, re-quantised smooth path / measured: ' + q(D.ratio),
                 '  (smooth path without quantisation / measured: ' + q(D.smooth_only) + ')',
                 D.groupby('shape')[['zero_steps', 'ratio']].median().round(2).to_string()])
print(txt); open(os.path.join(HERE, 'quantisation_check_v25.txt'), 'w').write(txt + '\n')
