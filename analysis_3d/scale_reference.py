"""
Fixed pixel-to-cm scale per camera setup (date + view) for the 3D pipeline.

Why (2026-12): reconstruct_3d used to calibrate every track from its own vertical
pixel span (span = 28.5 cm). When the tracker loses the particle early or picks it
up late, the span is too short, the scale too large and w, V, delta are inflated
(e.g. C-5 FIRST 11.01.2025: 26.8 cm/s against 18.3 cm/s for the other release).

Reference (not circular): the videos are trimmed line-to-line on the 28.5-cm
marks, so a track whose duration (n_frames / fps) equals the video duration
(`sure` in verification/corrected_velocities_per_experiment.csv, within ±3 %)
covers the whole marked section. For each (date, view) the reference span is
the median span of those full-coverage tracks, and y_top the median first-row Y.
Setups with fewer than MIN_FULL such tracks fall back to the median span of all
their tracks (flag `fallback`).

Output: analysis_3d/scale_reference.csv  (date, view, n_full, span_ref_px,
y_top_px, cm_per_px, fallback).
"""
import os
import sys
import json

import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
REF_CSV = os.path.join(_THIS_DIR, 'scale_reference.csv')
COLUMN_CM = 28.5
FPS = 50
COVERAGE = (0.97, 1.03)
MIN_FULL = 3


def track_spans(base_dir=None, json_path=None):
    """One row per successful MAK/ANG experiment: Y min/max/span, frame count, video duration."""
    base_dir = base_dir or os.path.join(_PROJECT_ROOT, 'processed_results')
    json_path = json_path or os.path.join(base_dir, 'experiments.json')
    with open(json_path, encoding='utf-8') as f:
        exps = json.load(f)['experiments']
    rows = []
    for e in exps:
        if e['status'] != 'success' or e['view'] not in ('MAK', 'ANG'):
            continue
        p = os.path.join(base_dir, e['path'], 'auto_tracking_results.csv')
        if not os.path.exists(p):
            continue
        y = pd.read_csv(p, usecols=['Y'])['Y']
        rows.append(dict(path=e['path'], category=e['category'], code=e['code'], repeat=e['repeat'],
                         date=e['date'], view=e['view'], y_first=float(y.iloc[0]), y_min=float(y.min()),
                         y_max=float(y.max()), span=float(y.max() - y.min()), n=len(y)))
    s = pd.DataFrame(rows)
    dur = pd.read_csv(os.path.join(_PROJECT_ROOT, 'verification', 'corrected_velocities_per_experiment.csv'))
    dur = dur[['category', 'code', 'date', 'view', 'repeat', 'sure']].drop_duplicates(
        ['category', 'code', 'date', 'view', 'repeat'])
    s = s.merge(dur, on=['category', 'code', 'date', 'view', 'repeat'], how='left')
    s['coverage'] = s.n / FPS / s.sure
    return s


def build_reference(spans=None):
    s = track_spans() if spans is None else spans
    full = s[s.coverage.between(*COVERAGE)]
    out = []
    for (date, view), g in s.groupby(['date', 'view']):
        f = full[(full.date == date) & (full.view == view)]
        fb = len(f) < MIN_FULL
        src = g if fb else f
        span = float(src.span.median())
        out.append(dict(date=date, view=view, n_full=len(f), span_ref_px=span,
                        y_top_px=float(src.y_min.median()), cm_per_px=COLUMN_CM / span, fallback=fb))
    return pd.DataFrame(out)


_cache = None


def load_reference():
    """{(date, view): row dict} from scale_reference.csv (build it first with `python scale_reference.py`)."""
    global _cache
    if _cache is None:
        r = pd.read_csv(REF_CSV, dtype={'date': str})
        _cache = {(d, v): row for (d, v), row in zip(zip(r.date, r.view), r.to_dict('records'))}
    return _cache


if __name__ == '__main__':
    s = track_spans()
    ref = build_reference(s)
    ref.to_csv(REF_CSV, index=False)
    s = s.merge(ref[['date', 'view', 'span_ref_px']], on=['date', 'view'])
    s['rel_span'] = s.span / s.span_ref_px
    s.to_csv(os.path.join(_THIS_DIR, 'track_spans.csv'), index=False)
    print(ref.round(3).to_string(index=False))
    print(f'{len(s)} tracks; full-coverage {int(s.coverage.between(*COVERAGE).sum())}; '
          f'rel_span < 0.9: {int((s.rel_span < 0.9).sum())}; > 1.1: {int((s.rel_span > 1.1).sum())}')
