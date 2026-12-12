#!/usr/bin/env python3
"""Per-trajectory old -> new table for the authors (2026-12-12).

Usage: python trajectory_table.py <baseline_dir> <per_track_dir> <fixed_dir> <repo_root> <out.csv>
One row per (category, code, repeat, date) present in any run, with the v30 metrics and each variant's
metrics (results_3d_snapshot_v30.csv of every run), the video-QC status, the reason a row left or entered,
and the vertical span of each camera's track relative to its setup reference."""
import os
import sys
import json

import pandas as pd

K = ['category', 'code', 'repeat', 'date']
M = {'settling_velocity_cm_s': 'w', 'horizontal_drift_velocity_cm_s': 'V', 'tortuosity_pct': 'phi',
     'drift_normalized': 'dstar', 'reynolds_number': 'Re'}


def snap(d):
    s = pd.read_csv(os.path.join(d, 'results_3d_snapshot_v30.csv'), dtype={'date': str})
    return s[K + ['shape_name'] + list(M)].rename(columns=M)


def main():
    base, pt, fx, repo, out = sys.argv[1:6]
    runs = {'v30': snap(base), 'pairfix': snap(pt), 'fixed': snap(fx)}
    t = None
    for n, s in runs.items():
        s = s.rename(columns={c: f'{c}_{n}' for c in M.values()}).assign(**{f'in_{n}': True})
        t = s if t is None else t.merge(s, on=K + ['shape_name'], how='outer')
    for n in runs:
        t[f'in_{n}'] = t[f'in_{n}'].astype('boolean').fillna(False).astype(bool)

    qc = os.path.join(repo, 'verification', 'trajectory_qc')
    st = pd.read_csv(os.path.join(qc, '3d_status.csv'), dtype={'date': str})
    t = t.merge(st.drop(columns='shape_name').rename(columns={'status': 'qc_v30'}), on=K, how='left')
    selftest = pd.read_csv(os.path.join(qc, 'self3d.csv'))
    extra = os.path.join(qc, 'self3d_new.csv')
    if os.path.exists(extra):
        selftest = pd.concat([selftest, pd.read_csv(extra)])
    g = selftest.drop_duplicates('path').set_index('path').good3px
    ex = pd.read_csv(os.path.join(qc, 'excluded_tracks.csv')).set_index('path').reason
    sp = pd.read_csv(os.path.join(repo, 'analysis_3d', 'track_spans.csv'), dtype={'date': str}).set_index('path').rel_span
    fb = pd.read_csv(os.path.join(repo, 'analysis_3d', 'scale_reference.csv'), dtype={'date': str})
    fb = {(d, v): f for d, v, f in zip(fb.date, fb.view, fb.fallback)}

    for v in ('MAK', 'ANG'):
        p = 'success/' + t.date + f'/{v}/' + t.repeat + '/' + t.category + '/' + t.code
        t[f'selftest_{v}'] = p.map(g)
        t[f'excluded_{v}'] = p.map(ex)
        t[f'rel_span_{v}'] = p.map(sp).round(3)
        t[f'scale_fallback_{v}'] = [fb.get((d, v)) for d in t.date]
    t['unverified'] = (t[['selftest_MAK', 'selftest_ANG']].min(axis=1) < 0.3)
    t['frame_rate_issue_01_11_23'] = t.date == '01.11.23'
    t['short_track'] = (t[['rel_span_MAK', 'rel_span_ANG']].min(axis=1) < 0.9)
    t['long_track'] = (t[['rel_span_MAK', 'rel_span_ANG']].max(axis=1) > 1.1)

    def note(r):
        if r.in_v30 and not r.in_pairfix:
            why = r.excluded_MAK if isinstance(r.excluded_MAK, str) else r.excluded_ANG
            if isinstance(why, str):
                return f'removed: {why}'
            return 'removed: resin 6/9 mm mix-up (re-paired under the correct category)' if r.qc_v30 == 'CHIMERA' else 'removed'
        if r.in_pairfix and not r.in_v30:
            return 'added: correct same-category pair (was hidden by the 6/9 mm key collision)'
        if r.in_fixed and not r.in_pairfix:
            return 'added in fixed-scale run only (per-track reconstruction failed numerically)'
        if r.qc_v30 == 'CHIMERA':
            return 're-paired: was MAK/ANG from different resin sizes'
        return ''
    t['note'] = t.apply(note, axis=1)
    t = t.sort_values(K).reset_index(drop=True)
    t.to_csv(out, index=False)
    print(t.note.value_counts().to_string())


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
