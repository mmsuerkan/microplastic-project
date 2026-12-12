#!/usr/bin/env python3
"""Old -> new comparison of the v30 chain outputs (2026-12-12).

Usage: python compare_runs.py <baseline_dir> <variant_dir> [<variant_dir> ...] > out.md
Prints, for every numeric-text output of the chain, the lines whose numbers changed (baseline line, then each
variant's line). Lines are matched by their label (the text before the first number)."""
import os
import re
import sys

FILES = ['stats3d_v30.txt', 'rerun_ml_v30.txt', 'rerun_ml2_v30.txt', 'assigned_sensitivity_v30.txt',
         'paired_cv_v30.txt', 'permutation_importance_v30.txt', 'drag_icc_numbers_v30.txt',
         'smoothed_numbers_v11.txt', 'si_smoothing_numbers_v29.txt', 'spectral_numbers_v29.txt', 'density_v30.txt']
NUM = re.compile(r'[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?')


def lines(path):
    if not os.path.exists(path):
        return []
    txt = open(path, encoding='utf-8', errors='replace').read().replace('\r', '').replace('�', '±')
    return txt.splitlines()


def keyed(ls):
    out, sec, seen = {}, '', {}
    for l in ls:
        if l.startswith('#') or l.startswith('=='):
            sec = l.strip()
            continue
        m = NUM.search(l)
        label = (l[:m.start()] if m else l).strip()
        k = (sec, label)
        seen[k] = seen.get(k, 0) + 1
        out[(sec, label, seen[k])] = l.rstrip()
    return out


def main():
    base, variants = sys.argv[1], sys.argv[2:]
    names = [os.path.basename(v.rstrip('/\\')) for v in variants]
    for f in FILES:
        b = keyed(lines(os.path.join(base, f)))
        vs = [keyed(lines(os.path.join(v, f))) for v in variants]
        rows = []
        for k, l in b.items():
            alts = [v.get(k) for v in vs]
            if any(a != l for a in alts):
                rows.append((k, l, alts))
        if not rows:
            continue
        print(f'\n## {f}\n')
        sec = None
        for (s, _, _), l, alts in rows:
            if s != sec:
                print(f'\n**{s or "(top)"}**\n')
                sec = s
            print('```')
            print(f'{"v30":>11} | {l.strip()}')
            for n, a in zip(names, alts):
                print(f'{n[-11:]:>11} | {(a or "(line missing)").strip()}')
            print('```')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
