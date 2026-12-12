"""
MAK + ANG pair finder for 3D reconstruction.

Finds experiments where the same particle (same category, code, repeat, date)
was recorded from both MAK and ANG views successfully.

2026-12: the key now includes the category. RESIN 6 mm and 9 mm particles share
codes (C-5, D-6, ...) and were filmed on the same day, so the old key
(code, repeat, date) overwrote one with the other and paired a 6-mm MAK track
with a 9-mm ANG track. Tracking files listed in
verification/trajectory_qc/excluded_tracks.csv (copies of another experiment's
CSV, or no match with their own video) are skipped.
"""
import sys
import json
import os
import csv
from collections import defaultdict

sys.stdout.reconfigure(encoding='utf-8')


_EXCLUDED_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'verification', 'trajectory_qc', 'excluded_tracks.csv')


def load_excluded(path=_EXCLUDED_CSV):
    """Set of experiment paths ('success/<date>/<view>/<repeat>/<category>/<code>') to skip."""
    if not path or not os.path.exists(path):
        return set()
    with open(path, encoding='utf-8') as f:
        return {r['path'].replace('\\', '/') for r in csv.DictReader(f)}


def find_paired_experiments(json_path, excluded=None):
    """
    Find experiments where the same particle was recorded from both MAK and ANG views.

    Parameters
    ----------
    json_path : str
        Path to experiments.json file.
    excluded : set[str] or None
        Experiment paths to skip. None -> excluded_tracks.csv; pass set() to keep all.

    Returns
    -------
    list[dict]
        List of paired experiments. Each dict has keys:
        category, code, repeat, date, MAK (experiment dict), ANG (experiment dict).
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if excluded is None:
        excluded = load_excluded()

    # Group successful experiments by (category, code, repeat, date)
    groups = defaultdict(dict)
    for exp in data['experiments']:
        if exp['status'] != 'success':
            continue
        if exp['path'].replace('\\', '/') in excluded:
            continue
        key = (exp['category'], exp['code'], exp['repeat'], exp['date'])
        view = exp['view']
        if view in ('MAK', 'ANG'):
            groups[key][view] = exp

    # Find pairs that have both MAK and ANG
    pairs = []
    for (category, code, repeat, date), views in groups.items():
        if 'MAK' in views and 'ANG' in views:
            pairs.append({
                'category': category,
                'code': code,
                'repeat': repeat,
                'date': date,
                'MAK': views['MAK'],
                'ANG': views['ANG'],
            })

    # Sort for deterministic output
    pairs.sort(key=lambda p: (p['code'], p['repeat'], p['date'], p['category']))
    return pairs


if __name__ == '__main__':
    import os

    # Default path relative to project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json_path = os.path.join(project_root, 'processed_results', 'experiments.json')

    pairs = find_paired_experiments(json_path)
    print(f"Toplam MAK+ANG pair sayisi: {len(pairs)}")
    print(f"\nIlk 5 pair:")
    for p in pairs[:5]:
        print(f"  {p['code']} | {p['repeat']} | {p['date']} | "
              f"MAK hiz: {p['MAK']['metrics'].get('Tahmini Hiz', 'N/A')} | "
              f"ANG hiz: {p['ANG']['metrics'].get('Tahmini Hiz', 'N/A')}")
