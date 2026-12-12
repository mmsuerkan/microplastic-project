"""Fixed-scale reconstruction: a track cut short must not inflate the settling velocity (2026-12)."""
import os
import sys
import tempfile
import unittest

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from analysis_3d.reconstruct_3d import reconstruct_trajectory_3d  # noqa: E402

BASE = os.path.join(PROJECT_ROOT, 'processed_results', 'success', '06.11.2024')
MAK = os.path.join(BASE, 'MAK', 'FIRST', 'ABS C', 'C-8', 'auto_tracking_results.csv')
ANG = os.path.join(BASE, 'ANG', 'FIRST', 'ABS C', 'C-8', 'auto_tracking_results.csv')


def w_of(tr):
    return float(tr.vz.mean())


@unittest.skipUnless(os.path.exists(MAK) and os.path.exists(ANG), 'sample tracks missing')
class TestFixedScale(unittest.TestCase):

    def _truncated(self, frac, late_start=False):
        d = pd.read_csv(MAK)
        # same folder layout so that (date, view) can be parsed from the path
        root = tempfile.mkdtemp()
        out = os.path.join(root, 'success', '06.11.2024', 'MAK', 'FIRST', 'ABS C', 'C-8')
        os.makedirs(out)
        p = os.path.join(out, 'auto_tracking_results.csv')
        n = int(len(d) * frac)
        (d.iloc[len(d) - n:] if late_start else d.iloc[:n]).to_csv(p, index=False)
        return p

    def test_full_track_modes_agree(self):
        a = w_of(reconstruct_trajectory_3d(MAK, ANG, mode='per_track'))
        b = w_of(reconstruct_trajectory_3d(MAK, ANG, mode='fixed'))
        self.assertAlmostEqual(a, b, delta=0.10 * a)

    def test_truncated_track_not_inflated(self):
        full = w_of(reconstruct_trajectory_3d(MAK, ANG, mode='fixed'))
        cut = self._truncated(0.6)
        old = w_of(reconstruct_trajectory_3d(cut, ANG, mode='per_track'))
        new = w_of(reconstruct_trajectory_3d(cut, ANG, mode='fixed'))
        self.assertGreater(abs(old - full) / full, 0.15)     # the bug: per-track scale inflates w
        self.assertLess(abs(new - full) / full, 0.05)        # the fix

    def test_late_start_not_inflated(self):
        full = w_of(reconstruct_trajectory_3d(MAK, ANG, mode='fixed'))
        cut = self._truncated(0.6, late_start=True)
        old = w_of(reconstruct_trajectory_3d(cut, ANG, mode='per_track'))
        new = w_of(reconstruct_trajectory_3d(cut, ANG, mode='fixed'))
        self.assertGreater(abs(old - full) / full, 0.15)
        self.assertLess(abs(new - full) / full, 0.05)


if __name__ == '__main__':
    unittest.main()
