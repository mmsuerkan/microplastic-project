#!/usr/bin/env python3
"""v26: runs make_figures_v10.py with the corrected-density snapshot and the shape name used in the manuscript
('Elliptic Cylinder' instead of 'Disk'). Output: figures_v26/."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'make_figures_v10.py')).read().replace("LABEL = {'Elliptic Cylinder': 'Disk'}", "LABEL = {}")
import sys
sys.argv = [os.path.join(HERE, 'make_figures_v10.py'), os.path.join(HERE, 'results_3d_snapshot_density_v26.csv'), os.path.join(HERE, 'figures_v26')]
exec(compile(src, 'make_figures_v10.py(v26)', 'exec'), {'__name__': '__main__', '__file__': sys.argv[0]})
