#!/usr/bin/env bash
# Full chain from REPO/analysis_3d/results_3d.csv to every v30 number (2026-12-12).
# REPO = ~/microplastic-project-corrected (clone or junction of this repository).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
run() { echo "== $*"; python "$@"; }
run density_fix_v26.py
run snapshot_density_v26.py
run smoothed_metrics_v11.py
run density_v27.py
run disk_fix_v28.py
run density_v30.py
run stats3d_v28.py results_3d_snapshot_v30.csv results_3d_smoothed_v30.csv stats3d_v30.txt
run ml_v30.py
run paired_cv_v30.py
run assigned_sensitivity_v30.py
run rerun_drag_v30.py
run figs_v30.py
run si_smoothing_tables_v29.py
run spectral_analysis_v29.py
