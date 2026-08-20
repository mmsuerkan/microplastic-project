# Pixel-Calibration Correction and Verification Suite (August 2026)

## What happened

An audit of the single-camera tracking pipeline (August 2026) found that the
pixel-to-cm calibration assumed the 28.5-cm marked section spanned the full
1080-px frame height, while in the actual 1224 × 1024 recordings it spans only
~625–700 px. All single-camera tracker velocities were therefore a factor of
**×0.634 too low** (true values = recorded × 1.577).

Three independent lines of evidence confirmed the correction:

1. Manual reference velocities (`Hiz = 28.5 cm / video duration` in
   `data/Video_Boyut_Eslestirme_FINAL.xlsx`) exceed tracker velocities by a
   consistent factor of ~1.577 (ratio 0.62–0.64).
2. Frame-level audit of the S3 videos (moov atom: 1224 × 1024; line-to-line
   trimming) reproduces the same span.
3. Sphere physics: measured sphere velocities vs. the standard drag curve give
   a median ratio of 0.637 before and ≈ 1.00 after correction.

The **3D pipeline (`analysis_3d/`) is unaffected** — it calibrates each
recording from its own span and was verified clean.

## What is current vs. deprecated

| Current (this folder) | Supersedes |
|---|---|
| `corrected_particle_summary.csv` — 240 particles, corrected `w_corr` | `data/training_data_particle_avg.csv` `velocity_mean` column (old scale) |
| `corrected_velocities_per_experiment.csv` — 925 recordings, corrected | per-recording tracker velocities (old scale) |
| `ml_corrected/` — RF+NN ensemble retrained on the corrected target (CV R² = 0.859 ± 0.033, RMSE 1.51 cm/s) | `ml_models/best_model/` (old target) |
| `results_3d_snapshot.csv` — copy of `analysis_3d/results_3d.csv` | (snapshot only; original is authoritative) |

Geometry columns (a, b, c, volume, surface area) in the old files remain valid.
Note: the `Elliptic Cylinder` class (resin `D-*` codes) has equal recorded face
dimensions and unresolved axial thickness — see the manuscript §2.1 and
`parallax_distance_estimate.txt` for the open geometry question.

## Verification suite

`methods_numbers.py` regenerates **every derivable number** quoted in the
manuscript's Methods and key Results sections (sample-size chain
240/372/720/348/293/161/879, particle statistics, repeatability, ML
hyper-parameters and cross-validated scores, XGBoost/LightGBM baselines,
Kruskal–Wallis tests, sphere validation, Gogus shape-factor results, w/V
statistics) directly from the raw data files and compares them with the
manuscript values:

```bash
cd verification
python3 methods_numbers.py   # exit code 0 = all checks pass (currently 102/102)
```

Additional validation artefacts:

- `camera_sync_check.csv` — entry-aligned dual-camera z-divergence for all
  348 paired recordings (median 1.6 cm = 5.6 % of the window; linear in time,
  consistent with manual trim offsets, not camera-clock drift).
- `parallax_distance_estimate.txt` — camera working-distance estimate
  (~1.5–2 m) derived from the depth-dependence of the calibration spans, and
  the resulting depth-of-field error budget.
- `../figures_corrected/` — corrected manuscript Figures 7 and 9 (the
  previously committed versions carried stale embedded titles and
  pre-correction results).
