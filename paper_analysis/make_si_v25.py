#!/usr/bin/env python3
"""Builds the Supplementary Material docx (Section S1, Tables S1-S2) from si_table_s1/s2_*_v25.csv."""
import os, sys
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]
T1 = pd.read_csv(os.path.join(HERE, 'si_table_s1_smoothing_v25.csv')); T2 = pd.read_csv(os.path.join(HERE, 'si_table_s2_window_v25.csv'))
from scipy.signal import savgol_coeffs, freqz
import numpy as np
def _f3(w):
    if w == 0: return float('nan')
    f, H = freqz(savgol_coeffs(int(w), 2), worN=8192, fs=50.0); return f[np.argmax(np.abs(H) < 2 ** -0.5)]
T2['f3'] = [_f3(w) for w in T2['window (frames)']]
NAMES = {'Cylinder': 'Cylinder', 'Half Cylinder': 'Half cylinder', 'Cube': 'Cube', 'Wedge Shape Prism': 'Wedge prism',
         'Box Shape Prism': 'Box prism', 'Elliptic Cylinder': 'Elliptic cylinder', 'All': 'All'}
doc = Document()
st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(12)
for s in doc.sections: s.left_margin = s.right_margin = Cm(2.5)
def para(text, bold=False, italic=False, size=None, align=None, after=8):
    p = doc.add_paragraph(); r = p.add_run(text); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    if align: p.alignment = align
    p.paragraph_format.space_after = Pt(after); p.paragraph_format.line_spacing = 1.5
    return p
para('Supplementary Material', bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER)
para('Controlled-geometry micro- and mesoplastics in three-dimensional settling: experiments and machine-learning prediction',
     italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
para('Gökçe Nur Yılmaz, Mustafa Mert Suerkan, İpek Ecem Oktamış, Aslı Numanoğlu Genç, Onur Baş', align=WD_ALIGN_PARAGRAPH.CENTER, after=18)
para('S1. Effect of trajectory smoothing on the three-dimensional metrics', bold=True)
def _pr(f):
    d = pd.read_csv(os.path.join(HERE, f)); d['pid'] = d.category + '|' + d.code
    g = d.groupby('pid')[['horizontal_drift_velocity_cm_s', 'settling_velocity_cm_s']].mean()
    return g.horizontal_drift_velocity_cm_s.mean() / g.settling_velocity_cm_s.mean()
PR = (_pr('results_3d_snapshot.csv'), _pr('results_3d_smoothed_v11.csv'))
r = T1.set_index('Shape'); a = r.loc['All']; ec = r.loc['Elliptic Cylinder']
body = [
 'The trajectory metrics reported in the main text (Eqs. 3–8) are computed from the unsmoothed 3D positions. '
 'Lofty et al. (2026), with whose results our data are compared in Section 3.9, smoothed their trajectories with a LOWESS algorithm '
 'and despiked the velocity series before computing the same metrics. To quantify how much this difference in processing affects the comparison, '
 'all 293 reconstructed trajectories were reprocessed in three steps. (i) The x, y and z position series of each run were smoothed separately '
 'with a Savitzky–Golay filter (Savitzky and Golay, 1964) with a window of 9 frames (0.18 s at 50 fps) and a second-order polynomial. '
 '(ii) The velocity components were recomputed from the smoothed positions by central differences. (iii) All metrics were recomputed '
 'with the definitions of Eqs. (3)–(8), with the same equivalent diameter and the same measurement section as in the main text.',
 'The window was chosen so that the −3 dB frequency of the filter (6.1 Hz) coincides with the frequency at which the spectrum of the horizontal position reaches the noise floor, '
 '5–6 Hz, which lies well above the dominant path-oscillation frequencies (interquartile range 0.4–1.8 Hz; Section S2). The centroid noise was estimated from the second differences of the position series: for white noise '
 'of standard deviation σ on a smooth signal, the standard deviation of x(i+1) − 2x(i) + x(i−1) equals √6 σ. This gives a median σ of 0.21 mm '
 '(interquartile range 0.15–0.28 mm) per horizontal axis.',
 f'Smoothing leaves the settling velocity w unchanged and changes δ* and ε by less than 0.011 and 0.001, respectively, in every run, because these metrics '
 f'depend on the end points of the trajectory and on the mean vertical velocity (Table S1). It reduces the two metrics that accumulate frame-to-frame motion. '
 f'Over all runs the median tortuosity falls from {a["phi raw (median)"]:.1f}% to {a["phi smoothed (median)"]:.1f}% and the median horizontal velocity V '
 f'from {a["V raw (median)"]:.2f} to {a["V smoothed (median)"]:.2f} cm/s, and the mean of the run-level ratio V/w falls from {a["V/w raw (mean)"]:.2f} to {a["V/w smoothed (mean)"]:.2f}. '
 f'The ratio of the particle-level mean V to the mean w, which is the 33% quoted in the main text, falls from {PR[0]:.2f} to {PR[1]:.2f}. The largest reduction occurs for the elliptic cylinders, whose median tortuosity falls '
 f'from {ec["phi raw (median)"]:.1f}% to {ec["phi smoothed (median)"]:.1f}%. The range of w/V shifts from {a["w/V raw (min-max)"].replace("-", "–")} to '
 f'{a["w/V smoothed (min-max)"].replace("-", "–")}, which remains below the threshold of about 20 identified by Lofty et al. (2026).',
 'Table S2 shows that the tortuosity keeps decreasing as the window widens and reaches no plateau, whereas V is less sensitive: it falls by 7% at the 9-frame window used here and by 12% at 13 frames. '
 'The missing plateau does not by itself mean that no objective window exists: from 13 frames on, the −3 dB frequency of the filter (4.2 Hz and below) falls inside the band of the path oscillations, so wider windows also remove real particle motion (Section S2). '
 'The tortuosity therefore depends on the processing choice, and the unsmoothed values reported in the main text should be read as upper bounds. '
 'The ranking of the shapes by tortuosity is unchanged: the elliptic cylinders have the highest median tortuosity both before and after smoothing.',
]
for b in body: para(b)
def table(df, cols, heads, caption, fmts):
    para(caption, after=4)
    t = doc.add_table(rows=1, cols=len(cols)); t.style = 'Table Grid'
    for c, h in zip(t.rows[0].cells, heads):
        c.text = ''; rr = c.paragraphs[0].add_run(h); rr.bold = True; rr.font.size = Pt(9)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for c, col, f in zip(cells, cols, fmts):
            v = row[col]; s = NAMES.get(v, v) if col == 'Shape' else (f.format(v) if f else str(v).replace('-', '–'))
            c.text = ''; rr = c.paragraphs[0].add_run(s); rr.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(6)
table(T1, ['Shape', 'n runs', 'w raw (median)', 'V raw (median)', 'V smoothed (median)', 'phi raw (median)', 'phi smoothed (median)',
           'V/w raw (mean)', 'V/w smoothed (mean)', 'w/V raw (min-max)', 'w/V smoothed (min-max)'],
      ['Shape', 'n', 'w (cm/s)', 'V raw (cm/s)', 'V smoothed (cm/s)', 'φ raw (%)', 'φ smoothed (%)', 'V/w raw', 'V/w smoothed', 'w/V raw', 'w/V smoothed'],
      'Table S1 Trajectory metrics from unsmoothed and smoothed positions (Savitzky–Golay, 9 frames, order 2), per shape, at run level (n = number of '
      'reconstructed runs). w, V and φ are medians; V/w is the mean of the run-level ratio; w/V is given as minimum–maximum. w is identical before and after smoothing; '
      'δ* and ε change by less than 0.011 and 0.001, respectively, in any run and are not listed.',
      [None, '{:.0f}', '{:.2f}', '{:.2f}', '{:.2f}', '{:.1f}', '{:.1f}', '{:.2f}', '{:.2f}', None, None])
table(T2, ['window (frames)', 'window (s)', 'f3', 'V median (cm/s)', 'phi median (%)'], ['Window (frames)', 'Window (s)', '−3 dB frequency (Hz)', 'Median V (cm/s)', 'Median φ (%)'],
      'Table S2 Sensitivity of the horizontal velocity V and the tortuosity φ to the Savitzky–Golay window (order 2), medians over all 293 runs. '
      'A window of 0 means unsmoothed positions, as in the main text; 9 frames is the window used in Table S1. The −3 dB frequency is that of the Savitzky–Golay filter at 50 fps.',
      ['{:.0f}', '{:.2f}', '{:.1f}', '{:.2f}', '{:.2f}'])
para('S2. Frequency spectrum of the horizontal particle position', bold=True)
from docx.shared import Inches
SP = open(os.path.join(HERE, 'spectral_numbers_v25.txt')).read()
for b in [
 'To separate the horizontal motion of the particles from measurement noise, the frequency spectrum of the horizontal position was computed for each camera view. '
 'The 3D reconstruction pairs the two views on a normalised vertical grid, so its time base is not uniform; each camera record, in contrast, is sampled uniformly at 50 fps. '
 'For each of the 586 records (293 runs, two views each), the horizontal pixel position was converted to millimetres with the same calibration as in the main analysis '
 '(median pixel size 0.43 mm), the linear trend, which represents the net drift, was removed, and a one-sided power spectral density (PSD) was computed from a Hann-windowed periodogram. '
 'The noise floor of each record was taken as the median PSD between 15 and 25 Hz.',
 'Fig. S1A shows the median spectra, normalised by the noise floor, for each shape. The path oscillations stand far above the noise: the dominant frequency between 0.3 and 10 Hz '
 'has a median of 0.88 Hz (interquartile range 0.40–1.76 Hz; Fig. S1B), where the PSD exceeds the noise floor by a median factor of about 2,500. '
 'The elliptic cylinders, box prisms and half cylinders show a distinct spectral peak between about 1.6 and 2.1 Hz, whereas the cylinders and cubes have broad low-frequency spectra without a peak. '
 'Above about 3 Hz the spectra fall steeply. Pooled over all records, the median PSD drops below three times the noise floor at 5.1 Hz and below twice the floor at 6.4 Hz; '
 'between 6 and 17 Hz it stays at about 1.4 times the floor.',
 'The 9-frame Savitzky–Golay filter of Section S1 has its −3 dB frequency at 6.1 Hz, where the spectrum reaches the noise floor, and passes the path oscillations almost unchanged '
 '(gain 1.00 at 2 Hz and 0.98 at 3 Hz). In terms of position, it removes a median of 2% of the variance above the noise floor and 75% of the variance of white noise. '
 'The picture differs for the velocity, whose spectrum is the position spectrum multiplied by (2πf)². The weak excess between 6 and 17 Hz then carries a median of 62% '
 '(interquartile range 26–83%) of the above-floor velocity variance, and the noise-to-signal ratio of the velocity variance falls from 0.70 in the unsmoothed records to 0.08 after smoothing. '
 'The horizontal velocity V and the tortuosity φ, which both accumulate frame-to-frame displacements, therefore depend on this band, while w, δ* and ε, which depend on end points and averages, do not (Section S1).',
 'The origin of the 6–17 Hz band cannot be settled with the present data. The positions are recorded in whole pixels, and in 37% of the frames the horizontal position does not change; '
 'low-pass filtering each record at 6 Hz and re-quantising it to whole pixels reproduces a median of 18% (interquartile range 7–48%) of the velocity-weighted power in this band. '
 'The rest may come from jitter of the detected centroid as the projected outline of a rotating particle changes, from motion blur at the 1/100 s exposure, or from genuine rapid motion. '
 'The noise floor is also not perfectly white: the measured floor is about half of the level predicted from the second-difference noise estimate. '
 'The unsmoothed values of V and φ contain this band in full and are therefore upper bounds; the smoothed values are appropriate if the band is measurement noise.']:
    para(b)
doc.add_picture(os.path.join(HERE, 'FigS1_spectra_v25.png'), width=Inches(6.3))
para('Fig. S1. Frequency spectra of the horizontal particle position (586 single-camera records). (A) Median power spectral density per shape, normalised by the noise floor of each record '
     '(median PSD at 15–25 Hz); dashed line, noise floor; dotted line, three times the floor; vertical line, −3 dB frequency of the 9-frame Savitzky–Golay filter. '
     '(B) Distribution of the dominant path-oscillation frequency (0.3–10 Hz) and gain of the Savitzky–Golay filter (right axis).', size=10)
para('References', bold=True)
para('Lofty, J., Hapich, H., Gray, A., Seidel, F., Maurer, B., Yang, Z., Franca, M.J., 2026. Three-dimensional settling dynamics of environmental microplastics. Environ. Sci. Technol. 60, 2112–2121.', size=10)
para('Savitzky, A., Golay, M.J.E., 1964. Smoothing and differentiation of data by simplified least squares procedures. Anal. Chem. 36 (8), 1627–1639.', size=10)
doc.save(OUT); print('saved', OUT)
