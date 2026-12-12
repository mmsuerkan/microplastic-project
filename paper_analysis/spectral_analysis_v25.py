#!/usr/bin/env python3
"""
Frequency-spectrum analysis of the horizontal particle position (SI Section S2).

Why per camera: the 3D reconstruction pairs the two views on a normalised-z grid, so its time base is not uniform.
Each camera's own record is uniformly sampled at 50 fps, so the spectrum is computed per view on the native series:
horizontal pixel position X(frame) of MAK (world x) and ANG (world y), converted to cm with the same calibration as the
pipeline (28.5 cm / vertical pixel span).

Per record: remove the linear trend (= net drift), Hann-windowed periodogram (fs = 50 Hz, zero-padded to 1024),
one-sided PSD in mm^2/Hz.
  noise floor  P_n = median PSD in 15-25 Hz (assumed white there; flatness checked by the 15-20 vs 20-25 Hz ratio)
  expected white floor from the second-difference noise estimate: P = 2 sigma^2 / fs
  pooled crossing: frequency at which the median of PSD/P_n over all records first falls below 3 and 2
  (a per-record edge is not used: a single periodogram is too noisy for a threshold test)
  dominant oscillation f_d = frequency of the PSD maximum in 0.3-10 Hz
Filter responses: Savitzky-Golay (9 frames, order 2) -> |H(f)|, -3 dB frequency.
Variance budget of the detrended signal: share of (PSD - P_n)+ above the SG -3 dB frequency = real fluctuation that the
SG filter attenuates.
Outputs: spectral_per_record_v25.csv, spectral_numbers_v25.txt, FigS1_spectra_v25.png/pdf
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.signal import savgol_coeffs, freqz, periodogram, detrend
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import horizontal_noise_check_v10 as h

FS, NFFT, WIN, ORDER = 50.0, 1024, 9, 2
SHAPES = ['Cylinder', 'Half Cylinder', 'Cube', 'Wedge Shape Prism', 'Box Shape Prism', 'Elliptic Cylinder']


def sg_response():
    c = savgol_coeffs(WIN, ORDER)
    f, H = freqz(c, worN=4096, fs=FS)
    g = np.abs(H); f3 = f[np.argmax(g < 1 / np.sqrt(2))]
    return f, g, f3


def record(csv):
    d = pd.read_csv(csv)
    fr = d.Frame.values
    if len(d) < 40 or np.any(np.diff(fr) != 1):
        return None
    scale = 28.5 / (d.Y.max() - d.Y.min())          # cm per pixel, as in reconstruct_3d._read_and_calibrate
    x = d.X.values.astype(float) * scale * 10        # mm
    sig = np.std(np.diff(x, 2)) / np.sqrt(6)
    xd = detrend(x, type='linear')
    f, P = periodogram(xd, fs=FS, window='hann', nfft=NFFT, detrend=False, scaling='density')
    Pn = np.median(P[(f >= 15) & (f <= 25)])
    flat = np.median(P[(f >= 15) & (f < 20)]) / np.median(P[(f >= 20) & (f <= 25)])
    k = max(1, int(round(1.0 / (f[1] - f[0]))))
    Ps = np.convolve(P, np.ones(k) / k, mode='same')
    above = np.where(Ps > 3 * Pn)[0]
    fs_edge = f[above.max()] if len(above) else 0.0
    band = (f >= 0.3) & (f <= 10)
    fd = f[band][np.argmax(P[band])]
    return dict(n=len(d), scale_mm=scale * 10, sigma_mm=sig, Pn=Pn, P_white=2 * sig ** 2 / FS, flat=flat,
                f_edge=fs_edge, f_dom=fd, f=f, P=P, var_detr=np.var(xd))


def main():
    base = os.path.join(h.ROOT, 'processed_results')
    ref = pd.read_csv(os.path.join(HERE, 'results_3d_snapshot.csv'))
    ref['key'] = ref.category + '|' + ref.code + '|' + ref.repeat + '|' + ref.date.astype(str)
    ref = ref.set_index('key')
    fsg, gsg, f3 = sg_response()
    rows, spectra = [], []
    for pair in h.find_paired_experiments(os.path.join(base, 'experiments.json')):
        key = f"{pair['MAK']['category']}|{pair['code']}|{pair['repeat']}|{pair['date']}"
        if key not in ref.index:
            continue
        for view in ('MAK', 'ANG'):
            r = record(os.path.join(base, pair[view]['path'], 'auto_tracking_results.csv'))
            if r is None:
                continue
            g = np.interp(r['f'], fsg, gsg)
            excess = np.clip(r['P'] - r['Pn'], 0, None)
            hi = r['f'] > f3
            share_above = excess[hi].sum() / excess.sum() if excess.sum() > 0 else np.nan
            removed_signal = (excess * (1 - g ** 2)).sum() / excess.sum() if excess.sum() > 0 else np.nan
            removed_noise = 1 - np.mean(g[r['f'] > 0] ** 2)
            f2 = r['f'] ** 2                                   # velocity PSD = (2 pi f)^2 x position PSD
            sv, nv = (excess * f2), (r['Pn'] * f2 * (r['f'] > 0))
            vel = dict(vel_share_signal_above_f3=sv[hi].sum() / sv.sum(), vel_noise_to_signal_raw=nv.sum() / sv.sum(),
                       vel_signal_kept_SG=(sv * g ** 2).sum() / sv.sum(), vel_noise_to_signal_SG=(nv * g ** 2).sum() / (sv * g ** 2).sum())
            rows.append(dict(key=key, view=view, shape=ref.loc[key, 'shape_name'], w=ref.loc[key, 'settling_velocity_cm_s'],
                             **{k: v for k, v in r.items() if k not in ('f', 'P')},
                             share_signal_above_f3=share_above, signal_var_removed_by_SG=removed_signal, white_noise_var_removed_by_SG=removed_noise,
                             SNR_dom=np.interp(r['f_dom'], r['f'], r['P']) / r['Pn'], **vel))
            spectra.append((ref.loc[key, 'shape_name'], r['f'], r['P'] / r['Pn']))
    D = pd.DataFrame(rows); D.to_csv(os.path.join(HERE, 'spectral_per_record_v25.csv'), index=False)
    fgrid = spectra[0][1]; MED = np.median(np.array([P for _, _, P in spectra]), axis=0)
    cross = lambda t: fgrid[np.argmax((fgrid > 0.3) & (MED < t))]
    q = lambda s: f'{s.median():.2f} [{s.quantile(.25):.2f}-{s.quantile(.75):.2f}]'
    out = [f'records {len(D)} (of {2*len(ref)} views; skipped: <40 frames or non-contiguous frames), runs {D.key.nunique()}',
           f'pixel size: {q(D.scale_mm)} mm; quantisation sigma px/sqrt(12) = {D.scale_mm.median()/np.sqrt(12):.3f} mm',
           f'SG({WIN},{ORDER}) -3 dB frequency: {f3:.2f} Hz; gain at 1, 2, 3, 5 Hz: ' + ', '.join(f'{np.interp(x, fsg, gsg):.3f}' for x in (1, 2, 3, 5)),
           f'noise sigma (2nd diff): {q(D.sigma_mm)} mm',
           f'measured floor / white-noise prediction 2 sigma^2/fs: {q(D.Pn / D.P_white)}',
           f'floor flatness (15-20 / 20-25 Hz): {q(D.flat)}',
           f'pooled median PSD/floor first below 3 at {cross(3):.1f} Hz, below 2 at {cross(2):.1f} Hz; median PSD/floor in 6-17 Hz: {np.median(MED[(fgrid>=6)&(fgrid<=17)]):.2f}',
           f'dominant oscillation f_d: {q(D.f_dom)} Hz; SNR at f_d: {q(D.SNR_dom)}',
           f'share of above-floor variance at f > {f3:.1f} Hz: {q(D.share_signal_above_f3)}',
           f'above-floor (signal) variance removed by SG: {q(D.signal_var_removed_by_SG)}; white-noise variance removed by SG: {D.white_noise_var_removed_by_SG.median():.2f}',
           'velocity domain (f^2-weighted): share of signal velocity variance above SG -3 dB: ' + q(D.vel_share_signal_above_f3),
           '  noise/signal velocity variance, raw: ' + q(D.vel_noise_to_signal_raw) + ' ; after SG: ' + q(D.vel_noise_to_signal_SG),
           '  signal velocity variance kept by SG: ' + q(D.vel_signal_kept_SG),
           '\nby shape (medians):',
           D.groupby('shape')[['w', 'sigma_mm', 'f_dom', 'SNR_dom', 'share_signal_above_f3', 'vel_share_signal_above_f3', 'vel_noise_to_signal_raw', 'vel_noise_to_signal_SG', 'vel_signal_kept_SG']].median().round(3).to_string()]
    txt = '\n'.join(out); print(txt)
    open(os.path.join(HERE, 'spectral_numbers_v25.txt'), 'w').write(txt + '\n')

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 12, 'savefig.dpi': 300, 'axes.spines.top': False, 'axes.spines.right': False})
    col = {'Cylinder': '#0072B2', 'Half Cylinder': '#E69F00', 'Cube': '#009E73', 'Wedge Shape Prism': '#8B4513',
           'Box Shape Prism': '#7B3294', 'Elliptic Cylinder': '#CC3311'}
    lab = {'Cylinder': 'Cylinder', 'Half Cylinder': 'Half cylinder', 'Cube': 'Cube', 'Wedge Shape Prism': 'Wedge prism',
           'Box Shape Prism': 'Box prism', 'Elliptic Cylinder': 'Elliptic cylinder'}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for s in SHAPES:
        M = np.array([P for k, f, P in spectra if k == s])
        ax[0].loglog(fgrid[1:], np.median(M, axis=0)[1:], color=col[s], lw=1.6, label=lab[s])
    ax[0].axhline(1, color='0.4', ls='--', lw=1); ax[0].axhline(3, color='0.4', ls=':', lw=1)
    ax[0].axvline(f3, color='k', lw=1); ax[0].text(f3 * 1.08, 30, f'SG −3 dB\n{f3:.1f} Hz', fontsize=10)
    ax[0].set_xlim(0.2, 25); ax[0].set_xlabel('Frequency (Hz)'); ax[0].set_ylabel('PSD / noise floor (median)')
    ax[0].set_title('(A)', loc='left'); ax[0].legend(fontsize=9, frameon=False, loc='lower left')
    ax2 = ax[1]; bins = np.arange(0, 10.5, 0.5)
    ax2.hist(D.f_dom, bins=bins, color='0.75', label='dominant path oscillation $f_d$')
    ax3 = ax2.twinx(); ax3.plot(fsg, gsg, color='#CC3311', lw=1.6); ax3.set_ylim(0, 1.05); ax3.set_ylabel('SG gain |H(f)|', color='#CC3311')
    ax3.spines['top'].set_visible(False)
    ax2.set_xlim(0, 10); ax2.set_xlabel('Frequency (Hz)'); ax2.set_ylabel('Number of records'); ax2.set_title('(B)', loc='left')
    ax2.legend(fontsize=9, frameon=False, loc='upper right')
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(HERE, f'FigS1_spectra_v25.{e}'))


if __name__ == '__main__':
    main()
