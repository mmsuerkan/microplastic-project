#!/usr/bin/env python3
"""v15 -> v16 (second 5-persona round, 2026-10-09). Density repositioned (drag -> Supplementary Text S4), tortuosity noise null,
per-run synchronisation test, sphere table, selection-bias numbers, ML seeds + permutation importance, nominal-density check,
cross-reference fixes, title/abstract/§4/§5 rewrites, length cut. Numbers: premortem_numbers_v16.txt."""
import copy, io, re
import numpy as np, pandas as pd
from scipy import stats
from docx import Document
from docx.shared import Cm
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.table import Table
import docx_edit_helpers as H

SRC, DST = 'Manuscript_WaterResearch_v15.docx', 'Manuscript_WaterResearch_v16.docx'
SUP_SRC, SUP_DST = 'Supplementary_Material_v15.docx', 'Supplementary_Material_v16.docx'
doc = Document(SRC); H.doc = doc
fp, rp, sp, dp = H.find_par, H.replace_in_par, H.set_par, H.delete_par
body = doc.element.body
def new_after(anchor_el, template_par, markup):
    el = copy.deepcopy(template_par._element); anchor_el.addnext(el); p = Paragraph(el, template_par._parent); sp(p, markup); return p
def next_els(p, n):
    i = [k for k, e in enumerate(body) if e is p._element][0]; return list(body[i + 1:i + 1 + n])

# ---------------------------------------------------------------- numbers computed here (small) ----------------------------------------
A = pd.read_csv('tortuosity_null_v16.csv'); A['pid'] = A.key.str.split('|').str[:2].str.join('|')
pa = A.groupby(['pid', 'shape'], as_index=False).mean(numeric_only=True)
col_x = {s: (g.phi_excess.mean(), g.phi_excess.std()) for s, g in pa.groupby('shape')}; col_x['All'] = (pa.phi_excess.mean(), pa.phi_excess.std())
col_s = {s: (g.sigma_over_deq.mean(), g.sigma_over_deq.std()) for s, g in pa.groupby('shape')}; col_s['All'] = (pa.sigma_over_deq.mean(), pa.sigma_over_deq.std())
raw = pd.read_csv('results_3d_refraction_v11.csv'); raw['pid'] = raw.category + '|' + raw.code; raw['Deq'] = raw.d_eq_cm * 10
pm = raw.groupby(['pid', 'shape_name'], as_index=False).agg(Deq=('Deq', 'mean'), phi=('tortuosity_pct', 'mean'), dstar=('drift_normalized', 'mean'), eps=('drift_gradient', 'mean'))
pm = pm.merge(pa[['pid', 'phi_excess']], on='pid')
def partial_spearman(a, b, c):
    ra = a - np.polyval(np.polyfit(c, a, 1), c); rb = b - np.polyval(np.polyfit(c, b, 1), c); return stats.spearmanr(ra, rb)
ps_x = stats.spearmanr(pm.phi_excess, pm.dstar); pp = partial_spearman(stats.rankdata(pm.phi), stats.rankdata(pm.dstar), np.log(pm.Deq))
# pairwise eps between shapes, Holm over 15 pairs
shapes = sorted(pm.shape_name.unique()); pairs = [(a, b) for i, a in enumerate(shapes) for b in shapes[i + 1:]]
praw = [stats.mannwhitneyu(pm[pm.shape_name == a].eps, pm[pm.shape_name == b].eps).pvalue for a, b in pairs]
order = np.argsort(praw); adj = np.empty(len(praw)); run = 0
for rank, idx in enumerate(order): run = max(run, praw[idx] * (len(praw) - rank)); adj[idx] = min(run, 1)
sig_eps = [(a, b, p) for (a, b), p in zip(pairs, adj) if p < 0.05]
EPS_TXT = None
NM = {'Box Shape Prism': 'box prism', 'Cube': 'cube', 'Cylinder': 'cylinder', 'Elliptic Cylinder': 'disk', 'Half Cylinder': 'half cylinder', 'Wedge Shape Prism': 'wedge prism'}
EPS_TXT = ('the pairs that survive the correction all involve the disks (' + ', '.join('disk–' + (NM[b] if a == 'Elliptic Cylinder' else NM[a]) + f' p = {p:.3f}' for a, b, p in sig_eps) + ')') if sig_eps else 'no pair survives the correction'
H.LOG.append(f'phi_x vs d* Spearman {ps_x[0]:.2f} p={ps_x[1]:.2g}; partial(phi,d*|logDeq) {pp[0]:.2f} p={pp[1]:.2g}; eps pairs Holm<0.05: {sig_eps}')

# ================================================================= front matter
sp(fp('Three-dimensional settling kinematics of controlled-geometry micro- and mesoplastics'),
   'Three-dimensional settling kinematics of controlled-geometry micro- and mesoplastics: repeatable velocities, weakly repeatable lateral drift, and the limits of geometric prediction')
sp(fp('Disks oscillate and barely drift; wedge prisms and cylinders drift one way'), 'Disks oscillate fast with small amplitude; wedge prisms and cylinders drift one way')
sp(fp('ML equals a batch-mean predictor within batches'), 'ML beats the batch mean by 0.01 within batches (R²=0.86); fails on new ones (0.24)')
ABSTRACT = ('Fate and transport models carry a settling velocity for each microplastic particle; whether the particle also moves sideways, and whether that motion recurs, is rarely measured. We examined the three-dimensional (3D) settling of 240 regular solids of 1.8–9.3 mm, micro- and mesoplastics in six non-spherical shapes, released three times each. Two cameras at 90°, with the coordinates corrected for wall refraction, yielded 293 3D trajectories for 161 particles. Repeated releases show that the settling velocity (3.6–26.8 cm/s) and the horizontal velocity are properties of the particle (intraclass correlation 0.84–0.86), whereas the net lateral drift is only weakly repeatable (0.41–0.43). The particles moved sideways at 23% of their settling velocity, but most of this motion was oscillatory: the net drift amounted to 6% of the vertical travel. After subtraction of the tracking-noise floor, disks remain the most tortuous shape, with a regular oscillation of small amplitude and high frequency (Strouhal number 0.25) and the least drift, whereas wedge prisms and cylinders drift to one side with little oscillation: path tortuosity and net drift are decoupled. A machine-learning ensemble trained on geometry reproduced the settling velocity within the sampled batches (R² = 0.86), only 0.01 above a predictor that uses the batch mean alone, and failed for held-out batches (0.24); trajectory features did not improve it. In rivers the drift is negligible against transverse mixing; it matters only in nearly quiescent water.')
sp(fp('Fate and transport models carry', must=False) or fp('Transport models need to know how microplastic particles settle'), ABSTRACT); H.LOG.append(f'abstract words {len(ABSTRACT.split())}')
rp(fp('Keywords:'), 'Microplastics; Settling velocity; Three-dimensional trajectory; Lateral drift; Repeatability; Particle shape; Measurement uncertainty', 'Microplastics; Settling velocity; Three-dimensional trajectory; Lateral drift; Repeatability; Particle shape')

# ================================================================= introduction
p18 = fp('Plastic debris is a persistent contaminant input to aquatic ecosystems')
rp(p18, 'The fate of MPs entering aquatic environments is forecasted through transport models, and such models can be grouped into five distinct families: i) Rouse-type formulations, which balance settling against turbulent diffusion to give an analytical concentration profile (Rouse, 1937; van Rijn, 1984); ii) wind-mixing models, applied to buoyant debris floating at the sea surface (Kukulka et al., 2012); iii) Eulerian advection–diffusion models, which solve the transport equations numerically in three dimensions (Balas and Özhan, 2000; Genç et al., 2020); iv) Lagrangian tracking models, which follow individual particles through a modelled flow field (van Sebille et al., 2020); and v) models that allow the settling behaviour itself to change, as the particle’s density evolves over time through biofouling and aggregation (Kooi et al., 2017), or treat particle properties as probability distributions (Kooi and Koelmans, 2019). In all of these approaches the settling or rise velocity is a key parameter, since it governs the position of a particle within the water column.',
   'The fate of MPs entering aquatic environments is forecast with transport models of every family, from Rouse-type concentration profiles (Rouse, 1937; van Rijn, 1984) and wind-mixing models for floating debris (Kukulka et al., 2012) to Eulerian (Balas and Özhan, 2000; Genç et al., 2020) and Lagrangian (van Sebille et al., 2020) models and models that let the particle properties evolve or vary (Kooi et al., 2017; Kooi and Koelmans, 2019); in all of them the settling or rise velocity is the key parameter, since it governs the position of a particle within the water column.')
p24 = fp('To overcome these three limitations, two hundred and forty meso- and MP particles were produced')
rp(p24, 'were produced in six geometric shapes from polymers of measured density, with spherical particles included as a kinematic reference. As the particles are fabricated from homogeneous material, any observed drift cannot arise from an internal mass offset.',
   'were produced in six geometric shapes from five polymers, with spherical particles included as a kinematic reference. The particles are nominally homogeneous (printed parts may contain voids; Supplementary Text S4), so an internal mass offset is an unlikely source of the drift observed, and the comparison between shapes is made within batches of one material.')
rp(p24, 'To overcome these three limitations,', 'To address these three limitations,')

# ================================================================= methods
p21 = fp('The meso- and MP particles with controlled geometries are produced from five polymer types')
rp(p21, 'Section 3.6 examines the accuracy of these caliper-based densities.', 'These densities serve only the exploratory drag analysis of Supplementary Text S4, which also examines their accuracy; none of the kinematic results depends on them.')
rp(p21, 'The PLA, ABS and resin particles indeed showed higher roughness parameters (Ra, Rq, Rz) than the PMMA and PA6 particles, the effect of this difference on the settling is not analysed here.', 'The PLA, ABS and resin particles indeed showed higher roughness parameters (Ra, Rq, Rz) than the PMMA and PA6 particles; the effect of this difference on the settling is not analysed here.')
rp(p21, 'for the sphere drag curve in Section 3.6 and a check on the velocity measurements', 'for the sphere drag curve (Supplementary Text S4, Table S5) and a check on the velocity measurements')
p22 = fp('The settling experiments are carried out in the Fluid Mechanics Laboratory')
rp(p22, ' The water temperature stayed at 20 ± 2 °C; over this range the kinematic viscosity of water varies from approximately 1.05 × 10⁻⁶ to 0.96 × 10⁻⁶ m²/s (a ±4.5% spread about the nominal 1.0 × 10⁻⁶ m²/s used in the analysis).',
   ' Over the 20 ± 2 °C range the kinematic viscosity of water varies by ±4.5% about the nominal 1.0 × 10⁻⁶ m²/s used in the analysis; the temperature was not logged per run, so this spread enters the Reynolds numbers as an uncertainty.')
rp(p22, 'It was observed that each particle during its fall turned until its maximum projected area faced downward. So, it was concluded that the release orientation had no significant effect on the measured velocity.',
   'Each particle turned during its fall until its maximum projected area faced downward, and the line-to-line velocities of the three release orientations did not differ beyond the run-to-run spread, so the release orientation was not controlled further; the orientation adopted after this turn is not recorded.')
rp(p22, 'The particles reached their terminal velocity well before the measurement section', 'The particles reached their terminal velocity before the measurement section (the settling velocity over the second half of the window is 0.99 of that over the first half at the median, interquartile range 0.97–1.01)')
p23 = fp('The 3D trajectories are obtained by combining the synchronised MAK and ANG recordings')
sp(p23, 'The 3D trajectories are obtained by combining the synchronised MAK and ANG recordings, with the vertical coordinate z averaged across the two cameras after each is normalised to the window. The trajectories are aligned by normalising the vertical position to [0, 1] and interpolating onto a common grid; the orthogonal views supply complementary horizontal coordinates, x from MAK and y from ANG, so no triangulation is required. The cameras are not hardware-triggered: the two z-traces, aligned at the window entry, diverge by a median of 1.6 cm (5.6% of the window) at the exit, and the divergence grows linearly in time, which points to a scale or trimming difference of about 4% per camera. Because the views are paired on the normalised vertical position, this difference acts on the horizontal metrics as a phase shift between x and y. We bounded its effect by shifting the ANG track against the MAK track by each run\'s own divergence converted to frames (median 9 frames) and recomputing the metrics: V, φ, ε, and σ change by medians of 2.8%, 3.6%, 6.9%, and 9.7%, an upper bound because part of the divergence is removed by the normalisation (Supplementary Text S1). Each camera views the particle through the curved wall of the water-filled column, which magnifies horizontal distances, by 1.29 on the axis, but not vertical ones. We corrected the horizontal coordinates with a ray-tracing model of the column, inverting the two views jointly at every time step because the correction of each view needs the depth supplied by the other; the images of the reference spheres validate the model to within its stated uncertainty, and the correction lowers the horizontal metrics by about 22% and leaves w unchanged. Supplementary Text S1 gives the model, the eight runs for which the restored position lay implausibly close to the wall, and an uncertainty budget (Table S1): the axis position (±3.6%), the inter-camera scale (4%), the synchronisation (3–10%), and the neglected wall (0.3%) combine to a systematic uncertainty of about 6% for V and 10% for σ and ε, below the run-to-run variability quantified above.')
p_chain = fp('The sample sizes follow from one chain')
rp(p_chain, 'the pairs that failed were mainly particles with strong lateral drift, which left one camera\'s field of view for a short time.',
   'the recordings that failed did so mainly at detection (insufficient movement in 280 and no detection in 119 of the 459 failed single-view recordings; 37 were lost early), and the single-view lateral drift of the unpaired releases does not differ from that of the paired ones (Section 3.5).')
sp(fp('The equivalent diameter of Eq. (1) is a geometric-mean size'),
   'The equivalent diameter of Eq. (1) is a geometric-mean size, not a volume-equivalent one: for a cube it equals the edge length, whereas the sphere of equal volume is 1.24 times wider. The exploratory drag analysis of Supplementary Text S4 therefore uses the volume-equivalent diameter d_{v} = (6V/π)^{1/3}; d_{v}/D_{eq} is 1.24 for cubes and box prisms, 1.14 for cylinders, 0.98 for wedge prisms, 0.91 for half cylinders, and 0.57–0.59 for the disks, whose volume is taken from their mass and the resin density because only a nominal thickness is recorded (Text S4). Everywhere else the D_{eq} of Eq. (1) is the size descriptor, and every Reynolds number in the main text is evaluated on it.')
p_sm = fp('Eq. (3) averages the instantaneous horizontal speed, so V measures all')
sp(p_sm, 'Eq. (3) averages the instantaneous horizontal speed, so V measures all of the horizontal motion, oscillatory and net alike. The net lateral velocity needs no separate symbol: it equals δ/T, where T is the transit time, and therefore εw by Eq. (5). The positions enter Eqs. (2)–(6) unsmoothed. The centroid noise, estimated per run and axis as the standard deviation of the second differences of the track divided by √6 (which includes any real acceleration and is therefore an upper bound), is 0.14–0.24 mm per axis depending on the shape; because V is a rectified mean, this noise biases it upward by about 10%, and a Savitzky–Golay filter over 0.18 s lowers V from 2.39 to 2.13 cm/s at the particle level. We report the smoothed V. The tortuosity is more sensitive, because a path length depends on the scale at which the path is resolved, and its noise floor scales with the square of the noise-to-step ratio, so it is highest for the slowest particles; the 0.18 s filter lowers the median φ from 4.7% to 2.7%, and wider windows lower it further without reaching a plateau (Supplementary Table S3). We therefore computed for every run a noise floor, the tortuosity of a straight line with the run\'s own length, speed, and centroid noise (φ_{null}), and a noise-corrected excess, φ_{x} = φ − (φ_{sim} − φ_{0.5}), where φ_{sim} is the tortuosity of the path smoothed over 0.5 s with the measured noise added back (eight draws) and φ_{0.5} that of the smoothed path alone; φ_{sim} reproduces the raw φ (r = 0.98 across the 293 runs). Section 3.3 reports φ, φ_{x}, and the relative oscillation amplitude σ/D_{eq}, and Supplementary Table S6 the full decomposition; the dominant frequency of the detrended horizontal coordinates gives a Strouhal number f·D_{eq}/w for each run.')
p_ml = fp('The ensemble model predicts the terminal settling velocity')
rp(p_ml, 'a nested cross-validation that repeats this selection inside each fold checks the resulting optimism (Section 3.7).',
   'a nested cross-validation that repeats this selection inside each outer fold (inner three-fold search over tree depth 5, 10, or unlimited, minimum leaf 2, 4, or 8, network regularisation α of 0.001, 0.01, or 0.1, and ensemble weights of 0.5–1.0) checks the resulting optimism, and the cross-validation is repeated over five fold assignments (Section 3.6).')
rp(p_ml, 'which uses no geometry at all.', 'which uses no geometry at all; grouped permutation importance (the drop in out-of-fold R² when a group of features is shuffled) replaces the impurity-based importance for interpretation.')

# ================================================================= results
rp(fp('Table 1 summarises the geometric properties of the 161 particles'), 'These values place our particles at the upper end of the MP size range and the lower end of the mesoplastic range; a regime of ecological importance, since fibrous and fragmented MPs of this size are common in river sediments (Murphy-Hagan et al., 2025).',
   'These values place our particles at the upper end of the MP size range and the lower end of the mesoplastic range (107 of the 240 are mesoplastic by equivalent diameter).')
rp(fp('Table 1 summarises the geometric properties of the 161 particles'), 'served as a reference for the settling-velocity measurement (Section 3.6)', 'served as a reference for the settling-velocity measurement (Supplementary Text S4)')
sp(fp('The framework of wake-instability transitions explains these different settling behaviours'),
   'The framework of wake-induced path instability explains these behaviours (Ern et al., 2012). For the disks the control parameters are the face-diameter Reynolds number (460 ± 124) and the dimensionless moment of inertia I* = πρ_{p}t/(64ρ_{w}d) ≈ 0.007, which place them in the periodic (zigzag) regime of the phase diagrams of Field et al. (1997) and Zhong et al. (2011), consistent with the regular small-amplitude oscillation observed; the cubes and cylinders reach comparable Reynolds numbers but, lacking the planar symmetry of a disk, follow less regular paths.')
# 3.3 first paragraph: soften the window claim
p3c = fp('Three comparisons separate shape from size and density')
sp(p3c, 'Three comparisons separate shape from size and density. First, the resin print batches contain cubes, cylinders, and disks of the same nominal face size, printed from the same material on the same printer (Table 3); the disks have about one-tenth of the volume of the cubes, so the comparison holds material and fabrication fixed, not submerged weight. In both batches the disks settle at about a third of the velocity of the cubes and cylinders, follow paths about 2.4 times as tortuous, and drift least (Monte Carlo permutation p < 0.001 for w, V, and φ in both batches, and for ε in the 9-mm batch; p = 0.20 for ε in the 6-mm batch). Second, within a window of matched size and density (D_{eq} = 2.5–5.5 mm, ρ_{p} = 1,050–1,250 kg/m³; 65 particles: 13 box prisms, 10 cubes, 12 cylinders, 21 half cylinders, 9 wedge prisms, no disks), the settling velocity still differs between shapes (Kruskal–Wallis p = 2 × 10⁻⁴): box prisms (median 9.2 cm/s) settle faster than cylinders (6.4 cm/s), half cylinders, and wedge prisms (Mann–Whitney, Holm-adjusted over the 10 pairs, p ≤ 0.007), the cube–cylinder difference (10.0 against 6.4 cm/s) does not survive the correction (p = 0.16), and the tortuosity does not differ among these five shapes (p = 0.86). The window depends on the caliper densities: with nominal polymer densities instead, it widens to 101 particles and cubes, cylinders, and box prisms become indistinguishable (medians 9.2–10.0 cm/s) while the half cylinders and wedge prisms remain slower, so the ranking among the compact shapes lies within the density uncertainty. Third, a regression of log w on log D_{eq} and ρ_{p} over all 161 particles leaves the shape effect intact: adding the shape class raises the R² from 0.18 to 0.54 with the caliper densities and from 0.27 to 0.67 with the nominal ones (F-test, p < 10⁻¹⁵ in both cases), and the same holds for V, φ, and ε (p < 10⁻⁶); because the shape class is partly confounded with the polymer batch, this test describes the shape effect rather than isolating it. The contrasts on which the following sections build, the slow, oscillating, non-drifting disks and the slower descent of the half cylinders and wedge prisms, survive each control; the ranking of the compact shapes in Table 2 does not.')
# tortuosity paragraph with the noise null
sp(fp('The tortuosity panel (Fig. 4D) sets the disks apart from every other shape'),
   f'The tortuosity panel (Fig. 4D) sets the disks apart from every other shape: their unsmoothed φ peaks near 12% and reaches 30%, whereas every other shape peaks below 5%. Part of this contrast is tracking noise. The noise floor of φ scales with the square of the noise-to-step ratio, and the disks, the slowest shape, advance only 1.1 mm per frame against 2.2 mm for the cylinders, so the straight-line null (Section 2.4) is 9.2% for the disks against 2.4% for the other shapes, a factor of 3.8 (4.5 against the cylinders; Supplementary Table S6). The contrast survives the subtraction of this floor: the noise-corrected excess φ_{{x}} is {col_x["Disk"][0]:.1f}% for the disks against {pa[pa["shape"] != "Disk"].phi_excess.mean():.1f}% for the other shapes (Table 2; Mann–Whitney p < 10⁻⁴) and 2.5% for the 60 non-disk particles that settle as slowly as the disks (w ≤ 8 cm/s; p < 10⁻⁴), and on the paths smoothed over 0.18 s the disks average 6.7 ± 4.5% against 2.6–3.2% (Supplementary Table S2). The disks are the most tortuous shape by a factor of about 2.4, not the factor of 3 that the raw values suggest, and what distinguishes them is the form of the oscillation, not its size: their relative amplitude σ/D_{{eq}} is the smallest of all shapes ({col_s["Disk"][0]:.2f} against {col_s["Cube"][0]:.2f} for cubes and {col_s["WSP"][0]:.2f} for wedge prisms; Table 2), while the dominant frequency of their horizontal motion, 1.8 Hz, gives a Strouhal number f·D_{{eq}}/w of 0.25 against 0.02–0.09 for the other shapes. The disks follow a regular zigzag of small amplitude and high frequency, which lengthens the path without carrying the particle far, in the periodic regime of their phase diagram (Section 3.2); the cubes and wedge prisms make large, slow excursions that carry them sideways.')
p_stat = fp('The drift-gradient distributions (Fig. 4E) are broadly similar')
rp(p_stat, 'and in φ the disks differ from each of the five other shapes (adjusted p ≤ 0.002), whereas no other pair of shapes differs.',
   f'and in φ the disks differ from each of the five other shapes (adjusted p ≤ 0.002), whereas no other pair of shapes differs in φ; in ε {EPS_TXT}, so the drift contrasts among the other shapes rest on the distributions of Fig. 4E and Table 2 rather than on pairwise tests.')
rp(p_stat, 'The Reynolds-number distributions (Fig. 4F) confirm that the experiments span the intermediate and Newton (inertial) regimes (Rep = 87–2,467).', 'The Reynolds-number distributions (Fig. 4F; on D_{eq}) confirm that the experiments span the intermediate and Newton (inertial) regimes (Re_{p} = 87–2,467).')
p_V = fp('Across all shapes, the horizontal velocity V averaged')
rp(p_V, 'or 26% of the mean settling velocity; with the tracking noise removed by smoothing (Section 2.4) it is 2.13 ± 1.24 cm/s, or 23%. Most of this motion is oscillatory.',
   'or 26% of the mean settling velocity before and 2.13 ± 1.24 cm/s, or 23%, after removal of the tracking noise (Section 2.4; systematic uncertainty about 6%, Supplementary Table S1). Most of this motion is oscillatory.')
rp(p_V, 'and at the median it amounted to 14% of V: the particles move sideways at a quarter of their settling speed, but most of that motion reverses, and only about a seventh of it accumulates as drift.',
   'and at the median it amounted to 17% of the noise-corrected V: the particles move sideways at a quarter of their settling speed, but most of that motion reverses, and only about a sixth of it accumulates as drift.')
# drag pointer paragraph after the V paragraph
new_after(p_V._element, p_V, 'The densities measured by mass and caliper volume serve one purpose, an exploratory drag analysis reported in Supplementary Text S4 (Fig. S3, Table S5). Referenced to the volume-equivalent sphere, the shapes settle with 1.5 to 3.8 times the drag of the sphere, but the caliper densities limit these factors to about ±30%, and most of the disk factor is the face area the disk presents; none of the kinematic results of this article uses the density.')

# 3.4 correlation paragraph
p_corr = fp('The correlation between φ and δ* is weak, and what little there is belongs to the tracking noise')
rp(p_corr, 'Correcting the smoothed coefficient for the limited repeatability of both metrics (Table 5) raises it only to −0.27, so the two metrics are decoupled in practice.',
   f'The noise-corrected excess φ_{{x}} gives ρ = {ps_x[0]:.2f} (p = {ps_x[1]:.2f}), and the partial rank correlation of the raw φ and δ* given log D_{{eq}}, which removes the common dependence on size, is {pp[0]:.2f} (p = {pp[1]:.2f}). A correction for the limited repeatability of both metrics (Table 4) would raise the magnitude of these coefficients but not change the conclusion: the two metrics are decoupled in practice.')
# 3.5
p_icc = fp('The metrics separate into two groups. The settling velocity and the horizontal velocity are properties')
rp(p_icc, 'More than half of the variance in net drift thus arises between releases of one and the same particle.',
   'About half of the variance in net drift (confidence intervals 0.18–0.69) thus arises between releases of one and the same particle; on log ε the ICC is 0.33, and within shape classes it ranges from −0.06 (half cylinders) and 0.15 (box prisms) to 0.46–0.53 (cylinders, wedge prisms, disks).')
p_ans = fp('The answer is therefore mixed, and it follows the decoupling of Section 3.4')
sp(p_ans, 'The answer is therefore mixed, and it follows the decoupling of Section 3.4. How fast a particle moves, vertically and horizontally, is set by the particle and recurs at every release; how far it ends up to the side is only weakly repeatable. Two mechanisms are compatible with this result. The drift may accumulate from an unsteady lateral motion whose phase and direction depend on small differences in the initial conditions; or a shape whose centre of pressure is displaced from its centre of mass, such as a wedge or a half cylinder, may experience a steady lift whose direction is set by the orientation adopted after release, in which case the magnitude of the drift would recur and only its direction would vary. The persistent one-sided drift of the wedge prisms within a descent (Section 3.2) and their within-shape ICC of 0.52 favour the second mechanism for that shape; the low ICC of the half cylinders and box prisms favours the first for those. The release conditions contribute: the drift gradient correlates with the radial offset of the release from the column axis (Spearman ρ = 0.34, p < 10⁻⁸; median offset 3.2 cm, 90th percentile 8.8 cm), but its direction is not preferentially outward (56% of the runs, p = 0.08) and 90% of the runs stay within half the column radius of the axis, so this is a release effect, not a wall effect. Two consequences follow. A single release per particle measures w and V adequately but gives one draw from a broad distribution of δ, so drift statistics must be built over ensembles of releases; and a transport model represents the net drift better as a random lateral displacement whose variance depends on shape than as a deterministic correction per particle. The pairing failures do not bias these statistics: the single-view lateral drift of the 316 unpaired releases has the same distribution as that of the paired ones (median single-axis ε of 0.022 against 0.020, 90th percentile 0.080 for both), and the pairing yield is 38–52% for every shape.')
# ================================================================= 3.6 drag -> supplement; 3.7 -> 3.6; 3.8 removed
h36 = fp('3.6. Drag coefficient'); drag_par = next_els(h36, 1)[0]; DRAG_EL = copy.deepcopy(drag_par); body.remove(drag_par); dp(h36)
h38 = fp('3.8. Comparison with environmental particles'); p38 = next_els(h38, 1)[0]; body.remove(p38); dp(h38)
sp(fp('3.7. Machine-learning prediction of the settling velocity'), '3.6. Machine-learning prediction of the settling velocity')
sp(fp('The ensemble model reached a cross-validated R² of 0.859 ± 0.033'),
   'The ensemble model reached a cross-validated R² of 0.859 ± 0.033 (mean ± SD over five random folds; 0.860 ± 0.007 over five fold assignments; pooled out-of-fold R² 0.87) on the 240 particles with 9 geometric features (Table 5), with a root-mean-square error of 1.51 cm/s and a mean absolute percentage error of 14%. Three checks put this figure in its place. First, the 16 spheres, which settle fastest, widen the velocity range: scored without them, the same predictions give R² = 0.79 at an unchanged percentage error (15%). Second, selecting the hyperparameters and the ensemble weight inside each fold (nested cross-validation, Section 2.5) leaves the result unchanged (0.860 ± 0.047). Third, and decisive, the batch-mean predictor of Section 2.5, which uses no geometry at all, scores R² = 0.853 ± 0.005 over the same five fold assignments (pooled 0.857), so the ensemble improves on it by 0.010 ± 0.005. Within the sampled batches the geometric features recover what the batch identity already carries, and almost nothing more. Fig. 6 shows the predicted versus measured settling velocities and the feature importances.')
sp(fp('As Fig. 6A shows, the model reproduces the overall settling-velocity trends'),
   'As Fig. 6A shows, the model reproduces the overall settling-velocity trends across the shapes, and 77% of the cross-validated predictions fall within the ±20% band; it predicts box prisms best (mean absolute percentage error of 6%) and cubes and disks worst (21–22%), groups in which particles of similar geometry produced a wide range of measured velocities. Grouped permutation importance (Section 2.5) attributes the out-of-fold R² to the derived geometric quantities (drop of 0.55 ± 0.17 when shuffled) and the three dimensions (0.46 ± 0.14), with density (0.11 ± 0.04) and the categorical shape code (0.02 ± 0.01) far behind; the impurity-based ranking of Fig. 6B agrees. The low weight of the shape code shows only that the dimensions and the derived quantities already identify the shape, as they identify the batch.')
sp(fp('Adding the 3D trajectory features (δ*, φ, ε) did not improve'),
   'Adding the 3D trajectory features (δ*, φ, ε) did not improve the cross-validated performance (R² = 0.724 ± 0.082 against 0.756 ± 0.041 on the 161 particles with reconstructions, same folds; Table 5), a difference within one fold standard deviation, while the training R² rose and the overfit gap grew from 0.118 to 0.166. The test cannot separate redundancy from noise, because δ* and ε vary strongly between releases of the same particle (Section 3.5); it shows only that the trajectory metrics add nothing detectable at this sample size. Adding the repeatable metrics V and σ raises the R² to 0.80 ± 0.17 (one fold fails), but V scales with w itself (Spearman ρ = 0.72) and is measured in the same descents, so it acts as a proxy for the target rather than as an independent predictor; σ alone adds nothing (0.74).')
p_gen = fp('How far the model generalises depends on what is held out')
rp(p_gen, 'Qian et al. (2024) and Zhang and Choi (2025) reached comparable within-sample accuracy for MP settling from morphological descriptors; the batch-held-out test reported here is the stricter one, and we recommend it for any ML settling model trained on fabricated or sieved particle populations.',
   'Formulas developed for MPs (Khatmullina and Isachenko, 2017; Waldschläger and Schüttrumpf, 2019; Yu et al., 2022) take inputs that our particle records do not all provide and were not evaluated here; Dietrich (1982) serves as the sediment reference. Qian et al. (2024) and Zhang and Choi (2025) reached comparable within-sample accuracy for MP settling from morphological descriptors, and Rahman et al. (2026) likewise found ensemble regressors the most accurate for solid particles; their training sets pool particles of diverse origin, which is the remedy that the batch-held-out result points to, and we recommend that test for any ML settling model trained on fabricated or sieved populations.')
dp(fp('A complementary question is whether a single scalar shape descriptor'))
rp(p_gen, 'Rebuilding the disk features from the mass-based volume (Section 2.4) leaves the cross-validated R² unchanged (0.859 ± 0.035).',
   'Rebuilding the disk features from the mass-based volume (Section 2.4) leaves the cross-validated R² unchanged (0.859 ± 0.035). A single scalar shape descriptor recovers part of what the full geometry carries (R² = 0.74 with the volume-equivalent diameter and density alone, 0.79 with the Corey shape factor added, 0.86 with the full set), differences of the order of one fold standard deviation that, since the full set also identifies the batch, measure batch identification as much as shape physics.')
# Table 5: add rows
t5 = doc.tables[4]; last = t5.rows[-1]._tr
for vals in [['Batch-mean predictor (240)', '240', '0', '0.853', '0.005', '–', '–'], ['Ensemble, batches held out (240)', '240', '9', '0.24*', '–', '–', '–'], ['Dietrich (1982) formula, no fitting (240)', '240', '–', '0.33*', '–', '–', '–']]:
    tr = copy.deepcopy(last); last.addnext(tr); last = tr
    for cell, v in zip(Table(t5._tbl, t5._parent).rows[-1].cells, vals):
        runs = cell.paragraphs[0].runs; runs[0].text = v
        for x in runs[1:]: x.text = ''
rp(fp('Table 5 ML model performance comparison.'), 'Table 5 ML model performance comparison.', 'Table 5 ML model performance. CV R²: mean over five random folds (Std: standard deviation over the folds; for the batch-mean predictor, over five fold assignments); Train R²: fit to the training folds; Overfit: Train R² − CV R². *Pooled out-of-fold R².')

# ================================================================= 4. implications
sp(fp('The 3D settling dynamics documented here bear on MP transport modelling in four ways.'), 'The 3D settling dynamics documented here bear on MP transport modelling in three ways.')
sp(fp('First, in still water the particles moved sideways at about a quarter of their settling velocity'),
   'First, the lateral drift is a measurement finding whose transport relevance is limited. In still water the particles moved sideways at 23% of their settling velocity, but most of this motion was oscillatory, and the net drift amounted to 6% of the vertical travel (ε = 0.056), reaching 29% in the extreme and varying between releases of one particle (Section 3.5). In an axisymmetric column no direction is preferred, so over an ensemble this drift acts as a lateral dispersion of about εz for a descent z, 6 cm per metre. In a river 1 m deep with a shear velocity u* of 0.05 m/s, a transverse mixing coefficient of 0.15·h·u* for a straight channel (Fischer et al., 1979; 0.4–0.8·h·u* in natural channels) spreads a particle by roughly 0.4 m during the 10 s it needs to settle at 10 cm/s, so the shape-induced dispersion is negligible against turbulence; moreover, particles with w = 3.6–26.8 cm/s have Rouse numbers above 2.5 for any u* below 0.1 m/s and travel as bed load, not in suspension. The dispersion exceeds turbulent mixing only where u* falls below about 1 mm/s, in the interior of a stratified lake or a settling pond, and there it can be added to a one-dimensional settling model as a random displacement of variance proportional to ε² and the square of the settling depth; whether it grows ballistically or diffusively beyond the 28.5 cm window cannot be decided from these data.')
sp(fp('Second, the decoupling of tortuosity from drift means that the two components'),
   'Second, the decoupling of tortuosity from drift means that the two components of non-vertical settling need separate parameters. Flat particles, the disks here, oscillate with small amplitude and high frequency about a nearly vertical path and settle slowly; their long residence time in the water column follows from their low settling velocity, not from the length of their path, and it is the settling velocity that a transport model must carry. Asymmetric particles, the wedge prisms and cylinders, drift to one side within a descent; their lateral displacement is the quantity that governs where they deposit. Because both behaviours depend on shape, the shape composition of the MP input to a water body matters as much as its mass flux (Chifflard et al., 2024; Murphy-Hagan et al., 2025). The particles studied here are regular solids of 1.8–9.3 mm, and the dataset is complementary to the environmental 3D dataset of Lofty et al. (2026), whose particles (0.40–1.86 mm, Re_{p} = 2–55) begin where ours end (Supplementary Text S5); whether weathered fragments, films, and fibres of the sizes that dominate environmental counts behave in the same way is a question for particles that overlap that range, which ours do not.')
dp(fp('Third, the drag factors of Section 3.6 (1.5–3.8 relative to the volume-equivalent sphere)'))
sp(fp('Finally, the machine-learning test sets a limit on geometric prediction'),
   'Third, the machine-learning test bounds what geometry adds within a design of this kind. The 240 particles come from 21 production batches of similar nominal geometry, so geometry and batch identity are nearly interchangeable: geometric features predict the settling velocity within the sampled batches as well as the batch mean does, and for a new batch the error rises to that of an explicit formula or beyond. For this design, particle-characterisation data alone do not replace settling measurements of a new population; a predictor meant for environmental samples needs training data that span their shapes, sizes, and materials, as the pooled literature datasets of Qian et al. (2024) and Zhang and Choi (2025) do, and should be validated with whole populations held out.')
# ================================================================= 5. conclusions
sp(fp('We measured the 3D settling of 240 controlled-geometry micro- and mesoplastic particles'),
   'Replicate releases of 161 controlled-geometry particles show that the settling velocity and the horizontal velocity are properties of the particle (ICC 0.86 and 0.84), whereas the net lateral drift is only weakly repeatable (0.41–0.43) and must be characterised over ensembles of releases. The particles move sideways at a quarter of their settling velocity, but the net drift is 6% of the descent, negligible against turbulent mixing in rivers. Disks oscillate with small amplitude and high frequency and barely drift; wedge prisms and cylinders drift with little oscillation; tortuosity and drift are decoupled. Geometry predicts the settling velocity within the sampled batches no better than the batch mean and fails for new batches.')
# ================================================================= back matter
sp(fp('All experimental data, particle tracking algorithms, ML models, and analysis code are publicly available'),
   'The trajectory and settling-velocity data, the tracking and analysis code, the fold assignments and random seeds of the machine-learning analysis, and the scripts that reproduce every number reported in this article are available from the corresponding author on reasonable request.')
sp(fp('Supplementary Texts S1–S5, Tables S1–S4, and Figs. S1–S4 accompany this article.'), 'Supplementary Texts S1–S5, Tables S1–S6, and Figs. S1–S4 accompany this article.')
# ================================================================= cross-references
def global_replace(old, new):
    n = 0
    for p in list(doc.paragraphs):
        if old in p.text: rp(p, old, new, count=p.text.count(old)); n += 1
    H.LOG.append(f'global {old!r} -> {new!r}: {n}')
global_replace('(Table 5) leave room', '(Table 4) leave room')
for p in list(doc.paragraphs):
    if 'confidence intervals (Table 5)' in p.text: rp(p, 'confidence intervals (Table 5)', 'confidence intervals (Table 4)')
global_replace('Section 3.6)', 'Supplementary Text S4)')
global_replace('Section 3.7', 'Section 3.6')
global_replace('Rep = ', 'Re_{p} = ')
global_replace('exact permutation p (20,000 permutations)', 'Monte Carlo permutation p (20,000 permutations)')
global_replace('largely non-repeatable (Section 3.5)', 'only weakly repeatable (Section 3.5)')
# Table 2: add phi_x and sigma/Deq columns after phi
t2 = doc.tables[1]
order = ['Box Prism', 'Cube', 'Cylinder', 'Disk', 'Half Cyl.', 'Wedge Prism', 'All shapes']
keymap = {'Box Prism': 'BSP', 'Cube': 'Cube', 'Cylinder': 'Cyl', 'Disk': 'Disk', 'Half Cyl.': 'HC', 'Wedge Prism': 'WSP', 'All shapes': 'All'}
tblGrid = t2._tbl.find(qn('w:tblGrid')); gcols = tblGrid.findall(qn('w:gridCol'))
for extra in range(2):
    gc = copy.deepcopy(gcols[5]); gcols[5].addnext(gc)
for ri, row in enumerate(t2.rows):
    tcs = row._tr.findall(qn('w:tc')); src = tcs[5]
    for extra in range(2):
        tc = copy.deepcopy(src); tcs[5 + extra].addnext(tc); tcs = row._tr.findall(qn('w:tc'))
    cells = row.cells; name = cells[0].text.strip()
    if ri == 0: vals = ['φ_{x} (%)', 'σ/D_{eq}']
    else:
        k = keymap[name]; vals = [f'{col_x[k][0]:.2f}±{col_x[k][1]:.2f}', f'{col_s[k][0]:.2f}±{col_s[k][1]:.2f}']
    for j, v in zip((6, 7), vals):
        par = cells[j].paragraphs[0]; H.doc = doc
        for r_ in par.runs[1:]: r_.text = ''
        par.runs[0].text = ''
        anchor = par.runs[0]._element
        for el in H.make_runs(par.runs[0], v): anchor.addnext(el); anchor = el
        par._element.remove(par.runs[0]._element)
rp(fp('Table 2 3D settling metrics by particle shape.'), 'Table 2 3D settling metrics by particle shape.', 'Table 2 3D settling metrics by particle shape (particle-level means ± SD; φ unsmoothed, φ_{x} the noise-corrected excess and σ/D_{eq} the relative oscillation amplitude of Section 2.4; Re_{p} on D_{eq}).')
doc.save(DST)

# ================================================================= supplement
s = Document(SUP_SRC); H.doc = s
sb = s.element.body; sect = sb[-1]
title = [p for p in s.paragraphs if p.text.startswith('Three-dimensional settling kinematics')][0]
title.runs[0].text = doc.paragraphs[0].text
for x in title.runs[1:]: x.text = ''
def s_find(start): return [p for p in s.paragraphs if p.text.startswith(start)][0]
def s_new_after(anchor_par, template_par, markup):
    el = copy.deepcopy(template_par._element); anchor_par._element.addnext(el); p = Paragraph(el, template_par._parent); sp(p, markup); return p
heading_tpl = s_find('Text S1.'); cap_tpl = s_find('Table S2'); body_tpl = s_find('The 3D trajectories are obtained')
# Text S1: sync paragraph and openings
p_sync = s_find('Synchronisation test.')
sp(p_sync, 'Synchronisation test. The cameras are not hardware-triggered; the two z-traces, aligned at the window entry, diverge at the exit by a median of 1.6 cm (5.6% of the window; 90th percentile equivalent to 45 frames), linearly in time, which indicates a scale or trimming difference between the recordings rather than clock drift. The views are paired on the normalised vertical position, so a pairing error acts on the horizontal metrics as a phase shift between x and y. As an upper bound we converted each run\'s divergence to frames (median 9), shifted the ANG track by that amount in both directions against the MAK track, and recomputed the metrics for all 293 runs: V changes by a median of 2.8% (90th percentile 11.6%), φ by 3.6% (17.8%), ε by 6.9% (40.5%), and σ by 9.7% (42.8%); a ±1-frame shift changes them by 0.7–1.5%. The per-run values are available on request. The second half of the window gives 0.99 of the settling velocity of the first half at the median (interquartile range 0.97–1.01), so the particles are at terminal velocity.')
p_refr = s_find('The 3D trajectories are obtained')
rp(p_refr, 'well below the run-to-run variability quantified above.', 'well below the run-to-run variability quantified in Section 2.3 of the main text.')
rp(p_refr, 'run-to-run velocity variability quantified above', 'run-to-run velocity variability quantified in Section 2.3 of the main text')
rp(p_refr, 'validate the model: the image of a 9.1 mm sphere is 1.23–1.30 times wider than tall, and this ratio varies with the depth recorded by the other camera at 0.014–0.023 per cm, against a predicted 0.023 per cm (r = −0.95 for the 9.1 mm spheres in one view).',
   'validate the model: the image of a 9.1 mm sphere is 1.23–1.30 times wider than tall, and this ratio varies with the depth recorded by the other camera at 0.014–0.023 per cm, against a predicted 0.023 per cm (r = −0.95 for the 9.1 mm spheres in one view). Motion blur at the 1/100 s exposure elongates the sphere image vertically by 1–2.7 mm at 10–27 cm/s, which lowers the measured width-to-height ratio and makes this check conservative; the correction itself does not depend on it, because the centroid of a symmetric blur is unbiased. No calibration target was imaged in the water; lens distortion is therefore not separately quantified, but the particle-based vertical scale of each recording absorbs any uniform scale error.')
# Table S1 rows: rebuild
tS1 = s.tables[0]  # after v15 reorder, Table S1 (budget) is the first table in body order
for row in list(tS1.rows)[1:]: tS1._tbl.remove(row._tr)
rows = [["Pixel scale: particle's own 28.5 cm travel; truncated frames", 'all metrics', '≤ 1.2%', 'z travel ≥ 28.2 cm in every run'],
        ['Inter-camera scale/trimming difference (z-divergence 5.6%)', 'V, σ, δ, ε, φ', '≈ 4% per camera', 'linear growth of the z-divergence'],
        ['Position of the column axis in the image (±2 cm)', 'V, σ, δ, ε, φ', '±3.6%', 'magnification slope 0.023 per cm'],
        ['Camera synchronisation (shift = each run\'s divergence, median 9 frames)', 'V / φ / ε / σ', '2.8 / 3.6 / 6.9 / 9.7% (median; upper bound)', '293-run shift test'],
        ['Neglected wall (1 cm, n = 1.49)', 'V, σ, δ, ε, φ', '−0.3%', 'two-interface ray trace'],
        ['Camera distance (±5 cm)', 'V, σ, δ, ε, φ', '±0.1%', 'ray-tracing model'],
        ['Refraction model: eight runs with on-axis fallback', 'V, σ, δ, ε, φ', '8 of 293 runs', 'restored position implausibly near the wall'],
        ['Motion blur (1/100 s)', 'sphere validation only', '1–2.7 mm vertical elongation', 'centroid unbiased'],
        ['Centroid noise (0.14–0.24 mm per axis)', 'V; φ', '+10% on V (removed by smoothing); φ floor 1.9–9.2% by shape (Table S6)', 'Section 2.4'],
        ['Combined systematic (quadrature)', 'V; σ, ε', '≈ 6%; ≈ 10–11%', ''],
        ['Run-to-run variability (not measurement)', 'w; V', '6%; 9% within-particle CV', 'Table 4']]
hdr_tr = tS1.rows[0]._tr; cell_run_tpl = s.tables[1].rows[1].cells[0].paragraphs[0].runs[0]
last = hdr_tr
for rw in rows:
    tr = copy.deepcopy(hdr_tr); last.addnext(tr); last = tr
    for cell, v in zip(Table(tS1._tbl, tS1._parent).rows[-1].cells, rw):
        par = cell.paragraphs[0]
        for r_ in par.runs: r_.text = ''
        run = par.add_run(v); rpr = cell_run_tpl._element.find(qn('w:rPr'))
        if rpr is not None: run._element.insert(0, copy.deepcopy(rpr))
# Text S4: prepend the former main-text drag paragraph, resolve the sphere sentence, add Table S5 (spheres)
h4 = s_find('Text S4.'); sp(h4, 'Text S4. Exploratory drag analysis: enhancement factors, density restriction, and reference spheres')
drag_main = copy.deepcopy(DRAG_EL); h4._element.addnext(drag_main); pdm = Paragraph(drag_main, h4._parent)
rp(pdm, 'Supplementary Fig. S3 plots the drag coefficient', 'The densities were measured for this analysis alone, and it is exploratory: Fig. S3 plots the drag coefficient')
rp(pdm, 'and report them as indicative.', 'and report them as indicative; with nominal polymer densities in place of the caliper values the volumes, d_{v}, and Reynolds numbers would also change, so the 30% sensitivity quoted below is itself approximate.')
rp(pdm, 'corresponds to a drag coefficient of 0.93 on the projected face area, the plateau expected for a bluff plate at these Reynolds numbers (Clift et al., 1978).',
   'corresponds to a drag coefficient of 0.93 on the projected face area, 20% below the value of 1.17 that Clift et al. (1978) give for a disk normal to the flow at these Reynolds numbers, a shortfall within the density uncertainty; because the factors are referenced to the sphere curve at the Reynolds number on d_{v}, they vary with Re_{p} by construction, and 15 of the 234 retained runs fall below 1.')
rp(pdm, 'The 16 reference spheres, timed line to line, give a median measured-to-predicted velocity ratio of 1.04 against the sphere drag curve, but individual spheres scatter between 0.71 and 1.50, more than the run-to-run variability of Section 2.3 explains; the printed resin spheres may contain voids, and we use them only for this median check.',
   'The 16 reference spheres (Table S5), timed line to line, give a median measured-to-predicted velocity ratio of 1.04 against the sphere drag curve with their caliper densities, but the two print sizes separate (1.36 for the 6.3-mm and 0.88 for the 9.1-mm spheres) and individual ratios span 0.71–1.50. With the density of the resin cubes (1,150 kg/m³) for all spheres the two sizes agree (medians 1.08 and 1.04; overall 1.07), which identifies the caliper densities of the spheres as the main source of the split; the remaining spread (0.72–1.35) comes from six spheres whose line-to-line records contain outliers at about half the modal velocity (standard deviations of 5–8 cm/s), timing failures rather than hydrodynamics. The spheres therefore validate the velocity measurement at the 10% level once the density is fixed, and we use them only for this check.')
p_old_s4 = s_find('Fig. S3 plots the drag coefficient CD against Rep for the 293 reconstructed runs')
rp(p_old_s4, 'Fig. S3 plots the drag coefficient', 'In more detail, Fig. S3 plots the drag coefficient')
p_sph_old = s_find('The sphere specimens provide an absolute check')
sp(p_sph_old, 'Table S5 lists the reference spheres: diameter, caliper density, number of accepted line-to-line records, mean and standard deviation of the measured settling velocity, the terminal velocity predicted from the sphere drag curve with the caliper density, and the measured-to-predicted ratio with the caliper density and with the resin density of the cubes.')
sph = pd.read_csv('sphere_table_v16.csv')
capS5 = s_new_after(p_sph_old, cap_tpl, 'Table S5 Reference spheres (resin, two print sizes). w: mean ± SD of the accepted line-to-line velocities (n records); w_{pred}: terminal velocity from the sphere drag curve (Clift et al., 1978) with the caliper density; ratio: w/w_{pred} with the caliper density and with ρ = 1,150 kg/m³.')
hdr = ['Batch', 'Code', 'd (mm)', 'ρ caliper (kg/m³)', 'n', 'w (cm/s)', 'w_{pred} (cm/s)', 'Ratio (caliper ρ)', 'Ratio (ρ = 1,150)']
tS5 = s.add_table(rows=1 + len(sph), cols=len(hdr)); tS5.style = s.tables[1].style; tS5.autofit = False
widths = [2.6, 1.3, 1.3, 2.2, 0.8, 2.4, 2.0, 1.9, 1.9]
for j, wdt in enumerate(widths): tS5.columns[j].width = Cm(wdt)
head_run = s.tables[1].rows[0].cells[0].paragraphs[0].runs[0]
def fill(cell, text, tpl):
    par = cell.paragraphs[0]
    for part in re.split(r'(_\{[^}]*\})', str(text)):
        if not part: continue
        sub = part.startswith('_{'); run = par.add_run(part[2:-1] if sub else part)
        rpr = tpl._element.find(qn('w:rPr'))
        if rpr is not None: run._element.insert(0, copy.deepcopy(rpr))
        if sub: run.font.subscript = True
for j, h_ in enumerate(hdr): fill(tS5.rows[0].cells[j], h_, head_run)
for i, r_ in enumerate(sph.itertuples(), 1):
    vals = ['6.3 mm' if r_.a < 7 else '9.1 mm', r_.code, f'{r_.a:.1f}', f'{r_.density:.0f}', f'{int(r_.n_exp)}', f'{r_.w_corr:.1f} ± {0 if pd.isna(r_.w_std) else r_.w_std:.1f}', f'{r_.w_pred_cal:.1f}', f'{r_.ratio_cal:.2f}', f'{r_.ratio_resin:.2f}']
    for j, v in enumerate(vals): fill(tS5.rows[i].cells[j], v, cell_run_tpl)
for row in tS5.rows:
    for j, wdt in enumerate(widths): row.cells[j].width = Cm(wdt)
tS5._tbl.tblPr.append(tS5._tbl.tblPr.makeelement(qn('w:tblLayout'), {qn('w:type'): 'fixed'}))
capS5._element.addnext(tS5._tbl)
# Table S6: tortuosity decomposition by shape, appended at the end (after Fig. S4 caption)
tabA = pd.read_csv('tortuosity_null_v16.csv'); tabA['pid'] = tabA.key.str.split('|').str[:2].str.join('|')
pa2 = tabA.groupby(['pid', 'shape'], as_index=False).mean(numeric_only=True); g = pa2.groupby('shape')
capS6 = s.add_paragraph(style=cap_tpl.style); el = copy.deepcopy(cap_tpl.runs[0]._element); capS6._element.append(el)
sp(Paragraph(capS6._element, capS6._parent), 'Table S6 Tortuosity decomposition by shape (particle-level means over the 161 particles). Step: vertical advance per frame; noise: centroid noise per axis; φ: unsmoothed tortuosity; φ_{null}: tortuosity of a straight line with the run\'s own length, speed, and noise; φ_{floor} = φ_{sim} − φ_{0.5} (Section 2.4); φ_{x} = φ − φ_{floor}; φ_{0.5}: tortuosity of the path smoothed over 0.5 s; σ/D_{eq}: relative oscillation amplitude; f: dominant frequency of the detrended horizontal coordinates (median); St = f·D_{eq}/w (median).')
hdr6 = ['Shape', 'n', 'w (cm/s)', 'Step (mm)', 'Noise (mm)', 'φ (%)', 'φ_{null} (%)', 'φ_{floor} (%)', 'φ_{x} (%)', 'φ_{0.5} (%)', 'σ/D_{eq}', 'f (Hz)', 'St']
tS6 = s.add_table(rows=1 + 6 + 1, cols=len(hdr6)); tS6.style = s.tables[1].style
for j, h_ in enumerate(hdr6): fill(tS6.rows[0].cells[j], h_, head_run)
names = {'BSP': 'Box prism', 'Cube': 'Cube', 'Cyl': 'Cylinder', 'Disk': 'Disk', 'HC': 'Half cyl.', 'WSP': 'Wedge prism'}
for i, (sname, x) in enumerate(g, 1):
    vals = [names[sname], f'{len(x)}', f'{x.w.mean():.1f}', f'{x.step_mm.mean():.2f}', f'{x.sig_mm.mean():.2f}', f'{x.phi_raw.mean():.1f}', f'{x.phi_null.mean():.1f}', f'{x.phi_floor.mean():.1f}', f'{x.phi_excess.mean():.1f}', f'{x.phi_smooth.mean():.1f}', f'{x.sigma_over_deq.mean():.2f}', f'{x.f_dom.median():.2f}', f'{x.St.median():.3f}']
    for j, v in enumerate(vals): fill(tS6.rows[i].cells[j], v, cell_run_tpl)
x = pa2; vals = ['All shapes', f'{len(x)}', f'{x.w.mean():.1f}', f'{x.step_mm.mean():.2f}', f'{x.sig_mm.mean():.2f}', f'{x.phi_raw.mean():.1f}', f'{x.phi_null.mean():.1f}', f'{x.phi_floor.mean():.1f}', f'{x.phi_excess.mean():.1f}', f'{x.phi_smooth.mean():.1f}', f'{x.sigma_over_deq.mean():.2f}', f'{x.f_dom.median():.2f}', f'{x.St.median():.3f}']
for j, v in enumerate(vals): fill(tS6.rows[7].cells[j], v, cell_run_tpl)
# openings and cross-references in the supplement
for start, old, new in [('The preceding sections showed', 'The preceding sections showed', 'Sections 3.3–3.5 of the main text showed'),
                        ('This subsection presents no new measurements', 'This subsection presents no new measurements; it situates the results above (Sections 3.1–3.8) within', 'This text presents no new measurements; it situates the main results within'),
                        ('Fig. S2.', 'Figs. 2–9', 'Figs. 2–5')]:
    for p in s.paragraphs:
        if p.text.startswith(start) and old in p.text: rp(p, old, new); break
for p in list(s.paragraphs):
    for old, new in [('Section 3.8', 'Text S4'), ('Section 3.7', 'Section 3.6'), ('Section 3.6', 'Text S4'), ('Section 3.3.1', 'Section 3.3')]:
        if old in p.text and not p.text.startswith('Text S'): rp(p, old, new, count=p.text.count(old))
# Table S4 cells: Section 3.8 -> Text S4; Measured -> caliper; Re basis
for t in s.tables:
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for old, new in [('(Section 3.8)', '(Text S4)'), ('Measured from mass and caliper volume (1,007–1,496 kg/m³)', 'Caliper-based (mass over caliper volume; 1,007–1,496 kg/m³, uncertain by 20–30%)'), ('87–2,467', '87–2,467 (on D_{eq})')]:
                    if old in p.text: rp(p, old, new)
s.save(SUP_DST)
print('\n'.join(H.LOG)); print('saved', DST, SUP_DST)
