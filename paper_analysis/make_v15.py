#!/usr/bin/env python3
"""v14 -> v15 (lab-free path after the 5-persona premortem, 2026-10-09).
Main text cut to ~8k words; old 3.6, 3.7, 3.10, Figs. 6/7/8/10 and Table 5 move to the supplement; Table S3 becomes Table 3;
drag reduced to one paragraph; ML reframed against the batch-mean predictor; uncertainty budget (Table S1); numbers reconciled.
Numbers from premortem_numbers_v15.py / confounding_check_v13.py."""
import copy, io, re
import numpy as np, pandas as pd
from docx import Document
from docx.shared import Cm
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.table import Table
import docx_edit_helpers as H

SRC, DST = 'Manuscript_WaterResearch_v14.docx', 'Manuscript_WaterResearch_v15.docx'
SUP_SRC, SUP_DST = 'Supplementary_Tables_S1_S3_v14.docx', 'Supplementary_Material_v15.docx'
doc = Document(SRC); H.doc = doc
fp, rp, sp, dp = H.find_par, H.replace_in_par, H.set_par, H.delete_par
body = doc.element.body

def par_index(p):
    return [i for i, e in enumerate(body) if e is p._element][0]
def next_elements(p, n):
    """n body elements following paragraph p (any type)"""
    i = par_index(p); return list(body[i + 1:i + 1 + n])
def image_blob(p_el):
    blip = p_el.find('.//' + qn('a:blip'))
    rid = blip.get(qn('r:embed')); part = doc.part.related_parts[rid]; return part.blob
def new_par_after(anchor_el, template_par, markup):
    el = copy.deepcopy(template_par._element); anchor_el.addnext(el)
    p = Paragraph(el, template_par._parent); sp(p, markup); return p
def new_par_before(anchor_el, template_par, markup):
    el = copy.deepcopy(template_par._element); anchor_el.addprevious(el)
    p = Paragraph(el, template_par._parent); sp(p, markup); return p

SI = {}   # material moved to the supplement: key -> dict(text=[...], images=[blobs])
normal_template = fp('Fig. 3 presents representative 3D settling trajectories')
heading_template = fp('3.4. Decoupling of tortuosity from net lateral drift')

# ======================================================================= front matter
sp(fp('Three-dimensional settling kinematics of controlled-geometry micro- and mesoplastics'),
   'Three-dimensional settling kinematics of controlled-geometry micro- and mesoplastics: repeatable velocities, non-repeatable lateral drift, and the limits of geometric prediction')
sp(fp('Net drift is redrawn at every release'), 'Net drift varies between releases of one particle (ICC 0.41–0.43); 6% of the fall')
sp(fp('Tortuosity and net drift are decoupled: disks oscillate'), 'Disks oscillate and barely drift; wedge prisms and cylinders drift one way')
sp(fp('ML predicts settling velocity within sampled batches'), 'ML equals a batch-mean predictor within batches (R²=0.86), fails on new ones (0.24)')
ABSTRACT = ('Transport models need to know how microplastic particles settle in three dimensions (3D). The few 3D studies available used environmental particles of unmeasured density, mostly released once. Here we examine the settling of 240 micro- and mesoplastic particles with controlled geometries and caliper-based densities (1,007–1,496 kg/m³) in six non-spherical shapes, released three times each. Two cameras at 90°, corrected for refraction at the column wall, yielded 293 3D trajectories for 161 particles. Repeated releases show that the settling velocity (3.6–26.8 cm/s) and the horizontal velocity are properties of the particle (intraclass correlation 0.84–0.86), whereas the net lateral drift varies from one release to the next (0.41–0.43). The particles moved horizontally at about a quarter of their settling velocity, but most of this motion was oscillatory: the net drift amounted to 6% of the vertical travel. Within print batches of one material and face size, disks settled at a third of the velocity of cubes and cylinders, oscillated about a nearly vertical path and drifted least, whereas wedge prisms and cylinders drifted to one side with little oscillation: path tortuosity and net drift are decoupled. Referenced to the volume-equivalent sphere, shape raised the drag 1.5 to 3.8 times, within a density uncertainty of up to 30%. A machine-learning ensemble trained on geometry and density reproduced the settling velocity within the sampled batches (R² = 0.86), but no better than the mean of each particle\'s batch, and failed for held-out batches (0.24); trajectory features did not improve it.')
sp(fp('Transport models need to know how microplastic particles settle'), ABSTRACT); H.LOG.append(f'abstract words {len(ABSTRACT.split())}')
rp(fp('Keywords:'), 'Lateral drift; Repeatability; Particle shape; Machine learning', 'Lateral drift; Repeatability; Particle shape; Measurement uncertainty')

# ======================================================================= introduction
sp(fp('This study asks three questions about the settling kinematics'),
   'This study asks three questions about the settling kinematics of a particle of known geometry and density. First, which trajectory quantities recur when the same particle is released again? Only a reproducible quantity can be attributed to the particle; the rest belongs to the individual descent. Second, how much of the horizontal motion accumulates as net lateral drift, and does a tortuous path imply a drifting one? Third, how far does geometry alone predict the settling velocity, within the sampled population and beyond it? For the third question we train an ensemble of a Random Forest and a single-hidden-layer neural network on nine geometric features (the three orthogonal dimensions, the material density, a categorical shape code, the volume, the surface area, the aspect ratio, and the volume-to-surface-area ratio), evaluated at the particle level with random folds, with whole production batches held out, and against a predictor that uses no geometry at all, the mean velocity of the particle\'s batch. Retraining the model with the 3D trajectory metrics as additional inputs then shows whether the measured paths carry information that the geometry does not.')

# ======================================================================= methods
rp(fp('The settling experiments are carried out in the Fluid Mechanics Laboratory'),
   'each video was trimmed to the passage of the particle between the two lines, and pixels were converted to centimetres from the vertical span of this section in each recording.',
   'each video was trimmed to the passage of the particle between the two lines, and the pixel scale of each recording was set by the particle\'s own vertical travel between them, so that the scale refers to the depth of the particle and not to the column wall.')
old_refr = fp('The 3D trajectories are obtained by combining the synchronised MAK and ANG')
SI['refraction_el'] = copy.deepcopy(old_refr._element)
sp(old_refr,
   'The 3D trajectories are obtained by combining the synchronised MAK and ANG recordings, with the vertical coordinate z averaged across the two cameras. The trajectories are aligned by normalising the vertical position to [0, 1] and interpolating onto a common grid; the orthogonal views supply complementary horizontal coordinates, x from MAK and y from ANG, so no triangulation is required. The two cameras\' independently calibrated z-traces, aligned at the window entry, diverge by a median of 1.6 cm (5.6% of the window) at the exit, and the divergence grows linearly in time, which points to a small difference in the scale or the trimming of the two recordings rather than to clock drift. Because the views are paired on the normalised vertical position, a pairing error acts on the horizontal metrics as a phase shift between x and y. We quantified its effect by shifting the ANG track by ±1 frame (0.02 s) against the MAK track and recomputing the metrics for all 293 runs: V, σ, ε, and φ change by a median of 1.5%, 1.3%, 1.0%, and 0.7% (90th percentiles below 5.1%; Supplementary Text S1). Each camera views the particle through the curved wall of the water-filled column, which acts as a cylindrical lens: it magnifies horizontal distances, by 1.29 on the axis, but not vertical ones. We corrected the horizontal coordinates with a ray-tracing model of the column (inner radius of 15 cm, camera 1.3 m from the axis, refractive index of 1.333), inverting the two views jointly at every time step because the correction of each view needs the depth supplied by the other. The recordings of the reference spheres validate the model: the image of a 9.1 mm sphere is 1.23–1.30 times wider than tall, and the ratio varies with the depth recorded by the other camera at 0.014–0.023 per cm, against a predicted 0.023 per cm. The correction lowers the horizontal metrics (V, δ, σ, ε) by about 22% and leaves w unchanged. Supplementary Text S1 gives the model, the treatment of the eight runs for which the restored position lay implausibly close to the wall, and an uncertainty budget (Table S1): the position of the column axis in the image (±2 cm) changes the horizontal metrics by ±3.6%, the neglected wall by 0.3%, and the camera distance (±5 cm) by 0.1%, so the systematic uncertainty of the horizontal metrics is about 4%, below the run-to-run variability quantified above.')
old_smooth = fp('Eq. (3) averages the instantaneous horizontal speed, so V measures all')
SI['smoothing_el'] = copy.deepcopy(old_smooth._element)
sp(old_smooth,
   'Eq. (3) averages the instantaneous horizontal speed, so V measures all of the horizontal motion, oscillatory and net alike. The net lateral velocity needs no separate symbol: it equals δ/T, where T is the transit time, and therefore εw by Eq. (5). The positions enter Eqs. (2)–(6) unsmoothed. The centroid noise, estimated from the second differences of the tracks, is about 0.16 mm per axis; because V is a rectified mean, this noise biases it upward, by about 10%: a Savitzky–Golay filter over 0.18 s lowers V from 2.39 to 2.13 cm/s at the particle level, and we report both values. The tortuosity is more sensitive, because a path length depends on the scale at which the path is resolved: the same filter lowers the median φ from 4.7% to 2.7%, wider windows lower it further without reaching a plateau, and a simulation that adds the measured centroid noise to the smoothed paths reproduces the unsmoothed φ (r = 0.98 across the 293 runs; Supplementary Table S3). The disks remain the most tortuous shape for every window tested (0.10–0.50 s), with a mean φ between 1.7 and 3.3 times that of the cylinders. The φ values reported here refer to the unsmoothed 50-fps tracks; they rank the shapes and should not be read as absolute path elongations, and the correlation analysis of Section 3.4 uses the smoothed values.')
old_dv = fp('The equivalent diameter of Eq. (1) is a geometric-mean size')
sp(old_dv,
   'The equivalent diameter of Eq. (1) is a geometric-mean size, not a volume-equivalent one: for a cube it equals the edge length, whereas the sphere of equal volume is 1.24 times wider. The force balance of Eq. (8) holds only for the volume-equivalent sphere, so the drag analysis of Section 3.6 evaluates Eq. (8), A_{eq}, and the Reynolds number with the volume-equivalent diameter d_{v} = (6V/π)^{1/3} in place of D_{eq}, where V is the particle volume from the analytical formula of each shape; the ratio d_{v}/D_{eq} is 1.24 for cubes and box prisms, 1.14 for cylinders, 0.98 for wedge prisms, and 0.91 for half cylinders. The disks are thin resin particles with face diameters of 9.07 and 6.01 mm, and the laboratory records hold only one nominal thickness for each print size (1.15 and 0.90 mm). We therefore took the volume of each disk from its mass, V = m/ρ_{resin}, where ρ_{resin} is the mean density of the resin cubes printed in the same batch (1,157 ± 5 and 1,147 ± 11 kg/m³); the mass-based volumes confirm the nominal thickness of the larger disks (1.14 ± 0.03 mm) and correct that of the smaller ones (0.84 ± 0.03 mm). Everywhere outside the drag analysis, the D_{eq} of Eq. (1) remains the size descriptor, and every Reynolds number outside Section 3.6 is evaluated on it.')
ml_m = fp('The ensemble model built predicts the terminal settling velocity')
rp(ml_m, 'The ensemble model built predicts', 'The ensemble model predicts')
rp(ml_m, 'Five-fold cross-validation measured model performance, and systematic tuning experiments selected the hyperparameters: randomised search for the Random Forest, a manual grid for the network, and a comparison of candidate weightings for the 70/30 ensemble split.',
   'Five-fold cross-validation (random folds, seed 42; the reported ± is the standard deviation over the five folds) measured model performance, and systematic tuning experiments selected the hyperparameters: randomised search for the Random Forest, a manual grid for the network, and a comparison of candidate weightings for the 70/30 ensemble split; a nested cross-validation that repeats this selection inside each fold checks the resulting optimism (Section 3.7). Two further evaluations use the same particles: grouped cross-validation that holds out whole production batches (polymer batch × shape, 21 batches), and a batch-mean predictor that assigns each validation particle the mean settling velocity of the training particles of its batch, which uses no geometry at all.')

# ======================================================================= results 3.1-3.2
rp(fp('Table 1 summarises the geometric properties of the 161 particles'), 'The equivalent diameters ranged from 1.84 to 9.25 mm (mean 4.62 ± 2.01 mm).', 'The equivalent diameters of this subset ranged from 1.84 to 9.25 mm (mean 4.62 ± 2.01 mm, against 4.71 ± 2.04 mm for all 240 particles).')
rp(fp('Table 1 summarises the geometric properties of the 161 particles'), '(Tables 1–2; Figs. 3–8)', '(Tables 1–2; Figs. 3–5)')
rp(fp('Table 1 summarises the geometric properties of the 161 particles'), 'served as a reference for the settling-velocity measurement (Section 3.8)', 'served as a reference for the settling-velocity measurement (Section 3.6)')
rp(fp('Half cylinders occupy an intermediate position'), 'a behaviour most likely tied to the asymmetric mass distribution of the half-circular cross-section',
   'a behaviour most likely tied to the asymmetry of the half-circular cross-section, which displaces the centre of pressure from the centre of mass')

# ======================================================================= 3.3 merged with 3.3.1
sp(fp('3.3. Drift and tortuosity analysis'), '3.3. Shape, size, and density effects on the settling metrics')
sp(fp('Several patterns emerge from Fig. 4 and Table 2'),
   'Several patterns emerge from Fig. 4 and Table 2, but one caution comes first. The design is not factorial: shape, size, and density are only partly crossed (Fig. 2A), so the shape means of Table 2 mix the three effects. In the sample the cylinders settle fastest (w = 11.32 ± 3.92 cm/s) because they are also the largest and densest class: within the cylinders w rises with D_{eq} (Spearman ρ = 0.45), and the 13 small, light cylinders (D_{eq} ≤ 5.5 mm, ρ_{p} ≤ 1,250 kg/m³) settle at a median of 6.5 cm/s against 11.9 cm/s for the other 39. The disks are the slowest (w = 5.80 ± 0.69 cm/s) by any comparison; they settle face-down (Section 2.2), and most of their excess drag is the face area they present (Section 3.6). Despite their complex trajectories, the disks also show the smallest velocity spread (std = 0.69 cm/s): the oscillations reshape the path, but not the average rate of descent.')
p331 = fp('The design is not factorial: shape, size, and density are only partly crossed (Fig. 2A), so the shape means of Table 2 mix the three effects. Three comparisons')
h331 = fp('3.3.1. Separating shape from size and density')
sp(p331,
   'Three comparisons separate shape from size and density. First, the resin print batches contain cubes, cylinders, and disks of the same nominal face size, printed from the same material on the same printer (Table 3); the disks have about one-tenth of the volume of the cubes, so the comparison holds material and fabrication fixed, not submerged weight. In both batches the disks settle at about a third of the velocity of the cubes and cylinders, follow paths about 2.4 times as tortuous, and drift least (exact permutation p ≤ 0.002 for w, V, and φ in both batches; for ε, p < 10⁻⁴ in the 9-mm batch and 0.20 in the 6-mm batch). Second, within a window of matched size and density (D_{eq} = 2.5–5.5 mm, ρ_{p} = 1,050–1,250 kg/m³; 65 particles of five shapes, no disks), the settling velocity still differs between shapes (Kruskal–Wallis p = 2 × 10⁻⁴), but the order changes: box prisms (median 9.2 cm/s) settle faster than cylinders (6.4 cm/s), half cylinders, and wedge prisms (Holm-adjusted Mann–Whitney p ≤ 0.007), the cube–cylinder difference (10.0 against 6.4 cm/s) does not survive the correction (p = 0.16), and the tortuosity no longer differs among these five shapes (p = 0.86). Third, a regression of log w on log D_{eq} and ρ_{p} over all 161 particles leaves the shape effect intact: adding the shape class raises the R² from 0.18 to 0.54 (F-test, p < 10⁻¹⁵), and the same holds for V, φ, and ε (p < 10⁻⁶). The contrasts on which the following sections build, the slow, oscillating, non-drifting disks and the dependence of w, V, and ε on shape, survive each control; the ranking of the other shapes in Table 2 does not.')
# move the three-controls paragraph directly after the first paragraph of 3.3, then delete the 3.3.1 heading
first33 = fp('Several patterns emerge from Fig. 4 and Table 2')
first33._element.addnext(p331._element); dp(h331)
rp(fp('The drift-gradient distributions (Fig. 4E) are broadly similar'),
   'cylinders settle faster than disks (adjusted p < 10⁻⁴; within the same resin batches, by a factor of about three, Section 3.3.1)',
   'cylinders settle faster than disks (adjusted p < 10⁻⁴; within the same resin batches, by a factor of about three, Table 3)')
rp(fp('Across all shapes, the horizontal velocity V averaged'),
   'Across all shapes, the horizontal velocity V averaged 2.39 ± 1.22 cm/s (Table 2), or 26% of the mean settling velocity. Most of this motion is oscillatory.',
   'Across all shapes, the horizontal velocity V averaged 2.39 ± 1.22 cm/s (Table 2), or 26% of the mean settling velocity; with the tracking noise removed by smoothing (Section 2.4) it is 2.13 ± 1.24 cm/s, or 23%. Most of this motion is oscillatory.')

# ======================================================================= 3.4 decoupling
p_corr = fp('The Pearson correlation between φ and δ* is weak')
rp(p_corr, 'The Pearson correlation between φ and δ* is weak: r = −0.24 (p < 10⁻⁴) across the 293 experiments and r = −0.21 (p = 0.008) at the level of the 161 unique particles, where replicates are averaged and the samples are independent. The correlation is therefore statistically significant, but at the particle level it explains less than 5% of the variance (r² = 0.043), so the two metrics are largely decoupled in practice.',
   'The correlation between φ and δ* is weak, and what little there is belongs to the tracking noise in φ. At the level of the 161 particles, where replicates are averaged and the samples are independent, the Spearman ρ between the unsmoothed φ and δ* is −0.27 (p < 10⁻³; Pearson r = −0.21); on the tracks smoothed over 0.18 s it is −0.12 (p = 0.13), and between the smoothed φ and ε it is 0.05 (p = 0.52). Correcting the smoothed coefficient for the limited repeatability of both metrics (Table 4) raises it only to −0.27, so the two metrics are decoupled in practice.')
rp(p_corr, 'the first tied to shape and the second largely stochastic (Section 3.5).',
   'the first tied to shape and the second largely non-repeatable (Section 3.5). The velocity ratio w/V, which organises the drift of environmental MPs across the regimes studied by Lofty et al. (2026), does not organise it within our drift-prominent regime (w/V = 0.85–11.0; power-law fits of δ* and ε against w/V give R² ≤ 0.02; Supplementary Text S3 and Fig. S2).')

# ======================================================================= 3.5 repeatability
sp(fp('The answer is therefore mixed, and it follows the decoupling of Section 3.4'),
   'The answer is therefore mixed, and it follows the decoupling of Section 3.4. How fast a particle moves, vertically and horizontally, is set by the particle and recurs at every release; how far it ends up to the side is largely not: more than half of the variance in net drift arises between releases of one and the same particle, although the confidence intervals (Table 4) leave room for a repeatable component. Two mechanisms are compatible with this result. The drift may accumulate from an unsteady lateral motion whose phase and direction depend on small differences in the initial conditions; or a shape whose centre of pressure is displaced from its centre of mass, such as a wedge or a half cylinder, may experience a steady lift whose direction is set by the orientation adopted after release, in which case the magnitude of the drift would recur and only its direction would vary. The persistent one-sided drift of the wedge prisms within a descent (Section 3.2) favours the second mechanism for that shape; the low ICC of the drift magnitude favours the first for the sample as a whole. Two consequences follow for measurement and modelling. A single release per particle measures w and V adequately but gives only one draw from a broad distribution of δ, so drift statistics must be built over ensembles of releases. And a transport model represents the net drift better as a random lateral displacement whose variance depends on shape than as a deterministic correction specific to each particle. One caveat applies: the pairing failures removed mainly the strongly drifting runs (Section 2.3), which truncates both the between- and the within-particle variance of δ, so the sign of the bias on the ICC is not known.')

# ======================================================================= old 3.6 and 3.7 -> supplement
h36 = fp('3.6. Settling velocity dependence on particle properties')
els = next_elements(h36, 4)   # image, caption, two paragraphs
SI['s36'] = dict(img=image_blob(els[0]), els=[copy.deepcopy(e) for e in (els[2], els[3])], cap=copy.deepcopy(els[1]))
for e in els: body.remove(e)
dp(h36)
h37 = fp('3.7. Relationship between velocity ratio and lateral drift')
els = next_elements(h37, 4)
SI['s37'] = dict(img=image_blob(els[0]), els=[copy.deepcopy(e) for e in (els[2], els[3])], cap=copy.deepcopy(els[1]))
for e in els: body.remove(e)
dp(h37)

# ======================================================================= 3.8 drag -> 3.6, one paragraph; details and Fig. 8 -> supplement
h38 = fp('3.8. Reynolds number and drag coefficient analysis')
els = next_elements(h38, 6)   # image, caption, 4 paragraphs
SI['s38'] = dict(img=image_blob(els[0]), els=[copy.deepcopy(e) for e in els[2:6]], cap=copy.deepcopy(els[1]))
for e in els[:2] + els[3:6]: body.remove(e)   # keep els[2] (first paragraph) as the one to rewrite
sp(h38, '3.6. Drag coefficient')
sp(Paragraph(els[2], h38._parent),
   'Supplementary Fig. S3 plots the drag coefficient C_{D} (Eq. (8)) against Re_{p} for the 293 runs, both evaluated on the volume-equivalent diameter d_{v} (Section 2.4; on this basis Re_{p} = 86–2,836, and the disks lie at 156–352). C_{D} is proportional to the excess density ρ_{p} − ρ_{w}, so its relative uncertainty equals δρ_{p}/(ρ_{p} − ρ_{w}) and grows without bound near neutral buoyancy, and the caliper-based densities are uncertain at this level: PMMA, a solid of nominal density about 1,180 kg/m³, gave batch means from 1,131 to 1,414 kg/m³, and the printed PLA cubes (1,007–1,144 kg/m³) fall below solid PLA (about 1,240 kg/m³), which indicates internal voids (Supplementary Text S4). We therefore restrict the drag statistics to the runs with ρ_{p} − ρ_{w} ≥ 100 kg/m³ (234 runs, 131 particles) and report them as indicative. Every shape settles with more drag than its volume-equivalent sphere: the enhancement factor C_{D}/C_{D,sphere}, averaged geometrically at the particle level, is 3.8 for disks, 2.7 for cylinders, 2.4 for wedge prisms, 1.9 for half cylinders, 1.7 for cubes, and 1.5 for box prisms, 2.3 over all shapes (2.2, 2.3, and 2.5 for cut-offs of 50, 100, and 150 kg/m³). With nominal instead of measured densities for the PMMA and PA6 particles the factors change by up to 30%, which is the uncertainty we attach to them. For the disks most of the factor is geometry: the ratio of the face area to the area of the volume-equivalent sphere is 2.96, and the residual, 1.27, corresponds to a drag coefficient of 0.93 on the projected face area, the plateau expected for a bluff plate at these Reynolds numbers (Clift et al., 1978). Shape-explicit drag laws for plastic particles (Condo-Colcha et al., 2026) can use these factors once the densities are measured hydrostatically. The 16 reference spheres, timed line to line, give a median measured-to-predicted velocity ratio of 1.04 against the sphere drag curve, but individual spheres scatter between 0.71 and 1.50, more than the run-to-run variability of Section 2.3 explains; the printed resin spheres may contain voids, and we use them only for this median check.')

# ======================================================================= 3.9 ML -> 3.7
sp(fp('3.9. ML prediction of settling velocity'), '3.7. Machine-learning prediction of the settling velocity')
sp(fp('The ensemble model achieved a cross-validated R² of 0.859 ± 0.033'),
   'The ensemble model reached a cross-validated R² of 0.859 ± 0.033 (mean ± SD over five random folds; pooled out-of-fold R² 0.87) on the 240 particles with 9 geometric features (Table 5), with a root-mean-square error of 1.51 cm/s and a mean absolute percentage error of 14%. Three checks put this figure in its place. First, the 16 spheres, which settle fastest, widen the velocity range: scored without them, the same predictions give R² = 0.79 at an unchanged percentage error (15%). Second, selecting the hyperparameters and the ensemble weight inside each fold (nested cross-validation) leaves the result unchanged (0.860 ± 0.047). Third, and decisive, the batch-mean predictor of Section 2.5, which uses no geometry at all, scores R² = 0.86 and a percentage error of 13% on the same folds. Within the sampled batches the geometric features therefore recover what the batch identity already carries, and no more. Fig. 6 shows the predicted versus measured settling velocities and the feature importances.')
sp(fp('As Fig. 9A shows, the model reproduces the overall settling-velocity trends'),
   'As Fig. 6A shows, the model reproduces the overall settling-velocity trends across the shapes, and 77% of the cross-validated predictions fall within the ±20% band. Prediction quality varies: the model predicts box prisms best (mean absolute percentage error of 6%), spheres and half cylinders next (10–12%), and cubes and disks worst (about 21–22%); within the latter groups, particles of similar geometry produced a wide range of measured velocities, so part of the error reflects genuine variability rather than a failure of the model. The impurity-based importances of the Random Forest (Fig. 6B) are spread over several descriptors, with the intermediate dimension b (0.21), the surface area (0.16), the dimension a (0.14), and the volume-to-surface-area ratio (0.13) ranking first; because these features are derived from the same three dimensions and are collinear, the ranking is indicative only, and the low weight of the categorical shape code (0.05) shows that the derived features absorb the shape information rather than that shape is unimportant.')
sp(fp('Adding 3D trajectory features (δ*, φ, ε) did not improve'),
   'Adding the 3D trajectory features (δ*, φ, ε) did not improve the cross-validated performance (R² = 0.724 ± 0.082 against a baseline of 0.756 ± 0.041 on the 161 particles with reconstructions, same folds; Table 5), while the training R² rose and the overfit gap grew from 0.118 to 0.166. The trajectory features brought noise, not information that generalises; because δ* and ε vary strongly between releases of the same particle (Section 3.5), the test cannot separate redundancy from noise. Adding the repeatable metrics V and σ raises the R² to 0.80 ± 0.17, but V scales with w itself (Spearman ρ = 0.72) and is measured in the same descents, so it acts as a proxy for the target rather than as an independent predictor; σ alone adds nothing (0.74).')
p_gen = fp('How far the model generalises depends on what is held out')
rp(p_gen, 'the pooled out-of-fold R² falls from 0.87 for the random folds to 0.24', 'the pooled out-of-fold R² falls from 0.87 to 0.24')
rp(p_gen, 'Within the sampled design space the ensemble thus more than halves the error of the explicit formula (14% against 33%), but for unseen batches it performs no better than that formula. Rebuilding the disk features from the mass-based volume (Section 2.4) leaves the cross-validated R² unchanged (0.859 ± 0.035).',
   'Within the sampled design space the ensemble thus more than halves the error of the explicit formula (14% against 33%), but for unseen batches it performs worse than that formula (37% against 33%; R² 0.24 against 0.33). Rebuilding the disk features from the mass-based volume (Section 2.4) leaves the cross-validated R² unchanged (0.859 ± 0.035). Qian et al. (2024) and Zhang and Choi (2025) reached comparable within-sample accuracy for MP settling from morphological descriptors; the batch-held-out test reported here is the stricter one, and we recommend it for any ML settling model trained on fabricated or sieved particle populations.')
dp(fp('The improvement from 161 to 240 training particles'))
rp(fp('A complementary question is whether a single scalar shape descriptor'), 'which puts the argument of the introduction in quantitative form.', 'which puts the argument of the introduction in quantitative form; the differences between these models are of the order of one fold standard deviation (0.03–0.05) and should be read as a trend.')

# ======================================================================= 3.10 -> 3.8 short + supplement
h310 = fp('3.10. Comparison with previous three-dimensional settling studies')
els = next_elements(h310, 6)   # caption Table 5, table, blank?, image, caption Fig 10, text, advances
# identify by type
tbl_el = [e for e in els if e.tag == qn('w:tbl')][0]
img_el = [e for e in els if e.findall('.//' + qn('w:drawing'))][0]
cap5 = fp('Table 5 Systematic comparison between this study and Lofty et al.')
cap10 = fp('Fig. 10. Parameter space of this study')
t310 = fp('This subsection presents no new measurements')
adv = fp('Our study offers four key advances')
SI['s310'] = dict(table=copy.deepcopy(tbl_el), img=image_blob(img_el), cap_table=copy.deepcopy(cap5._element), cap_fig=copy.deepcopy(cap10._element), els=[copy.deepcopy(t310._element), copy.deepcopy(adv._element)])
for e in (cap5._element, tbl_el, img_el, cap10._element, adv._element): body.remove(e)
sp(h310, '3.8. Comparison with environmental particles')
sp(t310,
   'The trajectory-level comparison is necessarily with Lofty et al. (2026), the only other 3D dataset with trajectory statistics: de Rijk et al. (2024) report stereo-tracked settling velocities only, and Zhang et al. (2026) resolve centimetre-sized spheres. The two studies are complementary. Our particles (D_{eq} = 1.84–9.25 mm) begin where theirs (0.40–1.86 mm) end, our settling velocities (3.6–26.8 cm/s) are an order of magnitude higher, and our Reynolds numbers (87–2,467 on D_{eq}) cover the intermediate and inertial regimes that their particles (2–55) do not reach (Supplementary Text S5, Table S4, and Fig. S4). One-dimensional settling velocities are available for regular MP shapes (Khatmullina and Isachenko, 2017; Goral et al., 2023) and for thousands of sub-millimetre fragments and fibres (Dittmar et al., 2024); what the present dataset adds is the horizontal motion of each particle, its repeatability across releases, and the drag of each shape at a measured, if uncertain, density. Measured density, controlled geometry, replicate releases, and the batch-held-out ML test are its four advances over the environmental dataset, whose particles provide in return the ecological validity that fabricated shapes lack.')

# ======================================================================= 4. implications
sp(fp('The 3D settling dynamics documented in this study have several important implications'), 'The 3D settling dynamics documented here bear on MP transport modelling in four ways.')
sp(fp('First, the particles moved horizontally at 26% of their settling velocity on average'),
   'First, in still water the particles moved sideways at about a quarter of their settling velocity, but most of this motion was oscillatory, and the net drift amounted to 6% of the vertical travel (ε = 0.056), reaching 29% in the extreme and varying between releases of one particle (Section 3.5). In an axisymmetric column no direction is preferred, so over an ensemble this drift acts as a lateral dispersion: a particle settling through a depth z spreads sideways by about εz, 6 cm per metre. Whether this matters depends on the water body. In a river 1 m deep with a shear velocity of 0.05 m/s, a transverse mixing coefficient of about 0.15 times the depth times the shear velocity (Fischer et al., 1979) spreads a particle by roughly 0.4 m during the 10 s it needs to settle at 10 cm/s, so the shape-induced dispersion is negligible against turbulence. In quiescent settings, a stratified lake, a settling pond, or a sedimentation tank, the 6 cm per metre is the dominant lateral spread and can be added to one-dimensional settling models as a random displacement scaled by ε and the settling depth; whether it grows ballistically or diffusively with depth cannot be decided from a 28.5 cm window.')
sp(fp('Second, the tortuosity–drift decoupling described in Section 3.4 implies'),
   'Second, the decoupling of tortuosity from drift means that the two components of non-vertical settling need separate parameters. Flat particles, the disks here, oscillate about a nearly vertical path and settle slowly; their long residence time in the water column follows from their low settling velocity, not from the length of their path, and it is the settling velocity that a transport model must carry. Asymmetric particles, the wedge prisms and cylinders, drift to one side within a descent; their lateral displacement is the quantity that governs where they deposit. Because both behaviours depend on shape, the shape composition of the MP input to a water body matters as much as its mass flux (Chifflard et al., 2024; Murphy-Hagan et al., 2025). The particles studied here are regular solids of 1.8–9.3 mm; whether weathered fragments, films, and fibres of the sizes that dominate environmental counts behave in the same way is a question for particles that overlap the Reynolds-number range of Lofty et al. (2026), which ours does not.')
sp(fp('Third, the drag-coefficient analysis in Section 3.8 supplies correction factors'),
   'Third, the drag factors of Section 3.6 (1.5–3.8 relative to the volume-equivalent sphere) show the size of the error that sphere-based settling models make for these shapes: they overestimate the settling velocity and underestimate the residence time of non-spherical particles. With the present caliper-based densities the factors carry an uncertainty of up to 30%, and we offer them as indicative values to be refined with hydrostatic densities.')
sp(fp('Finally, the ML model predicts the settling velocity with R² = 0.859'),
   'Finally, the machine-learning test sets a limit on geometric prediction. Within the sampled production batches, geometry and density predict the settling velocity as well as the batch identity does, and no better; for a new batch the error rises to that of an explicit formula or beyond. Particle-characterisation data alone therefore do not yet replace settling measurements for a new population of particles, and a predictor meant for environmental samples needs training data that span their shapes, sizes, and materials, validated with whole populations held out.')

# ======================================================================= 5. conclusions
c0 = fp('We measured the settling of 240 micro- and mesoplastic particles with controlled geometries')
for a in ['(1) Repeatability. Repeated releases of 93 particles', '(2) Horizontal motion and net drift.', '(3) Tortuosity and its decoupling from drift.', '(4) Quantitative drag characterisation.', '(5) ML prediction from geometry.', '(6) Complementary to environmental studies.']:
    dp(fp(a))
sp(c0, 'We measured the 3D settling of 240 controlled-geometry micro- and mesoplastic particles, released three times each, and reconstructed 293 trajectories for 161 of them. Four conclusions follow. (1) The settling velocity and the horizontal velocity are properties of the particle (ICC 0.86 and 0.84), whereas the net lateral drift varies between releases of the same particle (ICC 0.41–0.43); drift statistics therefore require ensembles of releases, and a transport model should carry the drift as a random lateral displacement. (2) The particles moved sideways at about a quarter of their settling velocity, but the net drift amounted to 6% of the vertical travel, a dispersion that matters in quiescent water and not in turbulent rivers. (3) Tortuosity and net drift are decoupled: disks oscillate and barely drift, wedge prisms and cylinders drift with little oscillation, and the contrast holds within print batches of one material and face size. (4) Geometry and density predict the settling velocity within the sampled batches (R² = 0.86), but only as well as the batch mean and not for new batches (0.24); the shape-dependent drag factors of 1.5–3.8 remain indicative until the densities are measured hydrostatically.')

# ======================================================================= back matter
rp(fp('All experimental data, particle tracking algorithms, ML models, and analysis code are publicly available'),
   'are publicly available at https://github.com/mmsuerkan/microplastic-project.',
   'are publicly available at https://github.com/mmsuerkan/microplastic-project; a tagged release with a DOI, the random seeds, and the scripts that reproduce every number in this article will be deposited on acceptance.')
sp(fp('Supplementary Tables S1–S3 accompany this article.'), 'Supplementary Texts S1–S5, Tables S1–S4, and Figs. S1–S4 accompany this article.')
# Fischer reference, alphabetical after Field
ref_field = fp('Field, S.B., Klaus, M., Moore, M.G., Nori, F., 1997.')
new_par_after(ref_field._element, ref_field, 'Fischer, H.B., List, E.J., Koh, R.C.Y., Imberger, J., Brooks, N.H., 1979. Mixing in Inland and Coastal Waters. Academic Press, New York.')

# ======================================================================= renumbering (tables, figures, sections, supplementary)
def global_replace(old, new, skip_prefix=None):
    n = 0
    for p in list(doc.paragraphs):
        if old in p.text and (skip_prefix is None or not p.text.startswith(skip_prefix)):
            rp(p, old, new, count=p.text.count(old)); n += 1
    H.LOG.append(f'global {old!r} -> {new!r} in {n} paragraphs')
global_replace('Supplementary Table S2', 'Supplementary Table S3')
global_replace('Supplementary Table S1', 'Supplementary Table S2')
global_replace('Table 4', 'Table 5')          # ML table
global_replace('Table 3', 'Table 4')          # ICC table (new Table 3 inserted below refers to itself by name already)
global_replace('Section 3.10', 'Supplementary Text S5')
global_replace('Section 3.9', 'Section 3.7')
global_replace('Section 3.8', 'Section 3.6')
global_replace('Section 3.3.1', 'Section 3.3')
global_replace('Fig. 9', 'Fig. 6')
global_replace('Figs. 2–8', 'Figs. 2–5')
global_replace('Figs. 2–9', 'Figs. 2–5')
# the three-controls paragraph and Table 3 caption must say "Table 3" (they were written before the Table 3 -> Table 4 pass): restore
rp(fp('Three comparisons separate shape from size and density'), '(Table 4); the disks have about one-tenth', '(Table 3); the disks have about one-tenth')
rp(fp('The drift-gradient distributions (Fig. 4E) are broadly similar'), 'by a factor of about three, Table 4)', 'by a factor of about three, Table 3)')

# ======================================================================= new Table 3 (same-batch comparison) after the three-controls paragraph
sup = Document(SUP_SRC)
old_s3_tbl = sup.tables[2]
p_three = fp('Three comparisons separate shape from size and density')
cap_t2 = fp('Table 2 3D settling metrics by particle shape.')
note_t1 = fp('Note: for the disks the two recorded face dimensions are equal')
cap3 = new_par_after(p_three._element, cap_t2, 'Table 3 Same-batch comparison of shapes at equal nominal face size and material: medians over particles of the resin print batches (unsmoothed, refraction-corrected trajectories; D_{eq} and ρ are the caliper-based values of Table 1). p is the exact permutation p (20,000 permutations) of the Kruskal–Wallis statistic for the three shapes within a batch.')
tbl_new = copy.deepcopy(old_s3_tbl._tbl)
# copy table properties (style, borders) from main Table 2 so that the look matches
tbl_new.remove(tbl_new.tblPr); tbl_new.insert(0, copy.deepcopy(doc.tables[1]._tbl.tblPr))
cap3._element.addnext(tbl_new)
T3 = Table(tbl_new, cap3._parent)
permp = {('6 mm'): ['<0.001', '0.002', '0.001', '0.20'], ('9 mm'): ['<0.001', '<0.001', '<0.001', '<0.001']}
for row in T3.rows:
    cells = row.cells
    if cells[1].text.startswith('Kruskal'):
        vals = permp[cells[0].text]
        for j, v in zip(range(5, 9), vals):
            r0 = cells[j].paragraphs[0].runs
            r0[0].text = v
            for x in r0[1:]: x.text = ''
        r0 = cells[1].paragraphs[0].runs; r0[0].text = 'Permutation p'
        for x in r0[1:]: x.text = ''
note3 = new_par_after(tbl_new, note_t1, 'Note: the disks have about one-tenth of the volume of the cubes and cylinders of the same face size (Section 2.4), so the batches hold material and fabrication fixed, not submerged weight. The window and regression tests of Section 3.3 are reproduced by confounding_check_v13.py in the repository.')
rp(note3, ' The window and regression tests of Section 3.3 are reproduced by confounding_check_v13.py in the repository.', '')

doc.save(DST)

# ======================================================================= supplement
s = Document(SUP_SRC)
title = [p for p in s.paragraphs if p.text.startswith('Three-dimensional settling kinematics')][0]
title.runs[0].text = doc.paragraphs[0].text
for x in title.runs[1:]: x.text = ''
capS3 = [p for p in s.paragraphs if p.text.startswith('Table S3')][0]
sb = s.element.body; i = [k for k, e in enumerate(sb) if e is capS3._element][0]
for e in list(sb[i:i + 3]): sb.remove(e)
for p in s.paragraphs:
    if p.text.startswith('Table S2'): p.runs[0].text = p.runs[0].text.replace('Table S2', 'Table S3', 1)
    elif p.text.startswith('Table S1'): p.runs[0].text = p.runs[0].text.replace('Table S1', 'Table S2', 1)
heading_s = [p for p in s.paragraphs if p.style.name == 'Heading 1'][0]
cap_tpl = [p for p in s.paragraphs if p.text.startswith('Table S2')][0]
sect = sb[-1]
H.doc = s
FIX = [('Supplementary Table S2', 'Supplementary Table S3'), ('Supplementary Table S1', 'Supplementary Table S2'), ('Section 3.8', 'Section 3.6'), ('Section 3.9', 'Section 3.7'), ('Section 3.3.1', 'Section 3.3'), ('Table 5', 'Table S4'), ('Fig. 10', 'Fig. S4'), ('Fig. 8', 'Fig. S3'), ('Fig. 7', 'Fig. S2'), ('Fig. 6', 'Fig. S1'), ('Sections 3.3–3.6', 'Sections 3.3–3.5'), ('Section 3.6)', 'Supplementary Text S2)'), ('(§3.1–3.9)', '(Sections 3.1–3.8)')]
def s_el(el):
    """append a copied paragraph element from the manuscript and apply the cross-reference fixes"""
    e = copy.deepcopy(el); sect.addprevious(e); p = Paragraph(e, title._parent)
    for a, b in FIX:
        if a in p.text: rp(p, a, b, count=p.text.count(a))
    return p
def s_new(markup, template_par):
    e = copy.deepcopy(template_par._element); sect.addprevious(e); p = Paragraph(e, title._parent); sp(p, markup); return p
def s_pic(blob, width=15.5):
    s.add_picture(io.BytesIO(blob), width=Cm(width))
body_tpl_el = SI['refraction_el']
# ---- Text S1
s_new('Text S1. Refraction correction, synchronisation, and uncertainty budget', heading_s)
p = s_el(SI['refraction_el'])
s_new('Synchronisation test. The two views are paired on the normalised vertical position, so a pairing error acts on the horizontal metrics as a phase shift between x and y. Shifting the ANG track by ±1 frame (0.02 s) against the MAK track and recomputing the metrics for all 293 runs changes V by a median of 1.5% (90th percentile 4.3%), σ by 1.3% (5.1%), ε by 1.0% (4.2%), and φ by 0.7% (2.6%); the per-run values are in sync_shift_sensitivity_v15.csv in the repository.', p)
s_el(SI['smoothing_el'])
s_new('Table S1 Uncertainty budget of the trajectory metrics. Systematic entries come from the ray-tracing model of the column; the synchronisation entry from the ±1-frame test; the noise entry from the centroid noise of the tracks.', cap_tpl)
rows = [['Source', 'Affects', 'Size', 'Basis'],
        ["Pixel scale: particle's own 28.5 cm travel; truncated frames", 'all metrics', '≤ 1.2%', 'z travel ≥ 28.2 cm in every run'],
        ['Position of the column axis in the image (±2 cm)', 'V, σ, δ, ε, φ', '±3.6%', 'magnification slope 0.023 per cm'],
        ['Neglected wall (1 cm, n = 1.49)', 'V, σ, δ, ε, φ', '−0.3%', 'two-interface ray trace'],
        ['Camera distance (±5 cm)', 'V, σ, δ, ε, φ', '±0.1%', 'ray-tracing model'],
        ['Camera synchronisation (±1 frame)', 'V / σ / ε / φ', '1.5 / 1.3 / 1.0 / 0.7% (median)', '293-run shift test'],
        ['Centroid noise (0.16 mm per axis)', 'V; φ', '+10% on V (removed by 0.18 s smoothing); φ noise-dominated', 'Section 2.4'],
        ['Combined systematic (quadrature)', 'horizontal metrics', '≈ 4%', ''],
        ['Run-to-run variability (not measurement)', 'w; V', '6%; 9% within-particle CV', 'Table 4']]
t = s.add_table(rows=len(rows), cols=4); t.style = s.tables[0].style; t.autofit = False
widths = [5.5, 2.6, 3.6, 4.3]
for j, wdt in enumerate(widths): t.columns[j].width = Cm(wdt)
cell_run = s.tables[0].rows[1].cells[0].paragraphs[0].runs[0]; head_run = s.tables[0].rows[0].cells[0].paragraphs[0].runs[0]
for i, rw in enumerate(rows):
    for j, v in enumerate(rw):
        c = t.rows[i].cells[j]; c.width = Cm(widths[j]); run = c.paragraphs[0].add_run(v)
        rpr = (head_run if i == 0 else cell_run)._element.find(qn('w:rPr'))
        if rpr is not None: run._element.insert(0, copy.deepcopy(rpr))
tblPr = t._tbl.tblPr; tblPr.append(tblPr.makeelement(qn('w:tblLayout'), {qn('w:type'): 'fixed'}))
tS1 = t._tbl
# ---- Text S2 (old 3.6)
s_new('Text S2. Settling velocity against size and density', heading_s)
for e in SI['s36']['els']: s_el(e)
s_pic(SI['s36']['img']); s_el(SI['s36']['cap'])
# ---- Text S3 (old 3.7)
s_new('Text S3. Velocity ratio and lateral drift', heading_s)
for e in SI['s37']['els']: s_el(e)
s_pic(SI['s37']['img']); s_el(SI['s37']['cap'])
# ---- Text S4 (drag details)
s_new('Text S4. Drag coefficient: density restriction and run-to-run variability', heading_s)
pd0 = s_el(SI['s38']['els'][0])
rp(pd0, 'The data carry this signature: within the cubes and the box prisms the apparent drag enhancement rises with excess density (Spearman ρ = 0.72 and 0.82; p < 10⁻⁹), a dependence that has no physical basis at fixed shape, and the lightest cubes fall up to an order of magnitude below the sphere curve.',
   'The lightest printed cubes fall up to an order of magnitude below the sphere curve, which is not plausible for a bluff body and marks the density, not the drag, as the quantity in error; at fixed shape the ratio C_{D}/C_{D,sphere} also rises with the excess density through the Reynolds number alone, because the sphere curve falls from Re ≈ 200 to 1,000 while the drag of a bluff body plateaus, so that trend is not evidence of a density error.')
for e in SI['s38']['els'][1:]: s_el(e)
s_pic(SI['s38']['img']); s_el(SI['s38']['cap'])
# ---- Text S5 (old 3.10)
s_new('Text S5. Comparison with the environmental 3D dataset of Lofty et al. (2026)', heading_s)
for e in SI['s310']['els']: s_el(e)
s_el(SI['s310']['cap_table'])
tS4 = copy.deepcopy(SI['s310']['table']); sect.addprevious(tS4)
s_pic(SI['s310']['img']); s_el(SI['s310']['cap_fig'])
# ---- reorder: Text S1 block (heading ... Table S1) directly after the title
h1 = [p for p in s.paragraphs if p.text.startswith('Text S1.')][0]._element
i0 = [k for k, e in enumerate(sb) if e is h1][0]; i1 = [k for k, e in enumerate(sb) if e is tS1][0]
block = list(sb[i0:i1 + 1]); anchor = title._element
for e in block: sb.remove(e)
for e in block: anchor.addnext(e); anchor = e
s.save(SUP_DST)
print('\n'.join(H.LOG)); print('saved', DST, SUP_DST)
