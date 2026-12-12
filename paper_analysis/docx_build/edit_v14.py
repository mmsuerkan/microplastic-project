"""v13 (clean) -> v14: disk geometry (v28) and density rules (v30: v29 + ABS half cylinders at 1050), as tracked changes (author Claude)."""
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'helpers_v14.py')).read())

P = lambda i: E[i]
def full(p): return ''.join((r.find(q('t')).text or '') for r, a, b in text_runs(p))

def tr_replace_first(p, old, new):
    s = full(p); k = s.find(old)
    if k < 0: return False
    runs = isolate(p, k, k + len(old)); first = runs[0]
    d = mark('del'); first.addprevious(d)
    for r in runs: d.append(r); to_del(r)
    if new:
        ins = mark('ins'); d.addnext(ins)
        for r in make_runs(new, base_rpr(first)): ins.append(r)
    return True

def cell(i, row, col):
    tbl = P(i); tr = tbl.findall(q('tr'))[row]; tc = tr.findall(q('tc'))[col]
    return tc.find(q('p'))

def cell_set(i, row, col, old, new):
    tr_replace(cell(i, row, col), old, new)

# ---------------- Highlights, Abstract ----------------
tr_replace(P(11), 'R²=0.866', 'R²=0.909')
p = P(15)
tr_replace(p, 'cross-validated R² of 0.866', 'cross-validated R² of 0.909')
tr_replace(p, 'R² fell to 0.25, so the model is reliable only within the sampled particle types.', 'R² fell to 0.69, still above that of the Dietrich (1982) correlation (0.55) but with the same percentage error, so the model is most reliable within the sampled particle types.')
tr_replace(p, 'with controlled geometries and measured densities (1,007–1,329 kg/m³)', 'with controlled geometries and measured or, for the printed ABS and resin particles, assigned densities (1,007–1,329 kg/m³)')
tr_replace(p, 'yielded 293 reconstructed trajectories', 'yielded 293 reconstructed trajectories of 161 particles')
tr_replace(p, 'Settling velocities ranged from 3.6 to 26.8 cm/s.', 'Along these trajectories, settling velocities ranged from 3.6 to 26.8 cm/s.')

# ---------------- 2.1 ----------------
p = P(28)
tr_replace(p, 'For these particles we used instead an imputed density: for the ABS cylinders, the median measured density of the ABS cubes printed from the same filament (1,040 kg/m³, the lower end of the nominal range of ABS), and for the PLA cylinder, the median of the other PLA cylinders (1,105 kg/m³).',
    'No separate measurement records exist for the 11 ABS cubes, which were printed from the same design files as the PLA cubes; their dimensions were taken from the PLA cubes of the same code. All ABS particles (cylinders, half cylinders and cubes) were assigned the density of the ABS used in the project, 1,050 kg/m³ (final report of TÜBİTAK project 222M205); the caliper-based densities of the nine ABS half cylinders (1,095–1,260 kg/m³) lie well above this material value and were therefore not used. The PLA cylinder was assigned the median of the other PLA cylinders (1,105 kg/m³). The resin particles were not measured with calipers: their volumes are the nominal design volumes, and mass divided by nominal volume gives shape-dependent values (1,103–1,212 kg/m³) that reflect small deviations from the design dimensions rather than differences in material. All resin particles of a print were therefore assigned the density of the resin cubes of that print (1,147 and 1,157 kg/m³). With these values the standard sphere drag curve (Clift et al., 1978) reproduces the measured settling velocities of the resin spheres within 6%, whereas the shape-specific values miss them by −23% and +13%.')
p = P(30)
tr_replace(p, '(mean 4.71 ± 2.04 mm)', '(mean 4.46 ± 1.87 mm)')
tr_replace(p, '133 of the 240 particles are classified as microplastics and the remaining 107', '149 of the 240 particles are classified as microplastics and the remaining 91')
tr_replace(p, 'The elliptic cylinders are flat, disk-like particles and their two recorded face dimensions are equal. The measurement records do not resolve their small axial thickness, so Deq was taken as the face diameter. The absolute quantities derived from this diameter (Deq and the resulting Rep and CD) are accordingly diameter-based values, and the shape-comparison results for this class rest on a relative, not an absolute, characterisation.',
    'The disks are thin circular plates whose two recorded face dimensions are equal. Their thickness t was not recorded with the calipers; it was obtained from the particle volume V = m/ρ (with the resin density given above) as t = 4V/(πd^{2}), which gives t ≈ 0.84 mm for the 6.0 mm disks and 1.14 mm for the 9.07 mm disks, and D_{eq} = (d^{2}t)^{1/3}.')

# ---------------- 3.1 ----------------
p = P(59)
tr_replace(p, '(mean 4.62 ± 2.01 mm)', '(mean 4.31 ± 1.72 mm)')
tr_replace(p, '(mean 1,128 ± 70 kg/m³), including the imputed values of 13 printed cylinders (Section 2.1)',
              '(mean 1,127 ± 67 kg/m³), including the assigned values of the printed ABS and resin particles (Section 2.1)')
cell_set(61, 2, 4, '1075±51', '1077±48')
cell_set(61, 3, 4, '1113±59', '1110±50')
cell_set(61, 4, 3, '–', '7.89±1.55')
cell_set(61, 4, 4, '1117±49', '1153±5')
cell_set(61, 4, 5, '7.89±1.55', '3.99±0.72')
cell_set(61, 5, 4, '1153±54', '1134±64')
p = P(62)
tr_replace(p, full(p), 'Note: for the disks a = b is the face diameter; the thickness (0.84 mm for the 6.0 mm and 1.14 mm for the 9.07 mm disks) was derived from the particle mass and the resin density, and D_{eq} = (a·b·t)^{1/3} (see Section 2.1).')
tr_replace(P(65), 'Elliptic cylinders are the largest particles (Deq = 7.89 ± 1.55 mm), while wedge prisms are the smallest',
                  'Cylinders are the largest particles on average (D_{eq} = 4.91 ± 1.92 mm), while wedge prisms are the smallest')
p = P(66)
tr_replace(p, '(1,040–1,235 and 1,055–1,277 kg/m³)', '(1,048–1,235 and 1,050–1,277 kg/m³)')
tr_replace(p, '(1,075 ± 51 kg/m³)', '(1,077 ± 48 kg/m³)')
tr_replace(p, ' Elliptic cylinders are the largest particles in the dataset (Deq = 7.89 ± 1.55 mm).', '')
tr_replace(p, 'Elliptic cylinders, although the largest, have small markers, which means slower settling',
              'The disks, although of intermediate size (D_{eq} = 3.99 ± 0.72 mm), have small markers, which means slower settling than other particles of the same size')
tr_replace(P(72), '(Rep = 460 ± 124)', '(Re_{p} = 233 ± 59)')

# ---------------- 3.3 ----------------
cell_set(76, 4, 4, '1.32±1.38', '2.57±2.62')
cell_set(76, 4, 7, '460±124', '233±59')
cell_set(76, 7, 4, '4.81±4.62', '4.91±4.60')
cell_set(76, 7, 7, '456±360', '437±364')
p = P(80)
tr_replace(p, 'The elliptic cylinders are the largest particles in the dataset and show complex trajectories.', 'This is because they present a large projected area perpendicular to the settling direction, which raises the drag (Clift et al., 1978; Dietrich, 1982). They also show complex trajectories.')
tr_replace(p, 'smallest velocity spread where the oscillations', 'smallest velocity spread: the oscillations')
tr_replace(p, ' The reason is that as the elliptic cylinders present a large projected area perpendicular to the settling direction, and this raises the drag (Clift et al., 1978; Dietrich, 1982).', '')
tr_replace(P(82), 'δ*: p < 10⁻⁶', 'δ*: p < 10⁻³')
tr_replace(P(84), 'the normalised drift (0.44, 0.12–0.69)', 'the normalised drift (0.42, 0.08–0.68)')

# ---------------- 3.4 ----------------
tr_replace(P(89), 'An elliptic cylinder swings', 'A disk swings')
p = P(91)
tr_replace(p, 'r = −0.25 (p < 10⁻⁴) across the 293 experiments and r = −0.21 (p = 0.007)', 'r = −0.21 (p < 10⁻³) across the 293 experiments and r = −0.18 (p = 0.024)')
tr_replace(p, 'about 4–6% of the variance (r² = 0.06 across experiments and 0.045 across particles)', 'about 3–5% of the variance (r² = 0.045 across experiments and 0.032 across particles)')
tr_replace(p, 'Within each shape the correlations remain uniformly weak (|r| < 0.25), so',
              'Within shapes the correlations are weak to moderate (|r| ≤ 0.35 across experiments, strongest for half cylinders, −0.35, and disks, −0.31), so')
tr_replace(p, '(r = −0.14, p = 0.016, across experiments; r = −0.11, p = 0.16, across particles)', '(r = −0.12, p = 0.033, across experiments; r = −0.10, p = 0.23, across particles)')

# ---------------- 3.5 / 3.6 ----------------
tr_replace(P(98), 'exponents of +0.4 and −0.1 with R² ≤ 0.02', 'exponents of +0.2 and −0.1 with R² ≤ 0.005')
tr_replace(P(104), 'The elliptic cylinders (red triangles) depart from this trend (see also Section 3.3): they have the largest Deq values (7.89 ± 1.55 mm on average), yet they settle at only 5–7 cm/s, roughly the speed of much smaller wedge prisms.',
    'The disks (red triangles) depart from this trend (see also Section 3.3): at D_{eq} = 3.0–4.6 mm they settle at only 4–7 cm/s, more slowly than cubes, cylinders and box prisms of the same D_{eq} and about as slowly as the smaller wedge prisms.')
tr_replace(P(105), 'In Fig. 7B, the settling velocity generally rises with density within a shape, but the slope differs: it is steepest for cubes and cylinders and close to zero for elliptic cylinders, meaning that high-drag shapes respond less to a change in density, while wedge prisms show no positive trend over their narrow density range.',
    'In Fig. 7B, density alone orders the settling velocity poorly: the printed particles share a few density values (1,050 kg/m³ for ABS and about 1,150 kg/m³ for resin), and at each of these values the settling velocity spans a factor of about two for ABS and four to six for resin, set by size and shape; the wedge prisms show no positive trend over their narrow density range.')

# ---------------- 2.5 (boosting) ----------------
tr_replace(P(56), 'Gradient-boosting baselines ran on the same data and folds: XGBoost reached a cross-validated R² of 0.77 with default settings and 0.83 after nested tuning, and LightGBM 0.80 and 0.85; neither outperformed the ensemble.',
    'Gradient-boosting baselines (XGBoost, Chen and Guestrin, 2016; LightGBM, Ke et al., 2017; each tuned by nested randomised search) were compared with the ensemble on identical folds of a repeated cross-validation (10 × 5 folds). XGBoost scored higher by ΔR² = +0.007 (95% confidence interval −0.021 to +0.034, p = 0.64, corrected resampled t-test; Nadeau and Bengio, 2003) and LightGBM by +0.001 (p = 0.95). Under leave-one-batch-out validation XGBoost reached R² = 0.73, against 0.69 for the ensemble and 0.67 for LightGBM. Because the cross-validated differences were small and not statistically significant, we retain the ensemble, noting that XGBoost extrapolated somewhat better to withheld batches.')

# ---------------- 3.8 ----------------
p = P(112)
tr_replace(p, '0.866 ± 0.032', '0.909 ± 0.030')
tr_replace(p, 'Excluding the 17 ABS cylinders, whose densities were imputed (Section 2.1), changed the cross-validated R² little (0.858 ± 0.048), and the R² for withheld production batches rose from 0.25 to 0.35; the imputed densities therefore do not drive the reported performance.', 'The densities of 77 particles were assigned rather than measured (Section 2.1). Excluding the 37 ABS particles changed the cross-validated R² little (0.913 ± 0.011) and raised the R² for withheld production batches from 0.69 to 0.82. Excluding all 77 particles with assigned densities, however, lowered the cross-validated R² to 0.80 ± 0.09 (163 particles), below the 0.86 ± 0.03 obtained for random subsets of 161 of the 240 particles, and the withheld-batch R² to 0.58 (12 batches); part of the reported performance therefore rests on particles whose densities were assigned.')
for row, vals in [(1, [('0.741', '0.839'), ('0.055', '0.066'), ('0.885', '0.945'), ('0.144', '0.106')]),
                  (2, [('0.761', '0.838'), ('0.049', '0.056'), ('0.880', '0.932'), ('0.119', '0.094')]),
                  (3, [('0.739', '0.816'), ('0.096', '0.059'), ('0.909', '0.929'), ('0.170', '0.114')]),
                  (4, [('0.866', '0.909'), ('0.032', '0.030'), ('0.923', '0.947'), ('0.057', '0.038')])]:
    for col, (o, n) in zip((3, 4, 5, 6), vals):
        cell_set(114, row, col, o, n)
tr_replace(P(117), '75% of the predictions fall within it', '84% of the predictions fall within it')
p = P(118)
tr_replace(p, 'with 75% of the cross-validated predictions', 'with 84% of the cross-validated predictions')
tr_replace(p, 'Errors were smallest for box prisms (mean absolute percentage error 6%), intermediate for spheres, cylinders, wedge prisms and half cylinders (10–15%) and largest for cubes and elliptic cylinders (21–22%). In the last two groups,',
              'Errors were smallest for box prisms (mean absolute percentage error 8%), intermediate for cubes, spheres, cylinders and wedge prisms (10–12%) and largest for half cylinders and disks (13–14%). In the last two groups,')
p = P(120)
tr_replace(p, full(p),
    'Fig. 8B shows the permutation importance of the whole ensemble (Section 2.5). The volume-to-surface-area ratio ranks first by a wide margin (decrease in R² of 0.94 ± 0.07), followed at a distance by the density (0.19 ± 0.08); each of the remaining features lowers R² by only 0.02–0.04. The volume-to-surface-area ratio is a length scale that combines size and form (it equals D_{v}/6 for a sphere) and is strongly correlated with the volume (Spearman ρ = 0.92), the surface area (0.78) and dimension a (0.74). It therefore carries most of the size information on its own: shuffling the other five size descriptors (a, b, c, volume and surface area) together lowers R² by only 0.08 ± 0.02, whereas shuffling all geometric features together lowers it by 1.58 ± 0.10, against 0.19 ± 0.09 for the density. Particle geometry, and above all its size-dependent length scale, is therefore the dominant control, as Fig. 7A already suggested. The single-feature ranking should not be read as showing that the other size descriptors are unimportant: among correlated features, permutation assigns the shared information to the feature that the fitted model happens to use. The density ranks second but carries far less weight than the geometry, because the excess density over water varies much less across our particles than their size does. The impurity-based importances of the Random Forest alone give the same leading feature (0.75) and also rank the density second (0.099); because impurity importance is biased towards correlated continuous features (Strobl et al., 2007), we interpret the permutation ranking.')
p = P(122)
tr_replace(p, 'R² = 0.53 (mean absolute percentage error 26%;', 'R² = 0.55 (mean absolute percentage error 23%;')
tr_replace(p, 'R² = 0.87 (14%)', 'R² = 0.90 (11%)')
tr_replace(p, "the ensemble's R² fell to 0.25 (MAPE 37%), well below that of the Dietrich correlation.", "the ensemble's R² fell to 0.69 (MAPE 23%), still above that of the Dietrich correlation but with the same percentage error.")
tr_replace(p, 'This advantage, however, holds only within the particle types represented in training.', 'This advantage, however, shrinks markedly for particle types not represented in training.')
tr_replace(p, 'The model therefore interpolates reliably among the sampled geometries and materials, but it does not yet extrapolate to new ones, for which physically based correlations remain the safer choice.', 'The model therefore interpolates reliably among the sampled geometries and materials but extrapolates to new ones with a markedly larger error, so its predictions for new particle types should be checked against physically based correlations.')
p = P(123)
s = full(p); k = s.index('Second, when we added Ψ')
tr_replace(p, s[k:],
    'Second, when we added Ψ to the ensemble as a tenth feature, the cross-validated R² did not improve but fell (0.888 ± 0.039 versus 0.909 ± 0.030). The model made little use of Ψ: its permutation importance ranked fifth of ten (decrease in R² of 0.034 ± 0.018) and its impurity importance in the Random Forest component sixth (0.018), and shuffling the form descriptors (shape code, aspect ratio and Ψ) together lowered R² by 0.14, against 0.09 when Ψ was left intact. Ψ therefore adds no information that the primary descriptors a, b, c, volume and surface area do not already contain, which supports the argument made in the Introduction that, once the primary particle geometry is available, a single-scalar shape descriptor is redundant.')

# ---------------- Conclusions ----------------
tr_replace(P(128), '(r = −0.21; −0.11 smoothed)', '(r = −0.18; −0.10 smoothed)')
p = P(130)
tr_replace(p, 'cross-validated R² of 0.866', 'cross-validated R² of 0.909')
tr_replace(p, 'R² fell to 0.25, so the model', 'R² fell to 0.69, above that of the Dietrich (1982) correlation (0.55) but with the same percentage error (23%), so the model')
tr_replace(p, 'but not yet for new ones', 'and less accurate for new ones')
tr_replace(p, 'for new particle types, physically based correlations such as that of Dietrich (1982) remain the safer choice until the model has been retrained on representative particles', 'for new particle types its predictions should be checked against physically based correlations such as that of Dietrich (1982) until the model has been retrained on representative particles')


# ---------------- C_D moved to the Supplementary Material (Section S3) ----------------
DEL_DATE = DATE
def del_math(om):
    for c in list(om):
        if c.tag in ('{%s}oMathParaPr' % M, '{%s}ctrlPr' % M): continue
        w_ = mark('del'); c.addprevious(w_); w_.append(c)
def del_para_all(p):
    for om in list(p.iter('{%s}oMath' % M)): del_math(om)
    del_para(p)
def del_to_end(p, anchor):
    k = locate(p, anchor); runs = isolate(p, k, k + len(anchor)); r0 = runs[0]
    sib = [r0] + list(r0.itersiblings())
    for e in sib:
        if e.tag == q('r'):
            w_ = mark('del'); e.addprevious(w_); w_.append(e); to_del(e)
        elif e.tag == '{%s}oMath' % M:
            del_math(e)
tr_replace(P(22), ' or compute the drag coefficient at all', '')
tr_replace(P(16), '; Drag coefficient', '')
p = P(28)
tr_replace(p, 'Section 3.8 shows that excluding the ABS cylinders changes the model performance little.', 'Section 3.7 examines how much the model performance depends on these assigned densities.')
tr_replace(p, 'as a kinematic reference for the sphere drag curve in Section 3.7 and a check on the velocity measurements', 'as a kinematic reference and a check on the velocity measurements')
tr_replace(P(33), 'Section 3.8', 'Section 3.7')
tr_replace(P(43), ' In the drag coefficient analysis, all 293 successfully reconstructed trajectories were used.', '')
tr_replace(P(52), ' A force balance gives the drag coefficient:', '')
del_para_all(P(53))
del_to_end(P(54), ' The drag coefficient was calculated with the projected area')
tr_replace(P(66), 'foreshadows the strong shape effects on drag discussed in Section 3.7.', 'foreshadows the strong shape effects on the settling velocity discussed in Sections 3.3 and 3.6.')
tr_replace(P(101), 'This section and the next two turn to the settling velocity: its dependence on size, density and shape (Fig. 7), the drag coefficient behind it (Section 3.7) and its prediction from particle properties (Section 3.8).',
                   'This section and the next turn to the settling velocity: its dependence on size, density and shape (Fig. 7) and its prediction from particle properties (Section 3.7).')
tr_replace(P(104), 'here we measure it directly for controlled MP geometries, and Section 3.7 quantifies it through the drag coefficient.',
                   'here it appears directly in the settling velocities of controlled MP geometries (the corresponding drag coefficients are given in the Supplementary Material, Section S3).')
for i in (106, 107, 108, 109, 110):
    del_para_all(P(i))
tr_replace(P(111), '3.8.', '3.7.')
tr_insert_after(P(112), 'features (Table 3).', ' All five-fold results use one fixed random partition (seed 42), so that the models in Table 3 and the sensitivity tests are compared on identical folds. Over ten further random partitions the pooled out-of-fold R² of the ensemble was 0.904 (range 0.891–0.911), equal to the pooled value of the partition used here, so the reported performance does not depend on the choice of partition.')
tr_replace(P(112), 'Fig. 9 shows', 'Fig. 8 shows')
tr_replace(P(117), 'Fig. 9.', 'Fig. 8.')
tr_replace(P(118), 'As Fig. 9A', 'As Fig. 8A')
del_para_all(P(129))
tr_replace(P(130), '(5) Geometry', '(4) Geometry')
assert ptext(P(151)).startswith('Condo-Colcha'); del_para_all(P(151))
assert ptext(P(173)).startswith('Murphy-Hagan') and ptext(P(174)).startswith('Pedregosa')
P(173).addnext(new_para_like(P(173), 'Nadeau, C., Bengio, Y., 2003. Inference for the generalization error. Mach. Learn. 52 (3), 239–281.'))


# ---------------- v30 review fixes (grammar, wording, format, logic) ----------------
def F(anchor, new, skip=()):
    hits = []
    for i, e in enumerate(E):
        if i in skip: continue
        for p in ([e] if e.tag == q('p') else list(e.iter(q('p')))):
            if anchor in full(p): hits.append(p)
    assert len(hits) == 1, (len(hits), anchor[:60])
    tr_replace(hits[0], anchor, new)
FIX = [
 (') as a coupled fluid-body instability, occurs during settling (Ern et al., 2012).', '), because a coupled fluid–body instability develops during settling (Ern et al., 2012).'),
 ('to measure the lateral motion so it is unclear', 'to measure the lateral motion, so it is unclear'),
 ('Deq=1.84–9.25 mm and Rep= 87–2,467', 'D_{eq} = 1.84–9.25 mm and Re_{p} = 87–2,467'),
 ('are produced from five polymer types', 'were produced from five polymer types'),
 ('The particles are weighed on a precision balance three times, and their densities are calculated', 'The particles were weighed on a precision balance three times, and their densities were calculated'),
 ('The equivalent diameter, Deq is calculated as:', 'The equivalent diameter, D_{eq}, was calculated as:'),
 ('Sphere specimens are used', 'Sphere specimens were used'),
 ('wedge-shape prism, box-shape prism', 'wedge prism, box prism'),
 ('are classified as mesoplastic (Cole', 'are classified as mesoplastics (Cole'),
 ('a plexiglass cylinder of 2.5 m high', 'a plexiglass cylinder 2.5 m high'),
 ('exposure time at 1/100 s', 'exposure time of 1/100 s'),
 ('due to several reasons', 'for several reasons'),
 ('were constructed', 'were reconstructed'),
 ('The experimental setup and the definition of the trajectory metrics is shown in Figure 1.', 'The experimental setup and the definition of the trajectory metrics are shown in Fig. 1.'),
 ('DiFelice, 1996', 'Di Felice, 1996'),
 ('The drift gradient defined as', 'The drift gradient, defined as'),
 ('is a dimensionless measure the obliquity', 'is a dimensionless measure of the obliquity'),
 ('gives the dimensionless drift', 'gives the normalised drift'),
 ('The total lateral drifts was', 'The total lateral drift was'),
 ('95th percentile, the resulting', '95th percentile; the resulting'),
 ('This error is  below', 'This error is below'),
 ('trajectories, Even', 'trajectories. Even'),
 ('end of window divergence', 'end-of-window divergence'),
 ('The ensemble model built predicts', 'The ensemble model predicts'),
 ('one record for each of the 240 particles and the model', 'one record for each of the 240 particles, and the model'),
 ('particle level records', 'particle-level records'),
 ('(Hastie et al., 2009; Chen and Guestrin, 2016)', '(Hastie et al., 2009)'),
 ('dual camera system', 'dual-camera system'),
 ('shape induced', 'shape-induced'),
 ('(Tables 1-2; Figs. 3-8)', '(Tables 1–2; Figs. 3–7)'),
 ('From Figure 3, it is seen that half cylinders occupy an intermediate position: they drift moderately', 'Fig. 3 shows that half cylinders drift moderately'),
 ('This behaviour is most likely tied to', 'This behaviour may be tied to'),
 ('Wedge shape prisms', 'Wedge prisms'),
 ('Box shape prisms', 'Box prisms'),
 ('The compact geometry of cubes spreads the wake energy more uniformly, delaying the onset of oscillatory behaviour to higher Rep.', 'The compact geometry of cubes may delay the onset of oscillatory behaviour to higher Re_{p}.'),
 ('The Re-dependence', 'The Re_{p}-dependence'),
 ('apart from a heavy tail for cylinders and wedge prisms that extends to ε = 0.36', 'apart from a heavy tail for cylinders (up to ε = 0.36), cubes and wedge prisms'),
 ('Kruskal–Wallis  across', 'a Kruskal–Wallis test across'),
 ('so its path length grows and hence the high tortuosity', 'so its path length grows, hence its high tortuosity'),
 ('A higher Rep strengthens wake-driven lateral forces, and those forces grow with particle size faster than gravity-driven settling does.', 'A plausible reason is that wake-driven lateral forces strengthen as Re_{p} increases.'),
 ('Panel (A) is non-monotonic and panel (B) trends with density; together they show how size, density, and shape jointly set the settling behaviour.', 'Panel (A) is non-monotonic, and in panel (B) density alone orders the settling velocity poorly; together they show how size, density and shape jointly set the settling behaviour.'),
 ('The balanced ensemble model achieved', 'The 70/30 ensemble achieved'),
 ('only the spheres, whose proportions are fixed, match their theoretical value of 1.91', 'only the spheres (1.91) and the disks, whose Ψ follows directly from their nominal proportions and derived thickness, match their theoretical values'),
 ('(§2.1)', '(Section 2.1)'),
 ('measured density (1,007–1,329 kg/m³)', 'measured or assigned density (1,007–1,329 kg/m³)'),
 ('Waldschläger and Schuttrumpf, 2019', 'Waldschläger and Schüttrumpf, 2019'),
 ('(A. Numanoglu Genc)', '(A. Numanoğlu Genç)'),
 ('Waldschläger, K., Schuttrumpf, H., 2019.', 'Waldschläger, K., Schüttrumpf, H., 2019.'),
 ('DiFelice, R., 1996.', 'Di Felice, R., 1996.'),
]
for a, b in FIX: F(a, b)
# Fig. 8 caption only (the Fig. 6 caption keeps 'Figs. 3–8')
cap8 = P(117); assert 'ML prediction of settling velocity' in ptext(cap8)
tr_replace(cap8, 'follow the shape convention of Figs. 3–8', 'follow the shape convention of Figs. 3–7')
# table shape names
for row, old, new in [(1, 'Box Shape Prism', 'Box prism'), (5, 'Half Cylinder', 'Half cylinder'), (6, 'Wedge Shape Prism', 'Wedge prism')]:
    cell_set(61, row, 0, old, new)
for row, old, new in [(1, 'Box Prism', 'Box prism'), (5, 'Half Cyl.', 'Half cylinder'), (6, 'Wedge Prism', 'Wedge prism')]:
    cell_set(76, row, 0, old, new)
# British spelling throughout the body (CRediT terms and the CLAHE name excepted)
SPELL = [('analyzed', 'analysed'), ('behavior', 'behaviour'), ('normalized', 'normalised'), ('normalizing', 'normalising'),
         ('polarized', 'polarised'), ('realization', 'realisation'), ('summarized', 'summarised'),
         ('synchronization', 'synchronisation'), ('synchronized', 'synchronised')]
ns_ = 0
for e in E[:[i for i, e in enumerate(E) if e.tag == q('p') and ptext(e).strip() == 'References'][0]]:
    for p in ([e] if e.tag == q('p') else list(e.iter(q('p')))):
        for old, new in SPELL:
            while tr_replace_first(p, old, new): ns_ += 1
print('spelling', ns_)
# LightGBM reference
kai = [e for e in E if e.tag == q('p') and ptext(e).startswith('Kaiser, D.')][0]
kai.addnext(new_para_like(kai, 'Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y., 2017. LightGBM: A highly efficient gradient boosting decision tree. In: Adv. Neural Inf. Process. Syst. 30, pp. 3146–3154.'))

# ---------------- global rename: elliptic cylinder -> disk ----------------
RENAME = [('An elliptic cylinder', 'A disk'), ('Elliptic cylinders', 'Disks'), ('elliptic cylinders', 'disks'),
          ('Elliptic Cylinder', 'Disk'), ('Elliptic cylinder', 'Disk'), ('elliptic cylinder', 'disk'),
          ('Elliptic Cyl.', 'Disk'), ('elliptic-cylinder', 'disk')]
n = 0
refs_start = [i for i, e in enumerate(E) if e.tag == q('p') and ptext(e).strip() == 'References']
stop = refs_start[0] if refs_start else len(E)
for e in E[:stop]:
    for p in ([e] if e.tag == q('p') else list(e.iter(q('p')))):
        for old, new in RENAME:
            while tr_replace_first(p, old, new): n += 1
print('renamed', n)
tree.write(path, xml_declaration=True, encoding='UTF-8', standalone=True)
print('ok')
