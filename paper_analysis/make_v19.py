import sys, re
sys.path.insert(0,'.')
import docx_edit_helpers as h
from docx import Document
SRC='Manuscript_WaterResearch_v18.docx'; OUT='Manuscript_WaterResearch_v19.docx'
h.doc=Document(SRC); d=h.doc
def rep(anchor, old, new, must_contain=None):
    p=h.find_par(anchor)
    if must_contain: assert must_contain in p.text, (anchor, must_contain)
    if old not in p.text:
        # curly-quote fallback
        alt=old.replace('"','“',1).replace('"','”',1)
        if alt in p.text: old=alt; new=new.replace('"','“',1).replace('"','”',1)
    h.replace_in_par(p, old, new)
# --- Highlights (A4, A10)
rep('Disks oscillate fast with small amplitude; wedge prisms and cylinders drift one way','; wedge prisms and cylinders drift one way',' and barely drift; wedge prisms drift one way')
rep('ML beats the batch mean by 0.01','ML beats the batch mean by 0.01 within batches (R²=0.86); fails on new ones (0.24)','ML matches the batch mean in random folds (R²=0.86); fails on held-out batches (0.24)')
# --- Abstract (A3, A4, A1 wording)
rep('We examined the three-dimensional (3D) settling of 240 regular solids','in six non-spherical shapes, released three times each','in six non-spherical shapes plus 16 reference spheres, released three times each')
rep('whereas wedge prisms and cylinders drift to one side with little oscillation','whereas wedge prisms and cylinders drift to one side with little oscillation','whereas wedge prisms drift to one side in slow, large excursions and cylinders carry the heavy tail of the drift')
rep('In rivers the drift is negligible against transverse mixing','In rivers the drift is negligible against transverse mixing','In rivers the drift is small against transverse mixing')
# --- Introduction (A13)
rep('To address these three limitations, two hundred and forty','To address these three limitations,','To address the first and third of these limitations, and to complement the second in a higher Reynolds-number regime,')
# --- §2.2 (A11)
rep('The two recordings run frame by frame in sync','The two recordings run frame by frame in sync, which lets us rebuild','The two recordings are paired on the normalised vertical position (Section 2.3), which lets us rebuild')
rep('(of height 28.5 cm and 1.5 m below the surface)',
    'The particles reached their terminal velocity before the measurement section (the settling velocity over the second half of the window is 0.99 of that over the first half at the median, interquartile range 0.97–1.01) (of height 28.5 cm and 1.5 m below the surface), whose location follows earlier work on plastic particles (Waldschläger et al., 2020).',
    'The 28.5 cm measurement section lies 1.5 m below the surface, following earlier work on plastic particles (Waldschläger et al., 2020). The particles reached their terminal velocity before it: the settling velocity over the second half of the window is 0.99 of that over the first half at the median (interquartile range 0.97–1.01).')
# --- §2.4 (A7, A2)
rep('standard sphere drag curve presented in Section 3.6','presented in Section 3.6','of Supplementary Text S4 (Fig. S3)')
rep('We report the smoothed V.','We report the smoothed V.','Table 2 reports the unsmoothed V; the smoothed value (Supplementary Table S2) gives the noise-corrected ratio quoted in the Abstract and Section 4.')
# --- §2.5 (A7)
rep('repeated over five fold assignments (Supplementary Text S4)','(Supplementary Text S4)','(Section 3.6)')
# --- §3 roadmap (A9)
rep('Section 3.1 describes the particles and Section 3.2 the trajectories',
    'Section 3.5 answers the first question of the Introduction, which quantities recur between releases; Section 3.4 the second, whether a tortuous path is a drifting one; and Section 3.6 the third, how far geometry alone predicts the settling velocity.',
    "Sections 3.4 and 3.5 then answer the Introduction's questions on drift and on repeatability, whether a tortuous path is a drifting one and which quantities recur between releases, and Section 3.6 answers the question on geometric prediction.")
# --- §3.3 (A12)
rep('a factor of 3.8 (4.5 against the cylinders','(4.5 against the cylinders','(4.4 against the cylinders')
# --- §3.4 (A5, B6, R9 edits)
rep('A key finding of this study is that trajectory tortuosity','A key finding of this study is that trajectory tortuosity and net lateral drift are decoupled, as illustrated in Fig. 5.','Trajectory tortuosity and net lateral drift are decoupled (Fig. 5).')
rep('Two distinct physical mechanisms are evidently at work.','Two distinct physical mechanisms are evidently at work.','Two mechanisms are at work.')
rep('the chance of interaction with the river banks','This controls the spatial extent of MP deposition and the chance of interaction with the river banks (Chifflard et al., 2024).','In still water this sets where the particle lands; in flowing water it adds to the spread produced by turbulence (Section 4; Chifflard et al., 2024).')
rep('will fail to capture the different environmental fates','will fail to capture the different environmental fates of flat and asymmetric particles','assign the same behaviour to flat and asymmetric particles')
rep('A correction for the limited repeatability of both metrics','A correction for the limited repeatability of both metrics (Table 4) would raise the magnitude of these coefficients but not change the conclusion: the two metrics are decoupled in practice.',
    'A correction for attenuation by the limited repeatability of both metrics (Table 4) would raise the magnitude: dividing −0.27 by √(0.72 × 0.43) gives about −0.5. Even so corrected, the association is moderate, and the shape-level contrast stands: the most tortuous shape is the one that drifts least.', must_contain='0.27')
# --- §3.5 (A6, A12)
rep('(confidence intervals 0.18–0.69)','(confidence intervals 0.18–0.69)','(95% confidence intervals 0.11–0.69 for δ* and 0.18–0.58 for ε)')
rep('(56% of the runs, p = 0.08)','(56% of the runs, p = 0.08)','(56% of the runs outward, not significant)')
# --- §3.6 (A10, A8)
rep('so the ensemble improves on it by 0.010 ± 0.005.','improves on it by 0.010 ± 0.005.','improves on it by 0.010 ± 0.005 in pooled R² (0.007 in the fold means), a difference within the fold-to-fold scatter.')
rep('Measured density, controlled geometry, replicate releases, and the batch-held-out ML test are its four advances',' Measured density, controlled geometry, replicate releases, and the batch-held-out ML test are its four advances over the environmental dataset, whose particles provide in return the ecological validity that fabricated shapes lack.','')
# --- §4 (A1, A4, A5)
rep('have Rouse numbers above 2.5','so the shape-induced dispersion is negligible against turbulence; moreover, particles with w = 3.6–26.8 cm/s have Rouse numbers above 2.5 for any u* below 0.1 m/s and travel as bed load, not in suspension.',
    'so the shape-induced dispersion is small against turbulence (about 2% of the variance). The Rouse number P = w/(κu*), with κ = 0.4, exceeds 2.5 for w > 5 cm/s at this u*, so all but the slowest particles travel as bed load; at u* = 0.1 m/s the threshold rises to 10 cm/s and the slower half of the sample, the disks included, is in intermittent suspension.')
rep('in the interior of a stratified lake or a settling pond','in the interior of a stratified lake or a settling pond','as in a settling pond or the quiescent interior of a basin')
rep('Asymmetric particles, the wedge prisms and cylinders','Asymmetric particles, the wedge prisms and cylinders, drift to one side within a descent; their lateral displacement is the quantity that governs where they deposit.',
    'The wedge prisms, whose centre of pressure is displaced from the centre of mass, drift to one side within a descent, and the cylinders and cubes carry the heavy tail of the drift distribution; for these shapes the lateral displacement is the quantity that governs where they deposit.')
# --- Conclusions (A1, A4)
rep('The particles move sideways at a quarter of their settling velocity, but the net drift','at a quarter of their settling velocity, but the net drift is 6% of the descent, negligible against','at 23% of their settling velocity, but the net drift is 6% of the descent, small against')
rep('wedge prisms and cylinders drift with little oscillation','wedge prisms and cylinders drift with little oscillation','wedge prisms drift to one side in slow, large excursions')
# --- Table captions/notes (A2)
rep('Table 2 3D settling metrics by particle shape (particle-level means','φ unsmoothed,','V and φ unsmoothed,')
rep('Note: ICC(1), one-way random effects.','Note: ICC(1), one-way random effects.','Note: ICC(1), one-way random effects, on the unsmoothed, refraction-corrected metrics.')
# --- abbreviations (A12)
rep('ATR-FTIR analysis to verify the polymer','ATR-FTIR analysis','attenuated total reflectance Fourier-transform infrared (ATR-FTIR) analysis')
# --- shape names (A12): paragraphs + tables
n=0
for p in d.paragraphs:
    for old,new in [('wedge-shape prisms','wedge prisms'),('wedge shape prisms','wedge prisms'),('Wedge shape prisms','Wedge prisms'),('Wedge-shape prisms','Wedge prisms'),('wedge-shape prism','wedge prism'),('wedge shape prism','wedge prism'),('Wedge shape prism','Wedge prism'),('box shape prisms','box prisms'),('Box shape prisms','Box prisms'),('box-shape prisms','box prisms'),('box shape prism','box prism'),('Box shape prism','Box prism')]:
        if old in p.text: n+=h.replace_in_par(p,old,new,count=10)
for t in d.tables:
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for old,new in [('Wedge Shape Prism','Wedge prism'),('Box Shape Prism','Box prism'),('Wedge Prism','Wedge prism'),('Box Prism','Box prism'),('Half Cylinder','Half cylinder')]:
                    if old in p.text: n+=h.replace_in_par(p,old,new)
print('shape-name replacements:',n)
d.save(OUT)
open('make_v19.log','w').write('\n'.join(h.LOG)); print(len(h.LOG),'edits logged')
