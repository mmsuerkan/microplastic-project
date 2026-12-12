import sys, copy; sys.path.insert(0,'.')
import docx_edit_helpers as h
from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.table import _Row
def rep(anchor, old, new): h.replace_in_par(h.find_par(anchor), old, new)
# ================================================================= MAIN TEXT
h.doc=Document('Manuscript_WaterResearch_v23.docx'); d=h.doc; h.LOG.clear()
# §2.3 insufficient movement + selection check (B16)
rep('The sample sizes follow from one chain.','the 313 failures occurred at detection (insufficient movement in 226, no detection in 67)','the 313 failures occurred at detection (insufficient movement, a tracked vertical travel shorter than 400 px or about 17 cm, in 226; no detection in 67)')
rep('The sample sizes follow from one chain.','the single-view lateral drift of the unpaired tracks does not differ from that of the paired ones (Section 3.5).','the single-view lateral drift of the unpaired tracks does not differ from that of the paired ones (Section 3.5), the reconstructed and unreconstructed non-spherical particles do not differ in w, Deq, or density (Mann–Whitney p ≥ 0.21), the yield is 65–81% for every shape, and the tracker\'s limit on horizontal excursion (half the vertical travel) was never reached.')
# §2.5 nested boosting
rep('Two further evaluations use the same particles','Gradient-boosting baselines ran on the same data and folds: XGBoost reached a cross-validated R² of 0.77 with default settings and 0.82 after tuning, and LightGBM reached 0.80; neither outperformed the ensemble.','Gradient-boosting baselines ran on the same data and folds with their hyperparameters selected inside each fold (nested cross-validation, 20 random draws): XGBoost reached a cross-validated R² of 0.84 ± 0.05 and LightGBM 0.85 ± 0.05, against 0.86 ± 0.05 for the ensemble under the same protocol; the three are indistinguishable.')
# §3.2 Galileo + density ratio (B17)
rep('The framework of wake-induced path instability explains these behaviours','For the disks the control parameters are','The particles span Galileo numbers of 66–1,565 on the volume-equivalent diameter (medians 215–617 by shape) at density ratios of 1.01–1.50, the near-neutral range in which path instability is most sensitive to shape (Ern et al., 2012). For the disks the control parameters are')
# §3.3 same-batch with phi_x (B5) + Table 3 column
rep('Three comparisons separate shape from size and density.','In both batches the disks settle at about a third of the velocity of the cubes and cylinders, follow paths about 2.4 times as tortuous, and drift least (Monte Carlo permutation p < 0.001 for w, V, and φ in both batches, and for ε in the 9-mm batch; p = 0.20 for ε in the 6-mm batch).',
    'In both batches the disks settle at about a third of the velocity of the cubes and cylinders and drift least (Monte Carlo permutation p < 0.001 for w and V in both batches, and for ε in the 9-mm batch; p = 0.20 for ε in the 6-mm batch). Their unsmoothed tortuosity is about 2.4 times that of the other two shapes (p ≤ 0.001), but after subtraction of the noise floor the three shapes do not differ in the 6-mm batch (φx medians 5.4, 5.0, and 4.3% for disks, cubes, and cylinders; p = 0.44), and in the 9-mm batch the cubes, not the disks, are the most tortuous (6.2, 4.9, and 2.9%; p = 0.02); at equal face size and material the same-batch data therefore do not confirm the disk tortuosity contrast of Table 2, which rests on the whole sample.')
t3=d.tables[2]; grid=t3._tbl.find(qn('w:tblGrid')); gcols=grid.findall(qn('w:gridCol')); gcols[7].addnext(copy.deepcopy(gcols[7]))
phix={('6 mm','Cube'):'5.0',('6 mm','Cylinder'):'4.3',('6 mm','Disk'):'5.4',('6 mm','Permutation p'):'0.44',('9 mm','Cube'):'6.2',('9 mm','Cylinder'):'2.9',('9 mm','Disk'):'4.9',('9 mm','Permutation p'):'0.02'}
for ri,row in enumerate(t3.rows):
    tcs=row._tr.findall(qn('w:tc')); src=tcs[7]; tc=copy.deepcopy(src); src.addnext(tc)
    cells=row.cells; val='φ_{x} (%)' if ri==0 else phix[(cells[0].text.strip(),cells[1].text.strip())]
    h.set_par(cells[8].paragraphs[0],val)
rep('Table 3 Same-batch comparison of shapes','p is the Monte Carlo permutation p (20,000 permutations) of the Kruskal–Wallis statistic for the three shapes within a batch.','φx is the noise-corrected tortuosity of Section 2.4. p is the Monte Carlo permutation p (20,000 permutations) of the Kruskal–Wallis statistic for the three shapes within a batch.')
# §3.3 continuous descriptors (B15) — appended to the statistics paragraph
rep('The shape effects are statistically robust.','The shape effects are statistically robust.','The shape effects are statistically robust, and they can be expressed through continuous descriptors as well as classes: at the particle level the drift gradient and the relative amplitude rise with the Corey shape factor (Spearman ρ = 0.42 and 0.54, p < 10⁻⁷) and with the flatness c/b (0.42 and 0.59), so the flattest particles drift and swing least, whereas the noise-corrected tortuosity is unrelated to either (ρ ≤ 0.11); a regression of log ε on CSF, elongation, log dv, and density ratio explains 19% of its variance (31% for σ/Deq), and the shape class adds 8–14%.')
# §3.5 particle-level tests (B19)
rep('The position at which a particle enters the measurement section','correlates with the drift gradient inside the window (Spearman ρ = 0.29, p < 10⁻⁶)','correlates with the drift gradient inside the window (Spearman ρ = 0.29, p < 10⁻⁶ over runs; 0.34 over the 156 particles)')
rep('The position at which a particle enters the measurement section','(55% of the 269 runs with an offset above 0.5 cm, binomial p = 0.14)','(55% of the 269 runs with an offset above 0.5 cm, binomial p = 0.14; 52% of particles, p = 0.69)')
rep('The position at which a particle enters the measurement section','point the same way in 66% of the 285 runs (p < 10⁻⁷)','point the same way in 66% of the 285 runs (p < 10⁻⁷; 68% of particles, p < 10⁻⁵)')
# §3.6 permutation importance of the ensemble + Fig. 6
rep('As Fig. 6A shows, the model reproduces the overall settling-velocity trends','Grouped permutation importance (Section 2.5) attributes the out-of-fold R² to the derived geometric quantities (drop of 0.55 ± 0.17 when shuffled) and the three dimensions (0.46 ± 0.14), with density (0.11 ± 0.04) and the categorical shape code (0.02 ± 0.01) far behind; the impurity-based ranking of Fig. 6B agrees.',
    'Grouped permutation importance of the ensemble (Section 2.5; Fig. 6B) attributes the out-of-fold R² to the derived geometric quantities (drop of 0.53 ± 0.13 when shuffled) and the three dimensions (0.47 ± 0.10), with density (0.13 ± 0.04) and the categorical shape code (0.05 ± 0.02) far behind; the drops of the two geometric groups exceed the total R² because the groups are redundant, each recovering most of what the other carries.')
rep('Fig. 6. ML prediction of settling velocity.','(B) Feature importances of the Random Forest component of the ensemble.','(B) Grouped permutation importance of the ensemble: drop in out-of-fold R² when a feature group is shuffled (mean ± SD over the five folds, 10 shuffles each).')
P=d.paragraphs
for i,p in enumerate(P):
    bl=p._p.findall('.//'+qn('a:blip'))
    if bl and i+1<len(P) and P[i+1].text.startswith('Fig. 6.'):
        d.part.related_parts[bl[0].get(qn('r:embed'))]._blob=open('figures_v24/Fig6_ml_permutation.png','rb').read(); h.LOG.append('Fig. 6 image replaced'); break
d.save('Manuscript_WaterResearch_v24.docx'); open('make_v24_main.log','w').write('\n'.join(h.LOG)); print('main edits',len(h.LOG))
# ================================================================= SUPPLEMENT: Text S6 + Tables S7, S8
h.doc=Document('Supplementary_Material_v23.docx'); d=h.doc; h.LOG.clear()
refhdr=h.find_par('Supplementary references'); body_tpl=d.paragraphs[3]; hdr_tpl=h.find_par('Text S5. Comparison with the environmental 3D dataset')
def add_par(after, text, tpl):
    e=copy.deepcopy(tpl._p)
    for r in e.findall(qn('w:r')): e.remove(r)
    after.addnext(e); p=Paragraph(e,refhdr._parent); h.set_par(p,text) if False else None
    r=p.add_run(''); 
    # reuse helper markup via set_par needs a run: add one then set
    p.add_run('x'); h.set_par(p,text); return e
anchor=refhdr._p.getprevious()
seq=[('h','Text S6. Machine-learning validation: fold assignments, batch hold-out, density sensitivity, and explicit formulas'),
('p','Random folds. The ensemble (Random Forest, 100 trees, maximum depth 10, minimum leaf 4; multilayer perceptron with one hidden layer of 128 units, α = 0.01, early stopping; weights 0.7/0.3) was evaluated with five-fold cross-validation on the 240 particles. The fold assignment of the main text uses seed 42; the same evaluation was repeated with seeds 1–4, giving pooled out-of-fold R² of 0.867 ± 0.003 for the ensemble and 0.857 ± 0.006 for the batch-mean predictor over the five assignments (paired difference +0.010 ± 0.005). Rescored without the 16 spheres, the same predictions give 0.790 ± 0.007 and 0.804 ± 0.007 (difference −0.014 ± 0.006); 78% of the predictions of either predictor fall within ±20% of the measured velocity. Nested cross-validation (inner three-fold search over tree depth, minimum leaf, α, and ensemble weight) gives 0.860 ± 0.047; XGBoost and LightGBM with their hyperparameters selected inside each fold (20 random draws) give 0.836 ± 0.049 and 0.852 ± 0.048.'),
('p','Batch hold-out. The 240 particles belong to 21 production batches (polymer batch × shape). Holding out whole batches gives a pooled out-of-fold R² of 0.24 with the deterministic GroupKFold(5) assignment of the main text, 0.254 ± 0.057 (range 0.18–0.31) over five random assignments of the batches to five folds, and 0.261 (mean absolute percentage error 36%, 35% of the predictions within ±20%) with each batch held out in turn. Table S7 lists the per-batch errors of the leave-one-batch-out run: the median over batches is 27% (interquartile range 16–46%); the largest errors occur for the two disk batches (68% and 145%), whose geometry has no counterpart in the other batches, and for the three ABS batches (64–66%), whose particles are the slowest of their shapes.'),
('p','Density sensitivity. With the nominal polymer density in place of the caliper density the random-fold R² rises to 0.927 and the batch-held-out R² to 0.424 (error 29%); with density removed from the features the values are 0.849 and 0.238. The caliper density therefore adds noise rather than information to the model.'),
('p','Explicit formulas. Table S8 compares the ensemble with explicit settling-velocity formulas applied to the same particles without fitting: Dietrich (1982) with the Corey shape factor at P = 3.5 (disks at CSF = 0.2); the shape-wise drag coefficients of Goral et al. (2023), which cover the spheres (Schiller–Naumann), cylinders (their Eq. 19 with d_{D} = 3πd/8 and the Reynolds number on the nominal diameter), disks and cubes (C_{D} = 1.12 with d_{D} = 3c/2 and 3a/2), and box prisms (C_{D} = 1.31, d_{D} = 3c/2, Reynolds number on √(ab)), and leave the half cylinders and wedge prisms uncovered; the sinking law of Waldschläger and Schüttrumpf (2019), C_{D} = 3/(CSF·Re^{1/3}) on the nominal diameter; and the cylinder formula of Khatmullina and Isachenko (2017), w = (π/2ν) g′ D L / (55.238 L + 12.691) in millimetre units. The last two were implemented as in the TrackMPD model (Jalón-Rojas et al., 2019) and are applied here outside their calibration ranges. The per-particle predictions are available from the corresponding author on request.'),
('p','Table S7 Leave-one-batch-out errors of the ensemble by production batch (sorted by error). MAPE: mean absolute percentage error; random: five-fold random assignment (seed 42); LOBO: batch held out; bias: mean predicted-to-measured ratio under LOBO.'),
('t7',None),
('p','Table S8 Explicit formulas and the ensemble on the same particles. n: particles covered; ratio: median predicted-to-measured velocity; within 20%: share of particles predicted within ±20%. Ensemble rows: out-of-fold predictions (random folds, seed 42) and leave-one-batch-out.'),
('t8',None)]
import pandas as pd
tb=pd.read_csv('table_S7_lobo_batches_v24.csv')
def make_table(rows_data, header, after):
    t=d.add_table(rows=1+len(rows_data),cols=len(header)); t.style=d.tables[1].style
    for j,hh in enumerate(header): t.rows[0].cells[j].text=hh
    for i,r in enumerate(rows_data):
        for j,v in enumerate(r): t.rows[i+1].cells[j].text=str(v)
    after.addnext(t._tbl); return t._tbl
for kind,text in seq:
    if kind=='h':
        e=copy.deepcopy(hdr_tpl._p); anchor.addnext(e); anchor=e; h.set_par(Paragraph(e,refhdr._parent),text)
    elif kind=='p':
        e=copy.deepcopy(body_tpl._p); anchor.addnext(e); anchor=e; h.set_par(Paragraph(e,refhdr._parent),text)
    elif kind=='t7':
        rows=[[r.batch,r['shape'],int(r.n),f'{r.w_mean:.1f}',f'{r.MAPE_random:.0f}',f'{r.MAPE_LOBO:.0f}',f'{r.bias_LOBO:.2f}'] for _,r in tb.iterrows()]
        anchor=make_table(rows,['Batch','Shape','n','w (cm/s)','MAPE random (%)','MAPE LOBO (%)','Bias LOBO'],anchor)
    elif kind=='t8':
        rows=[['Dietrich (1982), CSF, P = 3.5','240','0.33','3.42','33','1.02','34'],['Goral et al. (2023), shape-wise','181','−0.15','4.67','42','1.03','30'],['Waldschläger and Schüttrumpf (2019), sinking','240','−4.27','9.57','80','1.69','19'],['Khatmullina and Isachenko (2017), cylinders','75','−84','29.7','276','3.65','0'],['Ensemble, random folds (out-of-fold)','240','0.87','1.52','14','0.99','77'],['Ensemble, leave-one-batch-out','240','0.26','3.59','36','–','35']]
        anchor=make_table(rows,['Predictor','n','R²','RMSE (cm/s)','MAPE (%)','Ratio','Within 20% (%)'],anchor)
# supplementary reference for TrackMPD
last=d.paragraphs[-1]; e=copy.deepcopy(body_tpl._p); last._p.addnext(e); h.set_par(Paragraph(e,refhdr._parent),'Jalón-Rojas, I., Wang, X.H., Fredj, E., 2019. A 3D numerical model to Track Marine Plastic Debris (TrackMPD): sensitivity of microplastic trajectories and fates to particle dynamical properties and physical processes. Mar. Pollut. Bull. 141, 256–272.')
d.save('Supplementary_Material_v24.docx'); print('supplement ok', len(d.tables),'tables')
