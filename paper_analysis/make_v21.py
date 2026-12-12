import sys, copy; sys.path.insert(0,'.')
import docx_edit_helpers as h
from docx import Document
SRC='Manuscript_WaterResearch_v20.docx'; OUT='Manuscript_WaterResearch_v21.docx'
h.doc=Document(SRC); d=h.doc
def rep(anchor, old, new): h.replace_in_par(h.find_par(anchor), old, new)
# Abstract
rep('A machine-learning ensemble trained on geometry','only 0.01 above a predictor that uses the batch mean alone, and failed for held-out batches (0.24)','no better than a predictor that uses the batch mean alone, and failed for held-out batches (R² 0.24–0.26)')
# §2.5
rep('Two further evaluations use the same particles','grouped cross-validation that holds out whole production batches (polymer batch × shape, 21 batches), and a batch-mean predictor','grouped cross-validation that holds out whole production batches (polymer batch × shape, 21 batches), repeated over five random assignments of the batches to folds and as leave-one-batch-out, and a batch-mean predictor')
rep('Two further evaluations use the same particles','replaces the impurity-based importance for interpretation.','replaces the impurity-based importance for interpretation; as a sensitivity test the model is also trained with the nominal polymer density in place of the caliper density and without any density.')
# §3.6 ¶107: sphere-free paired comparison
rep('Third, and decisive, the batch-mean predictor','a difference within the fold-to-fold scatter.','a difference within the fold-to-fold scatter. Scored without the spheres, the same paired comparison reverses: 0.790 ± 0.007 for the ensemble against 0.804 ± 0.007 for the batch mean (difference −0.014 ± 0.006), and both place 78% of the predictions within ±20%.')
# §3.6 ¶114: grouped CV replication
rep('How far the model generalises depends on what is held out.',
    'When whole batches are held out instead (grouped five-fold cross-validation), the pooled out-of-fold R² falls from 0.87 to 0.24, with a mean absolute percentage error of 37%;',
    'When whole batches are held out instead, the pooled out-of-fold R² falls from 0.87 to 0.24 (grouped five-fold cross-validation; 0.25 ± 0.06 over five random assignments of the 21 batches to folds, range 0.18–0.31; 0.26 with each batch held out in turn), with a mean absolute percentage error of 36–37% (median over batches 27%, interquartile range 16–46%);')
rep('How far the model generalises depends on what is held out.',
    'Rebuilding the disk features from the mass-based volume (Section 2.4) leaves the cross-validated R² unchanged (0.859 ± 0.035).',
    'Rebuilding the disk features from the mass-based volume (Section 2.4) leaves the cross-validated R² unchanged (0.859 ± 0.035). The caliper density, whose batch means for one polymer range from 1,131 to 1,414 kg/m³ (Supplementary Text S4), is the noisiest feature: replacing it by the nominal polymer density raises the random-fold R² to 0.93 and the batch-held-out R² to 0.42 (error 29%), whereas removing it altogether changes little (0.85 and 0.24), so the measured densities add noise rather than information, and an out-of-batch error of 29–36% bounds what geometry and polymer identity predict for a new batch.')
rep('How far the model generalises depends on what is held out.',
    'Formulas developed for MPs (Khatmullina and Isachenko, 2017; Waldschläger and Schüttrumpf, 2019; Yu et al., 2022) take inputs that our particle records do not all provide and were not evaluated here; Dietrich (1982) serves as the sediment reference.',
    'Formulas developed for MPs fare no better on these particles. The shape-wise drag coefficients of Goral et al. (2023), which cover 181 of the 240 particles (spheres, cylinders, disks, cubes, and box prisms, largely within their Reynolds-number ranges), predict the spheres, disks, cubes, and box prisms to within 20–27% (median predicted-to-measured ratios 0.78–0.96) but overpredict the cylinders by 65%, for an overall error of 42%; the sinking law of Waldschläger and Schüttrumpf (2019) with the Corey shape factor, C_{D} = 3/(CSF·Re^{1/3}) on the nominal diameter, overpredicts by 69% at the median (error 80%); and the cylinder formula of Khatmullina and Isachenko (2017), calibrated on much slower cylinders, overpredicts our cylinders (Re_{p} ≈ 800) by a factor of 3.7. Dietrich (1982) therefore remains the reference formula here.')
# Table 5: Std for held-out row + new Goral row + caption note
t5=[t for t in d.tables if t.rows[0].cells[0].text.strip()=='Model'][0]
for row in t5.rows:
    if row.cells[0].text.strip().startswith('Ensemble, batches held out'): h.set_par(row.cells[4].paragraphs[0],'0.06†')
last=t5.rows[-1]; new=copy.deepcopy(last._tr); last._tr.addnext(new)
from docx.table import _Row
nr=_Row(new,t5)
for c,v in zip(nr.cells,['Goral et al. (2023) shape-wise formula, no fitting (181)','181','–','−0.15*','–','–','–']): h.set_par(c.paragraphs[0],v)
rep('Table 5 ML model performance.','*Pooled out-of-fold R².','*Pooled out-of-fold R². †Standard deviation of the pooled R² over five random assignments of the 21 batches to folds; leave-one-batch-out gives 0.26.')
d.save(OUT); open('make_v21.log','w').write('\n'.join(h.LOG)); print(len(h.LOG),'edits')
