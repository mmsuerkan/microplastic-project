"""v20-specific strings (B cluster) — must all be present in the main text."""
import os, docx
HERE=os.path.dirname(os.path.abspath(__file__))
t=' '.join(p.text for p in docx.Document(os.path.join(HERE,'Manuscript_WaterResearch_v24.docx')).paragraphs)
tabs=' '.join(c.text for tb in docx.Document(os.path.join(HERE,'Manuscript_WaterResearch_v24.docx')).tables for r in tb.rows for c in r.cells)
items=['658 of these releases','1,238 single-camera recordings','925 yielded a usable track (75%)','in 226; no detection in 67','322 of them could be paired','reconstructed in 3D (91%)','925 tracks, 3.9 per particle',
 '(0.19 against 0.64 for cubes and 1.01 for wedge prisms','ICC of 0.27 (MAK, 147 particles, 362 tracks)','0.38 (ANG, 164 particles, 446 tracks)','give 0.26 and 0.24','median 2.4 cm, 90th percentile 6.3 cm','Spearman ρ = 0.29','55% of the 269 runs','66% of the 285 runs','Spearman ρ = 0.55','0.82 times the mean','falls from 0.41 to 0.30','239 unpaired tracks','0.078 against 0.084; Mann–Whitney p = 0.05','0.790 ± 0.007 for the ensemble against 0.804 ± 0.007','difference −0.014 ± 0.006','0.25 ± 0.06 over five random assignments','range 0.18–0.31; 0.26 with each batch','median over batches 27%, interquartile range 16–46%','raises the random-fold R² to 0.93 and the batch-held-out R² to 0.42 (error 29%)','(0.85 and 0.24)','cover 181 of the 240 particles','within 20–27% (median predicted-to-measured ratios 0.78–0.96)','overpredict the cylinders by 65%, for an overall error of 42%','overpredicts by 69% at the median (error 80%)','by a factor of 3.7','R² 0.24–0.26','0.84 ± 0.05 and LightGBM 0.85 ± 0.05','Galileo numbers of 66–1,565','φx medians 5.4, 5.0, and 4.3%','6.2, 4.9, and 2.9%; p = 0.02','Spearman ρ = 0.42 and 0.54','explains 19% of its variance (31% for σ/Deq)','0.34 over the 156 particles','52% of particles, p = 0.69','68% of particles, p < 10⁻⁵','(drop of 0.53 ± 0.13 when shuffled)','density (0.13 ± 0.04)','400 px or about 17 cm','yield is 65–81% for every shape']
ok=0
for x in items:
    f=x in t; ok+=f; print(('OK  ' if f else 'MISS'),x)
for x in ['0.50±0.27','0.64±0.36','0.19±0.09','1.01±1.21','0.53±0.51']:
    f=x in tabs; ok+=f; print(('OK  ' if f else 'MISS'),'Table 2',x)
print(f'{ok}/{len(items)+5} found')
