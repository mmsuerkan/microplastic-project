"""v20-specific strings (B cluster) — must all be present in the main text."""
import os, docx
HERE=os.path.dirname(os.path.abspath(__file__))
t=' '.join(p.text for p in docx.Document(os.path.join(HERE,'Manuscript_WaterResearch_v20.docx')).paragraphs)
tabs=' '.join(c.text for tb in docx.Document(os.path.join(HERE,'Manuscript_WaterResearch_v20.docx')).tables for r in tb.rows for c in r.cells)
items=['658 of these releases','1,238 single-camera recordings','925 yielded a usable track (75%)','insufficient movement in 226, no detection in 67','322 of them could be paired','reconstructed in 3D (91%)','925 tracks, 3.9 per particle',
 '(0.19 against 0.64 for cubes and 1.01 for wedge prisms','ICC of 0.27 (MAK, 147 particles, 362 tracks)','0.38 (ANG, 164 particles, 446 tracks)','give 0.26 and 0.24','median 2.4 cm, 90th percentile 6.3 cm','Spearman ρ = 0.29','55% of the 269 runs','66% of the 285 runs','Spearman ρ = 0.55','0.82 times the mean','falls from 0.41 to 0.30','239 unpaired tracks','0.078 against 0.084; Mann–Whitney p = 0.05']
ok=0
for x in items:
    f=x in t; ok+=f; print(('OK  ' if f else 'MISS'),x)
for x in ['0.50±0.27','0.64±0.36','0.19±0.09','1.01±1.21','0.53±0.51']:
    f=x in tabs; ok+=f; print(('OK  ' if f else 'MISS'),'Table 2',x)
print(f'{ok}/{len(items)+5} found')
