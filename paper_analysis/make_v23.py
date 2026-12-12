"""v23: supplement brought in line with v20–v22 (chain, sigma basis, St, time base, refraction note, S4 de-duplication, S5, references) + one main-text budget clause."""
import sys, copy; sys.path.insert(0,'.')
import docx_edit_helpers as h
from docx import Document
from docx.text.paragraph import Paragraph
# ------------------------------------------------------------------ supplement
h.doc=Document('Supplementary_Material_v16.docx'); d=h.doc; h.LOG.clear()
def rep(anchor, old, new): h.replace_in_par(h.find_par(anchor), old, new)
# Text S1 ¶3
rep('For all 348 pairs the median end-of-window divergence','For all 348 pairs the median end-of-window divergence was 1.6 cm (5.6% of the window), and the divergence grew linearly in time, which pointed to small manual trimming offsets between the two recordings rather than camera clock drift.',
    'For the 322 pairs of the 240-particle set the median end-of-window divergence was 1.6 cm (5.6% of the window), and the divergence grew linearly in time, which pointed to manual trimming offsets between the two recordings rather than camera clock drift: the frame counts of the two cameras for the same release differ by 5.9% at the median and by 36% at the 90th percentile, with no preferred camera (MAK longer in 64% of 330 releases).')
rep('For the 322 pairs of the 240-particle set','Instead they contributed to the run-to-run velocity variability quantified in Section 2.3 of the main text.',
    'They do enter the settling velocity, which uses the mean of the two frame counts: ±3.0% at the median and ±18% at the 90th percentile (Table S1); the single-camera velocities of the two views differ by 4.3% at the median.')
rep('For the 322 pairs of the 240-particle set','The model gives a horizontal-to-vertical magnification of 1.29 on the axis,','The model gives a horizontal-to-vertical magnification of 1.29 on the axis (referred, like the pixel scale, to the apparent depth of the particle; referred to the true camera distance it equals the paraxial factor n = 1.333),')
rep('For the 322 pairs of the 240-particle set','Motion blur at the 1/100 s exposure elongates the sphere image vertically by 1–2.7 mm at 10–27 cm/s, which lowers the measured width-to-height ratio and makes this check conservative; the correction itself does not depend on it, because the centroid of a symmetric blur is unbiased.',
    'Motion blur at the 1/100 s exposure elongates the sphere image vertically by 1–2.7 mm at 10–27 cm/s and lowers the measured width-to-height ratio, so the ratios cannot be converted into an absolute magnification; the quantitative validation is the gradient of the ratio with depth, which the blur does not affect. The correction itself does not depend on the blur, because the centroid of a symmetric blur is unbiased.')
# Text S1 ¶4 de-duplicate
rep('Synchronisation test. The cameras are not hardware-triggered','Synchronisation test. The cameras are not hardware-triggered; the two z-traces, aligned at the window entry, diverge at the exit by a median of 1.6 cm (5.6% of the window; 90th percentile equivalent to 45 frames), linearly in time, which indicates a scale or trimming difference between the recordings rather than clock drift. The views are paired on the normalised vertical position, so a pairing error acts on the horizontal metrics as a phase shift between x and y. As an upper bound we converted',
    'Synchronisation test. Because the views are paired on the normalised vertical position, a pairing error acts on the horizontal metrics as a phase shift between x and y; the 90th-percentile divergence corresponds to 45 frames. As an upper bound we converted')
# Text S1 ¶5 noise
rep('Eq. (3) averages the instantaneous horizontal speed','is about 0.16 mm per axis;','is 0.14–0.24 mm per axis depending on the shape (0.17 mm on average, 0.3–0.6 px);')
# Table S1 caption + row
rep('Table S1 Uncertainty budget of the trajectory metrics.','the noise entry from the centroid noise of the tracks.','the noise entry from the centroid noise of the tracks; the time-base entry from the frame counts of the two cameras for the same release (330 releases).')
t0=d.tables[0]
for row in t0.rows:
    if row.cells[0].text.startswith('Inter-camera scale/trimming'):
        for c,v in zip(row.cells,['Inter-camera frame-count (trimming) difference','w: ±3.0% (median), ±18% (90th pct); horizontal metrics through the pairing (synchronisation row)','frame counts differ by 5.9% (median), 36% (90th pct)','frame counts of the two cameras, same release']): h.set_par(c.paragraphs[0],v)
# Table S2 note
rep('Note: the settling velocity, the normalised drift and the drift gradient are unchanged','the tortuosity by about 45%.','the tortuosity by about 48%.')
# Text S3
rep('Sections 3.3–3.5 of the main text showed that particle shape sets both','Sections 3.3–3.5 of the main text showed that particle shape sets both the settling velocity and the lateral drift.','Sections 3.3–3.5 of the main text showed that shape sets the settling velocity and the form of the horizontal motion, while the net drift is only weakly repeatable.')
# Text S4: compact ¶24 -> opening only; sphere discussion moved to the Table S5 paragraph
p24=h.find_par('The densities were measured for this analysis alone, and it is exploratory')
h.set_par(p24,'The densities were measured for this analysis alone, and it is exploratory. Because the drag coefficient is proportional to the excess density, the caliper-based densities limit what Fig. S3 can show, as detailed below; the drag statistics are therefore restricted to the runs with ρ_{p} − ρ_{w} ≥ 100 kg/m³ (234 runs, 131 particles) and reported as indicative. Shape-explicit drag laws for plastic particles (Condo-Colcha et al., 2026) can use the enhancement factors below once the densities are measured hydrostatically.')
rep('In more detail, Fig. S3 plots the drag coefficient','In more detail, Fig. S3 plots','Fig. S3 plots')
rep('Table S5 lists the reference spheres','and the measured-to-predicted ratio with the caliper density and with the resin density of the cubes.',
    'and the measured-to-predicted ratio with the caliper density and with the resin density of the cubes. The 16 spheres give a median measured-to-predicted velocity ratio of 1.04 with their caliper densities, but the two print sizes separate (1.36 for the 6.3-mm and 0.88 for the 9.1-mm spheres) and individual ratios span 0.71–1.50. With the density of the resin cubes (1,150 kg/m³) for all spheres the two sizes agree (medians 1.08 and 1.04; overall 1.07), which identifies the caliper densities of the spheres as the main source of the split. The remaining spread (0.72–1.35) has two sources: six spheres whose line-to-line records contain outliers at about half the modal velocity (standard deviations of 5–8 cm/s; timing failures rather than hydrodynamics), and three 9.1-mm spheres with a single accepted record each (SP-2, SP-3, SP-7), whose ratios of 1.07–1.35 rest on one timing. The spheres therefore validate the velocity measurement at the 10% level once the density is fixed, and we use them only for this check.')
rep('Among the retained runs, every shape class settles with more drag','a change of up to 30%, while the overall factor','a change of up to 25%, while the overall factor')
# Text S5 (iii) + Table S4 rows
rep('Our study offers four key advances.','(iii) Measured density allows the drag coefficient to be computed, with the uncertainty quantified in Text S4.','(iii) Caliper-based densities allow an exploratory drag analysis (Text S4).')
t4=d.tables[4]
for row in t4.rows:
    k=row.cells[0].text.strip()
    if k=='ML prediction': h.set_par(row.cells[2].paragraphs[0],'R² = 0.859 (random folds); 0.24–0.26 (batches held out)')
    if k=='w range (cm/s)': h.set_par(row.cells[2].paragraphs[0],'3.6–26.8 (non-spherical shapes; spheres up to 28.5)')
# Table S6: sigma/Deq on the amplitude basis; f, St only where ≥5 oscillations
t5=d.tables[5]; sig={'Box prism':'0.50','Cube':'0.64','Cylinder':'0.50','Disk':'0.19','Half cyl.':'0.33','Wedge prism':'1.01','All shapes':'0.53'}
for row in t5.rows[1:]:
    k=row.cells[0].text.strip(); h.set_par(row.cells[10].paragraphs[0],sig[k])
    if k in ('Cube','Cylinder','Wedge prism'):
        h.set_par(row.cells[11].paragraphs[0],'n.r.'); h.set_par(row.cells[12].paragraphs[0],'n.r.')
    if k=='All shapes':
        h.set_par(row.cells[11].paragraphs[0],'–'); h.set_par(row.cells[12].paragraphs[0],'–')
rep('Table S6 Tortuosity decomposition by shape','σ/Deq: relative oscillation amplitude; f: dominant frequency of the detrended horizontal coordinates (median); St = f·Deq/w (median).',
    'σ/D_{eq}: relative oscillation amplitude (σ of Section 2.4 over D_{eq}, as in Table 2); f: dominant frequency of the detrended horizontal coordinates (median); St = f·D_{eq}/w (median); both are given only for the shapes whose records hold at least five oscillations (disks about eight, half cylinders and box prisms about six); n.r.: not resolved (two to three oscillations per record at a frequency resolution of about 0.3 Hz).')
# Supplementary references
last=d.paragraphs[-1]
hdr=copy.deepcopy(h.find_par('Text S5. Comparison with the environmental 3D dataset')._p); last._p.addnext(hdr); ph=Paragraph(hdr,last._parent); h.set_par(ph,'Supplementary references')
body=d.paragraphs[3]
refs=['Clift, R., Grace, J.R., Weber, M.E., 1978. Bubbles, Drops, and Particles. Academic Press, New York.',
      'Condo-Colcha, F., Niven, R.K., Kramer, M., 2026. A shape-based model for drag and terminal velocity of non-spherical plastic particles. Water Resour. Res. 62, e2025WR041587.']
anchor=hdr
for r in refs:
    e=copy.deepcopy(body._p); anchor.addnext(e); anchor=e; h.set_par(Paragraph(e,last._parent),r)
d.save('Supplementary_Material_v23.docx'); open('make_v23_sup.log','w').write('\n'.join(h.LOG)); print('supplement edits',len(h.LOG))
# ------------------------------------------------------------------ main text: budget clause + supplement version reference
h.doc=Document('Manuscript_WaterResearch_v22.docx'); h.LOG.clear()
rep('Each camera views the particle through the curved wall','the inter-camera scale (4%)','the inter-camera trimming difference (through the pairing)')
h.doc.save('Manuscript_WaterResearch_v23.docx'); print('main edits',len(h.LOG))
