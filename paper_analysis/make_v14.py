#!/usr/bin/env python3
"""v13 -> v14: shape vs size/density confounding (colleague comment, 2026-10-09).
Adds Section 3.3.1, hedges the 'cylinders fastest' claim, limitation sentences, Supplementary Table S3.
Numbers come from confounding_check_v13.py (recomputed here for Table S3)."""
import copy, sys, re
import numpy as np, pandas as pd
from scipy import stats
from docx import Document
from docx.oxml.ns import qn
import docx_edit_helpers as H

SRC, DST = 'Manuscript_WaterResearch_v13.docx', 'Manuscript_WaterResearch_v14.docx'
SUP_SRC, SUP_DST = 'Supplementary_Tables_S1_S2_v11.docx', 'Supplementary_Tables_S1_S3_v14.docx'

# ---------------- numbers (same particle-level table as confounding_check_v13.py) ----------------
r = pd.read_csv('results_3d_refraction_v11.csv'); r['pid'] = r.category + '|' + r.code; r['Deq'] = r.d_eq_cm * 10
pm = r.groupby(['pid', 'shape_name', 'category'], as_index=False).agg(Deq=('Deq', 'mean'), rho=('density_kg_m3', 'mean'),
        w=('settling_velocity_cm_s', 'mean'), V=('horizontal_drift_velocity_cm_s', 'mean'), phi=('tortuosity_pct', 'mean'), eps=('drift_gradient', 'mean'))
short = {'Box Shape Prism': 'BSP', 'Cube': 'Cube', 'Cylinder': 'Cyl', 'Elliptic Cylinder': 'Disk', 'Half Cylinder': 'HC', 'Wedge Shape Prism': 'WSP'}
pm['S'] = pm.shape_name.map(short)
batches = {'RESIN (a=6 r=3)': '6 mm', 'RESIN (a=9 r=4.5)': '9 mm'}
rows, kw = [], {}
for cat, lab in batches.items():
    x = pm[pm.category == cat]
    for s, name in [('Cube', 'Cube'), ('Cyl', 'Cylinder'), ('Disk', 'Disk')]:
        y = x[x.S == s]
        rows.append([lab, name, len(y), f'{y.Deq.median():.1f}', f'{y.rho.median():.0f}', f'{y.w.median():.1f}', f'{y.V.median():.2f}', f'{y.phi.median():.1f}', f'{y.eps.median():.3f}'])
    kw[lab] = {c: stats.kruskal(*[g[c].values for _, g in x.groupby('S')])[1] for c in ['w', 'V', 'phi', 'eps']}
    rows.append([lab, 'Kruskal–Wallis p', '', '', '', f'{kw[lab]["w"]:.3f}', f'{kw[lab]["V"]:.3f}', f'{kw[lab]["phi"]:.3f}', f'{kw[lab]["eps"]:.3f}'])
m = pm[(pm.Deq.between(2.5, 5.5)) & (pm.rho.between(1050, 1250))]
win = {c: stats.kruskal(*[g[c].values for _, g in m.groupby('S')])[1] for c in ['w', 'phi']}
mw = {k: stats.mannwhitneyu(m[m.S == a].w, m[m.S == b].w).pvalue for k, (a, b) in {'cube_cyl': ('Cube', 'Cyl'), 'bsp_cyl': ('BSP', 'Cyl')}.items()}
wmed = m.groupby('S').w.median()
# regression F-test
D = pd.get_dummies(pm.S, drop_first=True).astype(float).values
Xb = np.column_stack([np.ones(len(pm)), np.log(pm.Deq), pm.rho]); Xf = np.column_stack([Xb, D])
def rss(y, X): b = np.linalg.lstsq(X, y, rcond=None)[0]; return ((y - X @ b) ** 2).sum()
reg = {}
for col, y in [('w', np.log(pm.w.values)), ('V', pm.V.values), ('phi', np.log(pm.phi.values)), ('eps', np.log(pm.eps.clip(lower=1e-3).values))]:
    rb, rf, tss = rss(y, Xb), rss(y, Xf), ((y - y.mean()) ** 2).sum()
    F = ((rb - rf) / D.shape[1]) / (rf / (len(y) - Xf.shape[1])); reg[col] = (1 - rb / tss, 1 - rf / tss, 1 - stats.f.cdf(F, D.shape[1], len(y) - Xf.shape[1]))
assert kw['6 mm']['w'] < 0.01 and kw['9 mm']['w'] < 0.01 and kw['6 mm']['phi'] < 0.01 and kw['9 mm']['phi'] < 0.01
assert win['w'] < 1e-3 and win['phi'] > 0.5 and mw['cube_cyl'] < 0.05 and mw['bsp_cyl'] < 1e-3
assert reg['w'][2] < 1e-15 and max(reg[c][2] for c in ['V', 'phi', 'eps']) < 1e-6
b6 = {rw[1]: rw for rw in rows if rw[0] == '6 mm'}; b9 = {rw[1]: rw for rw in rows if rw[0] == '9 mm'}

# ---------------- manuscript ----------------
doc = Document(SRC); H.doc = doc
fp, rp, sp = H.find_par, H.replace_in_par, H.set_par

# E1 §3.3 first paragraph
rp(fp('Several patterns emerge from Fig. 4 and Table 2'),
   'Settling velocity depends strongly on shape (Fig. 4A): cylinders are the fastest (w = 11.32 ± 3.92 cm/s) and disks the slowest (w = 5.80 ± 0.69 cm/s), which calls for explanation given that the disks are among the largest particles in the dataset.',
   'Settling velocity depends strongly on shape (Fig. 4A). In the sample the cylinders settle fastest (w = 11.32 ± 3.92 cm/s), but they are also the largest and densest class; at matched size and density (Section 3.3.1) cubes and box prisms settle faster than cylinders. The disks are the slowest (w = 5.80 ± 0.69 cm/s) by any comparison, which calls for explanation given that the disks are among the largest particles in the dataset.')
# E2 pairwise sentence
rp(fp('cylinders settle faster than disks (adjusted'),
   'cylinders settle faster than disks (adjusted p < 10⁻⁴)',
   'cylinders settle faster than disks (adjusted p < 10⁻⁴; within the same resin batches, by a factor of about three, Section 3.3.1)')
# E3 new Section 3.3.1 before the 3.4 heading
h34 = fp('3.4. Decoupling of tortuosity from net lateral drift')
body_template = fp('Across all shapes, the horizontal velocity V averaged')
h_el = copy.deepcopy(h34._element); b_el = copy.deepcopy(body_template._element)
h34._element.addprevious(h_el); h34._element.addprevious(b_el)
from docx.text.paragraph import Paragraph
h_new, b_new = Paragraph(h_el, h34._parent), Paragraph(b_el, body_template._parent)
sp(h_new, '3.3.1. Separating shape from size and density')
S331 = ('The design is not factorial: shape, size, and density are only partly crossed (Fig. 2A), so the shape means of Table 2 mix the three effects. Three comparisons separate them. '
        'First, the resin print batches contain cubes, cylinders, and disks of the same nominal size, printed from the same material on the same printer (Supplementary Table S3). In both batches the disks settle at about a third of the velocity of the cubes and cylinders '
        f'({b6["Disk"][5]} against {b6["Cube"][5]}–{b6["Cylinder"][5]} cm/s at 6 mm; {b9["Disk"][5]} against {b9["Cube"][5]}–{b9["Cylinder"][5]} cm/s at 9 mm), follow paths two to three times as tortuous '
        f'({b6["Disk"][7]}% against {b6["Cylinder"][7]}–{b6["Cube"][7]}%; {b9["Disk"][7]}% against {b9["Cylinder"][7]}–{b9["Cube"][7]}%), and drift least (ε = {max(float(b6["Disk"][8]), float(b9["Disk"][8])):.2f} against {min(float(b6["Cube"][8]), float(b6["Cylinder"][8]), float(b9["Cube"][8]), float(b9["Cylinder"][8])):.2f}–{max(float(b6["Cube"][8]), float(b6["Cylinder"][8]), float(b9["Cube"][8]), float(b9["Cylinder"][8])):.2f}); '
        f'Kruskal–Wallis p ≤ {max(kw["6 mm"]["w"], kw["9 mm"]["w"], kw["6 mm"]["phi"], kw["9 mm"]["phi"]):.3f} for w and φ in both batches, and p = {kw["9 mm"]["eps"]:.3f} ({kw["6 mm"]["eps"]:.2f}) for ε in the 9-mm (6-mm) batch. '
        f'Second, within a window of matched size and density (D_{{eq}} = 2.5–5.5 mm, ρ_{{p}} = 1,050–1,250 kg/m³; {len(m)} particles of five shapes, no disks), the settling velocity still differs between shapes (Kruskal–Wallis p = {win["w"]:.0e}'.replace('e-04', ' × 10⁻⁴') +
        f'), but the order changes: cubes ({wmed["Cube"]:.1f} cm/s) and box prisms ({wmed["BSP"]:.1f} cm/s) settle faster than cylinders ({wmed["Cyl"]:.1f} cm/s; Mann–Whitney p = {mw["cube_cyl"]:.3f} and p < 10⁻³), and the tortuosity no longer differs among these five shapes (p = {win["phi"]:.2f}). '
        f'Third, a regression of log w on log D_{{eq}} and ρ_{{p}} over all 161 particles leaves the shape effect intact: adding the shape class raises the R² from {reg["w"][0]:.2f} to {reg["w"][1]:.2f} (F-test, p < 10⁻¹⁵), and the same holds for V, φ, and ε (p < 10⁻⁶). '
        'The ranking of the shapes in Table 2 therefore mixes shape with size and density, as the cylinders show, but the contrasts on which the following sections build, the slow, tortuous, non-drifting disks and the dependence of w, V, and ε on shape, survive each control. '
        'The drag factors of Section 3.8, referenced to the volume-equivalent sphere, give the size- and density-normalised ordering of the shapes.')
sp(b_new, S331)
# E4 §4 drift paragraph
rp(fp('the shapes with the largest drift gradients in our data are wedge prisms, cylinders, and cubes (Table 2)'),
   'are wedge prisms, cylinders, and cubes (Table 2).',
   'are wedge prisms, cylinders, and cubes (Table 2; the wedge prisms and cubes also after adjustment for size and density, Section 3.3.1).')
# E5 abstract
ab = fp('Transport models need to know how microplastic particles settle')
rp(ab, 'Tortuosity and net drift are decoupled: disks oscillate about a nearly vertical path, whereas wedge prisms and cylinders drift to one side with little oscillation.',
   'Compared with cubes and cylinders of the same size and material, disks settle at a third of the velocity along the most tortuous paths and drift least, whereas wedge prisms drift to one side with little oscillation: tortuosity and net drift are decoupled.')
rp(ab, ' when whole batches were held out, the level of an explicit sediment formula;', ' when whole batches were held out;')
rp(ab, 'measured densities (1,007–1,496 kg/m³), of five polymer types in six non-spherical shapes', 'measured densities (1,007–1,496 kg/m³) in six non-spherical shapes')
H.LOG.append(f'abstract words: {len(ab.text.split())}')
# E6 §3.10 (ii)
rp(fp('(ii) Controlled geometry isolates the effects of shape from those of density.'),
   '(ii) Controlled geometry isolates the effects of shape from those of density.',
   '(ii) Controlled geometry, with same-batch comparisons at equal size and material, isolates the effects of shape from those of size and density (Section 3.3.1).')
# E7 conclusions intro
rp(fp('over six shape categories. The main conclusions are these.'),
   'over six shape categories. The main conclusions are these.',
   'over six shape categories. Shape, size, and density are only partly crossed in the design, so the shape contrasts below were checked within print batches of equal size and material and after adjustment for size and density (Section 3.3.1). The main conclusions are these.')
# E8 appendix
rp(fp('Supplementary Tables S1 and S2 accompany this article.'), 'Supplementary Tables S1 and S2 accompany', 'Supplementary Tables S1–S3 accompany')
doc.save(DST)

# ---------------- supplementary ----------------
s = Document(SUP_SRC)
title = [p for p in s.paragraphs if p.text.startswith('Controlled-geometry micro- and mesoplastics')][0]
new_title = doc.paragraphs[0].text
tr = title.runs; tr[0].text = new_title
for x in tr[1:]: x.text = ''
cap_template = [p for p in s.paragraphs if p.text.startswith('Table S2')][0]
note_template = [p for p in s.paragraphs if p.text.startswith('Note: φ decreases')][0]
cell_run = s.tables[0].rows[1].cells[0].paragraphs[0].runs[0]
head_run = s.tables[0].rows[0].cells[0].paragraphs[0].runs[0]
cap = s.add_paragraph(style=cap_template.style)
cr = cap.add_run('Table S3 Same-batch comparison of shapes at equal nominal size and material: medians over particles of the resin print batches (refraction-corrected trajectories, unsmoothed; D');
cr._element.insert(0, copy.deepcopy(cap_template.runs[0]._element.find(qn('w:rPr')))) if cap_template.runs[0]._element.find(qn('w:rPr')) is not None else None
sub = cap.add_run('eq'); sub.font.subscript = True
cap.add_run(' and ρ are the caliper-based values of Table 1; the drag analysis of Section 3.8 uses the mass-based disk volumes instead). Kruskal–Wallis p compares the three shapes within a batch.')
hdr = ['Batch', 'Shape', 'n', 'D_{eq} (mm)', 'ρ (kg/m³)', 'w (cm/s)', 'V (cm/s)', 'φ (%)', 'ε']
t = s.add_table(rows=1 + len(rows), cols=len(hdr)); t.style = s.tables[0].style
def fill(cell, text, template):
    p = cell.paragraphs[0]
    for part in re.split(r'(_\{[^}]*\})', str(text)):
        if not part: continue
        sub = part.startswith('_{')
        run = p.add_run(part[2:-1] if sub else part)
        rpr = template._element.find(qn('w:rPr'))
        if rpr is not None: run._element.insert(0, copy.deepcopy(rpr))
        if sub: run.font.subscript = True
from docx.shared import Cm
widths = [1.5, 3.2, 0.9, 1.7, 1.9, 1.6, 1.6, 1.5, 1.5]
t.autofit = False
for j, wdt in enumerate(widths): t.columns[j].width = Cm(wdt)
for row in t.rows:
    for j, wdt in enumerate(widths): row.cells[j].width = Cm(wdt)
tblPr = t._tbl.tblPr; lay = tblPr.makeelement(qn('w:tblLayout'), {qn('w:type'): 'fixed'}); tblPr.append(lay)
for j, h in enumerate(hdr): fill(t.rows[0].cells[j], h, head_run)
for i, rw in enumerate(rows, 1):
    for j, v in enumerate(rw): fill(t.rows[i].cells[j], v, cell_run)
pw = f'{win["w"]:.0e}'.replace('e-04', ' × 10⁻⁴').replace('e-05', ' × 10⁻⁵')
note = s.add_paragraph(style=note_template.style)
nr = note.add_run(f'Note: the window analysis of Section 3.3.1 (D');
sub = note.add_run('eq'); sub.font.subscript = True
note.add_run(f' = 2.5–5.5 mm, ρ = 1,050–1,250 kg/m³; {len(m)} particles; no disks) gives Kruskal–Wallis p = {pw} for w and {win["phi"]:.2f} for φ; cubes ({wmed["Cube"]:.1f} cm/s) and box prisms ({wmed["BSP"]:.1f} cm/s) settle faster than cylinders ({wmed["Cyl"]:.1f} cm/s). '
             f'The regression of log w on log D'); sub2 = note.add_run('eq'); sub2.font.subscript = True; note.add_run(f' and ρ over all 161 particles gives R² = {reg["w"][0]:.2f} without and {reg["w"][1]:.2f} with the shape class (F-test p < 10⁻¹⁵); for V, φ, and ε the shape term is likewise significant (p < 10⁻⁶). Script: confounding_check_v13.py.'.replace('e-04', ' × 10⁻⁴'))
s.save(SUP_DST)
print('\n'.join(H.LOG)); print('saved', DST, SUP_DST)
print('S331:', S331)
