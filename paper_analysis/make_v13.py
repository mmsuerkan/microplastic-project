#!/usr/bin/env python3
"""Build Manuscript_WaterResearch_v13.docx from v12: kinematic headline, user's check-point notes applied.
Anchor-controlled edits; v12 is never written. Subscript/superscript markup in new text: _{x} and ^{x}."""
import copy, re, sys, os
from docx import Document
from docx.oxml.ns import qn

SRC = sys.argv[1]
DST = sys.argv[2]
doc = Document(SRC)
P = doc.paragraphs
LOG = []

# ---------- helpers ----------
def find_par(anchor, must=True):
    hits = [p for p in doc.paragraphs if anchor in p.text]
    if len(hits) != 1:
        if must:
            raise SystemExit(f'anchor not unique/found ({len(hits)}): {anchor!r}')
        return None
    return hits[0]

TOK = re.compile(r'_\{([^}]*)\}|\^\{([^}]*)\}')

def make_runs(template_run, markup):
    """Yield new w:r elements with rPr copied from template_run, honouring _{sub} ^{sup} markup."""
    out = []
    pos = 0
    def new_run(text, sub=False, sup=False):
        r = copy.deepcopy(template_run._element)
        for child in list(r):
            if child.tag != qn('w:rPr'):
                r.remove(child)
        rpr = r.find(qn('w:rPr'))
        if rpr is None:
            rpr = r.makeelement(qn('w:rPr'), {})
            r.insert(0, rpr)
        for va in rpr.findall(qn('w:vertAlign')):
            rpr.remove(va)
        if sub or sup:
            va = rpr.makeelement(qn('w:vertAlign'), {qn('w:val'): 'subscript' if sub else 'superscript'})
            rpr.append(va)
        t = r.makeelement(qn('w:t'), {})
        t.text = text
        t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        r.append(t)
        return r
    for m in TOK.finditer(markup):
        if m.start() > pos:
            out.append(new_run(markup[pos:m.start()]))
        if m.group(1) is not None:
            out.append(new_run(m.group(1), sub=True))
        else:
            out.append(new_run(m.group(2), sup=True))
        pos = m.end()
    if pos < len(markup):
        out.append(new_run(markup[pos:]))
    return out

def plain(markup):
    return TOK.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), markup)

def replace_in_par(p, old, new_markup, count=1):
    """Run-aware replacement of `old` (plain text, may span runs) by new markup; formatting of the first touched run is inherited."""
    done = 0
    while True:
        runs = p.runs
        texts = [r.text for r in runs]
        full = ''.join(texts)
        idx = full.find(old)
        if idx < 0:
            break
        # locate start/end runs
        acc = 0; s_i = e_i = None
        for i, t in enumerate(texts):
            if s_i is None and acc + len(t) > idx:
                s_i, s_off = i, idx - acc
            if acc + len(t) >= idx + len(old):
                e_i, e_off = i, idx + len(old) - acc
                break
            acc += len(t)
        template = runs[s_i]
        suffix = texts[e_i][e_off:]
        if s_i == e_i:
            runs[s_i].text = texts[s_i][:s_off]
        else:
            runs[s_i].text = texts[s_i][:s_off]
            for j in range(s_i + 1, e_i):
                runs[j].text = ''
            runs[e_i].text = ''
        new_elems = make_runs(template, new_markup)
        if suffix:
            new_elems.append(make_runs(template, suffix)[0])
        anchor = runs[s_i]._element
        for el in new_elems:
            anchor.addnext(el)
            anchor = el
        done += 1
        if done >= count:
            break
    if done == 0:
        raise SystemExit(f'text not found in paragraph: {old[:60]!r}')
    LOG.append(f'replace ({done}x): {old[:50]!r} -> {plain(new_markup)[:50]!r}')
    return done

def set_par(p, new_markup):
    runs = p.runs
    template = runs[0]
    new_elems = make_runs(template, new_markup)
    for r in runs:
        p._element.remove(r._element)
    # insert after pPr if present
    ppr = p._element.find(qn('w:pPr'))
    anchor = ppr
    for el in new_elems:
        if anchor is None:
            p._element.insert(0, el)
        else:
            anchor.addnext(el)
        anchor = el
    LOG.append(f'rewrite: {plain(new_markup)[:60]!r}')

def delete_par(p):
    LOG.append(f'delete paragraph: {p.text[:50]!r}')
    p._element.getparent().remove(p._element)

# ---------- 1. Title ----------
set_par(find_par('Controlled-geometry micro- and mesoplastics in three-dimensional settling'),
        'Three-dimensional settling kinematics of controlled-geometry micro- and mesoplastics: repeatable velocities, stochastic lateral drift, and geometric prediction')

# ---------- 2. Highlights ----------
set_par(find_par('Shape raises drag 1.5–3.8 times above the sphere'),
        'Tortuosity and net drift are decoupled: disks oscillate, wedge prisms drift')

# ---------- 3. Abstract ----------
ABSTRACT = ('Transport models need to know how microplastic particles settle in three dimensions (3D). The few 3D studies available used environmental particles of unmeasured density, mostly released once. Here we examine the settling of 240 micro- and mesoplastic particles with controlled geometries and measured densities (1,007–1,496 kg/m³), of five polymer types in six non-spherical shapes, with spheres as a reference, and released three times each. A dual-camera system, corrected for refraction at the column wall, yielded 293 3D trajectories for 161 particles. Repeated releases show that the settling velocity (3.6–26.8 cm/s) and the horizontal velocity are properties of the particle (intraclass correlation 0.84–0.86), whereas the net lateral drift is a fresh draw at every release (0.41–0.43). The particles moved horizontally at 26% of their settling velocity, but most of this motion was oscillatory: net drift amounted to 6% of the vertical travel and acts as a lateral dispersion, best modelled stochastically. Tortuosity and net drift are decoupled: disks oscillate about a nearly vertical path, whereas wedge prisms and cylinders drift to one side with little oscillation. Shape raised the drag 1.5 to 3.8 times above that of the volume-equivalent sphere, within the density uncertainty. A machine-learning ensemble predicted the settling velocity from geometry and density with a cross-validated R² of 0.859 within the sampled batches (0.79 without the reference spheres) but 0.24 when whole batches were held out, the level of an explicit sediment formula; drift and tortuosity features did not improve it.')
set_par(find_par('Transport models need to know how microplastic particles settle'), ABSTRACT)
LOG.append(f'abstract words: {len(ABSTRACT.split())}')

# ---------- 4. Keywords ----------
kw = find_par('Keywords:')
replace_in_par(kw, 'Microplastics; Settling velocity; Three-dimensional trajectory; Machine learning; Particle shape; Drag coefficient',
               'Microplastics; Settling velocity; Three-dimensional trajectory; Lateral drift; Repeatability; Particle shape; Machine learning')

# ---------- 5. Introduction closing paragraph ----------
set_par(find_par('This study addresses the extent to which particle geometry alone determines'),
        'This study asks three questions about the settling kinematics of a particle of known geometry and density. First, which trajectory quantities recur when the same particle is released again? Only a reproducible quantity can be attributed to the particle; the rest belongs to the individual descent. Second, how much of the horizontal motion accumulates as net lateral drift, and does a tortuous path imply a drifting one? Third, how far does geometry alone predict the settling velocity? For the third question we train an ensemble of a Random Forest and a single-hidden-layer neural network on nine geometric features (the three orthogonal dimensions, the material density, a categorical shape code, the volume, the surface area, the aspect ratio, and the volume-to-surface-area ratio), evaluated with five-fold cross-validation at the particle level, so that no particle appears in both the training and the validation data, and more strictly with whole production batches held out. Retraining the model with the 3D trajectory metrics as additional inputs then shows whether the measured paths carry information that the geometry does not.')

# ---------- 6. Remove the Gogus shape factor Ψ (Section 2.1) ----------
p30 = find_par('In addition to Deq, the bounding-prism shape factor')
# truncate the run that holds 'characterisation. In addition to ' and drop everything after it (runs + inline oMath Ψ)
hit = None
for r in p30.runs:
    if 'characterisation. In addition to ' in r.text:
        hit = r; break
assert hit is not None
hit.text = hit.text.split(' In addition to ')[0]
el = hit._element
for sib in list(el.itersiblings()):
    el.getparent().remove(sib)
LOG.append('§2.1: removed "In addition to Deq, the bounding-prism shape factor Ψ ... is calculated as:" (incl. inline Ψ math)')
# delete the blank paragraph, Eq. (2) and its "where a1, b1 and c1" paragraph
all_p = doc.paragraphs
i30 = [i for i, p in enumerate(all_p) if p._element is p30._element][0]
M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
eq2 = all_p[i30 + 2] if all_p[i30 + 1].text.strip() == '' else all_p[i30 + 1]
assert eq2._element.findall('.//' + M + 'oMath') and '(2)' in eq2.text, 'Eq. (2) paragraph not where expected'
where = find_par('where a1, b1 and c1 are the edge lengths')
blank = all_p[i30 + 1] if all_p[i30 + 1].text.strip() == '' else None
for p in (blank, eq2, where):
    if p is not None:
        delete_par(p)

# ---------- 7. Renumber equations (3)-(9) -> (2)-(8) ----------
for p in doc.paragraphs:
    if p._element.findall('.//' + M + 'oMath') and len(p.runs) == 2 and re.fullmatch(r'\t\((\d)\)', p.runs[1].text):
        n = int(re.search(r'\d', p.runs[1].text).group())
        if n >= 3:
            p.runs[1].text = f'\t({n - 1})'
            LOG.append(f'eq label ({n}) -> ({n - 1})')
p55 = find_par('Eq. (4) averages the instantaneous horizontal speed')
replace_in_par(p55, 'Eqs. (3)–(7)', 'Eqs. (2)–(6)')
replace_in_par(p55, 'Eq. (4)', 'Eq. (3)')
replace_in_par(p55, 'Eq. (6)', 'Eq. (5)')
p56 = find_par('The equivalent diameter of Eq. (1) is a geometric-mean size')
replace_in_par(p56, 'Eq. (9)', 'Eq. (8)', count=3)
p118 = find_par('The sphere specimens provide an absolute check')
replace_in_par(p118, 'Eq. (9)', 'Eq. (8)')

# ---------- 8. Drag discussions out of the kinematic sections ----------
replace_in_par(find_par('Disks, although among the largest, have small markers'),
               'which means slower settling and foreshadows the strong shape effects on drag discussed in Section 3.8.',
               'which means slower settling (Section 3.3).')
replace_in_par(find_par('Several patterns emerge from Fig. 4 and Table 2'),
               'The explanation lies in drag: a flat particle presents a large projected area perpendicular to the settling direction, and this raises the form drag (Clift et al., 1978; Dietrich, 1982).',
               'The disks settle face-down (Section 2.2), and this orientation, not their size, sets their rate of descent.')
replace_in_par(find_par('Flat particles are known to experience such a drag increase'),
               'Flat particles are known to experience such a drag increase (Clift et al., 1978); here we measure it for controlled MP geometries.',
               'Section 3.8 quantifies the drag that this flat, face-down orientation produces.')
replace_in_par(find_par('Within this drift-prominent regime, however, the drift metrics show no systematic dependence'),
               ' Within the regime, what remains is the shape-dependent drag, which the next section quantifies.', '')

# ---------- 9. Section 3.8 condensed (first paragraph) ----------
set_par(find_par('Fig. 8 plots the drag coefficient CD against Rep for the 293 reconstructed runs'),
        'Fig. 8 plots the drag coefficient C_{D} against Re_{p} for the 293 reconstructed runs, with both quantities evaluated on the volume-equivalent diameter d_{v} (Section 2.4); on this basis the disks lie at Re = 156–352, against 460 ± 124 on the face-diameter basis of Table 2, and overall Re_{p} spans 86–2,836. The density sets how far the figure can be read. C_{D} is proportional to the excess density ρ_{p} − ρ_{w} (Eq. (8)), so its relative uncertainty equals δρ_{p}/(ρ_{p} − ρ_{w}) and grows without bound as a particle approaches neutral buoyancy. The caliper-based densities are uncertain at this level: PMMA, a single solid material with a nominal density of about 1,180 kg/m³, gave batch means from 1,131 kg/m³ (box prisms) to 1,414 kg/m³ (cylinders), and the printed PLA cubes (1,007–1,144 kg/m³) fall well below the density of solid PLA (about 1,240 kg/m³), which indicates internal voids that water may fill during the one-hour soak that precedes each run. The data carry this signature: within the cubes and the box prisms the apparent drag enhancement rises with excess density (Spearman ρ = 0.72 and 0.82; p < 10⁻⁹), a dependence that has no physical basis at fixed shape, and the lightest cubes fall up to an order of magnitude below the sphere curve. We therefore restrict the drag statistics to the runs with ρ_{p} − ρ_{w} ≥ 100 kg/m³ (234 runs, 131 particles); even for these, the bias in density remains the largest uncertainty in C_{D}, as the sensitivity test below shows. The other 59 runs, 52 of them cubes, appear in Fig. 8 as open symbols.')

# ---------- 10. Ψ paragraph in 3.9 -> Corey shape factor only ----------
set_par(find_par('A complementary question is whether a single scalar shape descriptor'),
        'A complementary question is whether a single scalar shape descriptor could stand in for the full geometric feature set. With only the volume-equivalent diameter and the density as inputs the cross-validated R² is 0.74; adding the Corey shape factor raises it to 0.79, and the full geometric set reaches 0.86 (mean absolute percentage errors of 19, 17, and 14%). A scalar descriptor thus recovers somewhat less than half of what shape contributes to the prediction, and the full geometry supplies the remainder, which puts the argument of the introduction in quantitative form.')
replace_in_par(find_par('(5) ML prediction from geometry'),
               'a scalar shape factor raises it to 0.79–0.81 and the full geometric description to 0.86',
               'the Corey shape factor raises it to 0.79 and the full geometric description to 0.86')

# ---------- 11. Fig. 10 caption: no pooled Reynolds range ----------
set_par(find_par('Fig. 10. Parameter space of this study'),
        'Fig. 10. Parameter space of this study (histograms; n = 293 runs) set against the ranges reported by Lofty et al. (2026) (shaded bands). (A) Equivalent diameter. (B) Settling velocity. (C) Particle Reynolds number. The two studies are complementary: together they span D_{eq} = 0.40–9.25 mm and w = 0.38–26.8 cm/s, whereas their Reynolds-number ranges (Re_{p} = 2–55 and 87–2,467) do not overlap.')

# ---------- 12. Section 3.10 advances: repeatability first ----------
replace_in_par(find_par('Our study offers four key advances'),
               '(i) Measured density allows the drag coefficient to be computed, with the uncertainty quantified in Section 3.8. (ii) Controlled geometry isolates the effects of shape. (iii) Replicate measurements provide per-particle uncertainty bounds. (iv) An ML benchmark',
               '(i) Replicate releases show which trajectory metrics are properties of the particle and which are not (Section 3.5). (ii) Controlled geometry isolates the effects of shape from those of density. (iii) Measured density allows the drag coefficient to be computed, with the uncertainty quantified in Section 3.8. (iv) An ML benchmark')

# ---------- 13. Section 4, drag paragraph shortened ----------
set_par(find_par('Third, the drag-coefficient analysis in Section 3.8 provides quantitative correction factors'),
        'Third, the drag-coefficient analysis in Section 3.8 supplies correction factors for sphere-based settling-velocity models: a geometric-mean drag enhancement of 2.3 relative to the volume-equivalent sphere, from 1.5 for box prisms to 3.8 for disks. Sphere-based models therefore overestimate the settling velocity, and underestimate the residence time, of non-spherical MPs; in a risk assessment a shorter residence time means a shorter exposure time. Because the drag coefficient varies with the Reynolds number over our range (Re_{p} = 87–2,467), the bias depends on shape and flow regime and cannot be reduced to a single velocity ratio.')

# ---------- 14. v12 typographic leftovers: literal "D_eq" -> subscript ----------
for p in list(doc.paragraphs):
    if 'D_eq' in p.text:
        replace_in_par(p, 'D_eq', 'D_{eq}', count=p.text.count('D_eq'))

# ---------- save ----------
doc.save(DST)
print('\n'.join(LOG))
print('saved', DST)
