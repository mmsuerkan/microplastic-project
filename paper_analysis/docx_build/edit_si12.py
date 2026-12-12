"""SI v11_GNY_r1 -> v12: new Section S3 (drag coefficient, moved from main-text Section 3.7), Fig. S2,
references Clift 1978 and Condo-Colcha 2026. Tracked insertions, author Claude."""
import os, copy
exec(open('/private/tmp/claude-501/s/350253863302/scratchpad/v14/helpers_v14.py').read())
MAN = '/private/tmp/claude-501/s/350253863302/scratchpad/v14/un/word/document.xml'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'

assert ptext(E[14]).startswith('S2.') and ptext(E[21]) == 'References' and ptext(E[22]).startswith('Lofty')
H, BODY, FIG, CAP, REF = E[14], E[15], E[19], E[20], E[22]

def ins_math(om):
    for c in list(om):
        if c.tag in ('{%s}oMathParaPr' % M, '{%s}ctrlPr' % M): continue
        w_ = mark('ins'); c.addprevious(w_); w_.append(c)

new = []
new.append(new_para_like(H, 'S3. Drag coefficient'))
new.append(new_para_like(BODY, 'The drag coefficient was obtained from the force balance on a particle settling at its terminal velocity w:'))
# equation copied from the main text (former Eq. 9), renumbered S1
eq = copy.deepcopy(list(etree.parse(MAN).getroot().find('{%s}body' % W))[53])
for t in eq.iter(q('t')):
    if t.text == '(9)': t.text = '(S1)'
for om in list(eq.iter('{%s}oMath' % M)): ins_math(om)
mark_inserted_copy(eq); new.append(eq)
new.append(new_para_like(BODY, 'where D_{v} = (6V/π)^{1/3} is the volume-equivalent diameter. The reference area is the projected area of the volume-equivalent sphere, A_{v} = πD_{v}^{2}/4, so that C_{D} is directly comparable with the standard sphere drag curve (Clift et al., 1978); the particle Reynolds number is likewise evaluated here with D_{v} instead of D_{eq}. Shape-specific values based on the time-averaged projected area would differ by a shape-dependent factor that we do not attempt to recover. All 293 reconstructed trajectories were used, with the particle densities given in Section 2.1 of the main text.'))
new.append(new_para_like(BODY, 'Fig. S2 plots C_{D} against Re_{p}. Because C_{D} is proportional to ρ_{p} − ρ_{w}, a small error in the density produces a large error in C_{D} for particles only slightly denser than water. Runs with ρ_{p} − ρ_{w} < 100 kg/m³ (open symbols) are therefore shown but excluded from the statistics below, which leaves 184 runs of 103 particles. Disks and wedge prisms depart the most from spherical behaviour, whereas cylinders, cubes and box prisms lie close to the sphere curve. The spread of C_{D} at each Re_{p} reflects the different orientations and settling modes (linear versus oscillatory) that the same particle can show in different releases: the median run-to-run coefficient of variation of C_{D} is largest for wedge prisms (24%), followed by half cylinders and cylinders (15% each).'))
new.append(new_para_like(BODY, 'The ratio C_{D}/C_{D,sphere} at the same Re_{p} gives a shape-specific drag-enhancement factor. Its geometric mean over the particles was 1.73 (run-level range 0.33–6.84; 5th–95th percentile 0.74–4.13). It was largest for disks (3.77) and wedge prisms (2.41), intermediate for cubes (1.66), half cylinders (1.52) and box prisms (1.50), and smallest for cylinders (1.22). Taken at face value, these factors mean that a sphere-based model would overestimate the settling velocity by about 32% on average (√1.73 ≈ 1.32) and by almost a factor of two for disks (√3.77 ≈ 1.9).'))
new.append(new_para_like(BODY, 'These factors are reported as indicative values and are not used in the main analysis, because they depend strongly on the particle density. The mean factor changes with the excess-density cut-off (1.49 for ρ_{p} − ρ_{w} ≥ 50 kg/m³, 1.73 for ≥ 100 kg/m³ and 2.29 for ≥ 150 kg/m³), and within cylinders, half cylinders, cubes and box prisms the factor rises with the excess density (Spearman ρ = 0.42, 0.39, 0.74 and 0.82, respectively, p < 0.01), which a pure shape effect would not produce. In addition, the densities of the printed ABS and resin particles were assigned rather than measured particle by particle (main text, Section 2.1). Shape-explicit drag laws for plastic particles are beginning to appear (Condo-Colcha et al., 2026); the factors given here can serve as a first comparison for them once the density uncertainty has been reduced.'))
# figure
fig = copy.deepcopy(FIG)
for b in fig.iter('{%s}blip' % A): b.set('{%s}embed' % R, 'rId10')
CX = 5040000; CY = round(CX * 1740 / 2340)
for e in fig.xpath('.//wp:extent|.//a:xfrm/a:ext', namespaces={'wp': WP, 'a': A}): e.set('cx', str(CX)); e.set('cy', str(CY))
for d in fig.iter('{%s}docPr' % WP): d.set('id', '2'); d.set('name', 'Picture 2')
for c in fig.xpath('.//pic:cNvPr', namespaces={'pic': 'http://schemas.openxmlformats.org/drawingml/2006/picture'}): c.set('name', 'figure_drag_v29.png')
mark_inserted_copy(fig); new.append(fig)
new.append(new_para_like(CAP, 'Fig. S2. Drag coefficient C_{D} versus particle Reynolds number Re_{p}, both based on the volume-equivalent diameter D_{v}, by particle shape. The solid black line is the standard sphere drag curve (Clift et al., 1978). Open symbols mark runs with ρ_{p} − ρ_{w} < 100 kg/m³, which are excluded from the enhancement statistics.'))
anchor = E[21]  # References heading
for p in new: anchor.addprevious(p)
# references (alphabetical, before Lofty)
REF.addprevious(new_para_like(REF, 'Clift, R., Grace, J.R., Weber, M.E., 1978. Bubbles, Drops, and Particles. Academic Press, New York.'))
REF.addprevious(new_para_like(REF, 'Condo-Colcha, F., Niven, R.K., Kramer, M., 2026. A shape-based model for drag and terminal velocity of non-spherical plastic particles. Water Resour. Res. 62, e2025WR041587.'))

# ---------------- S1/S2 corrections ----------------
def full(p): return ''.join((r.find(q('t')).text or '') for r, a, b in text_runs(p))
def tr_replace_first(p, old, new):
    s_ = full(p); k = s_.find(old)
    if k < 0: return False
    runs = isolate(p, k, k + len(old)); first = runs[0]
    d = mark('del'); first.addprevious(d)
    for r in runs: d.append(r); to_del(r)
    if new:
        ins = mark('ins'); d.addnext(ins)
        for r in make_runs(new, base_rpr(first)): ins.append(r)
    return True
tr_replace(E[4], 'compared in Section 3.9', 'compared in Section 3.5')
n = 0
for e in E[3:21]:
    for p in ([e] if e.tag == q('p') else list(e.iter(q('p')))):
        for old, new in [('Elliptic cylinder', 'Disk'), ('elliptic cylinders', 'disks'), ('elliptic cylinder', 'disk')]:
            while tr_replace_first(p, old, new): n += 1
print('SI renamed', n)
tree.write(path, xml_declaration=True, encoding='UTF-8', standalone=True)
print('ok')
