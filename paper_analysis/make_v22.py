import sys; sys.path.insert(0,'.')
import docx_edit_helpers as h
from docx import Document
from docx.oxml.ns import qn
SRC='Manuscript_WaterResearch_v21.docx'; OUT='Manuscript_WaterResearch_v22.docx'
h.doc=Document(SRC); d=h.doc
def rep(anchor, old, new): h.replace_in_par(h.find_par(anchor), old, new)
# B12 pixel scale (§2.2)
rep('The IC Capture software recorded at 1224 × 1024 resolution','stored the videos at 50 fps with an exposure time at 1/100 s.','stored the videos at 50 fps with an exposure time of 1/100 s. At the particle one pixel spans 0.41–0.45 mm (ANG 0.41, MAK 0.45; scale from the 28.5 cm travel of each run), so the centroid noise of 0.14–0.24 mm quoted in Section 2.4 is 0.3–0.6 px, and the ±1 frame uncertainty of each window crossing is ±1.2% of the transit time at the median track length of 161 frames.')
# B11 time base (§2.3)
rep('The cameras are not hardware-triggered','which points to a scale or trimming difference of about 4% per camera.','which points to a trimming rather than a frame-rate difference: the frame counts of the two cameras for the same release differ by 5.9% at the median and by 36% at the 90th percentile, with no preferred camera (MAK longer in 64% of the releases). The transit time of a run is the mean of the two counts, so this disagreement enters w as ±3.0% at the median and ±18% at the 90th percentile, consistent with the 4.3% median difference between the single-camera velocities of the two views.')
# B13 refraction convention (§2.3)
rep('Each camera views the particle through the curved wall','which magnifies horizontal distances, by 1.29 on the axis, but not vertical ones.','which magnifies horizontal distances but not vertical ones: by 1.29 on the axis when lateral position is referred, as the pixel scale is, to the apparent depth of the particle, which is the paraxial factor n = 1.333 referred to the true camera distance.')
rep('Each camera views the particle through the curved wall','combine to a systematic uncertainty of about 6% for V and 10% for σ and ε, below the run-to-run variability quantified above.','combine to a systematic uncertainty of about 6% for V and 10% for σ and ε, below the run-to-run variability quantified above; the transit-time disagreement between the cameras adds ±3% (median) to w.')
# B9 Strouhal (§2.4, §3.3)
rep('the dominant frequency of the detrended horizontal coordinates gives a Strouhal number','gives a Strouhal number f·Deq/w for each run.','gives a Strouhal number f·Deq/w for each run whose record holds at least five oscillations.')
rep('their relative amplitude σ/Deq is the smallest of all shapes','gives a Strouhal number f·Deq/w of 0.25 against 0.02–0.09 for the other shapes.','gives a Strouhal number f·Deq/w of 0.25. The disks complete about eight oscillations in a record and the half cylinders and box prisms about six (Strouhal numbers 0.09 and 0.07); the cubes, cylinders, and wedge prisms complete only two to three at a frequency resolution of about 0.3 Hz, so no frequency is resolved for them.')
# B10 disk orbit (§3.4)
rep('A disk swings or spirals around a nearly vertical mean path','A disk swings or spirals around a nearly vertical mean path, so its path length grows and hence the high tortuosity.','A disk oscillates about a nearly vertical mean path on an elliptical horizontal orbit (minor-to-major axis ratio 0.52, interquartile range 0.41–0.67, unchanged by a pairing shift of up to nine frames), neither a planar zigzag nor a circular spiral, so its path length grows and hence the high tortuosity.')
# Fig. 3: new image + caption
rep('Fig. 3. Representative 3D settling trajectories','smoothed over 0.5 s for display','smoothed over 0.1 s (five frames) for display')
P=d.paragraphs
for i,p in enumerate(P):
    blips=p._p.findall('.//'+qn('a:blip'))
    if blips and i+1<len(P) and P[i+1].text.startswith('Fig. 3.'):
        part=d.part.related_parts[blips[0].get(qn('r:embed'))]; part._blob=open('figures_v22/Fig3_trajectories_0.1s.png','rb').read(); h.LOG.append('Fig. 3 image replaced (0.1 s smoothing)'); break
d.save(OUT); open('make_v22.log','w').write('\n'.join(h.LOG)); print(len(h.LOG),'edits')
