set -e
S=/private/tmp/claude-501/s/350253863302/scratchpad; cd $S/v14
D="$HOME/Desktop/Makaleler-Yazılar/Microplastic-Research-Group/İP-4-MAKALE-PATHLINE/Submission/August-2026"
rm -rf w && cp -R un w && python3 edit_v14.py w/word/document.xml
cp "$D/figures_v30/Fig2_size_density.png" w/word/media/image2.png
cp image3_disk.png w/word/media/image3.png
cp "$D/figures_v30/Fig4_distributions.png" w/word/media/image4.png
cp "$D/figures_v30/Fig5_decoupling.png" w/word/media/image5.png
cp "$D/figures_v30/Fig6_velocity_dependence.png" w/word/media/image6.png
cp "$D/figures_v30/Fig6_wV_ratio.png" w/word/media/image7.png
cp "$D/figure_drag_v30.png" w/word/media/image8.png
cp "$D/Fig9_ml_permutation_v30.png" w/word/media/image9.png
python3 - <<'PY'
from lxml import etree
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
ns={'w':W,'wp':'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
t=etree.parse('w/word/document.xml'); p=list(t.getroot().find('w:body',ns))[95]
assert 'Fig. 6.' in ''.join(list(t.getroot().find('w:body',ns))[96].itertext())
for ext in p.xpath('.//wp:extent|.//a:xfrm/a:ext',namespaces=ns): ext.set('cy',str(round(int(ext.get('cx'))*1500/3600)))
t.write('w/word/document.xml',xml_declaration=True,encoding='UTF-8',standalone=True)
PY
python3 views14.py w/word/document.xml
rm -f v14.docx; (cd w && zip -XrDq ../v14.docx .); zip -d v14.docx '*/' >/dev/null 2>&1 || true
echo built
