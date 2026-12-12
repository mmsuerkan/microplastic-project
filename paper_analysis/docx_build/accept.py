"""Accept all tracked changes in word/document.xml (for the v13 tracked file, author Claude)."""
import sys
from lxml import etree
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
def q(t): return '{%s}%s'%(W,t)
path=sys.argv[1]; tree=etree.parse(path); root=tree.getroot()
# deleted table rows
for tr in root.iter(q('tr')):
    pass
for d in root.xpath('//w:trPr/w:del',namespaces={'w':W}):
    tr=d.getparent().getparent(); tr.getparent().remove(tr)
for tbl in root.iter(q('tbl')):
    if tbl.find(q('tr')) is None: tbl.getparent().remove(tbl)
# paragraphs whose mark is deleted: if all content deleted -> remove paragraph; else merge into next
for m in root.xpath('//w:pPr/w:rPr/w:del',namespaces={'w':W}):
    p=m.getparent().getparent().getparent()
    m.getparent().remove(m)
    txt=''.join(x.text or '' for x in p.iter(q('t')) if not any(a.tag==q('del') for a in x.iterancestors()))
    has_draw=any(not any(a.tag==q('del') for a in x.iterancestors()) for x in p.iter(q('drawing')))
    if not txt.strip() and not has_draw: p.getparent().remove(p)
    else:
        nxt=p.getnext()
        for ch in [c for c in p if c.tag!=q('pPr')]: nxt.append(ch) if False else None
        raise SystemExit('merge needed: '+txt[:60])
for d in list(root.iter(q('del'))):
    if d.getparent() is not None and d.getparent().tag!=q('rPr') and d.getparent().tag!=q('trPr'): d.getparent().remove(d)
for i in list(root.iter(q('ins'))):
    par=i.getparent()
    if par.tag in (q('rPr'),q('trPr')): par.remove(i); continue
    idx=par.index(i)
    for k,ch in enumerate(list(i)): par.insert(idx+k,ch)
    par.remove(i)
# math deletes (w:del inside m:oMath) handled above since w:del any parent
for r in root.iter(q('rPr')):
    for x in r.findall(q('ins'))+r.findall(q('del')): r.remove(x)
assert not root.xpath('//w:ins|//w:del|//w:delText',namespaces={'w':W})
tree.write(path,xml_declaration=True,encoding='UTF-8',standalone=True); print('accepted')
