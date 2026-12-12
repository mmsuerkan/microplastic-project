import sys,copy,re
from lxml import etree
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'; M='http://schemas.openxmlformats.org/officeDocument/2006/math'
def q(t): return '{%s}%s'%(W,t)
def view(path,mode):
    t=etree.parse(path); root=t.getroot()
    drop,keep=(q('ins'),q('del')) if mode=='reject' else (q('del'),q('ins'))
    for e in list(root.iter(drop)):
        if e.getparent().tag in (q('rPr'),q('trPr')): continue
        e.getparent().remove(e)
    for x in root.iter(q('delText')): x.tag=q('t')
    body=root.find(q('body')); out=[]
    for i,e in enumerate(body):
        if e.tag==q('p'): out.append(''.join(x.text or '' for x in e.iter(q('t'),'{%s}t'%M)))
        elif e.tag==q('tbl'):
            for tr in e.iter(q('tr')): out.append(' | '.join(''.join(x.text or '' for x in tc.iter(q('t'))) for tc in tr.iter(q('tc'))))
    return out
p=sys.argv[1]
rej=view(p,'reject'); acc=view(p,'accept')
ref=[l.split('] ',1)[1] if '] ' in l else '' for l in open('v13clean.txt').read().split('\n') if l.startswith('[')]
norm=lambda L: re.sub(r'\s+','',''.join(L))
print('reject == v13 clean:', norm(rej)==norm(ref))
open('acc14.txt','w').write('\n'.join(acc))
