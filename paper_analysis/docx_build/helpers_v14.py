"""helpers (from edit_v13.py)"""
import copy, re, sys, random
from lxml import etree

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
WP = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
W14 = 'http://schemas.microsoft.com/office/word/2010/wordml'
ns = {'w': W, 'm': M, 'wp': WP}
def q(t): return '{%s}%s' % (W, t)

AUTHOR, DATE = 'Claude', '2026-12-08T12:00:00Z'
_id = [190000]
def nid():
    _id[0] += 1
    return str(_id[0])
def mark(tag):
    e = etree.Element(q(tag)); e.set(q('id'), nid()); e.set(q('author'), AUTHOR); e.set(q('date'), DATE)
    return e

path = sys.argv[1]
tree = etree.parse(path)
body = tree.getroot().find('w:body', ns)
E = list(body)  # fixed indices from the original document

def ptext(p): return ''.join(p.xpath('.//w:t/text()', namespaces=ns))

# ---------- run helpers ----------
def text_runs(p):
    out, pos = [], 0
    for r in p:
        if r.tag != q('r'): continue
        ts = r.findall(q('t'))
        if len(ts) != 1: continue
        s = ts[0].text or ''
        out.append((r, pos, pos + len(s))); pos += len(s)
    return out

def split_run(r, k):
    t = r.find(q('t')); s = t.text or ''
    if k <= 0 or k >= len(s): return
    r2 = etree.Element(q('r'))
    rpr = r.find(q('rPr'))
    if rpr is not None: r2.append(copy.deepcopy(rpr))
    t2 = etree.SubElement(r2, q('t')); t2.text = s[k:]
    t2.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    t.text = s[:k]; t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    r.addnext(r2)

def locate(p, old):
    full = ''.join((r.find(q('t')).text or '') for r, a, b in text_runs(p))
    n = full.count(old)
    if n != 1:
        raise SystemExit('anchor count %d for %r in %r' % (n, old, full[:80]))
    return full.index(old)

def isolate(p, start, end):
    """split so that [start,end) is covered by whole runs; return those runs"""
    for k in (start, end):
        for r, a, b in text_runs(p):
            if a < k < b: split_run(r, k - a); break
    return [r for r, a, b in text_runs(p) if a >= start and b <= end and b > a]

def base_rpr(r):
    rpr = r.find(q('rPr')) if r is not None else None
    rpr = copy.deepcopy(rpr) if rpr is not None else etree.Element(q('rPr'))
    for v in rpr.findall(q('vertAlign')): rpr.remove(v)
    return rpr

def make_runs(text, rpr):
    """markup: _{x} subscript, ^{x} superscript"""
    runs = []
    for m in re.finditer(r'_\{([^}]*)\}|\^\{([^}]*)\}|([^_^]+|[_^])', text):
        sub, sup, plain = m.groups()
        s = sub if sub is not None else sup if sup is not None else plain
        r = etree.Element(q('r')); rp = copy.deepcopy(rpr)
        if sub is not None or sup is not None:
            va = etree.SubElement(rp, q('vertAlign')); va.set(q('val'), 'subscript' if sub is not None else 'superscript')
        if len(rp): r.append(rp)
        t = etree.SubElement(r, q('t')); t.text = s
        t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        runs.append(r)
    return runs

def to_del(r):
    for t in r.findall(q('t')): t.tag = q('delText')
    for t in r.findall(q('instrText')): t.tag = q('delInstrText')

def tr_replace(p, old, new):
    start = locate(p, old); runs = isolate(p, start, start + len(old))
    first = runs[0]
    d = mark('del'); first.addprevious(d)
    for r in runs: d.append(r); to_del(r)
    if new:
        ins = mark('ins'); d.addnext(ins)
        for r in make_runs(new, base_rpr(first)): ins.append(r)

def tr_insert_after(p, anchor, new):
    start = locate(p, anchor); end = start + len(anchor)
    runs = isolate(p, start, end); last = runs[-1]
    ins = mark('ins'); last.addnext(ins)
    for r in make_runs(new, base_rpr(last)): ins.append(r)

def plain_replace(p, old, new):
    """untracked edit, used only inside wholly inserted copies"""
    start = locate(p, old); runs = isolate(p, start, start + len(old))
    first = runs[0]
    for r in make_runs(new, base_rpr(first)): first.addprevious(r)
    for r in runs: r.getparent().remove(r)

def para_mark(p, tag):
    ppr = p.find(q('pPr'))
    if ppr is None: ppr = etree.Element(q('pPr')); p.insert(0, ppr)
    rpr = ppr.find(q('rPr'))
    if rpr is None:
        rpr = etree.SubElement(ppr, q('rPr'))
        # rPr must come before sectPr/pPrChange; keep simple: move to end is valid for ordinary pPr
    rpr.insert(0, mark(tag))

def wrap_all_runs(container, tag):
    for r in list(container.iter(q('r'))):
        par = r.getparent()
        if par.tag in (q('del'), q('ins')): continue
        if par.tag.startswith('{%s}' % M): continue
        w_ = mark(tag); r.addprevious(w_); w_.append(r)
        if tag == 'del': to_del(r)

def del_para(p):
    wrap_all_runs(p, 'del'); para_mark(p, 'del')

def del_table(tbl):
    for tr in tbl.findall(q('tr')):
        trpr = tr.find(q('trPr'))
        if trpr is None:
            trpr = etree.Element(q('trPr'))
            ex = tr.find(q('tblPrEx'))
            (ex.addnext(trpr) if ex is not None else tr.insert(0, trpr))
        trpr.append(mark('del'))
        for p in tr.iter(q('p')): del_para(p)

def new_para_like(template, text):
    p = etree.Element(q('p'))
    ppr = template.find(q('pPr'))
    if ppr is not None:
        ppr = copy.deepcopy(ppr)
        for x in ppr.findall(q('rPr')): ppr.remove(x)
        p.append(ppr)
    para_mark(p, 'ins')
    runs = [r for r in template.findall(q('r')) if r.find(q('t')) is not None]
    ins = mark('ins'); p.append(ins)
    for r in make_runs(text, base_rpr(runs[0] if runs else None)): ins.append(r)
    return p

def mark_inserted_copy(p):
    wrap_all_runs(p, 'ins'); para_mark(p, 'ins')

