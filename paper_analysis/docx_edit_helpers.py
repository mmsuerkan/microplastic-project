import copy, re, sys, os
from docx import Document
from docx.oxml.ns import qn

LOG = []
doc = None

# ---------- helpers ----------
def find_par(anchor, must=True):
    global doc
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

