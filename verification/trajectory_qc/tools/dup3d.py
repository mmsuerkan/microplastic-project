import sys, os, glob, hashlib, json, collections, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
root, res = sys.argv[1], sys.argv[2]
H=collections.defaultdict(list)
for f in glob.glob(os.path.join(root,'**','auto_tracking_results.csv'), recursive=True):
    rel=os.path.relpath(f,root).replace(os.sep,'/').rsplit('/',1)[0]
    if rel.startswith('app/'): continue
    H[hashlib.md5(open(f,'rb').read()).hexdigest()].append(rel)
def key(p):
    parts=p.split('/'); parts=parts[2:] if parts[0]=='fail' else parts[1:]
    return '/'.join(parts)
bad={}
for v in H.values():
    ks={key(p) for p in v}
    if len(ks)>1:
        for p in v:
            if p.startswith('success/'): bad[p]=[q for q in v if key(q)!=key(p)]
ex=json.load(open(os.path.join(root,'experiments.json'),encoding='utf-8'))['experiments']
print('exp keys sample', list(ex[0].keys()))
idx=collections.defaultdict(list)
for e in ex:
    if e.get('status')!='success': continue
    idx[(str(e.get('code')),str(e.get('repeat')),str(e.get('date')),e.get('view'))].append(e)
d=pd.read_csv(res)
hits=[]; amb=0; miss=0
for _,r in d.iterrows():
    for v in ('MAK','ANG'):
        c=idx.get((r.code,r['repeat'],str(r.date),v),[])
        c2=[e for e in c if str(e.get('category'))==r.category] or c
        if len(c2)!=1: amb+= len(c2)>1; miss+= len(c2)==0
        for e in c2:
            p=e['path'] if 'path' in e else None
            if p in bad: hits.append((r.category,r.code,r['repeat'],r.date,v,p,bad[p][:2], len(c2)))
print('3D rows',len(d),'ambiguous view lookups',amb,'missing',miss)
rows={(h[0],h[1],h[2],h[3]) for h in hits}
print('3D trajectories touching a cross-experiment duplicate CSV:', len(rows))
print('unique particles affected:', len({(h[0],h[1]) for h in hits}))
for h in hits: print(h)
print('=== success<->success only ===')
ss=[h for h in hits if any(q.startswith('success/') for q in h[6])]
rows={(h[0],h[1],h[2],h[3]) for h in ss}
print('3D trajectories:',len(rows),' particles:',len({(h[0],h[1]) for h in ss}))
print('by date:',collections.Counter(h[3] for h in ss))
print('by category:',collections.Counter(h[0] for h in ss))
d['k']=list(zip(d.category,d.code,d['repeat'],d.date.astype(str)))
sub=d[d.k.isin(rows)]
print('their shapes:',sub.shape_name.value_counts().to_dict())
print('w of affected vs all: %.2f vs %.2f'%(sub.settling_velocity_cm_s.mean(), d.settling_velocity_cm_s.mean()))
# particles whose ALL 3D runs are affected
allp=d.groupby(['category','code']).k.apply(set)
full=[p for p,ks in allp.items() if ks<=rows]
print('particles with ALL 3D runs affected (would drop from 161):',len(full), full)
print('=== MAK vs ANG duration consistency ===')
import numpy as np
def span(p):
    t=pd.read_csv(os.path.join(root,p,'auto_tracking_results.csv'))
    return t.Frame.iloc[-1]-t.Frame.iloc[0]+1, len(t)
out=[]
for _,r in d.iterrows():
    pm=idx[(r.code,r['repeat'],str(r.date),'MAK')]; pa=idx[(r.code,r['repeat'],str(r.date),'ANG')]
    pm=[e for e in pm if e['category']==r.category] or pm; pa=[e for e in pa if e['category']==r.category] or pa
    sm,_=span(pm[0]['path']); sa,_=span(pa[0]['path'])
    out.append((r.k in rows, sm, sa, sa/sm, pm[0]['path'], pa[0]['path']))
o=pd.DataFrame(out,columns=['dup','mak','ang','ratio','pm','pa'])
o['lr']=np.log(o.ratio).abs()
print(o.groupby('dup').lr.describe())
print('share |log ratio|>0.15 :', o.groupby('dup').apply(lambda x:(x.lr>0.15).mean()).to_dict())
print(o[o.dup].sort_values('lr',ascending=False)[['mak','ang','ratio','pa']].to_string())
print('=== owner test: which MAK does the shared ANG csv match? ===')
byp={e['path']:e for e in ex}
res=[]
for _,x in o[o.dup].iterrows():
    other=[q for q in bad[x.pa] if q.startswith('success/')][0]
    e=byp[other]
    om=[m for m in idx[(e['code'],e['repeat'],e['date'],'MAK')] if m['category']==e['category']]
    if not om: res.append((x.pa,other,x.ratio,None)); continue
    so,_=span(om[0]['path'])
    res.append((x.pa,other,round(x.ratio,3),round(x.ang/so,3)))
for r in res: print(r)
print('=== sensitivity (particle-level means, local results_3d) ===')
d['dup']=d.k.isin(rows)
m=['settling_velocity_cm_s','horizontal_drift_velocity_cm_s','drift_normalized','tortuosity_pct','drift_gradient']
for lab,dd in [('all',d),('clean',d[~d.dup])]:
    p=dd.groupby(['category','code','shape_name'])[m].mean().reset_index()
    g=p.groupby('shape_name')[m].mean().round(3); g['N']=p.groupby('shape_name').size()
    print(lab, len(p)); print(g.to_string())
from scipy.stats import kruskal
for lab,dd in [('all',d),('clean',d[~d.dup])]:
    p=dd.groupby(['category','code','shape_name'])[m].mean().reset_index()
    print(lab,{c:'%.1e'%kruskal(*[x[c].values for _,x in p.groupby('shape_name')]).pvalue for c in m})
