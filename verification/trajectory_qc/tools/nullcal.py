import os,sys,json,numpy as np,pandas as pd,random
from multiprocessing import Pool
sys.stdout.reconfigure(encoding='utf-8')
import match
S=os.environ['S']
G=json.load(open(os.path.join(S,'vid/groups.json')))
allv=sorted({p for g in G for p in g})
view=lambda p:p.split('/')[2]
def job(args):
    c,vids=args; fr,x,y=match.csv(c); out=[]
    for v in vids:
        fg=match.load(v); s,o=match.score(fg,fr,x,y,offs=range(-len(fr),len(fg))); out.append((c,v,s,o,len(fg),len(fr)))
    return out
if __name__=='__main__':
    random.seed(1); tasks=[]
    for g in G:
        c=g[0]; pool=[v for v in allv if v not in g and view(v)==view(c)]
        tasks.append((c,random.sample(pool,min(8,len(pool)))))
    with Pool(8) as p: R=[r for rr in p.map(job,tasks) for r in rr]
    d=pd.DataFrame(R,columns=['csv','video','score','off','nvid','ncsv']); d.to_csv(os.path.join(S,'vid/null_cal.csv'),index=False)
    print('unrelated pairs',len(d)); print(d.score.describe(percentiles=[.5,.9,.95,.99]).round(3))
    print(d.sort_values('score',ascending=False).head(8).to_string(index=False))
