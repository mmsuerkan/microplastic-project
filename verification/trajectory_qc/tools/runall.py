import os,sys,json,numpy as np,pandas as pd
from multiprocessing import Pool
sys.stdout.reconfigure(encoding='utf-8')
import match
S=os.environ['S']
def job(p):
    fg=match.load(p); fr,x,y=match.csv(p)  # csv identical within group; use own path
    s,o=match.score(fg,fr,x,y,offs=range(-len(fr),len(fg)))
    rng=np.random.default_rng(0); null=match.score(fg,fr,x,y,offs=range(-len(fr),len(fg)),perm=rng.permutation(len(fr)))[0]
    return p,round(s,3),o,round(null,3),len(fg),len(fr)
if __name__=='__main__':
    G=json.load(open(os.path.join(S,'vid/groups.json')))
    P=sorted({p for g in G for p in g}|{'success/10.02.2024/ANG/THIRD/HC/HC-41'})
    with Pool(8) as pool: R=pool.map(job,P)
    d=pd.DataFrame(R,columns=['path','score','off','null','nvid','ncsv'])
    d.to_csv(os.path.join(S,'vid/match_results.csv'),index=False)
    gi={p:i for i,g in enumerate(G) for p in g}; d['group']=d.path.map(gi)
    print(d.sort_values(['group','score'],ascending=[True,False]).to_string(index=False))
