import os,sys,pandas as pd,numpy as np
from multiprocessing import Pool
sys.stdout.reconfigure(encoding='utf-8')
import match
S=os.environ['S']
def job(p):
    fg=match.load(p); fr,x,y=match.csv(p)
    s,o=match.score(fg,fr,x,y,offs=range(-len(fr),len(fg)))
    ys,xs=np.nonzero(fg.sum(0)>3)
    return p,round(s,3),o,round(float(np.median(x)),1),(round(float(np.median(xs)),1) if len(xs) else None)
if __name__=='__main__':
    d=pd.read_csv(os.path.join(S,'vid/self3d.csv')); low=d[d.good3px<0.3].path.tolist()
    with Pool(6) as p: R=p.map(job,low)
    c=pd.DataFrame(R,columns=['path','coarse','coff','csv_x_half','motion_x_half'])
    m=d.merge(c,on='path'); m.to_csv(os.path.join(S,'vid/low_diag.csv'),index=False)
    print(len(m)); print(m.sort_values('coarse')[['path','good3px','coarse','coff','ncsv','nvid','csv_x_half','motion_x_half']].to_string(index=False))
