import os,sys,json,pandas as pd
from multiprocessing import Pool
sys.stdout.reconfigure(encoding='utf-8')
import match3
S=os.environ['S']
def job(p):
    try:
        fr,P=match3.csv(p); C=match3.cents(p); g,o,m=match3.fit(C,fr,P)
        return p,round(g,3),o,round(m,2),len(fr),len(C)
    except Exception as e: return p,None,None,None,None,str(e)[:80]
if __name__=='__main__':
    P=json.load(open(os.path.join(S,'vid/files3d.json')))
    with Pool(6) as pool: R=pool.map(job,P,chunksize=4)
    d=pd.DataFrame(R,columns=['path','good3px','off','med_px','ncsv','nvid'])
    d.to_csv(os.path.join(S,'vid/self3d.csv'),index=False)
    print(d.good3px.describe(percentiles=[.01,.05,.1,.25,.5]).round(3).to_string())
    print(d.sort_values('good3px').head(40).to_string(index=False))
