import os,sys,json,numpy as np,pandas as pd,cv2
from multiprocessing import Pool
sys.stdout.reconfigure(encoding='utf-8')
S=os.environ['S']; K=np.ones((3,3),np.uint8)
_cache={}
def cents(p):
    """per-frame centroids of moving blobs (full res)"""
    fn=os.path.join(S,'vid',p.replace('/','__')+'.mp4')
    def frames():
        cap=cv2.VideoCapture(fn)
        while True:
            ok,f=cap.read()
            if not ok: break
            yield cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
    n=int(cv2.VideoCapture(fn).get(cv2.CAP_PROP_FRAME_COUNT)) or 300
    step=max(1,n//40)
    bg=np.median(np.array([f for i,f in enumerate(frames()) if i%step==0]),axis=0).astype(np.uint8)
    C=[]
    for f in frames():
        m=cv2.morphologyEx((cv2.absdiff(f,bg)>20).astype(np.uint8),cv2.MORPH_OPEN,K)
        n,_,st,ce=cv2.connectedComponentsWithStats(m)
        ok=st[1:,cv2.CC_STAT_AREA]>=8; C.append(ce[1:][ok] if n>1 else np.zeros((0,2)))
    return C
def csv(p):
    t=pd.read_csv(os.path.join(S,'ofpaper/trk',p,'auto_tracking_results.csv')); return t.Frame.values.astype(int),np.c_[t.X.values,t.Y.values]
def fit(C,fr,P,tol=3.0):
    nv=len(C); D=np.full((len(P),nv),np.inf)
    for j,c in enumerate(C):
        if len(c): D[:,j]=np.min(np.linalg.norm(P[:,None,:]-c[None,:,:],axis=2),axis=1)
    best=(0,None,np.inf)
    for o in range(-fr.max(),nv-fr.min()):
        f=fr+o; ok=(f>=0)&(f<nv)
        if ok.sum()<0.5*len(fr): continue
        d=D[np.where(ok)[0],f[ok]]; g=np.sum(d<=tol)/len(fr)
        if g>best[0]: best=(g,o,float(np.median(d)))
    return best
def job(a):
    c,v=a; fr,P=csv(c); g,o,m=fit(cents(v),fr,P); return c,v,round(g,3),o,round(m,2),len(fr)
if __name__=='__main__':
    G=json.load(open(os.path.join(S,'vid/groups.json')))
    nul=pd.read_csv(os.path.join(S,'vid/null_cal.csv'))
    T=[(g[0],v) for g in G for v in g]
    T+=[(r.csv,r.video) for r in nul.itertuples()]
    T+=[('success/30.11.2024/ANG/SECOND/PLA C/C-10',)*2,('success/03.02.2024/ANG/SECOND/HC/HC-19',)*2,('success/10.02.2024/ANG/THIRD/HC/HC-41',)*2]
    with Pool(6) as p: R=p.map(job,T,chunksize=4)
    d=pd.DataFrame(R,columns=['csv','video','good3px','off','med_px','ncsv'])
    d['kind']=['group']*102+['unrelated']*len(nul)+['control']*3
    d.to_csv(os.path.join(S,'vid/match3.csv'),index=False)
    print(d.groupby('kind').good3px.describe(percentiles=[.5,.9,.95,.99]).round(3).to_string())
    print(d[d.kind!='group'].sort_values('good3px',ascending=False).head(8).to_string(index=False))
