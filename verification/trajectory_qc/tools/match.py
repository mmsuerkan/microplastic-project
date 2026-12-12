import sys,os,cv2,numpy as np,pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
S=os.environ['S']
def load(p):
    cap=cv2.VideoCapture(os.path.join(S,'vid',p.replace('/','__')+'.mp4')); F=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        F.append(cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
    F=np.array(F); bg=np.median(F[::max(1,len(F)//40)],axis=0).astype(np.int16)
    fg=(np.abs(F.astype(np.int16)-bg)>20).astype(np.uint8)
    fg=np.array([cv2.morphologyEx(x,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)) for x in fg])
    return fg
def csv(p): 
    t=pd.read_csv(os.path.join(S,'ofpaper/trk',p,'auto_tracking_results.csv')); return t.Frame.values,t.X.values/2,t.Y.values/2
def score(fg,fr,x,y,offs=range(-60,61),r=8,perm=None):
    n,H,W=fg.shape; best=(0,None)
    xi=np.clip(x.round().astype(int),0,W-1); yi=np.clip(y.round().astype(int),0,H-1)
    if perm is not None: xi,yi=xi[perm],yi[perm]
    for o in offs:
        f=fr+o; ok=(f>=0)&(f<n)
        if ok.sum()<0.5*len(fr): continue
        h=[fg[ff,max(0,b-r):b+r+1,max(0,a-r):a+r+1].sum()>=4 for ff,a,b in zip(f[ok],xi[ok],yi[ok])]
        s=np.sum(h)/len(fr)
        if s>best[0]: best=(s,o)
    return best
def test(csvp,vidp,fg=None):
    fg=load(vidp) if fg is None else fg; fr,x,y=csv(csvp)
    s,o=score(fg,fr,x,y); rng=np.random.default_rng(0)
    null=max(score(fg,fr,x,y,perm=rng.permutation(len(fr)))[0] for _ in range(2))
    return s,o,null,len(fg),len(fr)
if __name__=='__main__':
    for c,v in [('success/30.11.2024/ANG/SECOND/PLA C/C-10',)*2,('success/03.02.2024/ANG/SECOND/HC/HC-19',)*2,('success/10.02.2024/ANG/THIRD/HC/HC-41',)*2,
                ('success/30.11.2024/ANG/SECOND/PLA C/C-10','success/03.02.2024/ANG/SECOND/HC/HC-19')]:
        print(c.split('success/')[1],'| video:',v.split('success/')[1],'-> score %.2f off %s null %.2f nvid %d ncsv %d'%test(c,v),flush=True)
