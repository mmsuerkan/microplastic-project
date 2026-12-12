"""Fig. 3 redrawn with 0.1 s (5-frame) display smoothing instead of 0.5 s (R2: the 0.5 s filter erased the disk oscillation, period 0.56 s)."""
import os, sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); import refraction_correction_v11 as rc
WIN=5
paths={}
for key,ref,tr in rc.iter_corrected():
    x,y,z=(tr[c].values for c in ('x_cm','y_cm','z_cm'))
    if len(x)>WIN+2: x,y,z=(savgol_filter(a,WIN,2) for a in (x,y,z))
    paths[key]=(x-x[0],y-y[0],-(z-z[0]))
res=pd.read_csv(os.path.join(HERE,'results_3d_refraction_v11.csv')); res['pid']=res.category+'|'+res.code; res['key']=res.category+'|'+res.code+'|'+res.repeat+'|'+res.date.astype(str)
part=res.groupby(['pid','shape_name']).agg(phi=('tortuosity_pct','mean'),n=('key','size')).reset_index()
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif'],'mathtext.fontset':'stix','font.size':11,'savefig.dpi':300})
order=['Cylinder','Half Cylinder','Cube','Elliptic Cylinder','Box Shape Prism','Wedge Shape Prism']; cols=dict(zip(order,['C0','C1','C2','C3','C4','C5']))
names={'Cylinder':'Cylinder','Half Cylinder':'Half cylinder','Cube':'Cube','Elliptic Cylinder':'Disk','Box Shape Prism':'Box prism','Wedge Shape Prism':'Wedge prism'}
fig=plt.figure(figsize=(15,10))
for i,sh in enumerate(order):
    g=part[part.shape_name==sh]; multi=g[g.n>=2]; rep=multi.iloc[(multi.phi-g.phi.median()).abs().argsort().iloc[0]]
    ax=fig.add_subplot(2,3,i+1,projection='3d')
    for key in res.loc[res.pid==rep.pid,'key']:
        if key in paths:
            x,y,z=paths[key]; ax.plot(x,y,z,color=cols[sh],lw=1.4)
            ax.plot(x,np.full_like(y,2.5),z,color='0.6',lw=0.6,alpha=0.7); ax.plot(np.full_like(x,-2.5),y,z,color='0.6',lw=0.6,alpha=0.7)
    ax.set_xlim(-2.5,2.5); ax.set_ylim(-2.5,2.5); ax.set_zlim(-28.5,0)
    ax.set_xlabel('X (cm)',fontsize=9); ax.set_ylabel('Y (cm)',fontsize=9); ax.set_zlabel('Z (cm)',fontsize=9)
    rr=res[res.shape_name==sh]
    ax.set_title(f"{names[sh]}\n"+rf"$w$ = {rr.settling_velocity_cm_s.mean():.1f} cm/s, $\varphi$ = {rr.tortuosity_pct.mean():.1f}%",fontsize=11,fontweight='bold')
    ax.view_init(elev=18,azim=-60)
fig.tight_layout(); os.makedirs(os.path.join(HERE,'figures_v22'),exist_ok=True)
for ext in ('png','pdf'): fig.savefig(os.path.join(HERE,'figures_v22',f'Fig3_trajectories_0.1s.{ext}'))
print('fig3 ok')
