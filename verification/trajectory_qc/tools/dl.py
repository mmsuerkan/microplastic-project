import json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
S=sys.argv[1]
G=json.load(open(os.path.join(S,'vid/groups.json')))
paths=sorted({p for g in G for p in g}|{'success/30.11.2024/ANG/SECOND/PLA C/C-10','success/10.02.2024/ANG/THIRD/HC/HC-41','success/03.02.2024/ANG/SECOND/HC/HC-19'})
def get(p):
    dst=os.path.join(S,'vid',p.replace('/','__')+'.mp4')
    if os.path.exists(dst) and os.path.getsize(dst)>0: return 0
    r=subprocess.run(['aws','s3','cp',f's3://microplastic-experiments/{p}/output_video.mp4',dst,'--only-show-errors'],capture_output=True,text=True)
    if r.returncode: print('ERR',p,r.stderr.strip()[:200],flush=True)
    return r.returncode
with ThreadPoolExecutor(8) as ex: rc=list(ex.map(get,paths))
print('done',len(paths),'errors',sum(1 for x in rc if x))
