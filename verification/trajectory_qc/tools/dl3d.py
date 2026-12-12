import json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
S=sys.argv[1]; P=json.load(open(os.path.join(S,'vid/files3d.json')))
def get(p):
    dst=os.path.join(S,'vid',p.replace('/','__')+'.mp4')
    if os.path.exists(dst) and os.path.getsize(dst)>0: return 0
    r=subprocess.run(['aws','s3','cp',f's3://microplastic-experiments/{p}/output_video.mp4',dst,'--only-show-errors'],capture_output=True,text=True)
    if r.returncode: print('ERR',p,r.stderr.strip()[:200],flush=True)
    return r.returncode
with ThreadPoolExecutor(8) as ex: rc=list(ex.map(get,P))
print('done',len(P),'errors',sum(1 for x in rc if x))
