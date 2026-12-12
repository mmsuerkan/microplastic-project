import sys,os,glob,hashlib,json,collections
root=sys.argv[1]
H=collections.defaultdict(list)
for f in glob.glob(os.path.join(root,'**','auto_tracking_results.csv'), recursive=True):
    rel=os.path.relpath(f,root).replace(os.sep,'/').rsplit('/',1)[0]
    if rel.startswith('success/'): H[hashlib.md5(open(f,'rb').read()).hexdigest()].append(rel)
G=[sorted(v) for v in H.values() if len(v)>1]
print(len(G),'groups',sum(map(len,G)),'files')
json.dump(G,open(sys.argv[2],'w'),indent=0)
