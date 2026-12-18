import numpy as np
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"+ "\\"
fr=np.load(BASE+"mm_move_1218b_frames.npy"); ft=np.load(BASE+"mm_move_1218b_fts.npy")
lines=[]
for ln in open(BASE+"mm_move_1218b_serial.txt",encoding="utf-8"):
    a,b=ln.rstrip("\n").split("\t",1); lines.append((float(a),b, b.split(",")))
# clock fit using P: board_ms -> pc
P=[(int(p[1])/1000.0,t) for t,l,p in lines if p[0]=="P"]
sl,off=np.polyfit([b for b,_ in P],[t for _,t in P],1)
# events P/S in pc time with board timestamp
ev=[]
for t,l,p in lines:
    if p[0] in ("P","S"):
        bt=(t-off)/sl
        ev.append((bt,p[0],int(p[2])))
ev.sort()
bt=[e[0] for e in ev]; kinds=[e[1] for e in ev]; vals=[e[2] for e in ev]
print("slope",sl,"off",off,"t0v",ft[0],"first board t vs frame t", (ft[0]-off)/sl, bt[0], bt[-1])
# map each frame t_pc -> board ms
from collections import defaultdict
stats=defaultdict(list)
for i,t in enumerate(ft):
    b=(t-off)/sl
    k=np.searchsorted(bt,b)-1
    if k<0: k=0
    state=(kinds[k],vals[k])
    I=fr[i].max(axis=(2,))  # max channel
    g=fr[i].astype(np.float32).mean(2)
    stats[state].append((float(g.max()),int((g>80).sum()),float(g.mean()),float(I.max())))
for s in sorted(stats):
    arr=np.array(stats[s])
    print(s,"n",len(arr),"maxmean",round(arr[:,0].mean(),1),"maxmax",round(arr[:,0].max(),1),"pix>80 mean",round(arr[:,1].mean(),1),"global",round(arr[:,2].mean(),1),"chmax",round(arr[:,3].mean(),1))
