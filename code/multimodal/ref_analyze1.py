import numpy as np, cv2
from collections import Counter
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA=BASE+r"\data\mm_ref_phone_1218_"
fr=np.load(DATA+"frames.npy"); ft=np.load(DATA+"fts.npy")
lines=[]
for ln in open(DATA+"serial.txt",encoding="utf-8"):
    parts=ln.rstrip("\n").split("\t",1)
    if len(parts)!=2: continue
    try: t=float(parts[0])
    except: continue
    lines.append((t,parts[1],parts[1].split(",")))
P=[(int(p[1])/1000.0,t) for t,l,p in lines if p[0]=="P" and len(p)>=3 and p[1].lstrip("-").isdigit()]
print("lines",len(lines),"P",len(P))
slope,off=np.polyfit([b for b,_ in P],[t for _,t in P],1)
print("clock slope",slope,"off",off,"P range pc",P[0][1],P[-1][1],"frame range",ft[0],ft[-1])
ps=[]
for t,l,p in lines:
    if p[0] in ("P","S") and len(p)>=3:
        try: ps.append((int(p[1]),p[0],int(p[2])))
        except: pass
ps.sort(); ps_ms=np.array([e[0] for e in ps]); ps_kind=[e[1] for e in ps]; ps_val=[e[2] for e in ps]
print("state counts",Counter((k,v) for k,v in zip(ps_kind,ps_val)))
bms_all=(ft-off)/slope*1000.0
states=[]
for bms in bms_all:
    k=max(0,np.searchsorted(ps_ms,bms)-1); states.append((ps_kind[k],ps_val[k]))
print("frame states",Counter(states))
# phone blue buttons in median
med=np.median(fr[3:].astype(np.float32),0)
r,g,b=med[...,0],med[...,1],med[...,2]
mb=((b>r+10)&(b>g+3)&(b>35)).astype(np.uint8)
n,lab,st,cen=cv2.connectedComponentsWithStats(mb,8)
bl=sorted([(int(st[k,4]),int(st[k,0]),int(st[k,1]),int(st[k,2]),int(st[k,3]),round(float(cen[k][0]),1),round(float(cen[k][1]),1),med[lab==k].mean(0).round(1).tolist()) for k in range(1,n) if st[k,4]>=8],reverse=True)
print("blue blobs median",bl[:8])
# LED detect per frame with fixed threshold; choose largest bright blob; print stats
xs=np.full(len(fr),np.nan); ys=np.full(len(fr),np.nan); area=np.zeros(len(fr),int); valid=np.zeros(len(fr),bool); peak=np.zeros(len(fr))
for i in range(len(fr)):
    img=fr[i].astype(np.float32); I=img.max(2); bg=np.median(I)
    thr=max(80.0,bg+40.0)
    m=(I>thr).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
    best=None
    for c in range(1,n):
        a=int(st[c,4]);
        if best is None or a>best[0]: best=(a,c)
    peak[i]=I.max()
    if best and best[0]>=12:
        c=best[1]; mask=(lab==c)&(I>thr); yy,xx=np.nonzero(mask); w=np.maximum(I[mask]-bg,0)
        if w.sum()>0:
            xs[i]=(xx*w).sum()/w.sum(); ys[i]=(yy*w).sum()/w.sum(); area[i]=mask.sum()
            kind,val=states[i]; on=(kind=="P" and val>0) or (kind=="S" and val in (1,2,3,6,7,8,9)); valid[i]=on
print("detect frames with blob",int((~np.isnan(xs)).sum()),"valid",int(valid.sum()))
print("x pct",np.nanpercentile(xs[valid],[0,5,25,50,75,95,100]).round(1))
print("y pct",np.nanpercentile(ys[valid],[0,5,25,50,75,95,100]).round(1))
print("area pct",np.percentile(area[valid],[0,5,25,50,75,95,100]).round(1))
for s in sorted(set(states),key=str):
    idx=np.array([st==s for st in states]); print(s,"n",int(idx.sum()),"valid",int(valid[idx].sum()),"det",int((~np.isnan(xs[idx])).sum()))
np.savez(BASE+r"\multimodal\mm_track_ref_pre.npz",xs=xs,ys=ys,area=area,valid=valid,ft=ft,states=np.array(states,dtype=object),slope=slope,off=off,ps_ms=ps_ms,ps_kind=np.array(ps_kind),ps_val=np.array(ps_val))
