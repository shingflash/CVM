# -*- coding: utf-8 -*-
import numpy as np, cv2, json, os
from collections import Counter
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
D=BASE+r"\data\mm_move_amb_near_1218_"
fr=np.load(D+"frames.npy"); ft=np.load(D+"fts.npy")
lines=[]
for ln in open(D+"serial.txt",encoding="utf-8"):
    ln=ln.rstrip("\n")
    if "\t" not in ln: continue
    a,b=ln.split("\t",1); lines.append((float(a),b,b.split(",")))
P=[(int(p[1])/1000.0,t) for t,l,p in lines if p[0]=="P"]
slope,off=np.polyfit([b for b,_ in P],[t for _,t in P],1)
ps=[]
for t,l,p in lines:
    if p[0] in ("P","S"):
        try: ps.append((int(p[1]),p[0],int(p[2])))
        except: pass
ps.sort(); ps_ms=np.array([e[0] for e in ps]); ps_kind=[e[1] for e in ps]; ps_val=[e[2] for e in ps]
def pc_to_board(t): return (t-off)/slope*1000.0
N=len(fr); xs=np.full(N,np.nan); ys=np.full(N,np.nan); area=np.zeros(N,np.int32); mass=np.zeros(N,np.float32); peak=np.zeros(N,np.float32); spread=np.zeros(N,np.float32); orient=np.zeros(N,np.float32); valid=np.zeros(N,bool); glmean=np.zeros(N,np.float32); bgmed=np.zeros(N,np.float32); state=[]; thr_used=np.zeros(N)
kern=np.ones((3,3),np.uint8)
for i in range(N):
    bms=pc_to_board(ft[i]); k=np.searchsorted(ps_ms,bms)-1
    if k<0: k=0
    if k>=len(ps_ms): k=len(ps_ms)-1
    kind,val=ps_kind[k],ps_val[k]; state.append((kind,val))
    strip_on=(kind=="P" and val>0) or (kind=="S" and val in (1,2,3,6,7,8,9))
    img=fr[i].astype(np.float32); I=img.max(axis=2); bg=float(np.median(I)); glmean[i]=img.mean(); bgmed[i]=bg
    thr=max(80.0,bg+40.0); thr_used[i]=thr
    m=(I>thr).astype(np.uint8); m=cv2.dilate(m,kern,iterations=1)
    nlab,lab,stats,cents=cv2.connectedComponentsWithStats(m,8)
    best=None
    for c in range(1,nlab):
        a=int(stats[c,cv2.CC_STAT_AREA])
        if best is None or a>best[0]: best=(a,c)
    peak[i]=float(I.max())
    if best is not None and best[0]>=12:
        c=best[1]; mask=(lab==c)&(I>thr); yy,xx=np.nonzero(mask)
        w=np.maximum(I[mask]-bg,0.0)
        if len(xx)>0 and w.sum()>0:
            xs[i]=float((xx*w).sum()/w.sum()); ys[i]=float((yy*w).sum()/w.sum())
            area[i]=int(mask.sum()); mass[i]=float(w.sum())
            dx=xx-xs[i]; dy=yy-ys[i]
            spread[i]=float(np.sqrt(np.mean(dx*dx+dy*dy)))
            orient[i]=float(0.5*np.arctan2(2*np.mean(dx*dy),np.mean(dx*dx-dy*dy)))
            valid[i]=strip_on
st=np.array(state,dtype=object)
imu=np.array([[int(x) for x in p[1:]] for t,l,p in lines if p[0]=="I" and len(p)==8],dtype=np.float64)
alsL=np.array([[int(x) for x in p[1:]] for t,l,p in lines if p[0]=="L" and len(p)==4],dtype=np.float64)
alsR=np.array([[int(x) for x in p[1:]] for t,l,p in lines if p[0]=="R" and len(p)==4],dtype=np.float64)
a_line=np.array([[int(x) for x in p[1:]] for t,l,p in lines if p[0]=="A" and len(p)==4],dtype=np.float64)
print("frames",N,"fps %.2f"%(1/np.median(np.diff(ft))),"dur %.2f"%(ft[-1]-ft[0]))
print("clock slope",round(slope,7),"off",round(off,3),"P_n",len(P))
print("states",Counter(state))
print("valid strip frames",int(valid.sum()),"of",N,"=%.1f%%"%(100*valid.mean()))
print("P-strip-on frames",int(sum(1 for s in state if s[0]=='P' and s[1]>0)),"valid among them",int(sum(1 for s,v in zip(state,valid) if s[0]=='P' and s[1]>0 and v)))
for s in sorted(set(state), key=str):
    sel=np.array([x==s for x in state]); v=valid[sel]
    print("state",s,"n",int(sel.sum()),"valid",int(v.sum()),"area_med",float(np.median(area[sel][v])) if v.sum() else None)
print("valid area q",np.percentile(area[valid],[5,25,50,75,95]).round(1) if valid.sum() else "none")
if valid.sum():
    print("x range",np.nanmin(xs[valid]).round(1),np.nanmax(xs[valid]).round(1),"y range",np.nanmin(ys[valid]).round(1),np.nanmax(ys[valid]).round(1))
# gaps among valid
vi=np.where(valid)[0]; gaps=[]
if len(vi):
    for a,b in zip(vi[:-1],vi[1:]):
        if b-a-1>=8: gaps.append((round(float(ft[a]),2),round(float(ft[b]),2),int(b-a-1)))
print("valid gaps>=8frames",len(gaps),"longest",sorted(gaps,key=lambda z:-z[2])[:5])
print("global brightness q",np.percentile(glmean,[5,50,95]).round(1),"bgmed q",np.percentile(bgmed,[5,50,95]).round(1),"thr q",np.percentile(thr_used,[5,50,95]).round(1),"peak q",np.percentile(peak,[5,50,95]).round(1))
print("sensors: imu",imu.shape,"alsL",alsL.shape,"alsR",alsR.shape,"a",a_line.shape)
if len(imu):
    print("imu mean abs acc",np.abs(imu[:,1:4]).mean().round(1),"max",np.abs(imu[:,1:4]).max(),"gyro rms",round(float(np.sqrt(np.mean(imu[:,4:7]**2))),1),"gyro max",np.abs(imu[:,4:7]).max())
if len(alsL):
    print("ALS_L lux max",alsL[:,1].max()/100,"nonzero",round(float((alsL[:,1]>0).mean()),3),"ps mean",alsL[:,2].mean().round(2) if alsL.shape[1]>2 else None)
    print("ALS_L nonzero frac over time by 10s bins:")
    ts=ft; b=(ts-ts[0])//10
    for bi in sorted(set(b.astype(int))):
        # map ALS timestamps tricky: use t pc of line? skip
        pass
if len(alsR):
    print("ALS_R lux max",alsR[:,1].max()/100,"nonzero",round(float((alsR[:,1]>0).mean()),3))
# correlations rough: valid xy vs time
if valid.sum():
    tv=ft[valid]; print("x corr t",np.corrcoef(tv,xs[valid])[0,1].round(2),"y corr t",np.corrcoef(tv,ys[valid])[0,1].round(2))
# save
np.savez(BASE+r"\multimodal\mm_track_amb_near.npz",xs=xs,ys=ys,area=area,mass=mass,peak=peak,spread=spread,orient=orient,valid=valid,ft=ft,board_ms=pc_to_board(ft),slope=slope,off=off,ps_ms=ps_ms,ps_kind=np.array(ps_kind),ps_val=np.array(ps_val),imu=imu,alsL=alsL,alsR=alsR,a_line=a_line,glmean=glmean,bgmed=bgmed,thr=thr_used,state=st)
print("saved mm_track_amb_near.npz")
