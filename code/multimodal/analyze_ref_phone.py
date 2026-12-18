# -*- coding: utf-8 -*-
"""Track board LED in fixed-phone reference frame: phone UI blue-button anchor + phone IMU attitude."""
import numpy as np, cv2, json
from collections import Counter
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA=BASE+r"\data\mm_ref_phone_1218_"
fr=np.load(DATA+"frames.npy"); ft=np.load(DATA+"fts.npy")
# ---- parse serial ----
lines=[]
for ln in open(DATA+"serial.txt",encoding="utf-8"):
    parts=ln.rstrip("\n").split("\t",1)
    if len(parts)!=2: continue
    try: t=float(parts[0])
    except: continue
    lines.append((t,parts[1],parts[1].split(",")))
P=[(int(p[1])/1000.0,t) for t,l,p in lines if p[0]=="P" and len(p)>=3 and str(p[1]).lstrip("-").isdigit()]
slope,off=np.polyfit([b for b,_ in P],[t for _,t in P],1)
def pc_to_board(t): return (t-off)/slope*1000.0
ps=[]
for t,l,p in lines:
    if p[0] in ("P","S") and len(p)>=3:
        try: ps.append((int(p[1]),p[0],int(p[2])))
        except: pass
ps.sort(); ps_ms=np.array([e[0] for e in ps]); ps_kind=[e[1] for e in ps]; ps_val=[e[2] for e in ps]
def state_at(bms):
    k=max(0,np.searchsorted(ps_ms,bms)-1); return ps_kind[k],ps_val[k]
states=[state_at(pc_to_board(t)) for t in ft]
# sensor streams
imu=np.array([[int(x) for x in p[1:]] for t,l,p in lines if p[0]=="I" and len(p)==8],dtype=np.int64)
alsL=np.array([[int(x) for x in p[1:]] for t,l,p in lines if p[0]=="L" and len(p)==4],dtype=np.int64)
alsR=np.array([[int(x) for x in p[1:]] for t,l,p in lines if p[0]=="R" and len(p)==4],dtype=np.int64)
a_line=np.array([[int(x) for x in p[1:]] for t,l,p in lines if p[0]=="A" and len(p)==4],dtype=np.int64)
# ---- phone anchor: blue UI buttons in median frame ----
good=fr[3:].astype(np.float32)
med=np.median(good,0)
r,g,b=med[...,0],med[...,1],med[...,2]
bmask=(b>r+10)&(b>g+3)&(b>35)
bm=bmask.astype(np.uint8)
n,lab,st,cen=cv2.connectedComponentsWithStats(bm,8)
cands=[(int(st[k,4]),k) for k in range(1,n) if st[k,4]>=8]
cands.sort(reverse=True)
a_size,k=cands[0]; comp=(lab==k); yy,xx=np.nonzero(comp)
ox,oy=float(xx.mean()),float(yy.mean())
dx=xx-ox; dy=yy-oy
cov=np.cov(np.stack([dx,dy]))
w,v=np.linalg.eigh(cov); axis=v[:,np.argmax(w)]
if axis[0]<0: axis=-axis
e_x=axis/np.linalg.norm(axis)          # along button row, to image right
e_y=np.array([-e_x[1],e_x[0]])         # image-down perpendicular
if e_y[1]<0: e_y=-e_y
ang=np.degrees(np.arctan2(e_x[1],e_x[0]))
print("phone blob center",(round(ox,1),round(oy,1)),"size",a_size,"bbox",st[k].tolist())
print("phone axis e_x",e_x.round(4),"e_y",e_y.round(4),"angle_img_deg",round(float(ang),2),"blob_std",float(np.sqrt(w[-1]*0+np.mean(dx*dx+dy*dy))).__round__(2))
# per-frame blue anchor stability
cx=[]; cy=[]; angs=[]
for i in range(len(fr)):
    im=fr[i].astype(np.float32); ri,gi,bi=im[...,0],im[...,1],im[...,2]
    mm=((bi>ri+10)&(bi>gi+3)&(bi>35)).astype(np.uint8)
    nn,ll,ss,cc=cv2.connectedComponentsWithStats(mm,8)
    cc2=[(int(ss[q,4]),q) for q in range(1,nn) if ss[q,4]>=8]
    if not cc2: continue
    cc2.sort(reverse=True); q=cc2[0][1]
    yy,xx=np.nonzero(ll==q)
    if len(xx)<8: continue
    cx.append(xx.mean()); cy.append(yy.mean())
print("per-frame blue anchor n",len(cx),"median",(round(float(np.median(cx)),2),round(float(np.median(cy)),2)),"std",(round(float(np.std(cx)),2),round(float(np.std(cy)),2)))
# ---- LED detection ----
N=len(fr); xs=np.full(N,np.nan); ys=np.full(N,np.nan); area=np.zeros(N,np.int32); mass=np.zeros(N,np.float32)
peak=np.zeros(N,np.float32); valid=np.zeros(N,bool); spreads=np.zeros(N,np.float32); states_on=np.zeros(N,bool)
thr_list=[]
for i in range(N):
    kind,val=states[i]
    strip_on=(kind=="P" and val>0) or (kind=="S" and val in (1,2,3,6,7,8,9))
    states_on[i]=strip_on
    img=fr[i].astype(np.float32); I=img.max(2); bg=float(np.median(I)); thr=max(80.0,bg+40.0); thr_list.append(thr)
    m=(I>thr).astype(np.uint8)
    nlab,lab,stt,cn=cv2.connectedComponentsWithStats(m,8)
    best=None
    for c in range(1,nlab):
        a=int(stt[c,4])
        if best is None or a>best[0]: best=(a,c)
    peak[i]=float(I.max())
    if best is not None and best[0]>=12:
        c=best[1]; mask=(lab==c)&(I>thr); yy,xx=np.nonzero(mask); w=np.maximum(I[mask]-bg,0)
        if len(xx)>0 and w.sum()>0:
            xs[i]=float((xx*w).sum()/w.sum()); ys[i]=float((yy*w).sum()/w.sum()); area[i]=int(mask.sum()); mass[i]=float(w.sum())
            dx=xx-xs[i]; dy=yy-ys[i]; spreads[i]=float(np.sqrt(np.mean(dx*dx+dy*dy)))
            valid[i]=strip_on
print("frames",N,"valid strip",int(valid.sum()),"on",int(states_on.sum()))
print("valid state mix",Counter(states[i] for i in range(N) if valid[i]))
print("valid x pct",np.nanpercentile(xs[valid],[0,5,25,50,75,95,100]).round(1))
print("valid y pct",np.nanpercentile(ys[valid],[0,5,25,50,75,95,100]).round(1))
print("valid area pct",np.percentile(area[valid],[0,5,25,50,75,95,100]).round(0))
# phone frame coords: u along e_x (phone right), v along e_y (phone down)
u=(xs-ox)*e_x[0]+(ys-oy)*e_x[1]
v=(xs-ox)*e_y[0]+(ys-oy)*e_y[1]
rad=np.sqrt(u*u+v*v); bearing=np.degrees(np.arctan2(v,u))
print("phone-frame u pct",np.nanpercentile(u[valid],[0,5,25,50,75,95,100]).round(1))
print("phone-frame v pct",np.nanpercentile(v[valid],[0,5,25,50,75,95,100]).round(1))
print("radius pct",np.nanpercentile(rad[valid],[0,25,50,75,95,100]).round(1),"bearing(img deg, +down) pct",np.nanpercentile(bearing[valid],[5,25,50,75,95]).round(1))
print("phone-frame span dB: u [%.1f, %.1f] v [%.1f, %.1f] px"%(np.nanmin(u[valid]),np.nanmax(u[valid]),np.nanmin(v[valid]),np.nanmax(v[valid])))
# phone sensor streams during capture
t0,t1=ft[0],ft[-1]
# print phone json stability already known; board sensors quick stats
print("board IMU n",len(imu),"acc mean",imu[:,1:4].mean(0).round(3),"gyro rms",np.sqrt((imu[:,4:7].astype(float)**2).mean(0)).round(3))
print("ALS_L col max/mean",alsL[:,1:].max(0),alsL[:,1:].mean(0).round(2),"n",len(alsL))
print("ALS_R col max/mean",alsR[:,1:].max(0),alsR[:,1:].mean(0).round(2),"n",len(alsR))
# phone absolute orientation (from phone_ref1218.jsonl) during capture
import glob
p=BASE+r"\data\phone_ref1218.jsonl"
rows=[json.loads(l) for l in open(p,encoding="utf-8")]
q=np.array([r["d"]["q"] for r in rows if r["k"]=="g_absorient" and t0<=r["recv"]<=t1])
acc=np.array([[r["d"]["x"],r["d"]["y"],r["d"]["z"]] for r in rows if r["k"]=="g_accel" and t0<=r["recv"]<=t1])
gyr=np.array([[r["d"]["x"],r["d"]["y"],r["d"]["z"]] for r in rows if r["k"]=="g_gyro" and t0<=r["recv"]<=t1])
qm=q.mean(0); qm/=np.linalg.norm(qm)
print("phone q mean",qm.round(4),"n",len(q),"q std",q.std(0).round(5))
print("phone accel mean",acc.mean(0).round(4),"std",acc.std(0).round(5),"gyro maxabs",np.abs(gyr).max(0).round(4))
# quaternion to yaw/roll/pitch (Earth frame orientation)
x,y,z,w=qm
yaw=np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
pitch=np.degrees(np.arcsin(np.clip(2*(w*y-z*x),-1,1)))
roll=np.degrees(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
print("phone attitude yaw/pitch/roll deg",round(float(yaw),2),round(float(pitch),2),round(float(roll),2))
np.savez(BASE+r"\multimodal\mm_ref_track.npz",xs=xs,ys=ys,area=area,mass=mass,peak=peak,spread=spreads,valid=valid,on=states_on,ft=ft,slope=slope,off=off,
         phone_origin=np.array([ox,oy]),phone_ex=e_x,phone_ey=e_y,phone_angle=float(ang),phone_blob_size=a_size,
         u=u,v=v,radius=rad,bearing=bearing,states=np.array(states,dtype=object),imu=imu,alsL=alsL,alsR=alsR,a_line=a_line,
         ps_ms=ps_ms,ps_kind=np.array(ps_kind),ps_val=np.array(ps_val))
# visualization: overlay median frame with phone anchor/axes and LED track colored by time
vis=np.clip(med*(255/max(np.percentile(med,99),1)),0,255).astype(np.uint8)
big=cv2.resize(vis,(960,720),interpolation=cv2.INTER_NEAREST)
S=3
cv2.circle(big,(int(ox*S),int(oy*S)),8,(0,255,0),2)
cv2.arrowedLine(big,(int(ox*S),int(oy*S)),(int((ox+e_x[0]*40)*S),int((oy+e_x[1]*40)*S)),(0,255,0),2)
cv2.arrowedLine(big,(int(ox*S),int(oy*S)),(int((ox+e_y[0]*40)*S),int((oy+e_y[1]*40)*S)),(0,180,255),2)
vv=np.where(valid)[0]
cmap=cv2.applyColorMap(np.linspace(0,255,len(vv)).astype(np.uint8),cv2.COLORMAP_JET).reshape(-1,3)
for j,i in enumerate(vv):
    if not np.isnan(xs[i]): cv2.circle(big,(int(xs[i]*S),int(ys[i]*S)),2,tuple(int(c) for c in cmap[j]),-1)
cv2.putText(big,"phone origin (green) & axes; LED track (blue->red time)",(10,24),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)
cv2.imwrite(BASE+r"\multimodal\ref_phone_track.png",cv2.cvtColor(big,cv2.COLOR_RGB2BGR))
print("saved ref_phone_track.png; valid u/v finite",int(np.isfinite(u[valid]).sum()))
