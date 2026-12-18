import numpy as np, cv2, json, glob, os
from scipy import ndimage
tr=np.load(r"spark_phys\multimodal\dual_3d_track.npz")
d=np.load(r"spark_phys\data\dual_track_pairs.npz")
cal=json.load(open(r"spark_phys\multimodal\dual_calib_final.json"))
ft=d["pc_fts"]; pa=d["pc_area"]; pp=d["pc_p"]; px=d["pc_x"]; py=d["pc_y"]
t0=cal["t0"]
# map track times to pc frame indices: track time in seconds relative t0? times are Trel[sel]
# Trel was T - T[0], and t0=T[0]. calibration fitted dt; uA = interpolate at Trel - dt.
pc_dir=r"spark_phys\data\dual_dual_1218f_pc"
rows=[]; fts=[]
for k in range(0,len(tr["times"]),2):
    trel=tr["times"][k]; t_epoch=t0+trel
    t_pc=t_epoch-cal["dt"]
    i=int(np.argmin(abs(ft-t_pc)))
    img=cv2.imread(os.path.join(pc_dir,"f_%06d.jpg"%i))
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(float)
    chroma=img.max(2).astype(float)-img.min(2).astype(float)
    m=((g>150)&(chroma<60)).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
    # component containing or nearest expected uA,vA
    ex,ey=tr["uA"][k],tr["vA"][k]
    # label at rounded expected
    xi=int(round(exi)) if False else int(round(ex)); yi=int(round(ey))
    lbl=lab[yi,xi] if 0<=yi<480 and 0<=xi<640 else 0
    if lbl==0:
        # nearest component centroid
        best=None
        for j in range(1,n):
            if st[j,4]<50: continue
            dd=(cen[j,0]-ex)**2+(cen[j,1]-ey)**2
            if best is None or dd<best[0]: best=(dd,j)
        if best is None: continue
        lbl=best[1]
    area=st[lbl-1,4] if False else st[lbl,4]
    cx,cy=cen[lbl]; w,h=st[lbl,2],st[lbl,3]
    # p state
    p=int(pp[i])
    rows.append((trel,tr["depthA"][k],area,cx,cy,p,w,h,np.hypot(cx-ex,cy-ey)))
rows=np.array(rows)
print("n",len(rows),"median center err",np.median(rows[:,8]))
for p in [1,2,3,4]:
    m=rows[:,5]==p
    if m.sum()<5: continue
    r=rows[m]
    Reff=np.sqrt(r[:,2]/np.pi)
    Z=r[:,1]
    print("P",p,"n",int(m.sum()),"Z med",round(np.median(Z),2),"Reff med",round(np.median(Reff),1),"R*Z med",round(np.median(Reff*Z),1))
    # fit Reff = A/Z + c robust iterative
    x=1/Z; y=Reff
    for it in range(3):
        A=np.vstack([x,np.ones_like(x)]).T
        coef=np.linalg.lstsq(A,y,rcond=None)[0]
        res=y-A@coef
        keep=np.abs(res-np.median(res))<2.5*np.median(np.abs(res-np.median(res))+0.1)
        x,y=x[keep],y[keep]
    print("  robust fit Reff=A/Z+c: A",round(coef[0],1),"c",round(coef[1],1),"n",len(x),"res med",round(np.median(abs(res)),1))
    # also through origin
    A0=np.sum(x*y)/np.sum(x*x)
    print("  through origin A0",round(A0,1),"B_cm (r=1.5cm)",round(705.18*1.5/A0,1))
