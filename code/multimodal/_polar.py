import numpy as np, cv2, json
from scipy import ndimage
z=np.load(r"spark_phys\data\dual_track_pairs.npz")
ft=z["pc_fts"]; px=z["pc_x"]; py=z["pc_y"]; pa=z["pc_area"]; pp=z["pc_p"]
cal=json.load(open(r"spark_phys\multimodal\dual_calib_final.json"))
tr=np.load(r"spark_phys\multimodal\dual_3d_track.npz"); zt=cal["t0"]+tr["times"]; za=tr["depthA"]
# choose several frames P1, well inside, moderate area
cand=np.where((pp==1)&(px>150)&(px<490)&(py>120)&(py<360)&(pa>2500)&(pa<7000))[0]
print("cands",len(cand))
for i in cand[::max(1,len(cand)//4)][:4]:
    img=cv2.imread(r"spark_phys\data\dual_dual_1218f_pc\f_%06d.jpg"%i)
    g=img.max(axis=2).astype(float)
    cx,cy=px[i],py[i]
    # refine center as centroid of >=254 in 120px ROI
    Y,X=np.mgrid[0:g.shape[0],0:g.shape[1]]
    m=(np.hypot(X-cx,Y-cy)<140)&(g>=253)
    w=(g-250).clip(0); w[~(np.hypot(X-cx,Y-cy)<140)]=0
    # center from binary mask
    ys,xs=np.where(m)
    cx0,cy0=xs.mean(),ys.mean()
    # polar profile at thresholds
    ths=np.arange(0,2*np.pi,2*np.pi/180)
    print("frame",int(i),"t",round(ft[i]-cal["t0"],2),"center",round(cx0,1),round(cy0,1))
    for th in [200,240,250,254]:
        rr=[]
        for a in ths:
            rs=np.arange(5,130,0.5)
            xs2=(cx0+rs*np.cos(a)).round().astype(int); ys2=(cy0+rs*np.sin(a)).round().astype(int)
            ok=(xs2>=0)&(xs2<g.shape[1])&(ys2>=0)&(ys2<g.shape[0])
            v=np.zeros_like(rs); v[ok]=g[ys2[ok],xs2[ok]]
            idx=np.where(v>=th)[0]
            rr.append(rs[idx[-1]] if len(idx) else 0)
        rr=np.array(rr)
        # fft at k=12 normalized
        amp=np.abs(np.fft.rfft(rr-rr.mean()))
        print(" th",th,"r mean",round(rr.mean(),1),"min/max",round(rr.min(),1),round(rr.max(),1),"FFT12",round(amp[12],1),"FFT1",round(amp[1],1))
    # sat fraction inside r<=60
    print(" inside r60: frac>=254",round(((g>=254)&(np.hypot(X-cx0,Y-cy0)<60)).sum()/ (np.pi*60**2),3), "max",g.max())
