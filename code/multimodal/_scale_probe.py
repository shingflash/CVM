import numpy as np
d=np.load(r"spark_phys\data\dual_track_pairs.npz"); z=np.load(r"spark_phys\multimodal\dual_3d_track.npz")
ft=d["pc_fts"]; pa=d["pc_area"]; pp=d["pc_p"]; px=d["pc_x"]; py=d["pc_y"]
# replace times? z times are relative to calib.t0 (first pair t), while ft epoch. Convert:
import json
cal=json.load(open(r"spark_phys\multimodal\dual_calib_final.json"))
zt=cal["t0"]+z["times"]; za=z["depthA"]
# interpolate depth for pc frames
print("z depth range",za.min(),za.max(),"median",np.median(za))
for st in [1,2,3,4]:
    m=(pp==st)&(pa>100)&(px>70)&(px<570)&(py>70)&(py<400)
    idx=np.where(m)[0]
    # depth assigned only where valid; use interpolation
    dz=np.interp(ft[idx],zt,za,left=np.nan,right=np.nan)
    good=np.isfinite(dz)
    idx=idx[good]; dz=dz[good]
    D=2*np.sqrt(pa[idx]/np.pi)
    print("P",st,"n",len(idx),"area median",np.median(pa[idx]),"D median",round(np.median(D),1),"depth med",round(np.median(dz),2),"D*depth med",round(np.median(D*dz),1))
    if st==1 and len(idx)>5:
        # regression D = a*(1/depth)+b
        x=1/dz; y=D
        A=np.vstack([x,np.ones_like(x)]).T
        coef=np.linalg.lstsq(A,y,rcond=None)[0]
        print("  fit D=a/Z+b: a",round(coef[0],1),"b",round(coef[1],1),"n",len(x))
        # print some
        for j in list(range(0,len(idx),max(1,len(idx)//12))):
            print("   t",round(ft[idx[j]]-cal["t0"],1),"pos",round(px[idx[j]]),round(py[idx[j]]),"area",int(pa[idx[j]]),"D",round(D[j],1),"Z",round(dz[j],2),"predD",round(coef[0]/dz[j]+coef[1],1))
