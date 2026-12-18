import numpy as np, cv2
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr=np.load(BASE+r"\data\mm_ref_phone_1218_frames.npy")[3:].astype(np.float32)
N=len(fr); I=fr.max(3); g=fr.mean(3)
print("N",N,"I pct",np.percentile(I,[50,90,95,99,99.5,99.9,100]).round(1))
for thr in [30,40,50,60,80,100,120,150]:
    frac=(I>thr).mean(0)
    mask=(frac>0.5).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(mask,8)
    bl=sorted([(int(st[k,4]),int(st[k,0]),int(st[k,1]),int(st[k,2]),int(st[k,3]),round(float(cen[k][0]),1),round(float(cen[k][1]),1),round(float(frac[lab==k].mean()),2)) for k in range(1,n) if st[k,4]>=8],reverse=True)
    print("thr",thr,"persist blobs",bl[:8])
# persistent high gradient/edges? find static texture region
med=np.median(fr,0); mean=fr.mean(0); std=fr.std(0)
# local color samples at candidate centers
for (x,y) in [(85,36),(74,72),(86,107),(4,87),(320,0)]:
    if x<320 and y<240:
        print("at",x,y,"med",med[y,x].round(1),"mean",mean[y,x].round(1),"std",std[y,x].round(1))
# per-frame count bright >60, to know LED
cnt=(I>60).reshape(N,-1).sum(1)
print("bright>60 frame counts pct",np.percentile(cnt,[5,25,50,75,95]).round(0))
# for frames with moderate brightness, weighted centroid of bright pixels
