import numpy as np, cv2, os
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr=np.load(BASE+r"\data\mm_ref_phone_1218_frames.npy"); ft=np.load(BASE+r"\data\mm_ref_phone_1218_fts.npy")
idxs=np.linspace(0,len(fr)-1,12).astype(int)
tiles=[]
for i in idxs:
    im=fr[i].astype(np.float32)
    g=im.mean(2)
    # brighten with gamma/gain based on 99th percentile
    p=np.percentile(g,99.5); scale=min(12, 255/max(p,10))
    vis=np.clip(im*scale,0,255).astype(np.uint8)
    cv2.putText(vis,f"{i} {ft[i]-ft[0]:.1f}s",(4,14),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,0),1)
    # find blobs > threshold
    th=im.max(2)>max(60, p*2)
    n,lab,st,cen=cv2.connectedComponentsWithStats(th.astype(np.uint8),8)
    blobs=[(int(st[k,cv2.CC_STAT_AREA]),int(cen[k][0]),int(cen[k][1]),int(im[lab==k].max()) if st[k,cv2.CC_STAT_AREA]<5000 else 0) for k in range(1,n) if st[k,cv2.CC_STAT_AREA]>=3]
    blobs.sort(reverse=True)
    print(i, f"t={ft[i]-ft[0]:.1f}", "mean",round(float(im.mean()),1),"p99.5",round(float(p),1),"blobs",blobs[:5])
    tiles.append(cv2.resize(vis,(320,240)))
rows=[np.hstack(tiles[r*4:(r+1)*4]) for r in range(3)]
cv2.imwrite(BASE+r"\multimodal\ref_montage.png",np.vstack(rows))
