import numpy as np, cv2, json
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr=np.load(BASE+r"\data\mm_ref_phone_1218_frames.npy"); ft=np.load(BASE+r"\data\mm_ref_phone_1218_fts.npy")
print(open(BASE+r"\data\mm_ref_phone_1218_meta.json").read())
m=fr.reshape(len(fr),-1).mean(1)
print("mean percentiles",np.percentile(m,[0,10,25,50,75,90,95,99,100]).round(1))
print("frames mean>150:",int((m>150).sum()),"first indices",np.where(m>150)[0][:20].tolist())
for i in range(0,len(fr),50): print(i, round(float(m[i]),1), end=" | ")
print()
# frames with low mean; median of those
lo=np.where(m<60)[0]
med=np.median(fr[lo].astype(np.float32),0)
v=np.percentile(med,99); vis=np.clip(med*(255/max(v,1)),0,255).astype(np.uint8)
cv2.imwrite(BASE+r"\multimodal\ref_med_low.png",cv2.resize(vis,(640,480),interpolation=cv2.INTER_NEAREST))
# a typical raw low frame
for i in [300,600,900,1500]:
    im=fr[i].astype(np.float32); vis=np.clip(im*(255/max(np.percentile(im,99.5),1)),0,255).astype(np.uint8)
    cv2.imwrite(BASE+rf"\multimodal\ref_low_{i}.png",cv2.resize(vis,(640,480),interpolation=cv2.INTER_NEAREST))
print("lo median range",med.min(),med.max(),"mean",med.mean())
# bright blob in median low
g=med.mean(2); thr=np.percentile(g,99.5)
b=(g>thr).astype(np.uint8); n,lab,st,cen=cv2.connectedComponentsWithStats(b,8)
bl=sorted([(int(st[k,4]),int(st[k,0]),int(st[k,1]),int(st[k,2]),int(st[k,3]),round(float(cen[k][0]),1),round(float(cen[k][1]),1)) for k in range(1,n)],reverse=True)
print("thr",thr,"blobs",bl[:10])
