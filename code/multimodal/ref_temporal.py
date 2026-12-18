import numpy as np, cv2
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr=np.load(BASE+r"\data\mm_ref_phone_1218_frames.npy"); ft=np.load(BASE+r"\data\mm_ref_phone_1218_fts.npy")
x=fr.astype(np.float32)
med=np.median(x,0); mx=x.max(0); mean=x.mean(0); std=x.std(0)
def save_enh(a,name,q=99.0):
    v=np.percentile(a,q); vis=np.clip(a*(255/max(v,1e-3)),0,255).astype(np.uint8)
    cv2.imwrite(BASE+rf"\multimodal\{name}.png",cv2.resize(vis,(640,480),interpolation=cv2.INTER_NEAREST))
for name,a in [("med",med),("max",mx),("mean",mean),("std",std),("p90",np.percentile(x,90,0))]:
    save_enh(a,"ref_t_"+name)
    print(name,"shape",a.shape,"min",a.min(),"max",a.max(),"mean",round(float(a.mean()),1))
# bright static regions in median
gm=med.mean(2); p=np.percentile(gm,99.5); thr=max(40,p*0.8)
m=(gm>thr).astype(np.uint8)
m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
bl=sorted([(int(st[k,cv2.CC_STAT_AREA]),int(st[k,cv2.CC_STAT_LEFT]),int(st[k,cv2.CC_STAT_TOP]),int(st[k,cv2.CC_STAT_WIDTH]),int(st[k,cv2.CC_STAT_HEIGHT]),round(float(cen[k][0]),1),round(float(cen[k][1]),1),med[lab==k].mean(0).round(1).tolist()) for k in range(1,n)],reverse=True)
print("med blobs thr",thr,bl[:10])
# dynamic bright regions: std high
gs=std.mean(2); print("std percentiles",np.percentile(gs,[50,90,95,99,99.5,99.9]).round(1))
print("mean dynamic bbox mass", [(int(i), float(x[i].mean()), float((x[i].max(2)>120).mean())) for i in range(0,len(x),150)])
