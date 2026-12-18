import sys, numpy as np, json
sys.path.append(r"D:\Python312\Lib\site-packages")
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
names=["mm_amb_off_1218","mm_amb_on_1218","mm_amb_near_1218","mm_amb_two_1218"]
fr0=np.load(BASE+r"\mm_amb_off_1218_frames.npy",mmap_mode="r")
sub=np.asarray(fr0[::6]).astype(np.float32).mean(axis=3)
rng=sub.max(axis=0)-sub.min(axis=0)
roi=rng>25
bg=rng<10
out=[]
for nm in names:
    fr=np.load(BASE+f"\\{nm}_frames.npy",mmap_mode="r")
    fts=np.load(BASE+f"\\{nm}_fts.npy")
    P=[]; L=[]; R=[]; I=[]; T=[]
    for ln in open(BASE+f"\\{nm}_serial.txt",encoding="utf-8"):
        p=ln.rstrip("\n").split("\t")
        if len(p)<2: continue
        try: pc=float(p[0])
        except: continue
        a=p[1].split(",")
        try:
            if a[0]=="P": P.append((pc,int(a[2])))
            elif a[0]=="L": L.append((pc,float(a[2]),float(a[3])))
            elif a[0]=="R": R.append((pc,float(a[2])))
            elif a[0]=="I": I.append([pc]+[float(x) for x in a[1:]])
            elif a[0]=="T": T.append((pc,float(a[2]),float(a[3])))
        except: pass
    P=np.array(P); L=np.array(L); R=np.array(R); I=np.array(I); T=np.array(T)
    pv=np.full(len(fts),-1)
    for i,t in enumerate(fts):
        k=np.searchsorted(P[:,0],t)-1
        if k>=0 and t-P[k,0]<0.45: pv[i]=int(P[k,1])
    roi_vals=[]; bg_vals=[]
    for i in range(0,len(fr),50):
        chunk=np.asarray(fr[i:i+50]).astype(np.float32)
        roi_vals.append(chunk[:,roi].mean(axis=(1,2)))
        bg_vals.append(chunk[:,bg].mean(axis=(1,2)))
    rv=np.concatenate(roi_vals); bv=np.concatenate(bg_vals)
    res={"name":nm,"frames":int(len(fr)),"fps":round(float(len(fts)/(fts[-1]-fts[0])),1),
         "brightness_mean":round(float(fr.reshape(len(fr),-1).mean(axis=1).mean()),2),
         "bg_mean":round(float(bv.mean()),2),
         "roi_P":{str(l):round(float(rv[pv==l].mean()),2) for l in range(5) if (pv==l).any()},
         "roi_contrast":round(float(rv[pv==4].mean()-rv[pv==0].mean()),2),
         "P_valid_frames":int((pv>=0).sum()),
         "ALS_nonzero_frac":round(float(np.mean(L[:,1]>0)),3),"ALS_max_lux":round(float(L[:,1].max())/100,2),
         "IR_max":float(R[:,1].max()),
         "gyro_p95":np.percentile(np.abs(I[:,5:8]),95,axis=0).round(0).tolist(),
         "temp_range":[float(T[:,1].min()/100),float(T[:,1].max()/100)],"hum_range":[float(T[:,2].min()/100),float(T[:,2].max()/100)]}
    print(json.dumps(res)); out.append(res)
json.dump(out,open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\results_amb_compare4_fixedroi.json","w",encoding="utf-8"),indent=1)
