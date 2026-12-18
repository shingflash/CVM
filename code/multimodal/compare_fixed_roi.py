import sys, numpy as np, json
sys.path.append(r"D:\Python312\Lib\site-packages")
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
names=["mm_amb_off_1218","mm_amb_on_1218","mm_amb_two_1218"]
# fixed ROI from dark capture varying pixels
fr0=np.load(BASE+r"\mm_amb_off_1218_frames.npy",mmap_mode="r")
sub=np.asarray(fr0[::6]).astype(np.float32).mean(axis=3)
rng=sub.max(axis=0)-sub.min(axis=0)
roi=rng>25
bg=rng<10
print("ROI pixels",int(roi.sum()),"bg pixels",int(bg.sum()))
out=[]
for nm in names:
    fr=np.load(BASE+f"\\{nm}_frames.npy",mmap_mode="r")
    fts=np.load(BASE+f"\\{nm}_fts.npy")
    P=[]
    for ln in open(BASE+f"\\{nm}_serial.txt",encoding="utf-8"):
        p=ln.rstrip("\n").split("\t")
        if len(p)<2: continue
        try: pc=float(p[0])
        except: continue
        a=p[1].split(",")
        if a[0]=="P": P.append((pc,int(a[2])))
    P=np.array(P)
    pv=np.full(len(fts),-1)
    for i,t in enumerate(fts):
        k=np.searchsorted(P[:,0],t)-1
        if k>=0 and t-P[k,0]<0.45: pv[i]=int(P[k,1])
    # per-frame region means
    roi_vals=[]; bg_vals=[]; sat=[]
    for i in range(0,len(fr),50):
        chunk=np.asarray(fr[i:i+50]).astype(np.float32)
        roi_vals.append(chunk[:,roi].mean(axis=(1,2)))
        bg_vals.append(chunk[:,bg].mean(axis=(1,2)))
        sat.append((chunk>=250).mean(axis=(1,2,3)))
    rv=np.concatenate(roi_vals); bv=np.concatenate(bg_vals); st=np.concatenate(sat)
    d={}
    for l in range(5):
        m=pv==l
        if m.sum(): d[str(l)]=[round(float(rv[m].mean()),2), round(float(bv[m].mean()),2)]
    contrast=rv[pv==4].mean()-rv[pv==0].mean()
    res={"name":nm,"roi_bg_by_P":[rv[pv==0].mean(),rv[pv==4].mean()],"roi_levels":d,"roi_contrast_P4_P0":round(float(contrast),2),"bg_levels":[round(float(bv[pv==0].mean()),2),round(float(bv[pv==4].mean()),2)],"bg_mean":round(float(bv.mean()),2),"sat_frac_max":round(float(st.max()),5)}
    print(json.dumps(res, default=float))
    out.append(res)
json.dump(out,open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\results_amb_compare_fixedroi.json","w",encoding="utf-8"),indent=1, default=float)


