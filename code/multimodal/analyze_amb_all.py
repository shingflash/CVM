import sys, numpy as np, json
sys.path.append(r"D:\Python312\Lib\site-packages")
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
def analyze(name):
    fr=np.load(BASE+f"\\{name}_frames.npy",mmap_mode="r")
    fts=np.load(BASE+f"\\{name}_fts.npy")
    lines=[]
    for ln in open(BASE+f"\\{name}_serial.txt",encoding="utf-8"):
        p=ln.rstrip("\n").split("\t")
        if len(p)<2: continue
        try: pc=float(p[0])
        except: continue
        lines.append((pc,p[1]))
    def parse(k):
        out=[]
        for pc,s in lines:
            a=s.split(",")
            if a[0]==k:
                try: out.append([pc]+[float(x) for x in a[1:]])
                except: pass
        return np.array(out)
    P=parse("P"); L=parse("L"); I=parse("I"); R=parse("R"); T=parse("T")
    pv=np.full(len(fts),-1)
    for i,t in enumerate(fts):
        k=np.searchsorted(P[:,0],t)-1
        if k>=0 and t-P[k,0]<0.45: pv[i]=int(P[k,2])
    b=fr.reshape(len(fr),-1).mean(axis=1)
    sub=fr[::6].astype(np.float32).mean(axis=3)
    rng=sub.max(axis=0)-sub.min(axis=0)
    mask=rng>25
    reg=None
    if mask.sum():
        vals=[]
        for i in range(0,len(fr),100):
            vals.append(np.asarray(fr[i:i+100])[:,mask].astype(np.float32).mean(axis=(1,2)))
        reg=np.concatenate(vals)
    res={"name":name,"frames":int(len(fr)),"fps":float(len(fts)/(fts[-1]-fts[0])),
         "brightness":{"mean":float(b.mean()),"std":float(b.std()),"p5":float(np.percentile(b,5)),"p95":float(np.percentile(b,95)),"min":float(b.min()),"max":float(b.max())},
         "P_valid_frames":int((pv>=0).sum()),"P_levels":{str(l):int((pv==l).sum()) for l in range(5)},
         "global_P":{str(l):float(b[pv==l].mean()) for l in range(5) if (pv==l).any()},
         "roi_P":({str(l):float(reg[pv==l].mean()) for l in range(5) if (pv==l).any()} if reg is not None else None),
         "ALS":{"nonzero_frac":float(np.mean(L[:,2]>0)),"max":float(L[:,2].max()),"values":{str(int(v)):int((L[:,2]==v).sum()) for v in np.unique(L[:,2])}},
         "IR_max":float(R[:,2].max()),"IMU":{"acc_std":I[:,2:5].std(axis=0).round(1).tolist(),"gyro_p95":np.percentile(np.abs(I[:,5:8]),95,axis=0).round(1).tolist()},
         "T":{"tmin":float(T[:,2].min()),"tmax":float(T[:,2].max()),"hmin":float(T[:,3].min()),"hmax":float(T[:,3].max())}}
    print(json.dumps(res,ensure_ascii=True))
    return res
out=[analyze(n) for n in ["mm_amb_off_1218","mm_amb_on_1218","mm_amb_two_1218"]]
json.dump(out,open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\results_amb_compare.json","w",encoding="utf-8"),indent=1)
print("saved")
