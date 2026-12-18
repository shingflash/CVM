import sys, numpy as np, json
sys.path.append(r"D:\Python312\Lib\site-packages")
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
fr=np.load(BASE+r"\mm_amb_on_1218_frames.npy",mmap_mode="r")
fts=np.load(BASE+r"\mm_amb_on_1218_fts.npy")
lines=[]
for ln in open(BASE+r"\mm_amb_on_1218_serial.txt",encoding="utf-8"):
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
# nearest prior P with age filter
pv=np.full(len(fts),-1); page=np.full(len(fts),9.0)
j=0
for i,t in enumerate(fts):
    k=np.searchsorted(P[:,0],t)-1
    if k>=0 and t-P[k,0]<0.45:
        pv[i]=int(P[k,2]); page[i]=t-P[k,0]
b=fr.reshape(len(fr),-1).mean(axis=1)
print("P valid frames", (pv>=0).sum(), "of", len(pv), "levels", {int(l):int((pv==l).sum()) for l in np.unique(pv)})
for lev in range(5):
    m=pv==lev
    if m.sum(): print("P=%d n=%d global brightness mean %.2f std %.2f"%(lev,m.sum(),b[m].mean(),b[m].std()))
# mask varying pixels from subsample std
sub=fr[::6].astype(np.float32).mean(axis=3)
rng=sub.max(axis=0)-sub.min(axis=0)
mask=rng>25
print("varying pixels",int(mask.sum()))
ys,xs=np.where(mask)
if mask.sum():
    print("bbox",(int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())))
    vals=[]
    for i in range(0,len(fr),100):
        chunk=np.asarray(fr[i:i+100])[:,mask].astype(np.float32).mean(axis=(1,2))
        vals.append(chunk)
    reg=np.concatenate(vals)
    for lev in range(5):
        m=pv==lev
        if m.sum(): print("ROI P=%d n=%d mean %.2f std %.2f"%(lev,m.sum(),reg[m].mean(),reg[m].std()))
    mm=(pv>=0)
    print("corr ROI-P %.3f global-P %.3f"%(np.corrcoef(reg[mm],pv[mm])[0,1], np.corrcoef(b[mm],pv[mm])[0,1]))
# ALS sequence
print("ALS first 24 lux", L[:24,2].astype(int).tolist())
nz=L[:,2]>0
print("ALS nonzero frac %.2f, values mean %.1f"%(nz.mean(), L[nz,2].mean() if nz.any() else 0))
print("ALS ps p50/p95/max", np.percentile(L[:,3],[50,95,100]))
print("IR raw p95/max", np.percentile(R[:,2],95), R[:,2].max())
# IMU stability
acc=I[:,2:8].reshape(len(I),3,2) if False else I[:,2:8]
print("IMU cols sample", I[0].tolist())
print("accel means", I[:,2:5].mean(axis=0), "std", I[:,2:5].std(axis=0))
print("gyro mean", I[:,5:8].mean(axis=0), "std", I[:,5:8].std(axis=0), "p95 abs", np.percentile(np.abs(I[:,5:8]),95,axis=0))
print("temp raw range", T[:,2].min(),T[:,2].max(), "hum raw range", T[:,3].min(),T[:,3].max())
out={"frames":int(len(fr)),"fps":float(len(fts)/(fts[-1]-fts[0])),"brightness":{"mean":float(b.mean()),"p5":float(np.percentile(b,5)),"p95":float(np.percentile(b,95))},
     "P_level_counts":{str(int(l)):int((pv==l).sum()) for l in range(5)},
     "P_level_brightness":{str(int(l)):float(b[pv==l].mean()) for l in range(5) if (pv==l).any()},
     "ALS":{"nonzero_frac":float(nz.mean()),"max":float(L[:,2].max()),"unique":sorted(set(int(x) for x in L[:,2]))},
     "IR_max":float(R[:,2].max()),
     "IMU":{"acc_std":I[:,2:5].std(axis=0).tolist(),"gyro_p95":np.percentile(np.abs(I[:,5:8]),95,axis=0).tolist()},
     "T":{"tmin":float(T[:,2].min()),"tmax":float(T[:,2].max()),"hmin":float(T[:,3].min()),"hmax":float(T[:,3].max())}}
json.dump(out,open(BASE+r"\..\multimodal\results_amb_on_1218.json","w",encoding="utf-8"),indent=1)
print("saved results")
