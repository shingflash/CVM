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
print("P shape",P.shape,"levels",np.unique(P[:,2],return_counts=True))
# frame mean brightness
b=fr.reshape(len(fr),-1).mean(axis=1)
print("frame brightness mean %.1f p5 %.1f p50 %.1f p95 %.1f max %.1f"%(b.mean(),np.percentile(b,5),np.percentile(b,50),np.percentile(b,95),b.max()))
# map P to nearest prior P pc time
pv=[]
for t in fts:
    j=np.searchsorted(P[:,0],t)-1
    pv.append(int(P[j,2]) if j>=0 else -1)
pv=np.array(pv)
for lev in range(5):
    m=pv==lev
    if m.sum(): print("P=%d n=%d brightness mean %.2f std %.2f"%(lev,m.sum(),b[m].mean(),b[m].std()))
# temporal std map to find strip region
sub=fr[::5].astype(np.float32).mean(axis=3)
std=sub.std(axis=0)
ys,xs=np.where(std>15)
print("changing pixels std>15:",len(xs),"bbox", (xs.min(),ys.min(),xs.max(),ys.max()) if len(xs) else None)
if len(xs):
    # region brightness per frame using bbox / mask
    mask=std>15
    reg=fr[:,mask].astype(np.float32).mean(axis=1) if False else None
    # compute per-frame mean over mask via chunks
    vals=[]
    for i in range(0,len(fr),100):
        chunk=np.array(fr[i:i+100])[:,mask].astype(np.float32).mean(axis=(1,2))
        vals.append(chunk)
    reg=np.concatenate(vals)
    for lev in range(5):
        m=pv==lev
        if m.sum(): print("ROI P=%d mean %.2f"%(lev,reg[m].mean()))
    print("corr reg vs P", np.corrcoef(reg,pv)[0,1])
# ALS
print("ALS lux raw min/p50/p95/max", np.percentile(L[:,2],[0,50,95,100]), "unique top", np.unique(L[:,2],return_counts=True)[0][:10])
print("ALS ps min/p50/p95/max", np.percentile(L[:,3],[0,50,95,100]))
def mad(x): return np.percentile(x,95)-np.percentile(x,5)
print("IR raw p95", np.percentile(R[:,2],95), "rng max", R[:,3].max())
print("accel ranges", [(round(I[:,2+k].min()),round(I[:,2+k].max())) for k in range(3)], "gyro p95 abs", np.percentile(np.abs(I[:,5:8]),95,axis=0))
print("temp/hum", T[:,2].min(),T[:,2].max(),T[:,3].min(),T[:,3].max())
