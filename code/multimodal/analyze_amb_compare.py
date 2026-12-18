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
    if mask.sum():
        vals=[]
        for i in range(0,len(fr),100):
            vals.append(np.asarray(fr[i:i+100])[:,mask].astype(np.float32).mean(axis=(1,2)))
        reg=np.concatenate(vals)
    else: reg=None
    print(name,"frames",len(fr),"fps %.1f"%(len(fts)/(fts[-1]-fts[0])),"brightness mean %.1f p5 %.1f p95 %.1f min %.1f max %.1f"%(b.mean(),np.percentile(b,5),np.percentile(b,95),b.min(),b.max()))
    print(" P valid",(pv>=0).sum(),"levels",{int(l):int((pv==l).sum()) for l in range(5)})
    for l in range(5):
        m=pv==l
        if m.sum(): print("  P%d global %.2f"%(l,b[m].mean()), ("ROI %.2f"%(reg[m].mean())) if reg is not None else "")
    print(" ALS nonzero %.2f max %.2f ps max %.1f IR max %.1f"%(float(np.mean(L[:,2]>0)), L[:,2].max(), L[:,3].max(), R[:,2].max()))
    print(" ALS unique top", np.unique(L[:,2],return_counts=True)[0][:8].astype(int).tolist(), "counts", np.unique(L[:,2],return_counts=True)[1][:8].tolist())
    print(" IMU std acc",I[:,2:5].std(axis=0).round(1).tolist(),"gyro p95",np.percentile(np.abs(I[:,5:8]),95,axis=0).round(1).tolist())
    print(" temp raw",T[:,2].min(),T[:,2].max(),"hum raw",T[:,3].min(),T[:,3].max())
    return b,pv,reg,L
for nm in ["mm_amb_on_1218","mm_amb_two_1218"]:
    analyze(nm)

