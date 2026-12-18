import sys, numpy as np, json
sys.path.append(r"D:\Python312\Lib\site-packages")
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
nm="mm_amb_near_1218_r2"
fr0=np.load(BASE+r"\mm_amb_off_1218_frames.npy",mmap_mode="r")
sub=np.asarray(fr0[::6]).astype(np.float32).mean(axis=3); rng=sub.max(axis=0)-sub.min(axis=0)
roi=rng>25; bg=rng<10
fr=np.load(BASE+f"\\{nm}_frames.npy",mmap_mode="r"); fts=np.load(BASE+f"\\{nm}_fts.npy")
P=[];L=[];R=[]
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
    except: pass
P=np.array(P); L=np.array(L); R=np.array(R)
pv=np.full(len(fts),-1)
for i,t in enumerate(fts):
    k=np.searchsorted(P[:,0],t)-1
    if k>=0 and t-P[k,0]<0.45: pv[i]=int(P[k,1])
roi_vals=[]; bg_vals=[]
for i in range(0,len(fr),50):
    c=np.asarray(fr[i:i+50]).astype(np.float32)
    roi_vals.append(c[:,roi].mean(axis=(1,2))); bg_vals.append(c[:,bg].mean(axis=(1,2)))
rv=np.concatenate(roi_vals); bv=np.concatenate(bg_vals)
print(nm,"frames",len(fr),"fps %.1f"%(len(fts)/(fts[-1]-fts[0])),"global_mean %.2f"%(fr.reshape(len(fr),-1).mean(axis=1).mean()))
print("P_valid",int((pv>=0).sum()),"levels",{int(l):int((pv==l).sum()) for l in range(5) if (pv==l).any()})
print("bg_mean %.2f"%bv.mean(),"roi_P0 %.2f roi_P4 %.2f contrast %.2f"%(rv[pv==0].mean(),rv[pv==4].mean(),rv[pv==4].mean()-rv[pv==0].mean()))
print("ALS nonzero %.3f max_lux %.2f IR max %.1f"%(np.mean(L[:,1]>0),L[:,1].max()/100,R[:,1].max()))
