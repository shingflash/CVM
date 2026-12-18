import sys, numpy as np
sys.path.append(r"D:\Python312\Lib\site-packages")
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
fts=np.load(BASE+r"\mm_amb_on_1218_fts.npy")
P=[]; S=[]
for ln in open(BASE+r"\mm_amb_on_1218_serial.txt",encoding="utf-8"):
    p=ln.rstrip("\n").split("\t")
    if len(p)<2: continue
    try: pc=float(p[0])
    except: continue
    a=p[1].split(",")
    if a[0]=="P": P.append((pc,int(a[2])))
    if a[0]=="S": S.append((pc,int(a[2])))
P=np.array(P); S=np.array(S)
print("frames t0..t1",fts[0],fts[-1],"span",fts[-1]-fts[0])
print("P t0..t1",P[0,0],P[-1,0],"n",len(P),"dt pct",np.percentile(np.diff(P[:,0]),[0,25,50,75,95,100]))
print("P gaps>0.35:",[(round(P[i,0]-fts[0],2),round(P[i+1,0]-P[i,0],2)) for i in range(len(P)-1) if P[i+1,0]-P[i,0]>0.35][:20])
print("P first 10 rel",[(round(t-fts[0],2),int(v)) for t,v in P[:10]])
print("S rel",[(round(t-fts[0],2),int(v)) for t,v in S])
print("P rel last",[(round(t-fts[0],2),int(v)) for t,v in P[-5:]])
# view S intervals and P counts per S
for i in range(len(S)):
    t0=S[i,0]; t1=S[i+1,0] if i+1<len(S) else fts[-1]
    n=((P[:,0]>=t0)&(P[:,0]<t1)).sum()
    print("S",int(S[i,1]),"dur %.1f"%(t1-t0),"P count",n,"levels",np.unique(P[(P[:,0]>=t0)&(P[:,0]<t1),1]))
