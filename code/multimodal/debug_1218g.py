import os, glob, json
import numpy as np, cv2

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
TAG = "dual_1218g"
pc_dir = os.path.join(BASE, TAG + "_pc"); ph_dir = os.path.join(BASE, TAG + "_phone")
pc_fs = sorted(glob.glob(os.path.join(pc_dir, "f_*.jpg"))); pc_fts = np.load(os.path.join(pc_dir, "pc_fts.npy"))
d = np.load(os.path.join(BASE, "dual_1218g_track.npz"))
P = d["P"]; ph_t = d["ph_t"]; static = d["static"]
rows = [json.loads(l) for l in open(os.path.join(ph_dir, "frames.jsonl")) if l.strip()]
rows = [r for r in rows if pc_fts[0] <= r["recv"] <= pc_fts[-1] + 0.05]
print("P end rel", P[-1,0]-pc_fts[0], "window", pc_fts[-1]-pc_fts[0])

def state(t):
    j = np.searchsorted(P[:,0], t, "right") - 1
    return int(P[j,1]) if j>=0 else -1

# PC: area vs state for different thresholds
for th in (100,120,140,160):
    areas=[]; states=[]; ok=[]
    for i in range(0, len(pc_fs), 6):
        im=cv2.imread(pc_fs[i]); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); ch=im.max(2)-im.min(2)
        m=((g>th)&(ch<60)).astype(np.uint8)
        n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
        a=0
        for k in range(1,n):
            if st[k,4]>a: a=int(st[k,4])
        t=pc_fts[i]-pc_fts[0]
        if t<=P[-1,0]-pc_fts[0]+0.2:
            areas.append(a); states.append(state(pc_fts[i]))
    areas=np.array(areas); states=np.array(states)
    print("PC th",th,"n",len(areas),"P0 area med",np.median(areas[states==0]) if (states==0).any() else None,
          "P>0 med",np.median(areas[states>0]) if (states>0).any() else None,
          "valid P>0",np.mean(areas[states>0]>100) if (states>0).any() else None)

# Phone: thresholds on gray or min channel
idx=[i for i in range(len(ph_t)) if ph_t[i]<=P[-1,0]]
for th in (200,220,240,250):
    areas=[]; states=[]
    for i in idx[::2]:
        f=os.path.join(ph_dir, rows[i]["file"]); im=cv2.imread(f); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        m=((g>=th).astype(np.uint8)); m[static>0]=0
        n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
        a=0
        for k in range(1,n):
            if st[k,4]>a: a=int(st[k,4])
        areas.append(a); states.append(state(ph_t[i]))
    areas=np.array(areas); states=np.array(states)
    print("PH gray th",th,"n",len(areas),"P0 med",np.median(areas[states==0]) if (states==0).any() else None,
          "P>0 med",np.median(areas[states>0]) if (states>0).any() else None,
          "valid P>0",np.mean(areas[states>0]>300) if (states>0).any() else None)

# print some failed examples
for i in idx[::30]:
    im=cv2.imread(os.path.join(ph_dir, rows[i]["file"])); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    print("ph",i,"t",round(ph_t[i]-pc_fts[0],2),"st",state(ph_t[i]),"mean",round(float(g.mean()),1),"max",int(g.max()),"p99",np.percentile(g,99))
