import numpy as np, collections
p=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_move_1218b_serial.txt"
raw=open(p,encoding="utf-8",errors="ignore").read().splitlines()
by=collections.defaultdict(list)
for ln in raw:
    ln=ln.strip()
    if not ln: continue
    ln=ln.split("\t")[-1]
    a=ln.split(",")
    if a[0] not in "ILRTAPS" or len(a)<2: continue
    try: by[a[0]].append([int(x) for x in a[1:]])
    except: pass
for k in ["I","L","R","T","A","P","S"]:
    v=by.get(k,[])
    if v:
        arr=np.array(v); print(k,"n",len(v),"cols",arr.shape[1],"min",arr.min(0).tolist(),"max",arr.max(0).tolist())
if by["I"]:
    arr=np.array(by["I"]); print("I rate med",np.median(np.diff(arr[:,0])), "acc g", arr[:,1:4].min(0).tolist(),arr[:,1:4].max(0).tolist(), "gyro dps", (arr[:,4:7]/131.0).min(0).round(1).tolist(),(arr[:,4:7]/131.0).max(0).round(1).tolist())
if by["L"]:
    arr=np.array(by["L"]); print("L lux pct",np.percentile(arr[:,1],[5,50,95,100]).round(1).tolist(),"maxps",arr[:,2].max())
if by["T"]:
    arr=np.array(by["T"]); print("T first/last",arr[:2].tolist(),arr[-2:].tolist())
if by["A"]:
    arr=np.array(by["A"]); print("A combos",collections.Counter(map(tuple,arr[:,1:3])).most_common())
