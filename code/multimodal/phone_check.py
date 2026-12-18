import json, numpy as np, os, time
p=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\phone_test.jsonl"
rows=[json.loads(l) for l in open(p,encoding="utf-8")]
from collections import Counter, defaultdict
c=Counter(r["k"] for r in rows); print("kinds",dict(c),"span",round(rows[-1]["recv"]-rows[0]["recv"],2),"s n",len(rows))
by=defaultdict(list)
for r in rows: by[r["k"]].append(r)
for k in ["g_accel","g_gyro","g_gravity","g_linacc","g_absorient","motion","orient","orientabs"]:
    rs=by.get(k,[])
    if not rs: print(k,"NONE"); continue
    # last 50
    last=rs[-50:]
    print("\n==",k,"n",len(rs),"t span last",round(last[-1]["recv"]-last[0]["recv"],2))
    if k=="g_absorient":
        q=np.array([last[-1]["d"]["q"]]); print("q last",q)
        qs=np.array([r["d"]["q"] for r in rs[-200:]])
        print("q mean",qs.mean(0).round(3),"std",qs.std(0).round(3))
    elif k in ("g_accel","g_gyro","g_gravity","g_linacc"):
        arr=np.array([[r["d"]["x"],r["d"]["y"],r["d"]["z"]] for r in rs])
        print("last",arr[-1].round(3),"mean last200",arr[-200:].mean(0).round(3),"std",arr[-200:].std(0).round(3))
    elif k=="motion":
        arr=np.array([r["d"]["ag"] for r in rs if r["d"]["ag"]]); rr=np.array([r["d"]["rr"] for r in rs if r["d"]["rr"]]); ac=np.array([r["d"]["ac"] for r in rs if r["d"]["ac"]])
        print("ag last",arr[-1].round(3),"ag mean/std",arr.min(0).round(2),arr.max(0).round(2))
        print("rr last",rr[-1].round(3),"rr range",rr.min(0).round(3),rr.max(0).round(3),"ac last",ac[-1].round(3))
    elif k in("orient","orientabs"):
        print("last",rs[-1]["d"])
err=[]
for l in open(p,encoding="utf-8"):
    pass
print("first",rows[0])
