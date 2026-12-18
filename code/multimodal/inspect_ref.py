import numpy as np, cv2, json, os
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
D=BASE+r"\data\mm_ref_phone_1218_"
fr=np.load(D+"frames.npy"); ft=np.load(D+"fts.npy")
print("frames",fr.shape,"ft0",ft[0],"ft span",ft[-1]-ft[0],"dtype",fr.dtype)
for i in [0,300,600,900,1200,1500]:
    im=fr[i]
    cv2.imwrite(BASE+rf"\multimodal\ref_frame_{i}.png",im)
    print(i,"mean",round(float(im.mean()),1),"max",int(im.max()))
# phone stats during window
p=BASE+r"\data\phone_ref1218.jsonl"
rows=[json.loads(l) for l in open(p,encoding="utf-8")]
t0,t1=ft[0],ft[-1]
sel=[r for r in rows if t0-0.5<=r["recv"]<=t1+0.5]
from collections import Counter
c=Counter(r["k"] for r in sel); print("phone sel",len(sel),dict(c))
for k in ["g_accel","g_gyro","g_gravity","g_linacc","g_absorient"]:
    rs=[r for r in sel if r["k"]==k]
    if not rs: continue
    if k=="g_absorient":
        q=np.array([r["d"]["q"] for r in rs]); print(k,"n",len(rs),"q first",q[0].round(4),"q last",q[-1].round(4),"std",q.std(0).round(5))
    else:
        a=np.array([[r["d"]["x"],r["d"]["y"],r["d"]["z"]] for r in rs]); print(k,"n",len(rs),"mean",a.mean(0).round(4),"std",a.std(0).round(5),"maxabs",np.abs(a).max().round(2))
