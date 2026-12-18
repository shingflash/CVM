import numpy as np, glob, os, json
D=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
for p in sorted(glob.glob(os.path.join(D,"*_dataset.npz"))):
    z=np.load(p); a=z["act"]; name=os.path.basename(p)
    print(name, "N",len(a), "act>=0", int((a>=0).sum()), "range", int(a.min()), int(a.max()), "keys", list(z.keys()))
for p in sorted(glob.glob(os.path.join(D,"*_meta.json"))):
    print(os.path.basename(p), open(p,encoding="utf-8").read())
