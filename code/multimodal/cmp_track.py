import numpy as np, glob, os
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
for f in sorted(glob.glob(BASE+r"\mm_track*.npz")):
    z=np.load(f,allow_pickle=True)
    v=z["valid"] if "valid" in z else None
    print(os.path.basename(f), "keys", z.files[:12])
    if v is not None:
        print("  N",len(v),"valid",int(v.sum()),"area pct",np.percentile(z["area"][v],[5,25,50,75,95]).round(0),"x pct",np.nanpercentile(z["xs"][v],[5,50,95]).round(1),"y pct",np.nanpercentile(z["ys"][v],[5,50,95]).round(1))
