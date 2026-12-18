import numpy as np, json
for p in [r"spark_phys\multimodal\dual_3d_track.npz", r"spark_phys\data\dual_pairs_clean.npz", r"spark_phys\data\dual_track_pairs.npz"]:
    z=np.load(p,allow_pickle=True)
    print("==",p)
    for k in z.files:
        a=z[k]
        if a.ndim==1 and len(a)>10:
            print(k, a.shape, "min/med/max", float(np.nanmin(a)), float(np.nanmedian(a)), float(np.nanmax(a)))
        else:
            print(k, a.shape, a if a.size<20 else "sample "+str(a.reshape(-1)[:5]))
