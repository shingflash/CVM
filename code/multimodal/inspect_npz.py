import numpy as np
d=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_track.npz",allow_pickle=True)
for k in d.files:
    a=d[k]
    print(k, a.shape, a.dtype, (a.ravel()[:4].tolist() if a.size<1000000 else "big"))
print("imu rows", len(d["imu"]), d["imu"][:3])
print("alsL rows", len(d["alsL"]), d["alsL"][:3])
print("alsR rows", len(d["alsR"]), d["alsR"][:3])
print("a_line", len(d["a_line"]), d["a_line"][:3] if len(d["a_line"]) else None)
