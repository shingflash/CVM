import numpy as np
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"+ "\\"
for n in ["selfex_cam_1218_orig","selfex_cam_1218_r2_orig","selfex_cam_1930"]:
    try:
        fr=np.load(BASE+n+"_frames.npy",mmap_mode="r"); print(n,fr.shape,float(fr[:50].mean()),float(fr.mean()))
    except Exception as e: print(n,e)
fr=np.load(BASE+"mm_move_1218_frames.npy")
# check first 30 frames mean
g=fr.astype(np.float32).mean(3)
print("first 30 means", [round(float(g[i].mean()),1) for i in range(0,200,10)])
print("per-channel mean",fr.mean((0,1,2)))
# correlation between frame 0 and next
print("frame diffs", [round(float(np.abs(fr[i+10].astype(float)-fr[i].astype(float)).mean()),1) for i in range(0,100,10)])
