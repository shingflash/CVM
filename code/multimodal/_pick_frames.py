import numpy as np, json, os
d=r"spark_phys\data"
z=np.load(d+r"\dual_track_pairs.npz")
t=z["t"]; ft=z["pc_fts"]; pca=z["pc_area"]; pha=z["ph_area"]
# pick pairs with full valid and median areas
names=["pc_x","pc_y","pc_area","ph_t","ph_x","ph_y","ph_area"]
pcx,pcy,pca2=z["pc_x"],z["pc_y"],z["pc_area"]
px,py,pa=z["ph_x"],z["ph_y"],z["ph_area"]
for k in [0, len(t)//2, len(t)-1]:
    ti=t[k]
    im=float(np.argmin(abs(ft-ti)))
    jm=float(np.argmin(abs(z["ph_t"]-ti)))
    print(k, "t",ti, "pc idx",int(im),"pc",float(pcx[int(im)]),float(pcy[int(im)]),float(pca2[int(im)]), "ph idx",int(jm),"ph",float(px[int(jm)]),float(py[int(jm)]),float(pa[int(jm)]))
# save some frames for viewing: copy using python
import shutil
for k in [0, len(t)//2, len(t)-1]:
    ti=t[k]; im=int(np.argmin(abs(ft-ti))); jm=int(np.argmin(abs(z["ph_t"]-ti)))
    src=d+fr"\dual_dual_1218f_pc\f_{im:06d}.jpg"; dst=r"spark_phys\multimodal\dual_sample_pc.jpg"
    if k==len(t)//2: shutil.copy(src,dst)
    src=d+fr"\dual_dual_1218f_phone\f_{jm:06d}.jpg"; dst=r"spark_phys\multimodal\dual_sample_phone.jpg"
    if k==len(t)//2: shutil.copy(src,dst)
    print("mid t",ti,"pc frame",im,"phone frame",jm)
print("phone frames json first:", open(d+r"\dual_dual_1218f_phone\frames.jsonl").readline()[:300])
# JSON meta
print(open(d+r"\dual_dual_1218f_meta.json").read()[:800])
