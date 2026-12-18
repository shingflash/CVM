import numpy as np
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"+ "\\"
ft=np.load(BASE+"mm_move_1218_fts.npy")
dt=np.diff(ft); print("dt stats", dt.min(), np.median(dt), dt.max(), "n>0.2", int((dt>0.2).sum()), "n>0.5", int((dt>0.5).sum()))
print("first dts", np.round(dt[:20],3))
# brightness histogram per sample frame
fr=np.load(BASE+"mm_move_1218_frames.npy")
g=fr.astype(np.float32).mean(3)
for i in [0,1,2,5,10,30,100,200,300,400]:
    gg=g[i]; print(i,"mean",round(float(gg.mean()),1),"sat>250",int((gg>250).sum()),"mid100-250",int(((gg>100)&(gg<=250)).sum()))
# bright pixel coordinates clusters rough: row/col histogram of >250 in a mid frame
for i in [100,300]:
    m=(g[i]>250)
    yy,xx=np.nonzero(m)
    print("frame",i,"sat bbox",xx.min(),xx.max(),yy.min(),yy.max(),"centroid",xx.mean().round(1),yy.mean().round(1))
