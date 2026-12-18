import numpy as np, cv2
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"+ "\\"
fr=np.load(BASE+"mm_move_1218_frames.npy")
for i in [0,20,60,140,220,300,380,440]:
    cv2.imwrite(BASE+"mm_f%d.png"%i, cv2.cvtColor(fr[i],cv2.COLOR_RGB2BGR))
# per-frame bright blob stats
g=fr.astype(np.float32).mean(3)
for i in [0,20,60,140,220,300,380,440]:
    mx=g[i].max(); yy,xx=np.unravel_index(g[i].argmax(),g[i].shape)
    print(i,"max",mx,"xy",(int(xx),int(yy)),"pixels>250",int((g[i]>250).sum()),"pixels>100",int((g[i]>100).sum()))
# serial P/S summary with pc times
lines=[]
for ln in open(BASE+"mm_move_1218_serial.txt",encoding="utf-8"):
    a,b=ln.rstrip("\n").split("\t",1); lines.append((float(a),b))
PS=[(t,l) for t,l in lines if l.split(",")[0] in ("P","S")]
print("P/S first/last:", PS[:3], PS[-3:])
print("kinds", {k:sum(1 for t,l in lines if l.startswith(k+",")) for k in ["I","L","R","T","A","P","S"]})
# times frame vs serial
ft=np.load(BASE+"mm_move_1218_fts.npy")
print("ft0",ft[0],"ftend",ft[-1],"serial t0",lines[0][0],"tend",lines[-1][0])
