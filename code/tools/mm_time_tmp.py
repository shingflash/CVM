import numpy as np
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"+ "\\"
lines=[]
for ln in open(BASE+"mm_move_1218b_serial.txt",encoding="utf-8"):
    a,b=ln.rstrip("\n").split("\t",1); lines.append((float(a),b))
ft=np.load(BASE+"mm_move_1218b_fts.npy")
# P/S timeline and clock fit
ps=[(t,l.split(",")) for t,l in lines if l[:2] in ("P,","S,")]
print("num PS",len(ps))
for t,p in ps[:5]+ps[-5:]:
    print(round(t-ft[0],2), p[0], p[1], p[2])
# board ms vs pc for P lines
P=[(float(p[2]),t) for t,l in ps if l.startswith("P,")] if False else [(int(l.split(",")[1])/1000.0,t) for t,l in lines if l.startswith("P,")]
A=np.polyfit([b for b,_ in P],[t for _,t in P],1)
print("P fit slope/offset", A, "resid std", np.std([t-(A[0]*b+A[1]) for b,t in P]))
# P -> S switch timing relative to frames
for t,l in lines:
    if l.startswith("S,"):
        print("first S at rel", round(t-ft[0],2), l); break
# print counts of P then S vs frame count
print("frame t range rel", ft[0]-ft[0], ft[-1]-ft[0], "serial t start rel", lines[0][0]-ft[0])
