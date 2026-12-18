import numpy as np
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"+ "\\"
lines=[]
for ln in open(BASE+"mm_move_1218b_serial.txt",encoding="utf-8"):
    a,b=ln.rstrip("\n").split("\t",1); lines.append((float(a),b))
ft=np.load(BASE+"mm_move_1218b_fts.npy"); t0=ft[0]
P=[t-t0 for t,b in lines if b.startswith("P,")]
S=[(t-t0,b) for t,b in lines if b.startswith("S,")]
print("P first/last", round(min(P),2), round(max(P),2), "count",len(P))
print("S first/last", round(min(t for t,_ in S),2), round(max(t for t,_ in S),2), "count",len(S))
for t,b in S: print("S", round(t,2), b)
# S state appearances
# union periods
print("video end", round(ft[-1]-t0,2))
