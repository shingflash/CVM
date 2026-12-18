import itertools
f=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_move_1218b_serial.txt"
seen={}
for ln in open(f,encoding="utf-8"):
    t,l=ln.rstrip("\n").split("\t",1); k=l.split(",")[0]
    if k not in seen: seen[k]=(t,l)
    if len(seen)==8: pass
for k,v in seen.items(): print(k, v)
# count P levels and S states
from collections import Counter
cntP=Counter(); cntS=Counter()
for ln in open(f,encoding="utf-8"):
    a,l=ln.rstrip("\n").split("\t",1); p=l.split(",")
    if p[0]=="P": cntP[int(p[2])]+=1
    if p[0]=="S": cntS[int(p[2])]+=1
print("P levels",dict(sorted(cntP.items())),"S states",dict(sorted(cntS.items())))
