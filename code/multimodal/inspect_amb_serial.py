import sys, re, json
sys.path.append(r"D:\Python312\Lib\site-packages")
import numpy as np
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
lines=open(BASE+r"\mm_amb_on_1218_serial.txt",encoding="utf-8").read().splitlines()
from collections import Counter
c=Counter(l.split("\t")[1].split(",")[0] if "\t" in l else "?" for l in lines)
print("kinds",c)
for k in ["P","S","L","R","T"]:
    ex=[l.split("\t")[1] for l in lines if "\t" in l and l.split("\t")[1].startswith(k+",")]
    print(k, "n",len(ex), "sample", ex[:3], "last", ex[-2:])
