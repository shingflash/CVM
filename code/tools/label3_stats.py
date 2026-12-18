import numpy as np, csv
I=[];L=[];T=[];ks=[]
for line in open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\spark_label3_cycle.csv"):
    if line.startswith("K,"):
        p=line.strip().split(","); ks.append((int(p[1]),int(p[2])))
    elif line.startswith("I,"):
        I.append([float(v) for v in line.strip().split(",")[1:]])
    elif line.startswith("L,"):
        L.append([float(v) for v in line.strip().split(",")[1:]])
    elif line.startswith("T,"):
        T.append([float(v) for v in line.strip().split(",")[1:]])
I=np.array(I);L=np.array(L);T=np.array(T)
print("K:", ks)
print("I",I.shape,"L",L.shape,"T",T.shape,"ms range",I[0,0],I[-1,0])
labels=["静置","倾斜X","回中","倾斜Y","回中","绕Z","快晃","抬起放下","轻敲","盖光","松开","吹气"]
ax,ay,az=I[:,1],I[:,2],I[:,3]; gx,gy,gz=I[:,4],I[:,5],I[:,6]
pitch=np.degrees(np.arctan2(ax,np.sqrt(ay**2+az**2))); roll=np.degrees(np.arctan2(ay,az))
rows=[]
for i in range(len(ks)-1):
    a,b=ks[i][0],ks[i+1][0]
    m=(I[:,0]>=a)&(I[:,0]<b); l=(L[:,0]>=a)&(L[:,0]<b); t=(T[:,0]>=a)&(T[:,0]<b)
    print("S%02d %-8s gyro_std=(%5.1f,%5.1f,%5.1f) gzstd=%5.1f gmax=%5.1f accstd=%.2f pitch[%.0f..%.0f] roll[%.0f..%.0f] lux[%.0f,%.0f,%.0f] psmax=%d T%.1f H%.1f->%.1f" % (
      i+1, labels[i], np.std(gx[m])/131,np.std(gy[m])/131,np.std(gz[m])/131, np.std(gz[m])/131,
      max(abs(gx[m]).max(),abs(gy[m]).max(),abs(gz[m]).max())/131,
      np.std(np.sqrt(ax[m]**2+ay[m]**2+az[m]**2))/16384,
      pitch[m].min(),pitch[m].max(),roll[m].min(),roll[m].max(),
      (L[l,1].min()/100 if l.sum() else 0),(L[l,1].mean()/100 if l.sum() else 0),(L[l,1].max()/100 if l.sum() else 0),
      (L[l,2].max() if l.sum() else 0), (T[t,1][-1]/100 if t.sum() else 0), (T[t,2][0]/100 if t.sum() else 0),(T[t,2][-1]/100 if t.sum() else 0)))
    rows.append({"slot":i+1,"label":labels[i],"start_ms":int(a),"end_ms":int(b)})
with open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\labels_label3.csv","w",newline="",encoding="utf-8") as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
print("wrote labels_label3.csv (%d slots)" % len(rows))
