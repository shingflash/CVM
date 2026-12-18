import numpy as np
I=[];L=[];T=[]
for line in open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\spark_label3_cycle.csv"):
    if line.startswith("I,"): I.append([float(v) for v in line.strip().split(",")[1:]])
    elif line.startswith("L,"): L.append([float(v) for v in line.strip().split(",")[1:]])
    elif line.startswith("T,"): T.append([float(v) for v in line.strip().split(",")[1:]])
I=np.array(I);L=np.array(L);T=np.array(T)
ax,ay,az=I[:,1],I[:,2],I[:,3]; gx,gy,gz=I[:,4],I[:,5],I[:,6]
t=I[:,0]/1000.0
print("sec gyroSTD(gx,gy,gz) lux humi")
for s in range(int(t[0]),int(t[-1])):
    m=(t>=s)&(t<s+1)
    l=(L[:,0]/1000>=s)&(L[:,0]/1000<s+1)
    tt=(T[:,0]/1000>=s)&(T[:,0]/1000<s+1)
    if m.sum():
        print("%4d  %5.1f %5.1f %5.1f | %5.1f | %s" % (s, np.std(gx[m])/131, np.std(gy[m])/131, np.std(gz[m])/131, (L[l,1].mean()/100 if l.sum() else 0), (T[tt,2].mean()/100 if tt.sum() else 0)))
