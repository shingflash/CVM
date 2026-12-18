import numpy as np
ks=[];I=[];L=[];T=[]
for line in open(r"F:\ai_sensor_data\spark_label2_1900.csv"):
    if line.startswith("K,"):
        p=line.strip().split(","); ks.append((int(p[1]),int(p[2])))
    elif line.startswith("I,"):
        I.append([float(v) for v in line.strip().split(",")[1:]])
    elif line.startswith("L,"):
        L.append([float(v) for v in line.strip().split(",")[1:]])
    elif line.startswith("T,"):
        T.append([float(v) for v in line.strip().split(",")[1:]])
I=np.array(I);L=np.array(L);T=np.array(T)
amag=np.sqrt(I[:,1]**2+I[:,2]**2+I[:,3]**2)/16384
for i in range(12):
    a,b=ks[i][0],ks[i+1][0]
    m=(I[:,0]>=a)&(I[:,0]<b); l=(L[:,0]>=a)&(L[:,0]<b)
    print("S%02d lux[min,mean,max]=%.0f,%.0f,%.0f ps[mean,max]=%.0f,%.0f amag[max,std]=%.3f,%.3f"%(i+1, L[l,1].min()/100,L[l,1].mean()/100,L[l,1].max()/100, L[l,2].mean(), L[l,2].max(), amag[m].max(), amag[m].std()))
