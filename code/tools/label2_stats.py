import wave, numpy as np, csv, json

wav = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\label2_audio.wav"
wf = wave.open(wav, "rb"); sr = wf.getframerate(); x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)/32768.0; wf.close()
w = int(0.005*sr); nf = len(x)//w
rms = np.sqrt((x[:nf*w].reshape(nf,w)**2).mean(axis=1))

ks = []; I=[]; L=[]; T=[]
for line in open(r"F:\ai_sensor_data\spark_label2_1900.csv"):
    if line.startswith("K,"):
        p=line.strip().split(","); ks.append((int(p[1]), int(p[2])))
    elif line.startswith("I,"):
        p=line.strip().split(","); I.append([float(v) for v in p[1:]])
    elif line.startswith("L,"):
        p=line.strip().split(","); L.append([float(v) for v in p[1:]])
    elif line.startswith("T,"):
        p=line.strip().split(","); T.append([float(v) for v in p[1:]])
I=np.array(I); L=np.array(L); T=np.array(T)
off = 121.876
print("K->video:", [(k[1], round(k[0]/1000-off,3)) for k in ks])
Ms=I[:,0]; ax,ay,az=I[:,1],I[:,2],I[:,3]; gx,gy,gz=I[:,4],I[:,5],I[:,6]
pitch=np.degrees(np.arctan2(ax, np.sqrt(ay**2+az**2)))
roll =np.degrees(np.arctan2(ay, az))
gyd=np.degrees(np.arccos(np.clip(az/np.sqrt(ax**2+ay**2+az**2),-1,1)))
labels=["静置","倾斜X(pitch)","回中","倾斜Y(roll)","回中","绕Z旋转","快晃","抬起放下","轻敲","盖光","松开","吹气"]
rows=[]
for i in range(12):
    a,b=ks[i][0],ks[i+1][0]
    m=(Ms>=a)&(Ms<b)
    l=(L[:,0]>=a)&(L[:,0]<b)
    t=(T[:,0]>=a)&(T[:,0]<b)
    def r(v): return float(np.max(v)-np.min(v))
    print("S%02d %-14s gyro_std=(%5.1f,%5.1f,%5.1f) gmax=%5.1f acc_std=(%.3f,%.3f,%.3f) pitch[%.1f..%.1f] roll[%.1f..%.1f] lux=%.1f[-] psmax=%d T[%.1f->%.1f] H[%.1f->%.1f]" % (
        i+1, labels[i],
        np.std(gx[m])/131, np.std(gy[m])/131, np.std(gz[m])/131, max(abs(gx[m]).max(),abs(gy[m]).max(),abs(gz[m]).max())/131,
        np.std(ax[m])/16384, np.std(ay[m])/16384, np.std(az[m])/16384,
        pitch[m].min(), pitch[m].max(), roll[m].min(), roll[m].max(),
        np.mean(L[l,1])/100 if l.sum() else float('nan'), float(L[l,2].max()) if l.sum() else float('nan'),
        T[t,1][0]/100 if t.sum() else float('nan'), T[t,1][-1]/100 if t.sum() else float('nan'),
        T[t,2][0]/100 if t.sum() else float('nan'), T[t,2][-1]/100 if t.sum() else float('nan')))
    rows.append({"slot":i+1,"label":labels[i],"start_ms":int(a),"end_ms":int(b),
                 "video_start_s":round(a/1000-off,3),"video_end_s":round(b/1000-off,3)})
with open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\labels_label2.csv","w",newline="",encoding="utf-8") as f:
    wtr=csv.DictWriter(f,fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)
print("wrote labels_label2.csv")
