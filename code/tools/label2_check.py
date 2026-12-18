import wave, numpy as np, csv

wav = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\label2_audio.wav"
wf = wave.open(wav, "rb"); sr = wf.getframerate(); x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)/32768.0; wf.close()
w = int(0.005*sr); nf = len(x)//w
rms = np.sqrt((x[:nf*w].reshape(nf,w)**2).mean(axis=1))

ks = []
I, L, T = [], [], []
for line in open(r"F:\ai_sensor_data\spark_label2_1900.csv"):
    if line.startswith("K,"):
        p = line.strip().split(","); ks.append((int(p[1]), int(p[2])))
    elif line.startswith("I,"):
        p = line.strip().split(","); I.append([float(v) for v in p[1:]])
    elif line.startswith("L,"):
        p = line.strip().split(","); L.append([float(v) for v in p[1:]])
    elif line.startswith("T,"):
        p = line.strip().split(","); T.append([float(v) for v in p[1:]])
I = np.array(I); L = np.array(L); T = np.array(T)
print("K", ks)
print("I", I.shape, "L", L.shape, "T", T.shape)

# offset search: video_t = board_t - off ; beep should be near each K_i
best = None
for off in np.arange(120.0, 124.0, 0.002):
    ts = [k[0]/1000.0 - off for k in ks]
    ok = [t for t in ts if 0.05 < t < len(x)/sr - 0.15]
    if len(ok) < 8: continue
    e = np.mean([rms[int(t/0.005)] for t in ok])
    if best is None or e > best[0]:
        best = (e, off, len(ok))
print("best offset", best)
off = best[1]
print("K->video", [(round(k[0]/1000-off,3), k[1]) for k in ks])

# per-slot stats
def g(a, i): return a[:, i]
Ms = I[:,0]/1000.0
gx, gy, gz = I[:,2], I[:,3], I[:,4]
ax, ay, az = I[:,5], I[:,6], I[:,7]
print("IMU cols", I.shape, "check ms range", Ms[0], Ms[-1])
# column layout: I,ms,ax,ay,az,gx,gy,gz -> indices after dropping 'I,' are 0=ms,1=ax,2=ay,3=az,4=gx,5=gy,6=gz? 
print("row sample", I[0])
