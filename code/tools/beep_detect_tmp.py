import wave, numpy as np, csv, re
wav = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\label2_audio.wav"
wf = wave.open(wav, "rb"); sr = wf.getframerate(); n = wf.getnframes()
x = np.frombuffer(wf.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
wf.close()
print("sr", sr, "dur", len(x)/sr)
w = int(0.005*sr); nf = len(x)//w
rms = np.sqrt((x[:nf*w].reshape(nf, w)**2).mean(axis=1))
thr = rms.mean() + 5*rms.std()
idx = np.where(rms > thr)[0]
bursts = []
for i in idx:
    if not bursts or i - bursts[-1][1] > int(0.15/0.005):
        bursts.append([i, i])
    else:
        bursts[-1][1] = i
print("thr %.4f nburst %d" % (thr, len(bursts)))
for b in bursts:
    t = (b[0]+b[1])*0.5*0.005
    dur = (b[1]-b[0]+1)*0.005
    print("burst t=%.3f dur=%.3f peak=%.3f" % (t, dur, rms[b[0]:b[1]+1].max()))
# K list
ks = []
for line in open(r"F:\ai_sensor_data\spark_label2_1900.csv"):
    if line.startswith("K,"):
        p = line.strip().split(","); ks.append((float(p[1])/1000.0, int(p[2])))
print("K", ks)
