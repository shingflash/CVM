import wave, numpy as np
wf = wave.open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\label2_audio.wav", "rb")
sr = wf.getframerate(); x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)/32768.0; wf.close()
def prof(t0, t1, step=0.01):
    out = []
    t = t0
    while t < t1:
        a = int(t*sr); b = int((t+step)*sr)
        out.append((t, float(np.sqrt((x[a:b]**2).mean()))))
        t += step
    return out
for c in [2.275, 10.253, 10.957, 18.253, 26.253, 34.253, 42.253, 50.253, 58.253, 66.253, 74.253, 82.253, 90.253, 98.253]:
    seg = x[int((c-0.03)*sr):int((c+0.14)*sr)]
    p = prof(c-0.03, c+0.14)
    print("cand %.3f maxrms %.4f meanrms %.4f" % (c, max(v for _,v in p), np.mean([v for _,v in p])))
    print("  ", " ".join("%.3f" % v for _,v in p[::2]))
# folded grid energy
w = int(0.005*sr); nf = len(x)//w
rms = np.sqrt((x[:nf*w].reshape(nf,w)**2).mean(axis=1))
for ph in np.arange(0, 8, 0.01):
    ts = ph + np.arange(13)*8.0 + 0.02
    ts = ts[ts < len(x)/sr - 0.1]
    if len(ts) < 8: continue
    e = np.mean([rms[int(t/0.005)] for t in ts])
    if e > 0.02:
        print("phase %.2f n=%d energy=%.4f" % (ph, len(ts), e))
