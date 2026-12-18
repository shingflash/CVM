# -*- coding: utf-8 -*-
"""Hold the board in front of the webcam; manual exposure; detect 4Hz LED flicker."""
import sys
import time
import numpy as np
import cv2

OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\cam_test2_rgb.raw"
SECS = 20.0

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
if not cap.isOpened():
    print("MSMF failed")
    sys.exit(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
cap.set(cv2.CAP_PROP_EXPOSURE, -5)
cap.set(cv2.CAP_PROP_AUTO_WB, 0.0)
print("auto_exp", cap.get(cv2.CAP_PROP_AUTO_EXPOSURE), "exposure",
      cap.get(cv2.CAP_PROP_EXPOSURE), "gain", cap.get(cv2.CAP_PROP_GAIN))

frames = []
ts = []
t0 = time.time()
full_saved = 0
while time.time() - t0 < SECS:
    ok, f = cap.read()
    if not ok:
        continue
    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    frames.append(cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA))
    t = time.time() - t0
    ts.append(t)
    if full_saved < 2 and t > 3.0:
        cv2.imwrite(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\cam_test2_full_%d.png" % full_saved,
                    f)
        full_saved += 1
cap.release()
ts = np.array(ts)
print("frames", len(frames), "%.1fs" % (ts[-1] if len(ts) else 0),
      "median dt %.1f ms" % (np.median(np.diff(ts)) * 1000))
if len(frames) < 60:
    print("too few frames")
    sys.exit(1)
arr = np.stack(frames).astype(np.float32)   # N,240,320,3
g = arr.mean(axis=3)
gm = g.mean(axis=(1, 2))
print("global mean brightness: mean %.2f std %.2f min %.1f max %.1f"
      % (gm.mean(), gm.std(), gm.min(), gm.max()))

dt = float(np.median(np.diff(ts)))
n = int((ts[-1] - ts[0]) / dt)
grid_t = ts[0] + np.arange(n) * dt
flat = g.reshape(len(g), -1)
idx = np.clip(np.searchsorted(ts, grid_t), 0, len(ts) - 1)
gu = flat[idx]
gu = gu - gu.mean(axis=0, keepdims=True)
win = np.hanning(n)[:, None]
F = np.abs(np.fft.rfft(gu * win, axis=0)) / (win.sum() / 2)
freqs = np.fft.rfftfreq(n, dt)
band4 = (freqs > 3.5) & (freqs < 4.5)
powmax = F[band4].max(axis=0)
f_at = freqs[band4][np.argmax(F[band4], axis=0)]
order = np.argsort(powmax)[::-1]
print("top pixels by 3.5-4.5Hz amplitude:")
for k in order[:10]:
    y, x = divmod(int(k), 320)
    print("  y=%3d x=%3d amp=%6.2f at %.2f Hz rgb=%s"
          % (y, x, powmax[k], f_at[k], np.round(arr[:, y, x, :].mean(axis=0), 0)))
print("4Hz band: median %.2f p90 %.2f p99 %.2f max %.2f"
      % (np.median(powmax), np.percentile(powmax, 90),
         np.percentile(powmax, 99), powmax.max()))
# global brightness 4Hz band
gg = gu.mean(axis=1)
Fg = np.abs(np.fft.rfft(gg * win[:, 0])) / (win.sum() / 2)
print("global brightness spectrum at 2.5-5.5Hz: max %.3f at %.2f Hz"
      % (Fg[(freqs > 2.5) & (freqs < 5.5)].max(),
         freqs[(freqs > 2.5) & (freqs < 5.5)][np.argmax(Fg[(freqs > 2.5) & (freqs < 5.5)])]))
np.save(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\cam_test2_ts.npy", ts)
arr.astype(np.uint8).tofile(OUT)
