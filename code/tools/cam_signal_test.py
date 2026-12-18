# -*- coding: utf-8 -*-
"""Capture webcam with manual exposure and look for 4Hz LED flicker per pixel."""
import sys
import time
import numpy as np
import cv2

OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\cam_test_rgb.raw"
SECS = 18.0

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
if not cap.isOpened():
    print("MSMF failed")
    sys.exit(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
r_ex = cap.set(cv2.CAP_PROP_EXPOSURE, -5)
print("auto_exp", cap.get(cv2.CAP_PROP_AUTO_EXPOSURE), "exposure set", r_ex,
      "now", cap.get(cv2.CAP_PROP_EXPOSURE), "gain", cap.get(cv2.CAP_PROP_GAIN))

frames = []
ts = []
t0 = time.time()
while time.time() - t0 < SECS:
    ok, f = cap.read()
    if not ok:
        continue
    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    frames.append(cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA))
    ts.append(time.time() - t0)
cap.release()
ts = np.array(ts)
print("frames", len(frames), "%.1fs" % (ts[-1] if len(ts) else 0),
      "median dt %.1f ms" % (np.median(np.diff(ts)) * 1000))
if len(frames) < 60:
    print("too few frames")
    sys.exit(1)
arr = np.stack(frames).astype(np.float32)   # N,120,160,3
g = arr.mean(axis=3)
print("global mean brightness: mean %.2f std %.2f min %.1f max %.1f"
      % (g.mean(axis=(1, 2)).mean(), g.mean(axis=(1, 2)).std(),
         g.mean(axis=(1, 2)).min(), g.mean(axis=(1, 2)).max()))

# resample to uniform 30 Hz grid for FFT
dt = np.median(np.diff(ts))
n = int((ts[-1] - ts[0]) / dt)
grid_t = ts[0] + np.arange(n) * dt
flat = g.reshape(len(g), -1)
idx = np.searchsorted(ts, grid_t)
idx = np.clip(idx, 0, len(ts) - 1)
gu = np.stack([flat[i] for i in idx])         # n, pixels
gu = gu - gu.mean(axis=0, keepdims=True)
win = np.hanning(n)[:, None]
F = np.abs(np.fft.rfft(gu * win, axis=0)) / (win.sum() / 2)
freqs = np.fft.rfftfreq(n, dt)
band = (freqs > 2.5) & (freqs < 5.5)
powmax = F[band].max(axis=0)
f_at = freqs[band][np.argmax(F[band], axis=0)]
order = np.argsort(powmax)[::-1]
print("top pixels by 4Hz-band amplitude:")
for k in order[:10]:
    y, x = divmod(int(k), 160)
    print("  y=%3d x=%3d amp=%6.2f  at %.2f Hz  rgb=%s"
          % (y, x, powmax[k], f_at[k], np.round(arr[:, y, x, :].mean(axis=0), 0)))
print("P(2.5-5.5Hz) median %.2f p90 %.2f p99 %.2f p99.9 %.2f max %.2f"
      % (np.median(powmax), np.percentile(powmax, 90), np.percentile(powmax, 99),
         np.percentile(powmax, 99.9), powmax.max()))
np.save(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\cam_test_ts.npy", ts)
arr.astype(np.uint8).tofile(OUT)
