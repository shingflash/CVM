# -*- coding: utf-8 -*-
"""Capture webcam + serial together (same PC clock) to test P-level <-> brightness coupling."""
import sys
import time
import threading
sys.path.append(r"D:\Python312\Lib\site-packages")
import numpy as np
import cv2
import serial

SECS = 26.0
SERIAL_PORT = "COM4"
OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\cam_serial23_"

lines = []

def reader():
    try:
        s = serial.Serial(SERIAL_PORT, 115200, timeout=0.05)
    except Exception as e:
        lines.append((time.time(), "ERR " + str(e)))
        return
    t_end = time.time() + SECS + 2
    buf = b""
    while time.time() < t_end:
        d = s.read(2048)
        if d:
            now = time.time()
            buf += d
            while b"\n" in buf:
                ln, buf = buf.split(b"\n", 1)
                lines.append((now, ln.decode("utf-8", "replace").strip()))
    s.close()

th = threading.Thread(target=reader, daemon=True)
th.start()
time.sleep(0.3)

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
cap.set(cv2.CAP_PROP_EXPOSURE, -6)
cap.set(cv2.CAP_PROP_AUTO_WB, 0.0)
if not cap.isOpened():
    print("cam failed"); sys.exit(1)

frames = []
fts = []
t0 = time.time()
while time.time() - t0 < SECS:
    ok, f = cap.read()
    if not ok:
        continue
    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    frames.append(cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA))
    fts.append(time.time())
cap.release()
th.join(timeout=2)

frames = np.stack(frames)
np.save(OUT + "frames.npy", frames)
np.save(OUT + "fts.npy", np.array(fts))
with open(OUT + "serial.txt", "w", encoding="utf-8") as fh:
    for tstamp, ln in lines:
        fh.write("%.6f\t%s\n" % (tstamp, ln))

# quick analysis
g = frames.astype(np.float32).mean(axis=3)
gm = g.mean(axis=(1, 2))
print("frames", len(frames), "%.1fs" % (fts[-1] - fts[0]),
      "fps %.1f" % (len(frames) / (fts[-1] - fts[0])))
print("global brightness mean %.1f std %.2f min %.1f max %.1f"
      % (gm.mean(), gm.std(), gm.min(), gm.max()))
p = [(t, float(l.split(",")[1]), int(l.split(",")[2]))
     for t, l in lines if l.startswith("P,")]
s_ = [(t, float(l.split(",")[1]), int(l.split(",")[2]))
      for t, l in lines if l.startswith("S,")]
print("P lines", len(p), "S lines", len(s_),
      "P lvl hist", np.bincount([x[2] for x in p], minlength=5).tolist() if p else None)
if p:
    # map board ms -> PC time via nearest linear fit
    bt = np.array([x[1] for x in p]); pt = np.array([x[0] for x in p])
    A = np.polyfit(bt, pt, 1)
    print("board->pc fit slope %.6f offset %.3f (1.0 = ms ok)" % (A[0], A[1]))
    # per-frame level at frame time (PRBS P lines: step function at each P ts)
    lv = np.full(len(fts), -1)
    for i, ft in enumerate(fts):
        # find last P line <= ft
        k = np.searchsorted(pt, ft) - 1
        if k >= 0 and k < len(p):
            lv[i] = p[k][2]
    valid = lv >= 0
    print("frames with P level", int(valid.sum()))
    if valid.sum() > 20:
        lvv = lv[valid].astype(np.float32)
        gg = g[valid]
        gm2 = gg.mean(axis=(1, 2))
        c = np.corrcoef(gm2, lvv)[0, 1]
        print("global brightness vs P level corr %.3f" % c)
        g0 = gg - gg.mean(axis=0, keepdims=True)
        l0 = lvv - lvv.mean()
        corr_map = (g0 * l0[:, None, None]).sum(axis=0) / (
            np.sqrt((g0 * g0).sum(axis=0) * (l0 * l0).sum()) + 1e-6)
        print("per-pixel corr: min %.3f max %.3f" % (corr_map.min(), corr_map.max()))
        yy, xx = np.unravel_index(np.argmax(np.abs(corr_map)), corr_map.shape)
        print("best pixel y=%d x=%d corr=%.3f rgb=%s"
              % (yy, xx, corr_map[yy, xx],
                 np.round(frames[valid][:, yy, xx, :].mean(axis=0), 0)))
        top = np.argsort(np.abs(corr_map).ravel())[-8:][::-1]
        for k in top:
            y, x = divmod(int(k), 160)
            print("  y=%3d x=%3d corr=%+.3f" % (y, x, corr_map[y, x]))
