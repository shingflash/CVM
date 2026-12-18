# -*- coding: utf-8 -*-
"""2-min synchronized capture: board serial stream + webcam (manual exposure, fixed view).
Writes: <name>_frames.npy (N,120,160,3 uint8), <name>_fts.npy, <name>_serial.txt, <name>_meta.json"""
import json
import sys
import time
import threading
sys.path.append(r"D:\Python312\Lib\site-packages")
import numpy as np
import cv2
import serial

SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 125.0
NAME = sys.argv[2] if len(sys.argv) > 2 else "selfex_cam_1930"
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data" + "\\"

lines = []

def reader():
    try:
        s = serial.Serial("COM4", 115200, timeout=0.05)
    except Exception as e:
        lines.append((time.time(), "ERR " + str(e)))
        return
    t_end = time.time() + SECS + 3
    buf = b""
    while time.time() < t_end:
        d = s.read(4096)
        if d:
            now = time.time()
            buf += d
            while b"\n" in buf:
                ln, buf = buf.split(b"\n", 1)
                lines.append((now, ln.decode("utf-8", "replace").strip()))
    s.close()

th = threading.Thread(target=reader, daemon=True)
th.start()
time.sleep(0.2)

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
cap.set(cv2.CAP_PROP_EXPOSURE, -6)
cap.set(cv2.CAP_PROP_AUTO_WB, 0.0)
print("auto_exp", cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
      "exposure", cap.get(cv2.CAP_PROP_EXPOSURE),
      "gain", cap.get(cv2.CAP_PROP_GAIN))
if not cap.isOpened():
    print("cam failed")
    sys.exit(1)

frames = []
fts = []
all_t = []
t0 = time.time()
while time.time() - t0 < SECS:
    ok, f = cap.read()
    if not ok:
        continue
    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
    frames.append(small)
    fts.append(time.time())
cap.release()
th.join(timeout=3)

frames = np.stack(frames)
np.save(BASE + NAME + "_frames.npy", frames)
np.save(BASE + NAME + "_fts.npy", np.array(fts))
with open(BASE + NAME + "_serial.txt", "w", encoding="utf-8") as fh:
    for a, b in lines:
        fh.write("%.6f\t%s\n" % (a, b))
meta = {"secs": SECS, "frames": int(len(frames)),
        "t_start": float(fts[0]) if fts else None,
        "t_end": float(fts[-1]) if fts else None,
        "fps": float(len(frames) / (fts[-1] - fts[0])) if len(frames) > 1 else None,
        "auto_exp": float(cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)) if False else None}
with open(BASE + NAME + "_meta.json", "w", encoding="utf-8") as fh:
    json.dump(meta, fh)

g = frames.astype(np.float32).mean(axis=3)
gm = g.mean(axis=(1, 2))
print("done frames", len(frames), "%.1fs" % (fts[-1] - fts[0]),
      "fps %.1f" % (len(frames) / (fts[-1] - fts[0])))
print("global brightness mean %.1f std %.2f min %.1f max %.1f"
      % (gm.mean(), gm.std(), gm.min(), gm.max()))
kinds = {}
for _, l in lines:
    k = l.split(",")[0] if l else ""
    kinds[k] = kinds.get(k, 0) + 1
print("serial kinds", kinds)
p = [(t, float(l.split(",")[1]), int(l.split(",")[2]))
     for t, l in lines if l.startswith("P,") and len(l.split(",")) == 3]
print("P lines", len(p), "lvl hist", np.bincount([x[2] for x in p], minlength=5).tolist() if p else None)
if p:
    bt = np.array([x[1] for x in p]); pt = np.array([x[0] for x in p])
    A = np.polyfit(bt, pt, 1)
    print("board->pc slope %.6f (1.0 ok) offset %.3f" % (A[0], A[1]))
    lv = np.full(len(fts), -1)
    for i, ft in enumerate(fts):
        k = np.searchsorted(pt, ft) - 1
        if 0 <= k < len(p):
            lv[i] = p[k][2]
    valid = lv >= 0
    lvv = lv[valid].astype(np.float32)
    gg = g[valid]
    gm2 = gg.mean(axis=(1, 2))
    c = np.corrcoef(gm2, lvv)[0, 1]
    g0 = gg - gg.mean(axis=0, keepdims=True)
    l0 = lvv - lvv.mean()
    corr_map = (g0 * l0[:, None, None]).sum(axis=0) / (
        np.sqrt((g0 * g0).sum(axis=0) * (l0 * l0).sum()) + 1e-6)
    yy, xx = np.unravel_index(np.argmax(np.abs(corr_map)), corr_map.shape)
    print("valid frames %d; global corr %.3f; per-pixel corr max %.3f at y=%d x=%d"
          % (int(valid.sum()), c, corr_map[yy, xx], yy, xx))
    np.save(BASE + NAME + "_corr_map.npy", corr_map)
