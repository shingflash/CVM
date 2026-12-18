# -*- coding: utf-8 -*-
"""Multimodal capture: webcam frames (320x240 RGB @~30fps) + board serial stream.
Usage: python multimodal_capture.py <secs> <name> [delay_secs]
Saves under spark_phys/data/: <name>_frames.npy, _fts.npy, _serial.txt, _meta.json
"""
import json
import sys
import time
import threading
sys.path.append(r"D:\Python312\Lib\site-packages")
import numpy as np
import cv2
import serial

SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 70.0
NAME = sys.argv[2] if len(sys.argv) > 2 else "mm_move"
DELAY = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data" + "\\"

lines = []
stop = threading.Event()

def reader():
    try:
        s = serial.Serial("COM4", 115200, timeout=0.05)
    except Exception as e:
        lines.append((time.time(), "ERR " + str(e)))
        return
    t_end = time.time() + SECS + DELAY + 5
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

print("delay %.1fs then record %.1fs" % (DELAY, SECS), flush=True)
time.sleep(DELAY)

th = threading.Thread(target=reader, daemon=True)
th.start()
time.sleep(0.2)

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
cap.set(cv2.CAP_PROP_EXPOSURE, -6)
cap.set(cv2.CAP_PROP_AUTO_WB, 0.0)
print("auto_exp", cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
      "exposure", cap.get(cv2.CAP_PROP_EXPOSURE),
      "gain", cap.get(cv2.CAP_PROP_GAIN), flush=True)
if not cap.isOpened():
    print("cam failed", flush=True)
    sys.exit(1)

frames = []
fts = []
t0 = time.time()
while time.time() - t0 < SECS:
    ok, f = cap.read()
    if not ok:
        continue
    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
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
        "fps": float(len(frames) / (fts[-1] - fts[0])) if len(fts) > 1 else None,
        "size": [320, 240]}
with open(BASE + NAME + "_meta.json", "w", encoding="utf-8") as fh:
    json.dump(meta, fh)

g = frames.astype(np.float32).mean(axis=3)
gm = g.mean(axis=(1, 2))
print("done frames", len(frames), "%.1fs" % (fts[-1] - fts[0]),
      "fps %.1f" % (len(frames) / (fts[-1] - fts[0])), flush=True)
print("global brightness mean %.1f std %.2f min %.1f max %.1f"
      % (gm.mean(), gm.std(), gm.min(), gm.max()), flush=True)
kinds = {}
for _, l in lines:
    k = l.split(",")[0] if l else ""
    kinds[k] = kinds.get(k, 0) + 1
print("serial kinds", kinds, flush=True)
