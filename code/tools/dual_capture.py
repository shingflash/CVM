# -*- coding: utf-8 -*-
"""Dual-camera capture: PC webcam JPEG frames + phone camera JPEG stream + board serial.
Usage: python dual_capture.py <secs> <tag> [delay_secs] [pc_camera_index]
Outputs under spark_phys/data/:
  dual_<tag>_pc/*.jpg, dual_<tag>_pc/pc_fts.npy, dual_<tag>_serial.txt
  dual_<tag>_phone/*.jpg + frames.jsonl
  dual_<tag>_meta.json
Phone opens http://localhost:8125/ (adb reverse tcp:8125 tcp:8125).
"""
import os
import sys
import time
import json
import threading
import subprocess
sys.path.append(r"D:\Python312\Lib\site-packages")
import numpy as np
import cv2
import serial

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data")
ADB = r"C:\Users\25713\data\workspaces\_FriendMessage_2571341282\tools\platform-tools\adb.exe"
ADB_TARGET = os.environ.get("DSH_ADB_TARGET", "192.168.137.237:5555")
sys.path.insert(0, os.path.join(BASE, "tools"))
from phone_cam_server import CamServer

SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
TAG = sys.argv[2] if len(sys.argv) > 2 else "dual_test"
DELAY = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
CAMIDX = int(sys.argv[4]) if len(sys.argv) > 4 else 0
PORT = 8125

pc_dir = os.path.join(DATA, "dual_%s_pc" % TAG)
ph_dir = os.path.join(DATA, "dual_%s_phone" % TAG)
os.makedirs(pc_dir, exist_ok=True)
os.makedirs(ph_dir, exist_ok=True)

srv = CamServer(ph_dir, PORT).start()
print("phone cam server: http://localhost:%d/ (adb reverse tcp:%d tcp:%d)" % (PORT, PORT, PORT), flush=True)
# try to set up adb reverse and open page automatically (wireless adb target preferred)
def adb(*args, timeout=8, quiet=True):
    try:
        r = subprocess.run([ADB, "-s", ADB_TARGET] + list(args), capture_output=True, text=True, timeout=timeout)
        if not quiet:
            print("adb", " ".join(args), "->", (r.stdout or r.stderr).strip()[:200], flush=True)
        return r
    except Exception as e:
        if not quiet:
            print("adb error:", e, flush=True)
        return None

out0 = subprocess.run([ADB, "devices"], capture_output=True, text=True, timeout=8).stdout
print("adb devices:", out0.strip().replace("\n", " | "), flush=True)
if ADB_TARGET not in out0:
    subprocess.run([ADB, "connect", ADB_TARGET], timeout=8, capture_output=True)
    time.sleep(1)
for attempt in range(10):
    try:
        r = subprocess.run([ADB, "devices"], capture_output=True, text=True, timeout=5)
        out = r.stdout.strip()
        target_line = [ln for ln in out.splitlines() if ln.startswith(ADB_TARGET) and "\tdevice" in ln]
        if target_line:
            adb("shell", "svc", "power", "stayon", "true", timeout=5)
            adb("shell", "input", "keyevent", "KEYCODE_WAKEUP", timeout=5)
            adb("shell", "wm", "dismiss-keyguard", timeout=5)
            adb("shell", "input", "swipe", "540", "2000", "540", "500", "200", timeout=5)
            adb("shell", "am", "force-stop", "com.microsoft.emmx", timeout=5)
            time.sleep(1.0)
            adb("reverse", "tcp:%d" % PORT, "tcp:%d" % PORT, timeout=5)
            adb("shell", "am", "start", "-a", "android.intent.action.VIEW",
                "-d", "http://localhost:%d/?tag=%s" % (PORT, TAG), timeout=8)
            print("requested phone browser open", flush=True)
            break
    except Exception as e:
        print("adb attempt %d failed: %s" % (attempt, e), flush=True)
    time.sleep(1.5)
else:
    print("adb device not ready; phone camera will likely be missing", flush=True)

lines = []
stop_evt = threading.Event()

def serial_reader():
    try:
        s = serial.Serial("COM4", 115200, timeout=0.05)
    except Exception as e:
        lines.append((time.time(), "ERR " + str(e)))
        return
    t_end = time.time() + SECS + DELAY + 5
    buf = b""
    while time.time() < t_end and not stop_evt.is_set():
        d = s.read(4096)
        if d:
            now = time.time()
            buf += d
            while b"\n" in buf:
                ln, buf = buf.split(b"\n", 1)
                lines.append((now, ln.decode("utf-8", "replace").strip()))
    s.close()

def open_pc_cam():
    c = cv2.VideoCapture(CAMIDX, cv2.CAP_MSMF)
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    c.set(cv2.CAP_PROP_FPS, 30)
    c.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
    c.set(cv2.CAP_PROP_EXPOSURE, -6)
    c.set(cv2.CAP_PROP_AUTO_WB, 0.0)
    return c
cap = open_pc_cam()
print("pc cam opened", cap.isOpened(), "auto_exp", cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
      "exposure", cap.get(cv2.CAP_PROP_EXPOSURE), flush=True)
if not cap.isOpened():
    print("PC camera failed", flush=True)
    sys.exit(1)

print("waiting for phone camera frames...", flush=True)
t_wait = time.time()
while time.time() - t_wait < 30 and srv.ctx.count < 3:
    time.sleep(0.5)
print("phone frames ready:", srv.ctx.count, "pages:", srv.ctx.pages, flush=True)
if srv.ctx.count < 3:
    print("ABORT: phone camera not streaming", flush=True)
    srv.stop()
    sys.exit(2)

th = threading.Thread(target=serial_reader, daemon=True)
th.start()
print("delay %.1fs then record %.1fs; phone camera should show RUNNING before moving" % (DELAY, SECS), flush=True)
time.sleep(DELAY)

pc_fts = []
pc_n = 0
t0 = time.time()
while time.time() - t0 < SECS:
    ok, f = cap.read()
    if not ok:
        time.sleep(0.005)
        if int((time.time() - t0) * 30) % 90 == 0:
            cap.release(); time.sleep(0.2); cap = open_pc_cam()
        continue
    now = time.time()
    cv2.imwrite(os.path.join(pc_dir, "f_%06d.jpg" % pc_n), f,
                [cv2.IMWRITE_JPEG_QUALITY, 86])
    pc_fts.append(now)
    pc_n += 1
    if pc_n % 150 == 0:
        print("t=%.1fs pc=%d phone=%d" % (now - t0, pc_n, srv.ctx.count), flush=True)
cap.release()
stop_evt.set()
th.join(timeout=3)
np.save(os.path.join(pc_dir, "pc_fts.npy"), np.array(pc_fts))
with open(os.path.join(DATA, "dual_%s_serial.txt" % TAG), "w", encoding="utf-8") as fh:
    for a, b in lines:
        fh.write("%.6f\t%s\n" % (a, b))
ph_n = srv.stop()
ph_ts = []
jp = os.path.join(ph_dir, "frames.jsonl")
if os.path.exists(jp):
    for ln in open(jp, encoding="utf-8"):
        try:
            ph_ts.append(float(json.loads(ln)["recv"]))
        except Exception:
            pass
meta = {"tag": TAG, "secs": SECS, "delay": DELAY, "pc_frames": pc_n, "phone_frames": ph_n,
        "pc_fps": float(pc_n / (pc_fts[-1] - pc_fts[0])) if len(pc_fts) > 1 else None,
        "pc_t0": float(pc_fts[0]) if pc_fts else None, "pc_t1": float(pc_fts[-1]) if pc_fts else None,
        "phone_t0": float(min(ph_ts)) if ph_ts else None, "phone_t1": float(max(ph_ts)) if ph_ts else None,
        "pc_cam_index": CAMIDX, "pc_exposure": float(cap.get(cv2.CAP_PROP_EXPOSURE)) if False else -6.0}
with open(os.path.join(DATA, "dual_%s_meta.json" % TAG), "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
print("done pc_frames", pc_n, "phone_frames", ph_n,
      "pc_dur %.1fs" % (pc_fts[-1] - pc_fts[0]) if len(pc_fts) > 1 else "", flush=True)
kinds = {}
for _, l in lines:
    k = l.split(",")[0] if l else ""
    kinds[k] = kinds.get(k, 0) + 1
print("serial kinds", kinds, flush=True)
