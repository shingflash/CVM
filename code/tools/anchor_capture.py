# -*- coding: utf-8 -*-
"""Short dual-camera capture for a static scale-anchor object (no board serial).

Usage: python anchor_capture.py <tag> [secs] [delay] [pc_camera_index] [adb_target]

Outputs under spark_phys/data/:
  dual_<tag>_pc/f_*.jpg, pc_fts.npy
  dual_<tag>_phone/f_*.jpg, frames.jsonl
  dual_<tag>_meta.json

PC camera uses its default (auto) exposure; the phone stream uses phone_cam_server.py.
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

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data")
ADB = r"C:\Users\25713\data\workspaces\_FriendMessage_2571341282\tools\platform-tools\adb.exe"
PORT = 8125
sys.path.insert(0, os.path.join(BASE, "tools"))
from phone_cam_server import CamServer

TAG = sys.argv[1] if len(sys.argv) > 1 else time.strftime("anchor_%Y%m%d_%H%M%S")
SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
DELAY = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
CAMIDX = int(sys.argv[4]) if len(sys.argv) > 4 else 0
TARGET = sys.argv[5] if len(sys.argv) > 5 else "9CR9K23518005966"

pc_dir = os.path.join(DATA, "dual_%s_pc" % TAG)
ph_dir = os.path.join(DATA, "dual_%s_phone" % TAG)
os.makedirs(pc_dir, exist_ok=True)
os.makedirs(ph_dir, exist_ok=True)

srv = CamServer(ph_dir, PORT).start()
print("phone cam server: http://localhost:%d/ (adb reverse tcp:%d tcp:%d)" % (PORT, PORT, PORT), flush=True)


def adb(*args, timeout=8, quiet=True):
    try:
        r = subprocess.run([ADB, "-s", TARGET] + list(args), capture_output=True, text=True, timeout=timeout)
        if not quiet:
            print("adb", " ".join(args), "->", ((r.stdout or "") + (r.stderr or "")).strip()[:200], flush=True)
        return r
    except Exception as e:
        if not quiet:
            print("adb error:", e, flush=True)
        return None


out = subprocess.run([ADB, "devices"], capture_output=True, text=True, timeout=8).stdout
print("adb devices:", out.strip().replace("\n", " | "), flush=True)
ok_target = any(ln.startswith(TARGET) and "\tdevice" in ln for ln in out.splitlines())
if not ok_target:
    print("target device not attached: %s" % TARGET, flush=True)
    srv.stop()
    sys.exit(2)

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

print("waiting for phone camera frames...", flush=True)
t_wait = time.time()
while time.time() - t_wait < 30 and srv.ctx.count < 5:
    if int(time.time() - t_wait) % 5 == 0:
        print("  phone frames=%d pages=%d" % (srv.ctx.count, srv.ctx.pages), flush=True)
    time.sleep(0.5)
print("phone frames ready:", srv.ctx.count, "pages:", srv.ctx.pages, flush=True)
if srv.ctx.count < 5:
    print("ABORT: phone camera not streaming", flush=True)
    srv.stop()
    sys.exit(3)

# PC camera: manual exposure -4.0 for the anchor capture. The tracking capture used
# -6.0 (dark, for LEDs); -4.0 gives a usable room exposure for the ruler (~mean 140).
cap = cv2.VideoCapture(CAMIDX, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
cap.set(cv2.CAP_PROP_EXPOSURE, -4.0)
for _ in range(10):
    cap.read()
    time.sleep(0.05)
_ok, _f = cap.read()
_mean = float(_f.mean()) if _ok else float("nan")
print("pc cam opened", cap.isOpened(), "auto_exp", cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
      "exposure", cap.get(cv2.CAP_PROP_EXPOSURE), "warmup_mean", round(_mean, 1), flush=True)
if not cap.isOpened():
    print("PC camera failed", flush=True)
    srv.stop()
    sys.exit(4)

print("delay %.1fs then record %.1fs" % (DELAY, SECS), flush=True)
time.sleep(DELAY)

pc_fts = []
pc_n = 0
t0 = time.time()
while time.time() - t0 < SECS:
    ok, frame = cap.read()
    if not ok:
        time.sleep(0.005)
        continue
    now = time.time()
    cv2.imwrite(os.path.join(pc_dir, "f_%06d.jpg" % pc_n), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    pc_fts.append(now)
    pc_n += 1
    if pc_n % 60 == 0:
        print("t=%.1fs pc=%d phone=%d" % (now - t0, pc_n, srv.ctx.count), flush=True)
cap.release()
np.save(os.path.join(pc_dir, "pc_fts.npy"), np.array(pc_fts))
ph_n = srv.stop()
ph_ts = []
jp = os.path.join(ph_dir, "frames.jsonl")
if os.path.exists(jp):
    for ln in open(jp, encoding="utf-8"):
        try:
            ph_ts.append(float(json.loads(ln)["recv"]))
        except Exception:
            pass
meta = {
    "tag": TAG,
    "secs": SECS,
    "delay": DELAY,
    "pc_frames": pc_n,
    "phone_frames": ph_n,
    "pc_fps": float(pc_n / (pc_fts[-1] - pc_fts[0])) if len(pc_fts) > 1 else None,
    "pc_t0": float(pc_fts[0]) if pc_fts else None,
    "pc_t1": float(pc_fts[-1]) if pc_fts else None,
    "phone_t0": float(min(ph_ts)) if ph_ts else None,
    "phone_t1": float(max(ph_ts)) if ph_ts else None,
    "pc_cam_index": CAMIDX,
    "mode": "anchor_manual_exposure_-4",
    "adb_target": TARGET,
}
with open(os.path.join(DATA, "dual_%s_meta.json" % TAG), "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
print("done pc_frames", pc_n, "phone_frames", ph_n, "meta", os.path.join(DATA, "dual_%s_meta.json" % TAG), flush=True)
