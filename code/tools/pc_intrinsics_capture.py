# -*- coding: utf-8 -*-
"""Show a 7x13 checkerboard fullscreen on the phone (via adb + local HTTP),
then record PC webcam frames while the user moves the phone in front of the
PC camera.  Used for PC camera intrinsics.

Usage: python pc_intrinsics_capture.py <tag> [secs] [settle] [adb_target] [camidx]
"""
import os
import sys
import time
import json
import threading
import subprocess
import functools
import http.server
import socketserver
import tkinter as tk

sys.path.append(r"D:\Python312\Lib\site-packages")
import numpy as np
import cv2

try:
    import winsound
except Exception:
    winsound = None

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data")
TOOLS = os.path.join(BASE, "tools")
ADB = r"C:\Users\25713\data\workspaces\_FriendMessage_2571341282\tools\platform-tools\adb.exe"
BOARD_PORT = 8131
COLS, ROWS = 7, 13

TAG = sys.argv[1] if len(sys.argv) > 1 else time.strftime("pccalib_%Y%m%d_%H%M%S")
SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 45.0
SETTLE = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
TARGET = sys.argv[4] if len(sys.argv) > 4 else "192.168.137.237:5555"
CAMIDX = int(sys.argv[5]) if len(sys.argv) > 5 else 0

out_dir = os.path.join(DATA, "pc_calib_%s" % TAG)
os.makedirs(out_dir, exist_ok=True)


def beep_seq(seq):
    if winsound is None:
        return
    def go():
        for freq, ms in seq:
            try:
                winsound.Beep(freq, ms)
                time.sleep(0.08)
            except Exception:
                pass
    threading.Thread(target=go, daemon=True).start()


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


# serve tools/screen_checkerboard.html to the phone
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=TOOLS)
class Srv(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
httpd = Srv(("0.0.0.0", BOARD_PORT), handler)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
print("board server on", BOARD_PORT, flush=True)

adb("shell", "svc", "power", "stayon", "true", timeout=5)
adb("shell", "settings", "put", "system", "screen_off_timeout", "1800000", timeout=5)
adb("shell", "input", "keyevent", "KEYCODE_WAKEUP", timeout=5)
adb("shell", "wm", "dismiss-keyguard", timeout=5)
adb("shell", "input", "swipe", "540", "2000", "540", "500", "200", timeout=5)
adb("shell", "am", "force-stop", "com.microsoft.emmx", timeout=5)
time.sleep(1.0)
adb("reverse", "tcp:%d" % BOARD_PORT, "tcp:%d" % BOARD_PORT, timeout=5)
# The URL contains '&': pass the whole command as one shell string so the
# Android shell does not split it.
cmd = ("am start -a android.intent.action.VIEW -d "
       "'http://localhost:%d/screen_checkerboard.html?cols=%d&rows=%d'" % (BOARD_PORT, COLS, ROWS))
adb("shell", cmd)
print("opened board on phone", cmd, flush=True)
time.sleep(6.0)
# enter fullscreen; the page's click handler requests fullscreen.
adb("shell", "input", "tap", "540", "1200", timeout=5)
time.sleep(4.0)
# save a screenshot of the phone display for the record
try:
    r = subprocess.run([ADB, "-s", TARGET, "exec-out", "screencap", "-p"], capture_output=True, timeout=15)
    open(os.path.join(out_dir, "phone_board.png"), "wb").write(r.stdout)
except Exception as e:
    print("screenshot failed:", e, flush=True)

cap = cv2.VideoCapture(CAMIDX, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
# auto exposure: setting a nonzero value switches the MSMF driver into auto
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
for _ in range(20):
    cap.read()
    time.sleep(0.04)
print("pc camera opened", cap.isOpened(), flush=True)
if not cap.isOpened():
    print("PC camera failed", flush=True)
    httpd.shutdown()
    sys.exit(4)

win = "PC camera checkerboard"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
cv2.resizeWindow(win, 1024, 768)
cv2.moveWindow(win, 240, 24)

# SETTLE seconds with live preview: user can put the phone in front of the camera
t_set = time.time()
while time.time() - t_set < SETTLE:
    ok, frame = cap.read()
    if not ok:
        continue
    prev = frame.copy()
    cv2.putText(prev, "GET READY", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.imshow(win, prev)
    cv2.waitKey(1)

beep_seq([(880, 180), (880, 180)])
t_start = time.time()
print("RECORD START", t_start, flush=True)
fts = []
n = 0
while time.time() - t_start < SECS:
    ok, frame = cap.read()
    if not ok:
        time.sleep(0.005)
        continue
    now = time.time()
    cv2.imwrite(os.path.join(out_dir, "f_%06d.jpg" % n), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    fts.append(now)
    n += 1
    prev = frame.copy()
    cv2.circle(prev, (28, 28), 10, (0, 0, 255), -1)
    cv2.putText(prev, "REC %.1fs" % (now - t_start), (48, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow(win, prev)
    cv2.waitKey(1)
t_end = time.time()
beep_seq([(660, 500)])
print("RECORD END", t_end, flush=True)
cap.release()
cv2.destroyAllWindows()
httpd.shutdown()
httpd.server_close()
np.save(os.path.join(out_dir, "pc_fts.npy"), np.array(fts))
meta = dict(tag=TAG, kind="pc_intrinsics", pattern_cols=COLS, pattern_rows=ROWS,
            pattern_inner=[COLS - 1, ROWS - 1], target=TARGET, secs=SECS, settle=SETTLE,
            pc_frames=n, pc_fps=(float(n / (fts[-1] - fts[0])) if len(fts) > 1 else None),
            t_start=t_start, t_end=t_end, frames_dir=out_dir)
with open(os.path.join(out_dir, "capture_meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print("saved", os.path.join(out_dir, "capture_meta.json"), "frames", n, flush=True)
