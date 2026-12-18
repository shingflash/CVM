# -*- coding: utf-8 -*-
"""Record phone-camera frames while the user moves the phone in front of a
checkerboard shown fullscreen on the PC monitor.  Used for phone intrinsics.

Usage: python phone_intrinsics_capture.py <tag> [secs] [settle] [adb_target]

The checkerboard on the PC is 13 x 7 squares (inner corners 12 x 6).
The phone camera page is served by phone_cam_server.py on port 8125.
"""
import os
import sys
import time
import json
import threading
import subprocess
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
ADB = r"C:\Users\25713\data\workspaces\_FriendMessage_2571341282\tools\platform-tools\adb.exe"
PORT = 8125
COLS, ROWS = 13, 7
sys.path.insert(0, os.path.join(BASE, "tools"))
from phone_cam_server import CamServer

TAG = sys.argv[1] if len(sys.argv) > 1 else time.strftime("phonecalib_%Y%m%d_%H%M%S")
SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 45.0
SETTLE = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
TARGET = sys.argv[4] if len(sys.argv) > 4 else "9CR9K23518005966"

out_dir = os.path.join(DATA, "phone_calib_%s" % TAG)
os.makedirs(out_dir, exist_ok=True)
srv = CamServer(out_dir, PORT).start()
print("phone cam server: http://localhost:%d/ out=%s" % (PORT, out_dir), flush=True)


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


out = subprocess.run([ADB, "devices"], capture_output=True, text=True, timeout=8).stdout
print("adb devices:", out.strip().replace("\n", " | "), flush=True)
ok_target = any(ln.startswith(TARGET) and "\tdevice" in ln for ln in out.splitlines())
if not ok_target:
    print("target device not attached: %s" % TARGET, flush=True)
    srv.stop()
    sys.exit(2)

adb("shell", "svc", "power", "stayon", "true", timeout=5)
adb("shell", "settings", "put", "system", "screen_off_timeout", "1800000", timeout=5)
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


class BoardWindow:
    def __init__(self, cols, rows):
        self.root = tk.Tk()
        self.root.title("Checkerboard 13x7")
        self.root.configure(bg="#808080")
        self.root.attributes("-fullscreen", True)
        self.root.attributes("-topmost", True)
        self.root.configure(cursor="none")
        self.canvas = tk.Canvas(self.root, highlightthickness=0, bg="#808080")
        self.canvas.pack(fill="both", expand=True)
        self.cols, self.rows = cols, rows
        self.root.after(50, self.draw)
        self.root.bind("<Escape>", lambda e: self.root.destroy())

    def draw(self):
        self.root.update_idletasks()
        W = self.canvas.winfo_width(); H = self.canvas.winfo_height()
        cell = int(min(W / self.cols, H / self.rows))
        bw, bh = cell * self.cols, cell * self.rows
        x0, y0 = (W - bw) // 2, (H - bh) // 2
        self.canvas.delete("all")
        self.canvas.create_rectangle(0, 0, W, H, fill="#808080", outline="")
        for r in range(self.rows):
            for c in range(self.cols):
                color = "#000" if (r + c) % 2 == 0 else "#fff"
                self.canvas.create_rectangle(x0 + c * cell, y0 + r * cell,
                                             x0 + (c + 1) * cell, y0 + (r + 1) * cell,
                                             fill=color, outline=color)


board = BoardWindow(COLS, ROWS)
times = {"t_board": None, "t_start": None, "t_end": None}


def start_record():
    times["t_board"] = time.time()
    beep_seq([(880, 180), (880, 180)])
    times["t_start"] = time.time()
    print("RECORD START", times["t_start"], flush=True)
    board.root.after(int(SECS * 1000), end_record)


def end_record():
    times["t_end"] = time.time()
    beep_seq([(660, 500)])
    print("RECORD END", times["t_end"], flush=True)
    board.root.after(400, board.root.destroy)


board.root.after(int(SETTLE * 1000), start_record)
try:
    board.root.mainloop()
except Exception as e:
    print("board window error:", e, flush=True)

ph_n = srv.stop()
meta = {
    "tag": TAG,
    "kind": "phone_intrinsics",
    "pattern_cols": COLS,
    "pattern_rows": ROWS,
    "pattern_inner": [COLS - 1, ROWS - 1],
    "target": TARGET,
    "secs": SECS,
    "settle": SETTLE,
    "phone_frames": ph_n,
    "frames_jsonl": os.path.join(out_dir, "frames.jsonl"),
    "t_board": times["t_board"],
    "t_start": times["t_start"],
    "t_end": times["t_end"],
    "instructions": "hold phone in front of PC checkerboard; move slowly through positions/tilts during RECORD",
}
with open(os.path.join(out_dir, "capture_meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print("saved meta", os.path.join(out_dir, "capture_meta.json"), "phone_frames", ph_n, flush=True)
