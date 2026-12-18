# -*- coding: utf-8 -*-
"""Temperature/humidity pilot capture with on-screen action cues.

Firmware expected: sensor-only (LEDs off), stream I,L,T,R.
Runs a fixed ~9 min protocol: baseline, then 3 repeats of
dry hand / hand cup / blow / wet hand, each followed by recovery.
Saves sensors.csv, events.json, meta.json under spark_phys/data/th_pilot_<tag>/.
"""
import os
import sys
import time
import math
import json
import datetime
import threading

import serial
import tkinter as tk

try:
    import winsound
except Exception:
    winsound = None

PORT = "COM4"
BAUD = 115200
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data")
TAG = sys.argv[1] if len(sys.argv) > 1 else datetime.datetime.now().strftime("thpilot_%Y%m%d_%H%M%S")
OUT = os.path.join(DATA, TAG)
os.makedirs(OUT, exist_ok=True)
CSV_PATH = os.path.join(OUT, "sensors.csv")
EVENTS_PATH = os.path.join(OUT, "events.json")
META_PATH = os.path.join(OUT, "meta.json")

PHASES = []
PHASES.append(dict(id="prep", kind="prep", label="准备（20s 后开始）", secs=20,
                   hint="流程：基线30s → 3轮〔干手15/恢复20，手罩15/恢复25，吹气6/恢复45（去水龙头准备湿手），湿手15/恢复40〕\n"
                        "高音短响×2=开始动作；低音长响×1=动作结束。手别碰板子、别滴水。"))
PHASES.append(dict(id="baseline", kind="rest", label="基线（不动）", secs=30,
                   hint="手离开板子，保持不动"))
for r in (1, 2, 3):
    PHASES += [
        dict(id="dry_%d" % r, kind="action", label="第 %d 次：干手靠近" % r, secs=15,
             hint="手掌悬在 AHT20 上方 5–10 cm，别碰板子"),
        dict(id="rec_dry_%d" % r, kind="rest", label="撤走手，恢复", secs=20, hint="手远离板子"),
        dict(id="cup_%d" % r, kind="action", label="第 %d 次：手罩住传感器" % r, secs=15,
             hint="手在传感器上方弯成罩子，3–5 cm，别碰板子"),
        dict(id="rec_cup_%d" % r, kind="rest", label="撤走手，恢复", secs=25, hint="手远离板子"),
        dict(id="blow_%d" % r, kind="action", label="第 %d 次：对着传感器吹气" % r, secs=6,
             hint="嘴距 5–10 cm，轻吹，不要溅到板子"),
        dict(id="rec_blow_%d" % r, kind="rest", label="恢复；去水龙头准备湿手", secs=45,
             hint="手远离；可去水龙头冲湿双手，甩掉滴水后回来；板旁有水/湿巾也行"),
        dict(id="wet_%d" % r, kind="action", label="第 %d 次：湿手靠近" % r, secs=15,
             hint="湿手悬在 AHT20 上方 5–10 cm，别滴水、别碰板子"),
        dict(id="rec_wet_%d" % r, kind="rest", label="撤走手，擦干/恢复", secs=40,
             hint="手远离板子并擦干；准备下一次"),
    ]
TOTAL = sum(p["secs"] for p in PHASES)
print("protocol phases", len(PHASES), "total %.1f s" % TOTAL, flush=True)


def beep_async(seq):
    if winsound is None:
        return
    def go():
        for freq, ms in seq:
            try:
                winsound.Beep(int(freq), int(ms))
                time.sleep(0.08)
            except Exception:
                pass
    threading.Thread(target=go, daemon=True).start()


def show_warning(text):
    try:
        r = tk.Tk()
        r.attributes("-fullscreen", True)
        r.attributes("-topmost", True)
        r.configure(bg="#300000")
        tk.Label(r, text=text, fg="#ffffff", bg="#300000", font=("Microsoft YaHei", 34, "bold"),
                 wraplength=1350, justify="center").pack(expand=True)
        r.after(9000, r.destroy)
        r.mainloop()
    except Exception:
        print(text, flush=True)


# ---------- preflight: board must be fixed and sensor-side up ----------
ser_probe = serial.Serial(PORT, BAUD, timeout=0.2)
t0 = time.time()
while time.time() - t0 < 1.2:
    ser_probe.read(8192)
ser_probe.reset_input_buffer()
t0 = time.time()
azs = []; axs = []; ays = []
buf = b""
while time.time() - t0 < 2.5:
    buf += ser_probe.read(8192)
ser_probe.close()
for line in buf.splitlines():
    try:
        s = line.decode("utf-8", "replace").strip()
        if s.startswith("I,"):
            v = s.split(",")
            axs.append(int(v[2])); ays.append(int(v[3])); azs.append(int(v[4]))
    except Exception:
        pass
if azs:
    maz = sum(azs) / len(azs); max_xy = max(math.hypot(axs[i], ays[i]) for i in range(len(azs)))
    print("preflight IMU mean az=%.1f, max sqrt(ax^2+ay^2)=%.1f, n=%d" % (maz, max_xy, len(azs)), flush=True)
    if maz < 12000 or max_xy > 9000:
        show_warning("板子方向/固定不对：IMU az≈%.0f，水平加速度≈%.0f。\n请把 Spark 正面朝上固定、传感器不被遮挡后再运行。" % (maz, max_xy))
        raise SystemExit(3)
else:
    show_warning("COM4 没有 IMU 数据，请检查板子/串口后再运行。")
    raise SystemExit(4)

# ---------- open output and serial reader ----------
csv_f = open(CSV_PATH, "w", encoding="utf-8", newline="")
csv_f.write("#TEMP_HUMIDITY_PILOT tag=%s start_host=%s\n" % (TAG, datetime.datetime.now().isoformat(timespec="seconds")))
csv_f.write("#SCHEDULE " + json.dumps([{k: p[k] for k in ("id", "kind", "secs")} for p in PHASES], ensure_ascii=False) + "\n")
csv_f.write("#FMT I,ms,ax,ay,az,gx,gy,gz\n#FMT L,ms,lux_x100,ps\n#FMT T,ms,tempC_x100,humi_x100\n#FMT R,ms,raw,range\n")
csv_f.flush()

stop_evt = threading.Event()
last = {"ms": None, "kind": None, "host": None}
lock = threading.Lock()


def serial_reader():
    s = serial.Serial(PORT, BAUD, timeout=0.2)
    t = time.time()
    while time.time() - t < 0.8:
        s.read(8192)
    s.reset_input_buffer()
    last_flush = time.time()
    while not stop_evt.is_set():
        raw = s.readline()
        if not raw:
            continue
        now = time.time()
        text = raw.decode("utf-8", "replace").strip()
        if not text:
            continue
        csv_f.write(text + "\n")
        if text[0] in "ILTR":
            parts = text.split(",")
            try:
                ms = int(parts[1])
                with lock:
                    last["ms"] = ms; last["kind"] = text[0]; last["host"] = now
            except Exception:
                pass
        if now - last_flush > 1.0:
            csv_f.flush(); last_flush = now
    s.close()
    csv_f.flush()


reader = threading.Thread(target=serial_reader, daemon=True)
reader.start()
time.sleep(0.5)

# ---------- GUI cues ----------
root = tk.Tk()
root.attributes("-fullscreen", True)
root.attributes("-topmost", True)
root.configure(bg="#111111")
root_title = tk.Label(root, text="温湿 pilot · LED 全灭 · 记录中", fg="#dddddd", bg="#111111",
                      font=("Microsoft YaHei", 18))
root_title.pack(pady=(36, 10))
phase_label = tk.Label(root, text="", fg="#ffffff", bg="#111111",
                       font=("Microsoft YaHei", 38, "bold"), wraplength=1350, justify="center")
phase_label.pack(expand=False, pady=(40, 20))
count_label = tk.Label(root, text="", fg="#ffd25a", bg="#111111",
                       font=("Microsoft YaHei", 96, "bold"))
count_label.pack(pady=10)
hint_label = tk.Label(root, text="", fg="#f0f0f0", bg="#111111",
                      font=("Microsoft YaHei", 26), wraplength=1350, justify="center")
hint_label.pack(expand=True, pady=20)
footer = tk.Label(root, text="高音短响×2 = 开始动作    低音长响×1 = 动作结束、手撤走", fg="#aaaaaa", bg="#111111",
                  font=("Microsoft YaHei", 16))
footer.pack(side="bottom", pady=28)

events = []
start_mono = time.time()
root.after(600, lambda: run_phase(0))


def board_snapshot():
    with lock:
        return {"board_ms": last["ms"], "kind": last["kind"], "line_host_time": last["host"]}


def set_colors(kind):
    if kind == "action":
        bg = "#3a1200"; phase_label.configure(fg="#ffb35a")
    elif kind == "rest":
        bg = "#001d2e"; phase_label.configure(fg="#a6d8ff")
    else:
        bg = "#111111"; phase_label.configure(fg="#ffffff")
    root.configure(bg=bg)
    for w in (root_title, count_label, hint_label, footer):
        w.configure(bg=bg)
    if kind == "rest":
        hint_label.configure(fg="#d8e8ff")
    else:
        hint_label.configure(fg="#f0f0f0")


def run_phase(i):
    if i >= len(PHASES):
        end_capture()
        return
    p = PHASES[i]
    set_colors(p["kind"])
    phase_label.configure(text=p["label"])
    hint_label.configure(text=p["hint"])
    snap = board_snapshot()
    ev = {"index": i, "id": p["id"], "kind": p["kind"], "label": p["label"], "hint": p["hint"],
          "planned_secs": p["secs"], "start_host_time": time.time(),
          "start_board_ms": snap["board_ms"], "start_line_kind": snap["kind"],
          "start_line_host_time": snap["line_host_time"]}
    events.append(ev)
    if p["kind"] == "action":
        beep_async([(1400, 110), (1400, 110)])
    else:
        prev = PHASES[i - 1] if i > 0 else None
        if prev and prev["kind"] == "action":
            beep_async([(520, 500)])
    t_phase = time.time()

    def tick():
        rem = p["secs"] - (time.time() - t_phase)
        if rem <= 0:
            snap2 = board_snapshot()
            ev["end_host_time"] = time.time()
            ev["end_board_ms"] = snap2["board_ms"]
            ev["end_line_kind"] = snap2["kind"]
            run_phase(i + 1)
            return
        count_label.configure(text=str(int(math.ceil(rem))))
        root.after(100, tick)

    tick()


def end_capture():
    try:
        snap = board_snapshot()
        events.append({"index": len(PHASES), "id": "end", "kind": "end", "label": "采集结束",
                       "start_host_time": time.time(), "start_board_ms": snap["board_ms"]})
        phase_label.configure(text="采集结束")
        hint_label.configure(text="可以离开；数据已保存")
        count_label.configure(text="✓")
        for w in (root_title, phase_label, count_label, hint_label, footer):
            w.configure(bg="#111111")
        root.configure(bg="#111111")
        beep_async([(900, 100), (900, 100), (900, 100)])
    except Exception as e:
        print("end display error", e, flush=True)
    root.after(1500, root.destroy)


def cleanup():
    stop_evt.set()
    try:
        reader.join(timeout=3)
    except Exception:
        pass
    try:
        csv_f.close()
    except Exception:
        pass
    meta = dict(tag=TAG, kind="temp_humidity_pilot", firmware="v6 LED-off sensors-only",
                port=PORT, baud=BAUD, protocol=PHASES, total_planned_secs=TOTAL,
                start_host_time=events[0]["start_host_time"] if events else None,
                end_host_time=events[-1].get("start_host_time") if events else None,
                csv=CSV_PATH, events=EVENTS_PATH)
    try:
        json.dump(events, open(EVENTS_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump(meta, open(META_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    except Exception as e:
        print("save error", e, flush=True)


try:
    root.mainloop()
finally:
    cleanup()
    print("saved", OUT, flush=True)
