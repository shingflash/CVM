# -*- coding: utf-8 -*-
"""M1a latency and watchdog checks for the v7 LED command firmware."""
import argparse
import csv
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m1_led_common as mc

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"


def write_rows(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_latency(args):
    out = mc.ensure_dir(os.path.join(BASE, args.tag))
    print("output", out, flush=True)
    sr = mc.SerialReader(os.path.join(out, "serial.txt"))
    sr.start()
    cap = mc.setup_camera()
    time.sleep(0.3)
    level_on = args.level
    # off 1.0 s, then five on/off pairs; all commands at camera/loop rate.
    schedule = [0.0, level_on, 0.0, level_on, 0.0, level_on, 0.0, level_on, 0.0, level_on, 0.0, 0.0]
    phases = []
    # Build explicit (level,duration) phases.
    phases.append((0.0, args.lead))
    for _ in range(args.cycles):
        phases.append((level_on, args.hold))
        phases.append((0.0, args.hold))
    phases.append((0.0, 0.3))

    rows, transitions = [], []
    current_level = None
    phase_idx = 0
    phase_start = time.time()
    t_end = phase_start + sum(d for _, d in phases) + 0.5
    while phase_idx < len(phases) and time.time() < t_end:
        elapsed = time.time() - phase_start
        if elapsed >= phases[phase_idx][1]:
            phase_idx += 1
            phase_start = time.time()
            continue
        desired = phases[phase_idx][0]
        ts, y, sat, frame, gray = mc.read_roi(cap)
        if current_level is None or desired != current_level:
            sr.send_level(desired)
            send_ts = time.time()
            current_level = desired
            transitions.append({"host_time": send_ts, "level": desired, "phase": phase_idx,
                                "frame_time": ts})
        else:
            sr.send_level(desired)
        rows.append({"host_time": ts, "roi_mean": y, "roi_sat_frac": sat,
                     "level": current_level, "phase": phase_idx})
    # final off
    sr.send_level(0)
    time.sleep(0.15)
    sr.stop()
    mc.release_camera(cap)
    write_rows(os.path.join(out, "control.csv"), rows)
    write_rows(os.path.join(out, "transitions.csv"), transitions)
    meta = {
        "tag": args.tag, "mode": "latency", "port": mc.PORT, "baud": mc.BAUD,
        "exposure_set": mc.CAM_EXPOSURE, "gain_set": mc.CAM_GAIN,
        "uvc": mc.uvc_info(),
        "roi_xyxy": mc.ROI, "level_on": level_on, "cycles": args.cycles,
        "lead_s": args.lead, "hold_s": args.hold,
        "rows": len(rows), "fps_est": len(rows) / (rows[-1]["host_time"] - rows[0]["host_time"]) if len(rows) > 1 else None,
        "p_echoes": len(sr.p_echoes), "wdog": len(sr.wdog),
    }
    mc.save_meta(os.path.join(out, "meta.json"), meta)
    print("saved", out, "rows", len(rows), "transitions", len(transitions), "P echoes", len(sr.p_echoes), "wdog", len(sr.wdog), flush=True)


def run_watchdog(args):
    out = mc.ensure_dir(os.path.join(BASE, args.tag))
    print("output", out, flush=True)
    sr = mc.SerialReader(os.path.join(out, "serial.txt"))
    sr.start()
    cap = mc.setup_camera()
    time.sleep(0.3)
    level_on = args.level
    rows = []
    # Stage 1: on, sending at loop rate.
    t0 = time.time()
    while time.time() - t0 < args.on_hold:
        ts, y, sat, frame, gray = mc.read_roi(cap)
        sr.send_level(level_on)
        rows.append({"host_time": ts, "roi_mean": y, "roi_sat_frac": sat, "stage": "on_sending", "sending": 1})
    stop_send_time = time.time()
    # Stage 2: no P commands at all. Camera keeps running.
    t0 = time.time()
    while time.time() - t0 < args.silence:
        ts, y, sat, frame, gray = mc.read_roi(cap)
        rows.append({"host_time": ts, "roi_mean": y, "roi_sat_frac": sat, "stage": "silence", "sending": 0})
    resume_time = time.time()
    # Stage 3: resume sending on level.
    t0 = time.time()
    while time.time() - t0 < args.recover:
        ts, y, sat, frame, gray = mc.read_roi(cap)
        sr.send_level(level_on)
        rows.append({"host_time": ts, "roi_mean": y, "roi_sat_frac": sat, "stage": "on_resume", "sending": 1})
    # Stage 4: off.
    t0 = time.time()
    while time.time() - t0 < 0.5:
        ts, y, sat, frame, gray = mc.read_roi(cap)
        sr.send_level(0)
        rows.append({"host_time": ts, "roi_mean": y, "roi_sat_frac": sat, "stage": "off", "sending": 1})
    sr.send_level(0)
    time.sleep(0.15)
    sr.stop()
    mc.release_camera(cap)
    write_rows(os.path.join(out, "control.csv"), rows)
    meta = {
        "tag": args.tag, "mode": "watchdog", "port": mc.PORT, "baud": mc.BAUD,
        "exposure_set": mc.CAM_EXPOSURE, "gain_set": mc.CAM_GAIN,
        "uvc": mc.uvc_info(),
        "roi_xyxy": mc.ROI, "level_on": level_on,
        "on_hold_s": args.on_hold, "silence_s": args.silence,
        "stop_send_host_time": stop_send_time, "resume_host_time": resume_time,
        "rows": len(rows), "p_echoes": len(sr.p_echoes), "wdog": len(sr.wdog),
    }
    mc.save_meta(os.path.join(out, "meta.json"), meta)
    print("saved", out, "rows", len(rows), "P echoes", len(sr.p_echoes), "wdog", len(sr.wdog), "stop", stop_send_time, "resume", resume_time, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["latency", "watchdog"])
    ap.add_argument("--tag", default="m1io_" + time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--level", type=int, default=64)
    ap.add_argument("--lead", type=float, default=1.2)
    ap.add_argument("--hold", type=float, default=0.9)
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--on-hold", type=float, default=1.2)
    ap.add_argument("--silence", type=float, default=1.8)
    ap.add_argument("--recover", type=float, default=1.0)
    args = ap.parse_args()
    if args.mode == "latency":
        run_latency(args)
    else:
        run_watchdog(args)


if __name__ == "__main__":
    main()
