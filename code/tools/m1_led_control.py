# -*- coding: utf-8 -*-
"""M1a LED closed-loop controller (static feedforward + PI/PID) and tests."""
import argparse
import csv
import json
import os
import sys
import time
from collections import deque
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m1_led_common as mc

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"


def load_calib(tag, max_pwm=16):
    p = os.path.join(BASE, tag, "calibration.csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    xs, ys = [], []
    for r in rows:
        lvl = int(r["pwm"])
        if lvl <= max_pwm:  # calibrated monotonic low range used for normal targets
            xs.append(float(r["roi_mean"]))
            ys.append(lvl)
    order = np.argsort(xs)
    return np.array(xs)[order], np.array(ys)[order]


def inline_calibrate(cap, sr, levels, dwell=1.6, tail=1.0):
    rows = []
    for lvl in levels:
        t0 = time.time()
        vals = []
        while time.time() - t0 < dwell:
            ts, y, sat, frame, gray = mc.read_roi(cap)
            sr.send_level(lvl)
            if ts - t0 >= dwell - tail:
                vals.append(y)
        # Median over the tail rejects isolated camera/refresh transients.
        med = float(np.median(vals))
        rows.append((lvl, med, float(np.mean(vals)), float(np.std(vals)) if len(vals) > 1 else 0.0, len(vals)))
    return rows


def run_step(args):
    tag = args.tag or time.strftime("m1step_%Y%m%d_%H%M%S")
    out = mc.ensure_dir(os.path.join(BASE, tag))
    print("output", out, flush=True)
    sr = mc.SerialReader(os.path.join(out, "serial.txt"))
    sr.start()
    cap = mc.setup_camera()
    time.sleep(0.3)
    if args.inline_calib:
        levels = [v for v in (0, 4, 8, 12, 16, 20, 24, 32) if v <= args.ff_max_pwm]
        cal_rows = inline_calibrate(cap, sr, levels)
        sr.send_level(0)
        time.sleep(0.2)
        xs = np.array([r[2] for r in cal_rows])  # mean for the feedforward lookup
        ys = np.array([r[0] for r in cal_rows])
        order = np.argsort(xs)
        y_lut, pwm_lut = xs[order], ys[order]
        with open(os.path.join(out, "calibration_inline.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pwm", "roi_median", "roi_mean", "roi_std", "n"])
            w.writerows(cal_rows)
        print("inline calibration:", [(r[0], round(r[1], 1), round(r[2], 1)) for r in cal_rows], flush=True)
    else:
        y_lut, pwm_lut = load_calib(args.calib, args.ff_max_pwm)
    sr.send_level(0)

    # filter / controller state
    y_f = None
    y_prev = None
    integral = 0.0
    last_t = None
    last_apply = 0.0
    last_target = None
    applied_pwm = 0
    y_hist = deque(maxlen=args.median)
    rows = []
    events = []

    def read_and_control(target, step_id):
        nonlocal y_f, y_prev, integral, last_t, last_apply, last_target, applied_pwm
        ok, frame = cap.read()
        if not ok:
            return
        ts = time.time()
        gray = mc.cv2.cvtColor(frame, mc.cv2.COLOR_BGR2GRAY)
        x0, y0, x1, y1 = mc.ROI
        roi = gray[y0:y1, x0:x1]
        y = float(roi.mean())
        sat = float((roi >= 250).mean())
        y_hist.append(y)
        y_ctrl = float(np.median(y_hist)) if len(y_hist) == args.median else y
        if target != last_target:
            integral = 0.0
        if y_f is None:
            y_f = y_ctrl
        else:
            y_f = args.alpha * y_ctrl + (1 - args.alpha) * y_f
        dt = 1.0 / 30.0 if last_t is None else max(0.005, min(0.2, ts - last_t))
        last_t = ts
        e = target - y_f
        ff = float(np.interp(target, y_lut, pwm_lut))
        d_term = 0.0 if y_prev is None else -args.kd * (y_f - y_prev) / dt
        u = ff + args.kp * e + args.ki * integral + d_term
        u = max(0.0, min(255.0, u))
        # anti-windup
        if (u >= 255.0 and e > 0) or (u <= 0.0 and e < 0):
            pass
        else:
            integral += e * dt
            integral = max(-100.0, min(100.0, integral))
        pwm_desired = int(round(max(0.0, min(255.0, u))))
        force = (last_target is None) or (target != last_target)
        can_apply = force or (ts - last_apply >= args.apply_period)
        if can_apply and (force or abs(pwm_desired - applied_pwm) >= args.deadband):
            applied_pwm = pwm_desired
            last_apply = ts
        last_target = target
        pwm = int(applied_pwm)
        sr.send_level(pwm)
        echo = sr.latest_echo()
        y_prev = y_f
        rows.append({
            "host_time": ts, "frame_target": target, "roi_mean": y, "roi_filt": y_f,
            "roi_median": y_ctrl,
            "target": target, "pwm": pwm, "pwm_desired": pwm_desired, "ff": ff, "p_term": args.kp * e,
            "i_term": args.ki * integral, "d_term": d_term, "roi_sat_frac": sat,
            "echo_board_ms": echo[1] if echo else None,
            "echo_host_time": echo[0] if echo else None, "step": step_id,
        })

    # short off baseline
    t0 = time.time()
    while time.time() - t0 < 2.0:
        read_and_control(0.0, "off")
    print("baseline done", flush=True)

    def hold_for(target, duration, step_id):
        t_start = time.time()
        t_end = t_start + duration
        while time.time() < t_end:
            read_and_control(target, step_id)
        return t_start, time.time()

    if args.mode == "disturb":
        target = float(args.target)
        targets = [(target, args.cover)]
        t_start, t_end = hold_for(target, args.pre, "disturb_pre")
        events.append({"type": "target_start", "target": target, "start_host_time": t_start,
                       "end_host_time": t_end})
        print("READY: cover the LED strip for %.1f s when you hear the beep" % args.cover, flush=True)
        # Signal and record the hand-cover window.  Keep the control loop running
        # throughout; the on-screen countdown / beeps are the only prompts.
        try:
            import winsound
            winsound.Beep(1000, 250)
        except Exception:
            print("\a", end="", flush=True)
        cover_start = time.time()
        print("COVER NOW (%.1f s)" % args.cover, flush=True)
        hold_for(target, args.cover, "disturb_cover")
        cover_end = time.time()
        try:
            import winsound
            winsound.Beep(1400, 250)
        except Exception:
            print("\a", end="", flush=True)
        print("RELEASE NOW", flush=True)
        _, post_end = hold_for(target, args.post, "disturb_post")
        events.append({"type": "cover", "start_host_time": cover_start, "end_host_time": cover_end,
                       "duration_s": cover_end - cover_start, "target": target})
        events.append({"type": "target_end", "target": target, "end_host_time": post_end})
    else:
        targets = [(float(x), args.step_sec) for x in args.targets.split(",")]
        for k, (target, dur) in enumerate(targets):
            t_start, t_end = hold_for(target, dur, k)
            events.append({"step": k, "target": target, "start_host_time": t_start,
                           "end_host_time": t_end})
            print("target", target, "done", flush=True)
    # off at end
    t0 = time.time()
    while time.time() - t0 < 0.5:
        read_and_control(0.0, "off_end")
    sr.send_level(0)
    time.sleep(0.1)
    sr.stop()
    mc.release_camera(cap)

    keys = list(rows[0].keys()) if rows else []
    with open(os.path.join(out, "control.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, "events.json"), "w", encoding="utf-8") as f:
        json.dump(events, f, ensure_ascii=False, indent=1)
    meta = {
        "tag": tag, "mode": "disturbance" if args.mode == "disturb" else "step_tracking",
        "port": mc.PORT, "baud": mc.BAUD,
        "camera_index": mc.CAM_INDEX, "width": mc.CAM_W, "height": mc.CAM_H,
        "exposure_set": mc.CAM_EXPOSURE, "gain_set": mc.CAM_GAIN,
        "uvc": mc.uvc_info(),
        "roi_xyxy": mc.ROI,
        "calibration_mode": "inline" if args.inline_calib else "external",
        "calibration": "calibration_inline.csv" if args.inline_calib else args.calib,
        "targets": targets, "step_sec": args.step_sec,
        "ff_max_pwm": args.ff_max_pwm,
        "controller": {"type": "feedforward + PI/PID", "kp": args.kp, "ki": args.ki,
                       "kd": args.kd, "alpha": args.alpha,
                       "apply_period": args.apply_period, "deadband": args.deadband,
                       "median": args.median},
        "rows": len(rows), "fps_est": len(rows) / (rows[-1]["host_time"] - rows[0]["host_time"]) if len(rows) > 1 else None,
        "p_echoes": len(sr.p_echoes), "wdog": len(sr.wdog),
    }
    if args.mode == "disturb":
        meta["disturbance"] = {"target": args.target, "pre_s": args.pre,
                               "cover_s": args.cover, "post_s": args.post}
    mc.save_meta(os.path.join(out, "meta.json"), meta)
    print("saved", out, "rows", len(rows), "fps", meta["fps_est"], "P echoes", len(sr.p_echoes), "wdog", len(sr.wdog), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="step")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--calib", default="m1cal_1218_2140")
    ap.add_argument("--targets", default="30,60,90,60,30")
    ap.add_argument("--step-sec", type=float, default=8.0)
    ap.add_argument("--kp", type=float, default=0.18)
    ap.add_argument("--ki", type=float, default=0.20)
    ap.add_argument("--kd", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--apply-period", type=float, default=0.1)
    ap.add_argument("--deadband", type=int, default=1)
    ap.add_argument("--median", type=int, default=5)
    ap.add_argument("--inline-calib", action="store_true")
    ap.add_argument("--target", type=float, default=110.0)
    ap.add_argument("--pre", type=float, default=5.0)
    ap.add_argument("--cover", type=float, default=3.0)
    ap.add_argument("--post", type=float, default=5.0)
    ap.add_argument("--ff-max-pwm", type=int, default=16)
    args = ap.parse_args()
    if args.mode in ("step", "disturb"):
        run_step(args)
    else:
        raise SystemExit("unsupported mode: " + args.mode)


if __name__ == "__main__":
    main()
