# -*- coding: utf-8 -*-
"""Analyze an M1a step-tracking run and write analysis.json + step_tracking.png."""
import argparse
import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--tol-frac", type=float, default=0.05)
    ap.add_argument("--tail-sec", type=float, default=4.0)
    args = ap.parse_args()
    d = args.dir
    rows = list(csv.DictReader(open(os.path.join(d, "control.csv"), encoding="utf-8")))
    events = json.load(open(os.path.join(d, "events.json"), encoding="utf-8"))
    t = np.array([float(r["host_time"]) for r in rows])
    y = np.array([float(r["roi_mean"]) for r in rows])
    ym = np.array([float(r["roi_median"]) for r in rows]) if "roi_median" in rows[0] else y
    pwm = np.array([float(r["pwm"]) for r in rows])
    target = np.array([float(r["target"]) for r in rows])
    out = []
    for e in events:
        if "step" not in e:
            continue
        tgt = float(e["target"])
        if tgt == 0:
            continue
        m = (t >= e["start_host_time"]) & (t < e["end_host_time"])
        if not m.any():
            continue
        ts = t[m] - e["start_host_time"]
        yy, ymm, pp = y[m], ym[m], pwm[m]
        dev = np.abs(ymm - tgt)
        tol = args.tol_frac * tgt
        # Settling: first sample after which the filtered signal stays inside tol.
        idx = len(ymm) - 1
        while idx >= 0 and dev[idx] <= tol:
            idx -= 1
        settle = float(ts[idx + 1]) if idx < len(ymm) - 1 else None
        mtail = ts >= max(0.0, ts[-1] - args.tail_sec)
        rec = {
            "target": tgt, "n": int(len(ymm)),
            "mean_raw": float(yy.mean()), "mean_median": float(ymm.mean()),
            "sd_median": float(ymm.std(ddof=1)),
            "min_median": float(ymm.min()), "max_median": float(ymm.max()),
            "settle_s": settle, "settle_tol_frac": args.tol_frac,
            "rmse_tail_median": float(np.sqrt(np.mean((ymm[mtail] - tgt) ** 2))),
            "rmse_tail_raw": float(np.sqrt(np.mean((yy[mtail] - tgt) ** 2))),
            "pwm_mean": float(pp.mean()), "pwm_min": int(pp.min()), "pwm_max": int(pp.max()),
            "max_abs_dev_median": float(dev.max()),
        }
        out.append(rec)
    with open(os.path.join(d, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    tt = t - t[0]
    ax[0].plot(tt, y, label="ROI raw", lw=0.8, alpha=0.6)
    ax[0].plot(tt, ym, label="ROI median", lw=1.2)
    ax[0].plot(tt, target, label="target", lw=1, ls="--")
    ax[0].set_ylabel("ROI gray")
    ax[0].legend()
    ax[0].grid(alpha=0.25)
    ax[1].plot(tt, pwm, label="PWM (0-255)")
    ax[1].set_ylabel("PWM")
    ax[1].set_xlabel("time since first frame (s)")
    ax[1].legend()
    ax[1].grid(alpha=0.25)
    ax[0].set_title("M1a step tracking")
    plt.tight_layout()
    plt.savefig(os.path.join(d, "step_tracking.png"), dpi=120)


if __name__ == "__main__":
    main()
