# -*- coding: utf-8 -*-
"""Analyze M1a latency and watchdog logs and write analysis.json + PNGs."""
import argparse
import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def read_serial(path):
    out = []
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t", 1)
        if len(parts) == 2:
            out.append((float(parts[0]), parts[1]))
    return out


def analyze_latency(d):
    rows = read_csv(os.path.join(d, "control.csv"))
    trans = read_csv(os.path.join(d, "transitions.csv"))
    serial = read_serial(os.path.join(d, "serial.txt"))
    t = np.array([float(r["host_time"]) for r in rows])
    y = np.array([float(r["roi_mean"]) for r in rows])
    phase = np.array([int(float(r["phase"])) for r in rows])
    by_phase = {}
    for i in range(len(t)):
        by_phase.setdefault(int(phase[i]), []).append(y[i])
    means = {k: float(np.mean(v)) for k, v in sorted(by_phase.items())}
    on_mean = float(np.mean([means[k] for k in sorted(means) if k % 2 == 1]))
    off_mean = float(np.mean([means[k] for k in sorted(means) if k % 2 == 0]))
    # Exclude the initial "0" transition at process start.
    trans = trans[1:]
    thresholds = {"on": off_mean + 0.25 * (on_mean - off_mean),
                  "off": on_mean - 0.25 * (on_mean - off_mean)}
    resp = []
    echoes = []
    p_echo = [(ts, line) for ts, line in serial if line.startswith("P,")]
    for tr in trans:
        ts = float(tr["host_time"])
        lvl = int(float(tr["level"]))
        if lvl > 0:
            hit = np.where((t >= ts) & (y >= thresholds["on"]))[0]
            direction = "rising"
        else:
            hit = np.where((t >= ts) & (y <= thresholds["off"]))[0]
            direction = "falling"
        rec = {"direction": direction, "level": lvl, "send_host_time": ts,
               "echo_latency_ms": None, "response_latency_ms": None}
        if len(hit):
            rec["response_latency_ms"] = float((t[hit[0]] - ts) * 1000.0)
            rec["first_response_y"] = float(y[hit[0]])
        cand = [(et, line) for et, line in p_echo if et >= ts and line.split(",")[2] == str(lvl)]
        if cand:
            rec["echo_latency_ms"] = float((cand[0][0] - ts) * 1000.0)
            echoes.append(rec["echo_latency_ms"])
        resp.append(rec)
    def med(vals):
        return float(np.median(vals)) if vals else None
    out = {
        "steps": {
            "response_latency_ms_median": med([r["response_latency_ms"] for r in resp if r["response_latency_ms"] is not None]),
            "rising_ms_median": med([r["response_latency_ms"] for r in resp if r["direction"] == "rising"]),
            "falling_ms_median": med([r["response_latency_ms"] for r in resp if r["direction"] == "falling"]),
            "echo_latency_ms_median": med(echoes),
            "echo_latency_ms_min": float(np.min(echoes)) if echoes else None,
            "echo_latency_ms_max": float(np.max(echoes)) if echoes else None,
            "n": len(resp),
        },
        "on_mean": on_mean, "off_mean": off_mean, "responses": resp,
    }
    json.dump(out, open(os.path.join(d, "analysis.json"), "w", encoding="utf-8"), indent=1)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    tt = t - t[0]
    ax.plot(tt, y, label="ROI brightness", lw=1)
    for tr in trans:
        ax.axvline(float(tr["host_time"]) - t[0], color="gray", lw=0.6, ls=":")
    ax.set_xlabel("time since first frame (s)"); ax.set_ylabel("ROI gray")
    ax.set_title("M1a PWM step latency (level 64 / 0)"); ax.grid(alpha=.25); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(d, "latency.png"), dpi=120)
    print("latency", json.dumps(out["steps"], indent=1))


def analyze_watchdog(d):
    rows = read_csv(os.path.join(d, "control.csv"))
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    serial = read_serial(os.path.join(d, "serial.txt"))
    t = np.array([float(r["host_time"]) for r in rows])
    y = np.array([float(r["roi_mean"]) for r in rows])
    stage = np.array([r["stage"] for r in rows])
    stop = float(meta["stop_send_host_time"])
    resume = float(meta["resume_host_time"])
    wdog = [(ts, line) for ts, line in serial if line.startswith("#WDOG")]
    dark = np.where((t >= stop) & (y < 50))[0]
    rec = np.where((t >= resume) & (y > 100))[0]
    stage_stats = {}
    for st in ["on_sending", "silence", "on_resume", "off"]:
        m = stage == st
        if m.any():
            stage_stats[st] = {"n": int(m.sum()), "mean": float(y[m].mean()),
                               "min": float(y[m].min()), "max": float(y[m].max())}
    out = {
        "wdog_lines": [{"host_time": ts, "line": line} for ts, line in wdog],
        "stop_send_host_time": stop, "resume_host_time": resume,
        "wdog_after_stop_ms": float((wdog[0][0] - stop) * 1000.0) if wdog else None,
        "first_dark_after_stop_ms": float((t[dark[0]] - stop) * 1000.0) if len(dark) else None,
        "first_recovery_after_resume_ms": float((t[rec[0]] - resume) * 1000.0) if len(rec) else None,
        "stage_stats": stage_stats,
    }
    json.dump(out, open(os.path.join(d, "analysis.json"), "w", encoding="utf-8"), indent=1)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    tt = t - stop
    ax.plot(tt, y, label="ROI brightness", lw=1)
    ax.axvline(0, color="gray", ls=":", label="stop sending")
    ax.axvline(resume - stop, color="gray", ls="--", label="resume")
    ax.axvline((wdog[0][0] - stop) if wdog else np.nan, color="red", lw=0.8, label="#WDOG")
    ax.set_xlabel("time relative to last P command (s)"); ax.set_ylabel("ROI gray")
    ax.set_title("M1a watchdog test: 1.8 s command silence"); ax.grid(alpha=.25); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(d, "watchdog.png"), dpi=120)
    print("watchdog", json.dumps(out, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["latency", "watchdog"])
    ap.add_argument("dir")
    args = ap.parse_args()
    if args.mode == "latency":
        analyze_latency(args.dir)
    else:
        analyze_watchdog(args.dir)


if __name__ == "__main__":
    main()
