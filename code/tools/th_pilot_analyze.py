# -*- coding: utf-8 -*-
"""Analyze one temperature/humidity pilot capture directory.

Metrics are all in board time. For each action phase:
  pre   = 10 s before action start
  resp  = action start .. next action start (action + its recovery)
Figures use T-samples only for temperature/humidity.
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
TAG = sys.argv[1] if len(sys.argv) > 1 else "thpilot_1218_2028"
D = os.path.join(BASE, TAG)
events = json.load(open(os.path.join(D, "events.json"), encoding="utf-8"))

T, L, I = [], [], []
for line in open(os.path.join(D, "sensors.csv"), encoding="utf-8", errors="ignore"):
    if line.startswith("#") or not line.strip():
        continue
    v = line.strip().split(",")
    try:
        if v[0] == "T" and len(v) == 4:
            T.append([int(v[1]), int(v[2]) / 100, int(v[3]) / 100])
        elif v[0] == "L" and len(v) == 4:
            L.append([int(v[1]), float(v[2]) / 100, float(v[3])])
        elif v[0] == "I" and len(v) == 8:
            I.append([int(v[1])] + [int(x) for x in v[2:]])
    except Exception:
        pass
T, L, I = np.array(T), np.array(L), np.array(I)
for i, e in enumerate(events):
    s = e["start_board_ms"]
    if "end_board_ms" in e:
        en = e["end_board_ms"]
    elif i + 1 < len(events):
        en = events[i + 1]["start_board_ms"]
    else:
        en = s + e["planned_secs"] * 1000
    e["_s"], e["_e"] = s, en


def samples(arr, a, b):
    return arr[(arr[:, 0] >= a) & (arr[:, 0] < b)]


def phase_t(pid):
    return next(e for e in events if e["id"] == pid)


base = phase_t("baseline")
bT = samples(T, base["_s"], base["_e"])
sig_T = float(bT[:, 1].std(ddof=1))
sig_RH = float(bT[:, 2].std(ddof=1))
print("baseline T %.3f ± %.3f °C, RH %.3f ± %.3f %% (n=%d)" % (
    bT[:, 1].mean(), sig_T, bT[:, 2].mean(), sig_RH, len(bT)))

action_idx = [i for i, e in enumerate(events) if e["kind"] == "action"]
next_action = {}
for k, i in enumerate(action_idx):
    next_action[i] = events[action_idx[k + 1]]["_s"] if k + 1 < len(action_idx) else T[-1, 0] + 1000

rows = []
for i in action_idx:
    e = events[i]
    s, en = e["_s"], e["_e"]
    pre = samples(T, s - 10000, s)
    act = samples(T, s, en)
    resp = samples(T, s, min(next_action[i], T[-1, 0] + 1000))
    tp, rhp = pre[:, 1].mean(), pre[:, 2].mean()
    dRH = resp[:, 2] - rhp
    dT = resp[:, 1] - tp
    imax = int(np.argmax(dRH)) if len(resp) else 0
    imin = int(np.argmin(dRH)) if len(resp) else 0
    row = dict(id=e["id"], kind=e["kind"], pre_T=float(tp), pre_RH=float(rhp),
               n_act=int(len(act)), n_resp=int(len(resp)),
               mean_dT_act=float(act[:, 1].mean() - tp), mean_dRH_act=float(act[:, 2].mean() - rhp),
               max_dRH=float(dRH.max()), max_dRH_t=float((resp[imax, 0] - s) / 1000),
               min_dRH=float(dRH.min()), min_dRH_t=float((resp[imin, 0] - s) / 1000),
               max_dT=float(dT.max()), min_dT=float(dT.min()),
               snr_RH=float(dRH.max() / sig_RH), snr_T=float(dT.max() / sig_T))
    rows.append(row)
    print("%-8s pre T=%.2f RH=%.2f | act mean dT=%+.3f dRH=%+.3f | resp peakRH=%+.3f @%+.1fs minRH=%+.3f | peakT=%+.3f snrRH=%+.1f" % (
        e["id"], tp, rhp, row["mean_dT_act"], row["mean_dRH_act"], row["max_dRH"], row["max_dRH_t"],
        row["min_dRH"], row["max_dT"], row["snr_RH"]))

# PS summaries per action phase
ps_rows = []
for i in action_idx:
    e = events[i]
    l = samples(L, e["_s"], e["_e"])
    ps_rows.append(dict(id=e["id"], ps_mean=float(l[:, 2].mean()), ps_max=float(l[:, 2].max())))

print("\ncondition summary (RH peak deviation over action+recovery, signed; SNR = peak/sigma_baseline %.3f):" % sig_RH)
cond = {"dry": [], "cup": [], "blow": [], "wet": []}
for r in rows:
    cond[r["id"].split("_")[0]].append(r)
summary = {}
for k, v in cond.items():
    vals = [x["max_dRH"] for x in v]
    mean_act = [x["mean_dRH_act"] for x in v]
    summary[k] = dict(peaks=vals, action_means=mean_act,
                      peak_mean=float(np.mean(vals)), peak_std=float(np.std(vals, ddof=1)),
                      n_positive_3x=int(sum(1 for x in vals if x > 3 * sig_RH)),
                      n_rounds=len(vals),
                      ps_mean=[next(p["ps_mean"] for p in ps_rows if p["id"] == x["id"]) for x in v])
    print("%-5s peakRH=%s mean=%+.3f sd=%.3f positives>3σ=%d/%d  action mean RH=%s PS=%s" % (
        k, ["%+.3f" % x for x in vals], summary[k]["peak_mean"], summary[k]["peak_std"],
        summary[k]["n_positive_3x"], len(vals),
        ["%+.3f" % x for x in mean_act],
        ["%.0f" % x for x in summary[k]["ps_mean"]]))

# drift / board stability
print("\nT drift %.2f -> %.2f °C; RH %.2f -> %.2f %% (all T samples)" % (
    T[0, 1], T[-1, 1], T[0, 2], T[-1, 2]))
print("IMU accel mean %s std %s; gyro std %s" % (
    np.round(I[:, 1:4].mean(0), 1), np.round(I[:, 1:4].std(0), 1), np.round(I[:, 4:7].std(0), 1)))

# save summary
out = dict(tag=TAG, baseline_T_mean=float(bT[:, 1].mean()), baseline_T_std=sig_T,
           baseline_RH_mean=float(bT[:, 2].mean()), baseline_RH_std=sig_RH,
           actions=rows, condition_summary=summary, ps=ps_rows,
           T_first=float(T[0, 1]), T_last=float(T[-1, 1]),
           RH_first=float(T[0, 2]), RH_last=float(T[-1, 2]),
           imu_accel_mean=[float(x) for x in I[:, 1:4].mean(0)],
           imu_accel_std=[float(x) for x in I[:, 1:4].std(0)])
json.dump(out, open(os.path.join(D, "analysis.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# figure
t0 = T[0, 0]
x = (T[:, 0] - t0) / 1000.0
fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
colors = {"dry": "#9e9e9e", "cup": "#4f8bd6", "blow": "#e08a1e", "wet": "#2e9d57"}
for e in events:
    if e["kind"] == "action":
        k = e["id"].split("_")[0]
        a, b = (e["_s"] - t0) / 1000, (e["_e"] - t0) / 1000
        for a_ in ax:
            a_.axvspan(a, b, color=colors[k], alpha=0.22, lw=0)
ax[0].plot(x, T[:, 1], color="#1f77b4", lw=1.4)
ax[0].set_ylabel("Temperature (°C)")
ax[0].set_title("Temperature/humidity pilot 2026-12-18 (LED off, sensor-only v6)")
ax[1].plot(x, T[:, 2], color="#d62728", lw=1.4)
ax[1].set_ylabel("Relative humidity (%)")
ax[2].plot((L[:, 0] - t0) / 1000, L[:, 2], color="#6a3d9a", lw=1.0)
ax[2].set_ylabel("AP3216C PS")
ax[2].set_xlabel("Time since first T sample (s)")
ax[0].legend(handles=[Patch(color=colors[k], alpha=0.35, label=k) for k in ("dry", "cup", "blow", "wet")],
             loc="upper right", ncol=4, fontsize=9, frameon=False)
for a_ in ax:
    a_.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(D, "pilot_T_RH_PS.png"), dpi=130)
print("\nsaved", os.path.join(D, "analysis.json"), os.path.join(D, "pilot_T_RH_PS.png"))
