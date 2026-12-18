# -*- coding: utf-8 -*-
"""Analyze the wet-hand long-tail test (2 min wet + 2 min observation)."""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
TAG = sys.argv[1] if len(sys.argv) > 1 else "thwet_1218_2050"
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
es = 6.112 * np.exp(17.62 * T[:, 1] / (243.12 + T[:, 1]))
AH = 216.7 * (es * T[:, 2] / 100) / (273.15 + T[:, 1])
for i, e in enumerate(events):
    s = e["start_board_ms"]
    if "end_board_ms" in e:
        en = e["end_board_ms"]
    elif i + 1 < len(events):
        en = events[i + 1]["start_board_ms"]
    else:
        en = s + e.get("planned_secs", 0) * 1000
    e["_s"], e["_e"] = s, en


def phase(pid):
    return next(e for e in events if e["id"] == pid)


def sub(arr, e):
    return arr[(arr[:, 0] >= e["_s"]) & (arr[:, 0] < e["_e"])]


def main():
    rows = {}
    for e in events:
        if e["id"] not in ("prep", "baseline", "observe") and not e["id"].startswith("wet_"):
            continue
        t = sub(T, e)
        l = sub(L, e)
        ah = AH[(T[:, 0] >= e["_s"]) & (T[:, 0] < e["_e"])]
        rows[e["id"]] = t
        print("%-9s n=%3d T %.3f (%.3f..%.3f) RH %.2f (%.2f..%.2f) AH %.3f (%.3f..%.3f) PS mean/max %.1f/%.0f" % (
            e["id"], len(t), t[:, 1].mean(), t[:, 1].min(), t[:, 1].max(),
            t[:, 2].mean(), t[:, 2].min(), t[:, 2].max(),
            ah.mean(), ah.min(), ah.max(),
            l[:, 2].mean() if len(l) else -1, l[:, 2].max() if len(l) else -1))
    b = phase("baseline")
    w = next(e for e in events if e["id"].startswith("wet_"))
    o = phase("observe")
    wet_s = (w["_e"] - w["_s"]) / 1000.0
    obs_s = (o["_e"] - o["_s"]) / 1000.0
    bt = sub(T, b); ba = AH[(T[:, 0] >= b["_s"]) & (T[:, 0] < b["_e"])]
    wt = sub(T, w); wa = AH[(T[:, 0] >= w["_s"]) & (T[:, 0] < w["_e"])]
    ot = sub(T, o); oa = AH[(T[:, 0] >= o["_s"]) & (T[:, 0] < o["_e"])]
    print("baseline noise: T std %.3f, RH std %.3f, AH std %.3f" % (
        bt[:, 1].std(ddof=1), bt[:, 2].std(ddof=1), ba.std(ddof=1)))
    print("wet mean minus baseline: dT %+.3f, dRH %+.3f, dAH %+.3f" % (
        wt[:, 1].mean() - bt[:, 1].mean(), wt[:, 2].mean() - bt[:, 2].mean(), wa.mean() - ba.mean()))
    print("observe mean minus baseline: dT %+.3f, dRH %+.3f, dAH %+.3f" % (
        ot[:, 1].mean() - bt[:, 1].mean(), ot[:, 2].mean() - bt[:, 2].mean(), oa.mean() - ba.mean()))
    iw = np.argmax(wa); io = np.argmax(oa)
    print("wet AH max %.3f at %+.1fs; observe AH max %.3f at %+.1fs" % (
        wa.max(), (wt[iw, 0] - w["_s"]) / 1000, oa.max(), (ot[io, 0] - o["_s"]) / 1000))
    print("AH: start %.3f -> end %.3f; T %.2f -> %.2f" % (AH[0], AH[-1], T[0, 1], T[-1, 1]))
    out = dict(tag=TAG, baseline_T_std=float(bt[:, 1].std(ddof=1)),
               baseline_RH_std=float(bt[:, 2].std(ddof=1)),
               baseline_AH_std=float(ba.std(ddof=1)),
               baseline_T_mean=float(bt[:, 1].mean()), baseline_RH_mean=float(bt[:, 2].mean()),
               baseline_AH_mean=float(ba.mean()),
               wet_T_mean=float(wt[:, 1].mean()), wet_RH_mean=float(wt[:, 2].mean()),
               wet_AH_mean=float(wa.mean()), observe_T_mean=float(ot[:, 1].mean()),
               observe_RH_mean=float(ot[:, 2].mean()), observe_AH_mean=float(oa.mean()),
               wet_AH_absmax=float(wa.max()), observe_AH_absmax=float(oa.max()))
    json.dump(out, open(os.path.join(D, "analysis.json"), "w", encoding="utf-8"), indent=1)

    t0 = T[0, 0]
    x = (T[:, 0] - t0) / 1000.0
    fig, ax = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    spans = [("prep", "#cccccc", "prep"), ("baseline", "#8c8c8c", "baseline"),
             (w["id"], "#4c78a8", "wet hand"), ("observe", "#54a24b", "observe")]
    for e in events:
        if e["id"] in [s[0] for s in spans]:
            col = next(c for pid, c, _ in spans if pid == e["id"])
            for a in ax:
                a.axvspan((e["_s"] - t0) / 1000, (e["_e"] - t0) / 1000, color=col, alpha=0.18, lw=0)
    ax[0].plot(x, T[:, 1], color="#1f77b4"); ax[0].set_ylabel("Temperature (°C)")
    ax[1].plot(x, T[:, 2], color="#d62728"); ax[1].set_ylabel("Relative humidity (%)")
    ax[2].plot(x, AH, color="#2ca02c"); ax[2].set_ylabel("Absolute humidity (g/m³)")
    ax[3].plot((L[:, 0] - t0) / 1000, L[:, 2], color="#6a3d9a"); ax[3].set_ylabel("AP3216C PS")
    ax[3].set_xlabel("Time since first T sample (s)")
    ax[0].set_title("Wet-hand test 2026-12-18: %ds near + %ds observation (LED off)" % (wet_s, obs_s))
    ax[0].legend(handles=[Patch(color=c, alpha=.35, label=lab) for _, c, lab in spans],
                 loc="upper right", ncol=4, fontsize=9, frameon=False)
    for a in ax:
        a.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(D, "wet_%ds_T_RH_AH_PS.png" % round(wet_s)), dpi=130)


if __name__ == "__main__":
    main()
