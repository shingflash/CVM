# -*- coding: utf-8 -*-
"""Analyze the self-excitation capture: does WS2812 PWM level change ALS/PS?"""
import json
import sys
from collections import defaultdict

import numpy as np

CSV = sys.argv[1] if len(sys.argv) > 1 else r"F:\ai_sensor_data\spark_selfex_1840.csv"

P = []   # (t, level)
S = []   # (t, state)
L = []   # (t, lux100, ps)
R = []   # (t, raw, range)
T = []   # (t, temp100, humi100)
I = []   # (t, ax, ay, az, gx, gy, gz)

bad = 0
for line in open(CSV, "r", errors="replace"):
    if not line or line[0] == "#":
        continue
    p = line.strip().split(",")
    try:
        if p[0] == "P" and len(p) == 3:
            P.append((int(p[1]), int(p[2])))
        elif p[0] == "S" and len(p) == 3:
            S.append((int(p[1]), int(p[2])))
        elif p[0] == "L" and len(p) == 4:
            L.append((int(p[1]), int(p[2]), int(p[3])))
        elif p[0] == "R" and len(p) == 4:
            R.append((int(p[1]), int(p[2]), int(p[3])))
        elif p[0] == "T" and len(p) == 4:
            T.append((int(p[1]), int(p[2]), int(p[3])))
        elif p[0] == "I" and len(p) == 8:
            I.append((int(p[1]),) + tuple(int(x) for x in p[2:]))
    except Exception:
        bad += 1

print("counts P=%d S=%d L=%d R=%d T=%d I=%d bad=%d" % (len(P), len(S), len(L), len(R), len(T), len(I), bad))

def level_at(t):
    # find last P with tp <= t
    lo, hi = 0, len(P)
    while lo < hi:
        mid = (lo + hi) // 2
        if P[mid][0] <= t:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return None
    return P[lo - 1][1]

# group L/R by P level, only while inside an excitation run (P consecutive gap < 1s)
by_level_l = defaultdict(list)
by_level_r = defaultdict(list)
cur = []
blocks = []   # excitation blocks: list of (t_start, P lines)
block = []
for i, (t, lv) in enumerate(P):
    if block and t - block[-1][0] > 1000:
        blocks.append(block)
        block = []
    block.append((t, lv))
if block:
    blocks.append(block)
print("excitation blocks:", len(blocks), "sizes", [len(b) for b in blocks])

for bi, b in enumerate(blocks):
    t0, t1 = b[0][0], b[-1][0]
    idx = 0
    cur_lv = b[0][1]
    lv_list = []
    for (t, lv) in b:
        lv_list.append((t, lv))
    # iterate L/R samples in [t0, t1)
    for (t, lux, ps) in L:
        if t0 <= t < t1:
            # find level at t within block
            lv = b[0][1]
            for (tp, lvp) in b:
                if tp <= t:
                    lv = lvp
                else:
                    break
            by_level_l[lv].append(lux / 100.0)
    for (t, raw, rng) in R:
        if t0 <= t < t1:
            lv = b[0][1]
            for (tp, lvp) in b:
                if tp <= t:
                    lv = lvp
                else:
                    break
            by_level_r[lv].append((raw, rng))

print("\n=== P level -> lux (all excitation blocks pooled) ===")
for lv in sorted(by_level_l):
    v = np.array(by_level_l[lv])
    print("level %d  n=%d  mean=%.3f  std=%.3f  min=%.2f  max=%.2f" % (lv, len(v), v.mean(), v.std(), v.min(), v.max()))

print("\n=== P level -> raw ===")
for lv in sorted(by_level_r):
    v = np.array([x[0] for x in by_level_r[lv]])
    rr = set(x[1] for x in by_level_r[lv])
    print("level %d  n=%d  mean=%.2f  std=%.2f  range=%s" % (lv, len(v), v.mean(), v.std(), rr))

# also pooled per block: mean lux and raw by level
print("\n=== per-block level->lux mean ===")
for bi, b in enumerate(blocks):
    t0, t1 = b[0][0], b[-1][0]
    d = defaultdict(list)
    d2 = defaultdict(list)
    for (t, lux, ps) in L:
        if t0 <= t < t1:
            lv = b[0][1]
            for (tp, lvp) in b:
                if tp <= t:
                    lv = lvp
                else:
                    break
            d[lv].append(lux / 100.0)
    for (t, raw, rng) in R:
        if t0 <= t < t1:
            lv = b[0][1]
            for (tp, lvp) in b:
                if tp <= t:
                    lv = lvp
                else:
                    break
            d2[lv].append(raw)
    s = "block %2d t=[%6d,%6d] n=%3d  lux:" % (bi, t0, t1, len(b))
    for lv in sorted(d):
        s += " %d:%.1f(%d)" % (lv, np.mean(d[lv]), len(d[lv]))
    s += "  raw:"
    for lv in sorted(d2):
        s += " %d:%.0f" % (lv, np.mean(d2[lv]))
    print(s)

# overall lux over time (per 5s) to see ambient drift
print("\n=== lux overall by 10s bin ===")
tb = defaultdict(list)
for (t, lux, ps) in L:
    tb[t // 10000].append(lux / 100.0)
for k in sorted(tb):
    print("%4ds mean %.2f n=%d" % (k * 10, np.mean(tb[k]), len(tb[k])))

# state cycle (S) relation to lux
print("\n=== S state -> lux (only S segments) ===")
d = defaultdict(list)
for (t, lux, ps) in L:
    # state at t within 31s cycle; use nearest S before within 3.2s
    lv = None
    for (ts, st) in S:
        if ts <= t and t - ts <= 3200:
            lv = st
            break
    if lv is not None:
        d[lv].append(lux / 100.0)
for k in sorted(d):
    print("state %2d n=%d mean=%.2f" % (k, len(d[k]), np.mean(d[k])))

# correlation level vs raw across P samples (L/R nearest after P)
print("\n=== level vs R raw correlation ===")
pairs = []
ri = 0
for (t, lv) in P:
    while ri < len(R) and R[ri][0] < t:
        ri += 1
    if ri < len(R) and R[ri][0] - t < 120:
        pairs.append((lv, R[ri][1]))
if pairs:
    a = np.array(pairs)
    print("n=%d corr=%.4f" % (len(a), np.corrcoef(a[:, 0], a[:, 1])[0, 1]))
