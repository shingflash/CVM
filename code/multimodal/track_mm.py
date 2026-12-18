# -*- coding: utf-8 -*-
"""Extract LED strip centroid track + aligned board sensor streams from multimodal capture.
Outputs: spark_phys/multimodal/mm_track.npz and prints diagnostics.
"""
import numpy as np
import cv2
from collections import Counter

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = BASE + r"\data\mm_move_1218b_"
OUT = BASE + r"\multimodal\mm_track.npz"

fr = np.load(DATA + "frames.npy")          # (N,240,320,3) uint8
ft = np.load(DATA + "fts.npy")             # (N,) pc seconds

# ---------- parse serial ----------
lines = []
for ln in open(DATA + "serial.txt", encoding="utf-8"):
    a, b = ln.rstrip("\n").split("\t", 1)
    lines.append((float(a), b, b.split(",")))

# clock fit board_ms -> pc using P lines (timestamp sent every 250ms)
P = [(int(p[1]) / 1000.0, t) for t, l, p in lines if p[0] == "P"]
slope, off = np.polyfit([b for b, _ in P], [t for _, t in P], 1)

def board_to_pc(ms):
    return slope * (ms / 1000.0) + off

def pc_to_board(t):
    return (t - off) / slope * 1000.0

# P/S state timeline in board ms
ps = []
for t, l, p in lines:
    if p[0] in ("P", "S"):
        ps.append((int(p[1]), p[0], int(p[2])))
ps.sort()
ps_ms = np.array([e[0] for e in ps])
ps_kind = [e[1] for e in ps]
ps_val = [e[2] for e in ps]

# sensor streams in board ms
imu = np.array([[int(x) for x in p[1:]] for t, l, p in lines if p[0] == "I" and len(p) == 8], dtype=np.int64)
alsL = np.array([[int(x) for x in p[1:]] for t, l, p in lines if p[0] == "L" and len(p) == 4], dtype=np.int64)
alsR = np.array([[int(x) for x in p[1:]] for t, l, p in lines if p[0] == "R" and len(p) == 4], dtype=np.int64)
a_line = np.array([[int(x) for x in p[1:]] for t, l, p in lines if p[0] == "A" and len(p) == 4], dtype=np.int64)

# ---------- LED detection per frame ----------
N = len(fr)
xs = np.full(N, np.nan)
ys = np.full(N, np.nan)
area = np.zeros(N, dtype=np.int32)
mass = np.zeros(N, dtype=np.float32)
peak = np.zeros(N, dtype=np.float32)
spread = np.zeros(N, dtype=np.float32)
orient = np.zeros(N, dtype=np.float32)
valid = np.zeros(N, dtype=bool)
state = []
kern = np.ones((3, 3), np.uint8)
for i in range(N):
    bms = pc_to_board(ft[i])
    k = np.searchsorted(ps_ms, bms) - 1
    if k < 0:
        k = 0
    kind, val = ps_kind[k], ps_val[k]
    state.append((kind, val))
    strip_on = (kind == "P" and val > 0) or (kind == "S" and val in (1, 2, 3, 6, 7, 8, 9))
    img = fr[i].astype(np.float32)
    I = img.max(axis=2)
    bg = np.median(I)
    thr = max(80.0, bg + 40.0)
    m = (I > thr).astype(np.uint8)
    m = cv2.dilate(m, kern, iterations=1)
    nlab, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for c in range(1, nlab):
        a = int(stats[c, cv2.CC_STAT_AREA])
        if best is None or a > best[0]:
            best = (a, c)
    peak[i] = float(I.max())
    if best is not None and best[0] >= 12:
        c = best[1]
        mask = (lab == c) & (I > thr)
        yy, xx = np.nonzero(mask)
        w = I[mask] - bg
        w = np.maximum(w, 0.0)
        if len(xx) > 0 and w.sum() > 0:
            xs[i] = float((xx * w).sum() / w.sum())
            ys[i] = float((yy * w).sum() / w.sum())
            area[i] = int(mask.sum())
            mass[i] = float(w.sum())
            dx = xx - xs[i]; dy = yy - ys[i]
            spread[i] = float(np.sqrt(np.mean(dx * dx + dy * dy)))
            orient[i] = float(0.5 * np.arctan2(2 * np.mean(dx * dy), np.mean(dx * dx - dy * dy)))
            valid[i] = strip_on
    if (not strip_on) and area[i] > 0:
        # keep coordinates for off frames (likely A LEDs / glow), but mark invalid for strip target
        pass

# stats
st = np.array(state, dtype=object)
print("frames", N, "slope", slope, "offset", off)
print("state counts", Counter(state))
print("valid strip frames", int(valid.sum()), "of", N)
for on in [False, True]:
    sel = valid & (np.array([s[0] == "P" for s in state]) == True) if on else None
print("area valid quantiles", np.percentile(area[valid], [5, 25, 50, 75, 95]).round(1))
print("x range", np.nanmin(xs[valid]).round(1), np.nanmax(xs[valid]).round(1),
      "y range", np.nanmin(ys[valid]).round(1), np.nanmax(ys[valid]).round(1))
# valid rate per state
for s in sorted(set(state)):
    sel = np.array([x == s for x in state])
    v = valid[sel]
    if len(sel):
        print(s, "n", int(sel.sum()), "valid", int(v.sum()), "area_med", np.median(area[sel][v]).round(0) if v.sum() else None)

np.savez(OUT, xs=xs, ys=ys, area=area, mass=mass, peak=peak, spread=spread, orient=orient,
         valid=valid, ft=ft, board_ms=pc_to_board(ft), slope=slope, off=off,
         ps_ms=ps_ms, ps_kind=np.array(ps_kind), ps_val=np.array(ps_val),
         imu=imu, alsL=alsL, alsR=alsR, a_line=a_line)
print("saved", OUT)
