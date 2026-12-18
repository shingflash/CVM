# -*- coding: utf-8 -*-
"""Align webcam video to board time via the A(red/blue LED) channel, then test
whether the WS2812 P levels are visible in the video."""
import sys
import numpy as np

CSV = r"F:\ai_sensor_data\spark_selfex_1840.csv"
RGB = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\webcam_selfex_rgb.raw"
W, H, FPS = 320, 180, 10

A = []   # (t_ms, red, blue)
P = []   # (t_ms, lvl)
for line in open(CSV, "r", errors="replace"):
    if not line or line[0] == "#":
        continue
    p = line.strip().split(",")
    if p[0] == "A" and len(p) == 4:
        A.append((int(p[1]), int(p[2]), int(p[3])))
    elif p[0] == "P" and len(p) == 3:
        P.append((int(p[1]), int(p[2])))

TMAX = 420000
red_state = np.zeros(TMAX, np.int8)
blue_state = np.zeros(TMAX, np.int8)
for i, (t, r, b) in enumerate(A):
    t2 = A[i + 1][0] if i + 1 < len(A) else TMAX
    t = max(0, t)
    t2 = min(TMAX, t2)
    red_state[t:t2] = r
    blue_state[t:t2] = b
print("A events %d, red on %.1f%%, blue on %.1f%%" % (len(A), red_state.mean()*100, blue_state.mean()*100))

d = np.memmap(RGB, dtype=np.uint8, mode="r", shape=(3600, H, W, 3))
n = d.shape[0]

# per-frame LED pixel counts
red_cnt = np.zeros(n, np.float32)
blue_cnt = np.zeros(n, np.float32)
for i in range(n):
    f = d[i].astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    red_cnt[i] = ((r > 140) & (g < 90) & (b < 90)).sum()
    blue_cnt[i] = ((b > 140) & (r < 90) & (g < 90)).sum()
print("red_cnt mean %.1f min %.0f max %.0f ; blue_cnt mean %.1f min %.0f max %.0f"
      % (red_cnt.mean(), red_cnt.min(), red_cnt.max(), blue_cnt.mean(), blue_cnt.min(), blue_cnt.max()))

tt = np.arange(n) * 0.1

def score(off, target, cnt):
    tb = (tt + off) * 1000.0
    idx = np.clip(tb.astype(np.int32), 0, TMAX - 1)
    pred = target[idx].astype(np.float32)
    a = cnt - cnt.mean()
    b = pred - pred.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9
    return float((a * b).sum() / denom)

best = []
for off in np.arange(-20, 120, 0.1):
    s = score(off, red_state, red_cnt) + score(off, blue_state, blue_cnt)
    best.append((s, off))
best.sort(reverse=True)
print("top offsets (s of board time at video start):")
for s, off in best[:8]:
    print("  off=%.1f corr=%.4f  (red %.4f blue %.4f)"
          % (off, s, score(off, red_state, red_cnt), score(off, blue_state, blue_cnt)))

off = best[0][1]
print("chosen off = %.1f s" % off)
np.save(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\selfex_off.npy", np.array([off]))

# P block test: per-pixel correlation of brightness with P level
lv_arr = np.full(TMAX, -1, np.int8)
for i, (t, lv) in enumerate(P):
    t2 = P[i + 1][0] if i + 1 < len(P) else TMAX
    lv_arr[max(0, t):min(TMAX, t2)] = lv

gray = np.empty((n, H, W), np.uint8)
for i in range(n):
    f = d[i].astype(np.int32)
    gray[i] = (f.sum(axis=2) // 3).astype(np.uint8)

sel = []
lvl_sel = []
for i in range(n):
    tb = int((tt[i] + off) * 1000)
    if 0 <= tb < TMAX and lv_arr[tb] >= 0:
        sel.append(i)
        lvl_sel.append(int(lv_arr[tb]))
sel = np.array(sel)
lvl_sel = np.array(lvl_sel, np.float32)
print("P frames: %d, level counts: %s" % (len(sel), np.bincount(lvl_sel.astype(int))))

g = gray[sel].astype(np.float32)   # (n,H,W)
lv = lvl_sel
lv0 = lv - lv.mean()
g0 = g - g.mean(axis=0, keepdims=True)
num = (g0 * lv0[:, None, None]).sum(axis=0)
den = np.sqrt((g0 * g0).sum(axis=0) * (lv0 * lv0).sum()) + 1e-6
corr = num / den
print("per-pixel corr with P level: min %.3f max %.3f absmax %.3f"
      % (corr.min(), corr.max(), np.abs(corr).max()))
idx = np.unravel_index(np.argmax(np.abs(corr)), corr.shape)
print("best pixel y=%d x=%d corr=%.3f" % (idx[0], idx[1], corr[idx]))
# difference high (>=3) vs low (<=1)
hi = g[lv >= 3].mean(axis=0)
lo = g[lv <= 1].mean(axis=0)
diff = hi - lo
di = np.unravel_index(np.argmax(np.abs(diff)), diff.shape)
print("mean diff (hi-lo): absmax %.2f at y=%d x=%d ; overall mean %.2f"
      % (diff[di], di[0], di[1], diff.mean()))
# top-20 pixels
flat = np.argsort(np.abs(diff).ravel())[-20:][::-1]
for k in flat[:10]:
    y, x = divmod(int(k), W)
    print("  y=%3d x=%3d diff=%+.2f corr=%+.3f" % (y, x, diff[y, x], corr[y, x]))

np.save(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\selfex_corr.npy", corr)
np.save(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\selfex_diff.npy", diff)
