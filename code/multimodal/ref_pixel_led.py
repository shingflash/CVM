# -*- coding: utf-8 -*-
"""Find pixels in camera frames whose brightness responds to board strip state (P0..P4)."""
import numpy as np, cv2
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_ref_phone_1218_"
fr = np.load(BASE + "frames.npy").astype(np.float32)
z = np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_ref_track.npz", allow_pickle=True)
states = z["states"]
ft = np.load(BASE + "fts.npy")
# state array is 'P'/'S' kind + val
P = np.array([1 if (k == "P") else 0 for k, v in states])
V = np.array([int(v) if k == "P" else -1 for k, v in states])
levels = []
for lv in range(5):
    idx = np.where(P == 1)[0]
    idx = idx[V[idx] == lv]
    levels.append(idx)
    print("P%d frames %d" % (lv, len(idx)))
# use channel with strongest response; luminance
lum = fr.mean(3)
# per-pixel mean level per P state (exclude first 3 overexposed frames)
use = np.arange(len(fr)) >= 3
means = np.stack([lum[use & (P == 1) & (V == lv)].mean(0) for lv in range(5)], 0)
# require monotonic-ish response slope via linear fit across levels
lev = np.arange(5, dtype=np.float32)
X = np.stack([np.ones(5), lev], 1)
coef = np.linalg.lstsq(X, means.reshape(5, -1), rcond=None)[0]
slope = coef[1].reshape(240, 320)
rng = means[4] - means[0]
# residual noise estimate from std within P4/P0
std4 = lum[use & (P == 1) & (V == 4)].std(0)
std0 = lum[use & (P == 1) & (V == 0)].std(0)
print("slope pct", np.percentile(slope, [0, 90, 99, 99.9, 100]).round(2))
print("range P4-P0 pct", np.percentile(rng, [0, 90, 99, 99.9, 100]).round(2))
# threshold responsive pixels: slope > 3 and range > 20
mask = (slope > 3) & (rng > 15)
mask = mask.astype(np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
n, lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
comps = []
for k in range(1, n):
    a = int(st[k, 4])
    if a < 4:
        continue
    ys, xs = np.nonzero(lab == k)
    # peak slope location centroid weighted by slope above 0
    w = np.maximum(slope[ys, xs], 0)
    comps.append((a, float(st[k, 0]), float(st[k, 1]), int(st[k, 2]), int(st[k, 3]),
                  round(float(xs.mean()), 1), round(float(ys.mean()), 1),
                  round(float((xs * w).sum() / max(w.sum(), 1e-6)), 2),
                  round(float((ys * w).sum() / max(w.sum(), 1e-6)), 2),
                  round(float(slope[ys, xs].max()), 1), round(float(rng[ys, xs].max()), 1)))
comps.sort(reverse=True)
print("components (area,x,y,w,h,cx,cy,wx,wy,maxslope,maxrange):")
for c in comps[:15]:
    print(c)
# pixel with max slope & its neighborhood stats
iy, ix = np.unravel_index(np.argmax(slope), slope.shape)
print("max slope pixel", ix, iy, "slope", slope[iy, ix], "rng", rng[iy, ix], "means", means[:, iy, ix].round(2))
# save false-color slope map
heat = np.clip(slope / max(np.percentile(slope, 99.9), 1) * 255, 0, 255).astype(np.uint8)
cv2.imwrite(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\ref_slope_heat.png", heat)
np.save(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\ref_slope.npy", slope)
