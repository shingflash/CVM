import os, glob, json
import numpy as np
import cv2

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
TAG = "dual_1218g"
OUT = os.path.dirname(os.path.abspath(__file__))

track = np.load(os.path.join(BASE, "dual_1218g_track.npz"))
pc_fts = track["pc_fts"]; pc_x = track["pc_x"]; pc_y = track["pc_y"]; pc_area = track["pc_area"]; pc_p = track["pc_p"]
ph_t = track["ph_t"]; ph_x = track["ph_x"]; ph_y = track["ph_y"]; ph_area = track["ph_area"]
P = track["P"]; static = track["static"]
ph_dir = os.path.join(BASE, TAG + "_phone")
rows = [json.loads(l) for l in open(os.path.join(ph_dir, "frames.jsonl")) if l.strip()]
rows = [r for r in rows if pc_fts[0] <= r["recv"] <= pc_fts[-1] + 0.05]
t0 = pc_fts[0]; p_end = P[-1, 0]


def state_at(t):
    j = np.searchsorted(P[:, 0], t, "right") - 1
    return int(P[j, 1]) if j >= 0 else -1


# Recompute phone candidates (with static mask) to allow choosing a better component.
cands = []
for i, r in enumerate(rows):
    t = r["recv"]
    if t > p_end + 0.05:
        cands.append([])
        continue
    im = cv2.imread(os.path.join(ph_dir, r["file"]))
    m = (im.min(2) >= 250).astype(np.uint8)
    m[static > 0] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    cs = []
    for k in range(1, n):
        a = int(st[k, 4])
        if a >= 250:
            cs.append(dict(area=a, x0=int(st[k, 0]), y0=int(st[k, 1]), w=int(st[k, 2]), h=int(st[k, 3]),
                           x=float(cen[k, 0]), y=float(cen[k, 1])))
    cands.append(cs)

good_pc = np.isfinite(pc_x) & (pc_area >= 150) & (pc_p > 0)
pct = pc_fts[good_pc]; pcxt = pc_x[good_pc]; pcyt = pc_y[good_pc]
print("good pc P>0", good_pc.sum(), "range", pct[0] - t0, pct[-1] - t0, "phone frames", len(rows))

# For each phone frame with P>0, keep the largest candidate (tentative).
T = []; UA = []; VA = []; UB = []; VB = []; AREA = []; PHI = []; PS = []
for i, t in enumerate(ph_t):
    ps = state_at(t)
    if ps <= 0 or t > p_end + 0.05:
        continue
    cs = cands[i]
    if not cs:
        continue
    c = max(cs, key=lambda d: d["area"])
    T.append(t); AREA.append(c["area"]); UB.append(c["x"]); VB.append(c["y"]); PS.append(ps); PHI.append(i)
T = np.array(T); UB = np.array(UB); VB = np.array(VB); AREA = np.array(AREA); PS = np.array(PS); PHI = np.array(PHI)
print("phone cand P>0:", len(T), "area quantiles", np.percentile(AREA, [1, 5, 25, 50, 75, 95, 99]))

# scan dt maximizing F inliers
B = np.c_[UB, VB]
best = None
for dt in np.arange(-0.2, 0.4001, 0.02):
    ua = np.interp(T - dt, pct, pcxt)
    va = np.interp(T - dt, pct, pcyt)
    A = np.c_[ua, va]
    F, m = cv2.findFundamentalMat(A, B, cv2.FM_RANSAC, 8.0, 0.9999, 5000)
    m = m.ravel() > 0
    ninl = int(m.sum())
    if best is None or ninl > best[0]:
        best = (ninl, float(dt), F, m)
    if abs(dt % 0.1) < 1e-6:
        print("dt %.2f inliers %d/%d" % (dt, ninl, len(T)))
print("BEST dt", best[1], "inliers", best[0], "/", len(T))

# use best dt; further refine and save candidate pairs with inlier flags
dt = best[1]
ua = np.interp(T - dt, pct, pcxt); va = np.interp(T - dt, pct, pcyt)
F, m = cv2.findFundamentalMat(np.c_[ua, va], B, cv2.FM_RANSAC, 8.0, 0.9999, 5000)
m = m.ravel() > 0
print("final F inliers", int(m.sum()), "/", len(T))
# restrict to inliers with reasonable area for now, save all candidates + mask
np.savez(os.path.join(BASE, "dual_1218g_pairs.npz"), t=T, uA=ua, vA=va, uB=UB, vB=VB,
         area=AREA, p=PS, phi=PHI, inlier=m, pc_fts=pc_fts, dt0=dt)
print("saved dual_1218g_pairs.npz")
for k in range(0, len(T), max(1, len(T) // 15)):
    print("t=%.2f P%d inl=%d A=(%.0f,%.0f) B=(%.0f,%.0f) area=%d" % (
        T[k] - t0, PS[k], int(m[k]), ua[k], va[k], UB[k], VB[k], AREA[k]))
