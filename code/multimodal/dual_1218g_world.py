import os, json
import numpy as np
import cv2

DATA = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
OUT = os.path.dirname(os.path.abspath(__file__))
cxA, cyA, cxB, cyB = 320.0, 240.0, 320.0, 427.0
pcA = np.array([-35.0, 47.0, 28.9])
phB = np.array([-1.2, 19.7, 26.4])
baseline_cm = float(np.linalg.norm(phB - pcA))
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)  # cols xA,yA,zA in world coords


def rod(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], float)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def triangulate(fA, fB, R, t, ua, va, ub, vb):
    dA = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(ua))]
    dA /= np.linalg.norm(dA, axis=1, keepdims=True)
    dB = np.c_[(ub - cxB) / fB, (vb - cyB) / fB, np.ones(len(ub))]
    dB = dB @ R.T
    dB /= np.linalg.norm(dB, axis=1, keepdims=True)
    X = np.zeros((len(ua), 3)); dep = np.zeros((len(ua), 2))
    for i in range(len(ua)):
        a, b = dA[i], dB[i]
        sA, sB = np.linalg.lstsq(np.c_[a, -b], t, rcond=None)[0]
        X[i] = 0.5 * (sA * a + t + sB * b)
        dep[i] = sA, sB
    return X, dep


tr = np.load(os.path.join(DATA, "dual_1218g_track.npz"))
pc_fts, pc_x, pc_y, pc_area, pc_p = tr["pc_fts"], tr["pc_x"], tr["pc_y"], tr["pc_area"], tr["pc_p"]
pr = np.load(os.path.join(DATA, "dual_1218g_pairs.npz"))
sel = pr["inlier"].astype(bool)
T = pr["t"][sel] - pc_fts[0]; UB, VB = pr["uB"][sel], pr["vB"][sel]
cal = json.load(open(os.path.join(OUT, "dual_1218g_calib_free.json")))
fA, fB = cal["fA"], cal["fB"]; R = np.array(cal["R"]); t = np.array(cal["t"]); dt = cal["dt"]
ok = np.isfinite(pc_x) & (pc_area >= 100) & (pc_p > 0)
pct = pc_fts[ok] - pc_fts[0]; pcx = pc_x[ok]; pcy = pc_y[ok]
ua = np.interp(T - dt, pct, pcx); va = np.interp(T - dt, pct, pcy)
X, dep = triangulate(fA, fB, R, t, ua, va, UB, VB)
good = (dep[:, 0] > 0) & (dep[:, 1] > 0)
Xg = X[good] * baseline_cm
W = pcA + (Xg @ R_A.T)
print("n inliers", len(T), "good", int(good.sum()))
print("depthA cm pct", np.round(np.percentile(dep[good, 0] * baseline_cm, [5, 50, 95]), 1),
      "depthB cm pct", np.round(np.percentile(dep[good, 1] * baseline_cm, [5, 50, 95]), 1))
print("world cm percentiles (5/25/50/75/95):")
print(np.round(np.percentile(W, [5, 25, 50, 75, 95], axis=0), 1))
print("world bbox cm", np.round(W.max(0) - W.min(0), 1), "path cm", round(float(np.sum(np.linalg.norm(np.diff(W, axis=0), axis=1))), 1))
print("world first points:", np.round(W[:5], 1).tolist())
print("baseline measured cm", round(baseline_cm, 2))
# Save world trajectory
np.savez(os.path.join(OUT, "dual_1218g_world_track.npz"), times=T[good], Xworld_cm=W, XA_cm=Xg, depthA=dep[good, 0] * baseline_cm,
         depthB=dep[good, 1] * baseline_cm, uA=ua[good], vA=va[good], uB=UB[good], vB=VB[good],
         fA=fA, fB=fB, R=R, t=t, dt=dt, baseline_cm=baseline_cm, pcA=pcA, phB=phB)
print("saved dual_1218g_world_track.npz")
