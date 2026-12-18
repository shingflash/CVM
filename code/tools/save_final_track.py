# -*- coding: utf-8 -*-
"""Save the final (independent intrinsics, unconstrained pose) 1218g track."""
import os, json, cv2, numpy as np

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data"); OUT = os.path.join(BASE, "multimodal")
ind = json.load(open(os.path.join(OUT, "intrinsics_independent_final.json")))
rc = json.load(open(os.path.join(OUT, "dual_1218g_recalib_final.json")))
prim = rc["results"]["indep_free"]
KA = np.array(ind["pc"]["K"]); dA = np.array(ind["pc"]["dist"])
KB = np.array(ind["phone"]["K"]); dB = np.array(ind["phone"]["dist"])
R = np.array(prim["R"]); t = np.array(prim["t"]); dt = float(prim["dt"])
pcA = np.array([-35.0, 47.0, 28.9]); phB = np.array([-1.2, 19.7, 26.4])
BASELINE = float(np.linalg.norm(phB - pcA))
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)
tr = np.load(os.path.join(DATA, "dual_1218g_track.npz")); pr = np.load(os.path.join(DATA, "dual_1218g_pairs.npz"))
sel = pr["inlier"].astype(bool); T = pr["t"][sel] - tr["pc_fts"][0]
ok = np.isfinite(tr["pc_x"]) & (tr["pc_area"] >= 100) & (tr["pc_p"] > 0)
pct = tr["pc_fts"][ok] - tr["pc_fts"][0]
UA_raw = np.c_[tr["pc_x"][ok], tr["pc_y"][ok]]; UB_raw = np.c_[pr["uB"][sel], pr["vB"][sel]]

def und(K, d, pts):
    return cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, d, P=K).reshape(-1, 2)

UA = und(KA, dA, UA_raw); UB = und(KB, dB, UB_raw)
tt = T - dt
ua = np.interp(tt, pct, UA[:, 0]); va = np.interp(tt, pct, UA[:, 1])
dA_rays = np.c_[(ua - KA[0, 2]) / KA[0, 0], (va - KA[1, 2]) / KA[1, 1], np.ones(len(T))]; dA_rays /= np.linalg.norm(dA_rays, axis=1, keepdims=True)
dB_rays = np.c_[(UB[:, 0] - KB[0, 2]) / KB[0, 0], (UB[:, 1] - KB[1, 2]) / KB[1, 1], np.ones(len(T))]
dB_rays = dB_rays @ R.T; dB_rays /= np.linalg.norm(dB_rays, axis=1, keepdims=True)
X = np.zeros((len(T), 3)); dep = np.zeros((len(T), 2))
for i in range(len(T)):
    sA, sB = np.linalg.lstsq(np.c_[dA_rays[i], -dB_rays[i]], t, rcond=None)[0]
    X[i] = 0.5 * (sA * dA_rays[i] + t + sB * dB_rays[i]); dep[i] = sA, sB
good = (dep[:, 0] > 0) & (dep[:, 1] > 0)
W = pcA + (X[good] * BASELINE) @ R_A.T
times = tt[good]
step = np.linalg.norm(np.diff(W, axis=0), axis=1); speed = step / np.maximum(np.diff(times), 1e-6)
k = 5; pad = np.pad(W, ((k // 2, k // 2), (0, 0)), mode="edge")
sm = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(3)], axis=1)
stats = dict(
    n=int(len(T)), good=int(good.sum()), bbox_cm=[float(x) for x in (W.max(0) - W.min(0))],
    world_pct=[np.round(np.percentile(W, [5, 25, 50, 75, 95], axis=0), 2).tolist()],
    depthA_cm=[float(x) for x in np.percentile(dep[good, 0] * BASELINE, [5, 50, 95])],
    depthB_cm=[float(x) for x in np.percentile(dep[good, 1] * BASELINE, [5, 50, 95])],
    path_raw_cm=float(step.sum()), path_smooth_cm=float(np.linalg.norm(np.diff(sm, axis=0), axis=1).sum()),
    speed_p10_50_90=[float(x) for x in np.percentile(speed, [10, 50, 90])],
)
print(json.dumps(stats, ensure_ascii=False, indent=1))
np.savez(os.path.join(OUT, "dual_1218g_world_track_final.npz"), times=times, Xworld_cm=W,
         depthA_cm=dep[good, 0] * BASELINE, depthB_cm=dep[good, 1] * BASELINE,
         uA=ua[good], vA=va[good], uB=UB[good, 0], vB=UB[good, 1],
         fA=KA[0, 0], fB=KB[0, 0], R=R, t=t, dt=dt, baseline_cm=BASELINE, pcA=pcA, phB=phB)
json.dump(dict(primary="indep_free", model="intrinsics_independent_final.json",
               R=R.tolist(), t=t.tolist(), dt=dt, recalib=prim, world_stats=stats,
               world_track="dual_1218g_world_track_final.npz"),
          open(os.path.join(OUT, "dual_1218g_calib_final.json"), "w"), ensure_ascii=False, indent=1)
print("saved final track")
