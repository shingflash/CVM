# -*- coding: utf-8 -*-
"""Save the primary independent-intrinsics 1218g solution and world track, and
check the stability of the chosen fixed-pp/fixK3 intrinsic calibrations."""
import os, json, cv2, numpy as np

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data"); OUT = os.path.join(BASE, "multimodal")
ind = json.load(open(os.path.join(OUT, "intrinsics_independent_1218a.json")))
rc = json.load(open(os.path.join(OUT, "dual_1218g_recalib_indep.json")))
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
UA_raw = np.c_[tr["pc_x"][ok], tr["pc_y"][ok]]
UB_raw = np.c_[pr["uB"][sel], pr["vB"][sel]]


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
print("n", len(T), "good", int(good.sum()))
print("bbox", np.round(W.max(0) - W.min(0), 2).tolist())
print("world pct 5/25/50/75/95:", np.round(np.percentile(W, [5, 25, 50, 75, 95], axis=0), 2).tolist())
print("depthA 5/50/95", np.round(np.percentile(dep[good, 0] * BASELINE, [5, 50, 95]), 2).tolist())
print("depthB 5/50/95", np.round(np.percentile(dep[good, 1] * BASELINE, [5, 50, 95]), 2).tolist())
step = np.linalg.norm(np.diff(W, axis=0), axis=1); speed = step / np.maximum(np.diff(times), 1e-6)
k = 5; pad = np.pad(W, ((k // 2, k // 2), (0, 0)), mode="edge")
sm = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(3)], axis=1)
print("path raw/smooth", round(float(step.sum()), 2), round(float(np.linalg.norm(np.diff(sm, axis=0), axis=1).sum()), 2))
print("speed p10/50/90", np.round(np.percentile(speed, [10, 50, 90]), 2).tolist())
np.savez(os.path.join(OUT, "dual_1218g_world_track_final.npz"), times=times, Xworld_cm=W,
         depthA_cm=dep[good, 0] * BASELINE, depthB_cm=dep[good, 1] * BASELINE,
         uA=ua[good], vA=va[good], uB=UB[good, 0], vB=UB[good, 1],
         fA=KA[0, 0], fB=KB[0, 0], R=R, t=t, dt=dt, baseline_cm=BASELINE, pcA=pcA, phB=phB)
json.dump(dict(primary="indep_free (fixed independent intrinsics, no pose constraints)",
               intrinsics_file="intrinsics_independent_1218a.json",
               R=R.tolist(), t=t.tolist(), dt=dt,
               stats=prim, world_track="dual_1218g_world_track_final.npz"),
          open(os.path.join(OUT, "dual_1218g_calib_final.json"), "w"), ensure_ascii=False, indent=1)

# ---- stability of the chosen intrinsic models (fixed pp, k3=0) ----
PAT_flags = cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K3
# reload detections for both calibrations
pd = os.path.join(DATA, "phone_calib_phonecalib1218a"); pm = json.load(open(os.path.join(pd, "capture_meta.json")))
prow = [json.loads(l) for l in open(os.path.join(pd, "frames.jsonl")) if l.strip()]
pts = np.array([r["recv"] for r in prow]); selp = (pts >= pm["t_start"]) & (pts <= pm["t_end"])
ppat = tuple(pm["pattern_inner"]); pdet = []
for i in np.where(selp)[0]:
    im = cv2.imread(os.path.join(pd, prow[i]["file"])); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    okk, c = cv2.findChessboardCornersSB(g, ppat, None)
    if okk: pdet.append(c.reshape(-1, 2))
cd = os.path.join(DATA, "pc_calib_pccalib1218a"); cm = json.load(open(os.path.join(cd, "capture_meta.json")))
cpat = tuple(cm["pattern_inner"]); cfts = np.load(os.path.join(cd, "pc_fts.npy")); cdet = []
for i in range(0, len(cfts), 5):
    im = cv2.imread(os.path.join(cd, "f_%06d.jpg" % i)); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    okk, c = cv2.findChessboardCornersSB(g, cpat, None)
    if okk: cdet.append(c.reshape(-1, 2))

def cal(dets, pat, size, K0):
    objp = np.zeros((pat[0] * pat[1], 3), np.float32); objp[:, :2] = np.mgrid[0:pat[0], 0:pat[1]].T.reshape(-1, 2)
    op = [objp.copy() for _ in dets]; ip = [d.reshape(-1, 1, 2).astype(np.float32) for d in dets]
    rms, K, dist, *_ = cv2.calibrateCamera(op, ip, size, K0, None, flags=PAT_flags)
    return rms, K, dist

def status(name, dets, pat, size, K0):
    out = []
    for label, sub in [("all", dets), ("odd", dets[0::2]), ("even", dets[1::2]),
                       ("first", dets[:len(dets)//2]), ("second", dets[len(dets)//2:])]:
        rms, K, dist = cal(sub, pat, size, K0)
        out.append(dict(set=label, n=len(sub), rms=float(rms), fx=float(K[0, 0]), fy=float(K[1, 1]),
                        cx=float(K[0, 2]), cy=float(K[1, 2]), dist=dist.ravel().tolist()))
        print(name, label, "n", len(sub), "rms", round(float(rms), 3), "f", round(float(K[0, 0]), 1), round(float(K[1, 1]), 1))
    return out

stab = dict(flags="CALIB_FIX_PRINCIPAL_POINT|CALIB_FIX_K3",
            phone=status("phone", pdet, ppat, (640, 854), np.array([[680., 0, 320.], [0, 680., 427.], [0, 0, 1.]])),
            pc=status("pc", cdet, cpat, (640, 480), np.array([[660., 0, 320.], [0, 660., 240.], [0, 0, 1.]])))
json.dump(stab, open(os.path.join(OUT, "intrinsics_stability_1218a.json"), "w"), ensure_ascii=False, indent=1)
print("done")
