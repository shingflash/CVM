# A 独立复核 v2：固定棋盘格内参后的 1218g 重标定 + 尺度锚 + 内参漂移敏感性
# 只读 B 的数据/标定结果；拟合与统计独立实现。
import os, json
import numpy as np
import cv2
from scipy.optimize import least_squares

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data"); OUT = os.path.join(BASE, "multimodal")
pcA = np.array([-35.0, 47.0, 28.9]); phB = np.array([-1.2, 19.7, 26.4])
BASELINE = float(np.linalg.norm(phB - pcA))
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)
R_B = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)
R_prior = R_A.T @ R_B
t_prior = R_A.T @ (phB - pcA) / BASELINE
w_prior = cv2.Rodrigues(R_prior)[0].ravel()
theta_prior = float(np.arctan2(t_prior[2] / np.cos(np.arcsin(t_prior[1])), t_prior[0] / np.cos(np.arcsin(t_prior[1]))))
phi_prior = float(np.arcsin(t_prior[1]))
KNOWN = 7.15

tr = np.load(os.path.join(DATA, "dual_1218g_track.npz"))
pr = np.load(os.path.join(DATA, "dual_1218g_pairs.npz"))
sel = pr["inlier"].astype(bool)
T = pr["t"][sel] - tr["pc_fts"][0]
ok = np.isfinite(tr["pc_x"]) & (tr["pc_area"] >= 100) & (tr["pc_p"] > 0)
pct = tr["pc_fts"][ok] - tr["pc_fts"][0]
PC_RAW = np.c_[tr["pc_x"][ok], tr["pc_y"][ok]]
PH_RAW = np.c_[pr["uB"][sel], pr["vB"][sel]]
anchor = json.load(open(os.path.join(OUT, "dual_anchor1218g_scale.json")))
ind = json.load(open(os.path.join(OUT, "intrinsics_independent_final.json")))
rc = json.load(open(os.path.join(OUT, "dual_1218g_recalib_final.json")))


def rod(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], float)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def und(K, d, pts):
    return cv2.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), np.asarray(K, np.float64),
                               np.asarray(d, np.float64), P=np.asarray(K, np.float64)).reshape(-1, 2)


def fit(KA, dA, KB, dB, starts, label=""):
    UA = und(KA, dA, PC_RAW); UB = und(KB, dB, PH_RAW)
    fxB, fyB, cxB, cyB = float(KB[0, 0]), float(KB[1, 1]), float(KB[0, 2]), float(KB[1, 2])
    fxB_inv = 1.0 / fxB; fyB_inv = 1.0 / fyB

    def pix(q):
        R = rod(q[0:3]); th, ph, dt = q[3], q[4], q[5]
        t = np.array([np.cos(ph) * np.cos(th), np.sin(ph), np.cos(ph) * np.sin(th)])
        tt = T - dt
        ua = np.interp(tt, pct, UA[:, 0]); va = np.interp(tt, pct, UA[:, 1])
        rays = np.c_[(ua - KA[0, 2]) / KA[0, 0], (va - KA[1, 2]) / KA[1, 1], np.ones(len(T))]
        a = rays @ R
        b = R.T @ t
        uo = UB[:, 0] - cxB; vo = UB[:, 1] - cyB
        c1 = uo * a[:, 2] - fxB * a[:, 0]; d1 = uo * b[2] - fxB * b[0]
        c2 = vo * a[:, 2] - fyB * a[:, 1]; d2 = vo * b[2] - fyB * b[1]
        s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
        qv = s[:, None] * a - b[None, :]
        ub = cxB + fxB * qv[:, 0] / qv[:, 2]; vb = cyB + fyB * qv[:, 1] / qv[:, 2]
        return R, t, dt, s, rays, ua, va, ub, vb

    def res(q):
        R, t, dt, s, rays, ua, va, ub, vb = pix(q)
        return np.concatenate([ub - UB[:, 0], vb - UB[:, 1], np.where(s <= 0, 1000.0, 0.0)])

    lb = np.r_[w_prior - 0.45, -np.pi, -0.6, 0.05]
    ub_ = np.r_[w_prior + 0.45, np.pi, 0.6, 0.30]
    best = None
    for q0 in starts:
        q0 = np.clip(q0, lb + 1e-6, ub_ - 1e-6)
        r = least_squares(res, q0, bounds=(lb, ub_), loss="soft_l1", f_scale=5.0, max_nfev=500)
        R, t, dt, s, rays, ua, va, ub, vb = pix(r.x)
        er = np.hypot(ub - UB[:, 0], vb - UB[:, 1])
        key = (int((s <= 0).sum()), float(np.median(er)), float(r.cost))
        if best is None or key < best[0]:
            best = (key, r.x.copy(), r.cost, R, t, dt, s, ua, va, er)
    key, q, cost, R, t, dt, s, ua, va, er = best
    angR = float(np.degrees(np.arccos(np.clip((np.trace(R @ R_prior.T) - 1) / 2, -1, 1))))
    # independent-depth triangulation
    dA_rays = np.c_[(ua - KA[0, 2]) / KA[0, 0], (va - KA[1, 2]) / KA[1, 1], np.ones(len(T))]
    dA_rays /= np.linalg.norm(dA_rays, axis=1, keepdims=True)
    dB_rays = np.c_[(UB[:, 0] - KB[0, 2]) / KB[0, 0], (UB[:, 1] - KB[1, 2]) / KB[1, 1], np.ones(len(T))]
    dB_rays = dB_rays @ R.T; dB_rays /= np.linalg.norm(dB_rays, axis=1, keepdims=True)
    X = np.zeros((len(T), 3)); dep = np.zeros((len(T), 2))
    for i in range(len(T)):
        sA, sB = np.linalg.lstsq(np.c_[dA_rays[i], -dB_rays[i]], t, rcond=None)[0]
        X[i] = 0.5 * (sA * dA_rays[i] + t + sB * dB_rays[i]); dep[i] = sA, sB
    good = (dep[:, 0] > 0) & (dep[:, 1] > 0)
    W = pcA + (X[good] * BASELINE) @ R_A.T
    step = np.linalg.norm(np.diff(W, axis=0), axis=1)
    k = 5; pad = np.pad(W, ((k // 2, k // 2), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(3)], axis=1)
    smooth = float(np.linalg.norm(np.diff(sm, axis=0), axis=1).sum())
    alens = []
    for p in anchor["pairs"]:
        aa = und(KA, dA, np.array([p["tl_a"], p["tr_a"]]))
        bb = und(KB, dB, np.array([p["tl_b"], p["tr_b"]]))
        Xs = []
        for pa, pb in zip(aa, bb):
            rA = np.array([(pa[0] - KA[0, 2]) / KA[0, 0], (pa[1] - KA[1, 2]) / KA[1, 1], 1.0]); rA /= np.linalg.norm(rA)
            rB = np.array([(pb[0] - KB[0, 2]) / KB[0, 0], (pb[1] - KB[1, 2]) / KB[1, 1], 1.0]) @ R.T; rB /= np.linalg.norm(rB)
            sA, sB = np.linalg.lstsq(np.c_[rA, -rB], t, rcond=None)[0]
            Xs.append(0.5 * (sA * rA + t + sB * rB))
        alens.append(float(np.linalg.norm(Xs[0] - Xs[1]) * BASELINE))
    out = dict(label=label, neg=key[0], med=float(np.median(er)), mean=float(er.mean()),
               p90=float(np.percentile(er, 90)), cost=float(cost), R22=float(R[2, 2]),
               angR=angR, dt=dt, t=t.tolist(), R=R.tolist(),
               bbox=[float(x) for x in W.max(0) - W.min(0)], raw=float(step.sum()), smooth=smooth,
               anchor_med=float(np.median(alens)), anchor_min=float(min(alens)), anchor_max=float(max(alens)),
               W=W, times=T[good], dep=dep[good], UA=UA, UB=UB)
    print("%-28s med %.2f R22 %.4f angR %.2f dt %.4f bbox %s raw %.1f anchor %.3f [%.3f,%.3f]" % (
        label, out["med"], out["R22"], out["angR"], dt, np.round(out["bbox"], 1), out["raw"],
        out["anchor_med"], out["anchor_min"], out["anchor_max"]))
    return out


# starts: prior grid + old fit + final fit
starts = []
for th0 in (theta_prior, theta_prior - 0.3, theta_prior + 0.3, 2.0):
    for ph0 in (phi_prior, 0.0, 0.2):
        starts.append(np.r_[w_prior, th0, ph0, 0.16])
oldc = json.load(open(os.path.join(OUT, "dual_1218g_calib_free.json")))
for src in (oldc, rc["results"]["indep_free"]):
    Rsrc = np.array(src["R"]); tsrc = np.array(src["t"])
    th = np.arctan2(tsrc[2] / np.cos(np.arcsin(np.clip(tsrc[1], -1, 1))),
                    tsrc[0] / np.cos(np.arcsin(np.clip(tsrc[1], -1, 1))))
    ph = np.arcsin(np.clip(tsrc[1], -1, 1))
    starts.append(np.r_[cv2.Rodrigues(Rsrc)[0].ravel(), th, ph, src["dt"]])

KA = np.array(ind["pc"]["K"]); dA = np.array(ind["pc"]["dist"])
KB = np.array(ind["phone"]["K"]); dB = np.array(ind["phone"]["dist"])
main = fit(KA, dA, KB, dB, starts, "final(K independent)")

# compare with saved final npz
wp = np.load(os.path.join(OUT, "dual_1218g_world_track_final.npz"))
print("npz keys", list(wp.keys()), wp["Xworld_cm"].shape, main["W"].shape)
if wp["Xworld_cm"].shape == main["W"].shape:
    print("max diff vs saved final npz mm", float(np.max(np.abs(wp["Xworld_cm"] - main["W"])) * 10))
print("saved indep_free med", rc["results"]["indep_free"]["med"], "R22", rc["results"]["indep_free"]["R"][2][2],
      "anchor", rc["results"]["indep_free"]["anchor_short_cm"])

# sensitivity to intrinsic split/model variants
variants = []
P = ind["pc"]; Q = ind["phone"]


def K_from_s(st):
    return np.array([[st["fx"], 0.0, st["cx"]], [0.0, st["fy"], st["cy"]], [0.0, 0.0, 1.0]])


variants.append(("PC_first_half + PH_final", K_from_s(P["stability"]["first_half"]),
                 np.array(P["stability"]["first_half"]["dist"]), KB, dB))
variants.append(("PC_second_half + PH_final", K_from_s(P["stability"]["second_half"]),
                 np.array(P["stability"]["second_half"]["dist"]), KB, dB))
variants.append(("PC_final + PH_first_half", KA, dA,
                 K_from_s(Q["stability"]["first_half"]), np.array(Q["stability"]["first_half"]["dist"])))
variants.append(("PC_final + PH_second_half", KA, dA,
                 K_from_s(Q["stability"]["second_half"]), np.array(Q["stability"]["second_half"]["dist"])))
variants.append(("PC_freepp + PH_final", np.array(P["free_pp"]["K"]), np.array(P["free_pp"]["dist"]), KB, dB))
variants.append(("PC_final + PH_freepp", KA, dA, np.array(Q["free_pp"]["K"]), np.array(Q["free_pp"]["dist"])))
variants.append(("both_freepp", np.array(P["free_pp"]["K"]), np.array(P["free_pp"]["dist"]),
                 np.array(Q["free_pp"]["K"]), np.array(Q["free_pp"]["dist"])))
for label, ka, da, kb, db in variants:
    fit(ka, da, kb, db, starts, label)
print("DONE")
