# -*- coding: utf-8 -*-
"""Recalibrate the 1218g dual rig with fixed independent intrinsics from the
screen-checkerboard calibrations, optionally undistorting observations.

Also tests the no-constraint fit and re-evaluates the triangle-paper scale
anchor with each fit.
"""
import os, json
import numpy as np
import cv2
from scipy.optimize import least_squares

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "multimodal")
cxA0, cyA0, cxB0, cyB0 = 320.0, 240.0, 320.0, 427.0
pcA = np.array([-35.0, 47.0, 28.9]); phB = np.array([-1.2, 19.7, 26.4])
BASELINE = float(np.linalg.norm(phB - pcA))
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)
R_B = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)
R_pred = R_A.T @ R_B
t_pred = R_A.T @ (phB - pcA) / BASELINE
w0 = cv2.Rodrigues(R_pred)[0].ravel()
theta_pred = np.arctan2(t_pred[2] / np.cos(np.arcsin(t_pred[1])), t_pred[0] / np.cos(np.arcsin(t_pred[1])))
phi_pred = np.arcsin(t_pred[1])
KNOWN_SHORT_CM = 7.15

tr = np.load(os.path.join(DATA, "dual_1218g_track.npz"))
pr = np.load(os.path.join(DATA, "dual_1218g_pairs.npz"))
sel = pr["inlier"].astype(bool)
T = pr["t"][sel] - tr["pc_fts"][0]
UA_raw = tr["pc_x"][np.isfinite(tr["pc_x"]) & (tr["pc_area"] >= 100) & (tr["pc_p"] > 0)]
VA_raw = tr["pc_y"][np.isfinite(tr["pc_x"]) & (tr["pc_area"] >= 100) & (tr["pc_p"] > 0)]
pct = tr["pc_fts"][np.isfinite(tr["pc_x"]) & (tr["pc_area"] >= 100) & (tr["pc_p"] > 0)] - tr["pc_fts"][0]
UB_raw = pr["uB"][sel]; VB_raw = pr["vB"][sel]
anchor = json.load(open(os.path.join(OUT, "dual_anchor1218g_scale.json")))
apairs = anchor["pairs"]


def rod(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], float)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def make_pose(q):
    R = rod(q[0:3]); theta, phi, dt = q[3], q[4], q[5]
    t = np.array([np.cos(phi) * np.cos(theta), np.sin(phi), np.cos(phi) * np.sin(theta)])
    return R, t, dt


def undistort_px(K, dist, pts):
    if len(pts) == 0:
        return pts.copy()
    p = cv2.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), K, dist, P=K)
    return p.reshape(-1, 2)


def run_fit(name, K_A, dist_A, K_B, dist_B, wa, wr):
    fxB, fyB = float(K_B[0, 0]), float(K_B[1, 1]); cxB, cyB = float(K_B[0, 2]), float(K_B[1, 2])
    fxB_inv = 1.0 / fxB; fyB_inv = 1.0 / fyB
    # undistort observations
    UA = undistort_px(K_A, dist_A, np.c_[UA_raw, VA_raw])
    UA_pts = (UA[:, 0], UA[:, 1])
    UB = undistort_px(K_B, dist_B, np.c_[UB_raw, VB_raw])
    UBx, VBy = UB[:, 0], UB[:, 1]

    def residual(q):
        R, t, dt = make_pose(q)
        tt = T - dt
        ua = np.interp(tt, pct, UA_pts[0]); va = np.interp(tt, pct, UA_pts[1])
        # NOTE: use the *undistorted* principal point/focal of camera A
        raysA = np.c_[(ua - K_A[0, 2]) / K_A[0, 0], (va - K_A[1, 2]) / K_A[1, 1], np.ones(len(T))]
        a = raysA @ R
        b = R.T @ t
        uo = UBx - cxB; vo = VBy - cyB
        c1 = uo * a[:, 2] - fxB * a[:, 0]; d1 = uo * b[2] - fxB * b[0]
        c2 = vo * a[:, 2] - fyB * a[:, 1]; d2 = vo * b[2] - fyB * b[1]
        s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
        qv = s[:, None] * a - b[None, :]
        ub = cxB + fxB * qv[:, 0] / qv[:, 2]; vb = cyB + fyB * qv[:, 1] / qv[:, 2]
        res = [np.atleast_1d(ub - UBx), np.atleast_1d(vb - VBy),
               np.atleast_1d(np.where(s <= 0, 1000.0, 0.0))]
        if wa or wr:
            res += [np.atleast_1d(wa * R[2, 2]), np.atleast_1d(wr * R[0, 1]), np.atleast_1d(wr * R[2, 1])]
        return np.concatenate(res)

    # multi-start: same physical-prior grid plus the previously fitted pose
    starts = []
    for th0 in (theta_pred, theta_pred - 0.3, theta_pred + 0.3, 2.0):
        for ph0 in (phi_pred, 0.0, 0.2):
            starts.append(np.r_[w0, th0, ph0, 0.16])
    old = json.load(open(os.path.join(OUT, "dual_1218g_calib_free.json")))
    Rold = np.array(old["R"]); told = np.array(old["t"])
    thold = np.arctan2(told[2] / np.cos(np.arcsin(np.clip(told[1], -1, 1))),
                       told[0] / np.cos(np.arcsin(np.clip(told[1], -1, 1))))
    phold = np.arcsin(np.clip(told[1], -1, 1))
    starts.append(np.r_[cv2.Rodrigues(Rold)[0].ravel(), thold, phold, old["dt"]])
    lb = np.r_[w0 - 0.45, -np.pi, -0.6, 0.05]
    ub_ = np.r_[w0 + 0.45, np.pi, 0.6, 0.30]
    best = None
    for q0 in starts:
        q0 = np.clip(q0, lb + 1e-6, ub_ - 1e-6)
        r = least_squares(residual, q0, bounds=(lb, ub_), loss="soft_l1", f_scale=5.0, max_nfev=500)
        R, t, dt = make_pose(r.x)
        err = residual(r.x)
        # only pixel residuals count for the median
        tt = T - dt
        ua = np.interp(tt, pct, UA_pts[0]); va = np.interp(tt, pct, UA_pts[1])
        a = np.c_[(ua - K_A[0, 2]) / K_A[0, 0], (va - K_A[1, 2]) / K_A[1, 1], np.ones(len(T))] @ R
        b = R.T @ t; uo = UBx - cxB; vo = VBy - cyB
        c1 = uo * a[:, 2] - fxB * a[:, 0]; d1 = uo * b[2] - fxB * b[0]
        c2 = vo * a[:, 2] - fyB * a[:, 1]; d2 = vo * b[2] - fyB * b[1]
        s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
        qv = s[:, None] * a - b[None, :]
        ub = cxB + fxB * qv[:, 0] / qv[:, 2]; vb = cyB + fyB * qv[:, 1] / qv[:, 2]
        er = np.hypot(ub - UBx, vb - VBy)
        key = (int((s <= 0).sum()), float(np.median(er)), r.cost)
        if best is None or key < best[0]:
            best = (key, r.x.copy(), r.cost, er, s)
    key, q, cost, er, s = best
    R, t, dt = make_pose(q)
    angR = float(np.degrees(np.arccos(np.clip((np.trace(R @ R_pred.T) - 1) / 2, -1, 1))))
    # world track using independent-depth triangulation
    tt = T - dt
    ua = np.interp(tt, pct, UA_pts[0]); va = np.interp(tt, pct, UA_pts[1])
    dA = np.c_[(ua - K_A[0, 2]) / K_A[0, 0], (va - K_A[1, 2]) / K_A[1, 1], np.ones(len(T))]
    dA /= np.linalg.norm(dA, axis=1, keepdims=True)
    dB = np.c_[(UBx - K_B[0, 2]) / K_B[0, 0], (VBy - K_B[1, 2]) / K_B[1, 1], np.ones(len(T))]
    dB = dB @ R.T; dB /= np.linalg.norm(dB, axis=1, keepdims=True)
    X = np.zeros((len(T), 3)); dep = np.zeros((len(T), 2))
    for i in range(len(T)):
        sA, sB = np.linalg.lstsq(np.c_[dA[i], -dB[i]], t, rcond=None)[0]
        X[i] = 0.5 * (sA * dA[i] + t + sB * dB[i]); dep[i] = sA, sB
    good = (dep[:, 0] > 0) & (dep[:, 1] > 0)
    W = pcA + (X[good] * BASELINE) @ R_A.T
    step = np.linalg.norm(np.diff(W, axis=0), axis=1)
    speed = step / np.maximum(np.diff(T[good]), 1e-6)
    k = 5; pad = np.pad(W, ((k // 2, k // 2), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(3)], axis=1)
    smooth_path = float(np.linalg.norm(np.diff(sm, axis=0), axis=1).sum())

    # scale anchor: undistort the two visible top corners and triangulate with this pose
    alens = []
    for p in apairs:
        a1 = undistort_px(K_A, dist_A, np.array([p["tl_a"]]))[0]
        a2 = undistort_px(K_A, dist_A, np.array([p["tr_a"]]))[0]
        b1 = undistort_px(K_B, dist_B, np.array([p["tl_b"]]))[0]
        b2 = undistort_px(K_B, dist_B, np.array([p["tr_b"]]))[0]
        Xs = []
        for pa, pb in [(a1, b1), (a2, b2)]:
            rA = np.array([(pa[0] - K_A[0, 2]) / K_A[0, 0], (pa[1] - K_A[1, 2]) / K_A[1, 1], 1.0]); rA /= np.linalg.norm(rA)
            rB = np.array([(pb[0] - K_B[0, 2]) / K_B[0, 0], (pb[1] - K_B[1, 2]) / K_B[1, 1], 1.0]) @ R.T; rB /= np.linalg.norm(rB)
            sA, sB = np.linalg.lstsq(np.c_[rA, -rB], t, rcond=None)[0]
            Xs.append(0.5 * (sA * rA + t + sB * rB))
        alens.append(float(np.linalg.norm(Xs[0] - Xs[1]) * BASELINE))
    res = dict(name=name, n=int(len(T)), good=int(good.sum()), R=R.tolist(), t=t.tolist(), dt=float(dt),
               angR_deg=angR, med=float(np.median(er)), mean=float(er.mean()), p90=float(np.percentile(er, 90)),
               neg=int((s <= 0).sum()), cost=float(cost),
               bbox_cm=[float(x) for x in (W.max(0) - W.min(0))],
               path_raw_cm=float(step.sum()), path_smooth_cm=smooth_path,
               speed_p10_50_90=[float(np.percentile(speed, q)) for q in (10, 50, 90)],
               depthA_cm=[float(np.percentile(dep[good, 0] * BASELINE, q)) for q in (5, 50, 95)],
               depthB_cm=[float(np.percentile(dep[good, 1] * BASELINE, q)) for q in (5, 50, 95)],
               anchor_short_cm=dict(med=float(np.median(alens)), min=float(min(alens)), max=float(max(alens))),
               anchor_short_ratio=float(np.median(alens) / KNOWN_SHORT_CM))
    print("%-20s med=%.2f angR=%.2f bbox=%s path=%.1f anchor=%.3f (%+.1f%%)" % (
        name, res["med"], angR, np.round(res["bbox_cm"], 1), res["path_raw_cm"],
        res["anchor_short_cm"]["med"], (res["anchor_short_ratio"] - 1) * 100))
    return res, W, good, T


ind = json.load(open(os.path.join(OUT, "intrinsics_independent_final.json")))
KA_i = np.array(ind["pc"]["K"]); dA_i = np.array(ind["pc"]["dist"])
KB_i = np.array(ind["phone"]["K"]); dB_i = np.array(ind["phone"]["dist"])
# old model for code validation
KA_o = np.array([[660.2, 0, 320.0], [0, 660.2, 240.0], [0, 0, 1.0]])
KB_o = np.array([[676.1, 0, 320.0], [0, 676.1, 427.0], [0, 0, 1.0]])
zero = np.zeros(5)

results = {}
results["indep_soft"] = run_fit("indep_soft", KA_i, dA_i, KB_i, dB_i, 1000.0, 500.0)[0]
results["indep_free"] = run_fit("indep_free", KA_i, dA_i, KB_i, dB_i, 0.0, 0.0)[0]
results["old_soft_check"] = run_fit("old_soft_check", KA_o, zero, KB_o, zero, 1000.0, 500.0)[0]
json.dump(dict(model_file="intrinsics_independent_final.json", results=results),
          open(os.path.join(OUT, "dual_1218g_recalib_final.json"), "w"), ensure_ascii=False, indent=1)
# save the primary world track for this fit
res, W, good, T = run_fit("indep_soft_track", KA_i, dA_i, KB_i, dB_i, 1000.0, 500.0)
np.savez(os.path.join(OUT, "dual_1218g_world_track_indep.npz"), times=T[good], Xworld_cm=W)
print("saved", os.path.join(OUT, "dual_1218g_recalib_final.json"))
