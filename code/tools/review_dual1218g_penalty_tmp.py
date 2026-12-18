import os, json
import numpy as np
import cv2
from scipy.optimize import least_squares

DATA = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
cxA, cyA, cxB, cyB = 320.0, 240.0, 320.0, 427.0
tr = np.load(os.path.join(DATA, "dual_1218g_track.npz"))
pr = np.load(os.path.join(DATA, "dual_1218g_pairs.npz"))
sel = pr["inlier"].astype(bool)
T = pr["t"][sel] - tr["pc_fts"][0]; UB = pr["uB"][sel]; VB = pr["vB"][sel]
ok = np.isfinite(tr["pc_x"]) & (tr["pc_area"] >= 100) & (tr["pc_p"] > 0)
pctrel = tr["pc_fts"][ok] - tr["pc_fts"][0]; pcx = tr["pc_x"][ok]; pcy = tr["pc_y"][ok]

pcA = np.array([-35.0, 47.0, 28.9]); phB = np.array([-1.2, 19.7, 26.4])
baseline_cm = float(np.linalg.norm(phB - pcA))
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)
d = phB - pcA
R_B = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)
R_pred = R_A.T @ R_B; t_pred = R_A.T @ d / baseline_cm
w0 = cv2.Rodrigues(R_pred)[0].ravel()
theta_pred = np.arctan2(t_pred[2] / np.cos(np.arcsin(t_pred[1])), t_pred[0] / np.cos(np.arcsin(t_pred[1])))
phi_pred = np.arcsin(t_pred[1])


def rod(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], float)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def make_pose(p):
    fA, fB = np.exp(p[0]), np.exp(p[1])
    R = rod(p[2:5]); th, ph, dt = p[5], p[6], p[7]
    t = np.array([np.cos(ph) * np.cos(th), np.sin(ph), np.cos(ph) * np.sin(th)])
    return fA, fB, R, t, dt


def reproj(p, T, UB, VB, pctrel, pcx, pcy):
    fA, fB, R, t, dt = make_pose(p)
    tt = T - dt
    ua = np.interp(tt, pctrel, pcx); va = np.interp(tt, pctrel, pcy)
    a = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(T))] @ R
    b = R.T @ t
    uo = UB - cxB; vo = VB - cyB
    c1 = uo * a[:, 2] - fB * a[:, 0]; d1 = uo * b[2] - fB * b[0]
    c2 = vo * a[:, 2] - fB * a[:, 1]; d2 = vo * b[2] - fB * b[1]
    s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
    q = s[:, None] * a - b[None, :]
    ub = cxB + fB * q[:, 0] / q[:, 2]; vb = cyB + fB * q[:, 1] / q[:, 2]
    return np.hypot(ub - UB, vb - VB), s, R, t


def fit(T, UB, VB, pctrel, pcx, pcy, wa, wr, wrot):
    def residual(p):
        err, s, R, t = reproj(p, T, UB, VB, pctrel, pcx, pcy)
        # need signed residuals, recompute
        fA, fB, R, t, dt = make_pose(p)
        tt = T - dt
        ua = np.interp(tt, pctrel, pcx); va = np.interp(tt, pctrel, pcy)
        a = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(T))] @ R
        b = R.T @ t
        uo = UB - cxB; vo = VB - cyB
        c1 = uo * a[:, 2] - fB * a[:, 0]; d1 = uo * b[2] - fB * b[0]
        c2 = vo * a[:, 2] - fB * a[:, 1]; d2 = vo * b[2] - fB * b[1]
        ss = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
        q = ss[:, None] * a - b[None, :]
        ub = cxB + fB * q[:, 0] / q[:, 2]; vb = cyB + fB * q[:, 1] / q[:, 2]
        res = [ub - UB, vb - VB, np.where(ss <= 0, 1000.0, 0.0),
               np.atleast_1d(wa * R[2, 2]), np.atleast_1d(wr * R[0, 1]), np.atleast_1d(wr * R[2, 1])]
        if wrot > 0:
            res.append(np.atleast_1d(wrot * (p[2:5] - w0)))
        return np.concatenate(res)
    lb = [np.log(150), np.log(150)] + list(w0 - 0.45) + [-np.pi, -0.6, 0.05]
    ub = [np.log(3000), np.log(3000)] + list(w0 + 0.45) + [np.pi, 0.6, 0.30]
    best = None
    for f0 in (450, 600, 800, 1000):
        for th0 in (theta_pred, theta_pred - 0.3, theta_pred + 0.3, 2.0):
            for ph0 in (phi_pred, 0.0, 0.2):
                p0 = np.r_[np.log(f0), np.log(f0), w0, th0, ph0, 0.16]
                p0 = np.clip(p0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
                try:
                    r = least_squares(residual, p0, bounds=(lb, ub), loss="soft_l1", f_scale=5.0, max_nfev=300)
                except Exception as e:
                    continue
                err, s, R, t = reproj(r.x, T, UB, VB, pctrel, pcx, pcy)
                key = (int((s <= 0).sum()), float(np.median(err)), r.cost)
                if best is None or key < best[0]:
                    best = (key, r.x.copy(), r.cost)
    return best


for (wa, wr, wrot) in [(1000.0, 500.0, 0.0), (1000.0, 0.0, 0.0), (0.0, 500.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 2.0)]:
    best = fit(T, UB, VB, pctrel, pcx, pcy, wa, wr, wrot)
    key, p, cost = best
    fA, fB, R, t, dt = make_pose(p)
    err, s, R2, t2 = reproj(p, T, UB, VB, pctrel, pcx, pcy)
    ang = np.degrees(np.arccos(np.clip((np.trace(R @ R_pred.T) - 1) / 2, -1, 1)))
    print("wa=%g wr=%g wrot=%g -> fA=%.1f fB=%.1f dt=%.4f med=%.2f mean=%.2f p90=%.2f neg=%d angR=%.2f R22=%.4f R01=%.4f R21=%.4f cost=%.0f" % (
        wa, wr, wrot, fA, fB, dt, np.median(err), err.mean(), np.percentile(err, 90), int((s <= 0).sum()), ang, R[2, 2], R[0, 1], R[2, 1], cost))
