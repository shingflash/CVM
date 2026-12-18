import os, json
import numpy as np
import cv2
from scipy.optimize import least_squares

DATA = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
cxA, cyA, cxB, cyB = 320.0, 240.0, 320.0, 427.0

tr = np.load(os.path.join(DATA, "dual_1218g_track.npz"))
pr = np.load(os.path.join(DATA, "dual_1218g_pairs.npz"))
cal = json.load(open(os.path.join(OUT, "dual_1218g_calib_free.json")))
fA, fB = cal["fA"], cal["fB"]; R = np.array(cal["R"]); t = np.array(cal["t"]); dt = cal["dt"]

pc_fts, pc_x, pc_y, pc_area, pc_p = tr["pc_fts"], tr["pc_x"], tr["pc_y"], tr["pc_area"], tr["pc_p"]
sel = pr["inlier"].astype(bool)
T, UB, VB = pr["t"][sel] - pc_fts[0], pr["uB"][sel], pr["vB"][sel]
ok = np.isfinite(pc_x) & (pc_area >= 100) & (pc_p > 0)
pct = pc_fts[ok] - pc_fts[0]; pcx = pc_x[ok]; pcy = pc_y[ok]
ua = np.interp(T - dt, pct, pcx); va = np.interp(T - dt, pct, pcy)


def project(fA, fB, R, t, T, UB, VB, pct, pcx, pcy, dt):
    tt = T - dt
    ua = np.interp(tt, pct, pcx); va = np.interp(tt, pct, pcy)
    a = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(T))] @ R
    b = R.T @ t
    uo = UB - cxB; vo = VB - cyB
    c1 = uo * a[:, 2] - fB * a[:, 0]; d1 = uo * b[2] - fB * b[0]
    c2 = vo * a[:, 2] - fB * a[:, 1]; d2 = vo * b[2] - fB * b[1]
    s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
    q = s[:, None] * a - b[None, :]
    ub = cxB + fB * q[:, 0] / q[:, 2]; vb = cyB + fB * q[:, 1] / q[:, 2]
    err = np.hypot(ub - UB, vb - VB)
    return ua, va, s, err, ub, vb


ua2, va2, s, err, ub, vb = project(fA, fB, R, t, T, UB, VB, pct, pcx, pcy, dt)
print("calib recheck: n=%d med=%.3f mean=%.3f p90=%.3f neg=%d" % (len(T), np.median(err), err.mean(), np.percentile(err, 90), int((s <= 0).sum())))

# world track recheck
def triangulate(fA, fB, R, t, ua, va, ub, vb):
    dA = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(ua))]
    dA /= np.linalg.norm(dA, axis=1, keepdims=True)
    dB = np.c_[(ub - cxB) / fB, (vb - cyB) / fB, np.ones(len(ub))]
    dB = dB @ R.T
    dB /= np.linalg.norm(dB, axis=1, keepdims=True)
    X = np.zeros((len(ua), 3)); dep = np.zeros((len(ua), 2))
    for i in range(len(ua)):
        a, b = dA[i], dB[i]
        M = np.r_[np.c_[np.eye(3), -a], np.c_[np.eye(3), -b]]
        sol, *_ = np.linalg.lstsq(M, np.r_[np.zeros(3), t], rcond=None)
        X[i] = sol[:3]; dep[i] = sol[3], np.linalg.norm(sol[:3] - t)
    return X, dep

X, dep = triangulate(fA, fB, R, t, ua2, va2, UB, VB)
good = (dep[:, 0] > 0) & (dep[:, 1] > 0)
pcA = np.array([-35.0, 47.0, 28.9]); phB = np.array([-1.2, 19.7, 26.4])
baseline_cm = float(np.linalg.norm(phB - pcA))
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)
W = pcA + (X[good] * baseline_cm) @ R_A.T
dw = np.load(os.path.join(OUT, "dual_1218g_world_track.npz"))
W0 = dw["Xworld_cm"]
print("world recheck maxabs diff (mm):", np.abs(W - W0).max() * 10 if W.shape == W0.shape else "shape mismatch")
print("baseline_cm", baseline_cm, "good", int(good.sum()), "n", len(T))

# physical prior
pcB = phB
d = phB - pcA
R_B = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)
R_pred = R_A.T @ R_B
t_pred = R_A.T @ d / baseline_cm
w0 = cv2.Rodrigues(R_pred)[0].ravel()
theta_pred = np.arctan2(t_pred[2] / np.cos(np.arcsin(t_pred[1])), t_pred[0] / np.cos(np.arcsin(t_pred[1])))
phi_pred = np.arcsin(t_pred[1])
print("R_pred\n", np.round(R_pred, 4), "\nt_pred", np.round(t_pred, 4))
angR = np.degrees(np.arccos(np.clip((np.trace(R_P := (R @ R_pred.T)) - 1) / 2, -1, 1)))
print("angle(R, R_pred)=%.2f deg, angle(t,t_pred)=%.2f deg, axes angle=%.2f" % (
    np.degrees(np.arccos(np.clip((np.trace(R @ R_pred.T) - 1) / 2, -1, 1))),
    np.degrees(np.arccos(np.clip(t @ t_pred, -1, 1))),
    np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))

# residual terms of free solution (active penalties)
wa, wr = 1000.0, 500.0
print("penalty terms at free R: wa*R[2,2]=%.2f wr*R[0,1]=%.2f wr*R[2,1]=%.2f" % (wa * R[2, 2], wr * R[0, 1], wr * R[2, 1]))
print("pixel residual scale: median %.2f -> total approx %.1f" % (np.median(err), float(err.sum() * np.sqrt(2))))


def rod(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], float)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def residual_fixed(q):
    fA, fB, dt = np.exp(q[0]), np.exp(q[1]), q[2]
    _, _, s, err, _, _ = project(fA, fB, R_pred, t_pred, T, UB, VB, pct, pcx, pcy, dt)
    # emulate original residual: ub-UB, vb-VB, negative-depth penalty, plus prior terms (zero because R fixed)
    tt = T - dt
    ua = np.interp(tt, pct, pcx); va = np.interp(tt, pct, pcy)
    a = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(T))] @ R_pred
    b = R_pred.T @ t_pred
    uo = UB - cxB; vo = VB - cyB
    c1 = uo * a[:, 2] - fB * a[:, 0]; d1 = uo * b[2] - fB * b[0]
    c2 = vo * a[:, 2] - fB * a[:, 1]; d2 = vo * b[2] - fB * b[1]
    s2 = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
    qq = s2[:, None] * a - b[None, :]
    ub = cxB + fB * qq[:, 0] / qq[:, 2]; vb = cyB + fB * qq[:, 1] / qq[:, 2]
    return np.concatenate([ub - UB, vb - VB, np.where(s2 <= 0, 1000.0, 0.0)])


best = None
for f0 in (450, 600, 800, 1000, 1400):
    q0 = np.array([np.log(f0), np.log(f0), 0.16])
    r = least_squares(residual_fixed, q0, bounds=([np.log(150), np.log(150), 0.05], [np.log(3000), np.log(3000), 0.30]),
                      loss="soft_l1", f_scale=5.0, max_nfev=300)
    _, _, s, err, _, _ = project(np.exp(r.x[0]), np.exp(r.x[1]), R_pred, t_pred, T, UB, VB, pct, pcx, pcy, r.x[2])
    key = (int((s <= 0).sum()), float(np.median(err)), r.cost)
    print("fixed start f0=%d -> fA=%.1f fB=%.1f dt=%.4f neg=%d med=%.2f cost=%.1f" % (f0, np.exp(r.x[0]), np.exp(r.x[1]), r.x[2], key[0], key[1], r.cost))
    if best is None or key < best[0]:
        best = (key, r.x.copy())
print("BEST fixed:", np.exp(best[1][0]), np.exp(best[1][1]), best[1][2], best[0])

# path length with simple smoothing / noise proxy
Wg = W0
d1 = np.diff(Wg, axis=0)
step = np.linalg.norm(d1, axis=1)
print("step norm q10/50/90:", np.round(np.percentile(step, [10, 50, 90]), 2), "sum", round(float(step.sum()), 1))
# per-axis std
print("per-axis std (cm):", np.round(Wg.std(0), 2))
