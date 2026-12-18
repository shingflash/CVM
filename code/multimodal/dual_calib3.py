import os, json, time, itertools
import numpy as np, cv2
from scipy.optimize import least_squares

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
d = np.load(os.path.join(BASE, "dual_pairs_clean.npz"))
T = d["t"]; UA = d["uA"]; VA = d["vA"]; UB = d["uB"]; VB = d["vB"]
track = np.load(os.path.join(BASE, "dual_track_pairs.npz"))
gp = track["pc_fts"]; gx = track["pc_x"]; gy = track["pc_y"]; ga = track["pc_area"]
ok = np.isfinite(gx) & (ga >= 100)
pc_t = gp[ok]; pc_x = gx[ok]; pc_y = gy[ok]
t0 = T[0]
T_rel = T - t0
pc_t_rel = pc_t - t0
W_A, H_A = 640, 480; W_B, H_B = 640, 854
cxA, cyA = W_A / 2, H_A / 2; cxB, cyB = W_B / 2, H_B / 2

def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], float)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)

def residuals(params, idx, uB, vB, dt_override=None):
    fA = np.exp(params[0]); fB = np.exp(params[1])
    R = rodrigues(params[2:5])
    theta, phi = params[5], params[6]
    t = np.array([np.cos(phi) * np.cos(theta), np.sin(phi), np.cos(phi) * np.sin(theta)])
    dt = params[7] if dt_override is None else dt_override
    tt = T_rel[idx] - dt
    uAi = np.interp(tt, pc_t_rel, pc_x)
    vAi = np.interp(tt, pc_t_rel, pc_y)
    xA = (uAi - cxA) / fA; yA = (vAi - cyA) / fA
    r = np.stack([xA, yA, np.ones_like(xA)], axis=1)
    a = r @ R  # R^T r
    b = R.T @ t
    uo = uB[idx] - cxB; vo = vB[idx] - cyB
    c1 = uo * a[:, 2] - fB * a[:, 0]; d1 = uo * b[2] - fB * b[0]
    c2 = vo * a[:, 2] - fB * a[:, 1]; d2 = vo * b[2] - fB * b[1]
    s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
    q = s[:, None] * a - b[None, :]
    z = q[:, 2]
    z = np.where(np.abs(z) < 1e-6, np.sign(z) * 1e-6 + 1e-9, z)
    uBp = cxB + fB * q[:, 0] / z
    vBp = cyB + fB * q[:, 1] / z
    res = np.stack([uBp - uo, vBp - vo], axis=1).ravel()
    return res

def err_of(params, idx, uB=None, vB=None):
    if uB is None: uB = UB
    if vB is None: vB = VB
    r = residuals(params, idx, uB, vB)
    return np.sqrt((r.reshape(-1, 2) ** 2).sum(1))

def main():
    # initial inliers via F with offset 0.15
    uAi = np.interp(T_rel - 0.15, pc_t_rel, pc_x); vAi = np.interp(T_rel - 0.15, pc_t_rel, pc_y)
    A2 = np.c_[uAi, vAi]; B = np.c_[UB, VB]
    F, m = cv2.findFundamentalMat(A2, B, cv2.FM_RANSAC, 8.0, 0.9999, 5000)
    m = m.ravel() > 0
    l2 = (F @ np.c_[A2, np.ones(len(A2))].T).T
    e = np.abs(np.sum(np.c_[B, np.ones(len(B))] * l2, 1)) / (np.hypot(l2[:, 0], l2[:, 1]) + 1e-9)
    # stricter: keep err<8 & P>0
    sel = np.where(m & (e < 12))[0]
    print("F inliers", sel.size, "of", len(T), "epi med", np.median(e[sel]) if sel.size else -1)
    # Try fit on selected inliers
    best = None
    starts = []
    for sign in (1, -1):
        for roll in (False, True):
            zb = np.array([sign, 0, 0.0]); yb = np.array([0, -1.0 if roll else 1.0, 0.0]); xb = np.cross(yb, zb)
            R0 = np.column_stack([xb, yb, zb])
            w0 = cv2.Rodrigues(R0)[0].ravel()
            for theta0 in (0.0, 1.2, -1.2, 2.4, -2.4):
                starts.append((w0, theta0))
    # add identity-ish?
    t_start = time.time()
    for (w0, theta0) in starts:
        for fA0, fB0 in [(400, 500), (600, 700)]:
            p0 = np.r_[np.log(fA0), np.log(fB0), w0, theta0, 0.0, 0.15]
            lb = [np.log(100), np.log(100), -np.pi, -np.pi, -np.pi, -np.pi, -1.0, -0.2]
            ub = [np.log(3000), np.log(3000), np.pi, np.pi, np.pi, np.pi, 1.0, 0.4]
            p0 = np.clip(p0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
            res = least_squares(residuals, p0, args=(sel, UB, VB), bounds=(lb, ub),
                                loss="soft_l1", f_scale=3.0, max_nfev=200)
            e2 = err_of(res.x, sel)
            score = float(np.median(e2))
            if best is None or score < best[0]:
                best = (score, res, p0)
                print("new best med=%.2f fA=%.1f fB=%.1f dt=%.3f w=%s th=%.2f ph=%.2f cost=%.1f" % (
                    score, np.exp(res.x[0]), np.exp(res.x[1]), res.x[7], np.round(res.x[2:5], 3), res.x[5], res.x[6], res.cost), flush=True)
    print("elapsed", time.time() - t_start)
    score, res, p0 = best
    x = res.x
    # refine all points with robust loss and iterate inlier filter
    for it in range(4):
        err = err_of(x, np.arange(len(T)))
        inl = err < max(10.0, np.percentile(err, 75))
        ii = np.where(inl)[0]
        lb = [np.log(100), np.log(100), -np.pi, -np.pi, -np.pi, -np.pi, -1.0, -0.2]
        ub = [np.log(3000), np.log(3000), np.pi, np.pi, np.pi, np.pi, 1.0, 0.4]
        res2 = least_squares(residuals, x, args=(ii, UB, VB), bounds=(lb, ub), loss="huber", f_scale=3.0, max_nfev=500)
        x = res2.x
        err = err_of(x, np.arange(len(T)))
        print("refine", it, "inl", len(ii), "med_all", np.median(err), "p80", np.percentile(err, 80), "p90", np.percentile(err, 90))
    R = rodrigues(x[2:5])
    out = dict(fA=float(np.exp(x[0])), fB=float(np.exp(x[1])), R=R.tolist(), rotvec=[float(q) for q in x[2:5]],
               theta=float(x[5]), phi=float(x[6]), dt=float(x[7]), med_all=float(np.median(err)),
               med_inl=float(np.median(err[err < 15])), n=len(T), n_inl=int((err < 15).sum()))
    json.dump(out, open(os.path.join(BASE, "dual_calib3.json"), "w"), indent=2)
    np.savez(os.path.join(BASE, "dual_pairs_clean_err.npz"), t=T, uA=UA, vA=VA, uB=UB, vB=VB, err=err, phi=d["phi"])
    print("saved", out)

if __name__ == "__main__":
    main()
