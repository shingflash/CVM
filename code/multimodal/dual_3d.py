import os, json
import numpy as np
import cv2
from scipy.optimize import least_squares

DATA = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
OUT = os.path.dirname(os.path.abspath(__file__))
cxA, cyA, cxB, cyB = 320.0, 240.0, 320.0, 427.0


def rod(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], float)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


R0 = np.column_stack([[0, 0, -1], [0, 1, 0], [1, 0, 0]]).astype(float)
w0 = cv2.Rodrigues(R0)[0].ravel()


def load():
    d = np.load(os.path.join(DATA, "dual_pairs_clean.npz"))
    T, UB, VB = d["t"], d["uB"], d["vB"]
    tr = np.load(os.path.join(DATA, "dual_track_pairs.npz"))
    gp, gx, gy, ga = tr["pc_fts"], tr["pc_x"], tr["pc_y"], tr["pc_area"]
    ok = np.isfinite(gx) & (ga >= 100)
    pct, pcx, pcy = gp[ok], gx[ok], gy[ok]
    t0 = T[0]
    Trel, pctrel = T - t0, pct - t0
    uAi = np.interp(Trel - 0.15, pctrel, pcx)
    vAi = np.interp(Trel - 0.15, pctrel, pcy)
    A = np.c_[uAi, vAi]
    B = np.c_[UB, VB]
    F, m = cv2.findFundamentalMat(A, B, cv2.FM_RANSAC, 8.0, 0.9999, 5000)
    m = m.ravel() > 0
    l2 = (F @ np.c_[A, np.ones(len(A))].T).T
    e = np.abs(np.sum(np.c_[B, np.ones(len(B))] * l2, 1)) / (np.hypot(l2[:, 0], l2[:, 1]) + 1e-9)
    sel = np.where(m & (e < 12))[0]
    return T, Trel, pctrel, pcx, pcy, UB, VB, A, B, sel


def make_pose(p):
    fA, fB = np.exp(p[0]), np.exp(p[1])
    R = rod(p[2:5])
    th, ph, dt = p[5], p[6], p[7]
    t = np.array([np.cos(ph) * np.cos(th), np.sin(ph), np.cos(ph) * np.sin(th)])
    return fA, fB, R, t, dt


def residual(p, idx, pctrel, pcx, pcy, Trel, UB, VB, wa=2000.0, wr=1000.0):
    fA, fB, R, t, dt = make_pose(p)
    tt = Trel[idx] - dt
    ua = np.interp(tt, pctrel, pcx)
    va = np.interp(tt, pctrel, pcy)
    a = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(idx))] @ R
    b = R.T @ t
    uo = UB[idx] - cxB
    vo = VB[idx] - cyB
    c1 = uo * a[:, 2] - fB * a[:, 0]
    d1 = uo * b[2] - fB * b[0]
    c2 = vo * a[:, 2] - fB * a[:, 1]
    d2 = vo * b[2] - fB * b[1]
    s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
    q = s[:, None] * a - b[None, :]
    ub = cxB + fB * q[:, 0] / q[:, 2]
    vb = cyB + fB * q[:, 1] / q[:, 2]
    return np.r_[(ub - UB[idx]), (vb - VB[idx]), np.where(s <= 0, 1000.0, 0.0), wa * R[2, 2], wr * R[0, 1], wr * R[2, 1]]


def project(p, idx, pctrel, pcx, pcy, Trel, UB, VB):
    fA, fB, R, t, dt = make_pose(p)
    tt = Trel[idx] - dt
    ua = np.interp(tt, pctrel, pcx)
    va = np.interp(tt, pctrel, pcy)
    a = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(idx))] @ R
    b = R.T @ t
    uo = UB[idx] - cxB
    vo = VB[idx] - cyB
    c1 = uo * a[:, 2] - fB * a[:, 0]
    d1 = uo * b[2] - fB * b[0]
    c2 = vo * a[:, 2] - fB * a[:, 1]
    d2 = vo * b[2] - fB * b[1]
    s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
    q = s[:, None] * a - b[None, :]
    ub = cxB + fB * q[:, 0] / q[:, 2]
    vb = cyB + fB * q[:, 1] / q[:, 2]
    err = np.hypot(ub - UB[idx], vb - VB[idx])
    return ua, va, s, err, R, t


def fit(pctrel, pcx, pcy, Trel, UB, VB, idx):
    best = None
    lb = [np.log(150), np.log(150)] + [w0[0] - 0.4, w0[1] - 0.4, w0[2] - 0.4] + [-np.pi, -0.6, -0.2]
    ub = [np.log(3000), np.log(3000)] + [w0[0] + 0.4, w0[1] + 0.4, w0[2] + 0.4] + [np.pi, 0.6, 0.4]
    for f0 in (600, 500, 800):
        for th0 in (2.3, 2.0, 2.6, -0.84):
            for ph0 in (0.07, 0.0, -0.07):
                p0 = np.r_[np.log(f0), np.log(f0), w0, th0, ph0, 0.15]
                p0 = np.clip(p0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
                r = least_squares(residual, p0, args=(idx, pctrel, pcx, pcy, Trel, UB, VB),
                                  bounds=(lb, ub), loss="soft_l1", f_scale=5.0, max_nfev=400)
                ua, va, s, err, R, t = project(r.x, idx, pctrel, pcx, pcy, Trel, UB, VB)
                neg = int((s <= 0).sum())
                med = float(np.median(err))
                key = (neg, med, r.cost)
                if best is None or key < best[0]:
                    best = (key, r.x.copy(), r.cost)
    return best


def triangulate(fA, fB, R, t, ua, va, ub, vb):
    # camera A: origin 0, dir in A coords
    dA = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(ua))]
    dA /= np.linalg.norm(dA, axis=1, keepdims=True)
    # camera B: origin t, dir R @ dir_B
    dB = np.c_[(ub - cxB) / fB, (vb - cyB) / fB, np.ones(len(ub))]
    dB = dB @ R.T
    dB /= np.linalg.norm(dB, axis=1, keepdims=True)
    X = np.zeros((len(ua), 3))
    depths = np.zeros((len(ua), 2))
    for i in range(len(ua)):
        a, b = dA[i], dB[i]
        M = np.r_[np.c_[np.eye(3), -a], np.c_[np.eye(3), -b]]
        rhs = np.r_[np.zeros(3), t]
        sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
        X[i] = sol[:3]
        depths[i] = sol[3], np.linalg.norm(sol[:3] - t)
    return X, depths, dA, dB


def main():
    T, Trel, pctrel, pcx, pcy, UB, VB, A, B, sel = load()
    (neg, med, _), x, cost = fit(pctrel, pcx, pcy, Trel, UB, VB, sel)
    fA, fB, R, t, dt = make_pose(x)
    ua, va, s, err, R, t = project(x, sel, pctrel, pcx, pcy, Trel, UB, VB)
    X, depths, dA, dB = triangulate(fA, fB, R, t, ua, va, UB[sel], VB[sel])
    # keep points with valid positive depths
    good = (depths[:, 0] > 0) & (depths[:, 1] > 0)
    Xg = X[good]
    print("calib: n=%d neg=%d med=%.2f mean=%.2f p90=%.2f" % (len(sel), neg, med, float(np.mean(err)), float(np.percentile(err, 90))))
    print("fA=%.1f fB=%.1f cxA=%.1f cyA=%.1f cxB=%.1f cyB=%.1f dt=%.4f" % (fA, fB, cxA, cyA, cxB, cyB, dt))
    print("R=\n", np.round(R, 4))
    print("t=", np.round(t, 4), "axis_angle=%.2f roll_x=%.3f roll_z=%.3f" % (
        np.degrees(np.arccos(np.clip(R[:, 2] @ np.array([0, 0, 1.0]), -1, 1))), R[0, 1], R[2, 1]))
    print("time range %.2f..%.2f s, n good %d/%d" % (Trel[sel][good].min() if good.any() else 0,
          Trel[sel][good].max() if good.any() else 0, good.sum(), len(sel)))
    if good.any():
        q = np.percentile(Xg, [5, 25, 50, 75, 95], axis=0)
        print("X3D percentiles (baseline=1):\n", np.round(q, 4))
        print("path length %.3f, bbox %s" % (np.sum(np.linalg.norm(np.diff(Xg, axis=0), axis=1)), np.round(Xg.max(0) - Xg.min(0), 3)))
        print("sample X3D:\n", np.round(Xg[:5], 3))
    json.dump({
        "fA": float(fA), "fB": float(fB), "cxA": cxA, "cyA": cyA, "cxB": cxB, "cyB": cyB,
        "R": R.tolist(), "t": t.tolist(), "dt": float(dt), "n_inliers": int(len(sel)),
        "neg": neg, "med_err": med, "mean_err": float(np.mean(err)),
        "p90_err": float(np.percentile(err, 90)), "cost": float(cost),
        "t0": float(T[0]),
    }, open(os.path.join(OUT, "dual_calib_final.json"), "w"), indent=1)
    np.savez(os.path.join(OUT, "dual_3d_track.npz"), times=Trel[sel][good], X=Xg,
             uA=ua[good], vA=va[good], uB=UB[sel][good], vB=VB[sel][good],
             depthA=depths[good, 0], depthB=depths[good, 1], fA=fA, fB=fB, R=R, tvec=t, dt=dt,
             cxA=cxA, cyA=cyA, cxB=cxB, cyB=cyB)
    print("saved dual_calib_final.json, dual_3d_track.npz")


if __name__ == "__main__":
    main()
