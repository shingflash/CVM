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


# Physical prediction from measured table coordinates (origin near-right desk corner, +X right, +Y forward, +Z up):
# A (PC camera) = (-35, 47, 28.9) cm looking -Y; B (phone camera) = (-1.2, 19.7, 26.4) cm looking -X.
pcA = np.array([-35.0, 47.0, 28.9])
phB = np.array([-1.2, 19.7, 26.4])
d = phB - pcA
baseline_cm = float(np.linalg.norm(d))
# A camera axes in world: right=-X, down=-Z, forward=-Y
M_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)  # rows? columns are axes in world
# columns of R_A are camera axes in world
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)  # cols: xA,yA,zA
# B camera axes in world: right=+Y, down=-Z, forward=-X
R_B = np.array([[0, 0, -1], [0, 1, 0], [-1, 0, 0]], float)  # wait columns check below
# Actually columns must be xB,yB,zB: xB=+Y=(0,1,0), yB=-Z=(0,0,-1), zB=-X=(-1,0,0)
R_B = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)
R_pred = R_A.T @ R_B          # B axes expressed in A coordinates
t_pred = R_A.T @ d / baseline_cm
print("R_pred\n", np.round(R_pred, 4))
print("t_pred", np.round(t_pred, 4), "baseline_cm", round(baseline_cm, 3))
theta_pred = np.arctan2(t_pred[2] / np.cos(np.arcsin(t_pred[1])), t_pred[0] / np.cos(np.arcsin(t_pred[1])))
phi_pred = np.arcsin(t_pred[1])
print("theta_pred", theta_pred, "phi_pred", phi_pred, "axis angle pred to +X_A(ground truth)", np.degrees(np.arccos(R_pred[2, 2])))

w0 = cv2.Rodrigues(R_pred)[0].ravel()


def make_pose(p):
    fA, fB = np.exp(p[0]), np.exp(p[1])
    R = rod(p[2:5])
    th, ph, dt = p[5], p[6], p[7]
    t = np.array([np.cos(ph) * np.cos(th), np.sin(ph), np.cos(ph) * np.sin(th)])
    return fA, fB, R, t, dt


def residual(p, T, UB, VB, pctrel, pcx, pcy, wa=1000.0, wr=500.0, wrot=0.0):
    fA, fB, R, t, dt = make_pose(p)
    tt = T - dt
    ua = np.interp(tt, pctrel, pcx)
    va = np.interp(tt, pctrel, pcy)
    a = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(T))] @ R
    b = R.T @ t
    uo = UB - cxB
    vo = VB - cyB
    c1 = uo * a[:, 2] - fB * a[:, 0]
    d1 = uo * b[2] - fB * b[0]
    c2 = vo * a[:, 2] - fB * a[:, 1]
    d2 = vo * b[2] - fB * b[1]
    s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
    q = s[:, None] * a - b[None, :]
    ub = cxB + fB * q[:, 0] / q[:, 2]
    vb = cyB + fB * q[:, 1] / q[:, 2]
    res = [np.atleast_1d(ub - UB), np.atleast_1d(vb - VB),
           np.atleast_1d(np.where(s <= 0, 1000.0, 0.0)),
           np.atleast_1d(wa * R[2, 2]), np.atleast_1d(wr * R[0, 1]), np.atleast_1d(wr * R[2, 1])]
    if wrot > 0:
        res.append(wrot * (p[2:5] - w0))
    return np.concatenate(res)


def project(p, T, UB, VB, pctrel, pcx, pcy):
    fA, fB, R, t, dt = make_pose(p)
    tt = T - dt
    ua = np.interp(tt, pctrel, pcx)
    va = np.interp(tt, pctrel, pcy)
    a = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(T))] @ R
    b = R.T @ t
    uo = UB - cxB
    vo = VB - cyB
    c1 = uo * a[:, 2] - fB * a[:, 0]
    d1 = uo * b[2] - fB * b[0]
    c2 = vo * a[:, 2] - fB * a[:, 1]
    d2 = vo * b[2] - fB * b[1]
    s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
    q = s[:, None] * a - b[None, :]
    ub = cxB + fB * q[:, 0] / q[:, 2]
    vb = cyB + fB * q[:, 1] / q[:, 2]
    err = np.hypot(ub - UB, vb - VB)
    return ua, va, s, err, R, t


def triangulate(fA, fB, R, t, ua, va, ub, vb):
    dA = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(ua))]
    dA /= np.linalg.norm(dA, axis=1, keepdims=True)
    dB = np.c_[(ub - cxB) / fB, (vb - cyB) / fB, np.ones(len(ub))]
    dB = dB @ R.T
    dB /= np.linalg.norm(dB, axis=1, keepdims=True)
    X = np.zeros((len(ua), 3))
    depths = np.zeros((len(ua), 2))
    for i in range(len(ua)):
        a, b = dA[i], dB[i]
        # Solve sA*a - sB*b = t with independent ray depths (a closed-form
        # two-view triangulation; do NOT force the two depths to be equal).
        sA, sB = np.linalg.lstsq(np.c_[a, -b], t, rcond=None)[0]
        pa = sA * a
        pb = t + sB * b
        X[i] = 0.5 * (pa + pb)
        depths[i] = sA, sB
    return X, depths


def fit(pctrel, pcx, pcy, T, UB, VB, fixed_Rt=False):
    if fixed_Rt:
        lb = [np.log(150), np.log(150)] + list(w0 - 1e-9) + [theta_pred - 1e-9, phi_pred - 1e-9, 0.05]
        ub = [np.log(3000), np.log(3000)] + list(w0 + 1e-9) + [theta_pred + 1e-9, phi_pred + 1e-9, 0.30]
        p0 = np.r_[np.log(600), np.log(600), w0, theta_pred, phi_pred, 0.16]
        best = None
        for f0 in (450, 600, 800, 1000):
            p0 = np.r_[np.log(f0), np.log(f0), w0, theta_pred, phi_pred, 0.16]
            r = least_squares(residual, p0, args=(T, UB, VB, pctrel, pcx, pcy),
                              bounds=(lb, ub), loss="soft_l1", f_scale=5.0, max_nfev=300)
            ua, va, s, err, R, t = project(r.x, T, UB, VB, pctrel, pcx, pcy)
            key = (int((s <= 0).sum()), float(np.median(err)), r.cost)
            if best is None or key < best[0]:
                best = (key, r.x.copy(), r.cost)
        return best
    lb = [np.log(150), np.log(150)] + list(w0 - 0.45) + [-np.pi, -0.6, 0.05]
    ub = [np.log(3000), np.log(3000)] + list(w0 + 0.45) + [np.pi, 0.6, 0.30]
    best = None
    for f0 in (450, 600, 800, 1000):
        for th0 in (theta_pred, theta_pred - 0.3, theta_pred + 0.3, 2.0):
            for ph0 in (phi_pred, 0.0, 0.2):
                p0 = np.r_[np.log(f0), np.log(f0), w0, th0, ph0, 0.16]
                p0 = np.clip(p0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
                r = least_squares(residual, p0, args=(T, UB, VB, pctrel, pcx, pcy),
                                  bounds=(lb, ub), loss="soft_l1", f_scale=5.0, max_nfev=400)
                ua, va, s, err, R, t = project(r.x, T, UB, VB, pctrel, pcx, pcy)
                key = (int((s <= 0).sum()), float(np.median(err)), r.cost)
                if best is None or key < best[0]:
                    best = (key, r.x.copy(), r.cost)
    return best


def main():
    tr = np.load(os.path.join(DATA, "dual_1218g_track.npz"))
    pc_fts, pc_x, pc_y, pc_area, pc_p = tr["pc_fts"], tr["pc_x"], tr["pc_y"], tr["pc_area"], tr["pc_p"]
    pr = np.load(os.path.join(DATA, "dual_1218g_pairs.npz"))
    sel = pr["inlier"].astype(bool)
    T, UB, VB = pr["t"][sel], pr["uB"][sel], pr["vB"][sel]
    ok = np.isfinite(pc_x) & (pc_area >= 100) & (pc_p > 0)
    pctrel = pc_fts[ok] - pc_fts[0]; pcx = pc_x[ok]; pcy = pc_y[ok]
    Trel = T - pc_fts[0]
    print("pairs inliers", len(Trel), "time range", Trel.min(), Trel.max())

    for fixed in (True, False):
        (neg, med, _), x, cost = fit(pctrel, pcx, pcy, Trel, UB, VB, fixed_Rt=fixed)
        fA, fB, R, t, dt = make_pose(x)
        ua, va, s, err, R, t = project(x, Trel, UB, VB, pctrel, pcx, pcy)
        print("MODE fixed" if fixed else "MODE free", "neg", neg, "med", round(med, 2), "mean", round(float(err.mean()), 2),
              "p90", round(float(np.percentile(err, 90)), 2), "fA", round(fA, 1), "fB", round(fB, 1), "dt", round(dt, 4))
        print("R\n", np.round(R, 4), "\nt", np.round(t, 4),
              "axis angle X (wa=1000 soft-constrained)", round(np.degrees(np.arccos(R[2, 2])), 2),
              "t pred diff rad", round(np.degrees(np.arccos(np.clip(t @ t_pred, -1, 1))), 2))
        if fixed:
            X, depths = triangulate(fA, fB, R, t, ua, va, UB, VB)
            print("depthA med", np.median(depths[:, 0]), "depthA cm", np.median(depths[:, 0]) * baseline_cm,
                  "depthB cm", np.median(depths[:, 1]) * baseline_cm)
            # Save fixed physical 3D track
            np.savez(os.path.join(OUT, "dual_1218g_3d_track.npz"), times=Trel, X=X, depthA=depths[:, 0],
                     depthB=depths[:, 1], uA=ua, vA=va, uB=UB, vB=VB, fA=fA, fB=fB, R=R, tvec=t, dt=dt,
                     baseline_cm=baseline_cm, t0=pc_fts[0])
        else:
            json.dump({"fA": fA, "fB": fB, "R": R.tolist(), "t": t.tolist(), "dt": dt, "med": med, "n": len(Trel),
                       "neg": neg}, open(os.path.join(OUT, "dual_1218g_calib_free.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
