import os, json, time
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

def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], float)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)

def make_R0(sign, roll180):
    zb = np.array([float(sign), 0, 0]); yb = np.array([0, -1.0 if roll180 else 1.0, 0])
    xb = np.cross(yb, zb)
    return np.column_stack([xb, yb, zb])

def residuals(p, idx, uB, vB, fullk=True):
    # p: [logfxA, logfyA, cxA, cyA, logfxB, logfyB, cxB, cyB, wx,wy,wz, theta,phi, dt]
    fxA, fyA = np.exp(p[0]), np.exp(p[1]); cxA_, cyA_ = p[2], p[3]
    fxB, fyB = np.exp(p[4]), np.exp(p[5]); cxB_, cyB_ = p[6], p[7]
    R = rodrigues(p[8:11]); theta, phi = p[11], p[12]; dt = p[13]
    t = np.array([np.cos(phi)*np.cos(theta), np.sin(phi), np.cos(phi)*np.sin(theta)])
    tt = T_rel[idx] - dt
    uAi = np.interp(tt, pc_t_rel, pc_x); vAi = np.interp(tt, pc_t_rel, pc_y)
    xA = (uAi - cxA_) / fxA; yA = (vAi - cyA_) / fyA
    r = np.stack([xA, yA, np.ones_like(xA)], axis=1)
    a = r @ R; b = R.T @ t
    uo = uB[idx] - cxB_; vo = vB[idx] - cyB_
    c1 = uo*a[:,2] - fxB*a[:,0]; d1 = uo*b[2] - fxB*b[0]
    c2 = vo*a[:,2] - fyB*a[:,1]; d2 = vo*b[2] - fyB*b[1]
    s = (c1*d1 + c2*d2) / (c1*c1 + c2*c2 + 1e-12)
    q = s[:,None]*a - b[None,:]
    z = q[:,2]
    z = np.where(np.abs(z) < 1e-6, np.sign(z)*1e-6 + 1e-9, z)
    uBp = cxB_ + fxB*q[:,0]/z; vBp = cyB_ + fyB*q[:,1]/z
    res = np.stack([uBp - uB[idx], vBp - vB[idx]], axis=1)
    pen = np.where(s <= 0, 1000.0, 0.0)
    return np.concatenate([res.ravel(), pen])

def main():
    uAi = np.interp(T_rel - 0.15, pc_t_rel, pc_x); vAi = np.interp(T_rel - 0.15, pc_t_rel, pc_y)
    A2 = np.c_[uAi, vAi]; B = np.c_[UB, VB]
    F, m = cv2.findFundamentalMat(A2, B, cv2.FM_RANSAC, 8.0, 0.9999, 5000)
    m = m.ravel() > 0
    l2 = (F @ np.c_[A2, np.ones(len(A2))].T).T
    e = np.abs(np.sum(np.c_[B, np.ones(len(B))] * l2, 1)) / (np.hypot(l2[:,0], l2[:,1]) + 1e-9)
    sel = np.where(m & (e < 12))[0]
    print("F inliers", len(sel), "of", len(T), "epi med", np.median(e[sel]))
    print("F", F, flush=True)
    # homography ratio sanity
    H, hm = cv2.findHomography(A2[sel], B[sel], cv2.RANSAC, 10.0)
    print("homography inliers", int(hm.sum()), "of", len(sel))
    starts = []
    for sign in (1, -1):
        for roll in (False, True):
            R0 = make_R0(sign, roll)
            w0 = cv2.Rodrigues(R0.astype(np.float64))[0].ravel()
            for f0, fy0 in [(500, 500), (400, 400), (700, 700)]:
                for theta0 in (0.0, 1.2, -1.2, 2.4, -2.4):
                    starts.append(np.r_[np.log(f0), np.log(fy0), 320., 240., np.log(f0), np.log(fy0), 320., 427., w0, theta0, 0.0, 0.15])
    N = len(T); idx = sel
    lb = [np.log(100), np.log(100), 250., 180., np.log(100), np.log(100), 250., 350., -np.pi, -np.pi, -np.pi, -np.pi, -1.0, -0.2]
    ub = [np.log(4000), np.log(4000), 390., 300., np.log(4000), np.log(4000), 390., 500., np.pi, np.pi, np.pi, np.pi, 1.0, 0.4]
    best = None
    tstart = time.time()
    for si, p0 in enumerate(starts):
        p0 = np.clip(p0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
        try:
            r = least_squares(residuals, p0, args=(idx, UB, VB), bounds=(lb, ub), loss="soft_l1", f_scale=5.0, max_nfev=150)
        except Exception as ex:
            print("fail", si, ex); continue
        rr = residuals(r.x, idx, UB, VB)[:2*len(idx)]
        err = np.hypot(rr[0::2], rr[1::2])
        score = np.median(err)
        if best is None or score < best[0]:
            best = (score, r.x.copy())
            print("new best med=%.2f fxA=%.0f fyA=%.0f cxA=%.1f cyA=%.1f fxB=%.0f fyB=%.0f cxB=%.1f cyB=%.1f Rvec=%s th=%.2f ph=%.2f dt=%.3f cost=%.0f" % (
                score, np.exp(r.x[0]), np.exp(r.x[1]), r.x[2], r.x[3], np.exp(r.x[4]), np.exp(r.x[5]), r.x[6], r.x[7],
                np.round(r.x[8:11], 3), r.x[11], r.x[12], r.x[13], r.cost), flush=True)
    print("elapsed", time.time() - tstart)
    score, x = best
    print("BEST", score, x)
    np.save(os.path.join(BASE, "dual_diag_best.npy"), x)
    json.dump(dict(score=float(score), x=[float(v) for v in x], sel=[int(v) for v in sel]), open(os.path.join(BASE, "dual_diag.json"), "w"))

if __name__ == "__main__":
    main()
