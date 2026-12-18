import os, json, time
import numpy as np
from scipy.optimize import least_squares

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
DATA = os.path.join(BASE, "dual_track_pairs.npz")
npz = np.load(DATA)
ph_t = npz["t"]
p = npz["p"]
uA_obs = npz["uA"]; vA_obs = npz["vA"]
uB_obs = npz["uB"]; vB_obs = npz["vB"]
pc_fts = npz["pc_fts"]; pc_x = npz["pc_x"]; pc_y = npz["pc_y"]; pc_area = npz["pc_area"]
good_pc = np.isfinite(pc_x) & (pc_area >= 100)
pgt = pc_fts[good_pc]; pxg = pc_x[good_pc]; pyg = pc_y[good_pc]

W_A, H_A = 640, 480
W_B, H_B = 640, 854
cxA, cyA = W_A / 2, H_A / 2
cxB, cyB = W_B / 2, H_B / 2

R0_plus = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)   # B looks +X of A
R0_minus = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)  # B looks -X of A

def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)

def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)

def project_residual(params, R0, idx, uB_obs, vB_obs, t_phone):
    # params: logfA, logfB, wx,wy,wz, theta, phi, dt
    fA = np.exp(params[0]); fB = np.exp(params[1])
    R = R0 @ rodrigues(params[2:5])
    theta, phi = params[5], params[6]
    t = np.array([np.cos(phi) * np.cos(theta), np.sin(phi), np.cos(phi) * np.sin(theta)])
    dt = params[7]
    tt = t_phone[idx] - dt
    uAi = np.interp(tt, pgt, pxg)
    vAi = np.interp(tt, pgt, pyg)
    xA = (uAi - cxA) / fA
    yA = (vAi - cyA) / fA
    r = np.stack([xA, yA, np.ones_like(xA)], axis=1)  # ray dir in A
    a = r @ R  # R^T r for each point, shape N,3
    b = R.T @ t
    # solve depth s minimizing B reprojection linear equations:
    # uB*(a3 s - b3) = fB*(a1 s - b1);  vB*(a3 s - b3) = fB*(a2 s - b2)
    uo = uB_obs[idx]; vo = vB_obs[idx]
    # rows: (uo*a3 - fB*a1)*s = uo*b3 - fB*b1
    c1 = uo * a[:, 2] - fB * a[:, 0]
    d1 = uo * b[2] - fB * b[0]
    c2 = vo * a[:, 2] - fB * a[:, 1]
    d2 = vo * b[2] - fB * b[1]
    s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
    # evaluate projection
    q = s[:, None] * a - b[None, :]
    uBp = cxB + fB * q[:, 0] / q[:, 2]
    vBp = cyB + fB * q[:, 1] / q[:, 2]
    res = np.stack([uBp - uo, vBp - vo], axis=1)
    return res.ravel(), (s, q, uBp, vBp)

def residual(params, R0, idx, uB_obs, vB_obs, t_phone):
    r, _ = project_residual(params, R0, idx, uB_obs, vB_obs, t_phone)
    return r

def fit_for(sign, init, idx, uB, vB, t, verbose=False):
    R0 = R0_plus if sign > 0 else R0_minus
    p0 = np.array(init, float)
    lb = [np.log(150), np.log(150), -0.4, -0.4, -0.4, -np.pi, -0.6, -0.25]
    ub = [np.log(2000), np.log(2000), 0.4, 0.4, 0.4, np.pi, 0.6, 0.25]
    p0 = np.clip(p0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
    res = least_squares(residual, p0, args=(R0, idx, uB, vB, t), bounds=(lb, ub),
                        loss="soft_l1", f_scale=8.0, max_nfev=300, verbose=0)
    r, _ = project_residual(res.x, R0, idx, uB, vB, t)
    err = np.sqrt((r.reshape(-1, 2) ** 2).sum(1))
    med = np.median(err); p80 = np.percentile(err, 80)
    if verbose:
        print("sign", sign, "cost", res.cost, "median err", med, "p80", p80, "params", list(np.round(res.x, 4)))
    return res, err, med

def main():
    # base data: P>0 paired
    mask = (p > 0) & np.isfinite(uB_obs) & np.isfinite(vB_obs) & np.isfinite(uA_obs)
    idx0 = np.where(mask)[0]
    print("base points", len(idx0))
    t_ph = ph_t[idx0]
    uB0 = uB_obs[idx0]; vB0 = vB_obs[idx0]
    idx_loc = np.arange(len(idx0))

    best = []
    t0 = time.time()
    for sign in (+1, -1):
        for fA0 in (300, 500, 800):
            for fB0 in (300, 500, 800):
                for theta0 in (0.0, 1.0, 2.0, -1.0, -2.0, np.pi):
                    init = [np.log(fA0), np.log(fB0), 0, 0, 0, theta0, 0.0, 0.0]
                    res, err, med = fit_for(sign, init, idx_loc, uB0, vB0, t_ph)
                    best.append((med, res.cost, sign, init, res.x, err))
    best.sort(key=lambda x: x[0])
    print("elapsed", time.time() - t0)
    for b in best[:10]:
        print("top med=%.2f cost=%.1f sign=%d fAfB0=%s theta0=%.1f fA=%.1f fB=%.1f t=%.3f rot=%.3f" % (
            b[0], b[1], b[2], (round(np.exp(b[3][0])), round(np.exp(b[3][1]))), b[3][5],
            np.exp(b[4][0]), np.exp(b[4][1]), np.array([np.cos(b[4][6])*np.cos(b[4][5]), np.sin(b[4][6]), np.cos(b[4][6])*np.sin(b[4][5])]) @ np.array([1,1,1]),
            b[4][2]))
    b = best[0]
    sign = b[2]
    x = b[4]
    print("BEST sign", sign, "params", list(np.round(x, 6)), "fA", np.exp(x[0]), "fB", np.exp(x[1]), "err med", b[0])
    # refine with no soft_l1 and inlier filtering
    R0 = R0_plus if sign > 0 else R0_minus
    err = b[5]
    for it in range(3):
        inl = err < max(12.0, np.percentile(err, 85))
        ii = idx_loc[inl]
        p0 = x.copy()
        lb = [np.log(150), np.log(150), -0.4, -0.4, -0.4, -np.pi, -0.6, -0.25]
        ub = [np.log(2000), np.log(2000), 0.4, 0.4, 0.4, np.pi, 0.6, 0.25]
        res = least_squares(residual, p0, args=(R0, ii, uB0, vB0, t_ph), bounds=(lb, ub),
                            loss="huber", f_scale=5.0, max_nfev=500, verbose=0)
        x = res.x
        err_all, _ = project_residual(x, R0, idx_loc, uB0, vB0, t_ph)
        err = np.sqrt((err_all.reshape(-1, 2) ** 2).sum(1))
        print("refine", it, "inliers", len(ii), "med", np.median(err), "p80", np.percentile(err, 80), "p90", np.percentile(err, 90))
    # save result
    out = dict(sign=int(sign), params=[float(v) for v in x], fA=float(np.exp(x[0])), fB=float(np.exp(x[1])),
               rotvec=[float(v) for v in x[2:5]], theta=float(x[5]), phi=float(x[6]), dt=float(x[7]),
               med_err=float(np.median(err)), n=len(idx0))
    json.dump(out, open(os.path.join(BASE, "dual_calib.json"), "w"), indent=2)
    np.savez(os.path.join(BASE, "dual_track_pairs_used.npz"), idx=idx0, err=err)
    print("saved dual_calib.json", out)

if __name__ == "__main__":
    main()
