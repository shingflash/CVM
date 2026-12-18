import os, json, time, itertools
import numpy as np
from scipy.optimize import least_squares

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
npz = np.load(os.path.join(BASE, "dual_pairs_clean.npz"))
T = npz["t"]; UA = npz["uA"]; VA = npz["vA"]; UB = npz["uB"]; VB = npz["vB"]
W_A, H_A = 640, 480; W_B, H_B = 640, 854
cxA, cyA = W_A / 2, H_A / 2; cxB, cyB = W_B / 2, H_B / 2

def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)

def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)

def make_R0(sign, roll180):
    # columns = x_B, y_B, z_B in A coordinates; yA down
    if sign > 0:  # z_B = +X_A
        zb = np.array([1.0, 0, 0])
    else:         # z_B = -X_A
        zb = np.array([-1.0, 0, 0])
    yb = np.array([0, -1.0 if roll180 else 1.0, 0])
    xb = np.cross(yb, zb)
    R = np.column_stack([xb, yb, zb])  # maps B cam coords to A coords
    return R

def residuals(params, R0, idx, uB, vB, t_ph, pc_t, pc_x, pc_y):
    fA = np.exp(params[0]); fB = np.exp(params[1])
    R = R0 @ rodrigues(params[2:5])
    theta, phi = params[5], params[6]
    t = np.array([np.cos(phi) * np.cos(theta), np.sin(phi), np.cos(phi) * np.sin(theta)])
    dt = params[7]
    tt = t_ph[idx] - dt
    uAi = np.interp(tt, pc_t, pc_x)
    vAi = np.interp(tt, pc_t, pc_y)
    xA = (uAi - cxA) / fA; yA = (vAi - cyA) / fA
    r = np.stack([xA, yA, np.ones_like(xA)], axis=1)
    a = r @ R
    b = R.T @ t
    uo = uB[idx] - cxB; vo = vB[idx] - cyB
    # uo*(a3 s - b3) = fB*(a1 s - b1)  => (uo*a3 - fB*a1)s = uo*b3 - fB*b1
    c1 = uo * a[:, 2] - fB * a[:, 0]
    d1 = uo * b[2] - fB * b[0]
    c2 = vo * a[:, 2] - fB * a[:, 1]
    d2 = vo * b[2] - fB * b[1]
    s = (c1 * d1 + c2 * d2) / (c1 * c1 + c2 * c2 + 1e-12)
    q = s[:, None] * a - b[None, :]
    z = q[:, 2]
    z = np.where(np.abs(z) < 1e-6, np.sign(z) * 1e-6 + 1e-9, z)
    uBp = cxB + fB * q[:, 0] / z
    vBp = cyB + fB * q[:, 1] / z
    res = np.stack([uBp - uo, vBp - vo], axis=1)
    # penalize negative depth
    pen = np.where(s <= 0, 1000.0, 0.0)
    return np.concatenate([res.ravel(), pen])

def run_fit(R0, init, idx, uB, vB, t_ph, pc_t, pc_x, pc_y):
    p0 = np.array(init, float)
    lb = [np.log(150), np.log(150), -0.6, -0.6, -0.8, -np.pi, -0.8, -0.3]
    ub = [np.log(2500), np.log(2500), 0.6, 0.6, 0.8, np.pi, 0.8, 0.3]
    p0 = np.clip(p0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
    res = least_squares(residuals, p0, args=(R0, idx, uB, vB, t_ph, pc_t, pc_x, pc_y),
                        bounds=(lb, ub), loss="soft_l1", f_scale=10.0, max_nfev=250)
    r = residuals(res.x, R0, idx, uB, vB, t_ph, pc_t, pc_x, pc_y)[:2 * len(idx)]
    err = np.sqrt((r.reshape(-1, 2) ** 2).sum(1))
    return res, err

def main():
    good = np.load(os.path.join(BASE, "dual_track_pairs.npz"))
    gp = good["pc_fts"]; gx = good["pc_x"]; gy = good["pc_y"]; ga = good["pc_area"]
    ok = np.isfinite(gx) & (ga >= 100)
    pc_t = gp[ok]; pc_x = gx[ok]; pc_y = gy[ok]
    t0 = T[0]
    T_rel = T - t0
    pc_t = pc_t - t0
    # remove obvious phone outlier near static white object at (51,680)? keep and let robust loss handle
    N = len(T); idx = np.arange(N)
    results = []
    t0 = time.time()
    for sign, roll180 in itertools.product([1, -1], [False, True]):
        R0 = make_R0(sign, roll180)
        for fA0, fB0 in itertools.product([350.0, 600.0], [350.0, 700.0]):
            for theta0 in (0.0, 1.2, -1.2, 2.4, -2.4):
                init = [np.log(fA0), np.log(fB0), 0, 0, 0, theta0, 0.0, 0.0]
                res, err = run_fit(R0, init, idx, UB, VB, T_rel, pc_t, pc_x, pc_y)
                med = float(np.median(err)); results.append((med, sign, roll180, res.x, err))
                print("sign=%+d roll180=%d fA0=%g fB0=%g th0=%+.1f -> med=%.2f fA=%.1f fB=%.1f theta=%.2f phi=%.2f rot=(%.2f,%.2f,%.2f) dt=%.3f cost=%.0f" % (
                    sign, int(roll180), fA0, fB0, theta0, med, np.exp(res.x[0]), np.exp(res.x[1]),
                    res.x[5], res.x[6], res.x[2], res.x[3], res.x[4], res.x[7], res.cost), flush=True)
    results.sort(key=lambda q: q[0])
    print("elapsed", time.time() - t0)
    print("BEST", results[0][0], results[0][1], results[0][2], list(np.round(results[0][3], 5)))
    for med, sign, roll180, x, err in results[:5]:
        print("TOP med=%.2f sign=%d roll180=%d fA=%.0f fB=%.0f theta=%.2f phi=%.2f rot=%.2f,%.2f,%.2f dt=%.3f N=%d" % (
            med, sign, int(roll180), np.exp(x[0]), np.exp(x[1]), x[5], x[6], x[2], x[3], x[4], x[7], len(err)))
    # refine best with inlier loop
    med, sign, roll180, x, err = results[0]
    R0 = make_R0(sign, roll180)
    for it in range(3):
        inl = err < max(15.0, np.percentile(err, 80))
        ii = idx[inl]
        lb = [np.log(150), np.log(150), -0.6, -0.6, -0.8, -np.pi, -0.8, -0.3]
        ub = [np.log(2500), np.log(2500), 0.6, 0.6, 0.8, np.pi, 0.8, 0.3]
        res = least_squares(residuals, x, args=(R0, ii, UB, VB, T_rel, pc_t, pc_x, pc_y), bounds=(lb, ub),
                            loss="huber", f_scale=5.0, max_nfev=500)
        x = res.x
        r = residuals(x, R0, idx, UB, VB, T_rel, pc_t, pc_x, pc_y)[:2 * N]
        err = np.sqrt((r.reshape(-1, 2) ** 2).sum(1))
        print("refine", it, "inliers", len(ii), "med", float(np.median(err)), "p80", float(np.percentile(err, 80)), "p90", float(np.percentile(err, 90)))
    out = dict(sign=int(sign), roll180=bool(roll180), params=[float(v) for v in x], fA=float(np.exp(x[0])), fB=float(np.exp(x[1])),
               rotvec=[float(v) for v in x[2:5]], theta=float(x[5]), phi=float(x[6]), dt=float(x[7]),
               med_err=float(np.median(err)), n=int(N), err=[float(v) for v in err])
    json.dump(out, open(os.path.join(BASE, "dual_calib2.json"), "w"), indent=2)
    # save error per pair
    np.savez(os.path.join(BASE, "dual_pairs_clean_err.npz"), t=T, uA=UA, vA=VA, uB=UB, vB=VB, err=err, phi=npz["phi"])
    print("saved dual_calib2.json")

if __name__ == "__main__":
    main()
