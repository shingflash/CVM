import os, json
import numpy as np
import cv2
from scipy.optimize import least_squares

ROOT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "multimodal")
cxA, cyA, cxB, cyB = 320.0, 240.0, 320.0, 427.0
pcA = np.array([-35.0, 47.0, 28.9]); phB = np.array([-1.2, 19.7, 26.4])
baseline_cm = float(np.linalg.norm(phB - pcA))
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)
R_B = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)
R_pred = R_A.T @ R_B
t_pred = R_A.T @ (phB - pcA) / baseline_cm
w0 = cv2.Rodrigues(R_pred)[0].ravel()
theta_pred = np.arctan2(t_pred[2] / np.cos(np.arcsin(t_pred[1])), t_pred[0] / np.cos(np.arcsin(t_pred[1])))
phi_pred = np.arcsin(t_pred[1])

tr = np.load(os.path.join(DATA, "dual_1218g_track.npz"))
pr = np.load(os.path.join(DATA, "dual_1218g_pairs.npz"))
sel = pr["inlier"].astype(bool)
T = pr["t"][sel] - tr["pc_fts"][0]; UB = pr["uB"][sel]; VB = pr["vB"][sel]
ok = np.isfinite(tr["pc_x"]) & (tr["pc_area"] >= 100) & (tr["pc_p"] > 0)
pctrel = tr["pc_fts"][ok] - tr["pc_fts"][0]; pcx = tr["pc_x"][ok]; pcy = tr["pc_y"][ok]
ph_fts = pr["pc_fts"]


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


def reproj_pose(fA, fB, R, t, dt):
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
    return np.hypot(ub - UB, vb - VB), s, R, t, ua, va, ub, vb


def reproj(p, dt=None):
    fA, fB, R, t, dt0 = make_pose(p)
    if dt is not None:
        dt0 = dt
    return reproj_pose(fA, fB, R, t, dt0)


def fit(wa, wr, wrot):
    def residual(p):
        err, s, R, t, ua, va, ub, vb = reproj(p)
        res = [ub - UB, vb - VB, np.where(s <= 0, 1000.0, 0.0),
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
                r = least_squares(residual, p0, bounds=(lb, ub), loss="soft_l1", f_scale=5.0, max_nfev=300)
                err, s, R, t, *_ = reproj(r.x)
                key = (int((s <= 0).sum()), float(np.median(err)), r.cost)
                if best is None or key < best[0]:
                    best = (key, r.x.copy(), r.cost)
    return best


def triangulate(fA, fB, R, t, ua, va, ub, vb):
    dA = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(ua))]
    dA /= np.linalg.norm(dA, axis=1, keepdims=True)
    dB = np.c_[(ub - cxB) / fB, (vb - cyB) / fB, np.ones(len(ub))]
    dB = dB @ R.T
    dB /= np.linalg.norm(dB, axis=1, keepdims=True)
    X = np.zeros((len(ua), 3)); dep = np.zeros((len(ua), 2))
    for i in range(len(ua)):
        a, b = dA[i], dB[i]
        sA, sB = np.linalg.lstsq(np.c_[a, -b], t, rcond=None)[0]
        X[i] = 0.5 * (sA * a + t + sB * b)
        dep[i] = sA, sB
    return X, dep


def path_smooth_cm(W):
    k = 5
    pad = np.pad(W, ((k // 2, k // 2), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(3)], axis=1)
    return float(np.linalg.norm(np.diff(sm, axis=0), axis=1).sum())


def world_metrics(p):
    fA, fB, R, t, dt = make_pose(p)
    err, s, R2, t2, ua, va, ub, vb = reproj(p)
    # Triangulate the observed pixel pairs (raw UB/VB), same as dual_1218g_world.py
    X, dep = triangulate(fA, fB, R, t, ua, va, UB, VB)
    good = (dep[:, 0] > 0) & (dep[:, 1] > 0)
    W = pcA + (X[good] * baseline_cm) @ R_A.T
    bbox = W.max(0) - W.min(0)
    dt_t = np.diff(T[good]); step = np.linalg.norm(np.diff(W, axis=0), axis=1)
    speed = step / np.maximum(dt_t, 1e-6)
    return dict(W=W, good=good, bbox=[float(x) for x in bbox], depthA_cm=[float(np.percentile(dep[good, 0] * baseline_cm, 50))],
                depthB_cm=[float(np.percentile(dep[good, 1] * baseline_cm, 50))],
                path_raw_cm=float(np.linalg.norm(np.diff(W, axis=0), axis=1).sum()) if len(W) > 1 else 0.0,
                path_smooth_cm=path_smooth_cm(W) if len(W) > 1 else 0.0,
                speed_cm_s=[float(np.percentile(speed, q)) for q in (10, 50, 90)],
                frac_step=[float(np.percentile(step, 90))] if len(step) else [])


def fit_fixed_prior():
    def residual_fixed(q):
        fA, fB, dt = np.exp(q[0]), np.exp(q[1]), q[2]
        err, s, R, t, ua, va, ub, vb = reproj_pose(fA, fB, R_pred, t_pred, dt)
        return np.concatenate([ub - UB, vb - VB, np.where(s <= 0, 1000.0, 0.0)])
    best = None
    for f0 in (450, 600, 800, 1000, 1400):
        q0 = np.array([np.log(f0), np.log(f0), 0.16])
        r = least_squares(residual_fixed, q0,
                          bounds=([np.log(150), np.log(150), 0.05], [np.log(3000), np.log(3000), 0.30]),
                          loss="soft_l1", f_scale=5.0, max_nfev=300)
        err, s, *_ = reproj_pose(np.exp(r.x[0]), np.exp(r.x[1]), R_pred, t_pred, r.x[2])
        key = (int((s <= 0).sum()), float(np.median(err)), r.cost)
        if best is None or key < best[0]:
            best = (key, r.x.copy(), r.cost)
    return best


results = []
base = None
for name, (wa, wr, wrot) in [
    ("soft_wa1000_wr500", (1000.0, 500.0, 0.0)),
    ("no_roll_wr0", (1000.0, 0.0, 0.0)),
    ("no_orth_wa0", (0.0, 500.0, 0.0)),
    ("no_constraints", (0.0, 0.0, 0.0)),
    ("rot_prior_wrot2", (0.0, 0.0, 2.0)),
]:
    key, p, cost = fit(wa, wr, wrot)
    fA, fB, R, t, dt = make_pose(p)
    err, s, *_ = reproj(p)
    angR = float(np.degrees(np.arccos(np.clip((np.trace(R @ R_pred.T) - 1) / 2, -1, 1))))
    wm = world_metrics(p)
    if base is None:
        base = wm["W"]
    diff = np.abs(wm["W"] - base) if wm["W"].shape == base.shape else None
    rec = dict(name=name, wa=wa, wr=wr, wrot=wrot, fA=float(fA), fB=float(fB), dt=float(dt),
               R=R.tolist(), t=t.tolist(),
               R22=float(R[2, 2]), R01=float(R[0, 1]), R21=float(R[2, 1]),
               angR_deg=float(angR), med=float(np.median(err)), mean=float(err.mean()), p90=float(np.percentile(err, 90)),
               neg=int((s <= 0).sum()), cost=float(cost),
               bbox_cm=wm["bbox"], depthA_cm=wm["depthA_cm"], depthB_cm=wm["depthB_cm"],
               path_raw_cm=wm["path_raw_cm"], path_smooth_cm=wm["path_smooth_cm"],
               speed_cm_s=wm["speed_cm_s"], n=len(wm["W"]),
                axis_med_abs_diff_vs_soft=[float(x) for x in np.median(diff, 0)] if diff is not None else None)
    results.append(rec)
    print(f"{name}: fA={fA:.1f} fB={fB:.1f} R22={R[2,2]:.4f} angR={angR:.2f} med={rec['med']:.2f} neg={rec['neg']} "
          f"bbox={np.round(wm['bbox'],1)} path_raw={wm['path_raw_cm']:.1f} path_sm={wm['path_smooth_cm']:.1f} n={len(wm['W'])}")
    if diff is not None:
        print("  axis med diff vs soft:", np.round(np.median(diff, 0), 2), "center diff med:", np.round(np.median(diff), 2))

# fixed physical prior R/t: fit only fA, fB, dt
key_f, q_f, cost_f = fit_fixed_prior()
fA_f, fB_f, dt_f = float(np.exp(q_f[0])), float(np.exp(q_f[1])), float(q_f[2])
err_f, s_f, _, _, ua_f, va_f, ub_pred_f, vb_pred_f = reproj_pose(fA_f, fB_f, R_pred, t_pred, dt_f)
X_f, dep_f = triangulate(fA_f, fB_f, R_pred, t_pred, ua_f, va_f, UB, VB)
good_f = (dep_f[:, 0] > 0) & (dep_f[:, 1] > 0)
W_f = pcA + (X_f[good_f] * baseline_cm) @ R_A.T
step_f = np.linalg.norm(np.diff(W_f, axis=0), axis=1)
speed_f = step_f / np.maximum(np.diff(T[good_f]), 1e-6)
diff_f = np.abs(W_f - base) if W_f.shape == base.shape else None
rec_f = dict(name="fixed_physical_prior", wa=None, wr=None, wrot=None,
             fA=fA_f, fB=fB_f, dt=dt_f, R22=0.0, R01=0.0, R21=0.0, angR_deg=0.0,
             R=R_pred.tolist(), t=t_pred.tolist(),
             med=float(np.median(err_f)), mean=float(err_f.mean()), p90=float(np.percentile(err_f, 90)),
             neg=int((s_f <= 0).sum()), cost=float(cost_f),
             bbox_cm=[float(x) for x in (W_f.max(0) - W_f.min(0))],
             depthA_cm=[float(np.percentile(dep_f[good_f, 0] * baseline_cm, 50))],
             depthB_cm=[float(np.percentile(dep_f[good_f, 1] * baseline_cm, 50))],
             path_raw_cm=float(np.linalg.norm(np.diff(W_f, axis=0), axis=1).sum()),
             path_smooth_cm=path_smooth_cm(W_f),
             speed_cm_s=[float(np.percentile(speed_f, q)) for q in (10, 50, 90)],
             n=len(W_f),
             axis_med_abs_diff_vs_soft=[float(x) for x in np.median(diff_f, 0)] if diff_f is not None else None)
results.append(rec_f)
print(f"fixed_physical_prior: fA={fA_f:.1f} fB={fB_f:.1f} dt={dt_f:.4f} med={rec_f['med']:.2f} neg={rec_f['neg']} "
      f"bbox={np.round(rec_f['bbox_cm'],1)} path_raw={rec_f['path_raw_cm']:.1f} path_sm={rec_f['path_smooth_cm']:.1f} n={len(W_f)}")
if diff_f is not None:
    print("  axis med diff vs soft:", np.round(np.median(diff_f, 0), 2), "center diff med:", np.round(np.median(diff_f), 2))

json.dump(results, open(os.path.join(OUT, "dual_1218g_sensitivity.json"), "w"), ensure_ascii=False, indent=1)
print("saved", os.path.join(OUT, "dual_1218g_sensitivity.json"))
