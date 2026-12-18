import os, json, glob
import numpy as np
import cv2

ROOT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "multimodal")
cxA, cyA, cxB, cyB = 320.0, 240.0, 320.0, 427.0
pcA = np.array([-35.0, 47.0, 28.9]); phB = np.array([-1.2, 19.7, 26.4])
baseline_cm = float(np.linalg.norm(phB - pcA))
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)

tr = np.load(os.path.join(DATA, "dual_1218g_track.npz"))
pr = np.load(os.path.join(DATA, "dual_1218g_pairs.npz"))
cal = json.load(open(os.path.join(OUT, "dual_1218g_calib_free.json")))
fA = cal["fA"]; fB = cal["fB"]; R = np.array(cal["R"]); t = np.array(cal["t"]); dt0 = float(cal["dt"])
sel = pr["inlier"].astype(bool)
T = pr["t"][sel] - tr["pc_fts"][0]; UB = pr["uB"][sel]; VB = pr["vB"][sel]
ok = np.isfinite(tr["pc_x"]) & (tr["pc_area"] >= 100) & (tr["pc_p"] > 0)
pctrel = tr["pc_fts"][ok] - tr["pc_fts"][0]; pcx = tr["pc_x"][ok]; pcy = tr["pc_y"][ok]


def triangulate(fA, fB, R, t, ua, va, ub, vb):
    dA = np.c_[(ua - cxA) / fA, (va - cyA) / fA, np.ones(len(ua))]
    dA /= np.linalg.norm(dA, axis=1, keepdims=True)
    dB = np.c_[(ub - cxB) / fB, (vb - cyB) / fB, np.ones(len(ub))] @ R.T
    dB /= np.linalg.norm(dB, axis=1, keepdims=True)
    X = np.zeros((len(ua), 3)); dep = np.zeros((len(ua), 2))
    for i in range(len(ua)):
        a, b = dA[i], dB[i]
        sA, sB = np.linalg.lstsq(np.c_[a, -b], t, rcond=None)[0]
        X[i] = 0.5 * (sA * a + t + sB * b)
        dep[i] = sA, sB
    return X, dep


def reproj_fixed(fA, fB, R, t, dt):
    tt = T - dt
    ua = np.interp(tt, pctrel, pcx); va = np.interp(tt, pctrel, pcy)
    # project 3D points from triangulation with current pose to both cameras
    X, dep = triangulate(fA, fB, R, t, ua, va, UB, VB)
    good = (dep[:, 0] > 0) & (dep[:, 1] > 0)
    Z = X[:, 2]
    ua_pred = cxA + fA * X[:, 0] / Z; va_pred = cyA + fA * X[:, 1] / Z
    XB = (X - t) @ R
    ub_pred = cxB + fB * XB[:, 0] / XB[:, 2]; vb_pred = cyB + fB * XB[:, 1] / XB[:, 2]
    errA = np.hypot(ua_pred - ua, va_pred - va)
    errB = np.hypot(ub_pred - UB, vb_pred - VB)
    return ua, va, X, dep, good, errA, errB, ua_pred, va_pred, ub_pred, vb_pred


ua, va, X, dep, good, errA, errB, ua_pred, va_pred, ub_pred, vb_pred = reproj_fixed(fA, fB, R, t, dt0)
out = {}

# ---------- A. residual vs image radius ----------
rA = np.hypot(ua - cxA, va - cyA)
rB = np.hypot(UB - cxB, VB - cyB)
diag = {}
for name, err, r, cy in [("A", errA, rA, cyA), ("B", errB, rB, cyB)]:
    r_pred = np.hypot(ua_pred - cxA, va_pred - cyA) if name == "A" else np.hypot(ub_pred - cxB, vb_pred - cyB)
    radial = r_pred - r
    qs = np.percentile(r, [0, 25, 50, 75, 100])
    bins = []
    for i in range(4):
        lo, hi = qs[i], qs[i + 1]
        m = (r >= lo) & (r <= hi if i == 3 else r < hi) & good
        if m.sum() == 0:
            continue
        bins.append(dict(lo=float(lo), hi=float(hi), n=int(m.sum()), med=float(np.median(err[m])),
                         mean=float(err[m].mean()), p90=float(np.percentile(err[m], 90)),
                         med_radial=float(np.median(radial[m]))))
    corr = float(np.corrcoef(r[good], err[good])[0, 1])
    diag[name] = dict(n=int(good.sum()), med=float(np.median(err[good])), p90=float(np.percentile(err[good], 90)),
                      corr_r=corr, bins=bins)
out["radius_residual"] = diag
print("RADIUS RESIDUALS")
for k, v in diag.items():
    print(k, "corr_r=%.3f med=%.2f p90=%.2f" % (v["corr_r"], v["med"], v["p90"]))
    for b in v["bins"]:
        print("  r %.0f-%.0f n=%d med=%.2f p90=%.2f" % (b["lo"], b["hi"], b["n"], b["med"], b["p90"]))

# ---------- B. bloom / threshold centroid sensitivity ----------
def centroid_near(mask, xy, rd=40):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    best = None
    for k in range(1, n):
        if st[k, 4] < 20:
            continue
        d = np.hypot(cen[k, 0] - xy[0], cen[k, 1] - xy[1])
        if d > rd:
            continue
        if best is None or d < best[0]:
            best = (d, float(cen[k, 0]), float(cen[k, 1]), int(st[k, 4]))
    return best

pc_fs = sorted(glob.glob(os.path.join(DATA, "dual_1218g_pc", "f_*.jpg")))
# select ~40 frames where P>0 and baseline area >= 200, evenly spaced
cand = np.where((tr["pc_p"] > 0) & (tr["pc_area"] >= 200))[0]
idx = cand[np.linspace(0, len(cand) - 1, min(40, len(cand))).astype(int)]
ths = [100, 125, 150, 175, 200, 225, 250]
shifts = {th: [] for th in ths}; areas = {th: [] for th in ths}
for i in idx:
    im = cv2.imread(pc_fs[i])
    if im is None:
        continue
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    chroma = im.max(2) - im.min(2)
    base_xy = (tr["pc_x"][i], tr["pc_y"][i])
    for th in ths:
        m = (gray > th) & (chroma < 60)
        c = centroid_near(m, base_xy, 40)
        if c:
            shifts[th].append([c[1] - base_xy[0], c[2] - base_xy[1]]); areas[th].append(c[3])
pc_bloom = {}
for th in ths:
    if shifts[th]:
        a = np.array(shifts[th]); mag = np.hypot(a[:, 0], a[:, 1])
        pc_bloom[str(th)] = dict(n=len(a), dx_med=float(np.median(a[:, 0])), dy_med=float(np.median(a[:, 1])),
                                 mag_med=float(np.median(mag)), mag_p90=float(np.percentile(mag, 90)),
                                 area_med=float(np.median(areas[th])))
print("PC BLOOM SHIFT (vs baseline threshold 150):")
for th in ths:
    if str(th) in pc_bloom:
        v = pc_bloom[str(th)]
        print(" th%3d n=%d dx=%+.2f dy=%+.2f |shift| med=%.2f p90=%.2f area=%d" % (th, v["n"], v["dx_med"], v["dy_med"], v["mag_med"], v["mag_p90"], v["area_med"]))

# phone bloom: map inlier pair times to phone rows (same filter as track)
rows = [json.loads(l) for l in open(os.path.join(DATA, "dual_1218g_phone", "frames.jsonl")) if l.strip()]
rows = [r for r in rows if tr["pc_fts"][0] <= r["recv"] <= tr["pc_fts"][-1] + 0.05]
ph_t = np.array([r["recv"] for r in rows])
ph_fs = [os.path.join(DATA, "dual_1218g_phone", r["file"]) for r in rows]
# pick inlier pair indices evenly
inlier_idx = np.where(sel)[0]
pick = inlier_idx[np.linspace(0, len(inlier_idx) - 1, min(40, len(inlier_idx))).astype(int)]
p_ths = [200, 225, 240, 245, 250, 253]
ph_shifts = {th: [] for th in p_ths}; ph_areas = {th: [] for th in p_ths}
static = tr["static"]
for j in pick:
    k = np.argmin(np.abs(ph_t - pr["t"][j]))
    im = cv2.imread(ph_fs[k])
    if im is None:
        continue
    base_xy = (pr["uB"][j], pr["vB"][j])
    for th in p_ths:
        m = (im.min(2) >= th).copy()
        m[static > 0] = 0
        c = centroid_near(m, base_xy, 50)
        if c:
            ph_shifts[th].append([c[1] - base_xy[0], c[2] - base_xy[1]]); ph_areas[th].append(c[3])
ph_bloom = {}
for th in p_ths:
    if ph_shifts[th]:
        a = np.array(ph_shifts[th]); mag = np.hypot(a[:, 0], a[:, 1])
        ph_bloom[str(th)] = dict(n=len(a), dx_med=float(np.median(a[:, 0])), dy_med=float(np.median(a[:, 1])),
                                 mag_med=float(np.median(mag)), mag_p90=float(np.percentile(mag, 90)),
                                 area_med=float(np.median(ph_areas[th])))
print("PHONE BLOOM SHIFT (vs min>=250):")
for th in p_ths:
    if str(th) in ph_bloom:
        v = ph_bloom[str(th)]
        print(" th%3d n=%d dx=%+.2f dy=%+.2f |shift| med=%.2f p90=%.2f area=%d" % (th, v["n"], v["dx_med"], v["dy_med"], v["mag_med"], v["mag_p90"], v["area_med"]))
out["bloom"] = dict(pc=pc_bloom, phone=ph_bloom)

# ---------- C. sync dt profile & world sensitivity ----------
dts = np.arange(0.10, 0.2051, 0.005)
prof = []
for dt in dts:
    ua2, va2, X2, dep2, g2, eA2, eB2, *_ = reproj_fixed(fA, fB, R, t, dt)
    m = np.hypot(eA2, eB2)
    prof.append(dict(dt=float(dt), med=float(np.median(m[good])), mean=float(m[good].mean()),
                     medB=float(np.median(eB2[good]))))
best_dt_profile = min(prof, key=lambda x: x["mean"])
print("DT PROFILE (fixed pose) best dt=%.3f mean=%.3f med=%.3f" % (best_dt_profile["dt"], best_dt_profile["mean"], best_dt_profile["med"]))
for p in prof:
    if abs(p["dt"] - best_dt_profile["dt"]) <= 0.031:
        print(" dt=%.3f med=%.3f mean=%.3f medB=%.3f" % (p["dt"], p["med"], p["mean"], p["medB"]))
# world sensitivity to dt shifts
base_ua, base_va, Xbase, depbase, gbase, *_ = reproj_fixed(fA, fB, R, t, dt0)
Wbase = pcA + (Xbase[gbase] * baseline_cm) @ R_A.T
world_dt = {}
for d in [-0.1, -0.0333, -0.01, 0.0, 0.01, 0.0333, 0.1]:
    ua2, va2, X2, dep2, g2, *_ = reproj_fixed(fA, fB, R, t, dt0 + d)
    if g2.sum() != gbase.sum():
        continue
    W2 = pcA + (X2[g2] * baseline_cm) @ R_A.T
    diff = np.linalg.norm(W2 - Wbase, axis=1)
    world_dt[f"{d:+.4f}"] = dict(med_cm=float(np.median(diff)), p90_cm=float(np.percentile(diff, 90)),
                                  bbox=[float(x) for x in (W2.max(0) - W2.min(0))])
print("WORLD SENSITIVITY TO DT (relative to optimum %.4f):" % dt0)
for k, v in world_dt.items():
    print("  d=%s med_shift=%.2fcm p90=%.2f bbox=%s" % (k, v["med_cm"], v["p90_cm"], np.round(v["bbox"], 1)))
out["dt_profile"] = dict(dt0=dt0, profile=prof, best=best_dt_profile, world_sensitivity=world_dt)

# ---------- D. baseline/center measurement uncertainty propagation ----------
rng = np.random.default_rng(0)
# free-pose Xbase in A camera normalized units (baseline=1); world uses measured baseline length and pcA origin
Xu = Xbase[gbase]
for sigma in (0.5, 1.0):
    n = 2000
    dA = rng.normal(0, sigma, size=(n, 3))
    dB = rng.normal(0, sigma, size=(n, 3))
    Apos = pcA[None, :] + dA
    Bpos = phB[None, :] + dB
    Bcm = np.linalg.norm(Bpos - Apos, axis=1)
    # fixed rotation R_A; world points = Apos + Bcm * (X @ R_A.T)
    W = Apos[:, None, :] + Bcm[:, None, None] * (Xu @ R_A.T)[None, :, :]
    axis_std = W.std(0).mean(0)
    # coordinate error at median point
    rd = np.linalg.norm(W - W.mean(0), axis=2)
    med_b = np.median(Bcm)
    print("BASELINE UNC sigma=%.1fcm: baseline mean=%.2f sd=%.2f cm; avg world axis std=%.2f/%.2f/%.2f cm; point dist p90=%.2f cm" % (
        sigma, med_b, Bcm.std(), axis_std[0], axis_std[1], axis_std[2], np.percentile(rd, 90)))
    out.setdefault("baseline_uncertainty", {})[str(sigma)] = dict(baseline_sd_cm=float(Bcm.std()), axis_std_cm=[float(x) for x in axis_std],
                                                                  point_dist_p90_cm=float(np.percentile(rd, 90)))
# rotation assumption sensitivity: 1 deg error in R_A rotates world offset from A by ~distance*sin(1deg)
offset_len = np.linalg.norm(Xu * baseline_cm, axis=1)
print("1deg PC orientation error -> displacement median %.2f cm (range %.2f-%.2f)" % (
    float(np.median(offset_len) * np.radians(1)), float(np.percentile(offset_len, 5) * np.radians(1)), float(np.percentile(offset_len, 95) * np.radians(1))))
out["rotation_1deg_cm_median"] = float(np.median(offset_len) * np.radians(1))

json.dump(out, open(os.path.join(OUT, "dual_1218g_diagnostics.json"), "w"), ensure_ascii=False, indent=1)
print("saved dual_1218g_diagnostics.json")
