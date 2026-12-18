# -*- coding: utf-8 -*-
"""Robust board tracking with temporal continuity + P-state anchors for mm_coplanar_1218b."""
import numpy as np, cv2, json
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
TAG = "mm_coplanar_1218b"
D = BASE + r"\data\\" + TAG + "_"
M = BASE + r"\multimodal"
fr = np.load(D + "frames.npy"); ft = np.load(D + "fts.npy"); N = len(fr)
# --- phone anchor from coplanar_analyze2 output ---
res = json.load(open(M + r"\coplanar2_" + TAG + "_results.json", encoding="utf-8"))
center_img = np.array(res["screen_center_img"]); cm_per_px = res["cm_per_cam_px"]
s = res["scale_cam_px_per_screen_px"]; ang = np.radians(res["angle_deg"])
R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
quad = np.array(res["screen_corners_img"])
# --- P states from serial ---
P = []
for ln in open(D + "serial.txt", encoding="utf-8", errors="ignore"):
    try:
        ts, pl = ln.strip().split("\t"); p = pl.split(",")
        if p[0] == "P": P.append((float(ts), int(p[1]), int(p[2])))
    except Exception:
        pass
pa = np.array(P)
pstate = np.full(N, -1, int)
for i in range(N):
    j = np.searchsorted(pa[:, 0], ft[i]) - 1
    if 0 <= j and (ft[i] - pa[j, 0]) < 0.5: pstate[i] = int(pa[j, 2])
# --- background subtraction and candidates ---
Iarr = fr.astype(np.float32).max(3)
med = np.median(Iarr, 0)
cands = []
for i in range(N):
    im = Iarr[i]; bg = float(np.median(im)); d = im - med
    th = max(12.0, 0.35 * bg)
    m = (d > th).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    cs = []
    for k in range(1, n):
        a = int(st[k, 4])
        if a < 8: continue
        yy, xx = np.nonzero(lab == k)
        w = np.maximum(d[yy, xx], 1e-3)
        rgb_mean = fr[i][yy, xx].mean(0)
        cs.append({"a": a, "cx": float((xx * w).sum() / w.sum()), "cy": float((yy * w).sum() / w.sum()),
                   "mass": float(w.sum()), "mx": float(d[yy, xx].max()),
                   "imax": float(im[yy, xx].max()),
                   "chroma": float(rgb_mean.max() - rgb_mean.min()),
                   "x0": int(st[k, 0]), "y0": int(st[k, 1]), "x1": int(st[k, 0] + st[k, 2]), "y1": int(st[k, 1] + st[k, 3])})
    cands.append(cs)
# --- continuity tracking anchored by bright P3/P4 frames ---
bx = np.full(N, np.nan); by = np.full(N, np.nan); conf = np.zeros(N, np.int8); barea = np.zeros(N, int); bmass = np.zeros(N)
last = None
for i in range(N):
    cs = cands[i]
    if not cs:
        continue
    # reliable anchor when strip bright (state 3/4): direct LED saturates (peak ~255), ambient lit objects stay dim
    anchor = None
    if pstate[i] in (3, 4):
        # board's big LED bar = largest near-saturated, low-chroma (white) blob;
        # small RGB status LEDs / mouse lights are chroma-high or small, bg lights are not saturated
        bright = [c for c in cs if c["imax"] >= 220 and c["chroma"] <= 30 and c["a"] >= 60]
        if bright:
            anchor = max(bright, key=lambda c: c["a"])
    if anchor is not None:
        seed = anchor; conf[i] = 2
    elif last is not None:
        # nearest candidate to last point (gate grows conservatively)
        d2 = [((c["cx"] - last[0]) ** 2 + (c["cy"] - last[1]) ** 2) for c in cs]
        j = int(np.argmin(d2))
        if d2[j] <= 25 ** 2:
            seed = cs[j]; conf[i] = 1
        else:
            continue
    else:
        continue
    # group status LEDs / strip parts near seed
    def gap(c):
        dx = max(c["x0"] - seed["x1"], seed["x0"] - c["x1"], 0)
        dy = max(c["y0"] - seed["y1"], seed["y0"] - c["y1"], 0)
        return (dx * dx + dy * dy) ** 0.5
    group = [c for c in cs if (gap(c) <= 55 and c["a"] >= 8) or c is seed]
    tot = sum(c["mass"] for c in group)
    bx[i] = sum(c["cx"] * c["mass"] for c in group) / tot
    by[i] = sum(c["cy"] * c["mass"] for c in group) / tot
    bmass[i] = tot; barea[i] = sum(c["a"] for c in group)
    last = (bx[i], by[i])
ok = np.isfinite(bx)
print("state counts:", {int(q): int((pstate == q).sum()) for q in sorted(set(pstate))})
print("tracked %d/%d (%.1f%%); anchor conf2 %d conf1 %d" % (ok.sum(), N, 100 * ok.mean(), (conf == 2).sum(), (conf == 1).sum()))
jump = np.hypot(np.diff(bx), np.diff(by))
print("jump px pct", np.nanpercentile(jump, [50, 75, 90, 95, 99, 100]).round(1), "n>60:", int((jump > 60).sum()))
# coords relative phone center in screen axes
dx_cm = np.full(N, np.nan); dy_cm = np.full(N, np.nan); qx = np.full(N, np.nan); qy = np.full(N, np.nan)
for i in np.where(ok)[0]:
    v = R.T @ np.array([bx[i] - center_img[0], by[i] - center_img[1]])
    dx_cm[i] = v[0] * cm_per_px; dy_cm[i] = v[1] * cm_per_px
    qx[i] = 540 + v[0] / s; qy[i] = 1200 + v[1] / s
print("overall only conf2:")
m2 = ok & (conf == 2)
print(" n", int(m2.sum()), "x_cm pct", np.percentile(dx_cm[m2], [0, 5, 25, 50, 75, 95, 100]).round(2))
print(" y_cm pct", np.percentile(dy_cm[m2], [0, 5, 25, 50, 75, 95, 100]).round(2))
print(" radial pct", np.percentile(np.hypot(dx_cm[m2], dy_cm[m2]), [0, 5, 25, 50, 75, 95, 100]).round(2))
print("overall all tracked:")
print(" x_cm pct", np.percentile(dx_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(2))
print(" y_cm pct", np.percentile(dy_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(2))
print(" radial pct", np.percentile(np.hypot(dx_cm[ok], dy_cm[ok]), [0, 5, 25, 50, 75, 95, 100]).round(2))
print("screen px x pct", np.percentile(qx[ok], [0, 5, 50, 95, 100]).round(0), "y pct", np.percentile(qy[ok], [0, 5, 50, 95, 100]).round(0))
print("t,x_cm,y_cm,conf,area,state (every ~3s):")
for i in np.linspace(0, N - 1, 20).astype(int):
    if ok[i]:
        print("%.1f %.2f %.2f %d %d %d" % (ft[i] - ft[0], dx_cm[i], dy_cm[i], conf[i], barea[i], pstate[i]))
out = {"tag": TAG, "center_img": center_img.tolist(), "cm_per_px": cm_per_px, "n_frames": N,
       "tracked": int(ok.sum()), "tracked_frac": float(ok.mean()), "anchor_frames": int((conf == 2).sum()),
       "continuity_frames": int((conf == 1).sum()),
       "x_cm_pct_anchor": np.percentile(dx_cm[m2], [0, 5, 25, 50, 75, 95, 100]).round(3).tolist() if m2.any() else [],
       "y_cm_pct_anchor": np.percentile(dy_cm[m2], [0, 5, 25, 50, 75, 95, 100]).round(3).tolist() if m2.any() else [],
       "x_cm_pct_all": np.percentile(dx_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(3).tolist(),
       "y_cm_pct_all": np.percentile(dy_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(3).tolist(),
       "radial_cm_pct_all": np.percentile(np.hypot(dx_cm[ok], dy_cm[ok]), [0, 5, 25, 50, 75, 95, 100]).round(3).tolist()}
json.dump(out, open(M + r"\coplanar3_" + TAG + "_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
np.savez(M + r"\coplanar3_" + TAG + "_track.npz", bx=bx, by=by, ft=ft, conf=conf, bmass=bmass, barea=barea,
         pstate=pstate, dx_cm=dx_cm, dy_cm=dy_cm, qx=qx, qy=qy, center_img=center_img, cm_per_px=cm_per_px, quad=quad, R=R, s=s)
# overlay on median
vis = np.clip(med[..., None] * (255 / max(np.percentile(med, 99), 1)), 0, 255).astype(np.uint8).repeat(3, 2)
big = cv2.resize(vis, (960, 720), interpolation=cv2.INTER_NEAREST); S = 3
cv2.polylines(big, [np.round(quad * S).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
cv2.circle(big, (int(center_img[0] * S), int(center_img[1] * S)), 6, (0, 255, 0), 2)
gv = np.where(ok)[0]
for j, i in enumerate(gv):
    col = (0, 255, 0) if conf[i] == 2 else (0, 180, 255)
    cv2.circle(big, (int(bx[i] * S), int(by[i] * S)), 2, col, -1)
cv2.imwrite(M + r"\coplanar3_" + TAG + "_overlay.png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
print("saved coplanar3_%s_results.json / _track.npz / _overlay.png" % TAG)
