# -*- coding: utf-8 -*-
"""Analyze coplanar capture using the two blue sensor-page buttons at bottom-left as phone anchor."""
import numpy as np, cv2, json, sys
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
TAG = sys.argv[1] if len(sys.argv) > 1 else "mm_coplanar_1218b"
D = BASE + r"\data\\" + TAG + "_"
M = BASE + r"\multimodal"
fr = np.load(D + "frames.npy"); ft = np.load(D + "fts.npy"); N = len(fr)
# ---- screenshot: two blue buttons ----
shot = cv2.imread(M + r"\phone_screen_coplanar2.png")[:, :, ::-1].astype(np.float32)
r, g, b = shot[..., 0], shot[..., 1], shot[..., 2]
bm = (b > r + 20) & (b > g + 10) & (b > 50)
n, lab, st, cen = cv2.connectedComponentsWithStats(bm.astype(np.uint8), 8)
btns = sorted([(int(st[k, 4]), k) for k in range(1, n) if st[k, 4] > 5000 and st[k, 1] < 700], reverse=True)
ks = [k for _, k in btns[:2]]
ks_by_x = sorted(ks, key=lambda k: cen[k][0])
u1 = np.array(cen[ks_by_x[0]], np.float64); u2 = np.array(cen[ks_by_x[1]], np.float64)
u_bbox = np.array([int(st[k, 0]) for k in ks_by_x] + [int(st[k, 0] + st[k, 2]) for k in ks_by_x])
print("screenshot button centers", u1.round(2).tolist(), u2.round(2).tolist())
W_CM = 1080 / 391.885 * 2.54; H_CM = 2400 / 393.29 * 2.54
# ---- camera median: detect the two bars in bottom-left ROI ----
med = np.median(fr[3:], 0).astype(np.float32)
rc, gc, bc = med[..., 0], med[..., 1], med[..., 2]
Dblue = bc - np.maximum(rc, gc)
X0, X1, Y0, Y1 = 55, 130, 228, 240
roi = Dblue[Y0:Y1, X0:X1]
mask = (roi > 3).astype(np.uint8)
n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(mask, 8)
comps = []
for k in range(1, n2):
    a = int(st2[k, 4])
    if a >= 10:
        comps.append((int(st2[k, 0] + X0), int(st2[k, 1] + Y0), int(st2[k, 2]), int(st2[k, 3]), a,
                      float(cen2[k][0] + X0), float(cen2[k][1] + Y0)))
comps.sort(key=lambda c: c[5])
print("camera blue bars:", comps)
assert len(comps) >= 2, "need two blue button bars"
c1 = np.array([comps[0][5], comps[0][6]]); c2 = np.array([comps[1][5], comps[1][6]])
# pick ordering matching screenshot by widths (btn1 is wider 348 vs 228)
if comps[0][2] >= comps[1][2]:
    pass
else:
    u1, u2 = u2, u1
d_shot = u2 - u1; d_cam = c2 - c1
s = float(np.linalg.norm(d_cam) / np.linalg.norm(d_shot))
ang = float(np.arctan2(d_cam[1], d_cam[0]) - np.arctan2(d_shot[1], d_shot[0]))
ang = (ang + np.pi) % (2 * np.pi) - np.pi
R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
T = c1 - s * (R @ u1)
center_img = T + s * (R @ np.array([540.0, 1200.0]))
corners = np.array([[0, 0], [1080, 0], [1080, 2400], [0, 2400]], dtype=np.float64)
quad = (corners @ R.T) * s + T
w_px = np.linalg.norm(quad[1] - quad[0]); h_px = np.linalg.norm(quad[3] - quad[0])
cm_per_px = W_CM / w_px
print("cam bars centers", c1.round(2).tolist(), c2.round(2).tolist(), "dist_shot %.1f dist_cam %.2f" % (np.linalg.norm(d_shot), np.linalg.norm(d_cam)))
print("scale %.5f cam px/shot px, angle %.2f deg, screen center %s, width_px %.2f, cm/px %.4f" % (s, np.degrees(ang), center_img.round(2).tolist(), w_px, cm_per_px))
print("quad", quad.round(1).tolist())
# ---- static mask from temporal persistence ----
grays = fr.astype(np.float32).max(3)
counts = np.zeros((240, 320), np.float32)
for i in range(N):
    bg = float(np.median(grays[i]))
    counts += (grays[i] > max(45.0, bg + 20.0))
static = counts > 0.55 * N
pm = np.zeros((240, 320), np.uint8)
cv2.fillConvexPoly(pm, np.round(quad).astype(np.int32), 1)
static |= pm.astype(bool)
static = cv2.dilate(static.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
print("static mask fraction %.3f" % static.mean())
# ---- track board light cluster ----
bx = np.full(N, np.nan); by = np.full(N, np.nan); bmass = np.zeros(N); barea = np.zeros(N, np.int32)
strip_valid = np.zeros(N, bool); status_count = np.zeros(N, np.int32); ncomp_arr = np.zeros(N, np.int32)
for i in range(N):
    im = fr[i].astype(np.float32); I = im.max(2); bg = float(np.median(I))
    m = ((I > max(45.0, bg + 18.0)) & (~static)).astype(np.uint8)
    n3, lab3, st3, cn3 = cv2.connectedComponentsWithStats(m, 8)
    comps3 = []
    for k in range(1, n3):
        a = int(st3[k, 4])
        if a < 4: continue
        y3, x3 = np.nonzero(lab3 == k)
        w3 = np.maximum(I[y3, x3] - bg, 1e-3)
        comps3.append({"a": a, "cx": float((x3 * w3).sum() / w3.sum()), "cy": float((y3 * w3).sum() / w3.sum()),
                       "mass": float(w3.sum()), "x0": int(st3[k, 0]), "y0": int(st3[k, 1]),
                       "x1": int(st3[k, 0] + st3[k, 2]), "y1": int(st3[k, 1] + st3[k, 3]),
                       "col": im[lab3 == k].mean(0).tolist()})
    ncomp_arr[i] = len(comps3)
    if not comps3: continue
    big = max(comps3, key=lambda c: c["a"])
    seed = big if big["a"] >= 150 else max(comps3, key=lambda c: c["mass"])
    def dist(c):
        dx = max(c["x0"] - seed["x1"], seed["x0"] - c["x1"], 0)
        dy = max(c["y0"] - seed["y1"], seed["y0"] - c["y1"], 0)
        return (dx * dx + dy * dy) ** 0.5
    group = [c for c in comps3 if dist(c) <= 70 or c is seed]
    tot = sum(c["mass"] for c in group)
    bx[i] = sum(c["cx"] * c["mass"] for c in group) / tot
    by[i] = sum(c["cy"] * c["mass"] for c in group) / tot
    bmass[i] = tot; barea[i] = sum(c["a"] for c in group)
    strip_valid[i] = big["a"] >= 150
    status_count[i] = len(group) - (1 if strip_valid[i] else 0)
ok = np.isfinite(bx)
# coordinates relative to phone screen center; axes = phone screen axes (x right, y down on screen)
d = np.stack([bx - center_img[0], by - center_img[1]], 1)
dxs = np.full(N, np.nan); dys = np.full(N, np.nan); dx_cm = np.full(N, np.nan); dy_cm = np.full(N, np.nan)
qx = np.full(N, np.nan); qy = np.full(N, np.nan)
for i in np.where(ok)[0]:
    v = R.T @ d[i]
    dxs[i], dys[i] = v[0], v[1]
    dx_cm[i] = v[0] * cm_per_px; dy_cm[i] = v[1] * cm_per_px
    qx[i] = 540 + v[0] / s; qy[i] = 1200 + v[1] / s
print("\ntracked %d/%d (%.1f%%); strip(area>=150) %d; status-only %d" % (ok.sum(), N, 100 * ok.mean(), strip_valid.sum(), (ok & ~strip_valid).sum()))
print("x_cm pct", np.percentile(dx_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(2))
print("y_cm pct", np.percentile(dy_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(2))
print("radial_cm pct", np.percentile(np.hypot(dx_cm[ok], dy_cm[ok]), [0, 5, 25, 50, 75, 95, 100]).round(2))
print("screen-px x pct", np.percentile(qx[ok], [0, 5, 25, 50, 75, 95, 100]).round(1), "y pct", np.percentile(qy[ok], [0, 5, 25, 50, 75, 95, 100]).round(1))
# per-time sample
print("samples t,x_cm,y_cm,r_cm,area,strip:")
for i in np.linspace(0, N - 1, 16).astype(int):
    if ok[i]: print("%.1f %.2f %.2f %.2f %d %s" % (ft[i] - ft[0], dx_cm[i], dy_cm[i], np.hypot(dx_cm[i], dy_cm[i]), barea[i], strip_valid[i]))
out = {"tag": TAG, "n_frames": int(N), "duration_s": float(ft[-1] - ft[0]), "fps": float(1 / np.median(np.diff(ft))),
       "screen_physical_cm": [round(float(W_CM), 3), round(float(H_CM), 3)],
       "shot_buttons": [u1.tolist(), u2.tolist()], "cam_buttons": [c1.tolist(), c2.tolist()],
       "scale_cam_px_per_screen_px": s, "angle_deg": float(np.degrees(ang)),
       "screen_center_img": center_img.tolist(), "screen_corners_img": quad.round(2).tolist(),
       "screen_width_px": float(w_px), "screen_height_px": float(h_px), "cm_per_cam_px": float(cm_per_px),
       "tracked_frames": int(ok.sum()), "valid_frac": float(ok.mean()), "strip_frames": int(strip_valid.sum()),
       "status_only_frames": int((ok & ~strip_valid).sum()),
       "x_cm_pct": np.percentile(dx_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(3).tolist(),
       "y_cm_pct": np.percentile(dy_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(3).tolist(),
       "radial_cm_pct": np.percentile(np.hypot(dx_cm[ok], dy_cm[ok]), [0, 5, 25, 50, 75, 95, 100]).round(3).tolist(),
       "screen_px_x_pct": np.percentile(qx[ok], [0, 5, 25, 50, 75, 95, 100]).round(1).tolist(),
       "screen_px_y_pct": np.percentile(qy[ok], [0, 5, 25, 50, 75, 95, 100]).round(1).tolist()}
json.dump(out, open(M + r"\coplanar2_" + TAG + "_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
np.savez(M + r"\coplanar2_" + TAG + "_track.npz", bx=bx, by=by, ft=ft, bmass=bmass, barea=barea, strip_valid=strip_valid,
         status_count=status_count, center_img=center_img, cm_per_px=cm_per_px, dx_cm=dx_cm, dy_cm=dy_cm, qx=qx, qy=qy, quad=quad, R=R, s=s)
# overlay
vis = np.clip(med * (255 / max(np.percentile(med, 99), 1)), 0, 255).astype(np.uint8)
big = cv2.resize(vis, (960, 720), interpolation=cv2.INTER_NEAREST); S = 3
cv2.polylines(big, [np.round(quad * S).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
cv2.circle(big, (int(center_img[0] * S), int(center_img[1] * S)), 6, (0, 255, 0), 2)
for cmvals in [-10, -5, 0, 5, 10]:
    p0 = (int((center_img[0] + cmvals / cm_per_px) * S), 0)
    p1 = (int((center_img[0] + cmvals / cm_per_px) * S), 240 * S)
    cv2.line(big, p0, p1, (70, 70, 70), 1)
for cmvals in [-10, -5, 0, 5]:
    p0 = (0, int((center_img[1] + cmvals / cm_per_px) * S))
    p1 = (320 * S, int((center_img[1] + cmvals / cm_per_px) * S))
    cv2.line(big, p0, p1, (70, 70, 70), 1)
gv = np.where(ok)[0]
cmap = cv2.applyColorMap(np.linspace(0, 255, len(gv)).astype(np.uint8), cv2.COLORMAP_JET).reshape(-1, 3)
for j, i in enumerate(gv):
    cv2.circle(big, (int(bx[i] * S), int(by[i] * S)), 2, tuple(int(c) for c in cmap[j]), -1)
cv2.putText(big, "phone quad; board centroid cm rel phone screen center", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
cv2.imwrite(M + r"\coplanar2_" + TAG + "_overlay.png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
print("saved coplanar2_%s_results.json / _track.npz / _overlay.png" % TAG)
