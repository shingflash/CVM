# -*- coding: utf-8 -*-
"""Track the board light cluster (big strip + 3 status RGB LEDs) in fixed-phone reference frame."""
import numpy as np, cv2, json
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
D = BASE + r"\data\mm_ref_phone_1218_"
M = BASE + r"\multimodal"
fr = np.load(D + "frames.npy")
ft = np.load(D + "fts.npy")
z = np.load(M + r"\mm_ref_track.npz", allow_pickle=True)
states = z["states"]
N = len(fr)
# ---- phone screenshot buttons (device pixels) ----
shot = cv2.imread(M + r"\phone_now.png")[:, :, ::-1].astype(np.float32)
r, g, b = shot[..., 0], shot[..., 1], shot[..., 2]
bm = (b > r + 20) & (b > g + 10) & (b > 50)
n, lab, st, cen = cv2.connectedComponentsWithStats(bm.astype(np.uint8), 8)
btns = sorted([(int(st[k, 4]), k) for k in range(1, n) if st[k, 4] > 5000 and st[k, 1] < 700], reverse=True)
ks = [k for _, k in btns[:2]]
sel = np.isin(lab, ks)
ys, xs = np.nonzero(sel)
u_bbox = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
u_center = np.array([(u_bbox[0] + u_bbox[2]) / 2, (u_bbox[1] + u_bbox[3]) / 2], dtype=np.float64)
print("screenshot button union", u_bbox.tolist(), "center", u_center.tolist())
# ---- phone blue button bar in camera median frame ----
med = np.median(fr[3:].astype(np.float32), 0)
rc, gc, bc = med[..., 0], med[..., 1], med[..., 2]
Dblue = bc - np.maximum(rc, gc)
roi = np.zeros_like(Dblue); roi[190:212, 50:95] = Dblue[190:212, 50:95]
mask_b = (roi > 8).astype(np.uint8)
n, lab, st, cen = cv2.connectedComponentsWithStats(mask_b, 8)
ks2 = sorted([k for k in range(1, n) if st[k, 4] >= 20], key=lambda k: -st[k, 4])
kb = ks2[0]
ys, xs = np.nonzero(lab == kb)
c_bbox = np.array([(xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2], dtype=np.float64)
w_cam = xs.max() + 1 - xs.min(); h_cam = ys.max() + 1 - ys.min()
w_shot = u_bbox[2] - u_bbox[0]; h_shot = u_bbox[3] - u_bbox[1]
s_w = w_cam / w_shot; s_h = h_cam / h_shot
print("camera button blob bbox", [int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())], "area", len(xs), "center", c_bbox.tolist())
print("scales:", round(float(s_w), 4), round(float(s_h), 4))
# orientation: PCA of camera button blob
cov = np.cov(np.stack([xs, ys])); ev, evec = np.linalg.eigh(cov)
axis = evec[:, np.argmax(ev)]
if axis[0] < 0: axis = -axis
ang_cam = float(np.degrees(np.arctan2(axis[1], axis[0])))
s = 0.045  # width/height scale estimates 0.041..0.053; use mid estimate
ang = np.radians(180.0 + ang_cam)
R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
T = c_bbox - s * (R @ u_center)
center_img = T + s * (R @ np.array([540.0, 1200.0]))
corners = np.array([[0, 0], [1080, 0], [1080, 2400], [0, 2400]], dtype=np.float64)
quad = (corners @ R.T) * s + T
print("phone: angle_img %.2f scale %.4f screen_center %s corners %s" % (180 + ang_cam, s, center_img.round(2).tolist(), quad.round(1).tolist()))
# orientation validation: row-wise white text profile of screenshot near top vs camera brightness below buttons
shot_lum = shot.mean(2)
white_row = (shot_lum > 100).mean(1)
# score camera brightness profile in phone crop (row mean, cols 45-100) vs mapped screenshot row density
camprof = med[100:240, 45:100].mean(2).mean(1)
for flip, rng in [(0, np.arange(100, 240)), (1, np.arange(100, 240))]:
    pass
# quick explicit brightness test: screenshot top 150 rows dense white? print
print("screenshot white frac rows 0-250: %.3f rows 2150-2400: %.3f; button rows 433-564: %.3f" % ((shot_lum[:250] > 100).mean(), (shot_lum[2150:] > 100).mean(), (shot_lum[433:564] > 100).mean()))
# ---- temporal persistence static mask ----
grays = fr.astype(np.float32).max(3)
counts = np.zeros((240, 320), np.float32)
for i in range(N):
    bg = np.median(grays[i])
    counts += (grays[i] > max(45.0, bg + 20.0))
static = counts > 0.45 * N
# phone polygon mask
pm = np.zeros((240, 320), np.uint8)
cv2.fillConvexPoly(pm, np.round(quad).astype(np.int32), 1)
static |= pm.astype(bool)
static = cv2.dilate(static.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
print("static mask fraction", round(float(static.mean()), 3))
# ---- track board cluster ----
sx = np.full(N, np.nan); sy = np.full(N, np.nan); smass = np.zeros(N); sarea = np.zeros(N, np.int32)
bx = np.full(N, np.nan); by = np.full(N, np.nan); bmass = np.zeros(N); barea = np.zeros(N, np.int32)
ncomp_arr = np.zeros(N, np.int32); strip_flag = np.zeros(N, bool); status_flag = np.zeros(N, bool)
for i in range(N):
    im = fr[i].astype(np.float32); I = im.max(2); bg = float(np.median(I))
    m = ((I > max(50.0, bg + 22.0)) & (~static)).astype(np.uint8)
    n, lab, stt, cn = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for k in range(1, n):
        a = int(stt[k, 4])
        if a < 4: continue
        yy, xx = np.nonzero(lab == k)
        w = np.maximum(I[yy, xx] - bg, 1e-3)
        comps.append({"a": a, "cx": float((xx * w).sum() / w.sum()), "cy": float((yy * w).sum() / w.sum()),
                      "mass": float(w.sum()), "x0": int(stt[k, 0]), "y0": int(stt[k, 1]), "x1": int(stt[k, 0] + stt[k, 2]), "y1": int(stt[k, 1] + stt[k, 3])})
    ncomp_arr[i] = len(comps)
    if not comps: continue
    # largest (by area) likely main strip
    big = max(comps, key=lambda c: c["a"])
    # board cluster: all components within 90 px of big (or if no big, link components within 60 px)
    if big["a"] >= 180:
        seed = big; strip_flag[i] = True
    else:
        seed = max(comps, key=lambda c: c["mass"])
    def dist(c):
        dx = max(c["x0"] - seed["x1"], seed["x0"] - c["x1"], 0)
        dy = max(c["y0"] - seed["y1"], seed["y0"] - c["y1"], 0)
        return (dx * dx + dy * dy) ** 0.5
    group = [c for c in comps if dist(c) <= 90 or c is seed]
    # also ensure nearby small status leds around big included
    tot = sum(c["mass"] for c in group)
    bx[i] = sum(c["cx"] * c["mass"] for c in group) / tot
    by[i] = sum(c["cy"] * c["mass"] for c in group) / tot
    bmass[i] = tot; barea[i] = sum(c["a"] for c in group)
    sx[i] = big["cx"]; sy[i] = big["cy"]; smass[i] = big["mass"]; sarea[i] = big["a"]
    if big["a"] >= 180:
        status_flag[i] = len(group) >= 2
# transform to phone-screen and camera-relative coordinates
def to_phone(px, py):
    p = np.stack([px - center_img[0], py - center_img[1]], 1)
    return (p @ R) / s
ok_b = np.isfinite(bx)
ok_s = np.isfinite(sx) & (sarea >= 180)
Qb = to_phone(bx[ok_b], by[ok_b])
Qs = to_phone(sx[ok_s], sy[ok_s])
# note: R maps phone q to image p with flip; inverse is q = R^T p; (p @ R) = R^T p row-vector
print("\nboard cluster tracked %d/%d; strip(area>=180) tracked %d" % (ok_b.sum(), N, ok_s.sum()))
print("board cluster mass pct", np.percentile(bmass[ok_b], [0, 5, 50, 95, 100]).round(0))
print("strip area pct", np.percentile(sarea[ok_s], [0, 5, 50, 95, 100]).round(0))
for name, Q, xx, yy in [("cluster", Qb, bx[ok_b], by[ok_b]), ("strip", Qs, sx[ok_s], sy[ok_s])]:
    print("\n== %s ==" % name)
    print(" image px x pct", np.percentile(xx, [0, 5, 25, 50, 75, 95, 100]).round(1), "y pct", np.percentile(yy, [0, 5, 25, 50, 75, 95, 100]).round(1))
    print(" phone-screen px rel center: x pct", np.percentile(Q[:, 0], [0, 5, 25, 50, 75, 95, 100]).round(1),
          "y pct", np.percentile(Q[:, 1], [0, 5, 25, 50, 75, 95, 100]).round(1))
    print(" normalized (screen px/1080): x", np.percentile(Q[:, 0] / 1080, [0, 5, 50, 95, 100]).round(3),
          "y", np.percentile(Q[:, 1] / 1080, [0, 5, 50, 95, 100]).round(3))
    print(" camera px rel screen center: x pct", np.percentile(xx - center_img[0], [0, 5, 50, 95, 100]).round(1),
          "y", np.percentile(yy - center_img[1], [0, 5, 50, 95, 100]).round(1))
# state breakdown cluster
print("\ncluster tracked by state:")
for kind in ["P", "S"]:
    for lv in range(5 if kind == "P" else 10):
        idx = np.array([i for i, (k, v) in enumerate(states) if k == kind and int(v) == lv])
        if not len(idx): continue
        print("%s%d n%d tracked %d strip %d median_xy(%.1f,%.1f)" % (kind, lv, len(idx), ok_b[idx].sum(), (ok_s & (np.arange(N) >= 0))[idx].sum() if kind=="P" else ok_s[idx].sum(), np.nanmedian(bx[idx]) if ok_b[idx].any() else -1, np.nanmedian(by[idx]) if ok_b[idx].any() else -1))
# geometry & arrays save
geom = {"screenshot_button_union_bbox": [int(v) for v in u_bbox], "screenshot_button_union_center": u_center.tolist(),
        "camera_button_bbox": [int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())],
        "camera_button_center": c_bbox.tolist(), "scale_px_per_screen_px": s, "scale_from_width": float(s_w), "scale_from_height": float(s_h),
        "image_angle_deg": 180 + ang_cam, "T": T.tolist(), "screen_center_img": center_img.tolist(), "screen_corners_img": quad.tolist(),
        "phone_screen_px": [1080, 2400], "note": "button bar union matched; screenshot flipped 180 in camera (phone top toward image bottom); scale 0.045 (width/height scale estimates 0.041-0.053)"}
json.dump(geom, open(M + r"\ref_phone_geometry.json", "w", encoding="utf-8"), indent=2)
np.savez(M + r"\ref_board_coords.npz", bx=bx, by=by, bmass=bmass, barea=barea, bxp=np.where(ok_b, bx, np.nan), byp=np.where(ok_b, by, np.nan),
         sx=sx, sy=sy, sarea=sarea, smass=smass, ft=ft, states=np.array(states, dtype=object),
         strip_valid=ok_s, cluster_valid=ok_b, screen_center=center_img, scale=s, angle_deg=180 + ang_cam, R=R, T=T,
         qx=np.full(N, np.nan), qy=np.full(N, np.nan))
# store phone coords aligned
d = np.load(M + r"\ref_board_coords.npz", allow_pickle=True)
data = {k: d[k] for k in d.files}
qx = np.full(N, np.nan); qy = np.full(N, np.nan); qxs = np.full(N, np.nan); qys = np.full(N, np.nan)
qx[ok_b] = Qb[:, 0]; qy[ok_b] = Qb[:, 1]; qxs[ok_s] = Qs[:, 0]; qys[ok_s] = Qs[:, 1]
data.update(qx=qx, qy=qy, qxs=qxs, qys=qys)
np.savez(M + r"\ref_board_coords.npz", **data)
# overlay visualization
vis = np.clip(med * (255 / max(np.percentile(med, 99), 1)), 0, 255).astype(np.uint8)
big = cv2.resize(vis, (960, 720), interpolation=cv2.INTER_NEAREST); S = 3
cv2.polylines(big, [np.round(quad * S).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
cv2.circle(big, (int(center_img[0] * S), int(center_img[1] * S)), 7, (0, 255, 0), 2)
gv = np.where(ok_b)[0]
cmap = cv2.applyColorMap(np.linspace(0, 255, len(gv)).astype(np.uint8), cv2.COLORMAP_JET).reshape(-1, 3)
for j, i in enumerate(gv):
    cv2.circle(big, (int(bx[i] * S), int(by[i] * S)), 2, tuple(int(c) for c in cmap[j]), -1)
cv2.putText(big, "phone screen (green, origin=center); board cluster track (time colored)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
cv2.imwrite(M + r"\ref_board_overlay.png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
print("saved ref_board_overlay.png / ref_phone_geometry.json / ref_board_coords.npz")
