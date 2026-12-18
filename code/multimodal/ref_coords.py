# -*- coding: utf-8 -*-
"""Final pass: track board LED (excluding fixed phone/RGB-mouse bright spots) and express in fixed-phone reference frame."""
import numpy as np, cv2, json
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
D = BASE + r"\data\mm_ref_phone_1218_"
M = BASE + r"\multimodal"
fr = np.load(D + "frames.npy")
ft = np.load(D + "fts.npy")
z = np.load(M + r"\mm_ref_track.npz", allow_pickle=True)
states = z["states"]
# ---------- phone UI buttons from screenshot ----------
shot = cv2.imread(M + r"\phone_now.png")[:, :, ::-1].astype(np.float32)
r, g, b = shot[..., 0], shot[..., 1], shot[..., 2]
bm = (b > r + 20) & (b > g + 10) & (b > 50)
n, lab, st, cen = cv2.connectedComponentsWithStats(bm.astype(np.uint8), 8)
btns = [(int(st[k, 4]), k) for k in range(1, n) if st[k, 4] > 5000 and st[k, 1] < 700]
btns.sort(reverse=True)
print("screenshot buttons:", [(a, st[k, 0], st[k, 1], st[k, 2], st[k, 3], cen[k].round(1).tolist()) for a, k in btns[:2]])
# union bbox of the two buttons
k = [q for _, q in btns[:2]]
mask_btn = np.isin(lab, k)
ys_s, xs_s = np.nonzero(mask_btn)
u_bbox = (xs_s.min(), ys_s.min(), xs_s.max() + 1, ys_s.max() + 1)
u_center = np.array([(u_bbox[0] + u_bbox[2]) / 2, (u_bbox[1] + u_bbox[3]) / 2], dtype=np.float64)
print("screenshot button union bbox", u_bbox, "center", u_center)
# ---------- phone buttons in camera (median frame) ----------
med = np.median(fr[3:].astype(np.float32), 0)
rc, gc, bc = med[..., 0], med[..., 1], med[..., 2]
bluediff = np.maximum(bc - np.maximum(rc, gc), 0)
cropb = np.zeros_like(bluediff)
cropb[185:220, 40:110] = bluediff[185:220, 40:110]
m = cropb > 5
ys_c, xs_c = np.nonzero(m)
print("camera blue pixels", len(xs_c), "bbox", xs_c.min(), xs_c.max(), ys_c.min(), ys_c.max())
w = np.maximum(bluediff[ys_c, xs_c] ** 1.0, 1e-6)
# weighted centroid of the whole blue bar
c_center = np.array([np.average(xs_c, weights=w), np.average(ys_c, weights=w)])
print("camera button bar weighted center", c_center.round(2), "bbox center", ((xs_c.min() + xs_c.max() + 1) / 2, (ys_c.min() + ys_c.max() + 1) / 2))
# scale from width of union (use 5th-95th percentile to be robust to blur)
sx = np.percentile(xs_c, [2, 98]); sy = np.percentile(ys_c, [2, 98])
w_cam = sx[1] - sx[0]; h_cam = sy[1] - sy[0]
print("camera blue span 2-98pct", sx, sy, "-> w", w_cam, "h", h_cam)
w_shot = u_bbox[2] - u_bbox[0]; h_shot = u_bbox[3] - u_bbox[1]
s_img_from_w = w_cam / w_shot
s_img_from_h = h_cam / h_shot
print("scale candidates: from width %.4f, from height %.4f; screen size ~ x %.1f px, y %.1f px" % (s_img_from_w, s_img_from_h, 1080 * s_img_from_w, 2400 * s_img_from_w))
s = float(s_img_from_w)
# rotation: fit line to blue pixels (major axis)
pts = np.stack([xs_c, ys_c], 1).astype(np.float32)
rect = cv2.minAreaRect(pts)
box = cv2.boxPoints(rect)
# PCA angle
cov = np.cov(np.stack([xs_c, ys_c]))
evals, evecs = np.linalg.eigh(cov)
axis = evecs[:, np.argmax(evals)]
if axis[0] < 0: axis = -axis
ang_cam = float(np.degrees(np.arctan2(axis[1], axis[0])))
print("blue bar PCA angle deg", round(ang_cam, 2), "center", c_center.round(2))
# Phone screenshot orientation in camera: status bar was observed at image y~215-220 just below buttons (buttons y~200-205),
# i.e. screenshot top maps to image DOWN => image = R(180 + tilt) applied to screenshot coords.
ang = np.radians(180.0 + ang_cam)
R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
# p_img = C_img + s * R @ (q - u_center) ; C_img chosen so union center maps to button union center in camera.
# use bbox center for C_img
c_bbox = np.array([(xs_c.min() + xs_c.max() + 1) / 2.0, (ys_c.min() + ys_c.max() + 1) / 2.0])
T = c_bbox - s * R @ u_center
def shot_to_img(q):
    q = np.asarray(q, dtype=np.float64)
    return s * (q @ R.T) + T
center_img = shot_to_img(np.array([540.0, 1200.0]))
print("screen center in camera frame", center_img.round(2), "T", T.round(2), "s", round(s, 5), "angle_deg", round(180 + ang_cam, 2))
corners = np.array([[0, 0], [1080, 0], [1080, 2400], [0, 2400]], dtype=np.float64)
print("screen corners in camera px:", shot_to_img(corners).round(1).tolist())
# ---------- static interference mask (phone + RGB mouse + stationary bright spots) ----------
gl = med.mean(2)
static = gl > 42
# exclude phone rectangle (project):
poly = np.array([shot_to_img(q) for q in corners], dtype=np.float32)
phone_mask = np.zeros((240, 320), np.uint8)
cv2.fillConvexPoly(phone_mask, np.round(poly).astype(np.int32), 1)
static = static & (phone_mask == 0)
# dilate static mask
static = cv2.dilate(static.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
# explicit RGB mouse candidate box around (85, 36)
mouse_box = np.zeros((240, 320), np.uint8)
mouse_box[20:52, 70:102] = 1
static = static | (mouse_box.astype(bool))
# ---------- track LED per frame outside static mask ----------
N = len(fr)
xs = np.full(N, np.nan); ys = np.full(N, np.nan); area = np.zeros(N, np.int32)
mass = np.zeros(N, np.float32); valid = np.zeros(N, bool)
for i in range(N):
    img = fr[i].astype(np.float32); I = img.max(2)
    bg = float(np.median(I))
    thr = max(70.0, bg + 35.0)
    mm = ((I > thr) & (~static)).astype(np.uint8)
    n, lab, stt, cn = cv2.connectedComponentsWithStats(mm, 8)
    best = None
    for c in range(1, n):
        a = int(stt[c, 4])
        if a < 12: continue
        if best is None or a > best[0]:
            best = (a, c)
    if best is not None:
        c = best[1]
        mask = (lab == c) & (I > thr)
        yy, xx = np.nonzero(mask)
        ww = np.maximum(I[mask] - bg, 1e-3)
        xs[i] = float((xx * ww).sum() / ww.sum()); ys[i] = float((yy * ww).sum() / ww.sum())
        area[i] = int(mask.sum()); mass[i] = float(ww.sum()); valid[i] = True
print("tracked outside static mask:", int(valid.sum()), "/", N, "area pct", np.percentile(area[valid], [0, 25, 50, 75, 100]).round(0))
# per P-state summary
for kind in ["P", "S"]:
    for lv in range(5 if kind == "P" else 10):
        idx = np.array([i for i, (k, v) in enumerate(states) if k == kind and int(v) == lv])
        if len(idx) == 0: continue
        good = idx[valid[idx]]
        ar = area[good]
        if len(good):
            print("%s%d frames %d tracked %d area median %.0f" % (kind, lv, len(idx), len(good), np.median(ar)))
        else:
            print("%s%d frames %d tracked 0" % (kind, lv, len(idx)))
# ---------- transform to phone-screen coordinate system ----------
Rinv = R.T
def img_to_shot(p):
    p = np.asarray(p, dtype=np.float64)
    return ((p - T) @ R) / s  # since R orthonormal, (p-T)=s R (q-qc?) check T defined with u_center? T = c - s R u_center; p = s R q + T => q = R^T (p - T)/s
qx = np.full(N, np.nan); qy = np.full(N, np.nan)
ok = valid & np.isfinite(xs) & np.isfinite(ys)
P = np.stack([xs[ok], ys[ok]], 1)
Q = ((P - T) @ R) / s
qx[ok] = Q[:, 0]; qy[ok] = Q[:, 1]
rel_cx = qx - 540.0; rel_cy = qy - 1200.0
# normalized by screen width
print("tracked valid", int(ok.sum()))
print("phone-screen coords (px from screen center): x pct", np.nanpercentile(rel_cx[ok], [0, 5, 50, 95, 100]).round(1),
      "y pct", np.nanpercentile(rel_cy[ok], [0, 5, 50, 95, 100]).round(1))
print("normalized screen units (x/1080, y/1080): x pct", np.nanpercentile(rel_cx[ok] / 1080, [0, 5, 50, 95, 100]).round(3),
      "y pct", np.nanpercentile(rel_cy[ok] / 1080, [0, 5, 50, 95, 100]).round(3))
print("camera px rel to phone screen center: x", np.nanpercentile((xs - center_img[0])[ok], [0, 5, 50, 95, 100]).round(1),
      "y", np.nanpercentile((ys - center_img[1])[ok], [0, 5, 50, 95, 100]).round(1))
# save results
geom = {"screenshot_button_union_bbox": [int(v) for v in u_bbox], "screenshot_button_union_center": u_center.tolist(),
        "camera_blue_bbox": [int(xs_c.min()), int(xs_c.max()), int(ys_c.min()), int(ys_c.max())],
        "camera_button_bar_center": c_bbox.tolist(), "scale_px_per_screen_px": s,
        "image_angle_deg": 180 + ang_cam, "T": T.tolist(), "screen_center_img": center_img.tolist(),
        "screen_corners_img": shot_to_img(corners).tolist(),
        "note": "screenshot top is toward camera bottom; phone UI blue button bar matched"}
json.dump(geom, open(M + r"\ref_phone_geometry.json", "w", encoding="utf-8"), indent=2)
np.savez(M + r"\ref_led_phone_coords.npz", xs=xs, ys=ys, area=area, mass=mass, valid=valid, ft=ft,
         qx=qx, qy=qy, rel_cx=rel_cx, rel_cy=rel_cy, screen_center=center_img, scale=s, angle_deg=180 + ang_cam, T=T,
         states=np.array(states, dtype=object))
# visualization: full frame with phone quad, origin and LED track in phone-frame coords
vis = np.clip(med * (255 / max(np.percentile(med, 99), 1)), 0, 255).astype(np.uint8)
big = cv2.resize(vis, (960, 720), interpolation=cv2.INTER_NEAREST); S = 3
cv2.polylines(big, [np.round(shot_to_img(corners) * S).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
cv2.circle(big, (int(center_img[0] * S), int(center_img[1] * S)), 7, (0, 255, 0), 2)
gv = np.where(ok)[0]
cmap = cv2.applyColorMap(np.linspace(0, 255, len(gv)).astype(np.uint8), cv2.COLORMAP_JET).reshape(-1, 3)
for j, i in enumerate(gv):
    cv2.circle(big, (int(xs[i] * S), int(ys[i] * S)), 2, tuple(int(c) for c in cmap[j]), -1)
cv2.putText(big, "phone screen (green quad, origin=center); board LED track time-colored", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
cv2.imwrite(M + r"\ref_final_overlay.png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
print("saved ref_final_overlay.png / ref_phone_geometry.json / ref_led_phone_coords.npz")
