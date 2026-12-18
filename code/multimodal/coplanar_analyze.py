# -*- coding: utf-8 -*-
"""Analyze coplanar capture: phone + board on same plane, output coordinates relative to fixed phone in cm."""
import numpy as np, cv2, json, sys
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
TAG = sys.argv[1] if len(sys.argv) > 1 else "mm_coplanar_1218"
D = BASE + r"\data\\" + TAG + "_"
M = BASE + r"\multimodal"
fr = np.load(D + "frames.npy")
ft = np.load(D + "fts.npy")
N = len(fr)
# ---- screenshot button union (fixed sensor page) ----
shot = cv2.imread(M + r"\phone_screen_coplanar2.png")[:, :, ::-1].astype(np.float32)
r, g, b = shot[..., 0], shot[..., 1], shot[..., 2]
bm = (b > r + 20) & (b > g + 10) & (b > 50)
n, lab, st, cen = cv2.connectedComponentsWithStats(bm.astype(np.uint8), 8)
btns = sorted([(int(st[k, 4]), k) for k in range(1, n) if st[k, 4] > 5000 and st[k, 1] < 700], reverse=True)
ks = [k for _, k in btns[:2]]
sel = np.isin(lab, ks)
ys, xs = np.nonzero(sel)
u_bbox = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
u_center = np.array([(u_bbox[0] + u_bbox[2]) / 2, (u_bbox[1] + u_bbox[3]) / 2], dtype=np.float64)
w_shot = u_bbox[2] - u_bbox[0]; h_shot = u_bbox[3] - u_bbox[1]
# physical screen: 1080x2400 at 391.885 x 393.29 dpi -> 7.00 x 15.50 cm
W_CM = 1080 / 391.885 * 2.54
H_CM = 2400 / 393.29 * 2.54
# ---- camera blue button bar in median frame ----
med = np.median(fr[3:].astype(np.float32), 0)
rc, gc, bc = med[..., 0], med[..., 1], med[..., 2]
Dblue = bc - np.maximum(rc, gc)
roi = Dblue[190:212, 50:95]
print("blue bar profile per column (y199-205 mean):")
prof = Dblue[199:206, 55:92].mean(0)
print(np.round(prof, 1).tolist())
for th in [5, 8, 10, 12, 15, 20]:
    mask_b = (roi > th).astype(np.uint8)
    n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(mask_b, 8)
    comps = sorted([(int(st2[k, 4]), k) for k in range(1, n2) if st2[k, 4] >= 12], reverse=True)
    if comps:
        k = comps[0][1]; yy, xx = np.nonzero(lab2 == k)
        print("th", th, "bbox x", int(xx.min()) + 50, int(xx.max()) + 50, "y", int(yy.min()) + 190, int(yy.max()) + 190,
              "w", int(xx.max() - xx.min() + 1), "h", int(yy.max() - yy.min() + 1), "n", len(xx),
              "cm/px via width:", round(W_CM * (w_shot / 1080) / (xx.max() - xx.min() + 1), 4))
mask_b = (roi > 8).astype(np.uint8)
n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(mask_b, 8)
k = sorted([k for k in range(1, n2) if st2[k, 4] >= 20], key=lambda k: -st2[k, 4])[0]
yy, xx = np.nonzero(lab2 == k)
c_bbox = np.array([(xx.min() + xx.max() + 1) / 2 + 50, (yy.min() + yy.max() + 1) / 2 + 190], dtype=np.float64)
w_cam = int(xx.max() - xx.min() + 1); h_cam = int(yy.max() - yy.min() + 1)
s_w = w_cam / w_shot; s_h = h_cam / h_shot
cov = np.cov(np.stack([xx.astype(np.float64), yy.astype(np.float64)])); ev, evec = np.linalg.eigh(cov)
axis = evec[:, np.argmax(ev)]
if axis[0] < 0: axis = -axis
ang_cam = float(np.degrees(np.arctan2(axis[1], axis[0])))
# use width-based scale because it is more pixels; report also height-based
s = float(s_w)  # cam px / screen px
ang = np.radians(180.0 + ang_cam)
R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
T = c_bbox - s * (R @ u_center)
center_img = T + s * (R @ np.array([540.0, 1200.0]))
corners = np.array([[0, 0], [1080, 0], [1080, 2400], [0, 2400]], dtype=np.float64)
quad = (corners @ R.T) * s + T
width_px_screen = np.linalg.norm(quad[1] - quad[0])
cm_per_px = W_CM / width_px_screen
print("\nphone anchor: cam blob center", c_bbox.tolist(), "size", w_cam, h_cam, "s_w", round(float(s_w), 4), "s_h", round(float(s_h), 4))
print("angle_img %.2f | screen center %s | screen width_px %.2f | cm/px %.4f" % (180 + ang_cam, center_img.round(2).tolist(), width_px_screen, cm_per_px))
print("screen corners", quad.round(1).tolist())
# ---- temporal persistence static mask ----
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
    m = ((I > max(50.0, bg + 22.0)) & (~static)).astype(np.uint8)
    n3, lab3, st3, cn3 = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for k in range(1, n3):
        a = int(st3[k, 4])
        if a < 4: continue
        y3, x3 = np.nonzero(lab3 == k)
        w3 = np.maximum(I[y3, x3] - bg, 1e-3)
        comps.append({"a": a, "cx": float((x3 * w3).sum() / w3.sum()), "cy": float((y3 * w3).sum() / w3.sum()),
                      "mass": float(w3.sum()), "x0": int(st3[k, 0]), "y0": int(st3[k, 1]),
                      "x1": int(st3[k, 0] + st3[k, 2]), "y1": int(st3[k, 1] + st3[k, 3])})
    ncomp_arr[i] = len(comps)
    if not comps: continue
    big = max(comps, key=lambda c: c["a"])
    seed = big if big["a"] >= 180 else max(comps, key=lambda c: c["mass"])
    def dist(c):
        dx = max(c["x0"] - seed["x1"], seed["x0"] - c["x1"], 0)
        dy = max(c["y0"] - seed["y1"], seed["y0"] - c["y1"], 0)
        return (dx * dx + dy * dy) ** 0.5
    group = [c for c in comps if dist(c) <= 90 or c is seed]
    tot = sum(c["mass"] for c in group)
    bx[i] = sum(c["cx"] * c["mass"] for c in group) / tot
    by[i] = sum(c["cy"] * c["mass"] for c in group) / tot
    bmass[i] = tot; barea[i] = sum(c["a"] for c in group)
    strip_valid[i] = big["a"] >= 180
    status_count[i] = len(group) - (1 if strip_valid[i] else 0)
ok = np.isfinite(bx)
print("\ntracked %d/%d frames (%.1f%%); strip(area>=180) %d; status-LED-assist frames %d" % (
    ok.sum(), N, 100.0 * ok.sum() / N, strip_valid.sum(), (ok & ~strip_valid).sum()))
# coords relative phone screen center
dx_img = bx - center_img[0]; dy_img = by - center_img[1]
dx_cm = dx_img * cm_per_px; dy_cm = dy_img * cm_per_px
# phone-screen plane coordinates (screen px rel center)
qx = np.full(N, np.nan); qy = np.full(N, np.nan)
P = np.stack([dx_img[ok], dy_img[ok]], 1)
Q = (P @ R) / s
qx[ok] = Q[:, 0]; qy[ok] = Q[:, 1]
print("\nboard cluster (image px relative phone screen center):")
print(" x pct", np.percentile(dx_img[ok], [0, 5, 25, 50, 75, 95, 100]).round(1))
print(" y pct", np.percentile(dy_img[ok], [0, 5, 25, 50, 75, 95, 100]).round(1))
print("board cluster (cm relative phone screen center, image axes +x right +y down), cm/px=%.4f:" % cm_per_px)
print(" x_cm pct", np.percentile(dx_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(2))
print(" y_cm pct", np.percentile(dy_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(2))
print(" radial cm pct", np.percentile(np.hypot(dx_cm[ok], dy_cm[ok]), [0, 5, 25, 50, 75, 95, 100]).round(2))
print("phone-screen px rel center (flipped coordinate frame): x pct", np.percentile(qx[ok], [0, 5, 50, 95, 100]).round(1),
      "y pct", np.percentile(qy[ok], [0, 5, 50, 95, 100]).round(1))
# save
out = {"tag": TAG, "n_frames": int(N), "duration_s": float(ft[-1] - ft[0]), "fps": float(1 / np.median(np.diff(ft))),
       "screen_physical_cm": [round(float(W_CM), 3), round(float(H_CM), 3)],
       "camera_button_center": c_bbox.tolist(), "screen_center_img": center_img.tolist(),
       "screen_corners_img": quad.round(2).tolist(), "angle_img_deg": float(180 + ang_cam),
       "scale_cam_px_per_screen_px": s, "cm_per_cam_px": round(float(cm_per_px), 4),
       "tracked_frames": int(ok.sum()), "strip_frames": int(strip_valid.sum()), "status_only_frames": int((ok & ~strip_valid).sum()),
       "valid_frac": round(float(ok.mean()), 4),
       "x_img_px_pct": np.percentile(dx_img[ok], [0, 5, 25, 50, 75, 95, 100]).round(2).tolist(),
       "y_img_px_pct": np.percentile(dy_img[ok], [0, 5, 25, 50, 75, 95, 100]).round(2).tolist(),
       "x_cm_pct": np.percentile(dx_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(3).tolist(),
       "y_cm_pct": np.percentile(dy_cm[ok], [0, 5, 25, 50, 75, 95, 100]).round(3).tolist(),
       "radial_cm_pct": np.percentile(np.hypot(dx_cm[ok], dy_cm[ok]), [0, 5, 25, 50, 75, 95, 100]).round(3).tolist()}
json.dump(out, open(M + r"\coplanar_" + TAG + "_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
np.savez(M + r"\coplanar_" + TAG + "_track.npz", bx=bx, by=by, ft=ft, bmass=bmass, barea=barea,
         strip_valid=strip_valid, status_count=status_count, center_img=center_img, cm_per_px=cm_per_px,
         dx_cm=dx_cm, dy_cm=dy_cm, qx=qx, qy=qy, quad=quad)
# overlay
vis = np.clip(med * (255 / max(np.percentile(med, 99), 1)), 0, 255).astype(np.uint8)
big = cv2.resize(vis, (960, 720), interpolation=cv2.INTER_NEAREST); S = 3
cv2.polylines(big, [np.round(quad * S).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
cv2.circle(big, (int(center_img[0] * S), int(center_img[1] * S)), 7, (0, 255, 0), 2)
# 5cm grid around screen center along image axes
for cmvals in [-15, -10, -5, 0, 5, 10, 15, 20]:
    p0 = ((center_img[0] + cmvals / cm_per_px) * S, (center_img[1] - 20) * S)
    p1 = ((center_img[0] + cmvals / cm_per_px) * S, (center_img[1] + 240) * S)
    cv2.line(big, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (60, 60, 60), 1)
for cmvals in [-20, -15, -10, -5, 0, 5, 10]:
    p0 = ((0) * S, (center_img[1] + cmvals / cm_per_px) * S)
    p1 = ((320) * S, (center_img[1] + cmvals / cm_per_px) * S)
    cv2.line(big, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (60, 60, 60), 1)
gv = np.where(ok)[0]
cmap = cv2.applyColorMap(np.linspace(0, 255, len(gv)).astype(np.uint8), cv2.COLORMAP_JET).reshape(-1, 3)
for j, i in enumerate(gv):
    cv2.circle(big, (int(bx[i] * S), int(by[i] * S)), 2, tuple(int(c) for c in cmap[j]), -1)
cv2.putText(big, "cm grid around fixed phone screen center; board cluster time-colored", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
cv2.imwrite(M + r"\coplanar_" + TAG + "_overlay.png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
print("saved coplanar_%s_results.json / _track.npz / _overlay.png" % TAG)

