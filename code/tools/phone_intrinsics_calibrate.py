# -*- coding: utf-8 -*-
"""Detect the 13x7-screen checkerboard in recorded phone frames and calibrate
phone intrinsics.  Usage: python phone_intrinsics_calibrate.py <tag>
Reads spark_phys/data/phone_calib_<tag>/frames.jsonl + capture_meta.json.
Writes spark_phys/multimodal/phone_intrinsics_<tag>.json and some overlays.
"""
import os
import sys
import json
import cv2
import numpy as np

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "multimodal")
TAG = sys.argv[1] if len(sys.argv) > 1 else "phonecalib1218a"
D = os.path.join(DATA, "phone_calib_%s" % TAG)
meta = json.load(open(os.path.join(D, "capture_meta.json")))
PAT = tuple(meta["pattern_inner"])  # (12, 6)
rows = [json.loads(l) for l in open(os.path.join(D, "frames.jsonl")) if l.strip()]
ts = np.array([r["recv"] for r in rows])
sel = (ts >= meta["t_start"]) & (ts <= meta["t_end"])
print("pattern", PAT, "window frames", int(sel.sum()), "of", len(rows))

det = []
for i in np.where(sel)[0]:
    im = cv2.imread(os.path.join(D, rows[i]["file"]))
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCornersSB(g, PAT, None)
    if not ok:
        continue
    # SB corners are already refined; use them as is
    c = corners.reshape(-1, 2).astype(np.float64)
    w = float(c[:, 0].max() - c[:, 0].min())
    h = float(c[:, 1].max() - c[:, 1].min())
    det.append(dict(i=int(i), file=rows[i]["file"], t=float(ts[i]), corners=c,
                    span_w=w, span_h=h, mean=np.mean(g)))
    # save an overlay for the first few
    if len(det) <= 5:
        ov = im.copy()
        cv2.drawChessboardCorners(ov, PAT, corners, ok)
        cv2.imwrite(os.path.join(DATA, "_phonecalib_det_%d.jpg" % i), ov)
print("detections", len(det))
print("span_w med", round(float(np.median([d["span_w"] for d in det])), 1),
      "range", round(float(min(d["span_w"] for d in det)), 1), round(float(max(d["span_w"] for d in det)), 1))
print("span_h med", round(float(np.median([d["span_h"] for d in det])), 1),
      "range", round(float(min(d["span_h"] for d in det)), 1), round(float(max(d["span_h"] for d in det)), 1))

# Ordering of inner corners: pattern (12, 6)
objp = np.zeros((PAT[0] * PAT[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PAT[0], 0:PAT[1]].T.reshape(-1, 2)
image_size = None
obj_points = []
img_points = []
for d in det:
    im = cv2.imread(os.path.join(D, d["file"]))
    if image_size is None:
        image_size = (im.shape[1], im.shape[0])
    obj_points.append(objp.copy())
    img_points.append(d["corners"].astype(np.float32).reshape(-1, 1, 2))

flags = 0
rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, image_size, None, None, flags=flags)
print("RMS", rms)
print("K\n", K)
print("dist", dist.ravel())
# per-view errors
errs = []
for d, rv, tv, ip in zip(det, rvecs, tvecs, img_points):
    proj, _ = cv2.projectPoints(objp, rv, tv, K, dist)
    e = np.linalg.norm(proj.reshape(-1, 2) - ip.reshape(-1, 2), axis=1)
    errs.append(float(e.mean()))
print("view reproj mean px: med %.3f min %.3f max %.3f" % (np.median(errs), min(errs), max(errs)))

res = dict(tag=TAG, pattern_inner=PAT, image_size=image_size, n_detected=len(det),
           rms=float(rms), K=K.tolist(), dist=dist.ravel().tolist(),
           view_err=[dict(file=d["file"], i=d["i"], t=d["t"],
                          mean_err=errs[k], span_w=d["span_w"], span_h=d["span_h"])
                     for k, d in enumerate(det)],
           selected=[d["file"] for d in det])
json.dump(res, open(os.path.join(OUT, "phone_intrinsics_%s.json" % TAG), "w"),
          ensure_ascii=False, indent=1)
print("saved", os.path.join(OUT, "phone_intrinsics_%s.json" % TAG))
