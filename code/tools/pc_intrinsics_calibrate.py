# -*- coding: utf-8 -*-
"""Detect the phone-screen checkerboard in recorded PC frames and calibrate
the PC webcam intrinsics.  Usage: python pc_intrinsics_calibrate.py <tag>
Reads spark_phys/data/pc_calib_<tag>/, writes
spark_phys/multimodal/pc_intrinsics_<tag>.json.
"""
import os
import sys
import json
import cv2
import numpy as np

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "multimodal")
TAG = sys.argv[1] if len(sys.argv) > 1 else "pccalib1218a"
D = os.path.join(DATA, "pc_calib_%s" % TAG)
meta = json.load(open(os.path.join(D, "capture_meta.json")))
PAT = tuple(meta["pattern_inner"])  # (6, 12)
fts = np.load(os.path.join(D, "pc_fts.npy"))
print("pattern", PAT, "frames", len(fts))

# sample every 5th frame (≈6.7 fps) to cover the motion without redundant views
sel_idx = list(range(0, len(fts), 5))
det = []
for i in sel_idx:
    im = cv2.imread(os.path.join(D, "f_%06d.jpg" % i))
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCornersSB(g, PAT, None)
    if not ok:
        continue
    c = corners.reshape(-1, 2).astype(np.float32)
    w = float(c[:, 0].max() - c[:, 0].min()); h = float(c[:, 1].max() - c[:, 1].min())
    det.append(dict(i=int(i), corners=c, span_w=w, span_h=h))
    if len(det) <= 5:
        ov = im.copy(); cv2.drawChessboardCorners(ov, PAT, corners, ok)
        cv2.imwrite(os.path.join(DATA, "_pccalib_det_%d.jpg" % i), ov)
print("detections", len(det), "of sampled", len(sel_idx))
print("span med", np.round(np.median([[d["span_w"], d["span_h"]] for d in det], axis=0), 1).tolist(),
      "min", np.round(np.min([[d["span_w"], d["span_h"]] for d in det], axis=0), 1).tolist(),
      "max", np.round(np.max([[d["span_w"], d["span_h"]] for d in det], axis=0), 1).tolist())

objp = np.zeros((PAT[0] * PAT[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PAT[0], 0:PAT[1]].T.reshape(-1, 2)
image_size = (640, 480)
Kinit = np.array([[660.0, 0, 320.0], [0, 660.0, 240.0], [0, 0, 1.0]], np.float64)


def calibrate(dets, flags=0, K0=None, D0=None):
    op = [objp.copy() for _ in dets]
    ip = [d["corners"].reshape(-1, 1, 2) for d in dets]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(op, ip, image_size, K0, D0, flags=flags)
    errs = []
    for d, rv, tv in zip(dets, rvecs, tvecs):
        proj, _ = cv2.projectPoints(objp, rv, tv, K, dist)
        e = np.linalg.norm(proj.reshape(-1, 2) - d["corners"], axis=1)
        errs.append(float(e.mean()))
    return rms, K, dist, errs


for name, flags, K0 in [
    ("free5", 0, None),
    ("fixPP_center", cv2.CALIB_FIX_PRINCIPAL_POINT, Kinit),
    ("fixK3", cv2.CALIB_FIX_K3, None),
    ("fixPP_fixK3", cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K3, Kinit),
]:
    rms, K, dist, errs = calibrate(det, flags=flags, K0=K0)
    print("%-15s n=%d rms=%.3f f=(%.1f,%.1f) c=(%.1f,%.1f) dist=%s" % (
        name, len(det), rms, K[0, 0], K[1, 1], K[0, 2], K[1, 2], np.round(dist.ravel(), 4).tolist()))

# split-half stability for the free model
for name, sub in [("first_half", det[:len(det) // 2]), ("second_half", det[len(det) // 2:]),
                  ("odd", det[0::2]), ("even", det[1::2])]:
    rms, K, dist, errs = calibrate(sub)
    print("%-15s n=%d rms=%.3f f=(%.1f,%.1f) c=(%.1f,%.1f)" % (
        name, len(sub), rms, K[0, 0], K[1, 1], K[0, 2], K[1, 2]))

# save main free-fit and fixed-PP results
rms, K, dist, errs = calibrate(det)
res = dict(tag=TAG, pattern_inner=PAT, image_size=image_size, n_detected=len(det),
           sampled_frames=len(sel_idx), rms=float(rms), K=K.tolist(), dist=dist.ravel().tolist(),
           view_err=[dict(i=d["i"], mean_err=errs[k], span_w=d["span_w"], span_h=d["span_h"])
                     for k, d in enumerate(det)],
           fixed_pp=dict(K_init=Kinit.tolist(), flags="CALIB_FIX_PRINCIPAL_POINT",
                         rms=float(calibrate(det, flags=cv2.CALIB_FIX_PRINCIPAL_POINT, K0=Kinit)[0]),
                         K=calibrate(det, flags=cv2.CALIB_FIX_PRINCIPAL_POINT, K0=Kinit)[1].tolist(),
                         dist=calibrate(det, flags=cv2.CALIB_FIX_PRINCIPAL_POINT, K0=Kinit)[2].ravel().tolist()))
json.dump(res, open(os.path.join(OUT, "pc_intrinsics_%s.json" % TAG), "w"), ensure_ascii=False, indent=1)
print("saved", os.path.join(OUT, "pc_intrinsics_%s.json" % TAG))
