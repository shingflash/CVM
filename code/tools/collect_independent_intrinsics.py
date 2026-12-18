# -*- coding: utf-8 -*-
"""Collect the independent checkerboard intrinsic calibrations for both cameras
into one JSON model used for the 1218g dual recalibration.

Models: principal point fixed at the image center and k3 fixed to 0
(CALIB_FIX_PRINCIPAL_POINT | CALIB_FIX_K3); k1, k2, p1, p2 estimated.
"""
import os, json, cv2, numpy as np

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "multimodal")
FLAGS = cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K3


def calibrate_from_dets(dets, pat, image_size, Kinit):
    objp = np.zeros((pat[0] * pat[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pat[0], 0:pat[1]].T.reshape(-1, 2)
    op = [objp.copy() for _ in dets]
    ip = [d.reshape(-1, 1, 2).astype(np.float32) for d in dets]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(op, ip, image_size, Kinit, None, flags=FLAGS)
    return rms, K, dist, objp, op, ip


# ---- phone: frames from phone_calib_phonecalib1218a ----
pd = os.path.join(DATA, "phone_calib_phonecalib1218a")
pm = json.load(open(os.path.join(pd, "capture_meta.json")))
prow = [json.loads(l) for l in open(os.path.join(pd, "frames.jsonl")) if l.strip()]
pts = np.array([r["recv"] for r in prow])
selp = (pts >= pm["t_start"]) & (pts <= pm["t_end"])
ppat = tuple(pm["pattern_inner"])
pdet = []
for i in np.where(selp)[0]:
    im = cv2.imread(os.path.join(pd, prow[i]["file"])); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCornersSB(g, ppat, None)
    if ok:
        pdet.append(c.reshape(-1, 2))
print("phone detections", len(pdet), "/", int(selp.sum()))
Kp0 = np.array([[680.0, 0, 320.0], [0, 680.0, 427.0], [0, 0, 1.0]])
rms_p, Kp, dp, objp_p, op_p, ip_p = calibrate_from_dets(pdet, ppat, (640, 854), Kp0)
print("phone fixed-pp/fixK3 rms", round(float(rms_p), 4), "K", np.round(Kp, 2).tolist(), "dist", np.round(dp.ravel(), 5).tolist())

# ---- PC: frames from pc_calib_pccalib1218a (every 5th) ----
cd = os.path.join(DATA, "pc_calib_pccalib1218a")
cm = json.load(open(os.path.join(cd, "capture_meta.json")))
cpat = tuple(cm["pattern_inner"])
cfts = np.load(os.path.join(cd, "pc_fts.npy"))
cdet = []
for i in range(0, len(cfts), 5):
    im = cv2.imread(os.path.join(cd, "f_%06d.jpg" % i)); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCornersSB(g, cpat, None)
    if ok:
        cdet.append(c.reshape(-1, 2))
print("pc detections", len(cdet), "/", len(range(0, len(cfts), 5)))
Kc0 = np.array([[660.0, 0, 320.0], [0, 660.0, 240.0], [0, 0, 1.0]])
rms_c, Kc, dc, objp_c, op_c, ip_c = calibrate_from_dets(cdet, cpat, (640, 480), Kc0)
print("pc fixed-pp/fixK3 rms", round(float(rms_c), 4), "K", np.round(Kc, 2).tolist(), "dist", np.round(dc.ravel(), 5).tolist())

res = dict(
    note="Independent screen-checkerboard intrinsics, principal point fixed at image center, k3=0, k1/k2/p1/p2 estimated",
    flags="CALIB_FIX_PRINCIPAL_POINT|CALIB_FIX_K3",
    phone=dict(tag="phonecalib1218a", pattern_inner=ppat, image_size=[640, 854], n_views=len(pdet),
               rms=float(rms_p), K=Kp.tolist(), dist=dp.ravel().tolist()),
    pc=dict(tag="pccalib1218a", pattern_inner=cpat, image_size=[640, 480], n_views=len(cdet),
            rms=float(rms_c), K=Kc.tolist(), dist=dc.ravel().tolist()),
)
json.dump(res, open(os.path.join(OUT, "intrinsics_independent_1218a.json"), "w"), ensure_ascii=False, indent=2)
print("saved", os.path.join(OUT, "intrinsics_independent_1218a.json"))
