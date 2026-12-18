# -*- coding: utf-8 -*-
"""Final independent intrinsics: PC from pccalib1218a, phone from the improved
phonecalib1218b session.  Chosen model: principal point fixed at the image
center, k3 fixed to 0; k1,k2,p1,p2 estimated.
"""
import os, json, cv2, numpy as np

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data"); OUT = os.path.join(BASE, "multimodal")
FLAGS = cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K3


def detect_phone(tag):
    d = os.path.join(DATA, "phone_calib_" + tag)
    meta = json.load(open(os.path.join(d, "capture_meta.json")))
    rows = [json.loads(l) for l in open(os.path.join(d, "frames.jsonl")) if l.strip()]
    ts = np.array([r["recv"] for r in rows])
    sel = (ts >= meta["t_start"]) & (ts <= meta["t_end"])
    pat = tuple(meta["pattern_inner"]); dets = []
    for i in np.where(sel)[0]:
        im = cv2.imread(os.path.join(d, rows[i]["file"])); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ok, c = cv2.findChessboardCornersSB(g, pat, None)
        if ok: dets.append(c.reshape(-1, 2))
    return dets, pat, (640, 854)


def detect_pc(tag):
    d = os.path.join(DATA, "pc_calib_" + tag)
    meta = json.load(open(os.path.join(d, "capture_meta.json")))
    pat = tuple(meta["pattern_inner"]); fts = np.load(os.path.join(d, "pc_fts.npy")); dets = []
    for i in range(0, len(fts), 5):
        im = cv2.imread(os.path.join(d, "f_%06d.jpg" % i)); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ok, c = cv2.findChessboardCornersSB(g, pat, None)
        if ok: dets.append(c.reshape(-1, 2))
    return dets, pat, (640, 480)


def calibrate(dets, pat, image_size, Kinit, flags=FLAGS):
    objp = np.zeros((pat[0] * pat[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pat[0], 0:pat[1]].T.reshape(-1, 2)
    op = [objp.copy() for _ in dets]; ip = [d.reshape(-1, 1, 2).astype(np.float32) for d in dets]
    # OpenCV mutates the initial cameraMatrix in place in some versions;
    # always pass a fresh copy (or None for the free-pp fit).
    K0 = None if Kinit is None else Kinit.copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(op, ip, image_size, K0, None, flags=flags, criteria=crit)
    return rms, K, dist


def stability(dets, pat, image_size, Kinit):
    out = {}
    for name, sub in [("all", dets), ("odd", dets[0::2]), ("even", dets[1::2]),
                      ("first_half", dets[:len(dets)//2]), ("second_half", dets[len(dets)//2:])]:
        if len(sub) < 4:
            continue
        rms, K, dist = calibrate(sub, pat, image_size, Kinit)
        out[name] = dict(n=len(sub), rms=float(rms), fx=float(K[0, 0]), fy=float(K[1, 1]),
                         cx=float(K[0, 2]), cy=float(K[1, 2]), dist=dist.ravel().tolist())
    return out


# phone B
pdets, ppat, psize = detect_phone("phonecalib1218b")
Kp0 = np.array([[665.0, 0, 320.0], [0, 665.0, 427.0], [0, 0, 1.0]])
rms_p, Kp, dp = calibrate(pdets, ppat, psize, Kp0)
# PC
cdets, cpat, csize = detect_pc("pccalib1218a")
Kc0 = np.array([[660.0, 0, 320.0], [0, 660.0, 240.0], [0, 0, 1.0]])
rms_c, Kc, dc = calibrate(cdets, cpat, csize, Kc0)
# free-pp reference fits (let OpenCV initialize all intrinsics)
rms_pf, Kpf, dpf = calibrate(pdets, ppat, psize, None, flags=0)
rms_cf, Kcf, dcf = calibrate(cdets, cpat, csize, None, flags=0)
res = dict(
    note="Final independent intrinsics from screen checkerboards; chosen model fixes pp at image center and k3=0.",
    flags="CALIB_FIX_PRINCIPAL_POINT|CALIB_FIX_K3",
    phone=dict(tag="phonecalib1218b", pattern_inner=ppat, image_size=list(psize), n_views=len(pdets),
               rms=float(rms_p), K=Kp.tolist(), dist=dp.ravel().tolist(),
               free_pp=dict(rms=float(rms_pf), K=Kpf.tolist(), dist=dpf.ravel().tolist()),
               stability=stability(pdets, ppat, psize, Kp0)),
    pc=dict(tag="pccalib1218a", pattern_inner=cpat, image_size=list(csize), n_views=len(cdets),
            rms=float(rms_c), K=Kc.tolist(), dist=dc.ravel().tolist(),
            free_pp=dict(rms=float(rms_cf), K=Kcf.tolist(), dist=dcf.ravel().tolist()),
            stability=stability(cdets, cpat, csize, Kc0)),
)
json.dump(res, open(os.path.join(OUT, "intrinsics_independent_final.json"), "w"), ensure_ascii=False, indent=2)
print("phone n", len(pdets), "rms", round(float(rms_p), 4), "K", np.round(Kp, 3).tolist(), "dist", np.round(dp.ravel(), 5).tolist())
print("pc    n", len(cdets), "rms", round(float(rms_c), 4), "K", np.round(Kc, 3).tolist(), "dist", np.round(dc.ravel(), 5).tolist())
print("phone free-pp K", np.round(Kpf, 2).tolist(), "rms", round(float(rms_pf), 4))
print("phone stability", {k: (round(v["fx"], 1), round(v["fy"], 1)) for k, v in res["phone"]["stability"].items()})
print("pc stability", {k: (round(v["fx"], 1), round(v["fy"], 1)) for k, v in res["pc"]["stability"].items()})
