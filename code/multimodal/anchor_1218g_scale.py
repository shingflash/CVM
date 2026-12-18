# -*- coding: utf-8 -*-
"""Scale-anchor check for dual_1218g.

The user traced a 30-60-90 set square (short leg 7.15 cm, long leg 12.4 cm) on
paper.  Only the short-leg/top-edge endpoints are used here (the PC view cuts
the bottom vertex and the paper is bent).  For each calibration variant in
dual_1218g_sensitivity.json, triangulate the two visible top corners and report
the reconstructed short-leg length in cm under the hand-measured 43.52 cm
baseline.  Correct calibration should give ~7.15 cm.
"""
import json
import os
import cv2
import numpy as np

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "multimodal")
TAG = "anchor1218g6"
cxA, cyA, cxB, cyB = 320.0, 240.0, 320.0, 427.0
pcA = np.array([-35.0, 47.0, 28.9]); phB = np.array([-1.2, 19.7, 26.4])
BASELINE_CM = float(np.linalg.norm(phB - pcA))
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)
KNOWN_SHORT_CM = 7.15

# Approximate edge endpoints in full-image pixels (only used to seed the strip
# search; the actual line is fitted to dark pixels).
SEGS_PC = {"top": ((305, 220), (410, 214)), "long": ((410, 214), (398, 548)),
           "hyp": ((305, 220), (398, 548))}
SEGS_PH = {"top": ((224, 270), (337, 305)), "long": ((337, 305), (303, 538)),
           "hyp": ((224, 270), (303, 538))}


def fit_lines(gray, segs):
    bg = cv2.GaussianBlur(gray, (0, 0), 5)
    diff = bg - gray
    lines = {}
    for sn, (p0, p1) in segs.items():
        A = np.array(p0, float); B = np.array(p1, float)
        d = B - A; L = np.linalg.norm(d); d /= L
        x0 = int(max(0, min(A[0], B[0]) - 12)); x1 = int(min(gray.shape[1], max(A[0], B[0]) + 12))
        y0 = int(max(0, min(A[1], B[1]) - 12)); y1 = int(min(gray.shape[0], max(A[1], B[1]) + 12))
        ys, xs = np.mgrid[y0:y1, x0:x1]
        pts = np.c_[xs.ravel(), ys.ravel()].astype(float)
        tt = (pts - A) @ d
        nn = np.abs(d[0] * (pts[:, 1] - A[1]) - d[1] * (pts[:, 0] - A[0]))
        inside = (tt >= 0) & (tt <= L) & (nn <= 10)
        vals = diff[y0:y1, x0:x1].ravel()
        P = pts[inside & (vals > 4.0)]
        rng = np.random.default_rng(0)
        best = None
        for _ in range(4000):
            i, j = rng.choice(len(P), 2, replace=False)
            p, q = P[i], P[j]
            v = q - p; ln = np.linalg.norm(v)
            if ln < 10:
                continue
            v = v / ln
            dist = np.abs(v[0] * (P[:, 1] - p[1]) - v[1] * (P[:, 0] - p[0]))
            inl = dist < 1.5
            cnt = int(inl.sum())
            if best is None or cnt > best[0]:
                best = (cnt, inl)
        Q = P[best[1]]
        mu = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - mu, full_matrices=False)
        dv = vt[0]
        nvec = np.array([-dv[1], dv[0]])
        c = -(nvec @ mu)
        lines[sn] = (nvec, c, best[0])
    return lines


def intersect(l1, l2):
    A = np.array([l1[0], l2[0]])
    b = np.array([-l1[1], -l2[1]])
    return np.linalg.solve(A, b)


def triangulate_top(fA, fB, R, t, pa, pb):
    dA = np.array([(pa[0] - cxA) / fA, (pa[1] - cyA) / fA, 1.0]); dA /= np.linalg.norm(dA)
    dB = np.array([(pb[0] - cxB) / fB, (pb[1] - cyB) / fB, 1.0]) @ R.T; dB /= np.linalg.norm(dB)
    sA, sB = np.linalg.lstsq(np.c_[dA, -dB], t, rcond=None)[0]
    X = 0.5 * (sA * dA + t + sB * dB)
    return X


def main():
    meta = json.load(open(os.path.join(DATA, "dual_%s_meta.json" % TAG)))
    rows = [json.loads(l) for l in open(os.path.join(DATA, "dual_%s_phone" % TAG, "frames.jsonl")) if l.strip()]
    ph_t = np.array([r["recv"] for r in rows])
    pc_fts = np.load(os.path.join(DATA, "dual_%s_pc" % TAG, "pc_fts.npy"))
    idxs = [0, 15, 30, 45, 60, 75, 90, 105]
    pairs = []
    for idx in idxs:
        tpc = pc_fts[idx]
        j = int(np.argmin(np.abs(ph_t - tpc)))
        pci = cv2.imread(os.path.join(DATA, "dual_%s_pc" % TAG, "f_%06d.jpg" % idx))
        phi = cv2.imread(os.path.join(DATA, "dual_%s_phone" % TAG, rows[j]["file"]))
        gpc = cv2.cvtColor(pci, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gph = cv2.cvtColor(phi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        la = fit_lines(gpc, SEGS_PC); lb = fit_lines(gph, SEGS_PH)
        tl_a = intersect(la["top"], la["hyp"]); tr_a = intersect(la["top"], la["long"])
        tl_b = intersect(lb["top"], lb["hyp"]); tr_b = intersect(lb["top"], lb["long"])
        pairs.append(dict(pc=idx, phone=j, dt=float(ph_t[j] - tpc),
                          tl_a=tl_a.tolist(), tr_a=tr_a.tolist(),
                          tl_b=tl_b.tolist(), tr_b=tr_b.tolist()))
        print("pair pc=%d ph=%d TL_A=%s TR_A=%s TL_B=%s TR_B=%s" % (
            idx, j, np.round(tl_a, 2), np.round(tr_a, 2), np.round(tl_b, 2), np.round(tr_b, 2)))

    sens = json.load(open(os.path.join(OUT, "dual_1218g_sensitivity.json")))
    # soft solution from the saved free calibration (identical to sensitivity row)
    cal = json.load(open(os.path.join(OUT, "dual_1218g_calib_free.json")))
    sols = {}
    for row in sens:
        sols[row["name"]] = dict(fA=float(row["fA"]), fB=float(row["fB"]),
                                 R=np.array(row["R"]), t=np.array(row["t"]))
    sols["calib_free"] = dict(fA=float(cal["fA"]), fB=float(cal["fB"]),
                              R=np.array(cal["R"]), t=np.array(cal["t"]))

    result = {}
    for sname, s in sols.items():
        lens = []
        for pr in pairs:
            Xtl = triangulate_top(s["fA"], s["fB"], s["R"], s["t"], np.array(pr["tl_a"]), np.array(pr["tl_b"]))
            Xtr = triangulate_top(s["fA"], s["fB"], s["R"], s["t"], np.array(pr["tr_a"]), np.array(pr["tr_b"]))
            # length in baseline units, then cm with the hand-measured baseline
            L = float(np.linalg.norm(Xtl - Xtr) * BASELINE_CM)
            lens.append(L)
        lens = np.array(lens)
        result[sname] = dict(known_short_cm=KNOWN_SHORT_CM, n=len(lens),
                             len_med_cm=float(np.median(lens)), len_min_cm=float(lens.min()),
                             len_max_cm=float(lens.max()), len_std_cm=float(lens.std()),
                             ratio_med_vs_known=float(np.median(lens) / KNOWN_SHORT_CM),
                             baseline_scale_factor=float(KNOWN_SHORT_CM / np.median(lens)))
        print("%-22s anchor_short_len_med=%.3f cm (range %.3f-%.3f) ratio=%.3f scale_factor=%.4f" % (
            sname, result[sname]["len_med_cm"], result[sname]["len_min_cm"], result[sname]["len_max_cm"],
            result[sname]["ratio_med_vs_known"], result[sname]["baseline_scale_factor"]))
    json.dump(dict(tag=TAG, pairs=pairs, known_short_cm=KNOWN_SHORT_CM,
                   sources=dict(sensitivity="dual_1218g_sensitivity.json",
                                calib_free="dual_1218g_calib_free.json"),
                   results=result), open(os.path.join(OUT, "dual_anchor1218g_scale.json"), "w"),
              ensure_ascii=False, indent=1)
    print("saved", os.path.join(OUT, "dual_anchor1218g_scale.json"))


if __name__ == "__main__":
    main()
