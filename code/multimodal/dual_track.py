import os, glob, json
import numpy as np
import cv2

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
TAG = "dual_dual_1218f"

def parse_serial(path):
    P = []
    for line in open(path, errors="ignore"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2:
            continue
        try:
            t = float(parts[0])
        except Exception:
            continue
        a = parts[-1].split(",")
        if a[0] == "P" and len(a) >= 3:
            P.append((t, float(a[1]), int(a[2])))
    return np.array(P)

def p_state_at(P, t):
    j = np.searchsorted(P[:, 0], t, "right") - 1
    return int(P[j, 2]) if j >= 0 else -1

def detect_pc(gray, chroma, min_area=60):
    m = ((gray > 150) & (chroma < 60)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for k in range(1, n):
        area = int(st[k, 4])
        if area < min_area:
            continue
        if best is None or area > best[0]:
            best = (area, int(st[k, 0]), int(st[k, 1]), int(st[k, 2]), int(st[k, 3]),
                    float(cen[k, 0]), float(cen[k, 1]))
    return best

def detect_phone(bgr, static_mask, min_val=250, min_area=300):
    m = (bgr.min(2) >= min_val).astype(np.uint8)
    if static_mask is not None:
        m[static_mask > 0] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for k in range(1, n):
        area = int(st[k, 4])
        if area < min_area:
            continue
        if best is None or area > best[0]:
            best = (area, int(st[k, 0]), int(st[k, 1]), int(st[k, 2]), int(st[k, 3]),
                    float(cen[k, 0]), float(cen[k, 1]))
    return best

def main():
    pc_dir = os.path.join(BASE, TAG + "_pc")
    ph_dir = os.path.join(BASE, TAG + "_phone")
    pc_fs = sorted(glob.glob(os.path.join(pc_dir, "f_*.jpg")))
    pc_fts = np.load(os.path.join(pc_dir, "pc_fts.npy"))
    rows = [json.loads(l) for l in open(os.path.join(ph_dir, "frames.jsonl")) if l.strip()]
    rows = [r for r in rows if pc_fts[0] <= r["recv"] <= pc_fts[-1] + 0.05]
    ph_t = np.array([r["recv"] for r in rows])
    ph_fs = [os.path.join(ph_dir, r["file"]) for r in rows]
    print("pc", len(pc_fs), "phone in window", len(ph_fs), "phone fps", len(ph_fs) / (pc_fts[-1] - pc_fts[0]))
    P = parse_serial(os.path.join(BASE, TAG + "_serial.txt"))
    print("P", len(P), "t range", P[0, 0], P[-1, 0], "vals", np.unique(P[:, 2], return_counts=True))

    # static bright mask from phone frames (sample every 4th)
    cnt = None
    ns = 0
    for f in ph_fs[::4]:
        im = cv2.imread(f)
        m = (im.min(2) >= 250).astype(np.int32)
        cnt = m if cnt is None else cnt + m
        ns += 1
    occ = cnt / ns
    static = (occ > 0.35).astype(np.uint8)
    # dilate slightly to remove edges
    static = cv2.dilate(static, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(static, 8)
    print("static comps", [(int(st[k, 4]), int(st[k, 0]), int(st[k, 1]), int(st[k, 2]), int(st[k, 3])) for k in range(1, n) if st[k, 4] > 80])
    cv2.imwrite(os.path.join(BASE, "dual_track_static.png"), static * 255)

    # PC detections
    pc_det = []
    for i, f in enumerate(pc_fs):
        im = cv2.imread(f)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        chroma = im.max(2) - im.min(2)
        det = detect_pc(gray, chroma)
        pc_det.append(det)
    pc_area = np.array([d[0] if d else 0 for d in pc_det])
    pc_x = np.array([d[5] if d else np.nan for d in pc_det])
    pc_y = np.array([d[6] if d else np.nan for d in pc_det])
    pc_p = np.array([p_state_at(P, t) for t in pc_fts])
    print("pc valid", int((pc_area > 0).sum()), "area>=200", int((pc_area >= 200).sum()), "P>0", int((pc_p > 0).sum()))

    # Phone detections
    ph_det = []
    for f in ph_fs:
        im = cv2.imread(f)
        det = detect_phone(im, static)
        ph_det.append(det)
    ph_area = np.array([d[0] if d else 0 for d in ph_det])
    ph_x = np.array([d[5] if d else np.nan for d in ph_det])
    ph_y = np.array([d[6] if d else np.nan for d in ph_det])
    ph_p = np.array([p_state_at(P, t) for t in ph_t])
    print("phone valid", int((ph_area > 0).sum()), "area>=500", int((ph_area >= 500).sum()), "P>0", int((ph_p > 0).sum()))

    # interpolate PC to phone timestamps
    good_pc = np.isfinite(pc_x) & (pc_area >= 100)
    pc_xi = np.interp(ph_t, pc_fts[good_pc], pc_x[good_pc])
    pc_yi = np.interp(ph_t, pc_fts[good_pc], pc_y[good_pc])
    # validity: bracketing good PC samples within 0.06s
    prev_t = np.full(len(ph_t), np.nan); next_t = np.full(len(ph_t), np.nan)
    j = 0
    for i, t in enumerate(ph_t):
        k = np.searchsorted(pc_fts, t)
        for kk in (k - 1, k):
            if 0 <= kk < len(pc_fts) and good_pc[kk]:
                if kk < k or k >= len(pc_fts):
                    prev_t[i] = pc_fts[kk] if kk < k else prev_t[i]
                    if kk >= k: next_t[i] = pc_fts[kk]
                else:
                    next_t[i] = pc_fts[kk]
    # simpler: check nearest good pc timestamp
    gt = pc_fts[good_pc]
    for i, t in enumerate(ph_t):
        k = np.searchsorted(gt, t)
        cand = []
        if k - 1 >= 0: cand.append(gt[k - 1])
        if k < len(gt): cand.append(gt[k])
        dt = min(abs(t - c) for c in cand) if cand else 999
        if dt > 0.08:
            pc_xi[i] = np.nan
            pc_yi[i] = np.nan
    pair = np.isfinite(pc_xi) & np.isfinite(ph_x) & (ph_area >= 400)
    print("paired", int(pair.sum()))
    # outlier filter: require P>0 (board strip on) for both? keep all flagged
    tp = ph_t[pair]
    uA = pc_xi[pair]; vA = pc_yi[pair]; uB = ph_x[pair]; vB = ph_y[pair]
    pAstate = ph_p[pair]
    print("paired P>0", int((pAstate > 0).sum()))
    # print some time samples
    for k in range(0, len(tp), max(1, len(tp) // 25)):
        print("%.2f P%d A=(%.1f,%.1f) B=(%.1f,%.1f)" % (tp[k] - pc_fts[0], pAstate[k], uA[k], vA[k], uB[k], vB[k]))
    np.savez(os.path.join(BASE, "dual_track_pairs.npz"), t=tp, uA=uA, vA=vA, uB=uB, vB=vB, p=pAstate,
             pc_fts=pc_fts, pc_x=pc_x, pc_y=pc_y, pc_area=pc_area, pc_p=pc_p,
             ph_t=ph_t, ph_x=ph_x, ph_y=ph_y, ph_area=ph_area, ph_p=ph_p,
             static=static)
    print("saved", os.path.join(BASE, "dual_track_pairs.npz"))

if __name__ == "__main__":
    main()
