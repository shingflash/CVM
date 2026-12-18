import os, glob, json
import numpy as np
import cv2

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
TAG = "dual_1218g"


def parse_serial(path):
    P = []
    S = []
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
            P.append((t, int(a[2])))
        elif a[0] == "S" and len(a) >= 3:
            S.append((t, int(a[2])))
    return np.array(P), np.array(S)


def state_at(P, t):
    j = np.searchsorted(P[:, 0], t, "right") - 1
    return int(P[j, 1]) if j >= 0 else -1


def detect_pc(im, min_area=60):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    chroma = im.max(2) - im.min(2)
    m = ((gray > 150) & (chroma < 60)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for k in range(1, n):
        area = int(st[k, 4])
        if area < min_area:
            continue
        if best is None or area > best["area"]:
            best = dict(area=area, x0=int(st[k, 0]), y0=int(st[k, 1]), w=int(st[k, 2]), h=int(st[k, 3]),
                        x=float(cen[k, 0]), y=float(cen[k, 1]))
    return best


def detect_phone(im, static, min_area=300):
    m = (im.min(2) >= 250).astype(np.uint8)
    if static is not None:
        m[static > 0] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for k in range(1, n):
        area = int(st[k, 4])
        if area < min_area:
            continue
        if best is None or area > best["area"]:
            best = dict(area=area, x0=int(st[k, 0]), y0=int(st[k, 1]), w=int(st[k, 2]), h=int(st[k, 3]),
                        x=float(cen[k, 0]), y=float(cen[k, 1]))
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
    P, S = parse_serial(os.path.join(BASE, TAG + "_serial.txt"))
    print("pc", len(pc_fs), "phone", len(ph_fs), "P", len(P), "S", len(S),
          "P range", P[0, 0] - pc_fts[0], P[-1, 0] - pc_fts[0],
          "P counts", np.unique(P[:, 1], return_counts=True))

    # phone static mask
    cnt = None
    ns = 0
    for f in ph_fs[::3]:
        im = cv2.imread(f)
        m = (im.min(2) >= 250).astype(np.int32)
        cnt = m if cnt is None else cnt + m
        ns += 1
    static = (cnt / ns > 0.35).astype(np.uint8)
    static = cv2.dilate(static, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(static, 8)
    print("static comps", [(int(st[k, 4]), int(st[k, 0]), int(st[k, 1]), int(st[k, 2]), int(st[k, 3]))
                           for k in range(1, n) if st[k, 4] > 80][:10])
    cv2.imwrite(os.path.join(BASE, "dual_1218g_static.png"), static * 255)

    pc_det = [detect_pc(cv2.imread(f)) for f in pc_fs]
    pc_area = np.array([d["area"] if d else 0 for d in pc_det])
    pc_x = np.array([d["x"] if d else np.nan for d in pc_det])
    pc_y = np.array([d["y"] if d else np.nan for d in pc_det])
    pc_p = np.array([state_at(P, t) for t in pc_fts])
    print("pc valid", int((pc_area > 0).sum()), "area>=200", int((pc_area >= 200).sum()),
          "P>0", int((pc_p > 0).sum()), "area quantiles", np.percentile(pc_area[pc_area > 0], [5, 50, 95]))

    ph_det = [detect_phone(cv2.imread(f), static) for f in ph_fs]
    ph_area = np.array([d["area"] if d else 0 for d in ph_det])
    ph_x = np.array([d["x"] if d else np.nan for d in ph_det])
    ph_y = np.array([d["y"] if d else np.nan for d in ph_det])
    ph_p = np.array([state_at(P, t) for t in ph_t])
    print("phone valid", int((ph_area > 0).sum()), "area>=500", int((ph_area >= 500).sum()),
          "P>0", int((ph_p > 0).sum()), "area quantiles", np.percentile(ph_area[ph_area > 0], [5, 50, 95]))
    for k in range(0, len(ph_t), max(1, len(ph_t) // 15)):
        print("ph t=%.2f P%d area=%d xy=(%.1f,%.1f)" % (ph_t[k] - pc_fts[0], ph_p[k], ph_area[k], ph_x[k], ph_y[k]))
    for k in range(0, len(pc_fs), max(1, len(pc_fs) // 15)):
        print("pc t=%.2f P%d area=%d xy=(%.1f,%.1f)" % (pc_fts[k] - pc_fts[0], pc_p[k], pc_area[k], pc_x[k], pc_y[k]))

    np.savez(os.path.join(BASE, "dual_1218g_track.npz"),
             pc_fts=pc_fts, pc_x=pc_x, pc_y=pc_y, pc_area=pc_area, pc_p=pc_p,
             ph_t=ph_t, ph_x=ph_x, ph_y=ph_y, ph_area=ph_area, ph_p=ph_p,
             P=P, S=S, static=static)
    print("saved dual_1218g_track.npz")


if __name__ == "__main__":
    main()
