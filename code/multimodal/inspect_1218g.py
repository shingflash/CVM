import glob, json, os
import numpy as np, cv2

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
TAG = "dual_1218g"
pc_dir = os.path.join(BASE, TAG + "_pc")
ph_dir = os.path.join(BASE, TAG + "_phone")
pc_fs = sorted(glob.glob(os.path.join(pc_dir, "f_*.jpg")))
pc_fts = np.load(os.path.join(pc_dir, "pc_fts.npy"))
rows = [json.loads(l) for l in open(os.path.join(ph_dir, "frames.jsonl")) if l.strip()]
rows = [r for r in rows if pc_fts[0] <= r["recv"] <= pc_fts[-1] + 0.05]
print("pc", len(pc_fs), len(pc_fts), "phone", len(rows), "pc range", pc_fts[0], pc_fts[-1])

for idx in np.linspace(0, len(pc_fs)-1, 8).astype(int):
    im = cv2.imread(pc_fs[idx]); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); ch = im.max(2) - im.min(2)
    m = ((g > 150) & (ch < 60)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    comps = sorted([(int(st[k,4]), int(st[k,0]), int(st[k,1]), int(st[k,2]), int(st[k,3]), round(float(cen[k,0]),1), round(float(cen[k,1]),1)) for k in range(1,n)], reverse=True)[:4]
    print("P", idx, "mean", round(float(g.mean()),1), "max", int(g.max()), "n", n-1, comps)
for f in rows[::max(1, len(rows)//8)]:
    im = cv2.imread(os.path.join(ph_dir, f["file"]))
    m = (im.min(2) >= 250).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    comps = sorted([(int(st[k,4]), int(st[k,0]), int(st[k,1]), int(st[k,2]), int(st[k,3]), round(float(cen[k,0]),1), round(float(cen[k,1]),1)) for k in range(1,n)], reverse=True)[:4]
    print("ph", f["seq"], round(f["recv"]-pc_fts[0],2), "mean", round(float(im.mean()),1), "max", int(im.max()), "n", n-1, comps)
