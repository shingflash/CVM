# -*- coding: utf-8 -*-
import numpy as np, cv2, json
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr = np.load(BASE + r"\data\mm_ref_phone_1218_frames.npy")
z = np.load(BASE + r"\multimodal\mm_ref_track.npz", allow_pickle=True)
states = z["states"]
ft = np.load(BASE + r"\data\mm_ref_phone_1218_fts.npy")
med = np.median(fr[3:].astype(np.float32), 0)
lum = med.mean(2)
mask = (lum > 45).astype(np.uint8)
n, lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
print("median-frame bright comps:")
for k in sorted(range(1, n), key=lambda q: -st[q, 4])[:12]:
    ys, xs = np.nonzero(lab == k)
    col = med[ys, xs].mean(0).round(1)
    print("area", int(st[k,4]), "bbox", st[k,:4].tolist(), "c", cen[k].round(1).tolist(), "rgb", col.tolist())
# candidate static blob region around (87,35)
for name, (x0, x1, y0, y1) in [("spot_87_35", (72, 100, 20, 50)), ("phone", (55, 105, 195, 225))]:
    vals = []
    for i in range(3, len(fr)):
        im = fr[i, y0:y1, x0:x1].astype(np.float32)
        v = im.mean(0)  # mean RGB of region
        vals.append(v)
    vals = np.array(vals)
    print(name, "mean RGB", vals.mean(0).round(1), "std RGB", vals.std(0).round(1),
          "per-channel pct max", vals.max(0).round(1), "max-min spread", (vals.max(0) - vals.min(0)).round(1))
    # correlation across channels (color shift)
    print(" corr RG/RB/GB", np.corrcoef(vals.T).round(2).tolist())
    # sample colors over time
    idx = np.linspace(0, len(vals) - 1, 8).astype(int)
    print(" colors", [vals[j].round(0).tolist() for j in idx])
