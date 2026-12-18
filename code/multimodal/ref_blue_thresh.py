# -*- coding: utf-8 -*-
import numpy as np, cv2
fr = np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_ref_phone_1218_frames.npy").astype(np.float32)
med = np.median(fr[3:], 0)
r, g, b = med[..., 0], med[..., 1], med[..., 2]
D = b - np.maximum(r, g)
roi = np.zeros_like(D); roi[180:225, 30:120] = D[180:225, 30:120]
for th in [6, 8, 10, 12, 14, 16]:
    m = (roi > th).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for k in range(1, n):
        a = int(st[k, 4])
        if a >= 20:
            ys, xs = np.nonzero(lab == k)
            comps.append((a, int(st[k, 0]), int(st[k, 1]), int(st[k, 2]), int(st[k, 3]), round(float(xs.mean()), 1), round(float(ys.mean()), 1)))
    comps.sort(reverse=True)
    print("th", th, comps[:4])
# column profile of D summed rows 198..206 and rows 199..205
for y0, y1 in [(198, 207), (199, 206), (197, 208)]:
    prof = D[y0:y1, 30:120].sum(0)
    xs = np.arange(30, 120)
    nz = xs[prof > 15]
    print("band", y0, y1, "cols>15", nz.min(), nz.max(), "profile peaks", sorted([(round(float(p), 0), int(x)) for p, x in zip(prof, xs)], reverse=True)[:8])
# print column profile values compact
prof = D[199:206, 40:95].sum(0)
print("profile x40-94:", [int(round(v)) for v in prof])
