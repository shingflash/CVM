# -*- coding: utf-8 -*-
import numpy as np, cv2
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_ref_phone_1218_"
fr = np.load(BASE + "frames.npy")
z = np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_ref_track.npz", allow_pickle=True)
states = z["states"]; ft = np.load(BASE + "fts.npy")
for i in [10, 100, 300, 450, 600, 900, 1050, 1200, 1400, 1500, 1700]:
    im = fr[i].astype(np.float32); I = im.max(2); lum = im.mean(2)
    print("\nframe", i, "t=%.2f" % (ft[i] - ft[0]), "state", states[i], "mean %.1f max %.1f" % (lum.mean(), lum.max()))
    print("phone-region(x55-105,y180-240) mean %.1f max %.1f" % (lum[180:240, 55:105].mean(), I[180:240, 55:105].max()))
    for thr in [60, 100, 150, 200]:
        m = (I > thr).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        cs = []
        for k in range(1, n):
            a = int(st[k, 4])
            if a >= 20:
                cs.append((a, int(st[k, 0]), int(st[k, 1]), int(st[k, 2]), int(st[k, 3]), round(float(cen[k, 0]), 1), round(float(cen[k, 1]), 1)))
        cs.sort(reverse=True)
        print(" thr", thr, "n", len(cs), "top", cs[:4])
    # row/col profile of lum: where is bright
    ys, xs = np.unravel_index(np.argsort(I.ravel())[-20:], I.shape)
    print(" top pixels", [(int(xs[j]), int(ys[j]), round(float(I[ys[j], xs[j]]), 1)) for j in range(0, 20, 4)])
