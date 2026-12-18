# -*- coding: utf-8 -*-
import numpy as np, cv2
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr = np.load(BASE + r"\data\mm_ref_phone_1218_frames.npy")
z = np.load(BASE + r"\multimodal\mm_ref_track.npz", allow_pickle=True)
states = z["states"]
# static mask from temporal median bright pixels + phone rect
med = np.median(fr[3:].astype(np.float32), 0)
gl = med.mean(2)
# exclude phone region (x 55-105,y 185-230) and mouse region (70-102,20-52)
static = gl > 42
static[185:235, 50:110] = True
static[15:55, 65:105] = True
static = cv2.dilate(static.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
for i in [430, 440, 450, 460, 480, 520, 900, 960, 1380, 1400, 1450, 1500, 1550]:
    im = fr[i].astype(np.float32); I = im.max(2)
    bg = float(np.median(I))
    m = ((I > max(45.0, bg + 25.0)) & (~static)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    cs = []
    for k in range(1, n):
        a = int(st[k, 4])
        if a < 4: continue
        ys, xs = np.nonzero(lab == k)
        col = im[ys, xs].mean(0)
        cs.append((a, round(float(cen[k, 0]), 1), round(float(cen[k, 1]), 1),
                   [int(v) for v in col.round(0)], [int(st[k, 0]), int(st[k, 1]), int(st[k, 2]), int(st[k, 3])]))
    cs.sort(reverse=True)
    print("\nframe", i, "state", states[i], "bg", round(bg, 1), "mean", round(float(im.mean()), 1), "ncomp", len(cs))
    for c in cs[:10]: print("  ", c)
