# -*- coding: utf-8 -*-
import numpy as np
DATA = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_ref_phone_1218_frames.npy"
fr = np.load(DATA).astype(np.float32)
med = np.median(fr[3:], 0)
r, g, b = med[..., 0], med[..., 1], med[..., 2]
m = (b > r + 8) & (b > g + 2) & (b > 25)
ys, xs = np.nonzero(m)
sel = (xs > 40) & (xs < 110) & (ys > 185) & (ys < 225)
print("blob px", int(sel.sum()))
for x in sorted(set(xs[sel])):
    yy = ys[sel][xs[sel] == x]
    print("x", x, "y", yy.min(), yy.max(), "n", len(yy), "rgb", med[yy.astype(int), x].mean(0).round(1))
for split in [68, 69, 70, 71, 72, 73, 74]:
    sL = sel & (xs <= split); sR = sel & (xs > split)
    out = []
    for name, s in [("L", sL), ("R", sR)]:
        yy = ys[s]; xx = xs[s]
        w = np.maximum(b[yy, xx] - np.maximum(r[yy, xx], g[yy, xx]), 1e-3)
        out.append((name, int(len(xx)), round(float((xx * w).sum() / w.sum()), 2), round(float((yy * w).sum() / w.sum()), 2)))
    print("split", split, out)
# print RGB grid around blob
print("grid blue (b-r) rows 197-209 cols 58-84:")
for yy in range(197, 210):
    print(yy, " ".join(f"{int(b[yy,x]-max(r[yy,x],g[yy,x])):3d}" for x in range(58, 85)))
