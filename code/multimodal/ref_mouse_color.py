# -*- coding: utf-8 -*-
import numpy as np
fr = np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_ref_phone_1218_frames.npy")
z = np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_ref_track.npz", allow_pickle=True)
st = z["states"]
box = fr[:, 20:50, 72:100].astype(np.float32)  # N,h,w,3
N = len(fr)
cols = []; poss = []; maxv = []
for i in range(N):
    im = box[i].mean(2)
    iy, ix = np.unravel_index(np.argmax(im), im.shape)
    # average 3x3 around brightest
    y0, y1 = max(0, iy - 1), min(im.shape[0], iy + 2); x0, x1 = max(0, ix - 1), min(im.shape[1], ix + 2)
    cols.append(box[i, y0:y1, x0:x1].mean((0, 1)))
    poss.append((ix + 72, iy + 20)); maxv.append(im[iy, ix])
cols = np.array(cols); poss = np.array(poss); maxv = np.array(maxv)
print("lum mean %.1f min %.1f max %.1f nonzero %.2f" % (maxv.mean(), maxv.min(), maxv.max(), (maxv > 40).mean()))
print("mean color", cols.mean(0).round(1), "std", cols.std(0).round(1))
# color spread R-G, B-G over time
rg = cols[:, 0] - cols[:, 1]; bg = cols[:, 2] - cols[:, 1]
print("R-G pct", np.percentile(rg, [0, 5, 50, 95, 100]).round(1), "B-G pct", np.percentile(bg, [0, 5, 50, 95, 100]).round(1))
print("pos x pct", np.percentile(poss[:, 0], [0, 50, 100]), "y pct", np.percentile(poss[:, 1], [0, 50, 100]))
# print samples where mouse likely on (maxv>100) colors
sel = np.where(maxv > 150)[0]
print("bright frames n", len(sel))
for i in sel[:30:3]:
    print(i, "t=%.1f" % i, "st", st[i], "pos", poss[i].tolist(), "rgb", cols[i].round(0).tolist(), "sat", round(float(cols[i].max() - cols[i].min()), 1))
# correlation with P state brightness? region max vs state
import collections
by = collections.defaultdict(list)
for i in range(N):
    k = tuple(st[i]); by[k[0] + str(k[1])].append(maxv[i])
print("by state:", {k: (len(v), round(float(np.mean(v)), 1)) for k, v in sorted(by.items())})
