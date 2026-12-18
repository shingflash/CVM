import numpy as np, cv2
D = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_coplanar_1218_"
M = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
fr = np.load(D + "frames.npy"); ft = np.load(D + "fts.npy")
print("shape", fr.shape, "dt", np.round(np.diff(ft).min(), 4), np.round(np.median(np.diff(ft)), 4), np.round(np.diff(ft).max(), 4))
means = fr.reshape(len(fr), -1, 3).mean((1, 2)); print("frame mean pct", np.percentile(means, [0, 5, 50, 95, 100]).round(2))
med = np.median(fr[3:].astype(np.float32), 0)
cv2.imwrite(M + r"\coplanar_median.png", cv2.cvtColor(med.astype(np.uint8), cv2.COLOR_RGB2BGR))
for idx in [0, 300, 600, 900, 1200, 1500, 1790]:
    cv2.imwrite(M + r"\coplanar_frame_%d.png" % idx, cv2.cvtColor(fr[idx], cv2.COLOR_RGB2BGR))
for idx in [100, 400, 700, 1000, 1300]:
    I = fr[idx].max(2).astype(float); bg = np.median(I)
    ys, xs = np.nonzero(I > bg + 20)
    print("idx", idx, "bg", bg, "n>bg+20", len(xs), "max", I.max(), "bbox", (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())) if len(xs) else None)
    if len(xs):
        print("  bbox mean rgb", fr[idx][ys, xs].mean(0).round(1))
# print brightest pixel values top 5 frames
mx = fr.max(3).reshape(len(fr), -1).max(1)
print("frames with max pixels:", [(int(i), int(mx[i])) for i in np.argsort(mx)[-10:]])
