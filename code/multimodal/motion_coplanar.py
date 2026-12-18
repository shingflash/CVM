import numpy as np, cv2
D = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_coplanar_1218_"
fr = np.load(D + "frames.npy"); ft = np.load(D + "fts.npy"); N = len(fr)
print("N", N, "duration", ft[-1] - ft[0])
for i in range(0, N, 50):
    im = fr[i].astype(np.float32); I = im.max(2); bg = float(np.median(I))
    m = (I > max(50, bg + 25)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for k in range(1, n):
        a = int(st[k, 4])
        if a >= 20:
            y, x = np.nonzero(lab == k)
            comps.append((a, round(float(x.mean()), 1), round(float(y.mean()), 1), int(st[k, 0]), int(st[k, 1]), int(st[k, 2]), int(st[k, 3])))
    comps.sort(reverse=True)
    print("t=%.1f idx=%d mean=%.1f bg=%.0f" % (ft[i] - ft[0], i, im.mean(), bg), comps[:3])
