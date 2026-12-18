import numpy as np, cv2, sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "mm_coplanar_1218b"
D = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\\" + TAG + "_"
M = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
fr = np.load(D + "frames.npy"); ft = np.load(D + "fts.npy")
print("frames", fr.shape, "mean", round(float(fr.mean()), 2))
med = np.median(fr[3:].astype(np.float32), 0)
I = med.max(2)
chars = " .:-=+*#%@"
print("median brightness ASCII (10px blocks):")
for by in range(0, 240, 10):
    row = ""
    for bx in range(0, 320, 10):
        v = I[by:by+10, bx:bx+10].mean()
        row += chars[min(9, int(v / 256 * 10))]
    print("%3d %s" % (by, row))
r, g, b = med[..., 0], med[..., 1], med[..., 2]
B = b - np.maximum(r, g)
print("\nblue components:")
for th in [4, 6, 8, 10, 12, 15, 20, 30]:
    m = (B > th).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for k in range(1, n):
        a = int(st[k, 4])
        if a >= 8:
            comps.append((a, [int(v) for v in st[k, :4]], med[lab == k].mean(0).round(0).tolist(), [round(float(cen[k][0]), 1), round(float(cen[k][1]), 1)]))
    comps.sort(reverse=True)
    print("th", th, "n>=8", len(comps), comps[:8])
# bright comps
print("\nbright comps:")
for th in [50, 70, 90, 120, 160]:
    m = (I > th).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for k in range(1, n):
        a = int(st[k, 4])
        if a >= 15:
            comps.append((a, [int(v) for v in st[k, :4]], med[lab == k].mean(0).round(0).tolist(), [round(float(cen[k][0]), 1), round(float(cen[k][1]), 1)]))
    comps.sort(reverse=True)
    print("th", th, "n>=15", len(comps), comps[:8])
# save median enhanced and top bright frame
crop = np.clip(med * 3.0, 0, 255).astype(np.uint8)
cv2.imwrite(M + r"\coplanar_%s_median.png" % TAG, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
for idx in [0, 300, 600, 900, 1200, 1500]:
    cv2.imwrite(M + r"\coplanar_%s_frame%d.png" % (TAG, idx), cv2.cvtColor(fr[idx], cv2.COLOR_RGB2BGR))
# motion: brightest nonstatic comps samples
for i in range(0, len(fr), 80):
    im = fr[i].astype(np.float32); Ii = im.max(2); bg = float(np.median(Ii))
    m = (Ii > max(45, bg + 18)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for k in range(1, n):
        a = int(st[k, 4])
        if a >= 40:
            y, x = np.nonzero(lab == k)
            comps.append((a, round(float(x.mean()), 1), round(float(y.mean()), 1), [int(v) for v in st[k, :4]]))
    comps.sort(reverse=True)
    print("t=%.1f" % (ft[i] - ft[0]), "bgtot", round(float(im.mean()), 1), comps[:4])
