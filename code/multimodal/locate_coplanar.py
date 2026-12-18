import numpy as np, cv2
M = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
D = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_coplanar_1218_"
shot = cv2.imread(M + r"\phone_screen_coplanar.png")[:, :, ::-1].astype(np.float32)
r, g, b = shot[..., 0], shot[..., 1], shot[..., 2]
bm = (b > r + 20) & (b > g + 10) & (b > 50)
n, lab, st, cen = cv2.connectedComponentsWithStats(bm.astype(np.uint8), 8)
print("screenshot blue blobs (area>3000):")
for k in sorted(range(1, n), key=lambda k: -st[k, 4])[:8]:
    if st[k, 4] > 3000:
        print(" area", int(st[k, 4]), "bbox", st[k, :4].tolist(), "mean", shot[lab == k].mean(0).round(1))
print("screenshot mean rgb", shot.reshape(-1, 3).mean(0).round(1), "brighter than 100 frac", float((shot.max(2) > 100).mean()))
fr = np.load(D + "frames.npy")
med = np.median(fr[3:].astype(np.float32), 0)
r, g, b = med[..., 0], med[..., 1], med[..., 2]
print("median mean rgb", med.reshape(-1, 3).mean(0).round(1), "max", med.max())
# blue-dominant in camera median
Dblue = b - np.maximum(r, g)
for th in [8, 15, 25, 40]:
    m = (Dblue > th).astype(np.uint8)
    n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(m, 8)
    comps = [(int(st2[k, 4]), int(st2[k, 0]), int(st2[k, 1]), int(st2[k, 2]), int(st2[k, 3])) for k in range(1, n2) if st2[k, 4] >= 30]
    comps.sort(reverse=True)
    print("camera blue th", th, "ncomp>=30:", len(comps), comps[:8])
# bright static regions in median
I = med.max(2)
print("median I pct", np.percentile(I, [50, 90, 95, 99, 99.9, 100]).round(1))
for th in [60, 80, 100, 120]:
    m = (I > th).astype(np.uint8)
    n3, lab3, st3, cen3 = cv2.connectedComponentsWithStats(m, 8)
    comps = [(int(st3[k, 4]), int(st3[k, 0]), int(st3[k, 1]), int(st3[k, 2]), int(st3[k, 3]), med[lab3 == k].mean(0).round(0).tolist()) for k in range(1, n3) if st3[k, 4] >= 20]
    comps.sort(reverse=True)
    print("median bright>", th, "n:", len(comps), comps[:6])
# save annotated median with blue mask and bright boxes
vis = np.clip(med * 2.0, 0, 255).astype(np.uint8)
big = cv2.resize(vis, (640, 480), interpolation=cv2.INTER_NEAREST)
cv2.imwrite(M + r"\coplanar_median_bright.png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
# per-frame brightest bbox & blue counts first 5, middle, last
for idx in [0, 50, 300, 600, 900, 1200, 1500, 1790]:
    im = fr[idx].astype(np.float32); ri, gi, bi = im[..., 0], im[..., 1], im[..., 2]
    d = bi - np.maximum(ri, gi)
    print("frame", idx, "mean", round(float(im.mean()), 1), "blue>15 px", int((d > 15).sum()), "max", float(im.max()))
