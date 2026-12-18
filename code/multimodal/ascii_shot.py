import numpy as np, cv2
M = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
s = cv2.imread(M + r"\phone_screen_coplanar.png")[:, :, ::-1].astype(np.float32)
I = s.max(2)
chars = " .:-=+*#%@"
print("screenshot brightness grid (60 rows x 40 cols):")
for by in range(0, 2400, 60):
    row = ""
    for bx in range(0, 1080, 27):
        v = I[by:by+60, bx:bx+27].mean()
        row += chars[min(9, int(v / 256 * 10))]
    print("%4d %s" % (by, row))
B = s[..., 2] - np.maximum(s[..., 0], s[..., 1])
ys, xs = np.nonzero(B > 50)
print("blue bbox", xs.min(), xs.max(), ys.min(), ys.max(), "n", len(xs))
for th in [100, 150, 200]:
    m = (I > th).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    comps = sorted([(int(st[k, 4]), int(st[k, 0]), int(st[k, 1]), int(st[k, 2]), int(st[k, 3])) for k in range(1, n) if st[k, 4] >= 200], reverse=True)
    print("bright>", th, "top comps", comps[:12])
# crop phone screenshot center big icon/text save preview downscale
small = cv2.resize(s.astype(np.uint8), (270, 600), interpolation=cv2.INTER_AREA)
cv2.imwrite(M + r"\phone_screen_coplanar_small.png", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
