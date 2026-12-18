import numpy as np, cv2
M = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
D = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_coplanar_1218_"
fr = np.load(D + "frames.npy")
med = np.median(fr[3:].astype(np.float32), 0)
I = med.max(2)
chars = " .:-=+*#%@"
for by in range(0, 240, 10):
    row = ""
    for bx in range(0, 320, 10):
        v = I[by:by+10, bx:bx+10].mean()
        row += chars[min(9, int(v / 256 * 10))]
    print("%3d %s" % (by, row))
print("    " + "".join(str((x // 10) % 10) for x in range(0, 320, 10)))
# blue excess map
B = med[..., 2] - np.maximum(med[..., 0], med[..., 1])
print("\nblue excess map (threshold-ish): max", B.max())
for by in range(0, 240, 10):
    row = ""
    for bx in range(0, 320, 10):
        v = B[by:by+10, bx:bx+10].max()
        row += "B" if v > 25 else ("b" if v > 12 else ".")
    print("%3d %s" % (by, row))
# save bright crop bottom right upscaled nearest
crop = med[150:240, 110:260]
crop_u = cv2.resize(crop.astype(np.uint8), (600, 360), interpolation=cv2.INTER_NEAREST)
cv2.imwrite(M + r"\coplanar_crop_br.png", cv2.cvtColor(crop_u, cv2.COLOR_RGB2BGR))
# and exposure-normalized crop
crop_n = np.clip(crop * (255 / max(crop.max(), 1)), 0, 255).astype(np.uint8)
cv2.imwrite(M + r"\coplanar_crop_br_norm.png", cv2.cvtColor(cv2.resize(crop_n, (600, 360), interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
# horizontal/vertical profiles of bright region
ys, xs = np.nonzero(I > 80)
print("bright>80 bbox", xs.min(), xs.max(), ys.min(), ys.max(), "n", len(xs))
