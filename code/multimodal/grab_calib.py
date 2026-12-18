# -*- coding: utf-8 -*-
import sys, time
sys.path.append(r"D:\Python312\Lib\site-packages")
import numpy as np, cv2
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0); cap.set(cv2.CAP_PROP_EXPOSURE, -6)
cap.set(cv2.CAP_PROP_AUTO_WB, 0.0)
time.sleep(0.5)
frames = []
for _ in range(20):
    ok, f = cap.read()
    if ok:
        frames.append(cv2.cvtColor(cv2.resize(f, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
cap.release()
fr = np.stack(frames).astype(np.float32)
med = np.median(fr, 0)
print("frames", len(frames), "mean", round(float(med.mean()), 1), "max", float(med.max()))
np.save(BASE + r"\calib_white_frame.npy", med.astype(np.uint8))
cv2.imwrite(BASE + r"\calib_white.png", cv2.cvtColor(med.astype(np.uint8), cv2.COLOR_RGB2BGR))
# white region mask
g = med.mean(2); sat = med.max(2) - med.min(2)
mask = ((g > 180) & (sat < 40)).astype(np.uint8)
n, lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
bl = sorted([(int(st[k, 4]), k) for k in range(1, n)], reverse=True)[:5]
print("white blobs", [(a, st[k].tolist(), cen[k].round(1).tolist()) for a, k in bl])
if bl:
    a, k = bl[0]
    m = (lab == k).astype(np.uint8)
    ys, xs = np.nonzero(m)
    print("bbox", xs.min(), xs.max(), ys.min(), ys.max(), "centroid", xs.mean().round(2), ys.mean().round(2))
    ys2 = ys.astype(np.float32); xs2 = xs.astype(np.float32)
    pts = np.stack([xs2, ys2], 1).astype(np.float32)
    rect = cv2.minAreaRect(pts); box = cv2.boxPoints(rect)
    print("minAreaRect", rect, "box", box.round(1).tolist())
