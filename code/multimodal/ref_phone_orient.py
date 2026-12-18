# -*- coding: utf-8 -*-
"""Determine phone screenshot placement (scale/orientation/translation) in camera image by template matching."""
import numpy as np, cv2
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr = np.load(BASE + r"\data\mm_ref_phone_1218_frames.npy").astype(np.float32)
med = np.median(fr[3:], 0)
avg = fr[3:].mean(0)
shot = cv2.imread(BASE + r"\multimodal\phone_now.png")[:, :, ::-1].astype(np.float32)
# features: blueness and bright (high-pass) map
def feats(im):
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    blue = np.maximum(b - np.maximum(r, g), 0)
    lum = im.mean(2)
    bright = np.maximum(lum - np.median(lum), 0)
    return blue, bright
sb, sbr = feats(shot)
# phone screenshot captured now has "已发送 1274 条" etc., similar enough UI to capture time mostly; blue buttons same
for name, cam in [("med", med), ("avg", avg)]:
    cb, cbr = feats(cam)
    roi_x0, roi_y0, roi_x1, roi_y1 = 0, 80, 180, 240
    print("\nCAM", name)
    for flip in [0, 1]:
        s0 = sb[::-1, ::-1] if flip else sb
        b0 = sbr[::-1, ::-1] if flip else sbr
        best = None
        for s in np.arange(0.020, 0.0701, 0.002):
            w = max(8, int(round(1080 * s))); h = max(8, int(round(2400 * s)))
            if w >= roi_x1 - roi_x0 or h >= roi_y1 - roi_y0:
                continue
            tb = cv2.resize(s0, (w, h), interpolation=cv2.INTER_AREA)
            tr = cv2.resize(b0, (w, h), interpolation=cv2.INTER_AREA)
            if tb.std() < 1e-6:
                continue
            for region, cfeat in [("blue", cb), ("bright", cbr)]:
                t = tb if region == "blue" else tr
                if t.std() < 1e-6:
                    continue
                img = cfeat[roi_y0 - 20:roi_y1, 0:roi_x1]
                res = cv2.matchTemplate(img.astype(np.float32), t.astype(np.float32), cv2.TM_CCOEFF_NORMED)
                _, mx, _, ml = cv2.minMaxLoc(res)
                if best is None or mx > best[0]:
                    best = (float(mx), float(s), region, int(ml[0]), int(ml[1]) + roi_y0 - 20, w, h)
        print("flip", flip, "best", best)
