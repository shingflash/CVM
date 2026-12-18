# -*- coding: utf-8 -*-
import time
import cv2

backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
for name, b in backends:
    for idx in (0, 1):
        cap = cv2.VideoCapture(idx, b)
        if not cap.isOpened():
            print(name, idx, "not opened")
            cap.release()
            continue
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        ae = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        ex = cap.get(cv2.CAP_PROP_EXPOSURE)
        gain = cap.get(cv2.CAP_PROP_GAIN)
        wb = cap.get(cv2.CAP_PROP_AUTO_WB)
        print(name, idx, "opened", int(w), "x", int(h), "fps", fps,
              "ae", ae, "ex", ex, "gain", gain, "awb", wb)
        r1 = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
        r2 = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
        r3 = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        print("  set ae return", r1, r2, r3, "now", cap.get(cv2.CAP_PROP_AUTO_EXPOSURE))
        r4 = cap.set(cv2.CAP_PROP_EXPOSURE, -6)
        print("  set ex -6", r4, "now", cap.get(cv2.CAP_PROP_EXPOSURE))
        means = []
        for i in range(20):
            ok, f = cap.read()
            if not ok:
                break
            means.append(float(f.mean()))
            time.sleep(0.05)
        if means:
            print("  mean series", [round(x, 1) for x in means[:8]],
                  "... range", (round(min(means), 2), round(max(means), 2)))
        cap.release()
