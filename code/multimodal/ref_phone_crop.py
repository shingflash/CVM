# -*- coding: utf-8 -*-
import numpy as np, cv2
BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_ref_phone_1218_"
fr = np.load(BASE + "frames.npy").astype(np.float32)
med = np.median(fr[3:], 0)
# crop region around phone
crop = med[130:240, 30:140]
# normalize brightness
c = np.clip(crop * (255.0 / max(np.percentile(crop, 99.5), 1.0)), 0, 255).astype(np.uint8)
big = cv2.resize(c, (440, 440), interpolation=cv2.INTER_NEAREST)
cv2.imwrite(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\ref_phone_crop_enh.png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
# also average frame of all frames to see fixed phone
avg = fr[3:].mean(0)
crop2 = avg[130:240, 30:140]
c2 = np.clip(crop2 * (255.0 / max(np.percentile(crop2, 99.5), 1.0)), 0, 255).astype(np.uint8)
cv2.imwrite(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\ref_phone_crop_avg.png", cv2.cvtColor(cv2.resize(c2, (440, 440), interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
# print RGB at candidate points
for yy in [180, 185, 190, 195, 200, 205, 210, 215, 220, 225, 230]:
    print("row", yy, "x55-95 mean", med[yy, 55:95].mean(0).round(1), "max", med[yy, 55:95].max(0).round(0))
