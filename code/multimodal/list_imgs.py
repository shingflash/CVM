import cv2, numpy as np, glob
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
for f in glob.glob(BASE+r"\phone_view*.png"):
    im=cv2.imread(f); print(f.split("\\")[-1], im.shape, round(float(im.mean()),1), int(im.max()))
