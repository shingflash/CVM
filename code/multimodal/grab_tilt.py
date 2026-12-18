import cv2, numpy as np
cap=cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,0.0); cap.set(cv2.CAP_PROP_EXPOSURE,-2.0)
for _ in range(10):
    ok,fr=cap.read()
out=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\phone_view_after_tilt.png"
if ok: cv2.imwrite(out,fr)
print("ok",ok,"mean",round(float(fr.mean()),1) if ok else None)
cap.release()
