import cv2, numpy as np
cap=cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,0.0)
for ev in [-6,-4,-3,-2,-1,0]:
    cap.set(cv2.CAP_PROP_EXPOSURE, ev)
    for _ in range(6): ok,fr=cap.read()
    print("ev",ev,"mean",round(float(fr.mean()),1),"p99",np.percentile(fr,99))
    cv2.imwrite(rf"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\view_ev{ev}.png",fr)
cap.release()
