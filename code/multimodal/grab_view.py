import cv2, time
cap=cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,0.0); cap.set(cv2.CAP_PROP_EXPOSURE,-6.0); cap.set(cv2.CAP_PROP_AUTO_WB,0.0)
for _ in range(8):
    ok,fr=cap.read()
out=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\phone_in_view.png"
cv2.imwrite(out,fr); print("ok",ok,"shape",fr.shape,"mean",fr.mean().round(1),out)
cap.release()
