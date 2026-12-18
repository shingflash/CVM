import cv2
cap=cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
for _ in range(30):
    ok,fr=cap.read()
out=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\phone_in_view_auto.png"
cv2.imwrite(out,fr); print("ok",ok,"shape",fr.shape,"mean",round(float(fr.mean()),1),"min/max",int(fr.min()),int(fr.max()),out)
cap.release()
