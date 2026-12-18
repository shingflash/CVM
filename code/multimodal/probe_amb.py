import sys, time
sys.path.append(r"D:\Python312\Lib\site-packages")
import cv2, numpy as np
cap=cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,320); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,240); cap.set(cv2.CAP_PROP_FPS,30)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,0.0); cap.set(cv2.CAP_PROP_EXPOSURE,-6); cap.set(cv2.CAP_PROP_AUTO_WB,0.0)
print("opened",cap.isOpened(),"auto_exp",cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),"exposure",cap.get(cv2.CAP_PROP_EXPOSURE),"gain",cap.get(cv2.CAP_PROP_GAIN), flush=True)
t0=time.time(); ms=[]
for i in range(20):
    ok,f=cap.read()
    if not ok: continue
    rgb=cv2.cvtColor(f,cv2.COLOR_BGR2RGB); ms.append(rgb.astype(np.float32).mean())
dt=time.time()-t0
cap.release()
print("frames",len(ms),"fps",len(ms)/dt,"brightness mean %.1f min %.1f max %.1f"%(np.mean(ms),np.min(ms),np.max(ms)))
