import cv2, time, sys, os
import numpy as np
for backend,name in [(cv2.CAP_MSMF,"MSMF")]:
    for (w,h) in [(160,120),(320,240)]:
        cap=cv2.VideoCapture(0, backend)
        if not cap.isOpened():
            print(name,w,h,"OPEN FAIL",flush=True); continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,h)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,0.0); cap.set(cv2.CAP_PROP_EXPOSURE,-6); cap.set(cv2.CAP_PROP_AUTO_WB,0.0)
        ts=[]; t0=time.time(); n=0; m=0.0
        while time.time()-t0<3:
            ok,f=cap.read()
            if ok and f is not None:
                ts.append(time.time()); n+=1; m+=float(f.mean())
        cap.release()
        if len(ts)>1:
            dt=np.diff(ts); print(name,w,h,"frames",n,"fps",round(n/3,1),"mean",round(m/max(n,1),1),"dtmed",round(float(np.median(dt)),4),"maxgap",round(float(dt.max()),3),flush=True)
        else: print(name,w,h,"frames",n,"FAIL",flush=True)
