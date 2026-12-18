import numpy as np, cv2
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr=np.load(BASE+r"\data\mm_ref_phone_1218_frames.npy")[3:].astype(np.float32)
r,g,b=fr[...,0],fr[...,1],fr[...,2]
for ratio in [1.15,1.3,1.5]:
    m=(b>r*ratio)&(b>g*1.05)&(b>5)
    fc=m.mean(0)
    mask=(fc>0.5).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(mask,8)
    bl=sorted([(int(st[k,4]),int(st[k,0]),int(st[k,1]),int(st[k,2]),int(st[k,3]),round(float(cen[k][0]),1),round(float(cen[k][1]),1),round(float(fc[lab==k].mean()),2)) for k in range(1,n) if st[k,4]>=4],reverse=True)
    print("ratio",ratio,"blobs",bl[:6])
# check hue in anchor window for moderate brightness frames
hsv=cv2.cvtColor(fr.astype(np.uint8),cv2.COLOR_RGB2HSV)
win=hsv[:,195:210,55:90]
for lo,hi in [(90,135),(95,125),(100,130)]:
    print("hue",lo,hi,"frac in window",float(((win[...,0]>=lo)&(win[...,0]<hi)&(win[...,1]>60)).mean().round(4)))
