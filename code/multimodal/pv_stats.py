import cv2, numpy as np
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
im=cv2.cvtColor(cv2.imread(BASE+r"\phone_view_after_tilt.png"),cv2.COLOR_BGR2RGB)
print(im.shape, im.mean().round(1), im.max())
sm=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
g=sm.mean(2)
print("gray percentiles",np.percentile(g,[50,90,95,99,99.5,100]).round(1))
for thr in [80,120,150,180,200]:
    m=(g>thr).astype(np.uint8); n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
    bl=sorted([(int(st[k,4]),int(st[k,0]),int(st[k,1]),int(st[k,2]),int(st[k,3]),round(float(cen[k][0]),1),round(float(cen[k][1]),1)) for k in range(1,n) if st[k,4]>=10],reverse=True)
    print("thr",thr,bl[:8])
# sample colors bright blobs
for (x,y) in [(85,36),(74,72),(86,107),(198,139),(30,80)]:
    print((x,y), sm[y,x], "in phone_view", im[int(y*2),int(x*2)])
