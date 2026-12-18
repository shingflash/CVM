import numpy as np, cv2
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr=np.load(BASE+r"\data\mm_ref_phone_1218_frames.npy")[3:].astype(np.float32)
r,g,b=fr[...,0],fr[...,1],fr[...,2]
# greenish or blueish bright relative
green=((g>r+15)&(g>b+5)&(g>40)).mean(0)
blue=((b>r+15)&(b>g+5)&(b>40)).mean(0)
for name,mp in [("green",green),("blue",blue)]:
    mask=(mp>0.1).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(mask,8)
    bl=sorted([(int(st[k,4]),int(st[k,0]),int(st[k,1]),int(st[k,2]),int(st[k,3]),round(float(cen[k][0]),1),round(float(cen[k][1]),1)) for k in range(1,n) if st[k,4]>=5],reverse=True)
    print(name,"max frac",round(float(mp.max()),2),"blobs",bl[:10])
# find max green score pixel clusters in median
med=np.median(fr,0)
gr=med[...,1]-(med[...,0]+med[...,2])/2
print("green score pct",np.percentile(gr,[50,90,99,99.9,100]).round(1))
idx=np.unravel_index(np.argmax(gr),gr.shape); print("argmax green median",idx,med[idx])
# inspect sensor page colors? count pixels where g>r+10
