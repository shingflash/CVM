import cv2,numpy as np
im=cv2.imread(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\phone_now.png")
print(im.shape,im.mean().round(1))
if im is not None:
    # find blue button-like regions
    b,g,r=im[...,0].astype(int),im[...,1].astype(int),im[...,2].astype(int)
    m=((b>r+30)&(b>g+20)&(b>100)).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
    bl=sorted([(int(st[k,4]),int(st[k,0]),int(st[k,1]),int(st[k,2]),int(st[k,3]),round(float(cen[k][0]),1),round(float(cen[k][1]),1)) for k in range(1,n) if st[k,4]>=30],reverse=True)
    print("blue blobs",bl[:10])
