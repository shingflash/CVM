import numpy as np, cv2
from scipy import ndimage
# PC frame 860 and phone frame 300
pc=cv2.imread(r"spark_phys\data\dual_dual_1218f_pc\f_000860.jpg")
ph=cv2.imread(r"spark_phys\data\dual_dual_1218f_phone\f_000300.jpg")
for name,img,(cx,cy),f in [("pc",pc,(593.5,308.6),705.18),("phone",ph,(446.1,437.4),542.14)]:
    g=img.max(axis=2).astype(float)
    R=90
    x0=int(max(0,cx-R)); x1=int(min(img.shape[1],cx+R)); y0=int(max(0,cy-R)); y1=int(min(img.shape[0],cy+R))
    roi=g[y0:y1,x0:x1]
    print("==",name,"roi",x0,x1,y0,y1,"max",roi.max())
    for th in [80,120,160,200,230,245]:
        m=roi>=th
        lab,n=ndimage.label(m)
        if n:
            areas=ndimage.sum(m,lab,range(1,n+1))
            k=np.argmax(areas)
            ys,xs=np.where(lab==k+1)
            print(" th",th,"ncomp",n,"largest area",int(areas[k]),"bbox",xs.min()+x0,ys.min()+y0,xs.max()+x0,ys.max()+y0,"eqdiam",round(2*np.sqrt(areas[k]/np.pi),1))
    # peaks: local max in smoothed roi
    sm=ndimage.gaussian_filter(roi,1.0)
    mx=ndimage.maximum_filter(sm,size=7)
    pk=np.argwhere((sm==mx)&(sm>=150))
    vals=[(float(sm[y,x]), x+x0, y+y0) for y,x in pk]
    vals=sorted(vals,reverse=True)[:25]
    print(" peaks",len(vals))
    for v in vals[:25]: print("  ",round(v[0],1),v[1],v[2])
    # ascii of thresholded bright pixels 3px blocks around centroid
    yy0=int(cy-55); yy1=int(cy+55); xx0=int(cx-55); xx1=int(cx+55)
    print(" ascii crop 55px half, threshold 200:")
    sub=g[yy0:yy1,xx0:xx1]
    for i in range(0,sub.shape[0],3):
        row=""
        for j in range(0,sub.shape[1],3):
            block=sub[i:i+3,j:j+3]
            v=block.max()
            row += "#" if v>=230 else ("+" if v>=180 else ("." if v>=120 else " "))
        print(row)
