import numpy as np, cv2
from scipy import ndimage
z=np.load(r"spark_phys\data\dual_track_pairs.npz")
ft=z["pc_fts"]; px=z["pc_x"]; py=z["pc_y"]; pa=z["pc_area"]; pp=z["pc_p"]
idx=np.where((pp==1)&(px>120)&(px<520)&(py>120)&(py<360)&(pa>500)&(pa<5000))[0]
print("candidates p1",len(idx), idx[:10])
# pick one with median time
if len(idx):
    for i in idx[::max(1,len(idx)//5)][:5]:
        print(int(i), "t",ft[i],"pos",px[i],py[i],"area",pa[i],"p",pp[i])
# pick a candidate in middle
i=idx[len(idx)//2] if len(idx) else 860
img=cv2.imread(r"spark_phys\data\dual_dual_1218f_pc\f_%06d.jpg"%i)
g=img.max(axis=2).astype(float)
cx,cy=px[i],py[i]
print("chosen",int(i),cx,cy,pa[i],pp[i],"img",img.shape,"max",g.max())
# print ROI stats and connected comps at various thresholds
x0=int(cx-120); x1=int(cx+120); y0=int(cy-120); y1=int(cy+120)
x0=max(0,x0); y0=max(0,y0); x1=min(img.shape[1],x1); y1=min(img.shape[0],y1)
roi=g[y0:y1,x0:x1]
for th in [40,60,80,100,120,150,180,210,235,250]:
    m=roi>=th; lab,n=ndimage.label(m)
    areas=ndimage.sum(m,lab,range(1,n+1)) if n else []
    if n:
        k=int(np.argmax(areas)); ys,xs=np.where(lab==k+1)
        print("th",th,"n",n,"largest",int(areas[k]),"bbox",(xs.min()+x0,ys.min()+y0,xs.max()+x0,ys.max()+y0),"eqdia",round(2*np.sqrt(areas[k]/np.pi),1))
print("ascii 100px half threshold 220 (step2):")
xx0=int(cx-100); xx1=int(cx+100); yy0=int(cy-100); yy1=int(cy+100)
sub=g[yy0:yy1,xx0:xx1]
for r in range(0,sub.shape[0],4):
    line=""
    for c in range(0,sub.shape[1],2):
        v=sub[r:r+4,c:c+2].max()
        line += "#" if v>=240 else ("+" if v>=180 else ("." if v>=100 else " "))
    print(line)
