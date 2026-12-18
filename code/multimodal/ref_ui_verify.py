import numpy as np, cv2
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr=np.load(BASE+r"\data\mm_ref_phone_1218_frames.npy")[3:].astype(np.float32)
r,g,b=fr[...,0],fr[...,1],fr[...,2]
blue=(b>r+10)&(b>g+3)&(b>35)
green=(g>r+8)&(g>b+3)&(g>35)
for name,m in [("blue",blue),("green",green)]:
    fc=m.mean(0)
    for th in [0.3,0.5,0.8]:
        mask=(fc>th).astype(np.uint8)
        n,lab,st,cen=cv2.connectedComponentsWithStats(mask,8)
        bl=sorted([(int(st[k,4]),int(st[k,0]),int(st[k,1]),int(st[k,2]),int(st[k,3]),round(float(cen[k][0]),1),round(float(cen[k][1]),1),round(float(fc[lab==k].mean()),2)) for k in range(1,n) if st[k,4]>=4],reverse=True)
        print(name,"frac>",th,"blobs",bl[:6])
print("in phone anchor window blue fraction mean",blue[:,194:212,50:95].mean().round(3),"green fraction",green[:,160:240,0:120].mean().round(3))
# sample frame 300 crop around anchor and save 8x
im=fr[300].astype(np.float32); vis=np.clip(im*(255/max(np.percentile(im,99),1)),0,255).astype(np.uint8)
crop=vis[170:240,30:150]
cv2.imwrite(BASE+r"\multimodal\ref_phone_ui_crop.png",cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2BGR),(960,560),interpolation=cv2.INTER_NEAREST))
print("saved phone ui crop")
