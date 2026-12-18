import cv2, numpy as np
chars=" .:-=+*#%@"
for name,p in [("pc",r"spark_phys\data\dual_dual_1218f_pc\f_000860.jpg"),("phone",r"spark_phys\data\dual_dual_1218f_phone\f_000300.jpg")]:
    im=cv2.imread(p); g=im.max(axis=2).astype(float)
    H,W=g.shape
    print("==",name,H,W,"mean",round(g.mean(),1),"pct",np.percentile(g,[50,90,99,99.9]).round(1))
    # emphasize low: log scale
    gg=np.log1p(g)
    rows,cols=(40,64) if name=="pc" else (54,48)
    for r in range(rows):
        line=""
        for c in range(cols):
            blk=gg[r*H//rows:(r+1)*H//rows, c*W//cols:(c+1)*W//cols]
            v=blk.mean(); v=min(1,v/np.log(256))
            line+=chars[int(v*(len(chars)-1))]
        print(line)
