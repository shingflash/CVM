import numpy as np, cv2
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"+ "\\"
fr=np.load(BASE+"mm_move_1218b_frames.npy")
ft=np.load(BASE+"mm_move_1218b_fts.npy")
print(fr.shape, "secs", ft[-1]-ft[0])
g=fr.astype(np.float32).mean(3)
for i in [0,100,300,600,900,1200,1500,1800,1940]:
    gg=g[i]; yy,xx=np.unravel_index(gg.argmax(),gg.shape)
    print(i,"max",round(float(gg.max()),1),"xy",(int(xx),int(yy)),"mean",round(float(gg.mean()),1),">100",int((gg>100).sum()),">200",int((gg>200).sum()))
idx=[0,240,480,720,960,1200,1440,1680,1920]
tiles=[cv2.resize(fr[i],(320,240)) for i in idx]
sheet=np.concatenate([np.concatenate(tiles[:3],1),np.concatenate(tiles[3:6],1),np.concatenate(tiles[6:],1)],0)
cv2.imwrite(BASE+"mm_b_sheet.png", cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR))
print("saved", idx)
