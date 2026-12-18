import numpy as np, cv2, sys
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"+ "\\"
fr=np.load(BASE+"mm_move_1218_frames.npy")
ft=np.load(BASE+"mm_move_1218_fts.npy")
print("frames",fr.shape,"secs",ft[-1]-ft[0])
g=fr.astype(np.float32).mean(3)
print("global mean per 50 frames:", [round(float(g[i:i+50].mean()),1) for i in range(0,len(g),50)])
# top bright pixels per frame
for i in range(0,len(fr),80):
    gg=g[i]; yy,xx=np.unravel_index(np.argmax(gg),gg.shape)
    sat=(gg>240).sum(); print(i,"max",gg.max().round(1),"at",xx,yy,"sat240",int(sat),"mean",gg.mean().round(1),"p99",np.percentile(gg,99).round(1))
# contact sheet of 8 frames
idx=[0,len(fr)//8,len(fr)//4,3*len(fr)//8,len(fr)//2,5*len(fr)//8,3*len(fr)//4,len(fr)-1]
tiles=[cv2.resize(fr[i],(320,240)) for i in idx]
sheet=np.concatenate([np.concatenate(tiles[:4],1),np.concatenate(tiles[4:],1)],0)
cv2.imwrite(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_sheet.png", cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR))
print("saved sheet", idx)
