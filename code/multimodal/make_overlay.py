import numpy as np, cv2
d=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_track.npz",allow_pickle=True)
xs,ys,area,ft=d["xs"],d["ys"],d["area"],d["ft"]; ps_ms,ps_kind,ps_val=d["ps_ms"],d["ps_kind"],d["ps_val"]; board_ms=d["board_ms"]
st=[]
for b in board_ms:
    k=np.searchsorted(ps_ms,b)-1; k=max(k,0); st.append((str(ps_kind[k]),int(ps_val[k])))
on=np.array([(k=="P" and v>0) or (k=="S" and v in (1,2,3,6,7,8,9)) for k,v in st])
v2=on&(area>=400)&np.isfinite(xs)
fr=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_move_1218b_frames.npy")
vi=np.where(v2)[0]
pick=vi[np.linspace(0,len(vi)-1,9).astype(int)]
tiles=[]
for i in pick:
    im=cv2.cvtColor(fr[i],cv2.COLOR_RGB2BGR).copy()
    cv2.circle(im,(int(xs[i]),int(ys[i])),10,(0,255,0),2)
    cv2.drawMarker(im,(int(xs[i]),int(ys[i])),(0,0,255),cv2.MARKER_CROSS,10,1)
    cv2.putText(im,"%.1fs c=(%d,%d)"%(ft[i]-ft[0],int(xs[i]),int(ys[i])),(4,18),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,0),1)
    tiles.append(im)
sheet=np.concatenate([np.concatenate(tiles[j:j+3],1) for j in (0,3,6)],0)
cv2.imwrite(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\fig_mm_frames.png",sheet)
print("saved",sheet.shape,"pick",pick.tolist())
