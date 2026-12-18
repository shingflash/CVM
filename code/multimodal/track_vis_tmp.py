import numpy as np, cv2
d=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_track.npz",allow_pickle=True)
ft=d["ft"]; xs=d["xs"]; ys=d["ys"]; area=d["area"]; valid=d["valid"]; ps_kind=d["ps_kind"]; ps_val=d["ps_val"]; ps_ms=d["ps_ms"]; off=float(d["off"]); slope=float(d["slope"])
st=[]
for t in ft:
    b=(t-off)/slope*1000.0; k=np.searchsorted(ps_ms,b)-1
    k=max(k,0); st.append((str(ps_kind[k]),int(ps_val[k])))
on=np.array([(k=="P" and v>0) or (k=="S" and v in (1,2,3,6,7,8,9)) for k,v in st])
v2=on & (area>=400) & np.isfinite(xs)
print("on",int(on.sum()),"v2",int(v2.sum()))
# gaps runs
gap=~v2; runs=[]; s=None
for i,g in enumerate(gap):
    if g and s is None: s=i
    if not g and s is not None: runs.append((s,i-1,round(ft[s]-ft[0],2),round(ft[i-1]-ft[0],2),i-s)); s=None
if s is not None: runs.append((s,len(gap)-1,round(ft[s]-ft[0],2),round(ft[-1]-ft[0],2),len(gap)-s))
print("gaps",len(runs),"longest",sorted(runs,key=lambda r:-r[4])[:10])
# jumps between consecutive valid frames within same on run
dx=np.diff(xs); dy=np.diff(ys); dt=np.diff(ft)
both=v2[1:]&v2[:-1]
sp=np.sqrt(dx*dx+dy*dy)
print("step dist quantiles",np.nanpercentile(sp[both],[50,90,99,100]).round(1),"n",int(both.sum()))
print("big steps >40",int((sp[both]>40).sum()))
# save overlay samples
fr=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_move_1218b_frames.npy")
tiles=[]
for i in np.linspace(0,len(fr)-1,9).astype(int):
    im=cv2.cvtColor(fr[i],cv2.COLOR_RGB2BGR).copy()
    if np.isfinite(xs[i]):
        cv2.circle(im,(int(xs[i]),int(ys[i])),12,(0,255,0),2)
    cv2.putText(im,"%.1fs a%d"%(ft[i]-ft[0],area[i]),(5,20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)
    tiles.append(im)
sheet=np.concatenate([np.concatenate(tiles[:3],1),np.concatenate(tiles[3:6],1),np.concatenate(tiles[6:],1)],0)
cv2.imwrite(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_b_overlay.png",sheet)
# scatter plot via matplotlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.figure(figsize=(6,4))
sel=v2
sc=plt.scatter(xs[sel],240-ys[sel],c=ft[sel]-ft[0],s=3,cmap="viridis")
plt.colorbar(sc,label="t (s)"); plt.xlabel("x"); plt.ylabel("240-y"); plt.xlim(0,320); plt.ylim(0,240)
plt.savefig(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\mm_b_track.png",dpi=100,bbox_inches="tight")
print("saved overlay/plot")
