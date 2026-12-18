import numpy as np
d=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_track.npz",allow_pickle=True)
ft=d["ft"]; area=d["area"]; valid=d["valid"]; ps_ms=d["ps_ms"]; ps_kind=d["ps_kind"]; ps_val=d["ps_val"]; off=float(d["off"]); slope=float(d["slope"])
# map states with candidate shifts added to pc time
def get_map(shift):
    out=[]
    for t in ft:
        b=(t+shift-off)/slope*1000.0
        k=np.searchsorted(ps_ms,b)-1
        if k<0: k=0
        out.append((str(ps_kind[k]),int(ps_val[k])))
    return out
# state-on from strip state (P val>0, S onboard states)
for s in [(-0.2),(-0.1),(-0.05),(0),(0.05),(0.1),(0.2)]:
    st=get_map(s)
    on=np.array([ (k=="P" and v>0) or (k=="S" and v in (1,2,3,6,7,8,9)) for k,v in st])
    # correlation with area>800
    big=area>800
    print("shift",s,"agree",round(float((on==big).mean()),3),"on",int(on.sum()),"big",int(big.sum()))
st=get_map(0)
for kind in ["P","S"]:
    for v in sorted(set(vv for (kk,vv) in st if kk==kind)):
        sel=np.array([kk==kind and vv==v for kk,vv in st])
        a=area[sel]
        print(kind,v,"n",len(a),"area q",np.percentile(a,[0,10,50,90,100]).astype(int).tolist(),"frac>800",round(float((a>800).mean()),2))
