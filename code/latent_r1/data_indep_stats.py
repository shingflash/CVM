import numpy as np, glob, os
D=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
for p in sorted(glob.glob(os.path.join(D,"*_dataset.npz"))):
    a=np.load(p)["act"]; name=os.path.basename(p).replace("_dataset.npz","")
    segs=[]; st=None
    for i,v in enumerate(a>=0):
        if v and st is None: st=i
        elif not v and st is not None:
            if i-st>40: segs.append((st,i, i-st))
            st=None
    if st is not None and len(a)-st>40: segs.append((st,len(a),len(a)-st))
    tot=sum(s[2] for s in segs)
    nonov=sum(max(0,(s[2]-45+1+44)//45) for s in segs)  # ~non-overlap 45-frame windows
    # count action runs per segment (transitions)
    trans=sum(int((np.diff(a[s[0]:s[1]])!=0).sum()) for s in segs)
    print(name, "segs",len(segs),"lens",[s[2] for s in segs][:10], "active",tot, "nonov_win~",nonov, "action_trans",trans)
