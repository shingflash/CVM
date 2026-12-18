# -*- coding: utf-8 -*-
import os, numpy as np, sys, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
ROUNDS={"orig":"selfex_cam_1930","orig2":"selfex_cam_r2_orig","dist":"selfex_cam_r3_dist","close":"selfex_cam_r4_close","far":"selfex_cam_r5_far"}
W,H,N_ACT=30,15,5
def segments(mask,min_len=40):
    segs=[];st=None
    for i,v in enumerate(mask):
        if v and st is None: st=i
        elif not v and st is not None:
            if i-st>min_len: segs.append((st,i))
            st=None
    if st is not None and len(mask)-st>min_len: segs.append((st,len(mask)))
    return segs
def windows(segs,b,act,stride=1):
    xs=[];ys=[];eye=np.eye(N_ACT,dtype=np.float32)
    for a,z in segs:
        n=z-a-W-H+1
        idxs=np.arange(0,n,stride)
        if len(idxs)==0: continue
        idx=idxs[:,None]+np.arange(W+H)[None,:]+a
        seq=np.zeros((len(idxs),W+H,1+N_ACT),np.float32)
        seq[:,:W,0]=b[idx[:,:W]]; seq[:,:W,1:]=eye[act[idx[:,:W]]]; seq[:,W:,1:]=eye[act[idx[:,W:]]]
        xs.append(seq); ys.append(b[idx[:,W:W+H]])
    return np.concatenate(xs,0), np.concatenate(ys,0)
def r2(p,y): return float(1-((p-y)**2).sum()/((y-y.mean())**2).sum())
def ridge_fit(Xtr,Ytr,al):
    A=np.concatenate([Xtr,np.ones((len(Xtr),1))],1).astype(np.float64)
    return np.linalg.solve(A.T@A+al*np.eye(A.shape[1]),A.T@Ytr)
def ridge_pred(w,X):
    B=np.concatenate([X,np.ones((len(X),1))],1).astype(np.float64)
    return (B@w).astype(np.float32)
raw={}
for tag,name in ROUNDS.items():
    fr=np.load(os.path.join(D,name+"_frames.npy")); ds=np.load(os.path.join(D,name+"_dataset.npz"))
    g=fr.astype(np.float32).mean(axis=3)
    roi=np.abs(np.load(os.path.join(D,ROUNDS["orig"]+"_corr_map.npy")))>0.8
    b=g[:,roi].mean(1).astype(np.float32); act=ds["act"].astype(np.int64)
    raw[tag]={"b":b,"act":act,"segs":segments(act>=0)}
mu0=float(raw["orig"]["b"][raw["orig"]["act"]>=0].mean()); sd0=float(raw["orig"]["b"][raw["orig"]["act"]>=0].std())
def norm_b(tag,mode):
    r=raw[tag]; b=r["b"].copy(); a=r["act"]
    if mode=="global": return (b-mu0)/sd0
    if mode=="round_z":
        v=b[a>=0]; return (b-v.mean())/v.std()
    if mode=="per_action_z":
        for k in range(N_ACT):
            m=a==k; b[m]=(b[m]-b[m].mean())/(b[m].std() or 1.0)
        return b
# 1) independent-window learning curve within orig (train on segment1 stride-45, test on segment2 all windows)
bo=norm_b("orig","global"); segs=raw["orig"]["segs"]
# seg1 train, seg2 test
X1,Y1=windows([segs[0]],bo,raw["orig"]["act"],stride=45)
X2,Y2=windows([segs[1]],bo,raw["orig"]["act"],stride=1)
print("orig seg1 indep windows",len(X1),"seg2 test",len(X2))
for frac in [0.25,0.5,0.75,1.0]:
    n=max(5,int(len(X1)*frac)); Xt=X1[:n].reshape(n,-1); Yt=Y1[:n]
    best=None
    for al in [0.1,1,10,100,1000]:
        w=ridge_fit(Xt,Yt,al); p=ridge_pred(w,X2.reshape(len(X2),-1)); s=r2(p,Y2)
        if best is None or s>best[0]: best=(s,al)
    print(f"indep n={n} r2={best[0]:.4f} alpha={best[1]}")
# 2) cross-round pooling with round_z: train on 4 rounds' segment1 (stride 5), test heldout round segment2 (all)
def windows_pool(train_tags,test_tag,mode,stride=5):
    Xs=[];Ys=[]
    for t in train_tags:
        b=norm_b(t,mode); X,Y=windows(raw[t]["segs"],b,raw[t]["act"],stride=stride); Xs.append(X.reshape(len(X),-1)); Ys.append(Y)
    bt=norm_b(test_tag,mode); Xte,Yte=windows(raw[test_tag]["segs"],bt,raw[test_tag]["act"],stride=1)
    return np.concatenate(Xs),np.concatenate(Ys),Xte.reshape(len(Xte),-1),Yte
for mode in ["global","round_z","per_action_z"]:
    print("---",mode)
    for test_tag in ["orig2","dist","far","close"]:
        Xtr,Ytr,Xte,Yte=windows_pool(["orig","orig2","dist","far","close"],test_tag,mode)
        # remove test round windows: rebuild training excluding test
        tr_tags=[t for t in ["orig","orig2","dist","far","close"] if t!=test_tag]
        Xtr,Ytr,Xte,Yte=windows_pool(tr_tags,test_tag,mode)
        # for fair comparison train on orig only also
        Xo,Yo,_,_=windows_pool(["orig"],test_tag,mode)
        def eval_on(Xtr_,Ytr_):
            best=None
            for al in [1,10,100,1000]:
                w=ridge_fit(Xtr_,Ytr_,al); s=r2(ridge_pred(w,Xte),Yte)
                if best is None or s>best[0]: best=(s,al)
            return best[0],best[1]
        s4=eval_on(Xtr,Ytr); s1=eval_on(Xo,Yo)
        print(f"{test_tag}: 4-round train r2={s4[0]:.4f} (al {s4[1]}) | orig-only r2={s1[0]:.4f} (al {s1[1]})")
