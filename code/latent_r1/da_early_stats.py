# -*- coding: utf-8 -*-
import os, numpy as np, sys, json
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
D=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
ROUNDS={'orig':'selfex_cam_1930','orig2':'selfex_cam_r2_orig','dist':'selfex_cam_r3_dist','close':'selfex_cam_r4_close','far':'selfex_cam_r5_far'}
W,H,N_ACT=30,15,5
def load_round(name):
    fr=np.load(os.path.join(D,name+'_frames.npy')); ds=np.load(os.path.join(D,name+'_dataset.npz'))
    g=fr.astype(np.float32).mean(axis=3)
    return {'act':ds['act'].astype(np.int64),'g':g}
def segments(mask,min_len=40):
    segs=[];start=None
    for i,v in enumerate(mask):
        if v and start is None: start=i
        elif not v and start is not None:
            if i-start>min_len: segs.append((start,i))
            start=None
    if start is not None and len(mask)-start>min_len: segs.append((start,len(mask)))
    return segs
def windows(segs,b,act):
    xs=[];ys=[];eye=np.eye(N_ACT,dtype=np.float32)
    for a,z in segs:
        n=z-a-W-H+1
        if n<=0: continue
        idx=np.arange(n)[:,None]+np.arange(W+H)[None,:]+a
        seq=np.zeros((n,W+H,1+N_ACT),np.float32)
        seq[:,:W,0]=b[idx[:,:W]]; seq[:,:W,1:]=eye[act[idx[:,:W]]]; seq[:,W:,1:]=eye[act[idx[:,W:]]]
        xs.append(seq); ys.append(b[idx[:,W:W+H]])
    return np.concatenate(xs,0), np.concatenate(ys,0)
def r2(p,y): return float(1-((p-y)**2).sum()/((y-y.mean())**2).sum())
def ridge(Xtr,Ytr,Xte,Yte,alphas=(0.1,1.0,10.0,100.0,1000.0)):
    k=int(len(Xtr)*0.8); A=np.concatenate([Xtr,np.ones((len(Xtr),1))],1).astype(np.float64)
    best=None
    for al in alphas:
        w=np.linalg.solve(A[:k].T@A[:k]+al*np.eye(A.shape[1]),A[:k].T@Ytr[:k])
        mv=float(((A[k:]@w-Ytr[k:])**2).mean())
        if best is None or mv<best[0]: best=(mv,al)
    al=best[1]; w=np.linalg.solve(A.T@A+al*np.eye(A.shape[1]),A.T@Ytr)
    B=np.concatenate([Xte,np.ones((len(Xte),1))],1).astype(np.float64)
    return r2((B@w).astype(np.float32),Yte)
roi=np.abs(np.load(os.path.join(D,ROUNDS['orig']+'_corr_map.npy')))>0.8
raw={}
for tag,name in ROUNDS.items():
    r=load_round(name); r['b']=r['g'][:,roi].mean(1).astype(np.float32); r['segs']=segments(r['act']>=0); raw[tag]=r
mu=float(raw['orig']['b'][raw['orig']['act']>=0].mean()); sd=float(raw['orig']['b'][raw['orig']['act']>=0].std())
# train orig global-normalized (same as round_z for orig)
bo=raw['orig']; b=(bo['b']-mu)/sd; Xtr,Ytr=windows(bo['segs'],b,bo['act']); Xtr=Xtr.reshape(len(Xtr),-1)
out={}
for tag in ['orig2','dist','far','close']:
    r=raw[tag]; act=r['act']; br=r['b']; res={}
    for K in [0,50,100,200,400,10000]:
        v=br[act>=0] if K==0 or K>=len(br) else br[act>=0][:K]
        mm,ss=float(v.mean()),float(v.std())
        bz=(br-mm)/ss
        X,Y=windows(r['segs'],bz,act)
        res[str(K)]=round(ridge(Xtr,Ytr,X.reshape(len(X),-1),Y),4)
        print(tag,'K',K,'mu',round(mm,2),'sd',round(ss,3),'r2',res[str(K)], flush=True)
    out[tag]=res
json.dump(out,open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\latent_r1\results\da_early_stats.json",'w'),indent=1)
