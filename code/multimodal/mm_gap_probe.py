import numpy as np
d=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_feat_tmp.npz")
xs,ys,ft,area=d["xs"],d["ys"],d["ft"],d["area"]; v2=d["v2"]; acc,gyr=d["acc"],d["gyr"]; als_l,als_ps=d["als_l"],d["als_ps"]
N=len(ft)
def prev_vel(i, win=4):
    a=max(0,i-win+1); sel=v2[a:i+1]
    if sel.sum()<2: return np.array([0.,0.])
    tt=ft[a:i+1][sel]; xx=xs[a:i+1][sel]; yy=ys[a:i+1][sel]
    A=np.stack([tt-tt.mean(),np.ones_like(tt)],1)
    vx=np.linalg.lstsq(A,xx,rcond=None)[0][0]; vy=np.linalg.lstsq(A,yy,rcond=None)[0][0]
    return np.array([vx,vy])
def ridge_fit(X,y,alpha=10.0):
    mu=X.mean(0); sd=X.std(0)+1e-6; Xs=(X-mu)/sd
    w=np.linalg.solve(Xs.T@Xs+alpha*np.eye(X.shape[1]),Xs.T@y); return mu,sd,w
def ridge_pred(m,X): return ((X-m[0])/m[1])@m[2]
def make_samples(L):
    rows=[]
    for i in range(0,N-L):
        if v2[i] and v2[i+L] and v2[i:i+L+1].all():
            seg=slice(i,i+L+1); A=acc[seg]; G=gyr[seg]
            feats=np.concatenate([A.mean(0),A.std(0),A[0],A[-1],G.mean(0),G.std(0),G[0],G[-1],np.abs(G).max(0),
                np.array([als_l[i],als_ps[i],np.log1p(area[i]),np.log1p(max(area[i+L]-area[i],1))])])
            v0=prev_vel(i); dt=ft[i+L]-ft[i]
            dys=np.array([xs[i+L]-xs[i], ys[i+L]-ys[i]])
            rows.append((i,feats,v0,dys,dt))
    return rows
for L in [4,8,15,30,45]:
    rows=make_samples(L)
    if len(rows)<80: continue
    idx=np.array([r[0] for r in rows]); Xs_=np.array([r[1] for r in rows]); V0=np.array([r[2] for r in rows]); Y=np.array([r[3] for r in rows]); DT=np.array([r[4] for r in rows])
    fold=np.searchsorted([N*0.2,N*0.4,N*0.6,N*0.8], idx)
    preds={"hold":np.zeros_like(Y),"lin":V0*DT[:,None],"sensor":np.zeros_like(Y),"both":np.zeros_like(Y),"v0":np.zeros_like(Y)}
    for f in range(5):
        te=fold==f; tr=~te
        m1=ridge_fit(Xs_[tr],Y[tr]); preds["sensor"][te]=ridge_pred(m1,Xs_[te])
        m2=ridge_fit(V0[tr],Y[tr]); preds["v0"][te]=ridge_pred(m2,V0[te])
        XB=np.concatenate([Xs_,V0],1); m3=ridge_fit(XB[tr],Y[tr]); preds["both"][te]=ridge_pred(m3,XB[te])
    def rep(P):
        P=np.nan_to_num(P,nan=1e9); err=np.sqrt(((P-Y)**2).sum(1)).mean()
        r2=1-((Y-P)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
        return f"{err:5.1f}px r2 {r2[0]:+.2f}/{r2[1]:+.2f}"
    print(f"L={L} ({np.median(DT):.2f}s) n={len(Y)} | hold {rep(preds['hold'])} | lin {rep(preds['lin'])} | sensor {rep(preds['sensor'])} | v0 {rep(preds['v0'])} | both {rep(preds['both'])}")
