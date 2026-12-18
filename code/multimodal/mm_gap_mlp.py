import numpy as np, torch, torch.nn as nn
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
d=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_feat_tmp.npz")
xs,ys,ft,area=d["xs"],d["ys"],d["ft"],d["area"]; v2=d["v2"]; acc,gyr=d["acc"],d["gyr"]; als_l,als_ps=d["als_l"],d["als_ps"]
print("acc norm percentiles",np.percentile(np.linalg.norm(acc,axis=1),[1,10,50,90,99]).round(2))
# gravity direction variation: divide by norm
an=acc/np.maximum(np.linalg.norm(acc,axis=1,keepdims=True),1e-6)
print("gravity dir std",an.std(0).round(2),"range x",an[:,0].min().round(2),an[:,0].max().round(2),"y",an[:,1].min().round(2),an[:,1].max().round(2),"z",an[:,2].min().round(2),an[:,2].max().round(2))
print("alsL max",als_l.max(),"alsPS range",als_ps.min(),als_ps.max())
N=len(ft)
def prev_vel(i,win=4):
    a=max(0,i-win+1); sel=v2[a:i+1]
    if sel.sum()<2: return np.array([0.,0.])
    tt=ft[a:i+1][sel]; A=np.stack([tt-tt.mean(),np.ones_like(tt)],1)
    return np.array([np.linalg.lstsq(A,xs[a:i+1][sel],rcond=None)[0][0],np.linalg.lstsq(A,ys[a:i+1][sel],rcond=None)[0][0]])
def make_samples(L):
    rows=[]
    for i in range(0,N-L):
        if v2[i] and v2[i+L] and v2[i:i+L+1].all():
            seg=slice(i,i+L+1); A=acc[seg]; G=gyr[seg]; v0=prev_vel(i); dt=ft[i+L]-ft[i]
            # richer sensor summary: means, stds, start/end, pairwise? gyro integral, accel change
            feats=np.concatenate([A.mean(0),A.std(0),A[0],A[-1],(A[-1]-A[0]),G.mean(0),G.std(0),G[0],G[-1],(G[-1]-G[0]),np.abs(G).max(0),
                [als_l[i],als_ps[i],np.log1p(area[i])]])
            rows.append((i,feats,v0*dt,np.array([xs[i+L]-xs[i],ys[i+L]-ys[i]]),dt))
    return rows
class MLP(nn.Module):
    def __init__(self,din,h=96): super().__init__(); self.n=nn.Sequential(nn.Linear(din,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,2))
    def forward(self,x): return self.n(x)
for L in [8,15,30]:
    rows=make_samples(L); idx=np.array([r[0] for r in rows]); S=np.array([r[1] for r in rows],np.float32); B=np.array([r[2] for r in rows],np.float32); Y=np.array([r[3] for r in rows],np.float32)
    fold=np.searchsorted([N*0.2,N*0.4,N*0.6,N*0.8],idx)
    res={k:np.zeros_like(Y) for k in ["mlp_sensor","mlp_both","res_both"]}
    for f in range(5):
        te=fold==f; tr=~te
        mu=S[tr].mean(0); sd=S[tr].std(0)+1e-6
        Xtr=np.concatenate([(S[tr]-mu)/sd,B[tr]],1); Xte=np.concatenate([(S[te]-mu)/sd,B[te]],1)
        # variant1 sensor only
        for name,Xtr2,Xte2,targets in [("mlp_sensor",(S[tr]-mu)/sd,(S[te]-mu)/sd,Y[tr]),("mlp_both",Xtr,Xte,Y[tr])]:
            torch.manual_seed(f); net=MLP(Xtr2.shape[1]);
            opt=torch.optim.Adam(net.parameters(),lr=2e-3,weight_decay=1e-3)
            xt=torch.tensor(Xtr2); yt=torch.tensor(targets)
            for ep in range(300):
                opt.zero_grad(); loss=((net(xt)-yt)**2).mean(); loss.backward(); opt.step()
            with torch.no_grad(): res[name][te]=net(torch.tensor(Xte2)).numpy()
        # residual over baseline B (sensor predicts residual)
        torch.manual_seed(f); netb=MLP(S[tr].shape[1]);
        opt=torch.optim.Adam(netb.parameters(),lr=2e-3,weight_decay=1e-3)
        xt=torch.tensor((S[tr]-mu)/sd); yt=torch.tensor(Y[tr]-B[tr])
        for ep in range(300):
            opt.zero_grad(); loss=((netb(xt)-yt)**2).mean(); loss.backward(); opt.step()
        with torch.no_grad(): res["res_both"][te]=B[te]+netb(torch.tensor((S[te]-mu)/sd)).numpy()
    def rep(P):
        P=np.nan_to_num(P,nan=1e6); err=np.sqrt(((P-Y)**2).sum(1)).mean(); r2=1-((Y-P)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
        return f"{err:5.1f}px r2 {r2[0]:+.2f}/{r2[1]:+.2f}"
    print(f"L={L} n={len(Y)} | base_lin {rep(B)} | mlp_sensor {rep(res['mlp_sensor'])} | mlp_both {rep(res['mlp_both'])} | res_both {rep(res['res_both'])}")
