import numpy as np, torch, torch.nn as nn
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
d=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_feat_tmp.npz")
xs,ys,ft,area=d["xs"],d["ys"],d["ft"],d["area"]; v2=d["v2"]; acc,gyr=d["acc"],d["gyr"]; als_l,als_ps=d["als_l"],d["als_ps"]; sk=d["state_kind"]; sv=d["state_val"]
N=len(ft)
plev=np.zeros(N)
for i,(k,v) in enumerate(zip(sk,sv)):
    plev[i]=v if k=="P" else 0
def prev_vel(i,win=4):
    a=max(0,i-win+1); sel=v2[a:i+1]
    if sel.sum()<2: return np.array([0.,0.])
    tt=ft[a:i+1][sel]; A=np.stack([tt-tt.mean(),np.ones_like(tt)],1)
    return np.array([np.linalg.lstsq(A,xs[a:i+1][sel],rcond=None)[0][0],np.linalg.lstsq(A,ys[a:i+1][sel],rcond=None)[0][0]])
# per-frame sensor features normalized
accn=(acc-acc.mean(0))/(acc.std(0)+1e-6); gyrn=(gyr-gyr.mean(0))/(gyr.std(0)+1e-6)
sens=np.stack([accn[:,0],accn[:,1],accn[:,2],gyrn[:,0],gyrn[:,1],gyrn[:,2],(als_l-als_l.mean())/(als_l.std()+1e-6),(als_ps-als_ps.mean())/(als_ps.std()+1e-6),plev/4.0],1).astype(np.float32)
class GRUNet(nn.Module):
    def __init__(self,din,h=64): super().__init__(); self.gru=nn.GRU(din,h,batch_first=True); self.head=nn.Sequential(nn.Linear(h+4,h),nn.ReLU(),nn.Linear(h,2))
    def forward(self,s,c): out,_=self.gru(s); return self.head(torch.cat([out[:,-1],c],1))
def make(L):
    rows=[]; cnt={}
    for i in range(0,N-L):
        if v2[i] and v2[i+L] and v2[i:i+L+1].all():
            v0=prev_vel(i); dt=ft[i+L]-ft[i]
            # context: normalized v0, area at start
            ctx=np.array([v0[0]*dt/50,v0[1]*dt/50,np.log1p(area[i])/10,np.log1p(area[i+L]-area[i] if area[i+L]>area[i] else 1)/10],np.float32)
            rows.append((i,sens[i:i+L+1].copy(),ctx,np.array([(xs[i+L]-xs[i])/50,(ys[i+L]-ys[i])/50],np.float32),np.array([v0[0]*dt,v0[1]*dt],np.float32),dt))
    return rows
for L in [8,15,30]:
    rows=make(L); idx=np.array([r[0] for r in rows]); S=np.array([r[1] for r in rows],np.float32); C=np.array([r[2] for r in rows],np.float32); Y=np.array([r[3] for r in rows],np.float32); B=np.array([r[4] for r in rows],np.float32)
    fold=np.searchsorted([N*0.2,N*0.4,N*0.6,N*0.8],idx)
    pr={k:np.zeros_like(Y) for k in ["gru","gru_res","base"]}
    for f in range(5):
        te=fold==f; tr=~te
        for name,target in [("gru",Y[tr]),("gru_res",(Y[tr]-B[tr]/50))]:
            torch.manual_seed(f); net=GRUNet(S.shape[2],64); opt=torch.optim.Adam(net.parameters(),lr=2e-3,weight_decay=1e-3)
            Xt=torch.tensor(S[tr]); Ct=torch.tensor(C[tr]); yt=torch.tensor(target)
            for ep in range(150):
                opt.zero_grad(); out=net(Xt,Ct); loss=((out-yt)**2).mean(); loss.backward(); opt.step()
            with torch.no_grad(): out=net(torch.tensor(S[te]),torch.tensor(C[te])).numpy()
            pr[name][te]=(out if name=="gru" else out+B[te]/50)
        pr["base"][te]=B[te]/50
    def rep(P):
        P=P*50; Yp=Y*50; err=np.sqrt(((P-Yp)**2).sum(1)).mean(); r2=1-((Yp-P)**2).sum(0)/((Yp-Yp.mean(0))**2).sum(0)
        return f"{err:5.1f}px r2 {r2[0]:+.2f}/{r2[1]:+.2f}"
    print(f"L={L} n={len(Y)} | lin {rep(pr['base'])} | gru {rep(pr['gru'])} | gru_res {rep(pr['gru_res'])}")
