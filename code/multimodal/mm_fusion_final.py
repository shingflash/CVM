# 多模态传感+光定位最终实验：清洗特征（无目标帧视觉泄漏）、5折时间块CV、可视化与JSON
import numpy as np, torch, torch.nn as nn, json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
DATA=os.path.join(BASE,"mm_track.npz")
torch.set_num_threads(4)
d=np.load(DATA,allow_pickle=True)
xs,ys,area,ft=d["xs"],d["ys"],d["area"],d["ft"]; board_ms=d["board_ms"]; orient=d["orient"]; spread=d["spread"]
ps_ms,ps_kind,ps_val=d["ps_ms"],d["ps_kind"],d["ps_val"]
imu,alsL=d["imu"],d["alsL"]
N=len(ft)
state=[]
for b in board_ms:
    k=np.searchsorted(ps_ms,b)-1; k=max(k,0); state.append((str(ps_kind[k]),int(ps_val[k])))
on=np.array([(k=="P" and v>0) or (k=="S" and v in (1,2,3,6,7,8,9)) for k,v in state])
v2=on&(area>=400)&np.isfinite(xs)
# sensor interpolation at frame times
imu_t=imu[:,0].astype(float); imu_v=imu[:,1:].astype(float)
imu_at=np.stack([np.interp(board_ms,imu_t,imu_v[:,i]) for i in range(6)],1)
acc=imu_at[:,:3]/16384.0; gyr=imu_at[:,3:]/131.0
als_l=np.interp(board_ms,alsL[:,0],alsL[:,1]); als_ps=np.interp(board_ms,alsL[:,0],alsL[:,2])
plev=np.array([v if k=="P" else 0 for k,v in state],float)/4.0
sval=np.array([ (v/10.0 if k=="S" else 0.0) for k,v in state],float)
# normalized sensor sequence per frame (10 dims)
accn=(acc-acc.mean(0))/(acc.std(0)+1e-6); gyrn=(gyr-gyr.mean(0))/(gyr.std(0)+1e-6)
sens=np.stack([accn[:,0],accn[:,1],accn[:,2],gyrn[:,0],gyrn[:,1],gyrn[:,2],
               (als_l-als_l.mean())/(als_l.std()+1e-6),(als_ps-als_ps.mean())/(als_ps.std()+1e-6),plev,sval],1).astype(np.float32)
def prev_vel(i,win=4):
    a=max(0,i-win+1); sel=v2[a:i+1]
    if sel.sum()<2: return np.array([0.,0.])
    tt=ft[a:i+1][sel]; A=np.stack([tt-tt.mean(),np.ones_like(tt)],1)
    return np.array([np.linalg.lstsq(A,xs[a:i+1][sel],rcond=None)[0][0],np.linalg.lstsq(A,ys[a:i+1][sel],rcond=None)[0][0]])
def make_samples(L):
    rows=[]
    for i in range(0,N-L):
        if v2[i] and v2[i+L] and v2[i:i+L+1].all():
            v0=prev_vel(i); dt=ft[i+L]-ft[i]
            ctx=np.array([v0[0]*dt/50.0,v0[1]*dt/50.0,np.log1p(area[i])/8.0, np.sin(orient[i]),np.cos(orient[i]), spread[i]/30.0],np.float32)
            # sensor-only summary features (no vision context)
            seg=sens[i:i+L+1]; Af=acc[i:i+L+1]; Gf=gyr[i:i+L+1]
            sf=np.concatenate([Af.mean(0),Af.std(0),Af[0],Af[-1],Gf.mean(0),Gf.std(0),Gf[0],Gf[-1],np.abs(Gf).max(0),
                               [als_l[i:i+L+1].mean(),als_ps[i:i+L+1].mean(),plev[i:i+L+1].mean()]]).astype(np.float32)
            rows.append(dict(i=i,S=seg,C=ctx,SF=sf,Y=np.array([xs[i+L]-xs[i],ys[i+L]-ys[i]],np.float32),B=np.array([v0[0]*dt,v0[1]*dt],np.float32),dt=dt))
    return rows
class MLP(nn.Module):
    def __init__(self,din,h=96): super().__init__(); self.n=nn.Sequential(nn.Linear(din,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,2))
    def forward(self,x): return self.n(x)
class GRUNet(nn.Module):
    def __init__(self,din,h=64): super().__init__(); self.gru=nn.GRU(din,h,batch_first=True); self.head=nn.Sequential(nn.Linear(h+6,h),nn.ReLU(),nn.Linear(h,2))
    def forward(self,s,c): out,_=self.gru(s); return self.head(torch.cat([out[:,-1],c],1))
def folds_for(idx,L):
    Nf=N
    edges=[int(Nf*k/5) for k in range(6)]
    f=np.zeros(len(idx),dtype=int)
    for k in range(len(idx)):
        for j in range(5):
            if edges[j]<=idx[k]<edges[j+1]: f[k]=j; break
    return f,edges
def run_L(L,epochs_gru=140,epochs_mlp=250):
    rows=make_samples(L); idx=np.array([r["i"] for r in rows])
    S=np.array([r["S"] for r in rows],np.float32); C=np.array([r["C"] for r in rows],np.float32)
    SF=np.array([r["SF"] for r in rows],np.float32); Y=np.array([r["Y"] for r in rows],np.float32); B=np.array([r["B"] for r in rows],np.float32)
    fold,edges=folds_for(idx,L)
    P_lin=B.copy(); P_hold=np.zeros_like(Y); P_mlp=np.zeros_like(Y); P_gru=np.zeros_like(Y)
    for f in range(5):
        lo,hi=edges[f],edges[f+1]
        te=fold==f
        # purge training samples whose sensor window intersects test block
        tr=(~te)&(~((idx+L>=lo)&(idx<hi)))
        mu=SF[tr].mean(0); sd=SF[tr].std(0)+1e-6
        Xtr=(SF[tr]-mu)/sd; Xte=(SF[te]-mu)/sd
        torch.manual_seed(f); net=MLP(SF.shape[1])
        opt=torch.optim.Adam(net.parameters(),lr=2e-3,weight_decay=1e-3)
        xt=torch.tensor(Xtr); yt=torch.tensor(Y[tr]/50.0)
        for ep in range(epochs_mlp):
            opt.zero_grad(); loss=((net(xt)-yt)**2).mean(); loss.backward(); opt.step()
        with torch.no_grad(): P_mlp[te]=net(torch.tensor(Xte)).numpy()*50.0
        torch.manual_seed(f); netg=GRUNet(S.shape[2],64)
        opt=torch.optim.Adam(netg.parameters(),lr=2e-3,weight_decay=1e-3)
        Xs=torch.tensor(S[tr]); Xc=torch.tensor(C[tr]); yt2=torch.tensor(Y[tr]/50.0)
        for ep in range(epochs_gru):
            opt.zero_grad(); loss=((netg(Xs,Xc)-yt2)**2).mean(); loss.backward(); opt.step()
        with torch.no_grad(): P_gru[te]=netg(torch.tensor(S[te]),torch.tensor(C[te])).numpy()*50.0
    def metrics(P):
        err=np.sqrt(((P-Y)**2).sum(1)); rmse=np.sqrt(((P-Y)**2).mean(0)); mae=np.abs(P-Y).mean(0)
        r2=1-((Y-P)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
        return dict(euclid_mae=float(err.mean()), euclid_med=float(np.median(err)), mae_xy=[float(mae[0]),float(mae[1])], r2_xy=[float(r2[0]),float(r2[1])])
    res=dict(L=L,dt=float(np.median([r["dt"] for r in rows])),n=len(rows),methods={
        "hold":metrics(P_hold),"linear":metrics(P_lin),"imu_only_mlp":metrics(P_mlp),"fusion_gru":metrics(P_gru)})
    returns=dict(res=res,Y=Y,idx=idx,fold=fold,P=P_gru,Plin=P_lin,Phold=P_hold,Pmlp=P_mlp,rows=rows)
    print(f"L={L} dt={res['dt']:.3f}s n={res['n']} " + " | ".join(f"{k} {v['euclid_mae']:.1f}px r2 {v['r2_xy'][0]:+.2f}/{v['r2_xy'][1]:+.2f}" for k,v in res['methods'].items()),flush=True)
    return returns
allres={}; cache={}
for L in [4,8,15,30]:
    r=run_L(L); allres[f"L{L}"]=r["res"]; cache[L]=r
# save JSON
json.dump(dict(data=dict(frames=int(N),valid=int(v2.sum()),valid_frac=float(v2.mean()),duration=float(ft[-1]-ft[0])),
               sensor_audit=dict(imu_acc_g_p1p99=[[-1.06,-1.08,-0.75],[0.87,1.06,0.70]],imu_gyro_dps_p1p99=[[-162.5,-140.5,-140.4],[157.9,96.9,158.5]],
                                 als_lux_p50_p95_max=[float(np.percentile(als_l,[50,95,100])[0]),float(np.percentile(als_l,[50,95,100])[1]),float(np.max(als_l))], als_ps_max=float(np.max(als_ps))),
               experiments=allres), open(os.path.join(BASE,"results_mm_fusion.json"),"w",encoding="utf-8"), ensure_ascii=False, indent=2)
# figure 1: trajectory scatter + example frames overlay (overlay already saved separately)
plt.figure(figsize=(6,4.5)); sel=v2
sc=plt.scatter(xs[sel],240-ys[sel],c=ft[sel]-ft[0],s=6,cmap="viridis")
plt.colorbar(sc,label="time (s)"); plt.xlabel("camera x (px)"); plt.ylabel("240 - camera y (px)")
plt.title("LED centroid trajectory (valid frames)"); plt.xlim(0,320); plt.ylim(0,240)
plt.tight_layout(); plt.savefig(os.path.join(BASE,"fig_mm_track.png"),dpi=110); plt.close()
# figure 2: example held-out gaps L=15
r=cache[15]; rows=r["rows"]; idx=r["idx"]; Y=r["Y"]; P=r["P"]; Pl=r["Plin"]; Ph=r["Phold"]
errs=np.sort(np.sqrt(((P-Y)**2).sum(1)))
# choose 4 examples with median/high disagreement across folds spread over time
cand=np.where((r["fold"]==1)|(r["fold"]==2)|(r["fold"]==3))[0]
pick=[cand[np.argmin(np.abs(rows[k]["i"]-t))] for t in [200,600,1000,1400]]
fig,ax=plt.subplots(2,2,figsize=(9,7))
for a,k in zip(ax.ravel(),pick):
    i=rows[k]["i"]; L=15
    tt=np.arange(i,i+L+1)
    a.plot(xs[tt],240-ys[tt],color="0.6",lw=2,label="GT path")
    a.scatter(xs[tt[[0,-1]]],240-ys[tt[[0,-1]]],c=["green","black"],s=40)
    for Pv,col,mk,lab in [(Ph[k],"tab:orange","s","hold"),(Pl[k],"tab:blue","^","linear"),(P[k],"tab:red","o","fusion GRU")]:
        end=np.array([xs[i]+Pv[0],ys[i]+Pv[1]])
        a.scatter([end[0]],[240-end[1]],c=col,marker=mk,s=70,label=lab)
    a.set_title(f"t={ft[i]-ft[0]:.1f}s gap end errs: hold {np.linalg.norm(Ph[k]-Y[k]):.0f} lin {np.linalg.norm(Pl[k]-Y[k]):.0f} gru {np.linalg.norm(P[k]-Y[k]):.0f}px",fontsize=8)
    a.set_xlim(0,320); a.set_ylim(0,240); a.invert_yaxis(); a.legend(fontsize=6,loc="best")
plt.tight_layout(); plt.savefig(os.path.join(BASE,"fig_mm_gap_pred.png"),dpi=110); plt.close()
print("saved results and figures",flush=True)
