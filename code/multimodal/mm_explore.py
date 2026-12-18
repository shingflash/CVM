import numpy as np
d=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_track.npz",allow_pickle=True)
xs,ys,area=d["xs"],d["ys"],d["area"]; ft=d["ft"]; board_ms=d["board_ms"]
ps_ms,ps_kind,ps_val=d["ps_ms"],d["ps_kind"],d["ps_val"]; imu,alsL,alsR=d["imu"],d["alsL"],d["alsR"]
state=[]
for b in board_ms:
    k=np.searchsorted(ps_ms,b)-1; k=max(k,0); state.append((str(ps_kind[k]),int(ps_val[k])))
on=np.array([(k=="P" and v>0) or (k=="S" and v in (1,2,3,6,7,8,9)) for k,v in state])
v2=on & (area>=400) & np.isfinite(xs)
imu_t=imu[:,0].astype(float); imu_v=imu[:,1:].astype(float)
imu_at=np.stack([np.interp(board_ms,imu_t,imu_v[:,i]) for i in range(6)],1)
acc=imu_at[:,:3]/16384.0; gyr=imu_at[:,3:]/131.0
als_l=np.interp(board_ms,alsL[:,0],alsL[:,1]); als_ps=np.interp(board_ms,alsL[:,0],alsL[:,2]); als_r=np.interp(board_ms,alsR[:,0],alsR[:,1]); als_rng=np.interp(board_ms,alsR[:,0],alsR[:,2])
dt=np.diff(ft); dx=np.diff(xs); dy=np.diff(ys); step_ok=v2[1:]&v2[:-1]&(dt<0.05)
sx=dx[step_ok]/dt[step_ok]; sy=dy[step_ok]/dt[step_ok]
acc_a=(acc[1:]+acc[:-1])/2; gyr_a=(gyr[1:]+gyr[:-1])/2; accnorm=np.linalg.norm(acc_a,axis=1)-1; gyrnorm=np.linalg.norm(gyr_a,axis=1)
Xall=np.stack([acc_a[:,0],acc_a[:,1],acc_a[:,2],gyr_a[:,0],gyr_a[:,1],gyr_a[:,2],accnorm,gyrnorm,als_l[1:],als_ps[1:],als_r[1:],als_rng[1:]],1)
X=Xall[step_ok]; y=np.stack([sx,sy],1)
def ridge_fit(X,y,alpha):
    mu=X.mean(0); sd=X.std(0)+1e-6; Xs=(X-mu)/sd
    w=np.linalg.solve(Xs.T@Xs+alpha*np.eye(X.shape[1]), Xs.T@y)
    return mu,sd,w
idx=np.arange(len(y)); blocks=np.array_split(idx,5); ps_=[]; ys_=[]
for b in blocks:
    tr=np.setdiff1d(idx,b); mu,sd,w=ridge_fit(X[tr],y[tr],10.0); p=((X[b]-mu)/sd)@w
    ps_.append(p); ys_.append(y[b])
    print("fold vel r2",np.round(1-((y[b]-p)**2).sum(0)/((y[b]-y[b].mean(0))**2).sum(0),3),"n",len(b))
p=np.concatenate(ps_); yy=np.concatenate(ys_)
print("overall vel r2",np.round(1-((yy-p)**2).sum(0)/((yy-yy.mean(0))**2).sum(0),3),"corr",[round(float(np.corrcoef(yy[:,j],p[:,j])[0,1]),3) for j in range(2)])
print("acc stats", np.percentile(acc,[1,50,99],axis=0).round(2).tolist(), "gyr", np.percentile(gyr,[1,50,99],axis=0).round(1).tolist())
print("X",X.shape,"y",y.shape,"blocks",[len(b) for b in blocks])
np.savez(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_feat_tmp.npz",xs=xs,ys=ys,area=area,ft=ft,board_ms=board_ms,v2=v2,acc=acc,gyr=gyr,als_l=als_l,als_ps=als_ps,als_r=als_r,als_rng=als_rng,state_kind=np.array([k for k,v in state]),state_val=np.array([v for k,v in state]))
