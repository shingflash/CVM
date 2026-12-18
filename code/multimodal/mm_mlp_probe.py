import numpy as np, torch, torch.nn as nn
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
d=np.load(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\mm_feat_tmp.npz")
xs,ys,ft,area=d["xs"],d["ys"],d["ft"],d["area"]; v2=d["v2"]; acc=d["acc"]; gyr=d["gyr"]; als_l,als_ps=d["als_l"],d["als_ps"]
dt=np.diff(ft); dx=np.diff(xs); dy=np.diff(ys); ok=v2[1:]&v2[:-1]&(dt<0.05)
idx=np.where(ok)[0]; vx=dx[idx]/dt[idx]; vy=dy[idx]/dt[idx]; y=np.stack([vx/100,vy/100],1).astype(np.float32)
accn=(acc-acc.mean(0))/(acc.std(0)+1e-6); gyrn=(gyr-gyr.mean(0))/(gyr.std(0)+1e-6)
# per-step features: current frame sensor + lags/leads
def feat(i, lags=(-2,-1,0,1,2)):
    f=[]
    for lag in lags:
        j=min(max(i+lag,0),len(ft)-1); f+= [*accn[j],*gyrn[j],als_l[j]/10,als_ps[j]]
    return f
X=[feat(i) for i in idx]
# prev velocity
vprev=np.zeros((len(idx),2)); pos={i:k for k,i in enumerate(idx)}
for k,i in enumerate(idx):
    if i-1 in pos: vprev[k]=y[pos[i-1]]
Xv=[np.concatenate([X[k],vprev[k]]) for k in range(len(idx))]
X=np.array(X,np.float32); Xv=np.array(Xv,np.float32)
blocks=np.array_split(np.arange(len(y)),5)
def train_eval(Xf,yy,Xtest,yte,hidden=64,epochs=400):
    mu=Xf.mean(0); sd=Xf.std(0)+1e-6; Xs=torch.tensor((Xf-mu)/sd); Xt=torch.tensor((Xtest-mu)/sd); yt=torch.tensor(yy)
    net=nn.Sequential(nn.Linear(Xs.shape[1],hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,2))
    opt=torch.optim.Adam(net.parameters(),lr=2e-3,weight_decay=1e-4)
    for ep in range(epochs):
        opt.zero_grad(); loss=((net(Xs)-yt)**2).mean(); loss.backward(); opt.step()
    with torch.no_grad(): p=net(Xt).numpy()
    return p
for name,Xall in [("win_imu",X),("win_imu_prevv",Xv)]:
    ps=[]; yts=[]
    for bi,b in enumerate(blocks):
        tr=np.setdiff1d(np.arange(len(y)),b)
        torch.manual_seed(bi); np.random.seed(bi)
        p=train_eval(Xall[tr],y[tr],Xall[b],y[b]); ps.append(p); yts.append(y[b])
    p=np.concatenate(ps); yy=np.concatenate(yts)
    r2=1-((yy-p)**2).sum(0)/((yy-yy.mean(0))**2).sum(0)
    print(name,"vel r2",np.round(r2,3),"corr",[round(float(np.corrcoef(yy[:,j],p[:,j])[0,1]),3) for j in range(2)])
# classification speed level? maybe later
