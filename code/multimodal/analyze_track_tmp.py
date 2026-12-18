import numpy as np
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal"
d=np.load(BASE+r"\mm_track.npz",allow_pickle=True)
xs,ys,ft,valid=d["xs"],d["ys"],d["ft"],d["valid"]
dt=np.diff(ft)
v=np.full(len(xs),np.nan)
dx=np.diff(xs); dy=np.diff(ys)
sp=np.sqrt(dx*dx+dy*dy)/dt
print("valid",valid.sum(),"x",np.nanmin(xs),np.nanmax(xs),"y",np.nanmin(ys),np.nanmax(ys))
print("speed px/s quantiles",np.nanpercentile(sp,[5,25,50,75,95]).round(1),"max",np.nanmax(sp).round(1))
# jump discontinuities >60px/frame
for i in range(len(dx)):
    if np.isfinite(dx[i]) and np.sqrt(dx[i]**2+dy[i]**2)>60:
        print("jump",i,round(ft[i]-ft[0],2),"dxy",round(dx[i],1),round(dy[i],1),"valid",valid[i],valid[i+1],"area",d["area"][i],d["area"][i+1])
# interpolate xy on valid only, compute velocity over 3 frame lag to reduce jitter
ok=valid
tv=ft[ok]; xv=xs[ok]; yv=ys[ok]
vx=np.gradient(xv,tv); vy=np.gradient(yv,tv)
# compare IMU
imu=d["imu"]; t_imu=(imu[:,0]-imu[0,0])/1000.0; t_v=tv-ft[0]
# map velocity to imu mean accel in window +-50ms
ax=(imu[:,1]/16384.0); ay=(imu[:,2]/16384.0); az=(imu[:,3]/16384.0)
gx=imu[:,4]/131.0; gy=imu[:,5]/131.0; gz=imu[:,6]/131.0
# resample imu to tv
from numpy import interp
axv=interp(t_v,t_imu,ax); ayv=interp(t_v,t_imu,ay); gyv=interp(t_v,t_imu,gy); gxv=interp(t_v,t_imu,gx); gzv=interp(t_v,t_imu,gz)
print("corr vx with gy,ax,ay,gx,gy,gz:", [round(float(np.corrcoef(vx,k)[0,1]),3) for k in [gxv,axv,ayv,gyv,gyv,gzv]])
print("corr vy with:", [round(float(np.corrcoef(vy,k)[0,1]),3) for k in [gxv,axv,ayv,gyv,gzv]])
# print first valid track samples with time
for i in range(0,len(xs),150):
    print(i, round(ft[i]-ft[0],2), None if not np.isfinite(xs[i]) else (round(xs[i],1),round(ys[i],1)), "valid",bool(valid[i]),"area",int(d["area"][i]))
