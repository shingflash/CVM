import os, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')
D=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
roi=np.abs(np.load(os.path.join(D,'selfex_cam_1930_corr_map.npy')))>0.8
fr=np.load(os.path.join(D,'selfex_cam_r4_close_frames.npy'))
ds=np.load(os.path.join(D,'selfex_cam_r4_close_dataset.npz')); act=ds['act']
g=fr.astype(np.float32).mean(3)
print('frames',fr.shape,'global pixel quantiles',np.quantile(g,[0,.5,.9,.95,.99,1]))
for a in range(5):
    idx=np.where(act==a)[0]
    sub=idx[:200]
    v=g[sub][:,roi]
    print(f'a{a}: ROI per-pixel p10={np.quantile(v,.1):.1f} p50={np.quantile(v,.5):.1f} p90={np.quantile(v,.9):.1f}; frame mean: min={v.mean(1).min():.1f} med={np.median(v.mean(1)):.1f} max={v.mean(1).max():.1f}')
# find first segment of action1 and print b sequence
b=g[:,roi].mean(1)
idx=np.where(act==1)[0]
print('first a1 frames idx', idx[:15])
print('b around first a1:', np.round(b[idx[0]-3:idx[0]+10],1))
# frame spatial: downsample ROI values of first action1 frame
f0=fr[idx[0]].astype(np.float32).mean(2)
print('frame0 nonroi mean/std', f0[~roi].mean(), f0[~roi].std(), 'roi mean/std', f0[roi].mean(), f0[roi].std())
print('roi values sample', np.round(np.quantile(f0[roi],[0,.1,.5,.9,1]),1))
# check transition pattern: previous/next action
trans=np.where(np.diff(act)!=0)[0]
print('n transitions',len(trans),'sample around trans',[(int(t),int(act[t]),int(act[t+1]),round(float(b[t]),1),round(float(b[t+1]),1)) for t in trans[:12]])
