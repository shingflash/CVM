import os, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')
D=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
R={'orig':'selfex_cam_1930','orig2':'selfex_cam_r2_orig','dist':'selfex_cam_r3_dist','close':'selfex_cam_r4_close','far':'selfex_cam_r5_far'}
roi=np.abs(np.load(os.path.join(D,R['orig']+'_corr_map.npy')))>0.8
for tag,name in R.items():
    fr=np.load(os.path.join(D,name+'_frames.npy')); ds=np.load(os.path.join(D,name+'_dataset.npz'))
    act=ds['act']; g=fr.astype(np.float32).mean(3); b=g[:,roi].mean(1)
    print('===',tag,'frames',fr.shape,'act counts',{int(k):int((act==k).sum()) for k in range(-1,5)})
    for a in range(5):
        m=act==a; v=b[m]
        print(f' a{a}: n={m.sum()} mean={v.mean():.3f} sd={v.std():.3f} min={v.min():.2f} max={v.max():.2f} p10={np.quantile(v,.1):.1f} p50={np.quantile(v,.5):.1f} p90={np.quantile(v,.9):.1f} frac>=254={(v>=254).mean():.3f} frac<=2={(v<=2).mean():.3f}')
    # temporal drift: correlation b vs time for active frames
    idx=np.arange(len(b)); m=act>=0
    print(' corr(b,time) active=',np.corrcoef(b[m],idx[m])[0,1].round(3), 'first/last quarter mean', b[m][:m.sum()//4].mean().round(2), b[m][-m.sum()//4:].mean().round(2))
