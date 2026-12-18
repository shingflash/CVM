# -*- coding: utf-8 -*-
import numpy as np
d = np.fromfile(r'C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\webcam_selfex_bright.raw', dtype=np.uint8)
n = len(d)//(640*360)
fr = d[:n*640*360].reshape(n,360,640).astype(np.float32)
print('frames', n, 'dur %.1f' % (n/10.0))
sat = (fr > 245).sum(axis=(1,2))
print('sat mean %.0f min %d max %d' % (sat.mean(), sat.min(), sat.max()))
# 4Hz power in saturation series
s = sat - sat.mean()
f = np.fft.rfftfreq(len(s), d=0.1)
P = np.abs(np.fft.rfft(s))**2
top = np.argsort(P)[-6:][::-1]
print('top freqs:', [(round(float(f[i]),2), round(float(P[i]/P.sum()),3)) for i in top])
for t in range(0, 40):
    i = t*10
    print('%4ds roi_sat=%d' % (t, sat[i]))
