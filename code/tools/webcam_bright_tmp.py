import numpy as np
d = np.fromfile(r'C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\webcam_selfex_bright.raw', dtype=np.uint8)
n = len(d)//(160*90)
fr = d[:n*160*90].reshape(n,90,160).astype(np.float32)
print('frames', n, 'dur', n/10.0)
m = fr.mean(axis=(1,2))
print('mean brightness min %.1f max %.1f std %.2f' % (m.min(), m.max(), m.std()))
for i in range(0, n, 10):
    print('%5.1fs %6.1f' % (i/10.0, m[i]))
