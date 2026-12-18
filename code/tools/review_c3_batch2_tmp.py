import json, os
from collections import defaultdict

r = r'C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys'

s2 = json.load(open(os.path.join(r, 'c2', 'summary_c2_camera.json'), encoding='utf-8'))
print('C2 summary keys:', list(s2.keys()))
print('baselines type:', type(s2['baselines']).__name__)
print(json.dumps(s2['baselines'], ensure_ascii=False)[:1800])
print('\nbaselines_early_z100:', json.dumps(s2['baselines_early_z100'], ensure_ascii=False)[:1500])

c3 = json.load(open(os.path.join(r, 'c3', 'results_c3_matrix.json'), encoding='utf-8'))
print('\nC3 domains:')
for k, v in c3['domains'].items():
    print(' ', k, {kk: vv for kk, vv in v.items() if kk != 'features'})
print('\nC3 matrix:')
for k, v in c3['matrix'].items():
    print(' ', k, json.dumps(v, ensure_ascii=False)[:500])
print('\nscratch:', json.dumps(c3['scratch'], ensure_ascii=False)[:600])
