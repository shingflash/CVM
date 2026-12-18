import json, hashlib, random, os, collections

r = r'C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys'

# ---- manifest ----
m = json.load(open(os.path.join(r, 'DATASET_MANIFEST.json'), encoding='utf-8'))
print('manifest keys:', list(m.keys()))
groups = m.get('domains', [])
tot = 0
totn = 0
for g in groups:
    fs = g.get('files', [])
    s = sum(f['size_bytes'] for f in fs)
    tot += s
    totn += len(fs)
    print('  %-24s files=%5d  %.1f MB' % (g['key'], len(fs), s / 1e6))
print('  total files', totn, 'GB', round(tot / 1e9, 2))
print('  release_info:', json.dumps(m.get('release_info'), ensure_ascii=False)[:500])
allf = [(g['key'], f) for g in groups for f in g['files']]
random.seed(2)
bad = 0
for k, f in random.sample(allf, 25):
    p = os.path.join(r, f['path'])
    if not os.path.exists(p):
        print('  MISSING', f['path']); bad += 1; continue
    if hashlib.sha256(open(p, 'rb').read()).hexdigest() != f['sha256']:
        print('  HASH MISMATCH', f['path']); bad += 1
print('  sampled 25 bad:', bad, '| missing overall:', sum(1 for k, f in allf if not os.path.exists(os.path.join(r, f['path']))))

# ---- C2 results structure ----
c2 = json.load(open(os.path.join(r, 'c2', 'summary_c2_camera.json'), encoding='utf-8'))
print('\nC2 summary type:', type(c2).__name__, 'keys:', list(c2.keys())[:20] if isinstance(c2, dict) else len(c2))
res = json.load(open(os.path.join(r, 'c2', 'results_c2_camera.json'), encoding='utf-8'))
print('C2 results type:', type(res).__name__)
if isinstance(res, dict):
    print('  keys:', list(res.keys())[:20])
    k0 = list(res.keys())[0]
    v0 = res[k0]
    print('  first key', k0, '->', type(v0).__name__, (list(v0.keys())[:12] if isinstance(v0, dict) else len(v0)))
    # try nested structure
    if isinstance(v0, dict):
        for kk in list(v0.keys())[:5]:
            vv = v0[kk]
            print('    ', kk, type(vv).__name__, (str(vv)[:200]))
elif isinstance(res, list):
    print('  len', len(res))
    print('  first:', str(res[0])[:500])

# ---- C3 results structure ----
c3 = json.load(open(os.path.join(r, 'c3', 'results_c3_matrix.json'), encoding='utf-8'))
print('\nC3 keys:', list(c3.keys()) if isinstance(c3, dict) else type(c3))
if isinstance(c3, dict):
    for k in list(c3.keys())[:12]:
        v = c3[k]
        print('  ', k, type(v).__name__, str(v)[:200])
