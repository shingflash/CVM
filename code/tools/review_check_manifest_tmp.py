import json, hashlib, random, os

r = r'C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys'
m = json.load(open(os.path.join(r, 'DATASET_MANIFEST.json'), encoding='utf-8'))
print('top keys:', list(m.keys()))
groups = m.get('domains', [])
print('groups:', len(groups))
tot = 0
totn = 0
for g in groups:
    fs = g.get('files', [])
    s = sum(f['size_bytes'] for f in fs)
    tot += s
    totn += len(fs)
    print('%-24s files=%5d  %.1f MB' % (g['key'], len(fs), s / 1e6))
print('total files', totn, 'GB', round(tot / 1e9, 2))
print('exclusions:', len(m.get('exclusions', [])))
allf = [(g['key'], f) for g in groups for f in g['files']]
random.seed(1)
bad = 0
checked = 0
for k, f in random.sample(allf, 25):
    p = os.path.join(r, f['path'])
    if not os.path.exists(p):
        print('MISSING', f['path'])
        bad += 1
        continue
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    checked += 1
    if h != f['sha256']:
        print('HASH MISMATCH', f['path'])
        bad += 1
print('sampled', checked, 'bad', bad)
miss = sum(1 for k, f in allf if not os.path.exists(os.path.join(r, f['path'])))
print('missing overall:', miss)
# check duplicate paths
paths = [f['path'] for k, f in allf]
print('duplicate paths:', len(paths) - len(set(paths)))
