import json, os
r = r'C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys'
m = json.load(open(os.path.join(r, 'DATASET_MANIFEST.json'), encoding='utf-8'))
print('keys:', list(m.keys()))
for k in ['canonical_internal', 'public_release', 'phone_ref_crop', 'exclusions', 'notes', 'generated_by']:
    v = m.get(k)
    print('\n==', k, '==', type(v).__name__)
    print(json.dumps(v, ensure_ascii=False)[:1200])
print('\ndomains:')
for g in m['domains']:
    print(' ', g['key'], 'files', len(g.get('files', [])), 'extra keys', [k for k in g.keys() if k != 'files'])
    for k in g:
        if k not in ('files', 'key'):
            print('    ', k, json.dumps(g[k], ensure_ascii=False)[:200])
