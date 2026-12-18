import json, os, math
from collections import defaultdict

r = r'C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys'
res = json.load(open(os.path.join(r, 'c2', 'results_c2_camera.json'), encoding='utf-8'))
runs = res['runs']

print('folds:', len(set(x['fold'] for x in runs)), 'seeds:', sorted(set(x['seed'] for x in runs), key=lambda v: (v is None, v)))
print('rounds:', sorted(set(x['test_round'] for x in runs)))

by = defaultdict(list)
for x in runs:
    by[(x['group'], x['bits'], x['tokens'], x['action'])].append(x['r2'])
for k, v in sorted(by.items(), key=lambda kv: str(kv[0])):
    print('%-42s n=%3d mean=%.4f std=%.4f' % (str(k), len(v), sum(v) / len(v), (sum((a - sum(v) / len(v)) ** 2 for a in v) / len(v)) ** 0.5))


def fold_means(group, bits, tokens, action, seed=None):
    d = defaultdict(list)
    for x in runs:
        if (x['group'], x['bits'], x['tokens'], x['action']) == (group, bits, tokens, action):
            if seed is not None and x['seed'] != seed:
                continue
            d[x['fold']].append(x['r2'])
    return {f: sum(v) / len(v) for f, v in d.items()}


def paired(name, ga, gb):
    a = fold_means(*ga)
    b = fold_means(*gb)
    diffs = sorted((a[f] - b[f], f) for f in set(a) & set(b))
    m = sum(d for d, _ in diffs) / len(diffs)
    sd = (sum((d - m) ** 2 for d, _ in diffs) / (len(diffs) - 1)) ** 0.5
    print('\n%s vs %s: n=%d mean diff=%+.4f sd=%.4f t=%.2f positives=%d/%d' % (
        ga[0] + ':' + ga[3], gb[0] + ':' + gb[3], len(diffs), m, sd,
        m / (sd / math.sqrt(len(diffs))) if sd else 0, sum(1 for d, _ in diffs if d > 0), len(diffs)))
    for d, f in diffs:
        print('   fold %2d  diff=%+.4f' % (f, d))


paired('contq-vq', ('cont_quant_b16', 16, 1, 'future'), ('discrete_vq_b16', 16, 2, 'future'))
paired('contq-super', ('cont_quant_b16', 16, 1, 'future'), ('discrete_super_b16', 16, 1, 'future'))
paired('contf-ridge', ('cont_float', 256, 1, 'future'), ('ridge_window', 8640, 0, 'future'))
paired('contf-actionridge', ('cont_float', 256, 1, 'future'), ('ridge_action', 75, 0, 'future'))
paired('contf-vq', ('cont_float', 256, 1, 'future'), ('discrete_vq_b16', 16, 2, 'future'))
for g in ['cont_float', 'cont_quant_b16', 'discrete_vq_b16', 'discrete_super_b16']:
    for act in ['future', 'no_action', 'shuffle']:
        d = defaultdict(list)
        for x in runs:
            if x['group'] == g and x['action'] == act:
                d[x['fold']].append(x['r2'])
        vals = {f: sum(v) / len(v) for f, v in d.items()}
        print('%s act=%s mean=%.4f (folds %d)' % (g, act, sum(vals.values()) / len(vals), len(vals)))
