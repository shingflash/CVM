import collections
f = r'F:\ai_sensor_data\spark_selfex_1840.csv'
P=[]; L=[]; R=[]
for line in open(f, 'r', errors='replace'):
    if line[0]=='#': continue
    p=line.strip().split(',')
    if p[0]=='P': P.append((int(p[1]), int(p[2])))
    elif p[0]=='L': L.append((int(p[1]), int(p[2]), int(p[3])))
    elif p[0]=='R': R.append((int(p[1]), int(p[2]), int(p[3])))
print('P', len(P), 'L', len(L), 'R', len(R), 'span P', P[0][0], P[-1][0] if P else 0, 'span L', L[0][0], L[-1][0])
def lvl_at(t):
    cur=None
    for tp, lv in P:
        if tp<=t: cur=lv
        else: break
    # only if within 1s of a P
    if cur is None: return None
    if t - P[0][0] > 1000000: return cur
    return cur
byl=collections.defaultdict(list)
for t, lux100, ps in L:
    if t < P[0][0]: continue
    lv = lvl_at(t)
    if lv is not None: byl[lv].append(lux100/100.0)
for k in sorted(byl):
    v=byl[k]; print('level', k, 'n', len(v), 'mean %.2f min %.2f max %.2f' % (sum(v)/len(v), min(v), max(v)))
# raw
byr=collections.defaultdict(list)
for t, raw, rng in R:
    if t < P[0][0]: continue
    lv = lvl_at(t)
    if lv is not None: byr[lv].append(raw)
for k in sorted(byr):
    v=byr[k]; print('raw level', k, 'n', len(v), 'mean %.1f min %.1f max %.1f' % (sum(v)/len(v), min(v), max(v)))
