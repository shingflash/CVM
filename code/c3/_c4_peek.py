import json
j=json.load(open('spark_phys/c3/results_c4_prediction.json'))
print('loo keys',list(j['leave_one_pair_out'].keys()))
for k,v in j['leave_one_pair_out'].items():
    print(k, type(v), str(v)[:500])
print('trivial type', type(j['trivial_baselines']))
print(json.dumps(j['trivial_baselines'],ensure_ascii=False)[:3000])
print('sanity', json.dumps(j['sanity_checks'],ensure_ascii=False)[:1500])
