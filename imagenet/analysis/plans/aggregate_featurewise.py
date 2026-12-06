"""[MM measure] Average measure_featurewise.py shards: per scheme, attraction/repulsion cost, gap and net-force energy."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

out = Path(sys.argv[1]).expanduser()
names, recs = None, []
for path in sorted(out.glob('shard*.json')):
    data = json.loads(path.read_text())
    names = data['names']
    recs += data['results']
print(f'{len(recs)} classes, step {recs[0]["step"]}')
schemes = list(recs[0]['schemes'])
rand = np.mean([r['schemes']['random']['att'] for r in recs])
print(f'{"scheme":10s} {"attract":>8s} {"repel":>8s} {"gap":>8s} {"vs random":>9s} {"force energy":>12s}')
for s in schemes:
    v = {key: np.array([r['schemes'][s][key] for r in recs]) for key in ('att', 'rep', 'gap', 'energy')}
    se = v['energy'].std() / np.sqrt(len(recs))
    print(f'{s:10s} {v["att"].mean():8.4f} {v["rep"].mean():8.4f} {v["gap"].mean():8.4f} '
          f'{100 * (v["att"].mean() / rand - 1):+8.1f}% {v["energy"].mean():8.4f} +- {se:.4f}')
eff = [r['schemes']['ot_sink'].get('eff_targets') for r in recs]
print(f'ot_sink effective targets per atom (mean over features): {np.mean(eff):.2f}')
tf = [r['tf32'] for r in recs if 'tf32' in r]
for t in tf:
    print('tf32 check:', {k: round(x, 6) for k, x in t.items()})
# where the featurewise plans gain: attraction cost by feature family
family = defaultdict(list)
for i, nm in enumerate(names):
    family[nm.split('.')[0].split('/')[0].split('_')[0]].append(i)
print('attraction cost by feature family (random / joint / group_fw / full_fw):')
for fam, idx in sorted(family.items()):
    row = [np.mean([np.array(r['schemes'][s]['att_f'])[idx].sum() for r in recs])
           for s in ('random', 'joint', 'group_fw', 'full_fw')]
    print(f'  {fam:20s} ({len(idx):2d} features) ' + ' / '.join(f'{x:.4f}' for x in row))
