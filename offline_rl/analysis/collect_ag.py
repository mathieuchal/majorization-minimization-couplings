"""Per-task, per-guidance-weight scores of the Advantage Guidance runs (official code; configs/ag_*.sh).

Every AG evaluation scores the 8 guidance weights (columns evaluation_guidance_weight_<w>/success of eval.csv).
Score of a run at weight w = success rate (%) averaged over the evaluations at 800k, 900k and 1M steps (ag_own_setting:
400k, 450k and 500k, the last three of its 5e5-step protocol). Runs without these evaluations are listed as 'partial'.

Writes (default results/) one file per config: ag_S.json, ag_C.json, ag_chunks_default_reward.json, ag_own_setting.json,
each {weights, runs: {dataset: {task: {seed: {scores: {w: score}, path}}}}, partial}, and prints the AG numbers of the
appendix that are not in the tables (reproduction check of the official code in its own protocol).
Usage: python analysis/collect_ag.py [--runs RUNS] [--out RESULTS_DIR]
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W = ['0.0', '0.75', '1.0', '1.25', '1.5', '2.0', '2.5', '4.0']
CONFIGS = {'ag_S': (800000, 900000, 1000000), 'ag_C': (800000, 900000, 1000000),
           'ag_chunks_default_reward': (800000, 900000, 1000000), 'ag_own_setting': (400000, 450000, 500000)}


def export(root, config, steps):
    out, partial = {}, []
    for f in sorted(glob.glob(f'{root}/{config}/**/eval.csv', recursive=True)):
        m = re.search(r'_(cube-single|scene|puzzle-3x3|antmaze-large)-(?:play|navigate)-task(\d)_seed0*(\d+)_', f)
        if not m:
            continue
        fam, t, s = m.group(1), m.group(2), m.group(3)
        r = [x for x in csv.DictReader(open(f)) if int(float(x['step'])) in steps]
        if len(r) < 3:
            partial.append(f'{fam}-t{t}-s{s}')
            continue
        sc = {w: 100 * float(np.mean([float(x[f'evaluation_guidance_weight_{w}/success']) for x in r])) for w in W}
        out.setdefault(fam, {}).setdefault(t, {})[s] = dict(scores=sc, path=os.path.relpath(f, root))
    return dict(weights=W, steps=list(steps), runs=out, partial=sorted(partial))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', default=os.environ.get('RUNS', os.path.join(HERE, '..', 'runs')))
    p.add_argument('--out', default=os.path.join(HERE, '..', 'results'))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for config, steps in CONFIGS.items():
        res[config] = export(a.runs, config, steps)
        n = sum(len(s) for f in res[config]['runs'].values() for s in f.values())
        print(f'{config}: {n} complete runs, partial: {res[config]["partial"] or "none"}')
        json.dump(res[config], open(os.path.join(a.out, f'{config}.json'), 'w'), indent=1)
    own = res['ag_own_setting']['runs'].get('puzzle-3x3', {}).get('4', {})
    if own:
        v = [r['scores']['2.5'] for r in own.values()]
        print(f'AG in its own protocol, puzzle task 4, w = 2.5 (published weight), seeds {sorted(own)}: '
              f'{np.mean(v):.1f} (published: 63.0 +- 8.4 over 10 seeds)')


if __name__ == '__main__':
    main()
