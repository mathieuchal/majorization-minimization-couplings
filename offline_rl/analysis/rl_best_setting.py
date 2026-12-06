"""Tables of Sec. exp-rl / App. rl: each method in each setting, and in its better setting per dataset.

Two settings of the action / reward interface, all else our protocol (discount, 1e6 steps, 50 episodes, mean of the
800k / 900k / 1M evaluations):
  S = single actions, OGBench's default reward;
  C = AG's setting: 5-step open-loop action chunks, sparse -1 / 0 reward (differs from the default on scene / puzzle).
Per method and dataset, the setting with the higher 5-task mean (online actor for MMC, published guidance weight for
AG) is reported; FQL is run in S only.

Inputs (results/, written by collect_mmc_fql.py and collect_ag.py):
  mmc_fql_S.json  MMC S (seeds 2-4, online 'mmc' / moving average 'mmc_ema'), FQL matched gamma and published (seeds 0-2)
  mmc_C.json      MMC C (seeds 2-4)
  ag_S.json       AG S (seeds 0-4)          ag_C.json  AG C (seeds 0-4)
  ag_chunks_default_reward.json  AG with chunks and the default reward, scene / puzzle (seeds 0-1)
Writes results/rl_best_setting.json (per task: the setting reported for each method and the per-seed scores of each
method in both settings; read by fig_rl_bars.py) and prints every number of tab:rl-settings, tab:rl-all, the MMC / FQL /
AG rows of tab:rl-default and the AG numbers quoted in the text.
Usage: python analysis/rl_best_setting.py [--results RESULTS_DIR]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FAMS = ['cube-single', 'scene', 'puzzle-3x3', 'antmaze-large']
# AG's published guidance weight per dataset, fixed before the runs (antmaze: none published -> 1).
AG_W = {'cube-single': '1.0', 'scene': '1.0', 'puzzle-3x3': '2.5', 'antmaze-large': '1.0'}


def ag_task(runs, fam, t):
    """Per-seed scores at the published weight, and the seed-mean score at every weight."""
    seeds = runs[fam][str(t)]
    per = {int(s): v['scores'][AG_W[fam]] for s, v in seeds.items()}
    ws = next(iter(seeds.values()))['scores']
    by_w = {w: float(np.mean([v['scores'][w] for v in seeds.values()])) for w in ws}
    return per, by_w


def build(rd):
    J = lambda name: json.load(open(os.path.join(rd, name)))  # noqa: E731
    s = {(r['env'], r['task']): r for r in J('mmc_fql_S.json')['tasks']}
    c = {(r['env'], r['task']): r for r in J('mmc_C.json')['tasks']}
    ag_s, ag_c = J('ag_S.json')['runs'], J('ag_C.json')['runs']
    seeds = lambda d: {int(k): v for k, v in d.items()}  # noqa: E731
    tasks = []
    for fam in FAMS:
        for t in range(1, 6):
            a, b = s[(fam, t)], c[(fam, t)]
            g1, w1 = ag_task(ag_s, fam, t)
            g2, w2 = ag_task(ag_c, fam, t)
            tasks.append(dict(
                env=fam, task=t, default=a['default'],
                MMC={'S': seeds(a['mmc']), 'C': seeds(b['mmc'])},
                MMC_ema={'S': seeds(a['mmc_ema']), 'C': seeds(b['mmc_ema'])},
                FQL={'S': seeds(a['fql_matched_gamma'])}, FQL_pub={'S': seeds(a['fql_published'])},
                AG={'S': g1, 'C': g2}, AG_by_w={'S': w1, 'C': w2}))
    choice = {}
    for m in ('MMC', 'AG'):
        for fam in FAMS:
            mu = {st: np.mean([np.mean(list(d[m][st].values())) for d in tasks if d['env'] == fam]) for st in ('S', 'C')}
            choice[(m, fam)] = max(mu, key=mu.get)
    for d in tasks:
        d['setting'] = {'MMC': choice[('MMC', d['env'])], 'AG': choice[('AG', d['env'])], 'FQL': 'S'}
    return tasks


def stat(v):
    v = list(v.values())
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else float('nan'))


def avg(tasks, key, setting=None, sub=None):
    """Mean of per-task means over the 20 tasks (or a subset); std over seeds of the per-seed average."""
    sel = [d for d in tasks if sub is None or sub(d)]
    get = lambda d: d[key][setting or d['setting'][key.split('_')[0]]]  # noqa: E731
    mu = float(np.mean([np.mean(list(get(d).values())) for d in sel]))
    common = sorted(set.intersection(*[set(get(d)) for d in sel]))
    ps = [np.mean([get(d)[s] for d in sel]) for s in common]
    return mu, (float(np.std(ps, ddof=1)) if len(ps) > 1 else float('nan'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default=os.path.join(HERE, '..', 'results'))
    rd = p.parse_args().results
    tasks = build(rd)
    out = [dict(d, **{k: {st: {str(i): x for i, x in v.items()} for st, v in d[k].items()}
                      for k in ('MMC', 'MMC_ema', 'FQL', 'FQL_pub', 'AG')}) for d in tasks]
    json.dump(dict(note=__doc__, tasks=out), open(os.path.join(rd, 'rl_best_setting.json'), 'w'), indent=1)
    print('reported setting per dataset:', {m: {d['env']: d['setting'][m] for d in tasks} for m in ('MMC', 'AG')})
    rows = [('MMC', None), ('MMC', 'S'), ('MMC', 'C'), ('MMC_ema', None), ('MMC_ema', 'S'), ('MMC_ema', 'C'),
            ('FQL', 'S'), ('FQL_pub', 'S'), ('AG', None), ('AG', 'S'), ('AG', 'C')]
    for key, st in rows:
        lab = f'{key:8s} {st or "reported":8s}'
        per_task = []
        for fam in FAMS:
            ts = [d for d in tasks if d['env'] == fam]
            vals = [stat(d[key][st or d['setting'][key.split('_')[0]]]) for d in ts]
            per_task.append(f'{fam[:7]:7s} ' + ' '.join(f'{m:5.1f}{"*" if d["default"] else " "}' for (m, _), d in zip(vals, ts))
                            + f' | {np.mean([m for m, _ in vals]):5.1f}')
        a20 = avg(tasks, key, st)
        ad = avg(tasks, key, st, sub=lambda d: d['default'])
        dflt = ' '.join('%.1f+-%.1f' % stat(d[key][st or d['setting'][key.split('_')[0]]]) for d in tasks if d['default'])
        print(lab, '\n   ' + '\n   '.join(per_task), f'\n   all 20: {a20[0]:.1f} +- {a20[1]:.1f}   default tasks: {ad[0]:.1f}'
              f'  [{dflt}]')
    for st in ('reported', 'S', 'C'):
        bw = [max(d['AG_by_w'][d['setting']['AG'] if st == 'reported' else st].values()) for d in tasks]
        print(f'AG, best of the 8 guidance weights per task ({st}):', ' '.join(f'{x:.1f}' for x in bw),
              f'-> all 20: {np.mean(bw):.1f}', {fam: round(float(np.mean(bw[5 * i:5 * i + 5])), 1) for i, fam in enumerate(FAMS)})
    # Text: AG in S on puzzle tasks 2-5, and with chunks but the default reward (seeds 0-1) on puzzle 2-5 / scene 4-5:
    # highest seed-mean score over the 8 guidance weights.
    for st in ('S',):
        mx = {t: max(d['AG_by_w'][st].values()) for d in tasks if d['env'] == 'puzzle-3x3' for t in [d['task']] if t > 1}
        print(f'AG {st}, puzzle tasks 2-5, best guidance weight per task:', {t: round(v, 1) for t, v in mx.items()})
    f = os.path.join(rd, 'ag_chunks_default_reward.json')
    if os.path.exists(f):
        runs = json.load(open(f))['runs']
        mx = {}
        for fam, ts in (('puzzle-3x3', '2345'), ('scene', '45')):
            for t in ts:
                if t in runs.get(fam, {}):
                    mx[f'{fam} t{t}'] = round(max(ag_task(runs, fam, int(t))[1].values()), 1)
        print('AG, chunks + default reward (seeds 0-1), best guidance weight per task:', mx)


if __name__ == '__main__':
    main()
