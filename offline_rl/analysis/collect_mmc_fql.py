"""Per-task scores of MMC (settings S and C) and FQL on the 20 OGBench tasks, from the run outputs.

Score of a run = success rate (%) averaged over the evaluations at 800k, 900k and 1M steps (eval.csv: online actor;
eval_ema.csv: moving-average actor). Runs without the three evaluations are skipped; if a seed has several complete
runs, the latest one is used.

Writes (default results/):
  mmc_fql_S.json  per task: MMC in setting S (configs/mmc_S.sh, evaluation seeds 2-4, online and EMA), FQL at the
                  published gamma 0.99 (configs/fql_published.sh, seeds 0-2) and FQL at the matched gamma
                  (configs/fql_matched_gamma.sh; antmaze: the gamma-0.99 runs, seeds 0-2)
  mmc_C.json      per task: MMC in setting C (configs/mmc_C.sh, evaluation seeds 2-4, online and EMA)
Each entry maps seed -> score. Used by rl_best_setting.py.
Usage: python analysis/collect_mmc_fql.py [--runs RUNS] [--out RESULTS_DIR]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = (800000, 900000, 1000000)
DEFAULT_TASK = {'cube-single': 2, 'scene': 2, 'puzzle-3x3': 4, 'antmaze-large': 1}
MMC_S = {'cube-single': 'ag_b1_qm1_ps1_sp4_ema0.0001_cos1_pr1_g0.995',
         'scene': 'ag_b1_qm1_ps1_sp4_ct1_ema0.0001_pr1_g0.995',
         'puzzle-3x3': 'ag_b1_qm1_ps1_sp4_aln1_ema0.0001_cos1_pr1_g0.995',
         'antmaze-large': 'ag_b1_qm1_ps1_sp4_ema0.0001_pr1'}
MMC_C = {'cube-single': 'ag_b1_qm1_ps1_sp4_ema0.0001_cos1_g0.995_h5',
         'scene': 'ag_b1_qm1_ps1_sp4_ct1_ema0.0001_g0.995_h5_sps1',
         'puzzle-3x3': 'ag_b1_qm1_ps1_sp4_aln1_ema0.0001_cos1_g0.995_h5_sps1',
         'antmaze-large': 'ag_b1_qm1_ps1_sp4_ema0.0001_h5'}


def score(run, fname='eval.csv', steps=STEPS):
    f = os.path.join(run, fname)
    if not os.path.exists(f):
        return None
    d = {int(float(r['step'])): 100 * float(r['evaluation/success']) for r in csv.DictReader(open(f))}
    if not all(s in d for s in steps):
        return None
    return float(np.mean([d[s] for s in steps]))


def runs(root, config, envdir, arm, seeds):
    """seed -> latest complete run directory of <root>/<config>/<envdir>/fql/<arm>/sd<seed>_*."""
    out = {}
    for s in seeds:
        g = [x for x in sorted(glob.glob(f'{root}/{config}/{envdir}/fql/{arm}/sd{s:03d}_*')) if score(x) is not None]
        if g:
            out[s] = g[-1]
    return out


def scores(rs, fname='eval.csv'):
    return {s: score(r, fname) for s, r in rs.items()}


def envdirs():
    for env, dt in DEFAULT_TASK.items():
        for t in range(1, 6):
            yield env, t, (t == dt), (env if t == dt else f'{env}-task{t}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', default=os.environ.get('RUNS', os.path.join(HERE, '..', 'runs')))
    p.add_argument('--out', default=os.path.join(HERE, '..', 'results'))
    a = p.parse_args()
    s_rows, c_rows, missing = [], [], []
    for env, t, default, envdir in envdirs():
        ours = runs(a.runs, 'mmc_S', envdir, MMC_S[env], [2, 3, 4])
        f99 = runs(a.runs, 'fql_published', envdir, 'fql', [0, 1, 2])
        f995 = f99 if env == 'antmaze-large' else runs(a.runs, 'fql_matched_gamma', envdir, 'fql_g0.995', [0, 1, 2])
        ours_c = runs(a.runs, 'mmc_C', envdir, MMC_C[env], [2, 3, 4])
        for name, rs, n in (('mmc_S', ours, 3), ('fql_published', f99, 3), ('fql_matched_gamma', f995, 3),
                            ('mmc_C', ours_c, 3)):
            if len(rs) < n:
                missing.append(f'{name}/{envdir}: seeds {sorted(rs)}')
        s_rows.append(dict(env=env, task=t, default=default, mmc=scores(ours), mmc_ema=scores(ours, 'eval_ema.csv'),
                           fql_published=scores(f99), fql_matched_gamma=scores(f995)))
        c_rows.append(dict(env=env, task=t, default=default, mmc=scores(ours_c), mmc_ema=scores(ours_c, 'eval_ema.csv')))
    os.makedirs(a.out, exist_ok=True)
    note = 'score = mean success (%) of the 800k / 900k / 1M evaluations; seed -> score'
    json.dump(dict(note=note, tasks=s_rows), open(os.path.join(a.out, 'mmc_fql_S.json'), 'w'), indent=1)
    json.dump(dict(note=note, tasks=c_rows), open(os.path.join(a.out, 'mmc_C.json'), 'w'), indent=1)
    print('missing:', '; '.join(missing) if missing else 'none')
    for name, rows, keys in (('S', s_rows, ('mmc', 'mmc_ema', 'fql_published', 'fql_matched_gamma')),
                             ('C', c_rows, ('mmc', 'mmc_ema'))):
        for k in keys:
            m = [np.mean(list(r[k].values())) for r in rows if r[k]]
            print(f'{name} {k:18s} 20-task mean {np.mean(m):.1f} over {len(m)} tasks')


if __name__ == '__main__':
    main()
