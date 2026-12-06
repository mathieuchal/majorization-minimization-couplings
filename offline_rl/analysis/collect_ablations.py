"""Rows of tab:rl-default not produced by rl_best_setting.py, and the re-centring numbers of App. "Re-centered proposal".

Same score as collect_mmc_fql.py (mean success of the 800k / 900k / 1M evaluations; online actor, moving-average actor
after the slash; mean +- std over seeds, ddof 1). Default tasks: cube / scene task 2, puzzle task 4, antmaze task 1.
  tuning seeds                 configs/mmc_S.sh, seeds 0-1
  cosine lr, no re-centring    seeds 2-4; cube and puzzle: configs/mmc_S.sh (same recipe), scene and antmaze:
                               configs/mmc_S_cosine_no_recentring.sh
  same, BC-flow proposal       configs/mmc_S_bcflow_proposal.sh, seeds 2-4
  Persistent MMC, gamma 0.99   configs/persistent_mmc.sh, seeds 0-4
  Persistent MMC, matched      configs/persistent_mmc.sh, seeds 2-4 at gamma 0.995; antmaze (gamma 0.99 is the matched
                               discount there): the gamma-0.99 runs, seeds 0-4 as in the paper's table (seeds 2-4 alone
                               are printed as well)
  re-centring, scene           task 3 on the tuning seeds without / with re-centring (cosine lr), and tasks 2 / 3 on
                               the evaluation seeds before (cosine, no re-centring) / after (setting-S recipe)
Writes results/mmc_ablations.json (seed -> score per cell). Usage: python analysis/collect_ablations.py [--runs] [--out]
"""
import argparse
import json
import os

import numpy as np

from collect_mmc_fql import runs, scores

HERE = os.path.dirname(os.path.abspath(__file__))
B = 'ag_b1_qm1_ps1'
DEFAULT = {'cube-single': 'cube-single', 'scene': 'scene', 'puzzle-3x3': 'puzzle-3x3', 'antmaze-large': 'antmaze-large'}
S_ARM = {'cube-single': f'{B}_sp4_ema0.0001_cos1_pr1_g0.995', 'scene': f'{B}_sp4_ct1_ema0.0001_pr1_g0.995',
         'puzzle-3x3': f'{B}_sp4_aln1_ema0.0001_cos1_pr1_g0.995', 'antmaze-large': f'{B}_sp4_ema0.0001_pr1'}
COS_ARM = dict(S_ARM, **{'scene': f'{B}_sp4_ema0.0001_cos1_pr1_g0.995', 'antmaze-large': f'{B}_sp4_ema0.0001_cos1_pr1'})
COS_CFG = {'cube-single': 'mmc_S', 'scene': 'mmc_S_cosine_no_recentring', 'puzzle-3x3': 'mmc_S',
           'antmaze-large': 'mmc_S_cosine_no_recentring'}
FLOW_ARM = {'cube-single': f'{B}_ema0.0001_cos1_pr1_g0.995', 'scene': f'{B}_ema0.0001_cos1_pr1_g0.995',
            'puzzle-3x3': f'{B}_aln1_ema0.0001_cos1_pr1_g0.995', 'antmaze-large': f'{B}_ema0.0001_cos1_pr1'}
POOL99 = {'cube-single': 'pool_l0.01', 'scene': 'pool_l0.01', 'puzzle-3x3': 'pool_l0.01_ax0.3_aln1',
          'antmaze-large': 'pool_l0.1_ax0.3'}
POOL995 = {'cube-single': 'pool_l0.01_g0.995', 'scene': 'pool_l0.01_g0.995', 'puzzle-3x3': 'pool_l0.01_ax0.3_aln1_g0.995'}


def cell(root, config, envdir, arm, seeds, ema=True):
    rs = runs(root, config, envdir, arm, seeds)
    return dict(online=scores(rs), ema=scores(rs, 'eval_ema.csv') if ema else {})


def fmt(c):
    v = list(c['online'].values())
    if not v:
        return '   n/a      '
    s = f'{np.mean(v):5.1f}+-{np.std(v, ddof=1):4.1f}' if len(v) > 1 else f'{np.mean(v):5.1f}      '
    e = [x for x in c['ema'].values() if x is not None]
    return s + (f' / {np.mean(e):5.1f}' if e else '')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', default=os.environ.get('RUNS', os.path.join(HERE, '..', 'runs')))
    p.add_argument('--out', default=os.path.join(HERE, '..', 'results'))
    a = p.parse_args()
    R = a.runs
    rows = {
        'tuning seeds (0-1)': {e: cell(R, 'mmc_S', d, S_ARM[e], [0, 1]) for e, d in DEFAULT.items()},
        'cosine lr, no re-centring (2-4)': {e: cell(R, COS_CFG[e], d, COS_ARM[e], [2, 3, 4]) for e, d in DEFAULT.items()},
        'same, BC-flow proposal (2-4)': {e: cell(R, 'mmc_S_bcflow_proposal', d, FLOW_ARM[e], [2, 3, 4])
                                         for e, d in DEFAULT.items()},
        'Persistent MMC, matched gamma (2-4; antmaze 0-4)': dict(
            **{e: cell(R, 'persistent_mmc', DEFAULT[e], arm, [2, 3, 4], ema=False) for e, arm in POOL995.items()},
            **{'antmaze-large': cell(R, 'persistent_mmc', 'antmaze-large', POOL99['antmaze-large'], [0, 1, 2, 3, 4],
                                     ema=False)}),
        'Persistent MMC, gamma 0.99 (0-4)': {e: cell(R, 'persistent_mmc', d, POOL99[e], [0, 1, 2, 3, 4], ema=False)
                                             for e, d in DEFAULT.items()},
    }
    print(f'{"tab:rl-default row":50s} ' + ' '.join(f'{e:20s}' for e in DEFAULT) + ' mean')
    for name, r in rows.items():
        means = [np.mean(list(c['online'].values())) if c['online'] else np.nan for c in r.values()]
        emas = [np.mean([x for x in c['ema'].values() if x is not None]) if c['ema'] else np.nan for c in r.values()]
        tail = f'{np.mean(means):5.1f}' + (f' / {np.mean(emas):5.1f}' if not np.isnan(emas).all() else '')
        print(f'{name:50s} ' + ' '.join(f'{fmt(c):20s}' for c in r.values()) + ' ' + tail)
    am = cell(R, 'persistent_mmc', 'antmaze-large', POOL99['antmaze-large'], [2, 3, 4], ema=False)
    print(f'  (Persistent MMC, antmaze, seeds 2-4 only: {fmt(am)})')

    recentre = {
        'scene task 3, tuning seeds, cosine lr, no re-centring': cell(R, 'mmc_S_cosine_no_recentring', 'scene-task3',
                                                                      COS_ARM['scene'], [0, 1]),
        'scene task 3, tuning seeds, cosine lr, re-centred': cell(R, 'mmc_S_recentring_cosine', 'scene-task3',
                                                                  f'{B}_sp4_ct1_ema0.0001_cos1_pr1_g0.995', [0, 1]),
        'scene task 2, seeds 2-4, cosine lr, no re-centring': cell(R, 'mmc_S_cosine_no_recentring', 'scene',
                                                                   COS_ARM['scene'], [2, 3, 4]),
        'scene task 2, seeds 2-4, setting-S recipe': cell(R, 'mmc_S', 'scene', S_ARM['scene'], [2, 3, 4]),
        'scene task 3, seeds 2-4, cosine lr, no re-centring': cell(R, 'mmc_S_cosine_no_recentring', 'scene-task3',
                                                                   COS_ARM['scene'], [2, 3, 4]),
        'scene task 3, seeds 2-4, setting-S recipe': cell(R, 'mmc_S', 'scene-task3', S_ARM['scene'], [2, 3, 4]),
    }
    print('App. "Re-centered proposal":')
    for k, c in recentre.items():
        print(f'  {k:55s} {fmt(c)}')
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(note=__doc__, rows=rows, recentring=recentre),
              open(os.path.join(a.out, 'mmc_ablations.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
