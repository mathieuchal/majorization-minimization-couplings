"""Numbers of the ImageNet appendix (app:imagenet, app:imagenet-wflow) that come from the training logs
(outputs/posttrain/<run>/training.jsonl, one line every 10 updates) and in-training evaluations of the runs:

  Sinkhorn baseline (b160_priming160_sinkhorn), updates 20k-25k ("late in training"), means of Priming's own logged
  metrics: effective targets e^H of a row of the cross plan P (mixture; eps = 1e-3; eps = 1e-2) and of the self plan Q.
      paper (b): "a row of P spreads over e^H ~ 5.4 of the 128 targets ... 2.9 at eps=1e-3 and 19 at 1e-2 ... a row of Q
      spreads over 3.0 of the 64 repulsion samples"
  Attraction ablation, lambda = 0.03 (b160_sinkhorn_pairing_lambda0.03): matched pair cost and Sinkhorn discrepancy
  (loss_ot) over the last 2,500 updates.  paper: "matched cost plateaus at ~0.30 while the Sinkhorn discrepancy decays
  to 0.006"
  Attraction ablation, lambda = 1/3 vs Sinkhorn rerun, online weights at 3,750 updates (in-training evaluation):
      paper: "precision rises from .79 to .86 and recall drops from .58 to .47 within 3.75k updates"
  Per-feature MMC m = 4 (b160_mmc_m4): matched attraction and repulsion (loss_attract / loss_repel) over updates
  21,500-22,900; round-start matching: cost before / after (random vs matched assignment) and wall time per round.
      paper: "matched attraction is 0.270 and the repulsion 0.259 ... ratio (96%)", "matching lowers the cost by 27%",
      "a round ... in 9 minutes", "~38 h"

    python analysis/training_log_numbers.py [--posttrain-dir Priming/outputs/posttrain] [--out results/training_log_numbers.json]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(root, run):
    with open(os.path.join(root, run, 'training.jsonl')) as f:
        return [json.loads(line) for line in f]


def window(rows, lo, hi, key):
    vals = [r['metrics'][key] for r in rows if lo <= r['step'] <= hi and key in r['metrics']]
    return float(np.mean(vals))


def evaluation(root, run, step, weights):
    d = json.load(open(os.path.join(root, run, 'evaluation', f'step_{step:06d}.json')))
    (row,) = [r for r in d['rows'] if r['ema_label'] == weights]
    return dict(fid=row['fd']['FID(ADM)'], IS=row['is'], precision=row['precision'], recall=row['recall'])


def main():
    ap = argparse.ArgumentParser()
    root0 = os.path.join(os.environ.get('PRIMING_ROOT', os.path.join(HERE, '..', 'Priming')), 'outputs', 'posttrain')
    ap.add_argument('--posttrain-dir', default=root0)
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results', 'training_log_numbers.json'))
    a = ap.parse_args()
    root, out = a.posttrain_dir, {}

    ot = load(root, 'b160_priming160_sinkhorn')
    out['sinkhorn_plan_spread_20k_25k'] = {k: window(ot, 20000, 25000, k) for k in (
        'effective_targets_mean', 'scale0_effective_targets_mean', 'scale1_effective_targets_mean',
        'self_effective_targets_mean', 'loss_cross', 'loss_self', 'loss_ot')}

    w3 = load(root, 'b160_sinkhorn_pairing_lambda0.03')
    out['lambda0.03_last2500'] = {k: window(w3, 22500, 25000, k) for k in ('loss_pair', 'loss_ot')}

    out['lambda1-3_vs_sinkhorn_online_3750'] = {
        'lambda1-3': evaluation(root, 'b160_sinkhorn_pairing_lambda1-3', 3750, 'online'),
        'sinkhorn': evaluation(root, 'b160_priming160_sinkhorn', 3750, 'online')}

    fw = load(root, 'b160_mmc_m4')
    att, rep = window(fw, 21500, 22900, 'loss_attract'), window(fw, 21500, 22900, 'loss_repel')
    before, after = window(fw, 1, 25000, 'coupling/cost_before'), window(fw, 1, 25000, 'coupling/cost_after')
    out['mmc_m4'] = dict(attract_21500_22900=att, repel_21500_22900=rep, repel_over_attract=rep / att,
                         round_cost_before=before, round_cost_after=after, round_cost_reduction=1 - after / before,
                         round_seconds=window(fw, 1, 25000, 'coupling/time'),
                         training_hours=fw[-1]['seconds'] / 3600, seconds_per_update=fw[-1]['seconds'] / fw[-1]['step'])

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
