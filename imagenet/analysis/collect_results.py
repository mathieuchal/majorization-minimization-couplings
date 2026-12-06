"""Collect the evaluations of the ImageNet runs from their output directories into the two JSON files read by the
table and figure scripts (local version of the research fetch script, which read the same files over ssh).

  results/intraining_eval.json   per run, per weights ('online', '0.999' = EMA), per update: the in-training evaluation
                                 Priming's posttrain.py writes every 1,250 updates (one seed of 50k images, BF16 path):
                                 FID(ADM), FDr5 = mean Frechet-distance ratio over the five non-ConvNeXt encoders,
                                 per-encoder ratios, IS, precision, recall
  results/official_eval.json     per run, per sampling seed: the official eval.py results of the final EMA checkpoint
                                 (3 seeds x 50k, 4 ranks, batch 32): FID (JiT reference), FDr5 and its components

    python analysis/collect_results.py --priming-root Priming [--runs b160_mmc_m4 l160_mmc_m8 ...]

Run directories are <priming-root>/outputs/posttrain/<run> and <priming-root>/outputs/eval/<run> (as written by
scripts/train_eval.sh). Existing entries of the JSON files for other runs are kept.
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, '..', 'results')
RUNS = ['b160_priming160_sinkhorn', 'b160_mmc_m4', 'b160_mmc_m4_regions', 'b160_mmc_m4_shaped', 'b160_mmc_m4_joint',
        'b160_sinkhorn_pairing_lambda1-3', 'b160_sinkhorn_pairing_lambda0.03',
        'l160_priming160_sinkhorn', 'l160_mmc_m2', 'l160_mmc_m4', 'l160_mmc_m8', 'l160_mmc_m8_shaped',
        'l160_mmc_m8_shaped_lean']


def intraining(root, run):
    rows = {}
    for p in sorted(glob.glob(os.path.join(root, 'outputs/posttrain', run, 'evaluation', 'step_*.json'))):
        d = json.load(open(p))
        step = d['identity']['step']
        for r in d['rows']:
            fdr = r['fdr']
            rows.setdefault(r['ema_label'], {})[str(step)] = dict(
                fid=r['fd']['FID(ADM)'], fdr5=sum(v for k, v in fdr.items() if k != 'convnext') / 5,
                fdr=fdr, IS=r['is'], precision=r['precision'], recall=r['recall'])
    return rows


def official(root, run):
    seeds = {}
    for p in sorted(glob.glob(os.path.join(root, 'outputs/eval', run, 'priming_*_160', 'n50000_seed*', 'results.json'))):
        r = json.load(open(p))
        seeds[str(r['seed'])] = dict(fid=r['fid'], fdr5=r['fdr5'], fdr=r['fdr_components'])
    return seeds


def update(path, new):
    data = json.load(open(path)) if os.path.exists(path) else {}
    data.update({k: v for k, v in new.items() if v})
    with open(path, 'w') as f:
        json.dump(data, f, indent=1)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--priming-root', default=os.environ.get('PRIMING_ROOT', os.path.join(HERE, '..', 'Priming')))
    ap.add_argument('--runs', nargs='+', default=RUNS)
    ap.add_argument('--results', default=RESULTS)
    a = ap.parse_args()
    ev = update(os.path.join(a.results, 'intraining_eval.json'), {r: intraining(a.priming_root, r) for r in a.runs})
    off = update(os.path.join(a.results, 'official_eval.json'), {r: official(a.priming_root, r) for r in a.runs})
    for name, seeds in off.items():
        fid = [v['fid'] for v in seeds.values()]
        fdr5 = [v['fdr5'] for v in seeds.values()]
        print(f"{name:36s} seeds {sorted(seeds)} FID {sum(fid) / max(len(fid), 1):.4f} "
              f"FDr5 {sum(fdr5) / max(len(fdr5), 1):.4f}")
    for run, rows in ev.items():
        steps = sorted(int(s) for s in rows.get('0.999', {}))
        print(f"{run:36s} {len(steps)} in-training evals, last update {steps[-1] if steps else None}")


if __name__ == '__main__':
    main()
