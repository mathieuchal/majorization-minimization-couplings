"""Rows of Table tab:imagenet (and the official numbers quoted in the ImageNet text) from the result files.

  MMC and Priming-160 rows   FID, FDr5: official evaluator, mean (and std for the Priming-160 reruns) over sampling
                             seeds 1, 2, 3 (results/official_eval.json, from scripts/train_eval.sh + collect_results.py).
                             IS, precision, recall: in-training evaluation of the EMA weights at update 25,000
                             (results/intraining_eval.json; one seed of 50k images). This is what the table reports,
                             although its caption attributes all five columns to the official evaluator.
  Drifting rows              IS: our scoring (mean of 3 seeds, baselines/). FID, FDr5, precision, recall: Park et al.
  W-Flow rows                FID, IS: Han et al. FDr5, precision, recall: our scoring of sampling seed 1.
  The script also prints our full scoring of the baselines (all seeds) for comparison.

    python analysis/make_table_imagenet.py            # LaTeX rows + a plain summary
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')

B_ROWS = [('Priming-160-B', 'b160_priming160_sinkhorn', True),
          (r'\textbf{MMC}, $m{=}4$', 'b160_mmc_m4', False),
          (r'\textbf{MMC}, $m{=}4$, $4{\times}4$ regions', 'b160_mmc_m4_regions', False),
          (r'\textbf{MMC}, $m{=}4$, shaped source', 'b160_mmc_m4_shaped', False)]
L_ROWS = [('Priming-160-L', 'l160_priming160_sinkhorn', True),
          (r'\textbf{MMC}, $m{=}2$', 'l160_mmc_m2', False),
          (r'\textbf{MMC}, $m{=}4$', 'l160_mmc_m4', False),
          (r'\textbf{MMC}, $m{=}8$', 'l160_mmc_m8', False),
          (r'\textbf{MMC}, $m{=}8$, shaped source', 'l160_mmc_m8_shaped', False)]
# Runs quoted in the text but not rows of the table
EXTRA = ['b160_sinkhorn_pairing_lambda0.03', 'b160_mmc_m4_joint', 'l160_mmc_m8_shaped_lean']


def ms(values):
    return st.mean(values), (st.stdev(values) if len(values) > 1 else float('nan'))


def model_row(label, run, off, ev, with_std):
    seeds = off[run]
    fid, fid_sd = ms([v['fid'] for v in seeds.values()])
    fdr, fdr_sd = ms([v['fdr5'] for v in seeds.values()])
    e = ev[run]['0.999']['25000']
    f = (f'${fid:.2f}{{\\pm}}.{round(fid_sd * 100):02d}$ & ${fdr:.2f}{{\\pm}}.{round(fdr_sd * 100):02d}$' if with_std
         else f'${fid:.2f}$ & ${fdr:.2f}$')
    tex = f"{label} & {f} & ${e['IS']:.1f}$ & ${e['precision']:.3f}$ & ${e['recall']:.3f}$\\\\".replace('$0.', '$.')
    return tex, (run, sorted(seeds), fid, fid_sd, fdr, fdr_sd, e)


def main():
    off = json.load(open(os.path.join(RES, 'official_eval.json')))
    ev = json.load(open(os.path.join(RES, 'intraining_eval.json')))
    base = json.load(open(os.path.join(RES, 'baselines_scores.json')))
    pub = base['_published']

    def drifting(scale):
        p, ours = pub[f'drifting_{scale}'], base[f'drifting_{scale}']
        is_ = st.mean(v['IS'] for v in ours.values())
        return (f"Drifting-{scale} (MMD) & ${p['fid']:.2f}$ & ${p['fdr5']:.2f}$ & ${is_:.1f}$ & ${p['precision']:.3f}$ & "
                f"${p['recall']:.3f}$\\\\").replace('$0.', '$.')

    def wflow(scale):
        p, s1 = pub[f'wflow_{scale}'], base[f'wflow_{scale}']['1']
        return (f"W-Flow-{scale} (Sinkhorn) & ${p['fid']:.2f}$ & ${s1['fdr5']:.2f}$ & ${p['IS']:.1f}$ & "
                f"${s1['precision']:.3f}$ & ${s1['recall']:.3f}$\\\\").replace('$0.', '$.')

    summary = []
    print('% B-scale')
    print(drifting('B')); print(wflow('B'))
    for label, run, std in B_ROWS:
        tex, s = model_row(label, run, off, ev, std); print(tex); summary.append(s)
    print('% L-scale')
    print(drifting('L')); print(wflow('L'))
    for label, run, std in L_ROWS:
        tex, s = model_row(label, run, off, ev, std); print(tex); summary.append(s)

    print('\nOfficial evaluator (3 seeds x 50k, EMA): mean +- std; in-training EMA @25k: FID(ADM) / FDr5 / IS / P / R')
    for run in [r for _, r, _ in B_ROWS + L_ROWS] + EXTRA:
        seeds = off[run]
        fid, fid_sd = ms([v['fid'] for v in seeds.values()])
        fdr, fdr_sd = ms([v['fdr5'] for v in seeds.values()])
        e = ev[run]['0.999']['25000']
        per_seed = ', '.join('%.3f' % v['fid'] for v in seeds.values())
        print(f"{run:34s} FID {fid:.4f} +- {fid_sd:.4f}  FDr5 {fdr:.3f} +- {fdr_sd:.3f}  "
              f"[seeds {per_seed}]  | in-training "
              f"{e['fid']:.3f} / {e['fdr5']:.3f} / {e['IS']:.1f} / {e['precision']:.3f} / {e['recall']:.3f}")

    print('\nOur scoring of the released baselines (official FID/FDr5, native IS/P/R; mean over the seeds listed):')
    for name in ('drifting_B', 'drifting_L', 'wflow_B', 'wflow_L'):
        seeds = base[name]
        m = {k: st.mean(v[k] for v in seeds.values()) for k in ('fid', 'fdr5', 'IS', 'precision', 'recall')}
        print(f"{name:12s} seeds {sorted(seeds)}: FID {m['fid']:.3f} FDr5 {m['fdr5']:.2f} IS {m['IS']:.1f} "
              f"P {m['precision']:.3f} R {m['recall']:.3f}")


if __name__ == '__main__':
    main()
