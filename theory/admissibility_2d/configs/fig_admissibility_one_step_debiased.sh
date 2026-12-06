#!/bin/bash
# fig:admissibility, middle column, "MMC, debiased step" (eq. debiased with m = 1 partner per side), raw weights in the
# figure ("mmc_repulsion_m1_raw") and EMA weights in the text of app:admissibility ("mmc_repulsion_m1"); same protocol as
# the attraction-only arm. 3 targets x seeds 0-4, CPU. Note --m 1: the script's default is m = 4, which the paper does
# not report (--merge aggregates whatever m was run).
# Output: admissibility_2d/results/marginal_admissibility_repulsion.json.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/.. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for t in checkerboard 8gaussians moons; do
  for s in 0 1 2 3 4; do python exp_marginal_admissibility_repulsion.py --target $t --m 1 --seed $s; done
done
python exp_marginal_admissibility_repulsion.py --merge
