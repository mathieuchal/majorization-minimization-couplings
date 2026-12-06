#!/bin/bash
# fig:admissibility, middle column, "W-Flow, Sinkhorn field" and "Drifting, MMD field" (soft G), scored on the raw
# weights (ema_decay=None); all other settings as fig_admissibility_one_step_attraction.sh. 3 targets x 2 methods x
# seeds 0-4; the paper's runs used one GPU (RTX A6000) per process, 3-11 min each (--device cpu also works).
# Output: admissibility_2d/results/marginal_admissibility_raw.json.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/.. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DEV=${DEVICE:-cuda}
for t in checkerboard 8gaussians moons; do
  for m in drifting_w2 drifting_mmd; do
    for s in 0 1 2 3 4; do python exp_marginal_admissibility_raw.py --target $t --method $m --seed $s --device $DEV; done
  done
done
python exp_marginal_admissibility_raw.py --merge
