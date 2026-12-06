#!/bin/bash
# fig:admissibility, middle column, "MMC, attraction only" (hard Minimize step: Hungarian assignment of each output to a
# fresh data point, one gradient step per outer step), and the EMA-weight W-Flow value of app:admissibility
# ("drifting_w2"; "drifting_mmd" is run by the same script). DirectMap (3 x 128 ReLU MLP), z ~ N(0, I_2), Adam 1e-3,
# B = 256, 6000 steps, W2 on 1024 vs 1024 points every 30 steps; 3 targets x 3 methods x seeds 0-4, one CPU process each
# (a few minutes per run). Output: admissibility_2d/results/marginal_admissibility_6k.json.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/.. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for t in checkerboard 8gaussians moons; do
  for m in mm_coupling drifting_w2 drifting_mmd; do
    for s in 0 1 2 3 4; do python exp_marginal_admissibility_6k.py --target $t --method $m --seed $s; done
  done
done
python exp_marginal_admissibility_6k.py --merge
