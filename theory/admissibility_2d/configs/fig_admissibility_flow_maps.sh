#!/bin/bash
# fig:admissibility, right column (flow maps) and the flow-map values of app:admissibility: ReFlow (G = 0) and the MMC
# flow map (each rectified coupling re-projected onto Pi(mu_0, mu_1) by a Hungarian assignment to fresh data), 5 rounds
# of 1200 flow-matching steps, batches of 256, 3 targets x seeds 0-4. CPU only (about an hour or more in total).
# The script also trains its own 3000-step one-step arms, which the paper does not use (see the 6k runs).
# Output: admissibility_2d/results/marginal_admissibility_v2.json.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/..
python exp_marginal_admissibility_v2.py
