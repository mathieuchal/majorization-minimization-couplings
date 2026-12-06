#!/bin/bash
# Regenerate every figure of the theory checks and illustrations from the saved results in theory/results (no training,
# CPU, about a minute), and print the numbers behind tab:floor, app:floor, app:mnist-floor and app:admissibility.
#   bash make_figures.sh [--checks] [out_dir]      (default out_dir: theory/figures_out)
# --checks also re-runs the two CPU checks (tab:imagenet-toy, ~1.5 min; tab:partners, minutes for the reported rows,
# then a slow Gaussian m = 64 row that is not reported).
# To plot freshly trained results instead, point FLOOR_RESULTS, GAP_RESULTS or ADM_RESULTS to the output folders of the
# experiments (variance_floor/results_floorscale, stationarity_gap_mnist/results_mnist_adm, admissibility_2d/results).
set -e
cd "$(dirname "$0")"
CHECKS=0
if [ "$1" = "--checks" ]; then CHECKS=1; shift; fi
OUT=${1:-$PWD/figures_out}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export THEORY_FIG_DIR=$OUT PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}

echo "== illustrations"
(cd illustrations
 python make_fig1_overview.py "$OUT"                         # fig:overview, left (images/fig1_overview.pdf)
 python make_fig_floor_eq.py "$OUT/fig_floor_eq.pdf"         # fig:floor-eq (Sec. 2)
 python make_fig_mm_batch.py --eq "$OUT/fig_mm_batch_eq.pdf" # fig:mm-batch (Sec. 3)
 python make_fig_repulsion.py "$OUT/fig_repulsion.pdf")      # fig:repulsion (Sec. 4)

echo "== variance floor and stationarity gap"
(cd variance_floor && python make_fig_floor_scaling.py)     # fig_floor_scaling_b, fig_floor_majorant_grid, fig_gap_pool

echo "== admissibility"
(cd admissibility_2d && python make_fig_admissibility.py)   # fig:admissibility (end of Sec. 5)

echo "== numbers: tab:floor and app:floor"
(cd variance_floor && python floor_numbers.py)
echo "== numbers: app:mnist-floor"
(cd stationarity_gap_mnist && python gap_numbers.py)
echo "== numbers: app:admissibility"
(cd admissibility_2d && python admissibility_numbers.py)

if [ $CHECKS = 1 ]; then
  echo "== tab:imagenet-toy"
  (cd debiased_step_checks && python check_gaussian_scale_gradient.py)
  echo "== tab:partners"
  (cd debiased_step_checks && python check_partners.py)
fi
echo "figures in $OUT"
