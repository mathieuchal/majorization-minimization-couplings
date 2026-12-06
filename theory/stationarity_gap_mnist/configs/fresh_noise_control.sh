#!/bin/bash
# app:mnist-floor, "Fresh-noise control" (and Sec. 3.4, "Measuring the gap"): the n_z = 4, P = 60k setting of
# fig_gap_pool.sh without a persistent bank: the 4 P noise vectors are re-drawn at every epoch (--bank-fresh). The
# decrease is measured on the previous epoch's noise vectors before they are discarded; the new ones receive an exact
# capacity-4 plan on blocks of 256 images. Seeds 0, 1. (The paper's runs used one RTX A6000 each, ~8 h.)
# Outputs: stationarity_gap_mnist/results_mnist_adm/bank4_ep100_fresh_P60000_w128_s{seed}.json.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=${GPU:-0}
mkdir -p logs
steps=$(( 100 * (4 * 60000 / 256) + 1 ))
for s in 0 1; do
  python exp_celeba_admissibility.py --data mnist --arm bank4 --seed $s --width 128 --steps $steps --eval-every 250 \
    --ema-warmup --bank-pool 60000 --bank-epoch --bank-fresh --tag _ep100_fresh_P60000_w128 \
    > logs/bank4_ep100_fresh_P60000_w128_s$s.log 2>&1
done
