#!/bin/bash
# fig:gap-pool and the slopes of app:mnist-floor: unconditional MNIST (60k training digits, pixels in [-1, 1]), one-step
# generator FlatNet (128 channels x 8 residual blocks at full resolution, z in R^128), Adam 1e-3 constant, EMA with
# warm-up. A pool of P training images owns n_z noise vectors each (noise bank of n_z P atoms drawn once); every epoch
# the capacity-n_z assignment is re-solved exactly on reshuffled blocks of 256 images and its decrease logged
# (hist["gap"]), then every atom is used once in shuffled batches of 256. 100 epochs = 100 re-solves:
# steps = 100 * floor(n_z P / 256) + 1. Two seeds (0, 1) per setting.
#   n_z = 4:  P = 2k, 5k, 10k, 15k, 20k, 30k, 40k, 50k, 60k      (evaluation every 250 steps)
#   n_z = 8:  P = 30k, 60k                                        (evaluation every 500 / 1000 steps)
#   n_z = 16: P = 60k, block plans by network simplex (POT)        (evaluation every 2000 steps)
# One GPU per run (the paper's runs used H100s, several runs per GPU; the longest, n_z = 16, takes ~5 h).
# Outputs: stationarity_gap_mnist/results_mnist_adm/bank{n_z}_ep100_..._s{seed}.json (+ EMA weights and samples).
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=${GPU:-0}
mkdir -p logs
common="--data mnist --width 128 --ema-warmup --bank-epoch"
for s in 0 1; do
  for P in 2000 5000 10000 15000 20000 30000 40000 50000 60000; do
    steps=$(( 100 * (4 * P / 256) + 1 ))
    python exp_celeba_admissibility.py --arm bank4 --seed $s $common --steps $steps --eval-every 250 --bank-pool $P \
      --tag _ep100_P${P}_w128 > logs/bank4_ep100_P${P}_w128_s$s.log 2>&1
  done
  for P in 30000 60000; do
    steps=$(( 100 * (8 * P / 256) + 1 )); ev=$(( (steps / 200 / 250 + 1) * 250 ))
    python exp_celeba_admissibility.py --arm bank8 --seed $s $common --steps $steps --eval-every $ev --bank-pool $P \
      --tag _ep100_K8_P${P}_w128 > logs/bank8_ep100_K8_P${P}_w128_s$s.log 2>&1
  done
  python exp_celeba_admissibility.py --arm bank16 --seed $s $common --steps 375001 --eval-every 2000 --bank-pool 60000 \
    --bank-emd --tag _ep100_K16_P60000_w128 > logs/bank16_ep100_K16_P60000_w128_s$s.log 2>&1
done
