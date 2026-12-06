#!/bin/bash
# fig:floor (b) and tab:floor, finite-pool correction of the trained floors (app:floor): the floor of each final model of
# tab_floor_trained.sh re-estimated with blocks drawn from 1/2 (n >= 32) and 1/4 (32 <= n <= 512) of each class, for the
# class-conditional datasets (CelebA and ImageNet 32x32 need none). Run after tab_floor_trained.sh.
# Outputs: variance_floor/results_floorscale/{dataset}_n{n}_s{seed}_model_est_n{n}_P{P}_pool{f}.json.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=${GPU:-0}
mkdir -p logs_floorscale
est() {   # dataset n seed pool-fraction
  python exp_floor_scaling.py --mode estimate --dataset $1 --n $2 --seed $3 --pool-frac $4 \
    --model results_floorscale/$1_n$2_s$3_model.pt > logs_floorscale/$1_n$2_s$3_pool$4.log 2>&1
}
for d in mnist cifar10 svhn; do
  for n in 1024 512 256 128 64 32; do
    est $d $n 0 0.5
    [ $n -le 512 ] && est $d $n 0 0.25
  done
done
for s in 1 2; do
  for n in 256 512; do est cifar10 $n $s 0.5; est cifar10 $n $s 0.25; done
  est cifar10 1024 $s 0.5
done
