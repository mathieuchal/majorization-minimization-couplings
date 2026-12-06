#!/bin/bash
# fig:floor (a, b) and tab:floor, column "d, trained generator" (app:floor, Setup): one-step generators trained for 10k
# steps (Adam 1e-3, 256 matched pairs per step) on fresh exact plans of n noise vectors x n images per class, then the
# floor estimate on the final model (640 probes, 64 redrawn blocks). Grid of the paper:
#   MNIST, SVHN, CelebA 32x32, ImageNet 32x32   n = 4, 8, ..., 2048, seed 0
#   CIFAR-10                                    n = 4, 8, ..., 1024, seed 0; seeds 1 and 2 at n = 256, 512, 1024
# One GPU per run (the paper's runs used one H100 each, several runs per GPU); the runs are independent, so the loop
# below can be split over GPUs (GPU=<id>). FLOOR_THREADS only sets the number of threads solving the class plans
# (identical plans for any value; 10 was used for MNIST and SVHN at n = 2048).
# Outputs: variance_floor/results_floorscale/{dataset}_n{n}_s{seed}.json and the final weights {..}_model.pt, which
# tab_floor_pool_estimates.sh re-uses.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
GPU=${GPU:-0}
mkdir -p logs_floorscale
run() {   # dataset n seed
  local th=8; { [ $2 = 2048 ] && { [ $1 = mnist ] || [ $1 = svhn ]; }; } && th=10
  CUDA_VISIBLE_DEVICES=$GPU FLOOR_THREADS=$th python exp_floor_scaling.py --dataset $1 --n $2 --seed $3 \
    > logs_floorscale/$1_n$2_s$3.log 2>&1
}
for d in mnist svhn celeba32 imagenet32; do
  for n in 4 8 16 32 64 128 256 512 1024 2048; do run $d $n 0; done
done
for n in 4 8 16 32 64 128 256 512 1024; do run cifar10 $n 0; done
for s in 1 2; do for n in 256 512 1024; do run cifar10 $n $s; done; done
