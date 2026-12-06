#!/bin/bash
# fig:floor (b) and tab:floor, column "d, data to data" (app:floor, Floor estimator and Finite-pool correction): the same
# mini-batch plans between two independent samples of the data (no generator; probe = a test image, its block = n - 1
# training images of one half of the class, targets = n images of the other half), and the finite-pool checks of these
# plans on 1/2 and 1/4 of each half (MNIST, SVHN, CIFAR-10: the pool model of the data-to-data series). Seed 0.
# The figure and table use n <= 1024 (MNIST, SVHN), 512 (CIFAR-10), 4096 (CelebA), 8192 (ImageNet): beyond, the
# finite-pool bias of the class-conditional datasets is outside the checked range (n / pool > 0.35).
# Outputs: variance_floor/results_floorscale/{dataset}_data[_pool{f}]_s0.json.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=${GPU:-0}
mkdir -p logs_floorscale
N="4 8 16 32 64 128 256 512 1024 2048"
python exp_floor_scaling.py --mode data --dataset mnist --n $N > logs_floorscale/data_mnist.log 2>&1
python exp_floor_scaling.py --mode data --dataset cifar10 --n $N > logs_floorscale/data_cifar10.log 2>&1
python exp_floor_scaling.py --mode data --dataset svhn --n $N > logs_floorscale/data_svhn.log 2>&1
python exp_floor_scaling.py --mode data --dataset celeba32 --n $N 4096 > logs_floorscale/data_celeba32.log 2>&1
python exp_floor_scaling.py --mode data --dataset imagenet32 --n $N 4096 8192 > logs_floorscale/data_imagenet32.log 2>&1
for d in mnist cifar10 svhn; do for f in 0.5 0.25; do
  python exp_floor_scaling.py --mode data --dataset $d --pool-frac $f --n 64 128 256 512 \
    > logs_floorscale/data_${d}_pool$f.log 2>&1
done; done
