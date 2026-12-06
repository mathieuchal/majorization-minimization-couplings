#!/bin/bash
# Data for the variance-floor study (fig:floor, tab:floor, app:floor). Everything goes to theory/data (git-ignored);
# override with FLOOR_DATA (npz files), FLOOR_CIFAR_ROOT (torchvision CIFAR-10) and MNIST_ROOT (torchvision MNIST).
#   MNIST      torchvision, downloaded on first use by exp_floor_scaling.py (MNIST_ROOT, default theory/data/mnist)
#   CIFAR-10   torchvision (FLOOR_CIFAR_ROOT, default theory/data)
#   SVHN       torchvision (cropped digits) -> svhn_{train,test}.npz
#   CelebA     official split from the Hugging Face dataset "flwrlabs/celeba", centre crop 140 -> 32x32 bicubic
#              -> celeba32_{train,test}.npz (unconditional)
#   ImageNet   the 256x256 ImageNet-1k copy prepared for Priming (Arrow shards, see ../../imagenet/README.md), box-
#              downsampled 8x -> imagenet32_{train,test}.npz (unconditional); set IMAGENET_ARROW_DIR to its folder
set -e
cd "$(dirname "$0")/.."
DATA=${FLOOR_DATA:-$PWD/../data}
mkdir -p "$DATA"
python -c "import torchvision; torchvision.datasets.CIFAR10('${FLOOR_CIFAR_ROOT:-$DATA}', train=True, download=True); torchvision.datasets.CIFAR10('${FLOOR_CIFAR_ROOT:-$DATA}', train=False, download=True)"
python prep_floor_datasets.py                       # SVHN + CelebA 32x32
python prep_imagenet32.py                           # needs IMAGENET_ARROW_DIR (default theory/data/imagenet-latents-images)
