#!/bin/bash
# tab:imagenet-toy and the paragraph "Gaussian check of prop:debias" (app:imagenet): expected scale gradient
# E d L / d s of x = s z, z, y ~ N(0, I_16), at s = 1 and s = 0.7, for the attraction alone, the debiased loss, the
# debiased loss with repulsion on blocks of 64, the product coupling and the Sinkhorn baseline (blocks (2)-(3) of the
# output), and the attraction bias vs block size (block (4)). CPU, ~1.5 min, seed 0.
set -e
cd "$(dirname "$0")/.."
python check_gaussian_scale_gradient.py
