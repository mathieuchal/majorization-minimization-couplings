#!/bin/bash
# Shaped source: class means (lowest 16 x 16 DCT band) and per-DCT-coefficient within-class colour covariances of
# Priming's pretraining inputs at s = 0.8 -> data/shaping/shaping_s08.npz (inside the Priming clone), then the
# end-to-end generator check on both pretrained checkpoints (white vs shaped noise, FID-5k / DINOv2 FD-5k).
#   1. shaping_features.py   CPU, all 1,281,167 training images (~4 GB cache)
#   2. shaping_stats.py      one GPU: class means from the cache, covariances from 50 images per class, check on B-160
#   3. shaping_stats.py --check-only --model priming_l_160   (same file is used for L-160)
# Paper runs used the file with sha256 137b660236e66c02d97a6758be15f39d4875470985ad5f27826bf81c97fcb1a1.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${PRIMING_ROOT:-$HERE/../Priming}"
export PYTHONNOUSERSITE=1
mkdir -p data/shaping outputs
CUDA_VISIBLE_DEVICES= nice -n 19 python shaping_features.py --out data/shaping --k 16 --workers ${WORKERS:-150}
CUDA_VISIBLE_DEVICES=0 nice -n 19 python shaping_stats.py --features data/shaping --stats data/shaping/shaping_s08.npz \
  --out outputs/shaping_check_b160.json
CUDA_VISIBLE_DEVICES=0 python shaping_stats.py --check-only --model priming_l_160 --stats data/shaping/shaping_s08.npz \
  --out outputs/shaping_check_l160.json
sha256sum data/shaping/shaping_s08.npz
