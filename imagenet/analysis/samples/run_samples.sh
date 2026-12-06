#!/bin/bash
# Sample figures, CPU only (FP32; the research tiles were made on CPU while training ran on the GPUs).
#   Fig. 1 (right): l160_mmc_m4 (EMA, white noise), 16 classes x 36 seeded tiles (batch 6), then the 4 x 4 grid.
#   Appendix fig:samples-a/b: l160_mmc_m8_shaped_lean (EMA, shaped noise), 12 classes x 20 seeded tiles (batch 5).
# Tiles regenerate from their seed alone (seed = 1000 * class + tile); batching can move pixels by about one level.
#   bash analysis/samples/run_samples.sh [out_dir]
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PRIMING_ROOT=${PRIMING_ROOT:-$HERE/../../Priming}
export PYTHONNOUSERSITE=1
OUT=${1:-$HERE/../../figures}
RUNS=$PRIMING_ROOT/outputs/posttrain
STATS=${SHAPING_STATS:-$PRIMING_ROOT/data/shaping/shaping_s08.npz}
GEN="python $HERE/gen_class_candidates.py --priming-root $PRIMING_ROOT --model priming_l_160 --weights ema --device cpu --threads 16"

CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 nice -n 19 $GEN \
  --checkpoint $RUNS/l160_mmc_m4/checkpoints/step_025000.pth \
  --classes 555,992,108,277,207,950,288,984,94,483,47,649,980,985,319,107 --n 36 --batch 6 --out $OUT/fig1_candidates
python "$HERE/make_fig1_grid.py" --tiles $OUT/fig1_candidates/tiles --out $OUT/imagenet_samples_mmgc.png

CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 nice -n 19 $GEN \
  --checkpoint $RUNS/l160_mmc_m8_shaped_lean/checkpoints/step_025000.pth --shaping-stats $STATS \
  --classes 292,323,483,108,812,817,832,945,970,971,980,985 --n 20 --cols 10 --batch 5 --out $OUT/appendix_candidates
python "$HERE/make_appendix_samples.py" --tiles $OUT/appendix_candidates/tiles --out $OUT/samples
