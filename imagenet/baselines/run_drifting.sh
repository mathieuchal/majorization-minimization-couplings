#!/bin/bash
# usage: bash run_drifting.sh <B|L> <gpu>
# Released Drifting pixel generator (hf://pixel_{B,L}_sota, CFG 1.0 as released) -> 3 x 50k class-balanced uint8
# samples (seeds 1-3) -> Priming's official FID / FDr5 + native IS / precision / recall (eval_samples.py).
# Used in tab:imagenet: the IS of the Drifting rows (mean over the 3 seeds: 297.6 B, 304.4 L).
# Run from imagenet/baselines/ after setup_baselines.sh and ../setup.sh.
set -euo pipefail
S=$1; G=$2
cd "$(dirname "${BASH_SOURCE[0]}")"
BASE=$PWD
PRIMING_ROOT=${PRIMING_ROOT:-$BASE/../Priming}
PRIMING_PYTHON=${PRIMING_PYTHON:-python}          # the python of Priming's conda env "priming"
OUT=$BASE/scores/pixel_$S; mkdir -p $OUT samples
for seed in 1 2 3; do
  f=$BASE/samples/pixel_${S}_seed$seed.npy
  [ -f $f ] || DRIFTING_ROOT=$BASE/drifting HF_ROOT=$BASE/hf_cache JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=$G \
      venv/bin/python gen_drifting.py --init-from hf://pixel_${S}_sota --seed $seed --out $f >> $OUT/gen_seed$seed.log 2>&1
  cp $f.json $OUT/
done
for seed in 1 2 3; do
  (cd $PRIMING_ROOT && PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G $PRIMING_PYTHON eval_samples.py \
      --samples $BASE/samples/pixel_${S}_seed$seed.npy --seed $seed --output-dir $OUT >> $OUT/eval_seed$seed.log 2>&1)
  tail -1 $OUT/eval_seed$seed.log
done
