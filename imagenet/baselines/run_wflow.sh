#!/bin/bash
# usage: bash run_wflow.sh <B|L> <gpu> <cfg>        cfg = 1.19 for B, 1.14 for L (the guidance scales of the release)
# Released W-Flow latent generator (latent_sota_{B,L}_ot, step 200000, EMA) decoded with sd-vae-ft-mse -> 3 x 50k
# class-balanced uint8 samples (seeds 1-3) -> Priming's official FID / FDr5 + native IS / precision / recall.
# Used in tab:imagenet: FDr5, precision and recall of the W-Flow rows, from sampling seed 1 (B: 13.59 / .793 / .621;
# L: 12.30 / .794 / .633). (In the research run, B seed 3 was not generated after a GPU failure; B was scored on
# seeds 1-2 only.)
# Run from imagenet/baselines/ after setup_baselines.sh and ../setup.sh.
set -euo pipefail
S=$1; G=$2; CFG=$3
cd "$(dirname "${BASH_SOURCE[0]}")"
BASE=$PWD
PRIMING_ROOT=${PRIMING_ROOT:-$BASE/../Priming}
PRIMING_PYTHON=${PRIMING_PYTHON:-python}          # the python of Priming's conda env "priming"
export SDVAE_HF_PATH=$BASE/sdvae_ft_mse
OUT=$BASE/scores/wflow_$S; mkdir -p $OUT samples
for seed in 1 2 3; do
  f=$BASE/samples/wflow_${S}_seed$seed.npy
  [ -f $f ] || WFLOW_ROOT=$BASE/W-Flow WFLOW_HF_ROOT=$BASE/wflow_hf CUDA_VISIBLE_DEVICES=$G wvenv/bin/python gen_wflow.py \
      --name latent_sota_${S}_ot --step 00200000 --config configs/gen/latent_sota_${S}_ot_8node.yaml --cfg-scale $CFG \
      --seed $seed --out $f >> $OUT/gen_seed$seed.log 2>&1
  cp $f.json $OUT/
done
for seed in 1 2 3; do
  (cd $PRIMING_ROOT && PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G $PRIMING_PYTHON eval_samples.py \
      --samples $BASE/samples/wflow_${S}_seed$seed.npy --seed $seed --output-dir $OUT >> $OUT/eval_seed$seed.log 2>&1)
  tail -1 $OUT/eval_seed$seed.log
done
