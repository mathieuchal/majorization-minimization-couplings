#!/usr/bin/env bash
# Energy, L = 128, single-seed development runs of OT-CFM (seed 0) behind the "Energy is the hard case" sentences of
# the "Long windows" paragraph of app:ts: larger networks (width up to 256, or deeper) and longer training keep
# lowering Context-FID (down to .027, snapped Euler-100: d96_100k and d256_50k) but not the discriminative score,
# which plateaus after ~50k steps; loss variants (l1 objective, the Diffusion-TS Fourier loss with weight sqrt(L)/5)
# and dropout did not help. The 25k-step d96 baseline is configs/long/otcfm.sh energy 128 0.
# Research run id: edev/energy_L128/otcfm_<variant>_s0.
# Usage: bash configs/long/energy_L128_dev.sh <variant>
#   variant: d96_50k d96_100k d128_l2 d128_l2_50k d192_50k d256_50k d128deep_50k l2ff l1ff l1ff_d128 d96_do10_50k
#            d128_do10_50k
# Output: $RUNS/edev/energy_L128/otcfm_<variant>_s0/ (raw), $RUNS/q_edev/energy_L128/otcfm_<variant>_s0/ (snapped)
set -euo pipefail
V=$1
source "$(dirname "$0")/../../scripts/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case $V in
  d96_50k)       X=(--steps 50000);;
  d96_100k)      X=(--steps 100000);;
  d128_l2)       X=(--d_model 128);;
  d128_l2_50k)   X=(--d_model 128 --steps 50000);;
  d192_50k)      X=(--d_model 192 --steps 50000);;
  d256_50k)      X=(--d_model 256 --steps 50000);;
  d128deep_50k)  X=(--d_model 128 --n_layer_enc 6 --n_layer_dec 4 --steps 50000);;
  l2ff)          X=(--ff_weight -1);;
  l1ff)          X=(--loss l1 --ff_weight -1);;
  l1ff_d128)     X=(--loss l1 --ff_weight -1 --d_model 128);;
  d96_do10_50k)  X=(--dropout 0.1 --steps 50000);;
  d128_do10_50k) X=(--d_model 128 --dropout 0.1 --steps 50000);;
  *) echo "unknown variant $V"; exit 1;;
esac
OUT=$RUNS/edev/energy_L128/otcfm_${V}_s0
Q=$RUNS/q_edev/energy_L128/otcfm_${V}_s0
ARGS=(--data energy --L 128 --seed 0 --method otcfm "${X[@]}")
case $V in l2ff|l1ff|l1ff_d128) NFE=4,100;; *) NFE=100;; esac
train "$OUT" "${ARGS[@]}" --nfe $NFE
ada95 "$OUT" -1 0 "${ARGS[@]}"
for k in 100 -1; do
  evalset "$OUT/fake_nfe$k.npy" energy 128 disc,cfid,corr
  snapeval "$OUT/fake_nfe$k.npy" "$Q" energy 128 disc,cfid,corr
done
exit 0
