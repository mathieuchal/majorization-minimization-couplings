#!/usr/bin/env bash
# Long windows, OT-CFM (also the ReFlow teacher).
# Paper: tab:ts-long (raw samples, ada95 set -1, seeds 0-2 where available; see README "Evaluation-noise overlap");
# the 4-step Context-FID comparison of the "Long windows" paragraph (Euler set 4). Training budget = the dataset's
# Diffusion-TS budget (ts_mm.py --steps 0): 18k steps for ETTh, 25k for Energy. Same network as for L = 24.
# Research run id: long/<data>_L<L>/otcfm.
# Usage: bash configs/long/otcfm.sh <data> <L> <seed>      data: etth|energy, L: 64|128|256
# Output: $RUNS/long/<data>_L<L>/otcfm_s<seed>/, snapped Energy in $RUNS/q_long/energy_L<L>/otcfm_s<seed>/
set -euo pipefail
D=$1; L=$2; S=$3
source "$(dirname "$0")/../../scripts/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=$RUNS/long/${D}_L$L/otcfm_s$S
ARGS=(--data "$D" --L "$L" --seed "$S" --method otcfm)
train "$OUT" "${ARGS[@]}" --nfe 1,2,4,8,100
ada95 "$OUT" -1 0 "${ARGS[@]}"
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
for k in 1 2 4 8 100 -1 -3; do
  evalset "$OUT/fake_nfe$k.npy" "$D" "$L" disc,cfid,corr
done
if [ "$D" = energy ]; then
  for k in 100 -1 -3; do
    [ -f "$OUT/fake_nfe$k.npy" ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_long/energy_L$L/otcfm_s$S" energy "$L" disc,cfid,corr
  done
fi
exit 0
