#!/usr/bin/env bash
# Long windows, ReFlow from the same-seed OT-CFM teacher of configs/long/otcfm.sh.
# Paper: tab:ts-long (raw samples, ada95 set -1, seeds 0-2 where available; see README "Evaluation-noise overlap");
# the 4-step Context-FID comparison of the "Long windows" paragraph (Euler set 4). Training budget = the dataset's
# Diffusion-TS budget (ts_mm.py --steps 0): 18k steps for ETTh, 25k for Energy. Same network as for L = 24.
# Research run id: long/<data>_L<L>/reflow.
# Usage: bash configs/long/reflow.sh <data> <L> <seed>      data: etth|energy, L: 64|128|256
# Output: $RUNS/long/<data>_L<L>/reflow_s<seed>/, snapped Energy in $RUNS/q_long/energy_L<L>/reflow_s<seed>/
set -euo pipefail
D=$1; L=$2; S=$3
source "$(dirname "$0")/../../scripts/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=$RUNS/long/${D}_L$L/reflow_s$S
ARGS=(--data "$D" --L "$L" --seed "$S" --method reflow --teacher "$RUNS/long/${D}_L$L/otcfm_s$S")
wait_for "$RUNS/long/${D}_L$L/otcfm_s$S/model.pt"
train "$OUT" "${ARGS[@]}" --nfe 1,2,4
ada95 "$OUT" -1 0 "${ARGS[@]}"
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
for k in 1 2 4 -1 -3; do
  evalset "$OUT/fake_nfe$k.npy" "$D" "$L" disc,cfid,corr
done
if [ "$D" = energy ]; then
  for k in 100 -1 -3; do
    [ -f "$OUT/fake_nfe$k.npy" ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_long/energy_L$L/reflow_s$S" energy "$L" disc,cfid,corr
  done
fi
exit 0
