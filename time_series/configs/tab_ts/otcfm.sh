#!/usr/bin/env bash
# OT-CFM (flow matching on mini-batch OT pairs: Hungarian on each batch of 256 noise vectors and 256 windows).
# Paper: tab:ts and tab:ts-corr (5 seeds 0-4, mean of draws -3/-4, Energy snapped); tab:ts-few "OT-CFM" (Euler 4 and
# 1, seeds 0-2); tab:ts-snap "OT-CFM" (set -1, seeds 0-2); teacher of ReFlow and distillation.
# Usage: bash configs/tab_ts/otcfm.sh <data> <seed>      data: sines|stocks|etth|mujoco|energy|fmri
# Output: $RUNS/p1/<data>/otcfm_s<seed>/ (research run id), snapped Energy in $RUNS/q_p1/energy/otcfm_s<seed>/
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p1/$D/otcfm_s$S
ARGS=(--data "$D" --seed "$S" --method otcfm)
train "$OUT" "${ARGS[@]}" --nfe 1,2,4,8,100
ada95 "$OUT" -1 0 "${ARGS[@]}"
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
ada95 "$OUT" -4 2000003 "${ARGS[@]}"
for k in 1 2 4 8; do evalset "$OUT/fake_nfe$k.npy" "$D" 24 disc,cfid; done
for k in 100 -1 -3 -4; do
  evalset "$OUT/fake_nfe$k.npy" "$D" 24 disc,cfid,corr
  [ "$D" = energy ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_p1/energy/otcfm_s$S" energy 24 disc,cfid,corr
done
exit 0
