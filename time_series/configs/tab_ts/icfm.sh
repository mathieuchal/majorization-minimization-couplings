#!/usr/bin/env bash
# I-CFM (flow matching on independent noise/window pairs).
# Paper: tab:ts-corr "I-CFM" (5 seeds 0-4, mean of draws -3/-4, Energy snapped); tab:ts-snap "I-CFM" (set -1, seeds
# 0-2); the raw-Energy seed failures quoted under "Discrete channels of Energy" (set -1, seeds 0-2).
# Usage: bash configs/tab_ts/icfm.sh <data> <seed>
# Output: $RUNS/p1/<data>/icfm_s<seed>/, snapped Energy in $RUNS/q_p1/energy/icfm_s<seed>/
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p1/$D/icfm_s$S
ARGS=(--data "$D" --seed "$S" --method icfm)
train "$OUT" "${ARGS[@]}" --nfe 1,4,100
ada95 "$OUT" -1 0 "${ARGS[@]}"
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
ada95 "$OUT" -4 2000003 "${ARGS[@]}"
for k in 1 4; do evalset "$OUT/fake_nfe$k.npy" "$D" 24 disc,cfid; done
for k in 100 -1 -3 -4; do
  evalset "$OUT/fake_nfe$k.npy" "$D" 24 disc,cfid,corr
  [ "$D" = energy ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_p1/energy/icfm_s$S" energy 24 disc,cfid,corr
done
exit 0
