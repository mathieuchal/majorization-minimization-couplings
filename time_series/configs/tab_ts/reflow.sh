#!/usr/bin/env bash
# ReFlow (1-rectified flow): initialised from the same-seed OT-CFM teacher and trained on max(4N, 40k) pairs (noise,
# teacher endpoint with 100 Euler steps; ts_mm.py defaults --n_pairs 0 --teacher_nfe 100).
# Paper: tab:ts and tab:ts-corr "ReFlow" (5 seeds, draws -3/-4, Energy snapped); tab:ts-few "ReFlow" (Euler 4 and 1,
# seeds 0-2); tab:ts-snap "ReFlow" (set -1, seeds 0-2).
# Usage: bash configs/tab_ts/reflow.sh <data> <seed>      (waits for configs/tab_ts/otcfm.sh <data> <seed>)
# Output: $RUNS/p1/<data>/reflow_s<seed>/, snapped Energy in $RUNS/q_p1/energy/reflow_s<seed>/
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p1/$D/reflow_s$S
TEACHER=$RUNS/p1/$D/otcfm_s$S
ARGS=(--data "$D" --seed "$S" --method reflow --teacher "$TEACHER")
wait_for "$TEACHER/model.pt"
train "$OUT" "${ARGS[@]}" --nfe 1,2,4
ada95 "$OUT" -1 0 "${ARGS[@]}"
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
ada95 "$OUT" -4 2000003 "${ARGS[@]}"
for k in 1 2 4; do evalset "$OUT/fake_nfe$k.npy" "$D" 24 disc,cfid; done
for k in -1 -3 -4; do
  evalset "$OUT/fake_nfe$k.npy" "$D" 24 disc,cfid,corr
  [ "$D" = energy ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_p1/energy/reflow_s$S" energy 24 disc,cfid,corr
done
exit 0
