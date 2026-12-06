#!/usr/bin/env bash
# Distillation: one-step regression of T(z) onto the endpoints of the same-seed OT-CFM teacher (100 Euler steps) on
# max(4N, 40k) fresh pairs (ts_mm.py defaults --n_pairs 0 --teacher_nfe 100).
# Paper: tab:ts-few, block "1 step", row "Distillation" (seeds 0-2, Energy raw); compared with MMC (one step) in the
# "One-step MMC" paragraph of app:ts. Waits for configs/tab_ts/otcfm.sh <data> <seed>.
# Research run id: p1/distill.
# Usage: bash configs/appendix/distillation.sh <data> <seed>
# Output: $RUNS/p1/<data>/distill_s<seed>/fake_nfe1.npy
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p1/$D/distill_s$S
ARGS=(--data "$D" --seed "$S" --method distill --teacher "$RUNS/p1/$D/otcfm_s$S")
wait_for "$RUNS/p1/$D/otcfm_s$S/model.pt"
train "$OUT" "${ARGS[@]}" --nfe 1
evalset "$OUT/fake_nfe1.npy" "$D" 24 disc,cfid,corr
exit 0
