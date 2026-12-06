#!/usr/bin/env bash
# One-step drift: fresh noise every step, regression on a drift target (Hungarian attraction to the matched data plus
# entropic self-repulsion, multi-scale R in {0.02, 0.05, 0.2}; --repulse 1 and --R_list defaults), the soft Minimize
# step of the paper's prop:soft.
# Paper: tab:ts-few, block "1 step", row "One-step drift" (discriminative score, seeds 0-2, Energy raw).
# Research run id: p1/drift_none.
# Usage: bash configs/appendix/onestep_drift.sh <data> <seed>
# Output: $RUNS/p1/<data>/drift_none_s<seed>/fake_nfe1.npy
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p1/$D/drift_none_s$S
ARGS=(--data "$D" --seed "$S" --method drift --feat none)
train "$OUT" "${ARGS[@]}" --nfe 1
evalset "$OUT/fake_nfe1.npy" "$D" 24 disc,cfid,corr
exit 0
