#!/usr/bin/env bash
# One-step MM (l2), attraction only: fresh noise every step, the generated batch of 256 is matched to a random data
# batch of 256 by the Hungarian algorithm (l2 cost) and regressed on its matches.
# Paper: tab:ts-few, block "1 step", row "One-step MM (l2)" (discriminative score, seeds 0-2, Energy raw); also the
# attraction-only numbers (.012/.076/.135/.358/.500/.366) of the "One-step MMC" paragraph of app:ts.
# Research run id: p1/mm_none.
# Usage: bash configs/appendix/onestep_mm_l2.sh <data> <seed>
# Output: $RUNS/p1/<data>/mm_none_s<seed>/fake_nfe1.npy
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p1/$D/mm_none_s$S
ARGS=(--data "$D" --seed "$S" --method mm --feat none)
train "$OUT" "${ARGS[@]}" --nfe 1
evalset "$OUT/fake_nfe1.npy" "$D" 24 disc,cfid,corr
exit 0
