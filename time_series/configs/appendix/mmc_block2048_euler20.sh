#!/usr/bin/env bash
# MMC, blocks of 2048 with Euler-20 endpoints. Paper: app:ts 'Endpoint solver and block size', 2-seed 2x2 pilot (seeds
# 0-1, cell 2048 / Euler-20).
# Same as configs/tab_ts/mmc_flow_map.sh (fresh pool of 8192 every 32 steps, use-once pairs, async build) except for
# the block size / endpoint Euler steps given below. Research run id: pilot/b2048a.
# Usage: bash configs/appendix/mmc_block2048_euler20.sh <data> <seed>
# Output: $RUNS/pilot/<data>/b2048a_s<seed>/, snapped Energy in $RUNS/q_pilot/energy/b2048a_s<seed>/
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/pilot/$D/b2048a_s$S
ARGS=(--data "$D" --seed "$S" --method mmflow --bank_k 8 --chunk_mode decoupled --refine_nfe 20 --fresh_pool 8192 --block 2048 --async_pool 1)
train "$OUT" "${ARGS[@]}" --nfe 100
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
ada95 "$OUT" -4 2000003 "${ARGS[@]}"
for k in 100 -3 -4; do
  evalset "$OUT/fake_nfe$k.npy" "$D" 24 disc,cfid,corr
  [ "$D" = energy ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_pilot/energy/b2048a_s$S" energy 24 disc,cfid,corr
done
exit 0
