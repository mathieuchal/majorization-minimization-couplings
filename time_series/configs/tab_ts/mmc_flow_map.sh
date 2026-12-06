#!/usr/bin/env bash
# MMC (flow map): flow-map Algorithm with fresh noise. Every 32 steps (--fresh_pool 8192 / batch 256), 8192 fresh noise
# vectors are integrated with 5 Euler steps of the EMA flow (--refine_nfe 5) and their endpoints are matched to 8192
# windows (each drawn equally often) by Hungarian matching in blocks of 2048 (--block 2048); every pair is regressed
# once; the first 1000 steps match the noise itself (--fresh_warm 1000, default); the next pool is built in the
# background on a side CUDA stream (--async_pool 1).
# Paper: tab:ts and tab:ts-corr "MMC (flow map)" (5 seeds 0-4, mean of draws -3/-4, Energy snapped); fig:ts-flow
# (seed 0, draw -3); wall-clock and block-size text of app:ts. Research run id: pilot/b2048e5a.
# The command line is the research one verbatim: --bank_k 8 --chunk_mode decoupled are inert with --fresh_pool (no
# bank), and --refine_nfe is given twice (argparse keeps the last value, 5).
# Usage: bash configs/tab_ts/mmc_flow_map.sh <data> <seed>
# Output: $RUNS/pilot/<data>/b2048e5a_s<seed>/, snapped Energy in $RUNS/q_pilot/energy/b2048e5a_s<seed>/
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/pilot/$D/b2048e5a_s$S
ARGS=(--data "$D" --seed "$S" --method mmflow --bank_k 8 --chunk_mode decoupled --refine_nfe 20 --fresh_pool 8192
      --block 2048 --async_pool 1 --refine_nfe 5)
train "$OUT" "${ARGS[@]}" --nfe 100
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
ada95 "$OUT" -4 2000003 "${ARGS[@]}"
for k in 100 -3 -4; do
  evalset "$OUT/fake_nfe$k.npy" "$D" 24 disc,cfid,corr
  [ "$D" = energy ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_pilot/energy/b2048e5a_s$S" energy 24 disc,cfid,corr
done
exit 0
