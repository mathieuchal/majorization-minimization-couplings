#!/usr/bin/env bash
# MM, n_z=1 (decoupled): persistent-bank MM flow, 1 noise vector per window, decoupled E-step (independent random
# partitions of rows and target slots: the previous plan is forgotten every round).
# Persistent noise bank of K*N noise vectors (K = 1 per training window); every 1000 steps (--refine_every, default)
# its plan is re-solved against Euler-20 endpoints of the EMA flow (--refine_nfe 20) by Hungarian matching in blocks
# of 2048 (--block, default); E-step blocks: --chunk_mode decoupled. Round 0 = OT between the bank noise and the data.
# Paper: tab:ts-few, tab:ts-ablation and tab:ts-snap (seeds 0-2; tab:ts-ablation and tab:ts-snap read the ada95 set
# -1, see README "Evaluation-noise overlap"; Energy snapped for tab:ts-snap and the last column of tab:ts-ablation).
# Research run id: p2k1/mmflow_k1dec.
# Usage: bash configs/appendix/mm_bank_decoupled_nz1.sh <data> <seed>
# Output: $RUNS/p2k1/<data>/mmflow_k1dec_s<seed>/, snapped Energy in $RUNS/q_p1/energy/mmflow_k1dec_s<seed>/
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p2k1/$D/mmflow_k1dec_s$S
ARGS=(--data "$D" --seed "$S" --method mmflow --bank_k 1 --chunk_mode decoupled --refine_nfe 20)
train "$OUT" "${ARGS[@]}" --nfe 1,2,4,8,100
ada95 "$OUT" -1 0 "${ARGS[@]}"
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
ada95 "$OUT" -4 2000003 "${ARGS[@]}"
for k in 1 2 4 8 100; do
  [ $k = 100 ] && m=disc,cfid,corr || m=disc,cfid
  evalset "$OUT/fake_nfe$k.npy" "$D" 24 $m
done
for k in 100 -1 -3 -4; do
  [ $k = 100 ] || evalset "$OUT/fake_nfe$k.npy" "$D" 24 disc,cfid,corr
  [ "$D" = energy ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_p1/energy/mmflow_k1dec_s$S" energy 24 disc,cfid,corr
done
exit 0
