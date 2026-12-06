#!/usr/bin/env bash
# MM, frozen n_z=1: persistent-bank MM flow with the frozen E-step (rows only swap among their current targets, so the
# plan can settle; the Phase-1 default of ts_mm.py).
# Persistent noise bank of K*N noise vectors (K = 1 per training window); every 1000 steps (--refine_every, default)
# its plan is re-solved against Euler-20 endpoints of the EMA flow (--refine_nfe 20) by Hungarian matching in blocks
# of 2048 (--block, default); E-step blocks: --chunk_mode random_block. Round 0 = OT between the bank noise and the
# data.
# Paper: tab:ts-few, tab:ts-ablation and tab:ts-snap (seeds 0-2; tab:ts-ablation and tab:ts-snap read the ada95 set
# -1, see README "Evaluation-noise overlap"; Energy snapped for tab:ts-snap and the last column of tab:ts-ablation).
# Research run id: p1/mmflow.
# Usage: bash configs/appendix/mm_bank_frozen_nz1.sh <data> <seed>
# Output: $RUNS/p1/<data>/mmflow_s<seed>/, snapped Energy in $RUNS/q_p1/energy/mmflow_s<seed>/
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p1/$D/mmflow_s$S
ARGS=(--data "$D" --seed "$S" --method mmflow )
train "$OUT" "${ARGS[@]}" --nfe 1,4,100
ada95 "$OUT" -1 0 "${ARGS[@]}"
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
ada95 "$OUT" -4 2000003 "${ARGS[@]}"
for k in 1 4 100; do
  [ $k = 100 ] && m=disc,cfid,corr || m=disc,cfid
  evalset "$OUT/fake_nfe$k.npy" "$D" 24 $m
done
for k in 100 -1 -3 -4; do
  [ $k = 100 ] || evalset "$OUT/fake_nfe$k.npy" "$D" 24 disc,cfid,corr
  [ "$D" = energy ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_p1/energy/mmflow_s$S" energy 24 disc,cfid,corr
done
exit 0
