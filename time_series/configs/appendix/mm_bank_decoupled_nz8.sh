#!/usr/bin/env bash
# MM, n_z=8 (decoupled): persistent-bank MM flow, 8 noise vectors per window, decoupled E-step. Also the 'persistent
# pool (n_z=8, decoupled; 5 seeds 0-4)' compared with MMC in app:ts (draws -3/-4, Energy snapped).
# Persistent noise bank of K*N noise vectors (K = 8 per training window); every 1000 steps (--refine_every, default)
# its plan is re-solved against Euler-20 endpoints of the EMA flow (--refine_nfe 20) by Hungarian matching in blocks
# of 2048 (--block, default); E-step blocks: --chunk_mode decoupled. Round 0 = OT between the bank noise and the data.
# Paper: tab:ts-few, tab:ts-ablation and tab:ts-snap (seeds 0-2; tab:ts-ablation and tab:ts-snap read the ada95 set
# -1, see README "Evaluation-noise overlap"; Energy snapped for tab:ts-snap and the last column of tab:ts-ablation).
# Research run id: p2k8/mmflow_k8dec.
# Usage: bash configs/appendix/mm_bank_decoupled_nz8.sh <data> <seed>
# Output: $RUNS/p2k8/<data>/mmflow_k8dec_s<seed>/, snapped Energy in $RUNS/q_p1/energy/mmflow_k8dec_s<seed>/
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p2k8/$D/mmflow_k8dec_s$S
ARGS=(--data "$D" --seed "$S" --method mmflow --bank_k 8 --chunk_mode decoupled --refine_nfe 20)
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
  [ "$D" = energy ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_p1/energy/mmflow_k8dec_s$S" energy 24 disc,cfid,corr
done
exit 0
