#!/usr/bin/env bash
# Long windows, MM, n_z=8 (persistent bank, decoupled E-step, Euler-20 endpoints).
# Paper: tab:ts-long (raw samples, ada95 set -1, seeds 0-2 where available; see README "Evaluation-noise overlap");
# the 4-step Context-FID comparison of the "Long windows" paragraph (Euler set 4). Training budget = the dataset's
# Diffusion-TS budget (ts_mm.py --steps 0): 18k steps for ETTh, 25k for Energy. Same network as for L = 24.
# Research run id: long/<data>_L<L>/mmflow_k8dec.
# Usage: bash configs/long/mm_bank_decoupled_nz8.sh <data> <L> <seed>      data: etth|energy, L: 64|128|256
# Output: $RUNS/long/<data>_L<L>/mmflow_k8dec_s<seed>/, snapped Energy in $RUNS/q_long/energy_L<L>/mmflow_k8dec_s<seed>/
set -euo pipefail
D=$1; L=$2; S=$3
source "$(dirname "$0")/../../scripts/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=$RUNS/long/${D}_L$L/mmflow_k8dec_s$S
ARGS=(--data "$D" --L "$L" --seed "$S" --method mmflow --bank_k 8 --chunk_mode decoupled --refine_nfe 20)
train "$OUT" "${ARGS[@]}" --nfe 1,2,4,8,100
ada95 "$OUT" -1 0 "${ARGS[@]}"
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
for k in 1 2 4 8 100 -1 -3; do
  evalset "$OUT/fake_nfe$k.npy" "$D" "$L" disc,cfid,corr
done
if [ "$D" = energy ]; then
  for k in 100 -1 -3; do
    [ -f "$OUT/fake_nfe$k.npy" ] && snapeval "$OUT/fake_nfe$k.npy" "$RUNS/q_long/energy_L$L/mmflow_k8dec_s$S" energy "$L" disc,cfid,corr
  done
fi
exit 0
