#!/usr/bin/env bash
# Energy long windows with 50k training steps (--steps 50000; config width 96, l2 loss): MM, n_z=8 (persistent bank, decoupled E-step).
# Paper: text of the "Long windows" paragraph of app:ts ("With 50k steps, MMC improves on OT-CFM at L = 64, ties at
# L = 128 and trails at L = 256 ... best Context-FID at every length ... At L = 64, the 25k-step models score better
# after snapping than the 50k-step ones"), seeds 0-2, read snapped (and raw) at ada95 set -1 and Euler 100.
# Research run id: elong/energy_L<L>/mmflow_k8dec.
# Usage: bash configs/long/energy_50k_mm_bank_decoupled_nz8.sh <L> <seed>      L: 64|128|256
# Output: $RUNS/elong/energy_L<L>/mmflow_k8dec_s<seed>/ (raw), $RUNS/q_elong/energy_L<L>/mmflow_k8dec_s<seed>/ (snapped)
set -euo pipefail
L=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=$RUNS/elong/energy_L$L/mmflow_k8dec_s$S
Q=$RUNS/q_elong/energy_L$L/mmflow_k8dec_s$S
ARGS=(--data energy --L "$L" --seed "$S" --steps 50000 --method mmflow --bank_k 8 --chunk_mode decoupled --refine_nfe 20)
train "$OUT" "${ARGS[@]}" --nfe 1,4,100
ada95 "$OUT" -1 0 "${ARGS[@]}"
ada95 "$OUT" -3 1000003 "${ARGS[@]}"
for k in 100 -1 -3; do
  evalset "$OUT/fake_nfe$k.npy" energy "$L" disc,cfid,corr
  snapeval "$OUT/fake_nfe$k.npy" "$Q" energy "$L" disc,cfid,corr
done
for k in 1 4; do snapeval "$OUT/fake_nfe$k.npy" "$Q" energy "$L" disc,cfid; done
exit 0
