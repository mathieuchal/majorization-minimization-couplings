#!/usr/bin/env bash
# MMC (one step): one-step generator T(z) (the same transformer evaluated at t = 0) trained with the debiased Majorize
# step: every step n = 256 fresh noise vectors (--plan_n 256), 4n fresh windows and 4n outputs of independent noise
# (no gradient); exact capacity-4 plans (--rep_k 4; POT network simplex) for attraction and repulsion; loss =
# attraction - repulsion (--rep_w 1, default). Same network, optimiser, batch, EMA and step budget as the flows.
# Paper: tab:ts and tab:ts-corr "MMC (one step)" (5 seeds 0-4, mean of two one-step draws, Energy snapped; raw Energy
# quoted in the text). Research run id: repconf/mmrep_n256k4.
# Usage: bash configs/tab_ts/mmc_one_step.sh <data> <seed>
# Output: $RUNS/repconf/<data>/mmrep_n256k4_s<seed>/fake_1s_d{3,4}.npy, snapped Energy in $RUNS/q_repconf/energy/...
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/repconf/$D/mmrep_n256k4_s$S
ARGS=(--data "$D" --seed "$S" --method mmrep --plan_n 256 --rep_k 4)
train "$OUT" "${ARGS[@]}" --nfe 1
for t in 3 4; do
  off=$([ $t = 3 ] && echo 1000003 || echo 2000003)  # independent draws, same seed offsets as the flows' ada95 draws
  f=$OUT/fake_1s_d$t.npy
  [ -f "$f" ] || { $PY src/ts_mm.py --out "$OUT" "${ARGS[@]}" --sample_only 1 --nfe 1 --sample_seed_offset $off \
                   > "$OUT/draw$t.err" 2>&1 && mv "$OUT/fake_nfe1.npy" "$f"; }
  evalset "$f" "$D" 24 disc,cfid,corr
  [ "$D" = energy ] && snapeval "$f" "$RUNS/q_repconf/energy/mmrep_n256k4_s$S" energy 24 disc,cfid,corr
done
exit 0
