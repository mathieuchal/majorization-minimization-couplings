#!/bin/bash
# Table tab:imagenet-plans: plan measurement on the frozen final m = 4 joint-plan model (48 classes, 256 atoms vs
# 1024 partners per class, online weights of step 25000), 4 shards on 4 GPUs, then the aggregate table.
# Prerequisite: the b160_mmc_m4_joint run (bash scripts/train_eval.sh b160_mmc_m4_joint).
# The research run used GPUs 4-7 while the official evaluation used 0-3; the GPU choice does not matter.
#   bash analysis/plans/run_plans.sh [checkpoint] [out_dir]
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PRIMING_ROOT=${PRIMING_ROOT:-$HERE/../../Priming}
export PYTHONNOUSERSITE=1
CK=${1:-$PRIMING_ROOT/outputs/posttrain/b160_mmc_m4_joint/checkpoints/step_025000.pth}
OUT=${2:-$PRIMING_ROOT/outputs/plans_b160_mmc_m4_joint_25k}
mkdir -p "$OUT"
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$s python "$HERE/measure_featurewise.py" --checkpoint "$CK" --out "$OUT" --shard $s --shards 4 \
    --classes 48 --workers 24 > "$OUT/shard$s.log" 2>&1 &
done
wait
python "$HERE/aggregate_featurewise.py" "$OUT" | tee "$OUT/summary.txt"
# Expected (results/plans_b160_mmc_m4_joint_25k_summary.txt): attract / force energy
#   random .4286 / .1084, joint .2999 / .0872, group_fw .2724 / .0807, full_fw .2596 / .0779,
#   ot_sink .2837 / .1478, ot_exact .2817 / .2370; ot_sink effective targets 5.46
