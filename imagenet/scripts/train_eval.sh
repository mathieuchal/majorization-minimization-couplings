#!/bin/bash
# Post-train one reported ImageNet run on 8 GPUs (25,000 updates, in-training evaluation every 1,250 updates), then
# score its final EMA checkpoint with Priming's official evaluator (3 seeds x 50k images, 4 ranks, batch 32 -- keep
# both: they fix the sample stream). Commands as in the research launch chains (minus their smoke tests).
#
#   bash scripts/train_eval.sh <run>          # run in: see the table below / README
#   NO_EVAL=1 bash scripts/train_eval.sh <run>
#
# Outputs (inside the Priming clone): outputs/posttrain/<run> (checkpoints, training.jsonl, evaluation/step_*.json)
# and outputs/eval/<run>/priming_{b,l}_160/n50000_seed{1,2,3}/results.json. Then: python analysis/collect_results.py.
set -euo pipefail
RUN=${1:?usage: train_eval.sh <run>}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PRIMING_ROOT=${PRIMING_ROOT:-$HERE/../Priming}
STATS=${SHAPING_STATS:-data/shaping/shaping_s08.npz}     # shaped source (scripts/build_shaping_stats.sh)
cd "$PRIMING_ROOT"
export PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SHAPED=0; STOP_AT=""
case $RUN in
  # paper row / item                                                  entry point, config, model
  b160_priming160_sinkhorn)        # tab:imagenet Priming-160-B (Sinkhorn rerun; upstream recipe unchanged)
    ENTRY=(posttrain.py); CFG=configs/posttrain/b160_fast.yaml; MODEL=priming_b_160
    unset PYTORCH_CUDA_ALLOC_CONF ;;                    # (the research baseline ran with the default allocator)
  l160_priming160_sinkhorn)        # tab:imagenet Priming-160-L (Sinkhorn rerun, two-phase backward for 80 GB GPUs)
    ENTRY=(posttrain_lowmem.py); CFG=configs/posttrain/l160_fast.yaml; MODEL=priming_l_160 ;;
  b160_mmc_m4|b160_mmc_m4_regions|b160_mmc_m4_joint|b160_sinkhorn_pairing_lambda0.03)
    ENTRY=(posttrain_mm.py); CFG=configs/posttrain/$RUN.yaml; MODEL=priming_b_160 ;;
  b160_sinkhorn_pairing_lambda1-3) # stopped after the 3,750-update evaluation, as in the paper; no official eval
    ENTRY=(posttrain_mm.py); CFG=configs/posttrain/$RUN.yaml; MODEL=priming_b_160; STOP_AT=3750 ;;
  b160_mmc_m4_shaped)
    SHAPED=1; ENTRY=(shaped_entry.py posttrain_mm --shaping-stats $STATS); CFG=configs/posttrain/$RUN.yaml; MODEL=priming_b_160 ;;
  l160_mmc_m2|l160_mmc_m4|l160_mmc_m8)
    ENTRY=(posttrain_mm.py); CFG=configs/posttrain/$RUN.yaml; MODEL=priming_l_160 ;;
  l160_mmc_m8_shaped|l160_mmc_m8_shaped_lean)
    SHAPED=1; ENTRY=(shaped_entry.py posttrain_mm --shaping-stats $STATS); CFG=configs/posttrain/$RUN.yaml; MODEL=priming_l_160
    mkdir -p data/estep_sketch ;;                        # lean only: the 84 GB target-sketch cache is written here
  *) echo "unknown run $RUN"; exit 1 ;;
esac
[ $SHAPED -eq 0 ] || [ -f "$STATS" ] || { echo "missing $STATS: run scripts/build_shaping_stats.sh first"; exit 1; }
OUT=outputs/posttrain/$RUN
mkdir -p logs

if [ -n "$STOP_AT" ]; then
  torchrun --standalone --nproc_per_node=8 "${ENTRY[@]}" --config $CFG --output $OUT > logs/$RUN.log 2>&1 &
  PID=$!
  EV=$OUT/evaluation/step_$(printf %06d $STOP_AT).json
  while kill -0 $PID 2>/dev/null; do
    if [ -f $EV ]; then kill -TERM $PID; break; fi
    sleep 30
  done
  wait $PID || true
  echo "$RUN stopped after update $STOP_AT ($EV)"
  exit 0
fi

torchrun --standalone --nproc_per_node=8 "${ENTRY[@]}" --config $CFG --output $OUT > logs/$RUN.log 2>&1
[ -n "${NO_EVAL:-}" ] && exit 0
CK=$OUT/checkpoints/step_025000.pth
if [ $SHAPED -eq 1 ]; then EVAL=(shaped_entry.py eval --shaping-stats $STATS); else EVAL=(eval.py); fi
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 "${EVAL[@]}" --model $MODEL --checkpoint $CK \
  --num-images 50000 --seeds 1 2 3 --batch 32 --output-dir outputs/eval/$RUN > logs/eval_$RUN.log 2>&1
echo "$RUN done: outputs/eval/$RUN"
