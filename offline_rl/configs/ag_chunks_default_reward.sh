#!/bin/bash
# App. "Advantage guidance", the two parts of setting C: "With chunks but the default reward (seeds 0-1), AG stays at or
# below 10.3% at every guidance weight on puzzle tasks 2-5 and scene tasks 4-5: the sparse reward is what solves them."
# AG with 5-step chunks and OGBench's default reward on scene and puzzle (on cube and antmaze this is setting C itself,
# see ag_C.sh). Seeds 0-1, our protocol otherwise; run from the AG checkout.
source "$(dirname "$0")/_common.sh"
new_list ag_chunks_default_reward
FLAGS='--agent.action_chunking=True --agent.horizon_length=5 --sparse=False --offline_steps=1000000 --eval_episodes=50 --eval_interval=100000'
for s in 0 1; do
  for fam in scene puzzle-3x3; do
    ag_env $fam
    for t in 1 2 3 4 5; do
      echo "$AG_BASE $FLAGS --agent.discount=$AG_GAMMA --env_name=${AG_ENV}-singletask-task${t}-v0 --seed=$s --save_dir=\${RUNS}/ag_chunks_default_reward/$fam --wandb_run_group=ag_chunk5_g$AG_GAMMA" >> "$OUT"
    done
  done
done
echo "$(wc -l < "$OUT") jobs -> $OUT"
