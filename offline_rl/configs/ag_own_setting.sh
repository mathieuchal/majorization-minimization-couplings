#!/bin/bash
# App. "Advantage guidance", reproduction check of the official code in AG's own protocol: "on puzzle task 4, two seeds
# give 49.4 at the published guidance weight, against 63.0 +- 8.4 published over 10 seeds". AG's published OGBench
# setting: chunks of 5, sparse reward, gamma 0.99, 5e5 steps, evaluation every 5e4 steps on 30 episodes; score = mean of
# the 400k / 450k / 500k evaluations at w = 2.5 (analysis/collect_ag.py). Seeds 0-1; run from the AG checkout.
source "$(dirname "$0")/_common.sh"
new_list ag_own_setting
FLAGS='--agent.action_chunking=True --agent.horizon_length=5 --sparse=True --agent.discount=0.99 --offline_steps=500000 --eval_episodes=30 --eval_interval=50000'
for s in 0 1; do
  echo "$AG_BASE $FLAGS --env_name=puzzle-3x3-play-singletask-task4-v0 --seed=$s --save_dir=\${RUNS}/ag_own_setting/puzzle-3x3 --wandb_run_group=ag_own" >> "$OUT"
done
echo "$(wc -l < "$OUT") jobs -> $OUT"
