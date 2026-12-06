#!/bin/bash
# Advantage Guidance (official code, pinned by scripts/setup_ag.sh) in setting S: single actions (no chunking, 1-step TD:
# horizon_length must be 1, the default 5 would give 5-step returns), OGBench's default reward, our discount, 1e6 steps,
# evaluation every 1e5 steps on 50 episodes. tab:rl-settings / tab:rl-all rows "AG S", tab:rl-default row "AG, S",
# fig:rl-bars (antmaze, where S is AG's reported setting), headline 44.1. Seeds 0-4, 20 tasks; run from the AG checkout.
# Puzzle task 4 seeds 0-1 were run with --eval_interval=50000 (kept to reproduce the original command lines; the score
# uses the 800k / 900k / 1M evaluations).
source "$(dirname "$0")/_common.sh"
new_list ag_S
S_FLAGS='--agent.action_chunking=False --agent.horizon_length=1 --sparse=False --offline_steps=1000000 --eval_episodes=50'
for s in 0 1 2 3 4; do
  for fam in cube-single scene puzzle-3x3 antmaze-large; do
    ag_env $fam
    for t in 1 2 3 4 5; do
      EI=100000
      if [ $s -le 1 ] && [ "$fam-$t" = puzzle-3x3-4 ]; then EI=50000; fi
      echo "$AG_BASE $S_FLAGS --eval_interval=$EI --agent.discount=$AG_GAMMA --env_name=${AG_ENV}-singletask-task${t}-v0 --seed=$s --save_dir=\${RUNS}/ag_S/$fam --wandb_run_group=ag_ours_g$AG_GAMMA" >> "$OUT"
    done
  done
done
echo "$(wc -l < "$OUT") jobs -> $OUT"
