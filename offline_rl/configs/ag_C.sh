#!/bin/bash
# Advantage Guidance in setting C (its own setting: 5-step open-loop action chunks, critic on 5-step returns, sparse
# reward), with our discount, 1e6 steps and our evaluation (every 1e5 steps, 50 episodes). tab:rl-settings / tab:rl-all
# rows "AG C", tab:rl-default rows "AG, C" and "AG, reported", fig:rl-bars (cube, scene, puzzle), headlines 76.8 and
# 79.1. Seeds 0-4, 20 tasks; run from the AG checkout.
# Cube and antmaze were run with --sparse=False: OGBench's default reward is already -1 / 0 there, so AG's --sparse is
# the identity (these runs are also the "chunks only" runs of those datasets). Scene and puzzle use --sparse=True.
source "$(dirname "$0")/_common.sh"
new_list ag_C
C_FLAGS='--agent.action_chunking=True --agent.horizon_length=5'
TAIL='--offline_steps=1000000 --eval_episodes=50 --eval_interval=100000'
for s in 0 1 2 3 4; do
  for fam in cube-single scene puzzle-3x3 antmaze-large; do
    ag_env $fam
    case $fam in
      cube-single|antmaze-large) SP=False; GROUP=ag_chunk5_g$AG_GAMMA;;
      *) SP=True; GROUP=ag_chunk5_sparse_g$AG_GAMMA;;
    esac
    for t in 1 2 3 4 5; do
      echo "$AG_BASE $C_FLAGS --sparse=$SP $TAIL --agent.discount=$AG_GAMMA --env_name=${AG_ENV}-singletask-task${t}-v0 --seed=$s --save_dir=\${RUNS}/ag_C/$fam --wandb_run_group=$GROUP" >> "$OUT"
    done
  done
done
echo "$(wc -l < "$OUT") jobs -> $OUT"
