#!/bin/bash
# MMC in setting S (single actions, OGBench's default reward): tab:rl-settings / tab:rl-all rows "MMC S", tab:rl-default
# rows "MMC, S" and "tuning seeds", fig:rl-bars (cube and antmaze, where S is MMC's reported setting), headline 87.9.
# Recipe (Sec. "Experimental setup", App. "Agent"): frozen pre-trained T_b proposal (bc_pretrain_S.sh), K = 7 proposals,
# beta = 1, m = 4, kappa = 1, clipped double-Q TD target, pessimistic candidate scores, moving-average actor (rate 1e-4,
# evaluated next to the online actor), FQL's per-dataset alpha. Per dataset:
#   cube    gamma 0.995, cosine lr
#   scene   gamma 0.995, constant lr, re-centred proposal (eq. rl-recenter)
#   puzzle  gamma 0.995, cosine lr, layer norm in the actor
#   antmaze gamma 0.99,  constant lr
# Reported: evaluation seeds 2-4 on all 20 tasks; tuning seeds 0-1 on the 4 default tasks (row "tuning seeds").
# Extra flags reproduce the original command lines exactly: --save_interval=100000 (antmaze: checkpoint every 100k)
# and --eval_interval=50000 (puzzle default task, tuning seeds); the score uses the 800k / 900k / 1M evaluations.
source "$(dirname "$0")/_common.sh"
new_list mmc_S
B=ag_b1_qm1_ps1_sp4
CUBE=${B}_ema0.0001_cos1_pr1_g0.995
SCENE=${B}_ct1_ema0.0001_pr1_g0.995
PUZZLE=${B}_aln1_ema0.0001_cos1_pr1_g0.995
ANT=${B}_ema0.0001_pr1
for s in 2 3 4; do  # evaluation seeds, 20 tasks
  mj --name mmc_S --seeds $s --arms $CUBE --envs $CUBE5
  mj --name mmc_S --seeds $s --arms $SCENE --envs $SCENE5
  mj --name mmc_S --seeds $s --arms $PUZZLE --envs $PUZZLE5
  mj --name mmc_S --seeds $s --arms $ANT --envs $ANT5 --extra=--save_interval=100000
done
# Tuning seeds, default tasks.
mj --name mmc_S --seeds 0,1 --arms $CUBE --envs cube-single
mj --name mmc_S --seeds 0,1 --arms $SCENE --envs scene
mj --name mmc_S --seeds 0,1 --arms $PUZZLE --envs puzzle-3x3 --extra=--eval_interval=50000
mj --name mmc_S --seeds 0,1 --arms $ANT --envs antmaze-large --extra=--save_interval=100000
echo "$(wc -l < "$OUT") jobs -> $OUT"
