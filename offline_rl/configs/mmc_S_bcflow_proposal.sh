#!/bin/bash
# App. "A one-step behavior model is enough" and tab:rl-default row "same, BC-flow proposal": the recipe of the row
# "cosine lr, no re-centring" with FQL's 10-step BC flow, trained alongside, as the proposal instead of the frozen T_b
# (no _sp token = agent.ag_prop=flow). Default tasks, seeds 2-4.
source "$(dirname "$0")/_common.sh"
new_list mmc_S_bcflow_proposal
B=ag_b1_qm1_ps1
for s in 2 3 4; do
  mj --name mmc_S_bcflow_proposal --seeds $s --arms ${B}_ema0.0001_cos1_pr1_g0.995 --envs cube-single,scene
  mj --name mmc_S_bcflow_proposal --seeds $s --arms ${B}_aln1_ema0.0001_cos1_pr1_g0.995 --envs puzzle-3x3
  mj --name mmc_S_bcflow_proposal --seeds $s --arms ${B}_ema0.0001_cos1_pr1 --envs antmaze-large
done
echo "$(wc -l < "$OUT") jobs -> $OUT"
