#!/bin/bash
# Behavior model T_b of setting S (single actions): Sec. "Behavior cloning with conditional couplings" (eq. rl-bc) and
# App. "Behavior model". One-step MMC model fitted by the debiased step on blocks of n = 64 atoms (rep_block), m = 4
# partners per atom among the 16 nearest states of other episodes, state price lambda = 0.01 (0.1 on antmaze),
# 5e5 steps, cosine learning rate, seed 0. It never sees a reward: one model per dataset, frozen, shared by all seeds and
# tasks. Writes ${RUNS}/bc_pretrain_S/<dataset>/fql/<arm>/sd000_*/actor_bc_<step>.pkl; then run
# scripts/link_behavior_models.sh, which links actor_bc_500000.pkl to ${RUNS}/bc_pre/<dataset>.pkl (loaded by mmc_S*).
# (--agent.alpha / --agent.ag_beta appear on these lines but do not enter the pre-training loss.)
source "$(dirname "$0")/_common.sh"
new_list bc_pretrain_S
X='--bc_pretrain=1 --eval_interval=0 --agent.lr_steps=500000 --bc_save_interval=100000'
mj --name bc_pretrain_S --seeds 0 --steps 500000 --arms ag_b1_sp3_pl0.01_cos1 --envs cube-single,scene --extra "$X"
mj --name bc_pretrain_S --seeds 0 --steps 500000 --arms ag_b1_sp3_pl0.01_aln1_cos1 --envs puzzle-3x3 --extra "$X"
mj --name bc_pretrain_S --seeds 0 --steps 500000 --arms ag_b1_sp3_pl0.1_cos1 --envs antmaze-large --extra "$X"
echo "$(wc -l < "$OUT") jobs -> $OUT"
