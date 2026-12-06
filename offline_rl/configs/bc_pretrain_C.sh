#!/bin/bash
# Behavior model T_b of setting C (5-step action chunks): App. "MMC with action chunks". Same recipe as bc_pretrain_S.sh
# (n = 64, m = 4, 16 nearest other-episode states, lambda 0.01 / 0.1 on antmaze, 5e5 steps, cosine lr, seed 0) on chunks
# (a_t, ..., a_{t+4}) flattened to one vector; the partner of a transition is the chunk that starts there.
# scripts/link_behavior_models.sh links actor_bc_500000.pkl to ${RUNS}/bc_pre/<dataset>_h5.pkl (loaded by mmc_C).
source "$(dirname "$0")/_common.sh"
new_list bc_pretrain_C
X='--bc_pretrain=1 --eval_interval=0 --agent.lr_steps=500000 --bc_save_interval=100000'
mj --name bc_pretrain_C --seeds 0 --steps 500000 --arms ag_b1_sp3_pl0.01_cos1_h5 --envs cube-single,scene --extra "$X"
mj --name bc_pretrain_C --seeds 0 --steps 500000 --arms ag_b1_sp3_pl0.01_aln1_cos1_h5 --envs puzzle-3x3 --extra "$X"
mj --name bc_pretrain_C --seeds 0 --steps 500000 --arms ag_b1_sp3_pl0.1_cos1_h5 --envs antmaze-large --extra "$X"
echo "$(wc -l < "$OUT") jobs -> $OUT"
