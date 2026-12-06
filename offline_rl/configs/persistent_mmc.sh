#!/bin/bash
# Persistent MMC (tab:rl-default rows "Persistent MMC, matched gamma" and "Persistent MMC, gamma 0.99"): regression onto
# persistent conditional assignments (App. persistent-alg; agents/mmql.py pool=1, utils/mm_pool.py: one noise atom per
# transition, exact block assignments of 512 atoms under the relaxed conditional cost, refreshed every 1e4 steps) plus
# FQL's policy-gradient term, without tilt. Default tasks only.
#   cube, scene  lambda 0.01, FQL's alpha
#   puzzle       lambda 0.01, alpha x 0.3, layer norm in the actor
#   antmaze      lambda 0.1,  alpha x 0.3 (gamma 0.99 = our discount on antmaze; used in both rows)
source "$(dirname "$0")/_common.sh"
new_list persistent_mmc
# gamma 0.99, seeds 0-4.
mj --name persistent_mmc --seeds 0,1,2,3,4 --arms pool_l0.01 --envs cube-single,scene
mj --name persistent_mmc --seeds 0,1,2,3,4 --arms pool_l0.01_ax0.3_aln1 --envs puzzle-3x3
mj --name persistent_mmc --seeds 0,1,2,3,4 --arms pool_l0.1_ax0.3 --envs antmaze-large
# Matched gamma (0.995 on manipulation), seeds 2-4.
mj --name persistent_mmc --seeds 2,3,4 --arms pool_l0.01_g0.995 --envs cube-single,scene
mj --name persistent_mmc --seeds 2,3,4 --arms pool_l0.01_ax0.3_aln1_g0.995 --envs puzzle-3x3
echo "$(wc -l < "$OUT") jobs -> $OUT"
