#!/bin/bash
# MMC in setting S before the scene and antmaze changes: cosine learning rate everywhere, no re-centred proposal.
#  - tab:rl-default row "cosine lr, no re-centring" (default tasks, seeds 2-4). Its cube and puzzle cells are the mmc_S
#    runs (same recipe there); this config adds scene and antmaze.
#  - App. "Re-centered proposal": scene task 2 89.1 and task 3 59.3 (seeds 2-4, vs. 96.4 / 84.2 in mmc_S), and scene
#    task 3 82.0 on the tuning seeds 0-1 (vs. 91.0 in mmc_S_recentring_cosine.sh).
source "$(dirname "$0")/_common.sh"
new_list mmc_S_cosine_no_recentring
B=ag_b1_qm1_ps1_sp4
mj --name mmc_S_cosine_no_recentring --seeds 2,3,4 --arms ${B}_ema0.0001_cos1_pr1_g0.995 --envs scene,scene-task3
mj --name mmc_S_cosine_no_recentring --seeds 0,1 --arms ${B}_ema0.0001_cos1_pr1_g0.995 --envs scene-task3
mj --name mmc_S_cosine_no_recentring --seeds 2,3,4 --arms ${B}_ema0.0001_cos1_pr1 --envs antmaze-large
echo "$(wc -l < "$OUT") jobs -> $OUT"
