#!/bin/bash
# App. "Re-centered proposal": "On the tuning seeds, re-centring raises scene task 3 from 82.0 to 91.0". This is the
# 91.0 arm: re-centred proposal with the cosine learning rate, scene task 3, tuning seeds 0-1 (the 82.0 arm is in
# mmc_S_cosine_no_recentring.sh).
source "$(dirname "$0")/_common.sh"
new_list mmc_S_recentring_cosine
mj --name mmc_S_recentring_cosine --seeds 0,1 --arms ag_b1_qm1_ps1_sp4_ct1_ema0.0001_cos1_pr1_g0.995 --envs scene-task3
echo "$(wc -l < "$OUT") jobs -> $OUT"
