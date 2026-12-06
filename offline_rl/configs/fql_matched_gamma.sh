#!/bin/bash
# FQL at our discount (the only change to its published configuration): gamma 0.995 on cube, scene, puzzle; antmaze
# uses the gamma-0.99 runs of fql_published.sh. tab:rl-settings / tab:rl-all rows "FQL" / "FQL, matched gamma",
# tab:rl-default row "FQL, matched gamma", fig:rl-bars (FQL bars), headline 81.9 (85.8 on the default tasks;
# puzzle task 4: 76.9). Seeds 0-2. The puzzle default task, seeds 0-1, was run with --eval_interval=50000 (kept here
# to reproduce the original command lines; the score uses the 800k / 900k / 1M evaluations).
source "$(dirname "$0")/_common.sh"
new_list fql_matched_gamma
mj --name fql_matched_gamma --seeds 0,1,2 --arms fql_g0.995 --envs $CUBE5,$SCENE5
mj --name fql_matched_gamma --seeds 0,1 --arms fql_g0.995 --envs puzzle-3x3 --extra=--eval_interval=50000
mj --name fql_matched_gamma --seeds 2 --arms fql_g0.995 --envs puzzle-3x3
mj --name fql_matched_gamma --seeds 0,1,2 --arms fql_g0.995 --envs puzzle-3x3-task1,puzzle-3x3-task2,puzzle-3x3-task3,puzzle-3x3-task5
echo "$(wc -l < "$OUT") jobs -> $OUT"
