#!/bin/bash
# FQL, official implementation and published configuration (gamma 0.99 everywhere; alpha 300 cube / scene, 1000 puzzle,
# 10 antmaze; clipped double-Q only on antmaze): tab:rl-default row "FQL, published", tab:rl-all rows "FQL, published"
# (64.5 on the 20 tasks; puzzle task 4: 13.8). On antmaze, gamma 0.99 is also our discount, so these runs are the
# "FQL, matched gamma" cells of antmaze (fql_matched_gamma.sh covers the other datasets). Seeds 0-2, 20 tasks.
source "$(dirname "$0")/_common.sh"
new_list fql_published
mj --name fql_published --seeds 0,1,2 --arms fql --envs $CUBE5,$SCENE5,$PUZZLE5,$ANT5
echo "$(wc -l < "$OUT") jobs -> $OUT"
