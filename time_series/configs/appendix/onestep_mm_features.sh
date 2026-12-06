#!/usr/bin/env bash
# One-step MM (features): as onestep_mm_l2, with the matching and regression cost in the joint space [x/sqrt(D),
# sqrt(w) phi(x)] of l2 and a SimCLR-type 1-D encoder phi (src/ts_ssl.py, distinct from the evaluation's TS2Vec), w
# set so that w E|dphi|^2 = 0.5 E[mse] on random pairs (--feat_ratio 0.5). The encoder ssl/<data>.pt is trained once
# per dataset (ts_ssl.py defaults: 5000 steps, batch 512, width 128).
# Paper: tab:ts-few, block "1 step", row "One-step MM (features)" (discriminative score, seeds 0-2, Energy raw).
# Research run id: p1/mm_ssl.
# Usage: bash configs/appendix/onestep_mm_features.sh <data> <seed>
# Output: $RUNS/p1/<data>/mm_ssl_s<seed>/fake_nfe1.npy
set -euo pipefail
D=$1; S=$2
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p1/$D/mm_ssl_s$S
ARGS=(--data "$D" --seed "$S" --method mm --feat ssl --ssl_path ssl/$D.pt --feat_ratio 0.5)
mkdir -p ssl
flock "ssl/$D.lock" bash -c "[ -f ssl/$D.pt ] || $PY src/ts_ssl.py --data $D --out ssl/$D.pt > ssl/$D.log 2>&1"
train "$OUT" "${ARGS[@]}" --nfe 1
evalset "$OUT/fake_nfe1.npy" "$D" 24 disc,cfid,corr
exit 0
