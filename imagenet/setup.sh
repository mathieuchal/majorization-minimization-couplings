#!/bin/bash
# Set up the ImageNet part of majorization-minimization-couplings: clone the official Priming repository at the commit
# all runs used, and copy our overlay (new files only; no tracked Priming file is modified) and configs into it.
#
#   bash setup.sh                 # clone + overlay into ./Priming (or $PRIMING_ROOT)
#   bash setup.sh --env           # also create Priming's pinned conda env "priming" (+ POT, see README)
#   bash setup.sh --assets        # also download Priming's assets: post-training, evaluation, conversion, dataset (~259 GB)
#   bash setup.sh --checkpoints   # also download the released Priming-B/L-160 pretrained checkpoints (init of every run)
#
# Upstream: https://github.com/JaeyeonKim01/priming (Apache-2.0), commit bf68e2a6a14000603eb270cc93830514fc6bdd14
# ("update t2i code", 2026-10-24, tag v1.1.0-14-gbf68e2a). The ImageNet dataset on the Hugging Face Hub is gated: accept
# its terms and run `hf auth login` before --assets.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PRIMING_ROOT=${PRIMING_ROOT:-$HERE/Priming}
COMMIT=bf68e2a6a14000603eb270cc93830514fc6bdd14

if [ ! -d "$PRIMING_ROOT/.git" ]; then
  git clone https://github.com/JaeyeonKim01/priming.git "$PRIMING_ROOT"
fi
git -C "$PRIMING_ROOT" checkout -q $COMMIT
[ -z "$(git -C "$PRIMING_ROOT" status --porcelain --untracked-files=no)" ] || echo "warning: tracked Priming files are modified"

# overlay: our files at the Priming root, our configs next to Priming's _base.yaml
cp "$HERE"/priming_overlay/*.py "$PRIMING_ROOT"/
cp "$HERE"/configs/*.yaml "$PRIMING_ROOT"/configs/posttrain/
cp "$HERE"/baselines/eval_samples.py "$PRIMING_ROOT"/          # scores external .npy samples (README, Baselines)
echo "overlay copied into $PRIMING_ROOT"

for arg in "$@"; do
  case $arg in
    --env)
      (cd "$PRIMING_ROOT" && bash scripts/create_env.sh)             # python 3.11.15, torch 2.6.0+cu124 (pinned upstream)
      conda run -n priming python -m pip install POT==0.9.7.post1    # only for the unused mm.step_solver emd option
      ;;
    --assets)
      for g in posttraining evaluation conversion dataset; do
        (cd "$PRIMING_ROOT" && PYTHONNOUSERSITE=1 python scripts/download_assets.py --group $g)
      done ;;
    --checkpoints)
      for m in priming_b_160 priming_l_160; do
        (cd "$PRIMING_ROOT" && hf download jaykim1102/priming checkpoints/pretraining/$m.pth --local-dir .)
      done ;;
    *) echo "unknown option $arg"; exit 1 ;;
  esac
done
