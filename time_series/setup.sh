#!/usr/bin/env bash
# Set up the time-series part of majorization-minimization-couplings.
#   1. clone Diffusion-TS (MIT license) at the pinned commit into third_party/Diffusion-TS (or $DIFFUSION_TS_DIR) and
#      apply our overlay: upstream/diffusion_ts_solver_torch27.patch (torch.load(..., weights_only=False), needed to
#      resume the official Diffusion-TS checkpoints under torch >= 2.6) and upstream/Config/energy_128.yaml (the Energy
#      config with seq_length / window 128, for the Diffusion-TS reproduction at L = 128);
#   2. with SETUP_VENV=1, create .venv (Python 3.10) with the pinned packages of requirements.txt.
# Our code (src/) only imports the Diffusion-TS transformer, dataset classes and metric code from the clone.
set -euo pipefail
cd "$(dirname "$0")"
URL=https://github.com/Y-debug-sys/Diffusion-TS.git
COMMIT=566307e6cf2d8095e58de4c6e3a6ae965b69b5b5
DTS=${DIFFUSION_TS_DIR:-third_party/Diffusion-TS}
if [ ! -d "$DTS/.git" ]; then
  mkdir -p "$(dirname "$DTS")"
  git clone "$URL" "$DTS"
fi
git -C "$DTS" checkout -q "$COMMIT"
PATCH=$(pwd)/upstream/diffusion_ts_solver_torch27.patch
if git -C "$DTS" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "overlay patch already applied"
else
  git -C "$DTS" apply "$PATCH"
fi
cp upstream/Config/energy_128.yaml "$DTS/Config/energy_128.yaml"
if [ "${SETUP_VENV:-0}" = 1 ]; then
  python3.10 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
echo "Diffusion-TS ready at $DTS (commit $COMMIT)."
echo "Next: put the four real datasets in $DTS/Data/datasets (see README), then: bash scripts/prepare_data.sh"
