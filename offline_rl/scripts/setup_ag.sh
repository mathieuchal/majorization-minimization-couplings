#!/bin/bash
# Advantage Guidance baseline (Zhou & Levine, "Reinforcement Learning via Advantage Guidance"): official implementation,
# github.com/zhouzypaul/advantage-guidance (MIT license), at the commit used for every AG run of the paper. No patch: the
# runs used the checkout unmodified; our protocol is set entirely by command-line flags (configs/ag_*.sh).
# Its environment comes from the repository's uv.lock (Python 3.11, jax 0.10.1, ogbench 1.2.1, mujoco 3.9.0); the
# paper's runs used uv 0.13.10. MuJoCo rendering needs EGL (Ubuntu: apt install libegl1 libegl-mesa0).
# Usage: bash scripts/setup_ag.sh [target_dir]   (default offline_rl/third_party/advantage-guidance)
set -e
COMMIT=f110819f7942511339c28fbdc0f468c2f1f39074
HERE=$(cd "$(dirname "$0")" && pwd)
AG_DIR=${1:-$HERE/../third_party/advantage-guidance}
if [ ! -d "$AG_DIR/.git" ]; then
  git clone https://github.com/zhouzypaul/advantage-guidance.git "$AG_DIR"
fi
git -C "$AG_DIR" checkout "$COMMIT"
cd "$AG_DIR"
uv sync
echo "AG ready in $(pwd) (.venv); launch with: bash scripts/launch.sh ag_S <workers_per_gpu> <gpus> $(pwd)"
