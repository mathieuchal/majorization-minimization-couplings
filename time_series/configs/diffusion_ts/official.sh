#!/usr/bin/env bash
# Official Diffusion-TS, one seed (its main.py defaults, seed 12345): training, then unconditional sampling from the
# last milestone. Paper: app:ts "To check the evaluation pipeline, we re-ran the official Diffusion-TS code with one
# seed" (L = 24, six datasets); tab:ts-snap "Diffusion-TS" (Energy, L = 24, snapped); "Discrete channels of Energy"
# (L = 24: .126 -> .131 snapped; L = 128: .174 -> .299). Evaluation: configs/diffusion_ts/evaluate.sh <name>.
# Usage: bash configs/diffusion_ts/official.sh <name>
#   name: sines stocks etth mujoco energy fmri (Config/<name>.yaml) | energy_128 (Config/energy_128.yaml, added by
#   setup.sh: the Energy config with seq_length / window 128)
# Output (inside the Diffusion-TS clone): OUTPUT/<name>/ddpm_fake_<name>.npy, logs/<name>_{train,sample}.log
set -euo pipefail
N=$1
source "$(dirname "$0")/../../scripts/common.sh"
DTS=${DIFFUSION_TS_DIR:-$TS_DIR/third_party/Diffusion-TS}
cd "$DTS"
mkdir -p logs
$PY main.py --name "$N" --config_file "Config/$N.yaml" --gpu 0 --train > "logs/${N}_train.log" 2>&1
$PY main.py --name "$N" --config_file "Config/$N.yaml" --gpu 0 --sample 0 --milestone 10 > "logs/${N}_sample.log" 2>&1
touch "logs/$N.done"
