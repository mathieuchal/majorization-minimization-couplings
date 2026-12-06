#!/usr/bin/env bash
# Write every training-window file used in the paper (src/prepare_data.py): the six datasets at L = 24 and ETTh /
# Energy at L = 64, 128, 256. Needs <Diffusion-TS>/Data/datasets/{stock_data.csv, ETTh.csv, energy_data.csv, fMRI/}
# (Sines and MuJoCo are simulated; MuJoCo needs dm_control).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
for d in sines stocks etth mujoco energy fmri; do $PY src/prepare_data.py --data $d; done
for d in etth energy; do for L in 64 128 256; do $PY src/prepare_data.py --data $d --L $L; done; done
