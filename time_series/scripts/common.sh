#!/usr/bin/env bash
# Shared steps of the per-arm configs (sourced by configs/*/*.sh, not run directly). Every step is skipped when its
# output exists, as in the research job lines, so an interrupted job can be relaunched as is.
# Environment: PYTHON (default python), RUNS (run root, default runs/ inside time_series/), DIFFUSION_TS_DIR
# (default time_series/third_party/Diffusion-TS), CUDA_VISIBLE_DEVICES (one GPU per job).
TS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$TS_DIR"
PY=${PYTHON:-python}
RUNS=${RUNS:-runs}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}  # without it, CPU-bound steps crawl

# train OUT ARG... : train one model (python src/ts_mm.py --out OUT ARG...), then write the Euler sets of --nfe
train() {
  local out=$1; shift
  mkdir -p "$out"
  [ -f "$out/model.pt" ] || $PY src/ts_mm.py --out "$out" "$@" > "$out/train.err" 2>&1
}

# ada95 OUT TAG OFFSET ARG... : the accurate sampler of the flows from the saved EMA: dopri5 (rtol = atol = 1e-5) to
#   t = 0.95, then the x-prediction; evaluation noise seeded with seed + OFFSET -> OUT/fake_nfe<TAG>.npy, mean NFE in
#   OUT/ode_nfe<TAG>.json. Tags used in the paper: -3 (OFFSET 1000003) and -4 (OFFSET 2000003), two independent
#   draws. Tag -1 (OFFSET 0) re-creates the research code's first ada95 sets, read by tab:ts-ablation, tab:ts-snap
#   and tab:ts-long: their noise is the first draw after seeding with the training seed, so for the persistent-bank
#   and teacher-based arms it overlaps the bank / teacher-pair noise (see README, "Evaluation-noise overlap").
ada95() {
  local out=$1 tag=$2 off=$3; shift 3
  [ -f "$out/fake_nfe$tag.npy" ] || $PY src/ts_mm.py --out "$out" "$@" --sample_only 1 --nfe none --ode dopri5 \
    --t_end 0.95 --ode_tag "$tag" --sample_seed_offset "$off" > "$out/ode$tag.err" 2>&1
}

# evalset FILE DATA L METRICS : official Diffusion-TS metrics, 5 iterations each -> FILE.metrics.json
evalset() {
  local f=$1 d=$2 L=$3 m=$4
  [ -f "$f.metrics.json" ] || $PY src/ts_eval.py --data "$d" --L "$L" --fake "$f" --metrics "$m" > "$f.evallog" 2>&1
}

# snapeval FILE QDIR DATA L METRICS : snap the discrete channels (Energy: lights, Appliances) to their observed
#   levels (src/quantize.py) into QDIR/<same name>, then evaluate the snapped set
snapeval() {
  local f=$1 q=$2 d=$3 L=$4 m=$5
  mkdir -p "$q"
  $PY src/quantize.py --data "$d" --L "$L" --src "$f" --dst "$q/$(basename "$f")" > /dev/null
  evalset "$q/$(basename "$f")" "$d" "$L" "$m"
}

# wait_for FILE : block until FILE exists (ReFlow and distillation wait for the same-seed OT-CFM teacher)
wait_for() {
  until [ -f "$1" ]; do sleep 60; done
}
