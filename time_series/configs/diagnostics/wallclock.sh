#!/usr/bin/env bash
# Wall-clock per training step of MMC variants vs OT-CFM: 1500 steps on ETTh, Energy and fMRI on one idle GPU, with the
# endpoint cost from step 0 (--fresh_warm 0); s/step over steps 500-1499 (analysis/collect.py, analysis/tables.py).
# Paper: app:ts "Wall-clock" (RTX A6000; two benchmark runs, research ids bench_plan and bench_plan_1129) and the
# "1.0-1.5x the wall-clock time of an OT-CFM step" of sec:exp-ts.
#   otcfm    OT-CFM (Hungarian on the CPU at every step)
#   a2048e5  MMC as in tab:ts (blocks of 2048, Euler-5 endpoints)
#   a256     blocks of 256, Euler-20 endpoints        a2048   blocks of 2048, Euler-20 endpoints
#   a256e5   blocks of 256, Euler-5 endpoints
# Usage: BENCH=bench_plan bash configs/diagnostics/wallclock.sh <gpu> otcfm a256 a2048 a2048e5
#        (paper: one run with otcfm a256 a256e5 a2048e5 -> BENCH=bench_plan, one with otcfm a256 a2048 a2048e5 ->
#        BENCH=bench_plan_1129; nothing else may run on the GPU)
set -euo pipefail
g=$1; shift
source "$(dirname "$0")/../../scripts/common.sh"
B=${BENCH:-bench_plan}
F="--method mmflow --fresh_pool 8192 --fresh_warm 0 --async_pool 1"
for arm in "$@"; do
  case $arm in
    otcfm) a="--method otcfm";;
    a256)  a="$F --block 256";;
    a1024) a="$F --block 1024";;
    a2048) a="$F --block 2048";;
    a256e5) a="$F --block 256 --refine_nfe 5";;
    a2048e5) a="$F --block 2048 --refine_nfe 5";;
    *) echo "unknown arm $arm"; exit 1;;
  esac
  for d in etth energy fmri; do
    o=$RUNS/$B/$d/$arm; rm -rf "$o"; mkdir -p "$o"
    CUDA_VISIBLE_DEVICES=$g $PY src/ts_mm.py --data $d --seed 0 --steps 1500 --nfe none --out "$o" $a > "$o/train.err" 2>&1
  done
done
