#!/usr/bin/env bash
# End time of the adaptive sampler, on the OT-CFM model of fMRI, seed 0 (configs/tab_ts/otcfm.sh fmri 0). Paper:
# app:ts "Sampling" ("on fMRI, OT-CFM scores .065 with 100 Euler steps, .338 with dopri5 to t = 0.999, and .061 to
# t = 0.95"): the Euler-100 set is fake_nfe100.npy of the training run; this script adds dopri5 (rtol = atol = 1e-5)
# to t = 0.999 (tag 0) and to t = 0.95 (tag 095), both with the research code's evaluation seeding (offset 0; the
# tag-095 set is the same sampler and noise as the -1 set, which the research run scored .032 in a separate
# evaluation: the discriminative score of a single set is noisy on fMRI).
# Usage: bash configs/diagnostics/sampler_end_time.sh
set -euo pipefail
source "$(dirname "$0")/../../scripts/common.sh"
OUT=$RUNS/p1/fmri/otcfm_s0
ARGS=(--data fmri --seed 0 --method otcfm)
[ -f "$OUT/fake_nfe0.npy" ] || $PY src/ts_mm.py --out "$OUT" "${ARGS[@]}" --sample_only 1 --nfe none --ode dopri5 \
  --sample_seed_offset 0 > "$OUT/ode0.err" 2>&1
[ -f "$OUT/fake_nfe095.npy" ] || $PY src/ts_mm.py --out "$OUT" "${ARGS[@]}" --sample_only 1 --nfe none --ode dopri5 \
  --t_end 0.95 --ode_tag 095 --sample_seed_offset 0 > "$OUT/ode095.err" 2>&1
for k in 0 095; do evalset "$OUT/fake_nfe$k.npy" fmri 24 disc,cfid,corr; done
