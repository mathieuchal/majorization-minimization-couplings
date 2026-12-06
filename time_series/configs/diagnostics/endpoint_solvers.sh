#!/usr/bin/env bash
# Endpoint solvers and plan sizes of the Minimize step, on the trained seed-0 MMC model at blocks of 256 / Euler-20
# (configs/appendix/mmc_block256_euler20.sh <data> 0): 8192 noise vectors, plans from Euler-k / dopri5 endpoints
# scored on the endpoints of the evaluation solver (dopri5 1e-5 to t = 0.95), and the matched cost per block size
# (ts_mm.py --diag_ends 1 -> diag_ends.json). Paper: app:ts "Endpoint solver and block size" (Euler-20 plans cost at
# most 0.3% more than the exact ones, Euler-5 at most 1.5%; dopri5 at 1e-3 needs 57-90 evaluations; blocks of 2048
# lower the matched cost by 28-67% (fMRI 3%) for 0.4-1.0 s per pool on 8 CPU threads).
# Usage: bash configs/diagnostics/endpoint_solvers.sh <data>
# Output: $RUNS/diag_ends/<data>/diag_ends.json
set -euo pipefail
D=$1
source "$(dirname "$0")/../../scripts/common.sh"
o=$RUNS/diag_ends/$D; mkdir -p "$o"
ln -sf "$(cd "$RUNS" && pwd)/conf/$D/fresh256a_s0/model.pt" "$o/model.pt"
$PY src/ts_mm.py --data "$D" --seed 0 --method mmflow --out "$o" --sample_only 1 --diag_ends 1 > "$o/diag.err" 2>&1
