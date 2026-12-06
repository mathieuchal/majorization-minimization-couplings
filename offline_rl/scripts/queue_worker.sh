#!/bin/bash
# Pull-based job queue (the one used for every run of the paper): each worker pops the first line of the queue file
# (under flock) and runs it with bash from REPO, until the file is empty. Several workers can share a queue and a GPU.
# The queue file is consumed: launch from a copy of configs/jobs/<config>.txt (scripts/launch.sh makes one).
# Usage: bash scripts/queue_worker.sh <queue.txt> <gpu> <worker_id> [repo_dir]
#   repo_dir: mmc_fql/ (default) for MMC / FQL lines, the Advantage Guidance checkout for AG lines.
# Environment: RUNS (results root, default offline_rl/runs; expanded in the job lines), VENV (optional virtualenv to
# activate, e.g. the one with requirements.txt; AG lines call the checkout's own .venv/bin/python).
# Per-job stdout/stderr -> <queue>.d/<n>.log; start / end lines -> <queue>.log; failed lines -> <queue>.failed.
# OGBench datasets must be downloaded before starting several workers (concurrent first downloads race).
HERE=$(cd "$(dirname "$0")" && pwd)
JOBS=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); GPU=$2; WID=$3; REPO=${4:-$HERE/../mmc_fql}
export RUNS=${RUNS:-$(cd "$HERE/.." && pwd)/runs}
[ -n "$VENV" ] && source "$VENV/bin/activate"
export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.08 \
       OMP_NUM_THREADS=2 WANDB_MODE=offline MUJOCO_GL=egl
cd "$REPO"
mkdir -p "$JOBS.d"
while true; do
  CMD=$(flock "$JOBS.lock" bash -c "head -n 1 '$JOBS'; sed -i '1d' '$JOBS'")
  [ -z "$CMD" ] && break
  LOG="$JOBS.d/$(date +%s%N).log"
  echo "[$(date -u +%FT%T)] w$WID START $CMD -> $LOG" >> "$JOBS.log"
  bash -c "$CMD" > "$LOG" 2>&1
  RC=$?
  echo "[$(date -u +%FT%T)] w$WID END($RC) $CMD" >> "$JOBS.log"
  [ $RC -ne 0 ] && echo "$CMD" >> "$JOBS.failed"
done
