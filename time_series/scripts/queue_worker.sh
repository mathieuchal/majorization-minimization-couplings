#!/bin/bash
# Pull-based job queue: each worker pops the first line of JOBS under flock and runs it on GPU until the file is empty.
# Start several workers per GPU (the research runs used 2-6 jobs per 48 GB GPU). To move a queued job elsewhere,
# delete its line; do not kill a running worker (each run checkpoints only at the end).
# Usage: bash scripts/queue_worker.sh jobs.txt <gpu> <worker id> [nice]      (run from time_series/)
JOBS=$1; GPU=$2; WID=$3; NICE=${4:-0}
export CUDA_VISIBLE_DEVICES=$GPU
while true; do
  CMD=$(flock "$JOBS.lock" bash -c "head -n 1 '$JOBS'; sed -i '1d' '$JOBS'")
  [ -z "$CMD" ] && break
  echo "[$(date -u +%FT%T)] w$WID START ${CMD:0:200}" >> "$JOBS.log"
  nice -n $NICE bash -c "$CMD"
  echo "[$(date -u +%FT%T)] w$WID END($?) ${CMD:0:200}" >> "$JOBS.log"
done
echo "[$(date -u +%FT%T)] w$WID EXIT" >> "$JOBS.log"
