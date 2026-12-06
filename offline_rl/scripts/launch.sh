#!/bin/bash
# Copy a committed job list to ${RUNS}/queues/ and start queue workers on it in the background.
# Usage: bash scripts/launch.sh <config> <workers_per_gpu> <gpu_list> [repo_dir]
#   e.g. bash scripts/launch.sh mmc_S 6 0,1,2,3
#        AG_DIR=third_party/advantage-guidance; bash scripts/launch.sh ag_S 4 0,1,2,3 "$AG_DIR"
# The paper's runs used 4 to 8 workers per 48 GB GPU (XLA_PYTHON_CLIENT_MEM_FRACTION=0.08 per worker).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
CFG=$1; PER=$2; GPUS=$3; REPO=${4:-$HERE/../mmc_fql}
REPO=$(cd "$REPO" && pwd)
export RUNS=${RUNS:-$(cd "$HERE/.." && pwd)/runs}
SRC=$HERE/../configs/jobs/$CFG.txt
[ -f "$SRC" ] || { echo "no job list $SRC (run configs/$CFG.sh)"; exit 1; }
mkdir -p "$RUNS/queues"
Q=$RUNS/queues/$CFG.txt
[ -e "$Q" ] && { echo "$Q exists (a queue is live or finished): refusing to overwrite"; exit 1; }
cp "$SRC" "$Q"
w=0
for g in ${GPUS//,/ }; do
  for _ in $(seq 1 "$PER"); do
    nohup bash "$HERE/queue_worker.sh" "$Q" "$g" "$w" "$REPO" > /dev/null 2>&1 &
    w=$((w + 1))
  done
done
echo "$w workers on $Q (log: $Q.log)"
