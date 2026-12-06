#!/bin/bash
# After configs bc_pretrain_S / bc_pretrain_C: link each dataset's pre-trained behavior model (actor_bc_500000.pkl, seed 0)
# to the path that the MMC job lines load with --agent.ag_prop_ckpt:
#   ${RUNS}/bc_pre/<dataset>.pkl     (setting S: mmc_S, mmc_S_cosine_no_recentring, mmc_S_recentring_cosine)
#   ${RUNS}/bc_pre/<dataset>_h5.pkl  (setting C: mmc_C)
# One model per dataset serves its five tasks (OGBench tasks of a dataset share the data and differ in reward only).
HERE=$(cd "$(dirname "$0")" && pwd)
RUNS=${RUNS:-$(cd "$HERE/.." && pwd)/runs}
mkdir -p "$RUNS/bc_pre"
for e in cube-single scene puzzle-3x3 antmaze-large; do
  for s in S C; do
    f=$(ls "$RUNS"/bc_pretrain_$s/$e/fql/*/sd000_*/actor_bc_500000.pkl 2>/dev/null | tail -1)
    dst=$RUNS/bc_pre/$e$([ $s = C ] && echo _h5).pkl
    if [ -n "$f" ]; then ln -sf "$f" "$dst"; echo "$dst -> $f"; else echo "missing: bc_pretrain_$s / $e"; fi
  done
done
