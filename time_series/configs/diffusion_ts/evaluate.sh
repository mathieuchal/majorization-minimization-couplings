#!/usr/bin/env bash
# Evaluate an official Diffusion-TS sample set (configs/diffusion_ts/official.sh) with the same metric code as our
# models. L = 24: the set is linked as $RUNS/p1/<name>/diffts_s0/fake_nfe<T>.npy (T = the config's sampling_timesteps)
# and scored on disc, pred, cfid, corr; Energy also snapped ($RUNS/q_p1/energy/diffts_s0, disc, cfid, corr).
# energy_128: raw and snapped sets in $RUNS/edev/energy_L128/diffts_s0 and $RUNS/q_edev/energy_L128/diffts_s0, plus
# the median nearest-neighbour MSE (per dimension) of 1000 snapped samples to the training windows (nn.txt).
# Usage: bash configs/diffusion_ts/evaluate.sh <name>      (same names as official.sh)
set -euo pipefail
N=$1
source "$(dirname "$0")/../../scripts/common.sh"
DTS=${DIFFUSION_TS_DIR:-$TS_DIR/third_party/Diffusion-TS}
if [ "$N" != energy_128 ]; then
  T=$(grep sampling_timesteps "$DTS/Config/$N.yaml" | awk '{print $2}')
  o=$RUNS/p1/$N/diffts_s0; mkdir -p "$o"
  ln -sf "$(cd "$DTS" && pwd)/OUTPUT/$N/ddpm_fake_$N.npy" "$o/fake_nfe$T.npy"
  evalset "$o/fake_nfe$T.npy" "$N" 24 disc,pred,cfid,corr
  [ "$N" = energy ] && snapeval "$o/fake_nfe$T.npy" "$RUNS/q_p1/energy/diffts_s0" energy 24 disc,cfid,corr
else
  f=$(ls "$(cd "$DTS" && pwd)"/OUTPUT/energy_128/ddpm_fake_*.npy | head -1)
  o=$RUNS/edev/energy_L128/diffts_s0; q=$RUNS/q_edev/energy_L128/diffts_s0; mkdir -p "$o" "$q"
  ln -sf "$f" "$o/fake_nfe1000.npy"
  evalset "$o/fake_nfe1000.npy" energy 128 disc,cfid,corr
  snapeval "$o/fake_nfe1000.npy" "$q" energy 128 disc,cfid,corr
  REAL="$DTS/OUTPUT/energy_128/samples/energy_norm_truth_128_train.npy" FAKE="$q/fake_nfe1000.npy" $PY - <<'PY' > "$q/nn.txt"
import os
import numpy as np, torch
R = np.load(os.environ["REAL"]).astype(np.float32)
F = np.load(os.environ["FAKE"]).astype(np.float32)
Rt = torch.tensor(R.reshape(len(R), -1)).cuda(); qi = np.random.RandomState(0).choice(len(F), 1000, replace=False)
Q = torch.tensor(F[qi].reshape(1000, -1)).cuda()
print("diffts NN-to-train median", round(float((torch.cdist(Q, Rt) ** 2 / Rt.shape[1]).min(1).values.median()), 4))
PY
fi
exit 0
