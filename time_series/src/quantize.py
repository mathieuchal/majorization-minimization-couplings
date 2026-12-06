"""Snap discrete-valued channels of generated windows to the levels observed in the training windows.

python quantize.py --data energy --L 24 --src runs/p1/energy/otcfm_s0/fake_nfe-1.npy --dst runs/q_p1/energy/otcfm_s0/fake_nfe-1.npy
A channel is treated as discrete when the training windows take at most --max_levels distinct values on it
(Energy: `Appliances` (92 levels, 10 Wh grid) and `lights` (8 levels, 77% zeros); no ETTh channel qualifies).
Each generated value on such a channel is replaced by the nearest observed level: the time-series analogue of
rounding generated images to integer intensities. Values are in [0, 1], as written by ts_mm.py.
"""
import argparse
import os
from pathlib import Path

import numpy as np

STEMS = {"sines": "sine_ground_truth", "stocks": "stock_norm_truth", "etth": "etth_norm_truth",
         "mujoco": "mujoco_norm_truth", "energy": "energy_norm_truth", "fmri": "fMRI_norm_truth"}
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--L", type=int, default=24)
p.add_argument("--src", required=True)
p.add_argument("--dst", required=True)
p.add_argument("--max_levels", type=int, default=128)
args = p.parse_args()

run = args.data if args.L == 24 else f"{args.data}_{args.L}"
DTS = Path(os.environ.get("DIFFUSION_TS_DIR", Path(__file__).resolve().parent.parent / "third_party" / "Diffusion-TS"))  # $DIFFUSION_TS_DIR, default time_series/third_party/Diffusion-TS
real = np.load(DTS / "OUTPUT" / run / "samples" / f"{STEMS[args.data]}_{args.L}_train.npy")
fake = np.load(args.src).astype(np.float32)
snapped = []
for c in range(real.shape[2]):
    lv = np.unique(np.round(real[:, :, c], 6))
    if len(lv) > args.max_levels:
        continue
    i = np.clip(np.searchsorted(lv, fake[:, :, c]), 1, len(lv) - 1)
    lo, hi = lv[i - 1], lv[i]
    fake[:, :, c] = np.where(fake[:, :, c] - lo < hi - fake[:, :, c], lo, hi)
    snapped.append((c, len(lv)))
Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
np.save(args.dst, fake)
print("snapped channels (index, levels):", snapped)
