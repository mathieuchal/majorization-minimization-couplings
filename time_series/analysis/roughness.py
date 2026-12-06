"""Roughness of generated windows: the "Samples" paragraph of app:ts (RE-IMPLEMENTED for the release).

python analysis/roughness.py [--runs runs] [--seed 0]
Mean absolute second difference |x[t+1] - 2 x[t] + x[t-1]| over all windows, time steps and channels of a generated
set, divided by the same quantity on the real training windows (all in the [0, 1] scale of the benchmark), for
  MMC (one step): <runs>/repconf/<d>/mmrep_n256k4_s<seed>/fake_1s_d3.npy
  MMC (flow map): <runs>/pilot/<d>/b2048e5a_s<seed>/fake_nfe-3.npy
The script that produced the paper's numbers was not kept; this re-implementation reproduces them on the research
sample sets of seed 0 where checked (one step: Sines 23.3, Stocks 2.49, MuJoCo 25.8; flow map: 1.53 / 0.69 / 1.56).
"""
import argparse
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--seed", type=int, default=0)
cli = ap.parse_args()
DTS = Path(os.environ.get("DIFFUSION_TS_DIR", Path(__file__).resolve().parent.parent / "third_party" / "Diffusion-TS"))
STEMS = {"sines": "sine_ground_truth", "stocks": "stock_norm_truth", "etth": "etth_norm_truth",
         "mujoco": "mujoco_norm_truth", "energy": "energy_norm_truth", "fmri": "fMRI_norm_truth"}
SETS = {"one step": ("repconf", "mmrep_n256k4", "fake_1s_d3.npy"), "flow map": ("pilot", "b2048e5a", "fake_nfe-3.npy")}


def d2(x):
    return np.abs(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]).mean()


print(f"{'':8s}" + "".join(f"{k:>12s}" for k in SETS))
for d, stem in STEMS.items():
    ref = d2(np.load(DTS / "OUTPUT" / d / "samples" / f"{stem}_24_train.npy").astype(np.float64))
    cells = []
    for root, arm, f in SETS.values():
        x = np.load(Path(cli.runs) / root / d / f"{arm}_s{cli.seed}" / f).astype(np.float64)
        cells.append(f"{d2(x) / ref:12.2f}")
    print(f"{d:8s}" + "".join(cells))
