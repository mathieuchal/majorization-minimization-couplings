"""Extract a small plotting bundle for the time-series sample figure (fig:ts-flow).

python analysis/extract_fig_samples.py [--runs runs] [--out figures_out/ts_samples]
  -> <out>/figsamples_<d>.npz, <out>/figsamples_meta.json; then analysis/make_fig_ts_flow_samples.py

Real: the Diffusion-TS training windows used as the evaluation reference (ts_eval.py), in [0, 1].
MMC flow map: <runs>/pilot/<d>/b2048e5a_s0/fake_nfe-3.npy (tab:ts row; accurate solver ada95, eval-noise stream).
MMC one step: <runs>/repconf/<d>/mmrep_n256k4_s0/fake_1s_d3.npy (tab:ts "MMC (one step)" row, first draw).
Both generated sets are saved in [0, 1] by ts_mm.py, like the reference. Seed 0 of each arm; windows drawn at random
(numpy default_rng(0), no selection). Stores every channel of the drawn windows plus per-step real quantiles.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs", help="run root written by the configs (default: runs, relative to cwd)")
ap.add_argument("--out", default="figures_out/ts_samples")
cli = ap.parse_args()
DTS = Path(os.environ.get("DIFFUSION_TS_DIR", Path(__file__).resolve().parent.parent / "third_party" / "Diffusion-TS")) / "OUTPUT"
RUNS = Path(cli.runs)
OUT = Path(cli.out)
OUT.mkdir(parents=True, exist_ok=True)
STEMS = {"sines": "sine_ground_truth", "stocks": "stock_norm_truth", "etth": "etth_norm_truth",
         "mujoco": "mujoco_norm_truth", "energy": "energy_norm_truth", "fmri": "fMRI_norm_truth"}
N_SHOW = 8
out = {}
for d, stem in STEMS.items():
    real = np.load(DTS / d / "samples" / f"{stem}_24_train.npy").astype(np.float32)
    flow = np.load(RUNS / "pilot" / d / "b2048e5a_s0" / "fake_nfe-3.npy").astype(np.float32)
    one = np.load(RUNS / "repconf" / d / "mmrep_n256k4_s0" / "fake_1s_d3.npy").astype(np.float32)
    rng = np.random.default_rng(0)
    pick = {k: a[rng.choice(len(a), N_SHOW, replace=False)] for k, a in (("real", real), ("flow", flow), ("one", one))}
    q = {k: np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0) for k, a in (("real", real), ("flow", flow), ("one", one))}
    out[d] = dict(shape={k: list(a.shape) for k, a in (("real", real), ("flow", flow), ("one", one))},
                  range={k: [float(a.min()), float(a.max())] for k, a in (("real", real), ("flow", flow), ("one", one))})
    np.savez_compressed(OUT / f"figsamples_{d}.npz", **{f"win_{k}": v for k, v in pick.items()},
                        **{f"q_{k}": v for k, v in q.items()})
    print(d, out[d], flush=True)
json.dump(out, open(OUT / "figsamples_meta.json", "w"), indent=1)
