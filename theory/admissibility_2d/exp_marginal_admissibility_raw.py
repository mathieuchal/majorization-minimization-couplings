"""Soft-branch one-step arms of the 2D admissibility figure (fig:admissibility, one-step column), scored on RAW weights.

The arms of exp_marginal_admissibility_6k.py ("drifting_w2" = W-Flow with the Sinkhorn
field, "drifting_mmd" = drifting with the MMD field) were evaluated on an EMA copy of
the weights (decay 0.999, initialised at the init weights). Its ~1000-step lag dominates
their first ~2000 steps, while one-step MMC (attraction only) is scored on raw weights.
This script reruns them with ema_decay=None (every eval on the raw model); all other
settings (trainer, seeds, batch, steps, eval schedule, W2 estimate) are unchanged.

One process per (target, method, seed):
  python exp_marginal_admissibility_raw.py --target moons --method drifting_mmd --seed 0 --device cuda
then
  python exp_marginal_admissibility_raw.py --merge
Writes results/marginal_admissibility_raw/{target}_{method}_raw_s{seed}.json and
results/marginal_admissibility_raw.json (keys drifting_w2_raw, drifting_mmd_raw).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from jko_couplings import TARGETS, train_wflow
from exp_marginal_admissibility_6k import CFG, SEEDS, TARGET_NAMES
from admissibility_common import aggregate

HERE = Path(__file__).parent
RESULTS = HERE / "results"
PARTS = RESULTS / "marginal_admissibility_raw"
METHODS = ("drifting_w2", "drifting_mmd")


def run(target_name, method, seed, device):
    _, hist = train_wflow(TARGETS[target_name], potential=method.split("_")[1], track_w2=True, cfg=CFG,
                          device=device, eval_every=30, seed=seed, progress=False, ema_decay=None)
    return hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=TARGET_NAMES)
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()

    if args.merge:
        out = {t: {f"{m}_raw": aggregate([json.loads((PARTS / f"{t}_{m}_raw_s{s}.json").read_text())
                                          for s in SEEDS]) for m in METHODS} for t in TARGET_NAMES}
        (RESULTS / "marginal_admissibility_raw.json").write_text(json.dumps(out, indent=2))
        print("merged ->", RESULTS / "marginal_admissibility_raw.json")
        return

    torch.set_num_threads(1)
    PARTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hist = run(args.target, args.method, args.seed, torch.device(args.device))
    hist["config"] = dict(ema_decay=None, device=args.device, steps=CFG.d2_steps, batch=CFG.d2_batch)
    (PARTS / f"{args.target}_{args.method}_raw_s{args.seed}.json").write_text(json.dumps(hist))
    print(f"{args.target} {args.method} raw seed {args.seed}: {time.time() - t0:.0f}s, "
          f"final W2 {hist['w2'][-1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
