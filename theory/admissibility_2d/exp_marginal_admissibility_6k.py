"""One-step arm of the marginal-admissibility comparison, extended to 6000 steps so that it
matches the flow-map arm (5 ReFlow rounds x 1200 steps, results/marginal_admissibility_v2.json).

Same trainers, seeds, batch and eval schedule as the 3000-step one-step arms of the earlier versions of this
experiment (only the step count changes; neither trainer has a step-dependent schedule, so the first 3000 steps
reproduce those histories). Paper (fig:admissibility, app:admissibility): "mm_coupling" is one-step MMC with the
attraction only; "drifting_w2" (W-Flow, Sinkhorn field) and "drifting_mmd" are scored on EMA weights here (the EMA
values quoted in app:admissibility); their raw-weight curves of the figure come from exp_marginal_admissibility_raw.py.

Each (target, method) pair runs as its own process:
  python exp_marginal_admissibility_6k.py --target moons --method drifting_mmd
then merge with
  python exp_marginal_admissibility_6k.py --merge
Produces results/marginal_admissibility_6k/{target}_{method}.json and
results/marginal_admissibility_6k.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from jko_couplings import Cfg, TARGETS, train_self_coupling, train_wflow
from admissibility_common import BATCH_A, SEEDS, TARGET_NAMES, aggregate

HERE = Path(__file__).parent
RESULTS = HERE / "results"
PARTS = RESULTS / "marginal_admissibility_6k"
CPU = torch.device("cpu")

STEPS = 6000
CFG = Cfg(quick=True, d2_steps=STEPS, d2_batch=BATCH_A, d2_eval_n=1024)
METHODS = ("mm_coupling", "drifting_w2", "drifting_mmd")


def run(target_name, method, seed):
    target_fn = TARGETS[target_name]
    if method == "mm_coupling":
        _, hist = train_self_coupling(target_fn, mode="hungarian", inner_steps=1, track_w2=True, cfg=CFG,
                                      device=CPU, eval_every=30, seed=seed, progress=False)
    else:
        _, hist = train_wflow(target_fn, potential=method.split("_")[1], track_w2=True, cfg=CFG,
                              device=CPU, eval_every=30, seed=seed, progress=False)
    return hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=TARGET_NAMES)
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--seed", type=int, help="run a single seed (raw history to {target}_{method}_s{seed}.json)")
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()

    if args.merge:
        def part(t, m):
            f = PARTS / f"{t}_{m}.json"
            if f.exists():
                return json.loads(f.read_text())
            return aggregate([json.loads((PARTS / f"{t}_{m}_s{s}.json").read_text()) for s in SEEDS])
        out = {t: {m: part(t, m) for m in METHODS} for t in TARGET_NAMES}
        (RESULTS / "marginal_admissibility_6k.json").write_text(json.dumps(out, indent=2))
        print("merged ->", RESULTS / "marginal_admissibility_6k.json")
        return

    torch.set_num_threads(1)
    PARTS.mkdir(parents=True, exist_ok=True)
    if args.seed is not None:
        t0 = time.time()
        hist = run(args.target, args.method, args.seed)
        (PARTS / f"{args.target}_{args.method}_s{args.seed}.json").write_text(json.dumps(hist))
        print(f"{args.target} {args.method} seed {args.seed}: {time.time() - t0:.0f}s, final W2 {hist['w2'][-1]:.4f}")
        return
    hists = []
    for seed in SEEDS:
        t0 = time.time()
        hists.append(run(args.target, args.method, seed))
        print(f"{args.target} {args.method} seed {seed}: {time.time() - t0:.0f}s, "
              f"final W2 {hists[-1]['w2'][-1]:.4f}", flush=True)
    (PARTS / f"{args.target}_{args.method}.json").write_text(json.dumps(aggregate(hists)))


if __name__ == "__main__":
    main()
