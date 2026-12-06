"""One-step MMC with repulsion (debiased Majorize step, eq. (debiased) / Algorithm 1 of the arXiv draft)
on the 2D suite of fig:admissibility (checkerboard, 8gaussians, moons). The paper uses --m 1 (the default is 4).

Same protocol as the one-step arms of exp_marginal_admissibility_6k.py: DirectMap (3x128 ReLU MLP), z ~ N(0, I_2),
Adam lr 1e-3, B = 256 outputs per step, one gradient step per outer step (J = 1), 6000 steps, seeds 0-4,
W2(nu_k, p1) every 30 steps by exact assignment between 1024 generated and 1024 fresh data points.

Per step (Algorithm 1, one-step branch):
  x_i = T(z_i), i <= B;  y_{1:Bm} ~ p1;  x'_{1:Bm} = T(z'), z' ~ p0 (no gradient)
  sigma = exact assignment of the y to the x_i with capacity m;  tau = same rule for the x'
  loss = mean_i || x_i - sg(x_i + ybar_i - xbar'_i) ||^2  (gradient of eq. (debiased) for the l2 cost)
The exact capacity-m assignment is the Hungarian algorithm on the outputs replicated m times.
Without the repulsion term and with m = 1 this is exactly the hard MMC arm (train_self_coupling, mode hungarian).
W2 is logged for the raw weights ("w2_raw") and for an EMA copy (decay 0.999, as the drifting arms; "w2").

  python exp_marginal_admissibility_repulsion.py --target moons --m 4 --seed 0
  python exp_marginal_admissibility_repulsion.py --merge
-> results/marginal_admissibility_repulsion/{target}_m{m}_s{seed}.json, results/marginal_admissibility_repulsion.json
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from jko_couplings import TARGETS, set_seed
from jko_couplings.metrics import w2_exact
from jko_couplings.models.toy2d import DirectMap

HERE = Path(__file__).parent
RESULTS = HERE / "results"
PARTS = RESULTS / "marginal_admissibility_repulsion"
TARGET_NAMES = ["checkerboard", "8gaussians", "moons"]
SEEDS = [0, 1, 2, 3, 4]
STEPS, B, EVAL_EVERY, EVAL_N, LR, EMA = 6000, 256, 30, 1024, 1e-3, 0.999


def partner_means(x: torch.Tensor, pool: torch.Tensor, m: int) -> torch.Tensor:
    """Exact assignment of the B*m pool points to the B outputs, m each; returns the mean of each output's partners."""
    C = torch.cdist(x, pool).pow(2).cpu().numpy()                 # [B, Bm]
    rows, cols = linear_sum_assignment(np.repeat(C, m, axis=0))   # outputs replicated m times: square Bm x Bm
    owner = torch.as_tensor(rows // m)
    means = torch.zeros_like(x).index_add_(0, owner, pool[torch.as_tensor(cols)])
    return means / m


def run(target_name: str, m: int, seed: int) -> dict:
    target_fn = TARGETS[target_name]
    set_seed(seed)
    model = DirectMap(in_dim=2)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    hist = {"step": [], "w2": [], "w2_raw": [], "force": []}
    for step in range(1, STEPS + 1):
        z = torch.randn(B, 2)
        y = target_fn(B * m)
        x = model(z)
        with torch.no_grad():
            xp = model(torch.randn(B * m, 2))
            force = partner_means(x.detach(), y, m) - partner_means(x.detach(), xp, m)   # ybar_i - xbar'_i
            target = x.detach() + force
        opt.zero_grad()
        F.mse_loss(x, target).backward()
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.mul_(EMA).add_(p, alpha=1 - EMA)
        if step % EVAL_EVERY == 0 or step == 1:
            with torch.no_grad():
                zz = torch.randn(EVAL_N, 2)
                real = target_fn(EVAL_N)
                hist["step"].append(step)
                hist["w2"].append(w2_exact(ema(zz), real))
                hist["w2_raw"].append(w2_exact(model(zz), real))
                hist["force"].append(force.pow(2).sum(1).mean().item())
    return hist


def aggregate(histories, key):
    arr = np.array([h[key] for h in histories])
    sem = arr.std(axis=0, ddof=1) / np.sqrt(len(arr))
    return {"x": histories[0]["step"], "mean": arr.mean(0).tolist(), "ci95": (1.96 * sem).tolist(),
            "all_seeds_w2": arr.tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=TARGET_NAMES)
    p.add_argument("--m", type=int, default=4)
    p.add_argument("--seed", type=int)
    p.add_argument("--merge", action="store_true")
    a = p.parse_args()
    if a.merge:
        out = {}
        for f in sorted(PARTS.glob("*_m*_s*.json")):
            t, mm, s = f.stem.rsplit("_", 2)
            out.setdefault(t, {}).setdefault(mm, []).append(json.loads(f.read_text()))
        res = {t: {f"mmc_repulsion_{mm}{suf}": aggregate(h, key) for mm, h in d.items()
                   for key, suf in (("w2", ""), ("w2_raw", "_raw"))} for t, d in out.items()}
        for t, d in res.items():
            for k, r in d.items():
                print(f"{t:13s} {k:28s} seeds={len(r['all_seeds_w2'])}  final {r['mean'][-1]:.4f}")
        (RESULTS / "marginal_admissibility_repulsion.json").write_text(json.dumps(res, indent=1))
        return
    torch.set_num_threads(1)
    PARTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hist = run(a.target, a.m, a.seed)
    (PARTS / f"{a.target}_m{a.m}_s{a.seed}.json").write_text(json.dumps(hist))
    print(f"{a.target} m={a.m} seed {a.seed}: {time.time() - t0:.0f}s, W2 ema {hist['w2'][-1]:.4f} "
          f"raw {hist['w2_raw'][-1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
