"""Variance floor of the fresh mini-batch coupling vs the plan size n (paper: fig:floor, tab:floor, app:floor).

Question: how does the floor E_{p0}[Var_pi(x | z)] of the vanilla fresh mini-batch coupling shrink
with the mini-batch (plan) size n, and does a power law Var ~ n^{-2/d} identify an intrinsic
dimension d per dataset?

--mode train: one-step class-conditional generator T(z, y), Adam lr 1e-3, a fixed budget of --steps
updates (default 10k: on the 25k-step MNIST runs at n = 26 and 500 the 1k-step mean attraction moves
< 0.5% per 1k steps after ~5k steps and is within 1.5% of its 25k value at 10k). Every step, per
class, m = ceil(26 / n) independent blocks of n fresh noises and n fresh train images, an exact plan
(Hungarian / network simplex) on each block with the current outputs, and one gradient step on
B = 256 matched pairs (25 or 26 per class, drawn from the class's m n pairs): batch, lr and steps
are the same for every n, only the coupling changes. Loss = attraction = per-pixel squared error to
the matched image (no repulsion). At the end, the floor estimate below on the final model, with
blocks of the same n.

Estimate: per class, fixed probes z; for each of --draws draws the
rest of the block (n - P other noises, n images) is redrawn and solved, and the image matched to
each probe recorded. P probes share a block (default P = max(1, n // 32): ~3% of the block held
fixed; checked against P = 1 with --mode estimate). Reported per pixel:
  cond_var  E_z Var_m x_m(z)            fit_gap  E_z ||T(z) - mean_m x_m(z)||^2 - cond_var / M
  matched   E_z,m ||T(z) - x_m(z)||^2   (= cond_var + fit_gap: the expected attraction)
and the independent floor E_y Var(p1 | y) (the n = 1 value).

--mode data: no generator: the mini-batch plan between two independent samples of the data itself
(probe = a test image; its block = n - 1 train images of its class from half A of the class; the
targets = n train images from the disjoint half B). The dataset's own reference curve.
--mode estimate: the estimate alone, on a saved generator (--model); with --pool-frac f < 1 the blocks
are drawn from a random fraction f of each class (finite-pool correction of the trained floors: run
at f = 1/2 and 1/4 on every final model, see make_fig_floor_scaling.py).

usage: python exp_floor_scaling.py --dataset mnist --n 64 --seed 0
       python exp_floor_scaling.py --mode data --dataset cifar10 --n 4 8 16 32 64 128 256 512 1024 2048
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent), str(HERE)]
import mnist_common as E    # noqa: E402  (FastMNIST, DirectFlatNetLatent, ARCHS)

CIFAR_ROOT = Path(os.environ.get("FLOOR_CIFAR_ROOT", HERE.parent / "data"))     # torchvision CIFAR-10 root
B = 256                 # gradient batch (pairs per step), as in the comparison figure
CHUNK = 4096            # forward chunk (GroupNorm only: chunking is exact)


class FastCIFAR10:
    """CIFAR-10 as device tensors in [-1, 1]; same interface as E.FastMNIST (split[name] = x, y, by)."""

    def __init__(self, root, device):
        import torchvision
        self.split = {}
        for name, train in (("train", True), ("test", False)):
            ds = torchvision.datasets.CIFAR10(root=str(root), train=train, download=False)
            x = torch.as_tensor(ds.data).permute(0, 3, 1, 2).float().div(255.0).sub(0.5).div(0.5)
            y = torch.as_tensor(ds.targets).long()
            self.split[name] = (x.to(device), y.to(device), [np.where(y.numpy() == c)[0] for c in range(10)])


class FastNpz:
    """A dataset converted by prep_floor_datasets.py (uint8 [N, 3, 32, 32] + labels in
    $FLOOR_DATA/<name>_{train,test}.npz) as device tensors in [-1, 1]; classes = the label values
    (CelebA: a single class, unconditional)."""

    def __init__(self, name, device):
        root = Path(os.environ.get("FLOOR_DATA", HERE.parent / "data"))
        self.split = {}
        for split in ("train", "test"):
            f = np.load(root / f"{name}_{split}.npz")
            y = f["y"].astype(np.int64)
            x = torch.as_tensor(f["x"]).float().div(255.0).sub(0.5).div(0.5)
            self.split[split] = (x.to(device), torch.as_tensor(y).to(device),
                                 [np.where(y == c)[0] for c in range(int(y.max()) + 1)])


class FlatNetRGB(E.DirectFlatNetLatent):
    """DirectFlatNetLatent (the MNIST flat64x8 generator) on a size x size canvas, out_ch channels."""

    def __init__(self, channels=64, n_blocks=8, z_dim=128, size=32, out_ch=3):
        super().__init__(channels=channels, n_blocks=n_blocks, z_dim=z_dim)
        self.canvas = nn.Parameter(torch.randn(channels, size, size) * 0.02)
        self.outc = nn.Conv2d(channels, out_ch, 3, padding=1)


DATASETS = {    # name: (loader, generator factory, z_dim)
    "mnist": (lambda dev: E.FastMNIST(E.DATA_ROOT, dev), lambda: E.ARCHS["flat64x8"](32), 32),
    "cifar10": (lambda dev: FastCIFAR10(CIFAR_ROOT, dev), lambda: FlatNetRGB(64, 8, 128), 128),
    "svhn": (lambda dev: FastNpz("svhn", dev), lambda: FlatNetRGB(64, 8, 128), 128),
    "celeba32": (lambda dev: FastNpz("celeba32", dev), lambda: FlatNetRGB(64, 8, 128), 128),
    # ImageNet 32x32 (prep_imagenet32.py): 1.28M train images, unconditional (one class), val = test
    "imagenet32": (lambda dev: FastNpz("imagenet32", dev), lambda: FlatNetRGB(64, 8, 128), 128),
}


def solve(C):
    """Exact assignment on a square cost matrix: row i -> column out[i] (Hungarian, scipy; same
    plans as a network-simplex solve of the same transport problem, and 3x faster at n = 1024: 7 ms vs 24 ms)."""
    return linear_sum_assignment(C)[1]


def fwd(model, z, y):
    return torch.cat([model(z[i:i + CHUNK], y[i:i + CHUNK]) for i in range(0, z.shape[0], CHUNK)])


def sqd(a, b):
    """[G, n, D] x [G, n, D] -> [G, n, n] squared distances, float64 on the host."""
    return torch.cdist(a, b).pow(2).cpu().numpy().astype(np.float64)


@torch.no_grad()
def indep_floor(data):
    """E_y tr Cov(p1 | y) / D on the train split (per-pixel units): the n = 1 floor."""
    x, _, by = data.split["train"]
    return float(np.mean([class_var(x, b) for b in by]) / x[0].numel())


def class_var(x, b, chunk=100_000):
    """tr Cov of x[b] (population); classes > chunk images (ImageNet 32x32: 1.28M) in float64 chunks, no full copy."""
    if len(b) <= chunk:
        return x[torch.as_tensor(b, device=x.device)].flatten(1).var(0, unbiased=False).sum().item()
    s1 = s2 = 0.0
    for i in range(0, len(b), chunk):
        xb = x[torch.as_tensor(b[i:i + chunk], device=x.device)].flatten(1).double()
        s1, s2 = s1 + xb.sum(0), s2 + xb.pow(2).sum(0)
    m = s1 / len(b)
    return (s2 / len(b) - m * m).sum().item()


def train(data, model, n, steps, seed, device, zd, log, pool):
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x_all, _, by = data.split["train"]
    K = len(by)                                             # classes (10; CelebA: 1)
    m = max(1, -(-(-(-B // K)) // n))                       # blocks per class: >= ceil(B / K) pairs per class
    M = K * m                                               # blocks per step
    yb = torch.arange(K, device=device).repeat_interleave(m * n)
    attr, t0 = [], time.time()
    for step in range(1, steps + 1):
        idx = np.concatenate([rng.choice(by[c], m * n, replace=False) for c in range(K)])
        xb = x_all[torch.as_tensor(idx, device=device)]                      # class-major, blocks of n
        zb = torch.randn(M * n, zd, generator=g).to(device)
        with torch.no_grad():
            C = sqd(fwd(model, zb, yb).flatten(1).view(M, n, -1), xb.flatten(1).view(M, n, -1))
        cols = list(pool.map(solve, C)) if n >= 128 else [solve(c) for c in C]
        perm = (np.asarray(cols) + np.arange(M)[:, None] * n).reshape(-1)    # atom i -> image perm[i]
        cnt = np.full(K, B // K)
        cnt[rng.choice(K, B % K, replace=False)] += 1
        sel = np.concatenate([c * m * n + rng.choice(m * n, cnt[c], replace=False) for c in range(K)])
        st = torch.as_tensor(sel, device=device)
        loss = (model(zb[st], yb[st]) - xb[torch.as_tensor(perm[sel], device=device)]).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        attr.append(loss.item())
        if step % 500 == 0:
            log(f"step {step} attr={np.mean(attr[-500:]):.4f} ({time.time() - t0:.0f}s)")
    return np.asarray(attr), time.time() - t0


@torch.no_grad()
def estimate(data, n, probes, draws, P, seed, device, pool, model=None, zd=None, pool_frac=1.0):
    """Floor of the mini-batch plan with blocks of n per class (model=None: the data-data plan;
    pool_frac < 1: only that fraction of each half is drawn from, to test the finite-pool effect)."""
    rng = np.random.default_rng(1000 + seed)
    g = torch.Generator().manual_seed(1000 + seed)
    x_all, _, by = data.split["train"]
    x_te, _, by_te = data.split["test"]
    D = x_all[0].numel()
    G = -(-probes // P)                                     # probe groups (one block each per draw)
    out = {k: [] for k in ("cond_var", "fit_gap", "matched")}
    for c in range(len(by)):
        if model is None:                                   # disjoint halves: sources A, targets Bh
            h = rng.permutation(by[c])
            A, Bh = h[: h.size // 2], h[h.size // 2:]
            A, Bh = A[: int(pool_frac * A.size)], Bh[: int(pool_frac * Bh.size)]
            tp = x_te[torch.as_tensor(rng.choice(by_te[c], G * P, replace=False), device=device)].flatten(1)
        else:                                               # pool_frac < 1: a random part of the class
            A = Bh = by[c] if pool_frac >= 1 else rng.permutation(by[c])[: int(pool_frac * by[c].size)]
            tp = model(torch.randn(G * P, zd, generator=g).to(device),
                       torch.full((G * P,), c, device=device)).flatten(1)
        matched = torch.empty(draws, G * P, D, device=device)
        for d in range(draws):
            ti = np.stack([rng.choice(Bh, n, replace=False) for _ in range(G)]).reshape(-1)
            img = x_all[torch.as_tensor(ti, device=device)].flatten(1).view(G, n, D)
            if model is None:
                oi = np.stack([rng.choice(A, n - P, replace=False) for _ in range(G)]).reshape(-1)
                other = x_all[torch.as_tensor(oi, device=device)].flatten(1).view(G, n - P, D)
            else:
                zo = torch.randn(G * (n - P), zd, generator=g).to(device)
                other = fwd(model, zo, torch.full((zo.shape[0],), c, device=device)).flatten(1).view(G, n - P, D)
            C = sqd(torch.cat([tp.view(G, P, D), other], 1), img)                # probes first
            cols = list(pool.map(solve, C)) if n >= 128 and G > 1 else [solve(Cg) for Cg in C]
            for gi in range(G):
                matched[d, gi * P:(gi + 1) * P] = img[gi, torch.as_tensor(cols[gi][:P], device=device)]
        mean = matched.mean(0)
        cv = (matched - mean).pow(2).sum(0).div(draws - 1).mean(-1)             # per probe
        out["cond_var"].append(cv)
        out["fit_gap"].append((tp - mean).pow(2).mean(-1) - cv / draws)
        out["matched"].append((matched - tp[None]).pow(2).mean(-1).mean(0))
    r = {k: torch.cat(v).cpu().numpy() for k, v in out.items()}
    return {k: (float(v.mean()), float(v.std() / np.sqrt(v.size))) for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["train", "data", "estimate"], default="train")
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="mnist")
    ap.add_argument("--n", type=int, nargs="+", required=True, help="plan size per class (data: several)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--probes", type=int, default=None, help="probes per class (default 640 / classes)")
    ap.add_argument("--draws", type=int, default=64, help="redrawn blocks per probe")
    ap.add_argument("--P", type=int, default=None, help="probes per block (default max(1, n // 32))")
    ap.add_argument("--pool-frac", type=float, default=1.0,
                    help="fraction of the image pool used (data: of each half; estimate: of the class)")
    ap.add_argument("--model", default=None, help="--mode estimate: generator state dict")
    ap.add_argument("--out", default=str(HERE / "results_floorscale"))
    a = ap.parse_args()
    device = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    load, make, zd = DATASETS[a.dataset]
    data = load(device)
    pool = ThreadPoolExecutor(int(os.environ.get("FLOOR_THREADS", 8)))      # class plans solved in parallel
    a.probes = a.probes or 640 // len(data.split["train"][2])
    res = dict(dataset=a.dataset, mode=a.mode, seed=a.seed, B=B, probes=a.probes, draws=a.draws,
               indep_floor=indep_floor(data))
    pp = lambda n: a.P or max(1, n // 32)                   # noqa: E731
    if a.mode == "data":
        res["est"] = {}
        for n in a.n:
            t = time.time()
            r = estimate(data, n, a.probes, a.draws, pp(n), a.seed, device, pool, pool_frac=a.pool_frac)
            res["est"][str(n)] = dict(P=pp(n), wall_s=time.time() - t, **r)
            print(f"[{a.dataset} data pool{a.pool_frac:g} s{a.seed}] n={n} P={pp(n)} " + "  ".join(
                f"{k} {m:.4f}+-{s:.4f}" for k, (m, s) in r.items()) + f" ({time.time() - t:.0f}s)", flush=True)
            pf = "" if a.pool_frac == 1 else f"_pool{a.pool_frac:g}"
            res["pool_frac"] = a.pool_frac
            (out / f"{a.dataset}_data{pf}_s{a.seed}.json").write_text(json.dumps(res, indent=1))
        return
    n = a.n[0]
    tag = f"{a.dataset}_n{n}_s{a.seed}"
    model = make().to(device)
    if a.mode == "estimate":
        model.load_state_dict(torch.load(a.model, map_location=device))
        tag = f"{Path(a.model).stem}_est_n{n}_P{pp(n)}" + ("" if a.pool_frac == 1 else f"_pool{a.pool_frac:g}")
        res.update(n=n, pool_frac=a.pool_frac, model=Path(a.model).name)
    else:
        torch.manual_seed(a.seed)
        model = make().to(device)
        attr, wall = train(data, model, n, a.steps, a.seed, device, zd,
                           lambda s: print(f"[{a.dataset} n={n} s{a.seed}] {s}", flush=True), pool)
        w = 1000
        res.update(n=n, steps=a.steps, train_wall_s=wall, attr_final=float(attr[-w:].mean()),
                   attr_plateau=float(abs(attr[-w:].mean() - attr[-2 * w:-w].mean()) / attr[-w:].mean()),
                   attr_hist50=attr[:attr.size // 50 * 50].reshape(-1, 50).mean(1).tolist(),
                   n_params=sum(p.numel() for p in model.parameters()))
        torch.save(model.state_dict(), out / f"{tag}_model.pt")
    model.eval()
    with torch.no_grad():
        gz = None if a.mode == "estimate" else torch.randn(100, zd, generator=torch.Generator().manual_seed(123)).to(device)
        if gz is not None:
            np.save(out / f"{tag}_grid.npy", model(gz, torch.arange(10, device=device).repeat_interleave(10))
                    .cpu().numpy().astype(np.float16))
    t = time.time()
    r = estimate(data, n, a.probes, a.draws, pp(n), a.seed, device, pool, model, zd,
                 pool_frac=a.pool_frac if a.mode == "estimate" else 1.0)
    res.update(P=pp(n), est_wall_s=time.time() - t, **{k: v for k, v in r.items()})
    (out / f"{tag}.json").write_text(json.dumps(res))
    print(f"[done] {tag}: attr={res.get('attr_final', float('nan')):.4f} " + "  ".join(
        f"{k} {m:.4f}+-{s:.4f}" for k, (m, s) in r.items())
        + f" indep={res['indep_floor']:.4f} ({res.get('train_wall_s', 0):.0f}s + {time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
