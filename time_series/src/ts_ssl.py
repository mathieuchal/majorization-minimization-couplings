"""SimCLR-style contrastive 1-D ResNet on training windows: the f-ssl matching space for Exp4.

Deliberately a different method from the TS2Vec encoder that Context-FID uses (leakage rule).
python src/ts_ssl.py --data energy --out ssl/energy.pt
"""
import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, c_in, c_out, dil):
        super().__init__()
        self.c1 = nn.Conv1d(c_in, c_out, 3, padding=dil, dilation=dil)
        self.c2 = nn.Conv1d(c_out, c_out, 3, padding=dil, dilation=dil)
        self.n1, self.n2 = nn.GroupNorm(8, c_out), nn.GroupNorm(8, c_out)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        return F.gelu(self.n2(self.c2(h)) + self.skip(x))


class Encoder1D(nn.Module):
    """[B, L, d] -> [B, width] (mean + max pooled dilated residual conv features)."""

    def __init__(self, d, width=128):
        super().__init__()
        self.blocks = nn.Sequential(Block(d, width, 1), Block(width, width, 2), Block(width, width, 4), Block(width, width, 8))
        self.out = nn.Linear(2 * width, width)

    def forward(self, x):
        h = self.blocks(x.transpose(1, 2))
        return self.out(torch.cat([h.mean(-1), h.amax(-1)], 1))


def augment(x):
    B, L, d = x.shape
    x = x * (1 + 0.1 * torch.randn(B, 1, d, device=x.device))           # per-channel scaling
    x = x + 0.03 * torch.randn_like(x)                                    # jitter
    # random crop of 70-100% of the window, resampled back to L
    out = torch.empty_like(x)
    lens = torch.randint(int(0.7 * L), L + 1, (B,))
    for i in range(B):
        s = torch.randint(0, L - lens[i] + 1, (1,)).item()
        seg = x[i, s:s + lens[i]].T[None]
        out[i] = F.interpolate(seg, size=L, mode="linear", align_corners=True)[0].T
    return out


def nt_xent(a, b, tau=0.2):
    z = F.normalize(torch.cat([a, b]), dim=1)
    sim = z @ z.T / tau
    n = len(a)
    sim.fill_diagonal_(-1e9)
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(a.device)
    return F.cross_entropy(sim, tgt)


if __name__ == "__main__":
    import sys
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--L", type=int, default=24)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    dev = "cuda"
    stems = {"sines": "sine_ground_truth", "stocks": "stock_norm_truth", "etth": "etth_norm_truth",
             "mujoco": "mujoco_norm_truth", "energy": "energy_norm_truth", "fmri": "fMRI_norm_truth"}
    run = args.data if args.L == 24 else f"{args.data}_{args.L}"
    DTS = Path(os.environ.get("DIFFUSION_TS_DIR", Path(__file__).resolve().parent.parent / "third_party" / "Diffusion-TS"))  # $DIFFUSION_TS_DIR
    X = torch.tensor(np.load(DTS / "OUTPUT" / run / "samples" / f"{stems[args.data]}_{args.L}_train.npy"),
                     dtype=torch.float32, device=dev) * 2 - 1
    N, L, d = X.shape
    enc = Encoder1D(d, args.width).to(dev)
    head = nn.Sequential(nn.Linear(args.width, args.width), nn.GELU(), nn.Linear(args.width, 64)).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
    for s in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * s / args.steps))
        x = X[torch.randint(0, N, (args.bs,), device=dev)]
        loss = nt_xent(head(enc(augment(x))), head(enc(augment(x))))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % 500 == 0:
            print(s, round(loss.item(), 4), flush=True)
    enc.eval()
    with torch.no_grad():
        f = torch.cat([enc(X[i:i + 4096]) for i in range(0, N, 4096)])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": enc.state_dict(), "d": d, "width": args.width, "mu": f.mean(0), "sd": f.std(0).clamp_min(1e-4)}, args.out)
    print("saved", args.out, "final loss", loss.item())
