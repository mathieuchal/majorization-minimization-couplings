"""CelebA 32x32 / MNIST: marginal admissibility during training and stationarity gap of MMC.

Paper (fig:gap-pool, app:mnist-floor): only the noise-bank arms on MNIST are used, with the per-epoch schedule:
  --data mnist --arm bank{n_z} --width 128 --ema-warmup --bank-pool P --bank-epoch [--bank-emd] [--bank-fresh]
(n_z noise vectors per image, a pool of P training images, an exact capacity-n_z re-assignment of the whole bank on
reshuffled blocks of 256 images once per epoch, then every noise vector once in shuffled batches of 256; constant
Adam lr 1e-3). The re-solve decrease logged in hist["gap"] is the plotted lower bound on the stationarity gap;
--bank-fresh is the fresh-noise control. The other arms and options (CelebA, drifting, flows, repulsion, DiT
generator) are research arms of the same script that no result of the paper uses; see configs/.
(Written first for CelebA, for panels under an earlier version of the variance-floor figure.)

--data mnist:
MNIST 28x28, unconditional (one coupling between N(0, I) and the whole dataset), the same arms on the FlatNetRGB /
FlatVelocity trunk with 1 channel; outputs in results_mnist_adm/. Stationarity gap for ALL MMC arms: the bank arms
at each refinement (as before); the fresh (mmc) and repulsion arms every GAP_EVERY = 50 steps: the plan they made 50
steps earlier (atoms, targets, plan kept) vs the exact re-solve on the same atoms and targets, both under the current
model (plan_gap; same lag and units as the bank refinement). --rep-round 1 --rep-n 256: repulsion with new atoms,
targets and plans every step (staleness of R = 20 rounds over-disperses on MNIST).

Data: CelebA 32x32 (prep_floor_datasets.py: official split, centre crop 140 -> 32x32; 162,770 train / 19,962
test images), unconditional, pixels in [-1, 1]. One-step generator: FlatNetRGB (64 channels x 8 residual
blocks at full resolution, z of dimension 128), the generator of the floor study (exp_floor_scaling.py).
Flow maps: the same trunk applied to x_t, with t injected by FiLM. Budget: 20k steps, regression batch 256,
Adam 1e-3; an EMA (0.999) copy is kept for every arm.

Arms (--arm):
  drift_sinkhorn, drift_mmd   Drifting, as train_wflow of the 2D suite: target sg(x + V), V the Sinkhorn-W2 field
                              (eps 0.05 on the max-normalised cost, 50 iterations) or the MMD field (median RBF
                              bandwidth), with a second model batch for the self term.
  mmc                         fresh mini-batch MMC (Alg. 1): exact Hungarian between T(z) and a fresh data batch
                              every step (= the n = 256 run of the floor study).
  rep_k{k}                    MMC with repulsion (ImageNet recipe), rounds of R = 20 steps: n = 512 fresh atoms,
                              k n fresh images and an exact capacity-k plan with the current model (rows replicated
                              k times); k n repulsion atoms z' with their own capacity-k plan; each step a batch of
                              256 atoms of the round, loss = mean_j c(T(z), y_j) - mean_j c(T(z), sg T(z'_j))
                              (eq. debiased, the repulsion outputs recomputed with the current model).
  bank{K}                     MMC with a persistent noise bank: a fixed pool of P = 4096 training images and K fixed
                              noise atoms per image (capacity-K assignment); every R = 50 steps the assignment is
                              refined by exact plans on a random partition into blocks of 1024 atoms (keeps every
                              image at K atoms, prop:persistent); each step a batch of 256 atoms and their images.
                              Each refinement logs the stationarity gap gamma_k = <c_theta_k, pi_k> - <c_theta_k,
                              pi_{k+1}> per atom (pi_{k+1} the block-exact minimiser), the plan cost and the fraction
                              of atoms that change image.
  reflow, mmcflow             flow maps, 5 rounds x 4000 steps: round 0 independent pairs (I-CFM); later rounds pair z
                              with the previous round's ODE output (20 Heun steps), as is (ReFlow) or Hungarian-matched
                              to a fresh data batch (MMC flow map), as train_reflow_corrected. As in rectified flow, the
                              (z, ODE(z)) pairs of a round are generated once at its start (--cache pairs, default 65536,
                              ~250 steps' worth reused ~16 times); the MMC correction still matches each batch's cached
                              outputs to a fresh data batch at every step. (Integrating per step, as the 2D trainer
                              does, made a CelebA round ~10x slower.)

Metrics every 500 steps, raw and EMA weights: unbiased pixel energy distance between 4096 generated images (fixed
noise) and a fixed RANDOM subset of 4096 test images, and the spread ratio (mean pairwise distance, generated / test);
flows sample with 50 Heun steps. Reference: 5 draws of 4096 training images vs the same subset (mean, sd). At the end,
ED and spread of 8192 fresh samples (EMA) against 5 random test subsets of 8192, with training images as reference.
(Before 11-16 21:50 UTC the evaluation set was xte[:2048], the first test images in file order: a contiguous, less
diverse block that favoured slightly contracted outputs and made the single-draw reference line misleading.)

  python exp_celeba_admissibility.py --arm bank4 --seed 0
Options (11-16, tuning after the first launch): --lr, --cosine (learning rate decayed to 0), --rep-weight lambda
(loss attr - lambda rep; lambda = 1 over-spreads the outputs on CelebA), --pairs-from ema|raw (weights that generate a
flow round's pairs; the first launch used the raw weights, whose noise at lr 1e-3 ReFlow then learned), --width
(generator / velocity channels), --tag (output suffix).
--arch dit_s|dit_b: the W-Flow one-step generator (DitGen on pixels:
noise-image input, DiT blocks with adaLN-zero / RMSNorm / QK-norm / SwiGLU, zero-init output); with it, W-Flow's
optimiser: --opt adamw (0.9, 0.95, wd 0.01) --lr 2e-4 --warmup 5000 --clip 2.0 --bf16 (EMA 0.999 as before).
Writes results_celeba_adm/{arm}{tag}_s{seed}.json, the final EMA weights {arm}{tag}_s{seed}_ema.pt and 64 EMA samples
{arm}{tag}_s{seed}_samples.npz (uint8).
"""
import argparse
import copy
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "variance_floor"))                 # exp_floor_scaling.py, mnist_common.py
sys.path.insert(0, str(HERE))
from exp_floor_scaling import FastNpz, FlatNetRGB                       # noqa: E402
import mnist_common as EM                                                # noqa: E402  (FastMNIST, DATA_ROOT)
from jko_couplings.models.mnist import ConditionalResBlock               # noqa: E402
from jko_couplings.models.toy2d import integrate                         # noqa: E402
from jko_couplings.operators import hungarian_perm                       # noqa: E402
from jko_couplings.trainers.toy2d import _reference_velocity             # noqa: E402

B, ZD, EVAL_N, FINAL_N, FINAL_DRAWS = 256, 128, 4096, 8192, 5
REP_N, REP_R = 512, 20                  # repulsion rounds: atoms per round, steps per round
BANK_P, BANK_R, BANK_BLOCK = 4096, 50, 1024
ROUNDS = 5
GAP_EVERY = 50                          # stationarity-gap probes of the fresh / repulsion arms (= BANK_R)
IMG = {"celeba32": (3, 32), "mnist": (1, 28)}   # channels, size


# ---------------------------------------------------------------------------------------------------------------------
# One-step generator of W-Flow (Han et al. 2026, models/generator.py: DitGen / LightningDiT), unconditional, on pixels:
# the input is a Gaussian noise IMAGE of the output's shape, patchified (p = 2), sincos position embeddings, DiT blocks
# with adaLN-zero modulation, RMSNorm, QK-RMSNorm and SwiGLU, and a zero-initialised final layer. The (constant)
# conditioning vector c replaces W-Flow's class/cfg embedding. Sizes: dit_s 384 x 12 (6 heads), dit_b 768 x 12 (12).
# ---------------------------------------------------------------------------------------------------------------------
DIT = {"dit_s": dict(hidden=384, depth=12, heads=6), "dit_b": dict(hidden=768, depth=12, heads=12)}


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def _modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


def _zero_linear(i, o):
    lin = nn.Linear(i, o)
    nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
    return lin


class DiTBlock(nn.Module):
    def __init__(self, h, heads, mlp_ratio=4.0):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(h), RMSNorm(h)
        self.qkv, self.proj = nn.Linear(h, 3 * h), nn.Linear(h, h)
        self.q_norm, self.k_norm = RMSNorm(h // heads), RMSNorm(h // heads)
        hid = (int(2 / 3 * mlp_ratio * h) + 31) // 32 * 32                     # SwiGLU width, as W-Flow
        self.w1, self.w3, self.w2 = nn.Linear(h, hid), nn.Linear(h, hid), nn.Linear(hid, h)
        for lin in (self.qkv, self.proj, self.w1, self.w3, self.w2):
            nn.init.xavier_uniform_(lin.weight); nn.init.zeros_(lin.bias)
        self.ada = nn.Sequential(nn.SiLU(), _zero_linear(h, 6 * h))

    def forward(self, x, c):
        sa, ca, ga, sm, cm, gm = self.ada(c).chunk(6, -1)
        B, N, C = x.shape
        q, k, v = self.qkv(_modulate(self.norm1(x), sa, ca)).view(B, N, 3, self.heads, C // self.heads).unbind(2)
        q, k = self.q_norm(q), self.k_norm(k)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + ga[:, None] * self.proj(a.transpose(1, 2).reshape(B, N, C))
        h2 = _modulate(self.norm2(x), sm, cm)
        return x + gm[:, None] * self.w2(F.silu(self.w1(h2)) * self.w3(h2))


class DiTGen(nn.Module):
    def __init__(self, hidden=384, depth=12, heads=6, size=32, ch=3, patch=2):
        super().__init__()
        self.p, self.ch, self.size, self.g = patch, ch, size, size // patch
        self.embed = nn.Linear(patch * patch * ch, hidden)
        nn.init.xavier_uniform_(self.embed.weight); nn.init.zeros_(self.embed.bias)
        self.pos = nn.Parameter(self._sincos(hidden, self.g)[None])
        self.cond = nn.Parameter(torch.randn(1, hidden) * 0.02)
        self.blocks = nn.ModuleList([DiTBlock(hidden, heads) for _ in range(depth)])
        self.norm_f = RMSNorm(hidden)
        self.ada_f = nn.Sequential(nn.SiLU(), _zero_linear(hidden, 2 * hidden))
        self.out = _zero_linear(hidden, patch * patch * ch)

    @staticmethod
    def _sincos(dim, g):
        def one(d, pos):
            om = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2))
            o = np.einsum("m,d->md", pos.reshape(-1), om)
            return np.concatenate([np.sin(o), np.cos(o)], 1)
        gw, gh = np.meshgrid(np.arange(g, dtype=np.float32), np.arange(g, dtype=np.float32))
        return torch.tensor(np.concatenate([one(dim // 2, gh), one(dim // 2, gw)], 1), dtype=torch.float32)

    def forward(self, z):                                                    # z: noise image [B, 3, 32, 32]
        B, p, g, C = z.shape[0], self.p, self.g, self.ch
        x = z.view(B, C, g, p, g, p).permute(0, 2, 4, 3, 5, 1).reshape(B, g * g, p * p * C)
        x = self.embed(x) + self.pos
        c = self.cond.expand(B, -1)
        for blk in self.blocks:
            x = blk(x, c)
        sh, sc = self.ada_f(c).chunk(2, -1)
        x = self.out(_modulate(self.norm_f(x), sh, sc))                      # [B, g g, p p C]
        return x.view(B, g, g, p, p, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, self.size, self.size)


class FlatVelocity(nn.Module):
    """Velocity field v(t, x_t): the FlatNetRGB trunk (64 ch x 8 conditional residual blocks at full resolution)
    applied to x_t, with a sinusoidal embedding of t injected by the same FiLM conditioning."""

    def __init__(self, ch=64, n_blocks=8, cond_dim=64, img_ch=3):
        super().__init__()
        self.inc = nn.Conv2d(img_ch, ch, 3, padding=1)
        self.t_mlp = nn.Sequential(nn.Linear(64, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.blocks = nn.ModuleList([ConditionalResBlock(ch, cond_dim) for _ in range(n_blocks)])
        self.outnorm = nn.GroupNorm(8, ch)
        self.outc = nn.Conv2d(ch, img_ch, 3, padding=1)
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(1000.0), 32)))

    def forward(self, t, x):
        a = t[:, None] * self.freqs[None]
        c = self.t_mlp(torch.cat([a.sin(), a.cos()], 1))
        h = self.inc(x)
        for blk in self.blocks:
            h = blk(h, c)
        return self.outc(F.relu(self.outnorm(h)))


def ed_spread(x, y):
    """Unbiased energy distance between image sets x, y (flattened) and the spread ratio E|x-x'| / E|y-y'|."""
    x, y = x.flatten(1).double(), y.flatten(1).double()
    n, m = len(x), len(y)
    dxx = torch.cdist(x, x).sum() / (n * (n - 1))
    dyy = torch.cdist(y, y).sum() / (m * (m - 1))
    return float(2 * torch.cdist(x, y).mean() - dxx - dyy), float(dxx / dyy)


def ema_update(ema, model, decay=0.999, step=None):
    """EMA of the weights; with step given, warm-up decay min(decay, (1 + step) / (10 + step)) so that the initial
    weights are forgotten in short runs (plain 0.999 keeps 0.999^3000 = 5% of them after 3k steps)."""
    if step is not None:
        decay = min(decay, (1 + step) / (10 + step))
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(p, alpha=1 - decay)


def chunked(f, z, chunk=1024):
    return torch.cat([f(z[i:i + chunk]) for i in range(0, len(z), chunk)])


class Run:
    def __init__(self, arm, seed, device, arch="flat", data="celeba32"):
        self.arm, self.seed, self.dev, self.arch, self.data = arm, seed, device, arch, data
        self.dit = arch in DIT
        self.ema_warm = False
        self.C, self.S = IMG[data]
        self.rep_n, self.rep_r, self.rep_async = REP_N, REP_R, False
        self.round_steps = 0
        self.plan_ema_from = 0
        self.plan_ema_mode = "both"
        self.pair_steps = 20
        self.rf_restart, self.round_warmup = False, 500
        self.bank_emd = False
        self.bank_pool, self.bank_epoch, self.bank_block_img, self.bank_batch = BANK_P, False, 256, False
        self.bank_fresh = False
        self.snap = None
        data = EM.FastMNIST(EM.DATA_ROOT, device) if data == "mnist" else FastNpz("celeba32", device)
        self.xtr, self.xte = data.split["train"][0], data.split["test"][0]
        self.gen = torch.Generator().manual_seed(10_000 + seed)
        g = torch.Generator().manual_seed(1234)
        self.flow = arm in ("reflow", "mmcflow")
        self.zshape = (self.C, self.S, self.S) if (self.flow or self.dit) else (ZD,)   # DiT and flows: noise images
        shape = (EVAL_N, *self.zshape)
        self.z_eval = torch.randn(*shape, generator=g).to(device)
        # a RANDOM subset of the test split (the first images in file order are a contiguous, less diverse block:
        # training images score 0.10 against xte[:2048] but 0.045 against xte[2048:4096])
        ge = torch.Generator().manual_seed(2024)
        self.te_eval = self.xte[torch.randperm(len(self.xte), generator=ge)[:EVAL_N].to(device)]
        refs = [ed_spread(self.xtr[torch.randperm(len(self.xtr), generator=torch.Generator().manual_seed(900 + j))
                                   [:EVAL_N].to(device)], self.te_eval) for j in range(5)]
        self.ref = dict(ed=float(np.mean([r[0] for r in refs])), ed_sd=float(np.std([r[0] for r in refs])),
                        spread=float(np.mean([r[1] for r in refs])))       # training images vs the same test subset
        self.hist = dict(step=[], ed=[], spread=[], ed_ema=[], spread_ema=[], loss=[])
        torch.manual_seed(seed)

    # ---------------------------------------------------------------- helpers
    def sample(self, n):
        return self.xtr[torch.randint(len(self.xtr), (n,), generator=self.gen).to(self.dev)]

    def noise(self, *shape):
        return torch.randn(*shape, generator=self.gen).to(self.dev)

    def G(self, model, z):
        if self.dit:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                return model(z).float()
        return model(z, torch.zeros(len(z), dtype=torch.long, device=self.dev))

    def make_opt(self, model):
        if self.opt == "adamw":                                             # W-Flow: AdamW (0.9, 0.95), wd 0.01
            return torch.optim.AdamW(model.parameters(), lr=self.lr, betas=(0.9, 0.95), weight_decay=0.01)
        return torch.optim.Adam(model.parameters(), lr=self.lr)

    def clip(self, model):
        if self.clip_norm > 0:                                              # W-Flow: max grad norm 2.0
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_norm)

    def images(self, model):
        with torch.no_grad():
            if self.flow:
                return chunked(lambda x0: integrate(model, x0, n_steps=50), self.z_eval)
            return chunked(lambda z: self.G(model, z), self.z_eval)

    def evaluate(self, step, model, ema, loss, **extra):
        h = self.hist
        h["step"].append(step)
        for suf, m in (("", model), ("_ema", ema)):
            ed, sp = ed_spread(self.images(m), self.te_eval)
            h["ed" + suf].append(ed)
            h["spread" + suf].append(sp)
        h["loss"].append(float(loss))
        for k, v in extra.items():
            h.setdefault(k, []).append(float(v))
        print(f"[{self.arm} s{self.seed}] step {step} ED {h['ed'][-1]:.4f} EMA {h['ed_ema'][-1]:.4f} "
              f"spread {h['spread_ema'][-1]:.3f} loss {float(loss):.4f} "
              + " ".join(f"{k} {float(v):.4f}" for k, v in extra.items()), flush=True)

    def final_eval(self, ema):
        """ED and spread of FINAL_N fresh samples (EMA weights) against FINAL_DRAWS random test subsets of FINAL_N,
        and of FINAL_N random training images against the same subsets (the reference)."""
        g = torch.Generator().manual_seed(4242)
        shape = (FINAL_N, *self.zshape)
        z = torch.randn(*shape, generator=g).to(self.dev)
        with torch.no_grad():
            x = (chunked(lambda x0: integrate(ema, x0, n_steps=50), z) if self.flow
                 else chunked(lambda zz: self.G(ema, zz), z))
        out = dict(ed=[], spread=[], ref_ed=[], ref_spread=[])
        for j in range(FINAL_DRAWS):
            te = self.xte[torch.randperm(len(self.xte), generator=torch.Generator().manual_seed(500 + j))[:FINAL_N].to(self.dev)]
            tr = self.xtr[torch.randperm(len(self.xtr), generator=torch.Generator().manual_seed(600 + j))[:FINAL_N].to(self.dev)]
            for (k1, k2), y in ((("ed", "spread"), x), (("ref_ed", "ref_spread"), tr)):
                e, sp = ed_spread(y, te)
                out[k1].append(e); out[k2].append(sp)
        print(f"[final {self.arm} s{self.seed}] ED {np.mean(out['ed']):.4f} +- {np.std(out['ed']):.4f} (train images "
              f"{np.mean(out['ref_ed']):.4f}) spread {np.mean(out['spread']):.3f}", flush=True)
        return out

    # ---------------------------------------------------------------- one-step arms
    def rep_submit(self, model, k, n_r, model_rep=None):
        """Asynchronous repulsion plans (--rep-async, rounds of one step): draw the next step's atoms Z, repulsion atoms
        Zr and k n_r images Y, compute the capacity-k cost matrices with the CURRENT weights and solve the two exact
        assignments (POT network simplex) in two CPU threads (it releases the GIL) while the GPU runs the update."""
        from concurrent.futures import ThreadPoolExecutor
        if getattr(self, "_rep_pool", None) is None:
            self._rep_pool = ThreadPoolExecutor(2)
        Z, Zr = self.noise(n_r, *self.zshape), self.noise(k * n_r, *self.zshape)
        Y = self.sample(k * n_r)
        with torch.no_grad():
            mr = model if model_rep is None else model_rep           # weights of the repulsion plan (default: same)
            O = chunked(lambda z: self.G(model, z), Z).flatten(1)
            Orow = O if mr is model else chunked(lambda z: self.G(mr, z), Z).flatten(1)
            Or = chunked(lambda z: self.G(mr, z), Zr).flatten(1)
            Ct = (0.5 * torch.cdist(O, Y.flatten(1)).pow(2)).double().cpu().numpy()      # [n, k n]
            Cr = (0.5 * torch.cdist(Orow, Or).pow(2)).double().cpu().numpy()
        dev = self.dev

        def solve(C):
            """Exact capacity-k plan (supply k per atom, 1 per target) by POT's network simplex: the same optimum as
            the Hungarian solve on k copies of every row, ~9x faster at 256 x 2048; returns the k targets of each
            atom, atom-major (= the row order of the replicated solve)."""
            import ot
            G_ = ot.emd(np.full(n_r, float(k)), np.ones(k * n_r), np.ascontiguousarray(C), numItermax=10 ** 9)
            r, c = np.nonzero(G_ > 0.5)
            if r.size != k * n_r or not np.all(np.bincount(r, minlength=n_r) == k):    # non-integral: Hungarian
                rr, cc = linear_sum_assignment(np.repeat(C, k, 0))
                part = np.empty(len(rr), dtype=np.int64); part[rr] = cc
            else:
                part = c[np.argsort(r, kind="stable")]
            return torch.as_tensor(part, device=dev)
        return Z, Zr, Y, self._rep_pool.submit(solve, Ct), self._rep_pool.submit(solve, Cr)

    def onestep(self, steps, eval_every):
        model = (DiTGen(**DIT[self.arch]) if self.dit
                 else FlatNetRGB(self.width, 8, ZD, size=self.S, out_ch=self.C)).to(self.dev)
        print(f"[{self.arm}] generator {self.arch}: {sum(p_.numel() for p_ in model.parameters()) / 1e6:.1f}M params",
              flush=True)
        ema = copy.deepcopy(model).requires_grad_(False)
        opt = self.make_opt(model)
        sched = self.schedule(opt, steps)
        arm = self.arm
        m_rep, m_bank = re.fullmatch(r"rep_k(\d+)", arm), re.fullmatch(r"bank(\d+)", arm)
        rep_next = None
        rep_submit = self.rep_submit
        assert not (self.rep_async and self.rep_r != 1), "--rep-async needs --rep-round 1"
        if m_bank:                                                   # fixed pool and noise bank
            K = int(m_bank.group(1))
            g = torch.Generator().manual_seed(42)
            P = len(self.xtr) if self.bank_pool <= 0 else self.bank_pool     # <= 0: the whole training set
            pool = self.xtr[torch.randperm(len(self.xtr), generator=g)[:P].to(self.dev)]
            Zb = torch.randn(K * P, *self.zshape, generator=g).to(self.dev)
            assign = torch.arange(K * P, device=self.dev) // K       # capacity K: atom a -> image a // K
            sweep, pos = None, 0
            if self.bank_batch:                                      # within-batch re-assignment at every step
                from concurrent.futures import ThreadPoolExecutor
                lsa_pool, nxt = ThreadPoolExecutor(1), None
                win = dict(gap=[], cost=[], changed=[])
                self.hist.update(gap_step=[], gap=[], plan_cost=[], changed=[])
                D = pool[0].numel()

                def next_batch():
                    nonlocal_state["pos"] += B
                    if nonlocal_state["sweep"] is None or nonlocal_state["pos"] > len(Zb):
                        nonlocal_state["sweep"] = torch.randperm(len(Zb), generator=self.gen).to(self.dev)
                        nonlocal_state["pos"] = B
                    return nonlocal_state["sweep"][nonlocal_state["pos"] - B:nonlocal_state["pos"]]

                def submit(bb):
                    """Cost of the batch's atoms vs the images they own (current model), exact LSA in a thread."""
                    with torch.no_grad():
                        O = self.G(model, Zb[bb]).flatten(1)
                        C = (0.5 * torch.cdist(O, pool[assign[bb]].flatten(1)).pow(2)).double().cpu().numpy()

                    def solve(C=C):
                        r, c = linear_sum_assignment(C)
                        return c, float(np.trace(C)), float(C[r, c].sum())
                    return bb, lsa_pool.submit(solve)
                nonlocal_state = dict(sweep=None, pos=0)
            print(f"[{arm}] bank: {P} images x K = {K}: {K * P} atoms; "
                  + (f"E-step every epoch ({K * P // B} steps), blocks of {self.bank_block_img} images"
                     if self.bank_epoch else f"refinement every {BANK_R} steps"), flush=True)
            self.hist.update(gap_step=[], gap=[], plan_cost=[], changed=[])
        for step in range(1, steps + 1):
            extra = {}
            if arm == "mmc":
                z, y = self.noise(B, *self.zshape), self.sample(B)
                with torch.no_grad():
                    p = hungarian_perm(self.G(model, z).flatten(1), y.flatten(1))
                if step % GAP_EVERY == 0:                            # gap of the plan made GAP_EVERY steps ago
                    if self.snap is not None:
                        self.plan_gap(model, *self.snap, step)
                    self.snap = (z, y, p[:, None])
                loss = F.mse_loss(self.G(model, z), y[p])
            elif arm.startswith("drift"):
                x = self.G(model, self.noise(B, *self.zshape))
                with torch.no_grad():
                    x2 = self.G(model, self.noise(B, *self.zshape))
                    y = self.sample(B)
                    V = _reference_velocity("w2" if arm == "drift_sinkhorn" else "mmd", x.flatten(1), x2.flatten(1),
                                            y.flatten(1), eps=0.05, sink_iters=50, bandwidth_min=0.05)
                    tgt = (x + V.view_as(x)).detach()
                loss = F.mse_loss(x, tgt)
            elif m_rep:
                k = int(m_rep.group(1))
                n_r = self.rep_n
                # --plan-ema-from S: from step S on, both plans (and the gap probe) use the EMA weights;
                # the trained outputs and the repulsion outputs in the loss stay those of the raw model
                pm = ema if (self.plan_ema_from and step >= self.plan_ema_from) else model
                pr = model if self.plan_ema_mode == "attr" else pm  # 'attr': only the attraction plan on EMA
                if self.rep_async:                                   # plans of step t solved during step t-1
                    if rep_next is None:
                        rep_next = rep_submit(model, k, n_r)
                    Z, Zr, Y, f_t, f_r = rep_next
                    tgt_idx, rep_idx = f_t.result().view(n_r, k), f_r.result().view(n_r, k)
                    rep_next = rep_submit(pm, k, n_r, model_rep=pr)  # next step's plans: CPU threads, overlap update
                elif (step - 1) % self.rep_r == 0:                   # new round: atoms, targets, repulsion atoms
                    Z, Zr = self.noise(n_r, *self.zshape), self.noise(k * n_r, *self.zshape)
                    Y = self.sample(k * n_r)
                    with torch.no_grad():
                        O = chunked(lambda z: self.G(pm, z), Z).flatten(1).repeat_interleave(k, 0)
                        tgt_idx = hungarian_perm(O, Y.flatten(1)).view(n_r, k)
                        Or = chunked(lambda z: self.G(pr, z), Zr).flatten(1)
                        if pr is not pm:
                            O = chunked(lambda z: self.G(pr, z), Z).flatten(1).repeat_interleave(k, 0)
                        rep_idx = hungarian_perm(O, Or).view(n_r, k)
                if step % GAP_EVERY == 0:                            # gap of the attraction plan made GAP_EVERY
                    if self.snap is not None:                        # steps ago (repulsion is a z-only term)
                        self.plan_gap(pm, *self.snap, step)
                    self.snap = (Z, Y, tgt_idx)
                b = (torch.arange(B, device=self.dev) if (self.rep_r == 1 and n_r == B)
                     else torch.randint(n_r, (B,), generator=self.gen).to(self.dev))
                x = self.G(model, Z[b])
                with torch.no_grad():
                    xr = self.G(model, Zr[rep_idx[b].flatten()]).view(B, k, *x.shape[1:])
                yt = Y[tgt_idx[b].flatten()].view(B, k, *x.shape[1:])
                attr = (x[:, None] - yt).pow(2).mean()
                rep = (x[:, None] - xr).pow(2).mean()
                loss = attr - self.rep_w * rep                    # rep_w = 1: eq. debiased
                extra = dict(attr=attr.item(), rep=rep.item())
            elif m_bank and self.bank_batch:
                # Bank with within-batch re-assignment: the B atoms of the batch (a sweep: every atom
                # once per epoch) exchange the images they own by an exact B x B plan at EVERY step; the bank keeps
                # the result (persistent bijection, refreshed batch by batch). The plan of batch t+1 is solved in a
                # CPU thread while the GPU does the update on batch t (it uses the weights before that update).
                if nxt is None:
                    nxt = submit(next_batch())
                b, fut = nxt
                c, old, new = fut.result()
                c = torch.as_tensor(c, device=self.dev)
                imgs = assign[b]
                win["changed"].append(float((c != torch.arange(len(b), device=self.dev)).float().mean()))
                assign[b] = imgs[c]                                  # atom b[i] -> image imgs[c[i]]
                win["gap"].append((old - new) / len(b) / D)
                win["cost"].append(new / len(b) / D)
                nxt = submit(next_batch())                           # next plan: CPU thread, overlaps the update
                if step % GAP_EVERY == 0:
                    self.hist["gap_step"].append(step)
                    for k_, hk in (("gap", "gap"), ("cost", "plan_cost"), ("changed", "changed")):
                        self.hist[hk].append(float(np.mean(win[k_])))
                        win[k_] = []
                loss = F.mse_loss(self.G(model, Zb[b]), pool[assign[b]])
            elif m_bank:
                if self.bank_epoch:                                  # mnist_persistentK.py schedule: E-step on the
                    if sweep is None or pos + B > len(sweep):        # whole bank, then every atom once per epoch
                        self.refine(model, Zb, pool, assign, K, step)
                        if self.bank_fresh and sweep is not None:
                            # --bank-fresh: no persistent noise. The refine above logged the gap of the
                            # last epoch's plan on its own atoms (same re-solve and units as the bank); the atoms are
                            # then discarded, K P fresh noise vectors are drawn and given a block-exact capacity-K plan
                            # from an arbitrary start (= fresh plans of 256 images x 256 K atoms), not logged.
                            Zb = torch.randn(K * P, *self.zshape, generator=self.gen).to(self.dev)
                            assign = torch.arange(K * P, device=self.dev) // K
                            self.refine(model, Zb, pool, assign, K, step, log=False)
                        sweep, pos = torch.randperm(len(Zb), generator=self.gen).to(self.dev), 0
                    b, pos = sweep[pos:pos + B], pos + B
                else:
                    if (step - 1) % BANK_R == 0:
                        self.refine(model, Zb, pool, assign, K, step)
                    b = torch.randint(len(Zb), (B,), generator=self.gen).to(self.dev)
                loss = F.mse_loss(self.G(model, Zb[b]), pool[assign[b]])
            else:
                raise ValueError(arm)
            opt.zero_grad()
            loss.backward()
            self.clip(model)
            opt.step()
            sched.step()
            ema_update(ema, model, step=step if self.ema_warm else None)
            if step % self.eval_every == 0 or step == 1:
                self.evaluate(step, model, ema, loss, **extra)
        self.model = model
        return ema

    def plan_gap(self, model, Z, Y, idx, step):
        """Stationarity gap of a fresh / repulsion plan: atoms Z, targets Y and the capacity-k plan idx [n, k] made
        GAP_EVERY steps ago; gap = cost of that plan minus cost of the exact capacity-k re-solve, both under the
        CURRENT model, per (atom, target) pair in the units of the bank arms (0.5 x squared error per pixel)."""
        h = self.hist
        for key in ("gap_step", "gap", "plan_cost", "changed"):
            h.setdefault(key, [])
        with torch.no_grad():
            n, k = idx.shape
            O = chunked(lambda z: self.G(model, z), Z).flatten(1)
            Yf = Y.flatten(1)
            D = Yf.shape[1]
            C = 0.5 * torch.cdist(O, Yf).pow(2)                    # [n, k n]
            old = float(C.gather(1, idx).sum())
            Ck = C.repeat_interleave(k, 0)
            r, c = linear_sum_assignment(Ck.double().cpu().numpy())
            new = float(Ck[torch.as_tensor(r, device=self.dev), torch.as_tensor(c, device=self.dev)].sum())
            new_pairs = torch.as_tensor(r // k * Yf.shape[0] + c, device=self.dev)
            old_pairs = (torch.arange(n, device=self.dev)[:, None] * Yf.shape[0] + idx).flatten()
            changed = 1.0 - float(torch.isin(new_pairs, old_pairs).float().mean())
        h["gap_step"].append(step)
        h["gap"].append((old - new) / (n * k) / D)
        h["plan_cost"].append(new / (n * k) / D)
        h["changed"].append(changed)

    def refine(self, model, Zb, pool, assign, K, step, log=True):
        """Exact capacity-K plans on a random partition of the pool into blocks (BANK_BLOCK atoms, or bank_block_img
        images with the epoch schedule; reshuffled at every call); logs the gap. Block LSAs run in a thread pool."""
        from concurrent.futures import ThreadPoolExecutor
        D = pool[0].numel()
        P = len(pool)
        with torch.no_grad():
            O = chunked(lambda z: self.G(model, z), Zb).flatten(1)
            Pf = pool.flatten(1)
            per = self.bank_block_img if self.bank_epoch else BANK_BLOCK // K       # images per block
            order = torch.randperm(P, generator=self.gen).to(self.dev)
            atoms_of = torch.argsort(assign)                         # atoms grouped by image (K each)
            old_tot = new_tot = 0.0
            changed = 0
            starts = list(range(0, P, per))
            with ThreadPoolExecutor(8) as ex:
                for g0 in range(0, len(starts), 32):                 # 32 blocks at a time (host memory)
                    blocks = []
                    for i in starts[g0:g0 + 32]:
                        imgs = order[i:i + per]
                        atoms = atoms_of.view(P, K)[imgs].flatten()  # the K atoms of each image of the block
                        slots = imgs.repeat_interleave(K)            # each image offers K slots
                        if self.bank_emd:                            # cost atoms x images, capacity K by POT
                            C = 0.5 * torch.cdist(O[atoms], Pf[imgs]).pow(2)
                        else:
                            C = 0.5 * torch.cdist(O[atoms], Pf[slots]).pow(2)
                        old = 0.5 * (O[atoms] - Pf[assign[atoms]]).pow(2).sum(1)
                        blocks.append((atoms, imgs if self.bank_emd else slots, C, float(old.sum())))

                    def solve_block(bl, K=K):
                        if not self.bank_emd:
                            return linear_sum_assignment(bl[2].double().cpu().numpy())
                        import ot                                    # --bank-emd: exact capacity-K plan by network
                        Cn = np.ascontiguousarray(bl[2].double().cpu().numpy())   # simplex (same optimum as the
                        m, nb = Cn.shape                             # Hungarian on K copies of every image)
                        G_ = ot.emd(np.ones(m), np.full(nb, float(K)), Cn, numItermax=10 ** 9)
                        cc = G_.argmax(1)
                        if not (np.allclose(G_.sum(1), 1) and (G_.max(1) > 0.5).all()):     # non-integral
                            rr, c2 = linear_sum_assignment(np.repeat(Cn, K, 1))
                            cc = np.empty(m, dtype=np.int64); cc[rr] = c2 // K
                        return np.arange(m), cc
                    sols = list(ex.map(solve_block, blocks))
                    for (atoms, slots, C, old), (r, c) in zip(blocks, sols):
                        r, c = torch.as_tensor(r, device=self.dev), torch.as_tensor(c, device=self.dev)
                        new_img = slots[c]
                        old_tot += old
                        new_tot += float(C[r, c].sum())
                        changed += int((new_img != assign[atoms[r]]).sum())
                        assign[atoms[r]] = new_img
            n = len(Zb)
            h = self.hist
            if not log:                                              # --bank-fresh: plan of new atoms
                return
            h["gap_step"].append(step)
            h["gap"].append((old_tot - new_tot) / n / D)             # per atom, per-pixel MSE units (x 0.5)
            h["plan_cost"].append(new_tot / n / D)
            h["changed"].append(changed / n)
            print(f"[gap {self.arm} s{self.seed}] k {len(h['gap'])} step {step} gap {h['gap'][-1]:.4e} "
                  f"plan {h['plan_cost'][-1]:.5f} changed {h['changed'][-1]:.4f}", flush=True)

    # ---------------------------------------------------------------- flow maps
    def flowmap(self, steps, eval_every):
        model = FlatVelocity(self.width, img_ch=self.C).to(self.dev)
        ema = copy.deepcopy(model).requires_grad_(False)
        opt = self.make_opt(model)
        sched = self.schedule(opt, steps)
        per_round, prev = (self.round_steps or steps // ROUNDS), None  # --round-steps: fixed round length
        self.hist["round"] = []
        Zc = X1c = None
        r, ema_t0 = 0, 0
        for step in range(1, steps + 1):
            # --rf-restart (the rectified-flow procedure of Liu et al. 2022): every re-pairing round is
            # a fresh training stage: the new flow starts from the previous round's EMA weights, with a fresh EMA (its
            # warm-up restarted), a fresh Adam state and a linear lr warm-up over --round-warmup steps; a round only
            # starts if a full round remains (no partial last round). Otherwise rounds simply continue the training.
            new_round = (step - 1) % per_round == 0 and step > 1 and (
                not self.rf_restart or steps - (step - 1) >= per_round)
            if new_round:
                r += 1
                prev = copy.deepcopy(ema if self.pairs_from == "ema" else model).eval().requires_grad_(False)
                with torch.no_grad():                                      # the round's (z, ODE(z)) pairs
                    Zc = self.noise(self.cache, *self.zshape)
                    X1c = chunked(lambda z: integrate(prev, z, n_steps=self.pair_steps), Zc, chunk=2048)
                if self.rf_restart:
                    model.load_state_dict(ema.state_dict())
                    ema = copy.deepcopy(model).requires_grad_(False)
                    ema_t0 = step - 1
                    opt = self.make_opt(model)
                    w = max(1, self.round_warmup)
                    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / w))
            with torch.no_grad():
                if prev is None:
                    x0, x1 = self.noise(B, *self.zshape), self.sample(B)      # I-CFM pairs in round 0
                else:
                    idx = torch.randint(self.cache, (B,), generator=self.gen).to(self.dev)
                    x0, x1 = Zc[idx], X1c[idx]
                    if self.arm == "mmcflow":
                        y = self.sample(B)
                        x1 = y[hungarian_perm(x1.flatten(1), y.flatten(1))]
            t = torch.rand(B, generator=self.gen).to(self.dev)
            xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
            loss = F.mse_loss(model(t, xt), x1 - x0)
            opt.zero_grad()
            loss.backward()
            self.clip(model)
            opt.step()
            sched.step()
            ema_update(ema, model, step=(step - ema_t0) if self.ema_warm else None)
            if step % self.eval_every == 0 or step == 1:
                self.hist["round"].append(r)
                self.evaluate(step, model, ema, loss)
        self.model = model
        return ema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=500, dest="eval_every")
    ap.add_argument("--cache", type=int, default=65536, help="(z, ODE(z)) pairs generated per flow round")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cosine", action="store_true", help="cosine decay of the learning rate to 0")
    ap.add_argument("--rep-weight", type=float, default=1.0, dest="rep_weight", help="lambda in attr - lambda rep")
    ap.add_argument("--pairs-from", default="ema", choices=["ema", "raw"], dest="pairs_from",
                    help="weights of the previous round's map that generate a flow round's pairs (first launch: raw)")
    ap.add_argument("--width", type=int, default=64, help="channels of the generator / velocity trunk")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--arch", default="flat", choices=["flat", *DIT], help="one-step generator (flat = FlatNetRGB)")
    ap.add_argument("--opt", default="adam", choices=["adam", "adamw"])
    ap.add_argument("--warmup", type=int, default=0, help="linear learning-rate warmup steps")
    ap.add_argument("--clip", type=float, default=0.0, help="max gradient norm (0: no clipping)")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast for the DiT generator")
    ap.add_argument("--ema-warmup", action="store_true", dest="ema_warmup",
                    help="EMA decay min(0.999, (1 + t) / (10 + t)) (needed for short runs)")
    ap.add_argument("--data", default="celeba32", choices=sorted(IMG))
    ap.add_argument("--rep-round", type=int, default=REP_R, dest="rep_round",
                    help="steps per repulsion round (1: new atoms, targets and plans every step)")
    ap.add_argument("--rep-n", type=int, default=REP_N, dest="rep_n", help="atoms per repulsion round")
    ap.add_argument("--plan-ema-from", type=int, default=0, dest="plan_ema_from",
                    help="repulsion arms: from this step on, compute both plans (and the gap probe) with the EMA "
                         "weights instead of the raw ones (0: never)")
    ap.add_argument("--rf-restart", action="store_true", dest="rf_restart",
                    help="flow maps: each re-pairing round is a fresh stage (init from the previous EMA, fresh EMA, "
                         "fresh Adam, lr warm-up), no partial last round (rectified-flow procedure)")
    ap.add_argument("--round-warmup", type=int, default=500, dest="round_warmup")
    ap.add_argument("--pair-steps", type=int, default=20, dest="pair_steps",
                    help="flow maps: Euler steps of the ODE that generates a round's (z, ODE(z)) pairs (evaluation: 50)")
    ap.add_argument("--plan-ema-mode", default="both", choices=["both", "attr"], dest="plan_ema_mode",
                    help="with --plan-ema-from: EMA weights for both plans, or for the attraction plan only "
                         "(the repulsion plan stays on the raw weights)")
    ap.add_argument("--round-steps", type=int, default=0, dest="round_steps",
                    help="flow maps: steps per round (0: steps // ROUNDS); the last round may be partial")
    ap.add_argument("--rep-async", action="store_true", dest="rep_async",
                    help="with --rep-round 1: solve the next step's two plans in CPU threads during the update "
                         "(plans use the weights one update older)")
    ap.add_argument("--bank-pool", type=int, default=BANK_P, dest="bank_pool",
                    help="images in the bank's pool (<= 0: the whole training set)")
    ap.add_argument("--bank-epoch", action="store_true", dest="bank_epoch",
                    help="mnist_persistentK.py schedule: E-step on the whole bank once per epoch (blocks of "
                         "--bank-block-img images, reshuffled), then every atom once in shuffled batches of B")
    ap.add_argument("--bank-block-img", type=int, default=256, dest="bank_block_img")
    ap.add_argument("--bank-emd", action="store_true", dest="bank_emd",
                    help="solve each block's capacity-K plan by POT network simplex on the atoms x images cost "
                         "(same optimum as the Hungarian on K copies; needed for large K)")
    ap.add_argument("--bank-batch", action="store_true", dest="bank_batch",
                    help="re-assign the images within each batch of atoms at every step (plan of the next batch "
                         "solved asynchronously during the update); no block refinements")
    ap.add_argument("--bank-fresh", action="store_true", dest="bank_fresh",
                    help="with --bank-epoch: fresh noise atoms at every epoch (no persistent bank); the gap is logged on the "
                         "previous epoch's atoms before they are replaced")
    ap.add_argument("--out", default=None, help="default results_celeba_adm / results_mnist_adm")
    a = ap.parse_args()
    a.out = a.out or str(HERE / ("results_mnist_adm" if a.data == "mnist" else "results_celeba_adm"))
    dev = torch.device("cuda")
    run = Run(a.arm, a.seed, dev, a.arch, a.data)
    run.rep_n, run.rep_r, run.rep_async = a.rep_n, a.rep_round, a.rep_async
    run.round_steps = a.round_steps
    run.plan_ema_from = a.plan_ema_from
    run.plan_ema_mode = a.plan_ema_mode
    run.pair_steps = a.pair_steps
    run.rf_restart, run.round_warmup = a.rf_restart, a.round_warmup
    run.bank_pool, run.bank_epoch, run.bank_block_img = a.bank_pool, a.bank_epoch, a.bank_block_img
    run.bank_batch = a.bank_batch
    run.bank_emd = a.bank_emd
    run.bank_fresh = a.bank_fresh
    run.eval_every, run.cache, run.lr, run.rep_w, run.pairs_from, run.width = (a.eval_every, a.cache, a.lr,
                                                                               a.rep_weight, a.pairs_from, a.width)
    run.opt, run.clip_norm, run.bf16, run.ema_warm = a.opt, a.clip, a.bf16, a.ema_warmup
    run.schedule = lambda opt, n: torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / max(1, a.warmup))
                                                                    * (0.5 * (1 + math.cos(math.pi * min(i, n) / n))
                                                                       if a.cosine else 1.0))
    t0 = time.time()
    ema = (run.flowmap if run.flow else run.onestep)(a.steps, a.eval_every)
    final = run.final_eval(ema)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.arm}{a.tag}_s{a.seed}"
    res = dict(vars(a), tag=tag, B=B, data_ref=run.ref, final=final, hist=run.hist, wall_s=time.time() - t0,
               rep=dict(n=a.rep_n, R=a.rep_round, asynchronous=a.rep_async), round_steps=a.round_steps, plan_ema_from=a.plan_ema_from, plan_ema_mode=a.plan_ema_mode, pair_steps=a.pair_steps, rf_restart=a.rf_restart, round_warmup=a.round_warmup, bank=dict(P=a.bank_pool, R=BANK_R, block=BANK_BLOCK, epoch=a.bank_epoch, block_img=a.bank_block_img,
                         batch_reassign=a.bank_batch, fresh=a.bank_fresh), rounds=ROUNDS)
    (out / f"{tag}.json").write_text(json.dumps(res))
    torch.save(ema.state_dict(), out / f"{tag}_ema.pt")
    zs = torch.randn(64, *run.zshape, generator=torch.Generator().manual_seed(7)).to(dev)
    for suf, m in (("", ema), ("_raw", run.model.eval())):                 # 64 samples (fixed noise) to look at
        with torch.no_grad():
            xs = integrate(m, zs, n_steps=50) if run.flow else run.G(m, zs)
        np.savez_compressed(out / f"{tag}_samples{suf}.npz",
                            x=((xs.float().clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy())
    h = run.hist
    print(f"[done] {tag}: ED {h['ed'][-1]:.4f} EMA {h['ed_ema'][-1]:.4f} (data {run.ref['ed']:.4f}) spread "
          f"{h['spread_ema'][-1]:.3f}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
