"""Exp4: one-step / few-step time-series generation with MM-Couplings on the Diffusion-TS benchmark.

All arms share the Diffusion-TS transformer (per-dataset size from <Diffusion-TS>/Config/<cfg>.yaml) and
train on the exact windows Diffusion-TS saves ({name}_norm_truth_{L}_train.npy, in [0,1]; trained in [-1,1]).
<Diffusion-TS> = $DIFFUSION_TS_DIR, default time_series/third_party/Diffusion-TS (cloned by setup.sh).

Methods
  icfm / otcfm   flow matching (x-prediction), independent / minibatch-OT coupling; Euler at several NFE
  mm             one-step generator, strict minibatch MM: fresh z, Hungarian on the cost
                 ||e(G(z)) - e(x)||^2 in the joint embedding e(x) = [x/sqrt(D), sqrt(feat_w) phi(x)],
                 then regression on that same cost (feat=none gives plain L2 MM)
  drift          one-step generator, drift M-step (CIFAR fresh_hard_rep): hard Hungarian attraction plus
                 entropic self-repulsion in the joint embedding, W-Flow drift_goal conventions
  distill        one-step regression onto teacher ODE endpoints (teacher = an otcfm run)
  reflow         1-rectified flow on teacher pairs, initialised from the teacher
  mmflow         flow on a persistent noise bank whose plan is re-solved against the flow's own endpoints
  mmrep          (2026-11-18) one-step generator, debiased Majorize step of the ICML draft (eq. debiased, the
                 "repulsive fresh" arm of MNIST / ImageNet): every step n fresh atoms z, k*n fresh data windows y and
                 k*n independent outputs x' = sg G(z'); exact capacity-k plans sigma: G(z) -> y and tau: G(z) -> x'
                 (same rule, same sizes); loss (1/Bk) sum_ij c(G(z_i), y_sigma(i,j)) - rep_w c(G(z_i), x'_tau(i,j))
                 on B of the n atoms, c = ||e(.) - e(.)||^2 in the joint embedding (feat=none: per-dim MSE)
  mmbank         (2026-11-18) one-step generator on a persistent noise bank (K*N atoms, K per window), plan
                 re-solved every refine_every steps against the EMA generator's outputs (block Hungarian, as
                 mmflow), regression on (z_i, x_sigma(i)): the persistent counterpart of mmrep

Writes <out>/log.jsonl, <out>/model.pt (EMA) and <out>/fake_nfe<k>.npy ([0,1], same count as the train set).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from concurrent.futures import ThreadPoolExecutor

from scipy.optimize import linear_sum_assignment

DTS = Path(os.environ.get("DIFFUSION_TS_DIR", Path(__file__).resolve().parent.parent / "third_party" / "Diffusion-TS"))
sys.path.insert(0, str(DTS))
from Models.interpretable_diffusion.transformer import Transformer  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="sines|stocks|etth|mujoco|energy|fmri")
p.add_argument("--L", type=int, default=24)
p.add_argument("--method", required=True)
p.add_argument("--feat", default="none", help="none|hand|ssl")
p.add_argument("--feat_ratio", type=float, default=4.0, help="feat_w*E|dphi|^2 = ratio*E[mse] on random pairs")
p.add_argument("--ssl_path", default="")
p.add_argument("--steps", type=int, default=0, help="0 = Diffusion-TS max_epochs for this dataset")
p.add_argument("--bs", type=int, default=256)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--repulse", type=int, default=1)
p.add_argument("--R_list", default="0.02,0.05,0.2")
p.add_argument("--teacher", default="", help="otcfm run dir (distill / reflow)")
p.add_argument("--teacher_nfe", type=int, default=100)
p.add_argument("--n_pairs", type=int, default=0, help="teacher pairs; 0 = 4x train size (min 40k)")
p.add_argument("--refine_every", type=int, default=1000, help="mmflow re-coupling period")
p.add_argument("--block", type=int, default=2048, help="mmflow Hungarian block size")
p.add_argument("--bank_k", type=int, default=1, help="mmflow: noise vectors per training window (bank size K*N)")
p.add_argument("--chunk_mode", default="random_block", help="mmflow E-step blocks: random_block (rows swap among their "
               "current targets) | decoupled (independent random partitions of rows and of the K*N target slots, CIFAR "
               "--decouple_chunks: the previous plan is forgotten every round)")
p.add_argument("--refine_nfe", type=int, default=20, help="mmflow: Euler steps for the E-step endpoints")
p.add_argument("--bank_refresh", type=float, default=0.0, help="mmflow (2026-11-18): fraction of the noise bank redrawn "
               "from N(0, I) at every re-coupling, before the endpoints are computed (1 = fresh atoms every round)")
p.add_argument("--fresh_pool", type=int, default=0, help="mmflow (2026-11-18): 0 = persistent bank. n > 0 = no bank: "
               "every n/bs steps draw n FRESH noise vectors and n windows (balanced), match them in blocks of --block "
               "(cost: Euler --refine_nfe endpoints of the EMA flow vs data; noise vs data before --fresh_warm), then "
               "train on each pair exactly once (use-once atoms, plans at most n/bs steps stale)")
p.add_argument("--fresh_warm", type=int, default=1000, help="mmflow --fresh_pool: steps matched in noise space (as the "
               "bank's round 0) before switching to the endpoint cost")
p.add_argument("--async_pool", type=int, default=0, help="mmflow --fresh_pool (2026-11-18): 1 = build the next pool "
               "(endpoints + plans) in a background thread on a side CUDA stream while the current pool trains, from a "
               "snapshot of the EMA taken at launch (plans <= 2 n/bs steps stale); own RNG stream (seed + 7_000_003)")
p.add_argument("--refine_ode", default="", help="mmflow --fresh_pool (2026-11-19): E-step endpoints by this torchdiffeq "
               "adaptive solver (e.g. dopri5) to --refine_tend, then the x-prediction (the ada95 sampler at a looser "
               "tolerance); '' = Euler --refine_nfe")
p.add_argument("--refine_tol", type=float, default=1e-3, help="rtol = atol of --refine_ode")
p.add_argument("--refine_tend", type=float, default=0.95)
p.add_argument("--diag_ends", type=int, default=0, help="with --sample_only 1 (2026-11-19): instead of sampling, compare "
               "E-step endpoint solvers and plan sizes on the loaded EMA (accuracy vs the ada95 sampler, plan agreement, "
               "time) -> <out>/diag_ends.json")
p.add_argument("--freeze_after", type=float, default=1.0, help="mmflow (2026-11-18): from this fraction of training on, "
               "re-couple with random_block (rows swap among their current targets: the plan can settle) instead of "
               "--chunk_mode; 1 = never")
p.add_argument("--plan_n", type=int, default=0, help="mmrep: atoms in the fresh exact plan of each step (0 = --bs); the "
               "step trains on --bs of them")
p.add_argument("--rep_k", type=int, default=1, help="mmrep: partners per atom (k of eq. debiased): k*n data windows and "
               "k*n independent outputs, capacity-k exact plans")
p.add_argument("--rep_w", type=float, default=1.0, help="mmrep: weight of the repulsion term (1 = debiased step; 0 = "
               "attraction only, same plans)")
p.add_argument("--nfe", default="", help="comma list of Euler NFEs to sample; default 1 (one-step) / 1,2,4,8,100 (flows); none = no Euler")
p.add_argument("--ode", default="", help="also sample with this torchdiffeq adaptive solver (e.g. dopri5) -> fake_nfe0.npy")
p.add_argument("--tol", type=float, default=1e-5, help="rtol = atol for --ode")
p.add_argument("--t_end", type=float, default=1 - 1e-3, help="--ode integrates to t_end, then takes the x-prediction")
p.add_argument("--ode_tag", default="0", help="--ode output name: fake_nfe<tag>.npy")
p.add_argument("--sde_eps", type=float, default=0.0, help="also sample with the marginal-preserving SDE: per step "
               "x += dt (v - eps z_hat) + sqrt(2 eps (1-t) dt) xi, z_hat = (x - t x1_hat)/(1-t); writes --sde_out")
p.add_argument("--sde_steps", type=int, default=200)
p.add_argument("--sde_tend", type=float, default=0.99, help="SDE grid ends here, then the x-prediction is taken")
p.add_argument("--sde_out", default="fake_sde.npy")
p.add_argument("--sample_seed_offset", type=int, default=1_000_003, help="sample_only re-seeds with seed + offset "
               "(must differ from the training stream; use another offset for an independent second draw)")
p.add_argument("--sample_only", type=int, default=0, help="1 = skip training, load <out>/model.pt and only sample")
p.add_argument("--loss", default="l2", help="regression loss for flows / distill: l2 | l1 (Diffusion-TS uses l1)")
p.add_argument("--ff_weight", type=float, default=0.0, help="weight of the Diffusion-TS Fourier loss (same loss type on "
               "the real and imaginary parts of the FFT along time); -1 = Diffusion-TS default sqrt(L)/5")
p.add_argument("--t_dist", default="uniform", help="flow training times: uniform | late (t = 1-(1-u)^2: density "
               "grows toward the data end, where fine detail is resolved)")
p.add_argument("--dropout", type=float, default=0.0, help="attention and residual dropout of the transformer")
p.add_argument("--d_model", type=int, default=0, help="override the config width (0 = config)")
p.add_argument("--n_layer_enc", type=int, default=0, help="override the config encoder depth (0 = config)")
p.add_argument("--n_layer_dec", type=int, default=0, help="override the config decoder depth (0 = config)")
p.add_argument("--holdout", type=float, default=0.0, help="hold out this fraction (temporally separated) for the memorisation probe")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = "cuda"
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
logf = open(out / "log.jsonl", "a")


def log(**kw):
    logf.write(json.dumps(kw) + "\n")
    logf.flush()


# ---------------------------------------------------------------- data
CFG = {"sines": ("sines", "sine_ground_truth"), "stocks": ("stocks", "stock_norm_truth"), "etth": ("etth", "etth_norm_truth"),
       "mujoco": ("mujoco", "mujoco_norm_truth"), "energy": ("energy", "energy_norm_truth"), "fmri": ("fmri", "fMRI_norm_truth")}
cfg_name, fstem = CFG[args.data]
cfg = yaml.safe_load(open(DTS / "Config" / f"{cfg_name}.yaml"))
mp = cfg["model"]["params"]
run_name = args.data if args.L == 24 else f"{args.data}_{args.L}"
X01 = np.load(DTS / "OUTPUT" / run_name / "samples" / f"{fstem}_{args.L}_train.npy").astype(np.float32)
N_all, L, d = X01.shape
held = None
if args.holdout > 0:
    n_ho = int(round(args.holdout * N_all))
    if args.data in ("sines", "mujoco"):  # independent samples: random split
        perm = np.random.RandomState(0).permutation(N_all)
        ho_idx, tr_idx = perm[:n_ho], perm[n_ho:]
    else:  # stride-1 windows: last block, with an L-window gap so no held-out window overlaps training
        ho_idx, tr_idx = np.arange(N_all - n_ho, N_all), np.arange(N_all - n_ho - L)
    held, X01 = X01[ho_idx], X01[tr_idx]
    np.savez(out / "split.npz", ho_idx=ho_idx, tr_idx=tr_idx)
X = torch.tensor(X01 * 2 - 1, device=dev)  # [-1, 1], as Diffusion-TS (neg_one_to_one)
N, D = X.shape[0], L * d
EBS = max(256, 4096 * 24 // L)  # inference batch: 4096 windows at L = 24, scaled down for long windows (attention memory)
steps = args.steps or int(cfg["solver"]["max_epochs"])
log(kind="setup", N=N, L=L, d=d, steps=steps, args=vars(args))


def make_net():
    return Transformer(n_feat=d, n_channel=L, n_layer_enc=args.n_layer_enc or mp["n_layer_enc"],
                       n_layer_dec=args.n_layer_dec or mp["n_layer_dec"], n_heads=mp["n_heads"], attn_pdrop=args.dropout,
                       resid_pdrop=args.dropout, mlp_hidden_times=mp["mlp_hidden_times"], max_len=L,
                       n_embd=args.d_model or mp["d_model"],
                       conv_params=[mp.get("kernel_size"), mp.get("padding_size")]).to(dev)


FF_W = math.sqrt(L) / 5 if args.ff_weight < 0 else args.ff_weight


def reg_loss(pred, target):
    """Regression loss of the flow / distill arms: l2 or l1, plus the optional Diffusion-TS Fourier term."""
    f = (lambda a, b: (a - b) ** 2) if args.loss == "l2" else (lambda a, b: (a - b).abs())
    loss = f(pred, target).mean()
    if FF_W > 0:
        fp, ft = torch.fft.fft(pred, dim=1, norm="forward"), torch.fft.fft(target, dim=1, norm="forward")
        loss = loss + FF_W * (f(fp.real, ft.real) + f(fp.imag, ft.imag)).mean()
    return loss


def fwd(net, x, t):
    """t in [0,1] (flows) -> Diffusion-TS integer-scale time embedding."""
    trend, season = net(x, t * 1000.0)
    return trend + season


# ---------------------------------------------------------------- feature spaces (differentiable)
class HandFeat:
    """First differences, log-magnitude rFFT and lag-1..5 autocorrelation, per channel.
    Each block is rescaled so its mean random-pair squared distance is 1 (blocks weigh equally)."""

    def __init__(self, Xref):
        self.scale = [1.0, 1.0, 1.0]
        with torch.no_grad():
            a, b = Xref[torch.randint(0, len(Xref), (4096,))], Xref[torch.randint(0, len(Xref), (4096,))]
            fa, fb = self.blocks(a), self.blocks(b)
            self.scale = [((u - v) ** 2).sum(1).mean().clamp_min(1e-8).rsqrt().item() for u, v in zip(fa, fb)]

    def blocks(self, x):
        dx = (x[:, 1:] - x[:, :-1]).flatten(1)
        mag = torch.log(torch.fft.rfft(x, dim=1).abs() + 1e-3).flatten(1)
        xc = x - x.mean(1, keepdim=True)
        var = (xc ** 2).mean(1) + 1e-4
        acf = torch.stack([(xc[:, k:] * xc[:, :-k]).mean(1) / var for k in range(1, 6)], 1).flatten(1)
        return [dx, mag, acf]

    def __call__(self, x):
        return torch.cat([s * b for s, b in zip(self.scale, self.blocks(x))], 1)


class SSLFeat:
    def __init__(self, path):
        from ts_ssl import Encoder1D
        ck = torch.load(path, map_location=dev, weights_only=False)
        self.net = Encoder1D(ck["d"], ck["width"]).to(dev).eval()
        self.net.load_state_dict(ck["state"])
        for q in self.net.parameters():
            q.requires_grad_(False)
        self.mu, self.sd = ck["mu"].to(dev), ck["sd"].to(dev)

    def __call__(self, x):
        return (self.net(x) - self.mu) / self.sd


phi = None
if args.feat == "hand":
    phi = HandFeat(X)
elif args.feat == "ssl":
    phi = SSLFeat(args.ssl_path)
feat_w = 0.0
if phi is not None:
    with torch.no_grad():
        a, b = X[torch.randint(0, N, (4096,))], X[torch.randint(0, N, (4096,))]
        mse = ((a - b) ** 2).flatten(1).mean(1).mean().item()
        fd = ((phi(a) - phi(b)) ** 2).sum(1).mean().item()
    feat_w = args.feat_ratio * mse / fd
    log(kind="feat_calib", mse=mse, fd=fd, feat_w=feat_w)


def embed(x):
    parts = [x.flatten(1) / math.sqrt(D)]
    if phi is not None:
        parts.append(math.sqrt(feat_w) * phi(x))
    return torch.cat(parts, 1)


# ---------------------------------------------------------------- drift (W-Flow drift_goal, single group)
@torch.no_grad()
def sinkhorn_bary(A, B, eps, diag_mask=False, n_iter=20):
    C = torch.cdist(A, B)
    if diag_mask:
        C = C + torch.eye(A.shape[0], B.shape[0], device=A.device) * 1e6
    logK = -C / eps
    la = torch.full((A.shape[0],), -math.log(A.shape[0]), device=A.device)
    lb = torch.full((B.shape[0],), -math.log(B.shape[0]), device=A.device)
    lu, lv = torch.zeros_like(la), torch.zeros_like(lb)
    for _ in range(n_iter):
        lu = la - torch.logsumexp(logK + lv[None], 1)
        lv = lb - torch.logsumexp(logK.T + lu[None], 1)
    P = torch.exp(lu[:, None] + logK + lv[None])
    return (P @ B) / P.sum(1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def drift_goal(y, y_pos, repulse, R_list):
    S = y.shape[1]
    parts = [y, y, y_pos] if repulse else [y, y_pos]
    s = (torch.cdist(y, torch.cat(parts)).mean() / S ** 0.5).clamp_min(1e-3)
    ys, ps = y / s, y_pos / s
    V = torch.zeros_like(ys)
    for R in R_list:
        eps = R * S ** 0.5
        a_neg = sinkhorn_bary(ys, ys, eps, diag_mask=True) if repulse else ys
        A = ps - a_neg
        V += A / A.pow(2).mean().clamp_min(1e-8).sqrt()
    return ys + V, s


def hungarian(C):
    r, c = linear_sum_assignment(C.double().cpu().numpy())
    return torch.as_tensor(c[np.argsort(r)], device=dev)


def capacity_plan(C, k):
    """Exact plan from n rows to k*n columns in which every row receives exactly k columns (C: [n, k n] float64).
    Returns [n, k] column indices. k = 1: Hungarian; k > 1: network simplex on the transportation problem (supply k
    per row, demand 1 per column), the same optimum as a Hungarian solve on k copies of every row, but much faster
    (as emd_capacity in the MNIST trainer)."""
    n, m = C.shape
    assert m == k * n, (C.shape, k)
    if k == 1:
        r, c = linear_sum_assignment(C)
        return c[np.argsort(r)][:, None]
    import ot
    G = ot.emd(np.full(n, float(k)), np.ones(m), np.ascontiguousarray(C, dtype=np.float64), numItermax=10 ** 9)
    r, c = np.nonzero(G > 0.5)
    if r.size != m or not np.all(np.bincount(r, minlength=n) == k):
        raise RuntimeError("network simplex returned a non-integral plan")
    return c[np.argsort(r, kind="stable")].reshape(n, k)


PLAN_POOL = ThreadPoolExecutor(2)  # mmrep: the attraction and repulsion plans are solved concurrently


@torch.no_grad()
def out1(net, z):
    """One-step outputs of many atoms, in inference-size chunks (no batch-dependent layers, so exact)."""
    return torch.cat([fwd(net, z[i:i + EBS], torch.zeros(len(z[i:i + EBS]), device=dev)) for i in range(0, len(z), EBS)])


# ---------------------------------------------------------------- sampling
@torch.no_grad()
def euler(net, z, nfe):
    x = z
    for k in range(nfe):
        t = k / nfe
        x1 = fwd(net, x, torch.full((len(x),), t, device=dev))
        x = x1 if k == nfe - 1 else x + (x1 - x) / (1 - t) / nfe
    return x


@torch.no_grad()
def generate(net, n, nfe, one_step, bs=EBS):
    outs = []
    for i in range(0, n, bs):
        z = torch.randn(min(bs, n - i), L, d, device=dev)
        outs.append(fwd(net, z, torch.zeros(len(z), device=dev)) if one_step else euler(net, z, nfe))
    return torch.cat(outs)


@torch.no_grad()
def ode_solve(net, z, method, tol, t_end):
    """Adaptive solve of dx/dt = (x1_hat(x, t) - x) / (1 - t) from the given noise on [0, t_end], then the
    x-prediction at t_end (the velocity is singular at t = 1). Returns the endpoints and the number of evaluations."""
    from torchdiffeq import odeint
    cnt = [0]

    def f(t, x):
        cnt[0] += 1
        tt = t.expand(len(x))
        return (fwd(net, x, tt) - x) / (1 - tt)[:, None, None]

    xT = odeint(f, z, torch.tensor([0.0, t_end], device=z.device), method=method, rtol=tol, atol=tol)[-1]
    return fwd(net, xT, torch.full((len(z),), t_end, device=z.device)), cnt[0] + 1


@torch.no_grad()
def generate_ode(net, n, method, tol, t_end=1 - 1e-3, bs=EBS):
    """ode_solve on n fresh noise vectors in chunks; returns the samples and the mean number of function evaluations."""
    outs, nfes = [], []
    for i in range(0, n, bs):
        x, k = ode_solve(net, torch.randn(min(bs, n - i), L, d, device=dev), method, tol, t_end)
        outs.append(x)
        nfes.append(k)
    return torch.cat(outs), float(np.mean(nfes))


@torch.no_grad()
def endpoints(net, z):
    """mmflow --fresh_pool E-step endpoints of the noise z: Euler --refine_nfe steps, or the adaptive --refine_ode
    solver (to --refine_tend, then the x-prediction). Returns the endpoints and the mean evaluations per atom."""
    if not args.refine_ode:
        return torch.cat([euler(net, z[i:i + EBS], args.refine_nfe) for i in range(0, len(z), EBS)]), args.refine_nfe
    res = [ode_solve(net, z[i:i + EBS], args.refine_ode, args.refine_tol, args.refine_tend) for i in range(0, len(z), EBS)]
    return torch.cat([r[0] for r in res]), float(np.mean([r[1] for r in res]))


@torch.no_grad()
def generate_sde(net, n, eps, nsteps, t_end, bs=EBS):
    """Euler-Maruyama on the SDE with the flow's marginals (score from the x-prediction), then x1_hat at t_end."""
    ts = torch.linspace(0, t_end, nsteps + 1, device=dev)
    outs = []
    for i in range(0, n, bs):
        x = torch.randn(min(bs, n - i), L, d, device=dev)
        for k in range(nsteps):
            t, dt = ts[k], ts[k + 1] - ts[k]
            x1 = fwd(net, x, t.expand(len(x)))
            z_hat = (x - t * x1) / (1 - t)
            v = (x1 - x) / (1 - t)
            x = x + dt * (v - eps * z_hat) + torch.sqrt(2 * eps * (1 - t) * dt) * torch.randn_like(x)
        outs.append(fwd(net, x, ts[-1].expand(len(x))))
    return torch.cat(outs)


# ---------------------------------------------------------------- teacher pairs (distill / reflow)
def teacher_pairs():
    tdir = Path(args.teacher)
    tnet = make_net()
    tnet.load_state_dict(torch.load(tdir / "model.pt", map_location=dev, weights_only=False))
    tnet.eval()
    n = args.n_pairs or max(4 * N, 40000)
    Z = torch.randn(n, L, d, device=dev)
    Y = torch.cat([euler(tnet, Z[i:i + EBS], args.teacher_nfe) for i in range(0, n, EBS)])
    log(kind="teacher_pairs", n=n, nfe=args.teacher_nfe)
    return Z, Y, tnet


# ---------------------------------------------------------------- mmflow: persistent bank + block plan
class Bank:
    def __init__(self):
        self.M = args.bank_k * N
        self.Z = torch.randn(self.M, L, d, device=dev)
        self.sigma = torch.arange(self.M, device=dev) % N  # every window owns K bank slots

    @torch.no_grad()
    def recouple(self, src, mode=None):
        """Block Hungarian between src (Z at round 0, flow endpoints later) and X; returns certificate."""
        mode = mode or args.chunk_mode
        perm = torch.randperm(self.M, device=dev)
        old = ((src - X[self.sigma]) ** 2).flatten(1).mean(1).mean().item()
        new_sigma = self.sigma.clone()
        if mode == "decoupled":  # every window appears K times among the slots, so the plan stays balanced
            slots = (torch.arange(self.M, device=dev) % N)[torch.randperm(self.M, device=dev)]
        jobs = []
        for i in range(0, self.M, args.block):
            idx = perm[i:i + args.block]
            if mode == "decoupled":
                tgt = slots[i:i + args.block]
            else:
                tgt = self.sigma[idx]  # re-assign within the block's current targets (keeps the plan balanced)
            jobs.append((idx, tgt, (torch.cdist(src[idx].flatten(1), X[tgt].flatten(1)) ** 2).double().cpu().numpy()))
        # the block LSAPs are independent and scipy releases the GIL: solve them in parallel threads
        with ThreadPoolExecutor(12) as ex:
            sols = list(ex.map(lambda j: linear_sum_assignment(j[2]), jobs))
        for (idx, tgt, _), (r, c) in zip(jobs, sols):
            new_sigma[idx] = tgt[torch.as_tensor(c[np.argsort(r)], device=dev)]
        changed = (new_sigma != self.sigma).float().mean().item()
        self.sigma = new_sigma
        new = ((src - X[self.sigma]) ** 2).flatten(1).mean(1).mean().item()
        return old, new, changed


POOL_EX = ThreadPoolExecutor(8)  # mmflow --fresh_pool: block LSAPs of one pool in parallel (scipy releases the GIL)


@torch.no_grad()
def make_fresh_pool(step, model=None, gen=None):
    """mmflow --fresh_pool: n fresh atoms matched to n balanced windows in blocks; returns pairs in random order.
    model: flow giving the endpoints (default: the EMA); gen: CUDA generator (default: the global stream)."""
    n, blk = args.fresh_pool, args.block
    model = ema if model is None else model
    z = torch.randn(n, L, d, device=dev, generator=gen)
    xi = torch.cat([torch.randperm(N, device=dev, generator=gen) for _ in range(-(-n // N))])[:n]  # every window ~n/N times
    endpoint = step >= args.fresh_warm
    ends_nfe = 0
    if endpoint:
        model.eval()
        src, ends_nfe = endpoints(model, z)
    else:
        src = z
    Cs = [(torch.cdist(src[i:i + blk].flatten(1), X[xi[i:i + blk]].flatten(1)) ** 2).double().cpu().numpy()
          for i in range(0, n, blk)]
    new = xi.clone()
    for k, (r, c) in enumerate(POOL_EX.map(linear_sum_assignment, Cs)):
        i = k * blk
        new[i:i + len(r)] = xi[i:i + blk][torch.as_tensor(c[np.argsort(r)], device=dev)]
    stats = dict(cost_new=((src - X[new]) ** 2).flatten(1).mean(1).mean().item(),
                 cost_rand=((src - X[xi]) ** 2).flatten(1).mean(1).mean().item(), endpoint=endpoint, ends_nfe=ends_nfe)
    order = torch.randperm(n, device=dev, generator=gen)
    return z[order], X[new[order]], stats


@torch.no_grad()
def diag_ends(n=8192):
    """--diag_ends: E-step endpoint solvers and plan sizes on the loaded EMA, against the ada95 sampler (dopri5 1e-5
    to t = .95, then the x-prediction). Same pool construction as make_fresh_pool (n atoms, every window ~n/N times)."""
    g = torch.Generator(device=dev)
    g.manual_seed(args.seed + 9_000_011)
    z = torch.randn(n, L, d, device=dev, generator=g)
    xi = torch.cat([torch.randperm(N, device=dev, generator=g) for _ in range(-(-n // N))])[:n]
    Xi = X[xi].flatten(1)

    def timed(fn):
        torch.cuda.synchronize()
        t = time.time()
        r = fn()
        torch.cuda.synchronize()
        return r, time.time() - t

    def chunks(fn):
        res = [fn(z[i:i + EBS]) for i in range(0, n, EBS)]
        return torch.cat([r[0] for r in res]).flatten(1), float(np.mean([r[1] for r in res]))

    def plan(src, blk):  # block Hungarian; returns the pool position matched to every atom, LSAP wall time (8 threads)
        Cs = [(torch.cdist(src[i:i + blk], Xi[i:i + blk]) ** 2).double().cpu().numpy() for i in range(0, n, blk)]
        t = time.time()
        sols = list(POOL_EX.map(linear_sum_assignment, Cs))
        wall = time.time() - t
        perm = torch.empty(n, dtype=torch.long, device=dev)
        for k, (r, c) in enumerate(sols):
            perm[k * blk + r] = torch.as_tensor(k * blk + c, device=dev)
        return perm, wall

    cost = lambda src, perm: ((src - Xi[perm]) ** 2).mean(1).mean().item()
    (R, ref_nfe), ref_time = timed(lambda: chunks(lambda zz: ode_solve(ema, zz, "dopri5", 1e-5, 0.95)))
    ref_plan = {b: plan(R, b)[0] for b in (256, 2048)}
    ref_cost = {b: cost(R, p) for b, p in ref_plan.items()}
    res = dict(data=args.data, n=n, ref=dict(nfe=ref_nfe, time=round(ref_time, 2), cost256=ref_cost[256],
                                             cost2048=ref_cost[2048], cost_rand=cost(R, torch.arange(n, device=dev))))
    cands = [(f"euler{k}", lambda zz, k=k: (euler(ema, zz, k), k)) for k in (1, 2, 5, 10, 20, 50)]
    cands += [(f"dopri5_{tol:g}", lambda zz, tol=tol: ode_solve(ema, zz, "dopri5", tol, 0.95)) for tol in (1e-2, 1e-3, 1e-4)]
    res["solvers"] = {}
    for name, fn in cands:
        (E, nfe), tm = timed(lambda: chunks(fn))
        row = dict(nfe=nfe, time=round(tm, 2), rmse=((E - R) ** 2).mean().sqrt().item())
        row["rmse_rel"] = row["rmse"] / math.sqrt(ref_cost[256])  # vs the RMS distance of a matched pair
        for b in (256, 2048):
            p = plan(E, b)[0]
            row[f"agree{b}"] = (xi[p] == xi[ref_plan[b]]).float().mean().item()  # same target window as the ada95 plan
            row[f"regret{b}"] = cost(R, p) / ref_cost[b] - 1  # its cost on the ada95 endpoints, relative
        res["solvers"][name] = row
        print(name, row, flush=True)
    res["blocks"] = {}
    for b in (256, 512, 1024, 2048, 4096, 8192):
        p, wall = plan(R, b)
        res["blocks"][b] = dict(cost=cost(R, p), lsap_wall=round(wall, 2))
        print(b, res["blocks"][b], flush=True)
    p, _ = plan(z.flatten(1), 256)  # OT-CFM's plan (noise space, 256), scored in endpoint space
    res["noise256_cost_on_ends"] = cost(R, p)
    json.dump(res, open(out / "diag_ends.json", "w"), indent=1)
    log(kind="diag_ends", **res)


# ---------------------------------------------------------------- training
one_step =args.method in ("mm", "drift", "distill", "mmrep", "mmbank")
net = make_net()
Zp = Yp = None
if args.method in ("distill", "reflow") and not args.sample_only:
    Zp, Yp, tnet = teacher_pairs()
    if args.method == "reflow":
        net.load_state_dict(tnet.state_dict())
    del tnet
ema = make_net()
ema.load_state_dict(net.state_dict())
for q in ema.parameters():
    q.requires_grad_(False)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
lr_at = lambda s: args.lr * min(1.0, (s + 1) / args.warmup) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / steps)))
R_list = [float(r) for r in args.R_list.split(",")]
bank = None
if args.method in ("mmflow", "mmbank") and not args.sample_only and not args.fresh_pool:
    bank = Bank()
    # round 0: plain OT between the noise bank and the data (the OT-CFM-style global plan; same for mmbank)
    bank.sigma = bank.sigma[torch.randperm(bank.M, device=dev)]
    o, n_, ch = bank.recouple(bank.Z)
    log(kind="minimize", step=0, cost_old=o, cost_new=n_, changed=ch)

B = args.bs
assert args.fresh_pool % B == 0, "--fresh_pool must be a multiple of --bs"
pool_pos, n_pools = args.fresh_pool, 0  # mmflow --fresh_pool: position in the current pool (full = draw a new one)
pool_fut = None  # --async_pool: the pool being built in the background
if args.fresh_pool and args.async_pool and not args.sample_only:
    SIDE = torch.cuda.Stream()
    MATCHER = make_net()  # EMA snapshot read by the background build (the live EMA is updated in place every step)
    MATCHER.eval()
    for q in MATCHER.parameters():
        q.requires_grad_(False)
    POOL_GEN = torch.Generator(device=dev)
    POOL_GEN.manual_seed(args.seed + 7_000_003)  # disjoint from the training and evaluation streams
    BG = ThreadPoolExecutor(1)

    def launch_pool(step):
        """Snapshot the EMA (main stream), then build a pool on the side stream in the background thread."""
        MATCHER.load_state_dict(ema.state_dict())
        SIDE.wait_stream(torch.cuda.current_stream())

        def job():
            tb = time.time()
            with torch.cuda.stream(SIDE):
                pz, px, st = make_fresh_pool(step, MATCHER, POOL_GEN)
            return pz, px, st, time.time() - tb
        return BG.submit(job)
t0 = time.time()
cost_ema = None
run_ema = {}  # mmrep: running means of attraction / repulsion (logged)


def track(**kw):
    for key, v in kw.items():
        run_ema[key] = v if key not in run_ema else 0.99 * run_ema[key] + 0.01 * v
    return dict(run_ema)


for step in range(0 if args.sample_only else steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    info = {}
    if one_step:
        if args.method == "distill":
            i = torch.randint(0, len(Zp), (B,), device=dev)
            z, x1 = Zp[i], Yp[i]
            loss = reg_loss(fwd(net, z, torch.zeros(B, device=dev)), x1)
        elif args.method == "mmrep":
            # debiased Majorize step (eq. debiased): attraction to fresh data minus the same pull towards independent
            # outputs of the current model, both through exact capacity-k plans of the same size from the same atoms
            n, k = args.plan_n or B, args.rep_k
            zb = torch.randn(n, L, d, device=dev)
            with torch.no_grad():
                xi = torch.randperm(N, device=dev)[:n * k] if n * k <= N else torch.randint(0, N, (n * k,), device=dev)
                ey = embed(X[xi])                                           # k n fresh data windows
                ep = embed(out1(net, torch.randn(n * k, L, d, device=dev)))  # k n independent outputs, sg
            if n == B:
                y = embed(fwd(net, zb, torch.zeros(B, device=dev)))
                eb, sel = y.detach(), torch.arange(B, device=dev)
            else:
                with torch.no_grad():
                    eb = embed(out1(net, zb))
                sel = torch.randperm(n, device=dev)[:B]
                y = embed(fwd(net, zb[sel], torch.zeros(B, device=dev)))
            with torch.no_grad():
                Ca = (torch.cdist(eb.double(), ey.double()) ** 2).cpu().numpy()
                Cr = (torch.cdist(eb.double(), ep.double()) ** 2).cpu().numpy()
                fa, fr = PLAN_POOL.submit(capacity_plan, Ca, k), PLAN_POOL.submit(capacity_plan, Cr, k)
                pa = torch.as_tensor(fa.result(), device=dev)[sel]          # [B, k] partners in ey
                pr = torch.as_tensor(fr.result(), device=dev)[sel]          # [B, k] partners in ep
                ta, tr = ey[pa], ep[pr]                                     # [B, k, E]
            attr = ((y[:, None] - ta) ** 2).sum(-1).mean()
            rep = ((y[:, None] - tr) ** 2).sum(-1).mean()
            loss = attr - args.rep_w * rep
            info.update(track(attr=attr.item(), rep=rep.item()))
        elif args.method == "mmbank":
            if step > 0 and step % args.refine_every == 0:  # Minimize: re-couple the bank to the EMA outputs
                ema.eval()
                o, n_, ch = bank.recouple(out1(ema, bank.Z))
                log(kind="minimize", step=step, cost_old=o, cost_new=n_, gamma=o - n_, changed=ch)
            i = torch.randint(0, bank.M, (B,), device=dev)
            y = embed(fwd(net, bank.Z[i], torch.zeros(B, device=dev)))
            with torch.no_grad():
                y_pos = embed(X[bank.sigma[i]])
            loss = ((y - y_pos) ** 2).sum(1).mean()
            cost_ema = loss.item() if cost_ema is None else 0.99 * cost_ema + 0.01 * loss.item()
            info["cost"] = cost_ema
        else:
            z = torch.randn(B, L, d, device=dev)
            xp = fwd(net, z, torch.zeros(B, device=dev))
            y = embed(xp)
            with torch.no_grad():
                y_pos = embed(X[torch.randint(0, N, (B,), device=dev)])
                C = torch.cdist(y.detach(), y_pos) ** 2
                c = hungarian(C)
                y_pos = y_pos[c]
                cstep = C[torch.arange(B, device=dev), c].mean().item()
                cost_ema = cstep if cost_ema is None else 0.99 * cost_ema + 0.01 * cstep
            if args.method == "mm":  # majorize: regression on the same cost
                loss = ((y - y_pos) ** 2).sum(1).mean()
            else:
                goal, s = drift_goal(y.detach(), y_pos, bool(args.repulse), R_list)
                loss = ((y / s - goal) ** 2).mean()
                info["s"] = s.item()
            info["cost"] = cost_ema
    else:
        if args.method == "reflow":
            i = torch.randint(0, len(Zp), (B,), device=dev)
            z, x1 = Zp[i], Yp[i]
        elif args.method == "mmflow" and args.fresh_pool:
            if pool_pos >= args.fresh_pool:  # Minimize on a fresh pool (use-once atoms)
                tp = time.time()
                if args.async_pool:  # take the pool built during the previous one, launch the next
                    if pool_fut is None:
                        pool_fut = launch_pool(step)
                    pool_z, pool_x, st, build = pool_fut.result()
                    cur = torch.cuda.current_stream()
                    cur.wait_stream(SIDE)
                    pool_z.record_stream(cur)  # allocated on SIDE, read on the main stream
                    pool_x.record_stream(cur)
                    st = dict(st, build_time=round(build, 2))
                    pool_fut = launch_pool(step)
                else:
                    pool_z, pool_x, st = make_fresh_pool(step)
                pool_pos, n_pools = 0, n_pools + 1
                if n_pools % 16 == 1:  # pool_time = time the training loop waited for this pool
                    log(kind="minimize", step=step, pool_time=round(time.time() - tp, 2), **st)
            z, x1 = pool_z[pool_pos:pool_pos + B], pool_x[pool_pos:pool_pos + B]
            pool_pos += B
        elif args.method == "mmflow":
            if step > 0 and step % args.refine_every == 0:
                extra = {}
                if args.bank_refresh > 0:  # redraw part of the bank (their old targets only enter cost_old)
                    nr = int(round(args.bank_refresh * bank.M))
                    ridx = torch.arange(bank.M, device=dev) if nr >= bank.M else torch.randperm(bank.M, device=dev)[:nr]
                    bank.Z[ridx] = torch.randn(len(ridx), L, d, device=dev)
                    extra["refreshed"] = len(ridx)
                mode = "random_block" if step >= args.freeze_after * steps else args.chunk_mode
                ema.eval()
                ends = torch.cat([euler(ema, bank.Z[i:i + EBS], args.refine_nfe) for i in range(0, bank.M, EBS)])
                o, n_, ch = bank.recouple(ends, mode)
                if mode != args.chunk_mode:
                    extra["mode"] = mode
                log(kind="minimize", step=step, cost_old=o, cost_new=n_, gamma=o - n_, changed=ch, **extra)
            i = torch.randint(0, bank.M, (B,), device=dev)
            z, x1 = bank.Z[i], X[bank.sigma[i]]
        else:
            z = torch.randn(B, L, d, device=dev)
            x1 = X[torch.randint(0, N, (B,), device=dev)]
            if args.method == "otcfm":
                with torch.no_grad():
                    x1 = x1[hungarian(torch.cdist(z.flatten(1), x1.flatten(1)) ** 2)]
        t = torch.rand(B, device=dev)
        if args.t_dist == "late":
            t = 1 - (1 - t) ** 2
        xt = (1 - t[:, None, None]) * z + t[:, None, None] * x1
        loss = reg_loss(fwd(net, xt, t), x1)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        for pe, pn in zip(ema.parameters(), net.parameters()):
            pe.lerp_(pn, 1 - min(args.ema, (1 + step) / (10 + step)))  # EMA warm-up
    if step % 500 == 0 or step == steps - 1:
        log(kind="train", step=step, loss=loss.item(), lr=lr_at(step), time=round(time.time() - t0, 1), **info)

if pool_fut is not None:  # the last background pool is never used; let it finish before sampling
    pool_fut.result()
    torch.cuda.synchronize()
if args.sample_only:
    ema.load_state_dict(torch.load(out / "model.pt", map_location=dev, weights_only=False))
    # evaluation noise must not reuse the training stream: the persistent bank (mmflow) and the teacher pairs
    # (reflow, distill) are the first CUDA draws after torch.manual_seed(seed), so re-seeding with `seed` here would
    # regenerate them (found 2026-10-22: 21-59% of the ada95 sets were bank / pair noise)
    torch.manual_seed(args.seed + args.sample_seed_offset)
else:
    torch.save(ema.state_dict(), out / "model.pt")
ema.eval()
if args.diag_ends:
    diag_ends()
    sys.exit(0)
nfes = [] if args.nfe == "none" else [int(k) for k in args.nfe.split(",")] if args.nfe else ([1] if one_step else [1, 2, 4, 8, 100])
for k in nfes:
    fake = generate(ema, N, k, one_step)
    np.save(out / f"fake_nfe{k}.npy", ((fake.clamp(-1, 1) + 1) / 2).cpu().numpy())
if args.ode:  # adaptive solver; saved as NFE 0 (summarize.py labels it "ada"), the real mean NFE is logged
    fake, mean_nfe = generate_ode(ema, N, args.ode, args.tol, args.t_end)
    np.save(out / f"fake_nfe{args.ode_tag}.npy", ((fake.clamp(-1, 1) + 1) / 2).cpu().numpy())
    json.dump({"solver": args.ode, "tol": args.tol, "t_end": args.t_end, "mean_nfe": mean_nfe}, open(out / f"ode_nfe{args.ode_tag}.json", "w"))
    log(kind="ode", solver=args.ode, tol=args.tol, t_end=args.t_end, mean_nfe=mean_nfe)
if args.sde_eps > 0:
    fake = generate_sde(ema, N, args.sde_eps, args.sde_steps, args.sde_tend)
    np.save(out / args.sde_out, ((fake.clamp(-1, 1) + 1) / 2).cpu().numpy())
    log(kind="sde", eps=args.sde_eps, steps=args.sde_steps, t_end=args.sde_tend, file=args.sde_out)
log(kind="done", time=round(time.time() - t0, 1), nfes=nfes)
