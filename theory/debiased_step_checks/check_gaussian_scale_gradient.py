"""Gaussian check of the debiased step (paper: tab:imagenet-toy and the paragraph above it, app:imagenet).

Toy validation of the 'pairing replaces OT' proposal (exact pairing with a repulsion term in place of the entropic
transport loss of Priming's post-training). Table rows <- printed keys, columns s = 1 (block (2)) and s = 0.7 (block (3)):
  Attraction only <- att;  Debiased, eq. (debiased) <- deb;  Debiased, repulsion on blocks of 64 <- deb_mis;
  Product coupling (eps -> inf) <- inf;  Sinkhorn baseline (64 vs 128 / 64) <- sink.
Block (4) gives the attraction bias for blocks of n = 16, 64, 256, 1024 quoted in the text; block (1) the epsilon
limits behind "the limit eps -> inf only matches means". CPU only, about 1.5 minutes; deterministic (seed 0).

Model x = s * z, z ~ N(0, I_d); data y ~ N(0, I_d); truth s = 1. Cost c(x, y) = |x - y|^2 / d.
(1) epsilon limits of OT_eps and of the debiased Sinkhorn divergence;
(2) expected gradient dL/ds at the truth s = 1 for several losses (a proper loss has E[dL/ds] = 0 there);
(3) the same losses at s = 0.7 (they should push s up, i.e. dL/ds < 0).
Gradients use fixed plans (Danskin / envelope), x' is detached as in the official loss.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

rng = np.random.default_rng(0)
d = 16


def cost(a, b):
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) / d


def sinkhorn_plan(C, eps, iters=3000):
    n, m = C.shape
    la, lb = -np.log(n) * np.ones(n), -np.log(m) * np.ones(m)
    f, g = np.zeros(n), np.zeros(m)
    for _ in range(iters):
        f = -eps * logsumexp((g[None, :] - C) / eps + lb[None, :], axis=1)
        g = -eps * logsumexp((f[:, None] - C) / eps + la[:, None], axis=0)
    return np.exp((f[:, None] + g[None, :] - C) / eps + la[:, None] + lb[None, :])


def hard_plan(C):
    """Exact OT plan between uniform n and m points (m a multiple of n: replicate rows)."""
    n, m = C.shape
    k = m // n
    r, c = linear_sum_assignment(np.repeat(C, k, axis=0))
    P = np.zeros_like(C)
    np.add.at(P, (r // k, c), 1.0 / m)
    return P


def ds(x, z, tgt, P):
    """d/ds of <C(x, tgt), P> with x = s z and tgt fixed (detached)."""
    return (P * (2.0 / d) * ((x[:, None, :] - tgt[None, :, :]) * z[:, None, :]).sum(-1)).sum()


# (1) epsilon limits ------------------------------------------------------------------------
z = rng.standard_normal((64, d)); y = rng.standard_normal((128, d)) + 0.3
x = 0.8 * z
C = cost(x, y)
print("(1) OT_eps(x, y), n=64 vs m=128, cbar = %.3f" % C.mean())
print("    exact OT (eps->0)            %.4f" % (C * hard_plan(C)).sum())
for eps in [1e-3, 1e-2, 1e-1, 1, 10, 100]:
    P = sinkhorn_plan(C, eps * C.mean())
    print("    eps = %6g x cbar            %.4f" % (eps, (C * P).sum()))
print("    mean pairwise cost (eps->inf) %.4f" % C.mean())
x2 = 0.8 * rng.standard_normal((64, d)); y2 = rng.standard_normal((128, d)) + 0.3
S_inf = C.mean() - 0.5 * cost(x, x2).mean() - 0.5 * cost(y, y2).mean()
print("    debiased S at eps->inf %.4f  vs |mean_x - mean_y|^2/d %.4f  (only first moments)"
      % (S_inf, ((x.mean(0) - y.mean(0)) ** 2).sum() / d + 0 * S_inf))


# (2)/(3) expected gradients ----------------------------------------------------------------
def grads(s, reps, n_att, n_rep, n_ref_att=None):
    """Monte-Carlo E[dL/ds] for:
       sink   : official-style OT_eps(x, y) - OT_eps(x, sg x'), eps = 1e-3 cbar, 64 x vs 128 y, 64 x'
       att    : attraction-only hard pairing, chunk n_att (x_i -> y_sigma(i))
       deb    : debiased hard pairing, attraction AND repulsion at chunk n_att
       deb_mis: attraction at chunk n_att, repulsion at minibatch n_rep
       inf    : eps -> inf limit (mean pairwise costs), 64 vs 128 / 64
    """
    out = {k: [] for k in ("sink", "att", "deb", "deb_mis", "inf")}
    for _ in range(reps):
        # official-style minibatch
        z = rng.standard_normal((64, d)); x = s * z
        y = rng.standard_normal((128, d)); xp = s * rng.standard_normal((64, d))
        Cxy, Cxx = cost(x, y), cost(x, xp)
        out["sink"].append(ds(x, z, y, sinkhorn_plan(Cxy, 1e-3 * Cxy.mean(), 500))
                           - ds(x, z, xp, sinkhorn_plan(Cxx, 1e-3 * Cxx.mean(), 500)))
        out["inf"].append(ds(x, z, y, np.full(Cxy.shape, 1 / Cxy.size)) - ds(x, z, xp, np.full(Cxx.shape, 1 / Cxx.size)))
        # MM-style chunk of n_att: atoms z, targets y, repulsion atoms z'
        z = rng.standard_normal((n_att, d)); x = s * z
        y = rng.standard_normal((n_att, d)); xp = s * rng.standard_normal((n_att, d))
        a = ds(x, z, y, hard_plan(cost(x, y)))
        out["att"].append(a)
        out["deb"].append(a - ds(x, z, xp, hard_plan(cost(x, xp))))
        # repulsion recomputed inside minibatches of n_rep
        r = 0.0
        for i in range(0, n_att, n_rep):
            xb, zb = x[i:i + n_rep], z[i:i + n_rep]
            xpb = s * rng.standard_normal((n_rep, d))
            r += ds(xb, zb, xpb, hard_plan(cost(xb, xpb))) * len(xb) / n_att
        out["deb_mis"].append(a - r)
    return {k: (np.mean(v), np.std(v) / np.sqrt(len(v))) for k, v in out.items()}


for s in (1.0, 0.7):
    print(f"\n({'2' if s == 1 else '3'}) E[dL/ds] at s = {s}  (mean +- s.e.; proper loss: 0 at s=1, <0 at s=0.7)")
    g = grads(s, reps=60, n_att=512, n_rep=64)
    for k, (m, se) in g.items():
        print(f"    {k:8s} {m:+.4f} +- {se:.4f}")

print("\n(4) attraction-only bias vs chunk size at s = 1 (MM persistent bank = large n):")
for n in (16, 64, 256, 1024):
    g = grads(1.0, reps=30 if n < 1024 else 8, n_att=n, n_rep=min(n, 64))
    print(f"    n = {n:5d}  att {g['att'][0]:+.4f} +- {g['att'][1]:.4f}   deb {g['deb'][0]:+.4f} +- {g['deb'][1]:.4f}")
