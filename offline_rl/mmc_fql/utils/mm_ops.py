"""Minimize-step (E-step) operators for MM-couplings, JAX port of ``jko_couplings.operators``.

Same conventions as the PyTorch package:
  * cost ``C[i, j]`` with ``i`` = model predictions (source side), ``j`` = dataset atoms (target side);
  * hard operators return ``perm`` with ``pred i -> real perm[i]``;
  * soft operators return a barycentric target.

The conditional (policy) version is the relaxed conditional projection: sources (s_i, z_i) and targets (s_j, a_j) share the batch states, and the cost is

    C_ij = ||T(s_i, z_i) - a_j||^2 / d_a  +  lam * ||e(s_i) - e(s_j)||^2 / d_s  -  eta * Qn(s_i, a_j)

(per-dimension averages so that ``lam`` is scale-free; e = batch-standardized observation).
``lam -> inf`` recovers the exact conditional projection, i.e. the identity pairing = TD3+BC.
"""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment


def sqdist(a, b):
    """Mean-over-dims squared euclidean distance. ``a:[N,D]``, ``b:[M,D]`` -> ``[N,M]``."""
    d = jnp.sum(a**2, -1)[:, None] + jnp.sum(b**2, -1)[None, :] - 2.0 * a @ b.T
    return jnp.maximum(d, 0.0) / a.shape[-1]


def perm_assign(C):
    """Exact assignment for a stack of small square costs ``C: [P, m, m]`` (m <= 5) by enumerating the m!
    permutations on device. Returns ``cols: [P, m]``, the column matched to each row."""
    m = C.shape[-1]
    assert m <= 5, 'perm_assign enumerates m! permutations'
    perms = jnp.array(list(itertools.permutations(range(m))), dtype=jnp.int32)  # [m!, m]
    cost = C[:, jnp.arange(m)[None, :], perms].sum(-1)  # [P, m!]
    return perms[jnp.argmin(cost, axis=1)]


def standardize(x, eps=1e-3):
    """Batch standardization used as the state embedding e(s) for low-dimensional states."""
    return (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + eps)


def _lsa_host(C):
    C = np.asarray(C, dtype=np.float64)
    r, c = linear_sum_assignment(C)
    perm = np.empty(C.shape[0], dtype=np.int32)
    perm[r] = c
    return perm


def hungarian_perm(C):
    """Exact assignment (SciPy Jonker-Volgenant) called from inside jit via a host callback."""
    out = jax.ShapeDtypeStruct((C.shape[0],), jnp.int32)
    return jax.pure_callback(_lsa_host, out, jax.lax.stop_gradient(C))


def _capacity_host(Cs, m):
    """Exact capacity-m assignment of a stack of cost matrices [P, n, n*m] by network simplex (POT), ~3x faster than
    Hungarian on the m-times replicated rows. The optimal vertex is integral: each row keeps exactly m columns."""
    import ot

    Cs = np.asarray(Cs, dtype=np.float64)
    P, n, nm = Cs.shape
    a, b = np.full(n, 1.0 / n), np.full(nm, 1.0 / nm)
    out = np.empty((P, n, m), dtype=np.int32)
    for p in range(P):
        plan = ot.emd(a, b, Cs[p], numItermax=1_000_000)
        out[p] = np.argpartition(-plan, m - 1, axis=1)[:, :m]
    return out


def capacity_assign(C, m):
    """Exact capacity-m assignment for a stack of cost matrices ``C: [P, n, n*m]``: every row gets m columns and
    every column one row. Returns ``cols: [P, n, m]``, the m columns of each row."""
    out = jax.ShapeDtypeStruct((C.shape[0], C.shape[1], m), jnp.int32)
    return jax.pure_callback(lambda c: _capacity_host(c, m), out, jax.lax.stop_gradient(C))


def sinkhorn_plan(C, eps=0.05, n_iter=50):
    """Log-domain Sinkhorn on a max-normalized cost. Returns P with rows summing to 1/B."""
    C = C / (jax.lax.stop_gradient(C.max()) + 1e-12)
    B = C.shape[0]
    logB = jnp.log(B)
    f = jnp.zeros(B)
    g = jnp.zeros(B)

    def body(_, fg):
        f, g = fg
        f = -eps * jax.nn.logsumexp((g[None, :] - C) / eps, axis=1) - eps * logB
        g = -eps * jax.nn.logsumexp((f[:, None] - C) / eps, axis=0) - eps * logB
        return f, g

    f, g = jax.lax.fori_loop(0, n_iter, body, (f, g))
    return jnp.exp((f[:, None] + g[None, :] - C) / eps)


def project(C, targets, mode='hungarian', sinkhorn_eps=0.05):
    """Unified entry point. Returns ``(matched_targets [B, D], perm or None)``.

    mode in {identity, hungarian, sinkhorn}:
      identity  -> perm = arange (exact conditional projection with Dirac conditionals)
      hungarian -> exact mini-batch assignment (hard branch, every target is a dataset atom)
      sinkhorn  -> entropic barycentric target (soft branch, O(eps) marginal bias)
    """
    B = C.shape[0]
    if mode == 'identity':
        perm = jnp.arange(B, dtype=jnp.int32)
        return targets, perm
    if mode == 'hungarian':
        perm = hungarian_perm(C)
        return targets[perm], perm
    if mode == 'sinkhorn':
        P = sinkhorn_plan(C, eps=sinkhorn_eps)
        return (P * B) @ targets, None
    raise ValueError(f'unknown mode {mode}')
