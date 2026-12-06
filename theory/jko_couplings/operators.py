"""E-step toolbox: projection / assignment operators onto the admissible coupling set.

Cost convention throughout::

    C[i, j] = 0.5 * ||a_i - b_j||^2

with ``a`` the predicted destinations (source side) and ``b`` the real data (target side).
Every operator returns either a hard permutation ``perm`` (``pred i -> real perm[i]``) or a
soft barycentric target of shape ``[B, D]``. All support an optional boolean ``class_mask``
(``True`` = forbidden pair), used for class-conditional matching.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------------------------------------------
# cost
# --------------------------------------------------------------------------------------
def cost_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """0.5 * squared euclidean cost. ``a:[N,D]``, ``b:[M,D]`` -> ``[N,M]``."""
    return 0.5 * torch.cdist(a, b, p=2.0).pow(2)


# --------------------------------------------------------------------------------------
# exact reference (Hungarian / Jonker-Volgenant via SciPy) : O(B^3)
# --------------------------------------------------------------------------------------
def hungarian_perm(a: torch.Tensor, b: torch.Tensor,
                   class_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact minimum-cost assignment. Returns ``perm`` with ``pred i -> real perm[i]``."""
    C = cost_matrix(a, b)
    if class_mask is not None:
        C = C.masked_fill(class_mask, 1e9)
    r, c = linear_sum_assignment(C.detach().cpu().numpy())
    perm = torch.empty(a.shape[0], dtype=torch.long, device=a.device)
    perm[torch.as_tensor(r, device=a.device)] = torch.as_tensor(c, device=a.device)
    return perm


# --------------------------------------------------------------------------------------
# greedy without-replacement, column-wise (paper Eq. 22) : O(B^2)
# --------------------------------------------------------------------------------------
def greedy_perm(a: torch.Tensor, b: torch.Tensor,
                class_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Greedy c-transform surrogate: for each target grab the nearest still-free prediction."""
    C = cost_matrix(a, b)
    if class_mask is not None:
        C = C.masked_fill(class_mask, float("inf"))
    B = a.shape[0]
    INF = torch.finfo(C.dtype).max
    assigned = torch.zeros(B, dtype=torch.bool, device=C.device)
    tgt = torch.full((B,), -1, dtype=torch.long, device=C.device)
    for j in range(B):
        col = C[:, j].clone()
        col[assigned] = INF
        i = torch.argmin(col)
        assigned[i] = True
        tgt[i] = j
    return tgt


# --------------------------------------------------------------------------------------
# log-domain Sinkhorn -> soft plan P (rows sum to 1/B) : O(B^2 L)
# --------------------------------------------------------------------------------------
def sinkhorn_plan(a: torch.Tensor, b: torch.Tensor, eps: float = 0.05, n_iter: int = 50,
                  class_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Entropic OT plan via log-domain Sinkhorn. Returns ``P`` with rows summing to 1/B."""
    C = cost_matrix(a, b)
    C = C / (C.max() + 1e-12)                       # scale-normalize for stability
    if class_mask is not None:
        C = C.masked_fill(class_mask, 1e6)
    B = a.shape[0]
    logB = math.log(B)
    f = torch.zeros(B, device=a.device)
    g = torch.zeros(B, device=a.device)
    for _ in range(n_iter):
        f = -eps * torch.logsumexp((g[None, :] - C) / eps, dim=1) - eps * logB
        g = -eps * torch.logsumexp((f[:, None] - C) / eps, dim=0) - eps * logB
    return torch.exp((f[:, None] + g[None, :] - C) / eps)


def sinkhorn_barycentric(a: torch.Tensor, b: torch.Tensor, eps: float = 0.05, n_iter: int = 50,
                         class_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Soft target ``T(a_i) = sum_j P_ij b_j`` (rows of P sum to 1/B, so multiply by B)."""
    P = sinkhorn_plan(a, b, eps, n_iter, class_mask)
    return (P * a.shape[0]) @ b


def sinkhorn_round_perm(a: torch.Tensor, b: torch.Tensor, eps: float = 0.05, n_iter: int = 50,
                        class_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Round the Sinkhorn plan to a valid permutation (greedy-by-mass).

    Fully vectorized on-device: B iterations, each a single global argmax + a masked
    row/column, with the argmax index kept as a tensor so there is no per-element host<->
    device sync. Output matches a sorted-greedy rounding of the plan.
    """
    P = sinkhorn_plan(a, b, eps, n_iter, class_mask)
    B = P.shape[0]
    NEG = torch.finfo(P.dtype).min
    Pw = P.clone()
    rows = torch.empty(B, dtype=torch.long, device=P.device)
    cols = torch.empty(B, dtype=torch.long, device=P.device)
    for k in range(B):
        flat = torch.argmax(Pw.reshape(-1))          # 0-dim tensor, stays on device
        i = flat // B
        j = flat - i * B
        rows[k] = i
        cols[k] = j
        Pw[i].fill_(NEG)                             # mask row i (in-place view)
        Pw[:, j].fill_(NEG)                          # mask col j (in-place view)
    perm = torch.empty(B, dtype=torch.long, device=P.device)
    perm[rows] = cols
    return perm


# --------------------------------------------------------------------------------------
# sliced-OT barycentric : O(S B log B), dimension-light, scales to very large B
# --------------------------------------------------------------------------------------
def sliced_barycentric(a: torch.Tensor, b: torch.Tensor, n_slices: int = 64,
                       generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Average matched targets over ``n_slices`` random 1-D projections (mean-exact target)."""
    B, dpt = a.shape
    acc = torch.zeros_like(a)
    for _ in range(n_slices):
        u = torch.randn(dpt, device=a.device, generator=generator)
        u = u / (u.norm() + 1e-12)
        oa = torch.argsort(a @ u)
        ob = torch.argsort(b @ u)
        tgt = torch.empty(B, dtype=torch.long, device=a.device)
        tgt[oa] = ob                                 # 1-D OT match for uniform weights
        acc += b[tgt]
    return acc / n_slices


# --------------------------------------------------------------------------------------
# sequential auction (Bertsekas eps-scaling). Near-exact but Python-looped -> small B only.
# --------------------------------------------------------------------------------------
def auction_perm(a: torch.Tensor, b: torch.Tensor,
                 class_mask: Optional[torch.Tensor] = None, scaling: float = 4.0) -> torch.Tensor:
    """Sequential auction (one bidder per iteration). Reference / small-B use."""
    C = cost_matrix(a, b)
    if class_mask is not None:
        C = C.masked_fill(class_mask, 1e9)
    val = (-C).detach().cpu().numpy()                # maximize value == minimize cost
    B = a.shape[0]
    eps = (val.max() - val.min()) / 5.0 + 1e-9
    person_obj = np.full(B, -1)
    while eps > 1.0 / (B + 1):
        prices = np.zeros(B)
        assign = np.full(B, -1)
        person_obj[:] = -1
        unassigned = list(range(B))
        guard = 0
        while unassigned and guard < 50 * B * B:
            guard += 1
            i = unassigned.pop()
            net = val[i] - prices
            j1 = int(net.argmax())
            v1 = net[j1]
            net[j1] = -np.inf
            v2 = net.max()
            prices[j1] += (v1 - v2) + eps
            prev = assign[j1]
            if prev != -1:
                person_obj[prev] = -1
                unassigned.append(prev)
            assign[j1] = i
            person_obj[i] = j1
        eps /= scaling
    return torch.as_tensor(person_obj, dtype=torch.long, device=a.device)


# --------------------------------------------------------------------------------------
# parallel (Jacobi / synchronous) auction with eps-scaling : GPU-friendly, near-exact
# --------------------------------------------------------------------------------------
def auction_perm_parallel(a: torch.Tensor, b: torch.Tensor, eps_final: Optional[float] = None,
                          scaling: float = 0.25, class_mask: Optional[torch.Tensor] = None,
                          max_rounds_per_phase: Optional[int] = None, return_stats: bool = False):
    """All unassigned bidders bid simultaneously; each object goes to its top bidder.

    Only the round count is sequential; per-round work is dense (``topk`` + ``scatter``).
    Returns ``perm`` (``pred i -> real perm[i]``); a valid bijection on exit. If
    ``return_stats`` is True, returns ``(perm, {"rounds", "eps_final"})``.
    """
    C = cost_matrix(a, b)
    if class_mask is not None:
        C = C.masked_fill(class_mask, 1e9)
    val = -C
    B = a.shape[0]
    dev = a.device
    rng = (val.max() - val.min()).clamp_min(1e-9)
    if eps_final is None:
        eps_final = (rng / (20.0 * B)).item()        # small eps -> near-exact (knob)
    eps = max(eps_final, (rng / 5.0).item())          # start coarse, scale down
    max_rounds_per_phase = max_rounds_per_phase or 80 * B
    prices = torch.zeros(B, device=dev)
    total_rounds = 0
    assigned_obj = torch.full((B,), -1, dtype=torch.long, device=dev)
    while True:
        owner = torch.full((B,), -1, dtype=torch.long, device=dev)        # object -> person
        assigned_obj = torch.full((B,), -1, dtype=torch.long, device=dev)  # person -> object
        for _ in range(max_rounds_per_phase):
            un = torch.nonzero(assigned_obj < 0, as_tuple=True)[0]
            if un.numel() == 0:
                break
            total_rounds += 1
            net = val[un] - prices[None, :]                       # [U, B]
            top2 = torch.topk(net, 2, dim=1)
            best_j = top2.indices[:, 0]
            inc = (top2.values[:, 0] - top2.values[:, 1]) + eps   # bid margin to runner-up
            bids = prices[best_j] + inc
            round_bid = torch.full((B,), float("-inf"), device=dev)
            round_bid.scatter_reduce_(0, best_j, bids, reduce="amax", include_self=True)
            is_win = bids >= round_bid[best_j] - 1e-9
            cand_obj = best_j[is_win]
            cand_person = un[is_win]
            winner = torch.full((B,), 2 ** 30, dtype=torch.long, device=dev)
            winner.scatter_reduce_(0, cand_obj, cand_person, reduce="amin", include_self=True)
            won = torch.nonzero(winner < 2 ** 30, as_tuple=True)[0]
            wp = winner[won]
            prev = owner[won]
            ev = prev >= 0
            assigned_obj[prev[ev]] = -1                           # evict displaced owners
            owner[won] = wp
            prices[won] = round_bid[won]
            assigned_obj[wp] = won
        if eps <= eps_final * (1 + 1e-9):
            break
        eps = max(eps_final, eps * scaling)
    if return_stats:
        return assigned_obj, {"rounds": total_rounds, "eps_final": eps}
    return assigned_obj


# --------------------------------------------------------------------------------------
# Vectorized greedy implementations (test by instanciating below) 
# --------------------------------------------------------------------------------------

def _parallel_greedy_match(score: torch.Tensor, max_rounds: Optional[int] = None) -> torch.Tensor:
    """Greedy bijection MAXIMIZING total score, via vectorized parallel rounds.

    Each round: every still-free row proposes its highest-scoring free column; each column
    keeps its best proposer (ties -> lowest row index); winners are locked in and their
    columns removed. This assigns *all* conflict-free locally-optimal pairs per round, so it
    finishes in far fewer than B steps (empirically ~sub-linear in B: ~25 rounds at B=1024)
    instead of a length-B Python loop, and every round is one batch of dense tensor ops.
    Returns ``perm`` with ``pred i -> real perm[i]`` (a valid bijection on exit).
    """
    B = score.shape[0]
    dev = score.device
    NEG = torch.finfo(score.dtype).min
    S = score.clone()
    perm = torch.full((B,), -1, dtype=torch.long, device=dev)
    row_free = torch.ones(B, dtype=torch.bool, device=dev)
    max_rounds = max_rounds or B
    for _ in range(max_rounds):
        rf = torch.nonzero(row_free, as_tuple=True)[0]
        if rf.numel() == 0:
            break
        best_score, best_col = S[rf].max(dim=1)                     # each free row's best free col
        col_best = torch.full((B,), NEG, device=dev)
        col_best.scatter_reduce_(0, best_col, best_score, reduce="amax", include_self=True)
        is_win = best_score >= col_best[best_col]                   # top proposer per column
        cand_col = best_col[is_win]
        cand_row = rf[is_win]
        winner_row = torch.full((B,), B, dtype=torch.long, device=dev)
        winner_row.scatter_reduce_(0, cand_col, cand_row, reduce="amin", include_self=True)  # tie -> lowest row
        won = torch.nonzero(winner_row < B, as_tuple=True)[0]       # columns that got a winner
        wr = winner_row[won]
        perm[wr] = won
        row_free[wr] = False
        S[:, won] = NEG                                             # remove taken columns
    # safety net: if constraints (e.g. a tight class_mask) left rows unmatched, fill arbitrarily
    um = torch.nonzero(perm < 0, as_tuple=True)[0]
    if um.numel() > 0:
        used = torch.zeros(B, dtype=torch.bool, device=dev)
        used[perm[perm >= 0]] = True
        free_cols = torch.nonzero(~used, as_tuple=True)[0]
        perm[um] = free_cols[: um.numel()]
    return perm


def greedy_perm(a: torch.Tensor, b: torch.Tensor,
                class_mask: Optional[torch.Tensor] = None,
                max_rounds: Optional[int] = None) -> torch.Tensor:
    """Fast greedy assignment (global greedy-by-cost) via vectorized parallel rounds."""
    C = cost_matrix(a, b)
    if class_mask is not None:
        C = C.masked_fill(class_mask, float("inf"))
    return _parallel_greedy_match(-C, max_rounds=max_rounds)        # maximize -cost == minimize cost


def sinkhorn_round_perm(a: torch.Tensor, b: torch.Tensor, eps: float = 0.05, n_iter: int = 50,
                        class_mask: Optional[torch.Tensor] = None,
                        max_rounds: Optional[int] = None) -> torch.Tensor:
    """Fast Sinkhorn-plan rounding: parallel greedy-by-mass on the entropic plan."""
    P = sinkhorn_plan(a, b, eps, n_iter, class_mask)
    return _parallel_greedy_match(P, max_rounds=max_rounds)


# --------------------------------------------------------------------------------------
# unified entry point
# --------------------------------------------------------------------------------------
_HARD_MODES = ("greedy", "hungarian", "auction", "auction_par", "sinkhorn_round")
_SOFT_MODES = ("sinkhorn", "sliced")
PROJECT_MODES = ("independent",) + _HARD_MODES + _SOFT_MODES


def project(a: torch.Tensor, b: torch.Tensor, mode: str = "greedy", eps: float = 0.05,
            sinkhorn_iters: int = 50, n_slices: int = 64,
            class_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Project the model belief ``a`` onto the real batch ``b``.

    Returns ``(target[B,D], perm | None)``. ``perm`` is ``None`` for the soft modes
    (``sinkhorn``, ``sliced``) and for ``independent`` (vanilla pairing).
    """
    if mode == "independent":
        return b, None
    if mode == "greedy":
        p = greedy_perm(a, b, class_mask)
    elif mode == "hungarian":
        p = hungarian_perm(a, b, class_mask)
    elif mode == "auction":
        p = auction_perm(a, b, class_mask)
    elif mode == "auction_par":
        p = auction_perm_parallel(a, b, class_mask=class_mask)
    elif mode == "sinkhorn_round":
        p = sinkhorn_round_perm(a, b, eps, sinkhorn_iters, class_mask)
    elif mode == "sinkhorn":
        return sinkhorn_barycentric(a, b, eps, sinkhorn_iters, class_mask), None
    elif mode == "sliced":
        return sliced_barycentric(a, b, n_slices), None
    else:
        raise ValueError(f"unknown mode {mode!r}; expected one of {PROJECT_MODES}")
    return b[p], p
