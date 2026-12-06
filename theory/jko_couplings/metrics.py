"""Distribution-level metrics and a straightness diagnostic for learned velocity fields."""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .operators import cost_matrix, sinkhorn_plan


@torch.no_grad()
def energy_distance(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Sample energy distance ``2 E||X-Y|| - E||X-X'|| - E||Y-Y'||`` (0 iff equal in dist)."""
    def md(A, B):
        return torch.cdist(A, B).mean()
    return (2 * md(X, Y) - md(X, X) - md(Y, Y)).item()


@torch.no_grad()
def w2_exact(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Exact W2 on equal-size batches via Hungarian on squared distance (use B <= 1024)."""
    C = torch.cdist(X, Y).pow(2).cpu().numpy()
    r, c = linear_sum_assignment(C)
    return float(np.sqrt(C[r, c].mean()))


@torch.no_grad()
def sinkhorn_div(X: torch.Tensor, Y: torch.Tensor, eps: float = 0.05, n_iter: int = 80) -> float:
    """Debiased Sinkhorn divergence proxy: ``OT(X,Y) - .5 OT(X,X) - .5 OT(Y,Y)`` (transport part)."""
    def ot(A, B):
        P = sinkhorn_plan(A, B, eps, n_iter)
        return (P * cost_matrix(A, B)).sum().item()
    return ot(X, Y) - 0.5 * ot(X, X) - 0.5 * ot(Y, Y)


@torch.no_grad()
def mean_abs_curl(v, lim: float = 2.0, grid: int = 24, t: float = 0.5, device=None) -> float:
    """Mean ``|curl|`` of ``v(t, .)`` on a 2-D grid. Small curl => straight, few-NFE flow.

    ``v`` is a time-conditioned field ``v(t, x)``; device is inferred from its parameters
    unless given explicitly.
    """
    if device is None:
        try:
            device = next(v.parameters()).device
        except (StopIteration, AttributeError):
            device = torch.device("cpu")
    xs = torch.linspace(-lim, lim, grid, device=device)
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], 1)
    h = 2 * lim / (grid - 1)
    tt = torch.full((pts.shape[0],), t, device=device)
    ex = torch.tensor([h, 0.0], device=device)
    ey = torch.tensor([0.0, h], device=device)
    dvy_dx = (v(tt, pts + ex)[:, 1] - v(tt, pts - ex)[:, 1]) / (2 * h)
    dvx_dy = (v(tt, pts + ey)[:, 0] - v(tt, pts - ey)[:, 0]) / (2 * h)
    return (dvy_dx - dvx_dy).abs().mean().item()
