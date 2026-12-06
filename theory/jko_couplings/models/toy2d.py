"""2-D models (one-step map and time-conditioned velocity field) and ODE integrators."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

NOISE_DIM_2D = 2   # source = N(0, I) on R^2 so trajectories are visualizable (flow matching needs Z=X)


class DirectMap(nn.Module):
    """One-step generator ``T_theta : R^d -> R^2`` (used by Self-Coupling and W-Flow)."""

    def __init__(self, in_dim: int = 2, h: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, 2),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class VelocityNet(nn.Module):
    """Time-conditioned field ``v_theta(t, x) : R x R^2 -> R^2`` (flow matching)."""

    def __init__(self, h: int = 128, t_dim: int = 32):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(
            nn.Linear(2 + t_dim, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, 2),
        )

    def _temb(self, t: torch.Tensor) -> torch.Tensor:
        half = self.t_dim // 2
        freq = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000.0) / (half - 1)))
        ang = t[:, None] * freq[None, :]
        return torch.cat([ang.sin(), ang.cos()], -1)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        return self.net(torch.cat([x, self._temb(t)], -1))


@torch.no_grad()
def integrate(v: VelocityNet, x0: torch.Tensor, n_steps: int = 50, method: str = "heun") -> torch.Tensor:
    """Integrate ``dx/dt = v(t, x)`` from t=0 to t=1. Returns the endpoint."""
    x = x0.clone()
    dt = 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((x.shape[0],), k * dt, device=x.device)
        k1 = v(t, x)
        if method == "euler":
            x = x + dt * k1
        else:  # heun (2nd order)
            t2 = torch.full_like(t, (k + 1) * dt)
            x = x + dt * 0.5 * (k1 + v(t2, x + dt * k1))
    return x


@torch.no_grad()
def integrate_traj(v: VelocityNet, x0: torch.Tensor, n_steps: int = 50) -> torch.Tensor:
    """Return the full Euler trajectory ``[n_steps+1, B, 2]`` for plotting."""
    xs = [x0.clone()]
    x = x0.clone()
    dt = 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((x.shape[0],), k * dt, device=x.device)
        x = x + dt * v(t, x)
        xs.append(x.clone())
    return torch.stack(xs)
